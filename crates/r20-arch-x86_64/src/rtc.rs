//! x86_64 PC CMOS MC146818 Real-Time Clock (`0x70`/`0x71`) driver.
//!
//! Reads the boot UTC wall-clock Unix epoch with UIP-guarded double-read consistency,
//! BCD/binary + 12h/24h decoding, and ACPI FADT century register support (fallback `0x32`).

use crate::acpi;
use crate::cpu::{inb, irq_restore, irq_save_disable, outb};

const CMOS_ADDR: u16 = 0x70;
const CMOS_DATA: u16 = 0x71;

const REG_SECONDS: u8 = 0x00;
const REG_MINUTES: u8 = 0x02;
const REG_HOURS: u8 = 0x04;
const REG_DAY: u8 = 0x07;
const REG_MONTH: u8 = 0x08;
const REG_YEAR: u8 = 0x09;
const REG_STATUS_A: u8 = 0x0A;
const REG_STATUS_B: u8 = 0x0B;
const DEFAULT_CENTURY_REG: u8 = 0x32;

const STATUS_A_UIP: u8 = 0x80;
const STATUS_B_24H: u8 = 0x02;
const STATUS_B_BINARY: u8 = 0x04;

/// Minimum plausible modern Unix epoch (2023-11-14) to reject uninitialized/zero RTC hardware.
pub const MIN_PLAUSIBLE_EPOCH: i64 = 1_700_000_000;
/// Fallback Unix epoch (~2025-10-10) if CMOS RTC returns invalid or pre-2023 values.
pub const FALLBACK_EPOCH_SEC: i64 = 1_760_000_000;

/// Raw snapshot of CMOS RTC registers before BCD/12h decoding.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RawCmosTime {
    pub sec: u8,
    pub min: u8,
    pub hour: u8,
    pub day: u8,
    pub month: u8,
    pub year: u8,
    pub century: u8,
    pub status_b: u8,
}

#[inline]
pub const fn bcd_to_bin(v: u8) -> u8 {
    (v & 0x0F) + ((v >> 4) * 10)
}

/// Convert a UTC Gregorian calendar date/time into Unix epoch seconds (`1970-01-01T00:00:00Z = 0`).
pub const fn datetime_to_unix(
    year: i64,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
) -> Option<i64> {
    if year < 1970 || year > 2999 {
        return None;
    }
    if month < 1 || month > 12 || day < 1 || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return None,
    };
    if day > max_day {
        return None;
    }

    // Howard Hinnant's civil-to-days algorithm (exact for all Gregorian leap years).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + (day as i64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;

    Some(days * 86_400 + (hour as i64) * 3_600 + (minute as i64) * 60 + (second as i64))
}

/// Decode a raw CMOS register snapshot (handling BCD vs binary, 12h AM/PM vs 24h, and century)
/// into Unix epoch seconds.
pub const fn decode_raw_cmos(raw: RawCmosTime) -> Option<i64> {
    let is_binary = (raw.status_b & STATUS_B_BINARY) != 0;
    let is_24h = (raw.status_b & STATUS_B_24H) != 0;
    let is_pm = (raw.hour & 0x80) != 0;

    let sec = if is_binary { raw.sec } else { bcd_to_bin(raw.sec) };
    let min = if is_binary { raw.min } else { bcd_to_bin(raw.min) };
    let raw_hour_lo = raw.hour & 0x7F;
    let mut hour = if is_binary {
        raw_hour_lo
    } else {
        bcd_to_bin(raw_hour_lo)
    };
    let day = if is_binary { raw.day } else { bcd_to_bin(raw.day) };
    let month = if is_binary {
        raw.month
    } else {
        bcd_to_bin(raw.month)
    };
    let year_2d = if is_binary {
        raw.year
    } else {
        bcd_to_bin(raw.year)
    };
    let century = if raw.century == 0 {
        0
    } else if is_binary {
        raw.century
    } else {
        bcd_to_bin(raw.century)
    };

    if !is_24h {
        if hour < 1 || hour > 12 {
            return None;
        }
        if is_pm {
            if hour != 12 {
                hour += 12;
            }
        } else if hour == 12 {
            hour = 0;
        }
    }

    let full_year = if century >= 19 && century <= 29 {
        (century as i64) * 100 + (year_2d as i64)
    } else if year_2d >= 70 {
        1900 + (year_2d as i64)
    } else {
        2000 + (year_2d as i64)
    };

    datetime_to_unix(full_year, month, day, hour, min, sec)
}

#[inline]
unsafe fn cmos_read(reg: u8) -> u8 {
    // Keep bit 7 = 0 (NMI enabled) while selecting register index [6:0].
    outb(CMOS_ADDR, reg & 0x7F);
    inb(CMOS_DATA)
}

unsafe fn wait_uip_clear() -> bool {
    for _ in 0..100_000u32 {
        if (cmos_read(REG_STATUS_A) & STATUS_A_UIP) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

unsafe fn read_raw_snapshot(century_reg: u8) -> Option<RawCmosTime> {
    if !wait_uip_clear() {
        return None;
    }
    let sec = cmos_read(REG_SECONDS);
    let min = cmos_read(REG_MINUTES);
    let hour = cmos_read(REG_HOURS);
    let day = cmos_read(REG_DAY);
    let month = cmos_read(REG_MONTH);
    let year = cmos_read(REG_YEAR);
    let century = if century_reg != 0 {
        cmos_read(century_reg)
    } else {
        0
    };
    let status_b = cmos_read(REG_STATUS_B);
    Some(RawCmosTime {
        sec,
        min,
        hour,
        day,
        month,
        year,
        century,
        status_b,
    })
}

/// Read the current UTC Unix timestamp from the hardware CMOS RTC (`0x70`/`0x71`) using
/// UIP-checked double-read consistency. Returns `None` if hardware RTC is unavailable or invalid.
pub fn read_cmos_unix_epoch() -> Option<i64> {
    let fadt_century = acpi::info().rtc_century_reg;
    let century_reg = if fadt_century != 0 {
        fadt_century
    } else {
        DEFAULT_CENTURY_REG
    };

    let flags = irq_save_disable();
    let result = unsafe {
        let mut prev = read_raw_snapshot(century_reg);
        let mut matched = None;
        for _ in 0..16u32 {
            let cur = read_raw_snapshot(century_reg);
            if let (Some(a), Some(b)) = (prev, cur) {
                if a == b {
                    matched = Some(b);
                    break;
                }
            }
            prev = cur;
        }
        matched.and_then(decode_raw_cmos)
    };
    irq_restore(flags);
    result
}

/// Read boot UTC Unix epoch seconds from CMOS RTC, falling back to [`FALLBACK_EPOCH_SEC`]
/// if the RTC is missing or reports a pre-2023 date.
pub fn boot_unix_epoch_sec() -> i64 {
    match read_cmos_unix_epoch() {
        Some(sec) if sec >= MIN_PLAUSIBLE_EPOCH => sec,
        _ => FALLBACK_EPOCH_SEC,
    }
}
