//! QEMU `virt` LoongArch64 platform devices & interrupt controllers:
//! - UART 16550A console (`0x1FE0_01E0`)
//! - EIOINTC (IOCSR `0x1400`) + PCH-PIC (`0x1000_0000`, PCI INTx 16..19 + UART IRQ 2)
//! - LS7A RTC (`0x100D_0100`, `loongson,ls7a-rtc`) wall-clock calendar reader
//! - Stable Counter (`rdtime.d`) + CPUCFG clock calibration + CSR Timer (`TCFG`/`TICLR`)
//! - ACPI GED poweroff (`0x100E_001C` <- `0x34`) and reboot (`0x100E_001E` <- `0x42`)

#[cfg(target_arch = "loongarch64")]
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use r20_core::services::KernelServices;
use r20_core::time::NSEC_PER_SEC;

#[cfg(target_arch = "loongarch64")]
use crate::csr::{
    iocsrrd_d, iocsrrd_w, iocsrwr_d, iocsrwr_w, phys_to_uncached, EIOINTC_COREISR0,
    EIOINTC_ENABLE0, EIOINTC_IPMAP0, IOCSR_MISC_FUNC, IOCSR_MISC_FUNC_EXT_IOI_EN,
};
use crate::csr::{
    self, dbar_full, ECFG_LIE_MASK, ECFG_VS_MASK, IRQ_HWI0, IRQ_HWI1, IRQ_IPI, IRQ_TI, TCFG_EN,
    TICLR_CLR,
};

// ---------------------------------------------------------------------------
// QEMU LoongArch64 `virt` MMIO physical addresses
// ---------------------------------------------------------------------------

/// NS16550A UART0 physical base address.
pub const UART0_PA: u64 = 0x1FE0_01E0;
/// UART0 line on PCH-PIC.
pub const UART0_IRQ: u32 = 2;

/// Loongson PCH-PIC (`platic@10000000`) physical base address.
pub const PCH_PIC_PA: u64 = 0x1000_0000;
#[cfg(target_arch = "loongarch64")]
const PCH_PIC_INT_MASK_LO: u64 = 0x020;
#[cfg(target_arch = "loongarch64")]
const PCH_PIC_INT_MASK_HI: u64 = 0x024;
#[cfg(target_arch = "loongarch64")]
const PCH_PIC_INT_CLR_LO: u64 = 0x080;
#[cfg(target_arch = "loongarch64")]
const PCH_PIC_INT_CLR_HI: u64 = 0x084;
#[cfg(target_arch = "loongarch64")]
const PCH_PIC_INT_STATUS_LO: u64 = 0x3A0;
#[cfg(target_arch = "loongarch64")]
const PCH_PIC_INT_STATUS_HI: u64 = 0x3A4;

/// PCI INTx A..D map to PCH-PIC lines 16..19 with standard dev/pin swizzle.
pub const PCI_INTX_IRQ_BASE: u32 = 16;

/// PCIe ECAM configuration space and MMIO aperture on QEMU LoongArch64 `virt`.
pub const PCIE_ECAM_PA: u64 = 0x2000_0000;
pub const PCIE_ECAM_SIZE: u64 = 0x0800_0000;
pub const PCIE_MMIO_PA: u64 = 0x4000_0000;
pub const PCIE_MMIO_SIZE: u64 = 0x4000_0000;

/// QEMU `virt` LS7A RTC (`rtc@100d0100`, `loongson,ls7a-rtc`) physical base address.
pub const LS7A_RTC_PA: u64 = 0x100D_0100;
/// LS7A RTC `SYS_TOYREAD0` register offset (`MON[31:26]`, `DAY[25:21]`, `HOUR[20:16]`, `MIN[15:10]`, `SEC[9:4]`, `MSEC[3:0]`).
pub const LS7A_RTC_TOYREAD0: u64 = 0x2C;
/// LS7A RTC `SYS_TOYREAD1` register offset (`tm_year` = years since 1900).
pub const LS7A_RTC_TOYREAD1: u64 = 0x30;
/// LS7A RTC `SYS_RTCCTRL` register offset.
pub const LS7A_RTC_CTRL: u64 = 0x40;
/// `SYS_RTCCTRL` bit 8: enable 32.768 kHz oscillator (`EO`).
pub const LS7A_RTC_CTRL_EO: u32 = 1 << 8;
/// `SYS_RTCCTRL` bit 11: enable TOY calendar counter (`TOYEN`).
pub const LS7A_RTC_CTRL_TOYEN: u32 = 1 << 11;
/// `SYS_RTCCTRL` bit 13: enable raw RTC counter (`RTCEN`).
pub const LS7A_RTC_CTRL_RTCEN: u32 = 1 << 13;

/// Minimum plausible Unix epoch accepted from hardware RTC (2023-11-14 UTC).
pub const MIN_VALID_EPOCH_SEC: i64 = 1_700_000_000;
/// Fallback Unix epoch seeded if neither cmdline `r20.epoch=` nor LS7A RTC yields a valid clock
/// (2025-10-11 UTC, ensuring TLS certificate validity checks never see 1970).
pub const DEFAULT_FALLBACK_EPOCH_SEC: i64 = 1_760_000_000;

/// QEMU `virt` ACPI GED sleep/reset MMIO registers (`ged@100e001c`).
pub const VIRT_GED_SLEEP_CTL_PA: u64 = 0x100E_001C;
pub const VIRT_GED_RESET_REG_PA: u64 = 0x100E_001E;
/// S5 poweroff value: `(SLP_TYP_S5=5 << 2) | (SLP_EN=0x20) = 0x34`.
pub const VIRT_GED_POWEROFF_VAL: u8 = 0x34;
/// System reset value (`0x42`).
pub const VIRT_GED_REBOOT_VAL: u8 = 0x42;

/// Default QEMU LoongArch64 Stable Counter frequency (100 MHz, 10 ns tick).
pub const DEFAULT_TIMER_FREQ_HZ: u64 = 100_000_000;
/// Default periodic scheduler tick interval when no explicit deadline is armed (10 ms = 100 Hz).
pub const DEFAULT_TICK_NS: u64 = 10_000_000;

/// Number of PCH-PIC interrupt lines supported.
pub const MAX_PIC_IRQS: usize = 64;

/// External interrupt handler signature (`irq_line` in `0..64`).
pub type IrqHandlerFn = fn(u32);

static TIMER_FREQ_HZ: AtomicU64 = AtomicU64::new(DEFAULT_TIMER_FREQ_HZ);
static PIC_HANDLERS: [AtomicUsize; MAX_PIC_IRQS] = [const { AtomicUsize::new(0) }; MAX_PIC_IRQS];

// ---------------------------------------------------------------------------
// UART 16550A (DMW0 uncached MMIO)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "loongarch64")]
#[inline(always)]
fn uart_reg(offset: usize) -> *mut u8 {
    (phys_to_uncached(UART0_PA) as usize + offset) as *mut u8
}

/// Initialize the NS16550A console UART (115200 8N1, 16-byte FIFO enabled).
pub fn uart_init() {
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        write_volatile(uart_reg(1), 0x00); // IER: disable interrupts
        write_volatile(uart_reg(3), 0x80); // LCR: enable DLAB
        write_volatile(uart_reg(0), 0x03); // DLL: baud divisor low
        write_volatile(uart_reg(1), 0x00); // DLM: baud divisor high
        write_volatile(uart_reg(3), 0x03); // LCR: 8N1, DLAB=0
        write_volatile(uart_reg(2), 0xC7); // FCR: enable + clear RX/TX FIFOs, 14B trigger
        write_volatile(uart_reg(4), 0x0B); // MCR: DTR | RTS | OUT2
        write_volatile(uart_reg(1), 0x01); // IER: enable RX available
        dbar_full();
    }
}

/// Transmit a single byte to UART0, polling `LSR.THRE` (bit 5).
#[inline]
pub fn uart_putc(ch: u8) {
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        while (read_volatile(uart_reg(5)) & 0x20) == 0 {
            core::hint::spin_loop();
        }
        write_volatile(uart_reg(0), ch);
    }
    #[cfg(not(target_arch = "loongarch64"))]
    let _ = ch;
}

/// Write a byte slice to UART0.
pub fn uart_write(bytes: &[u8]) {
    for &b in bytes {
        uart_putc(b);
    }
}

/// Non-blocking poll for one received byte from UART0 (`LSR.DR`, bit 0).
#[inline]
pub fn uart_getc() -> Option<u8> {
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        if (read_volatile(uart_reg(5)) & 0x01) != 0 {
            Some(read_volatile(uart_reg(0)))
        } else {
            None
        }
    }
    #[cfg(not(target_arch = "loongarch64"))]
    None
}

/// Wait until UART0 transmitter shift register is completely empty (`LSR.TEMT`).
#[inline]
pub fn uart_flush() {
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        while (read_volatile(uart_reg(5)) & 0x40) == 0 {
            core::hint::spin_loop();
        }
    }
}

// ---------------------------------------------------------------------------
// EIOINTC (IOCSR 0x1400) + PCH-PIC (MMIO 0x1000_0000)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "loongarch64")]
#[inline(always)]
fn pch_pic_reg(offset: u64) -> *mut u32 {
    phys_to_uncached(PCH_PIC_PA + offset) as *mut u32
}

/// Compute the QEMU LoongArch64 `virt` PCH-PIC IRQ line for a PCI INTx pin (`1..=4`).
#[inline]
pub const fn pci_intx_irq(_bus: u8, dev: u8, _func: u8, pin: u8) -> Option<u32> {
    if pin < 1 || pin > 4 {
        return None;
    }
    Some(PCI_INTX_IRQ_BASE + (((dev as u32) + (pin as u32) - 1) & 3))
}

/// Register an external PCH-PIC interrupt handler for line `irq` (`0..64`).
pub fn register_irq_handler(irq: u32, handler: IrqHandlerFn) {
    let idx = irq as usize;
    if idx < MAX_PIC_IRQS {
        PIC_HANDLERS[idx].store(handler as usize, Ordering::Release);
    }
}

/// Unmask a specific PCH-PIC line (`0..64`).
pub fn enable_pic_irq(irq: u32) {
    if irq >= MAX_PIC_IRQS as u32 {
        return;
    }
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        let (reg, bit) = if irq < 32 {
            (pch_pic_reg(PCH_PIC_INT_MASK_LO), 1u32 << irq)
        } else {
            (pch_pic_reg(PCH_PIC_INT_MASK_HI), 1u32 << (irq - 32))
        };
        let mask = read_volatile(reg) & !bit;
        write_volatile(reg, mask);
        dbar_full();
    }
}

/// Mask a specific PCH-PIC line (`0..64`).
pub fn disable_pic_irq(irq: u32) {
    if irq >= MAX_PIC_IRQS as u32 {
        return;
    }
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        let (reg, bit) = if irq < 32 {
            (pch_pic_reg(PCH_PIC_INT_MASK_LO), 1u32 << irq)
        } else {
            (pch_pic_reg(PCH_PIC_INT_MASK_HI), 1u32 << (irq - 32))
        };
        let mask = read_volatile(reg) | bit;
        write_volatile(reg, mask);
        dbar_full();
    }
}

/// Initialize per-CPU interrupt mask (`CSR_ECFG`) for HWI0/HWI1, Timer (TI), and IPI.
pub fn init_cpu_irqs() {
    let mut ecfg = csr::read_ecfg();
    // Use non-vectored common EENTRY dispatch (VS = 0).
    ecfg &= !ECFG_VS_MASK;
    ecfg &= !ECFG_LIE_MASK;
    ecfg |= (1u64 << IRQ_HWI0)
        | (1u64 << IRQ_HWI1)
        | (1u64 << IRQ_TI)
        | (1u64 << IRQ_IPI);
    csr::write_ecfg(ecfg);
    dbar_full();
}

/// Initialize QEMU `virt` EIOINTC (IOCSR `0x1400`) and PCH-PIC (`0x1000_0000`).
///
/// Unmasks PCI INTx lines 16..19 on PCH-PIC and routes EIOINTC inputs to HWI0 on CPU 0.
pub fn init_eiointc_and_pic() {
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        // Ensure Extended I/O Interrupt mode is enabled in IOCSR_MISC_FUNC.
        let misc = iocsrrd_d(IOCSR_MISC_FUNC);
        iocsrwr_d(misc | IOCSR_MISC_FUNC_EXT_IOI_EN, IOCSR_MISC_FUNC);

        // Route EIOINTC interrupt groups to CPU IP0 (HWI0 = ESTAT.IS[2]).
        iocsrwr_w(0x0101_0101, EIOINTC_IPMAP0);
        iocsrwr_w(0x0101_0101, EIOINTC_IPMAP0 + 4);

        // Unmask PCI INTx lines 16..19 on PCH-PIC; keep other lines masked until enabled.
        let pci_intx_mask: u32 = !(0xFu32 << PCI_INTX_IRQ_BASE); // 0xFFF0_FFFF
        write_volatile(pch_pic_reg(PCH_PIC_INT_MASK_LO), pci_intx_mask);
        write_volatile(pch_pic_reg(PCH_PIC_INT_MASK_HI), 0xFFFF_FFFF);
        write_volatile(pch_pic_reg(PCH_PIC_INT_CLR_LO), 0xFFFF_FFFF);
        write_volatile(pch_pic_reg(PCH_PIC_INT_CLR_HI), 0xFFFF_FFFF);
        dbar_full();

        // Enable EIOINTC inputs 0..63 (covers both default HTMSI vector 0 and 1:1 mapping).
        iocsrwr_w(0xFFFF_FFFF, EIOINTC_ENABLE0);
        iocsrwr_w(0xFFFF_FFFF, EIOINTC_ENABLE0 + 4);
        // Clear any stale pending EIOINTC core ISR bits.
        iocsrwr_w(0xFFFF_FFFF, EIOINTC_COREISR0);
        iocsrwr_w(0xFFFF_FFFF, EIOINTC_COREISR0 + 4);
        dbar_full();
    }
}

/// Demultiplex and acknowledge external hardware interrupts arriving on HWI0 / HWI1.
pub fn handle_external_irq() {
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        let status_lo = read_volatile(pch_pic_reg(PCH_PIC_INT_STATUS_LO));
        let status_hi = read_volatile(pch_pic_reg(PCH_PIC_INT_STATUS_HI));

        let mut bits = status_lo;
        while bits != 0 {
            let line = bits.trailing_zeros();
            bits &= bits - 1;
            dispatch_pic_line(line);
        }

        let mut bits_hi = status_hi;
        while bits_hi != 0 {
            let line = 32 + bits_hi.trailing_zeros();
            bits_hi &= bits_hi - 1;
            dispatch_pic_line(line);
        }

        // Write-1-to-clear pending EIOINTC core ISR bits so HWI0/HWI1 deasserts cleanly.
        let isr0 = iocsrrd_w(EIOINTC_COREISR0);
        if isr0 != 0 {
            iocsrwr_w(isr0, EIOINTC_COREISR0);
        } else if status_lo != 0 || status_hi != 0 {
            iocsrwr_w(1u32, EIOINTC_COREISR0);
        }
        let isr1 = iocsrrd_w(EIOINTC_COREISR0 + 4);
        if isr1 != 0 {
            iocsrwr_w(isr1, EIOINTC_COREISR0 + 4);
        }
        dbar_full();
    }
}

#[cfg(target_arch = "loongarch64")]
#[inline]
fn dispatch_pic_line(line: u32) {
    let idx = line as usize;
    if idx < MAX_PIC_IRQS {
        let f = PIC_HANDLERS[idx].load(Ordering::Acquire);
        if f != 0 {
            // SAFETY: only populated by `register_irq_handler` with valid `IrqHandlerFn`.
            let handler: IrqHandlerFn = unsafe { core::mem::transmute(f) };
            handler(line);
        }
    }
}

// ---------------------------------------------------------------------------
// Stable Counter (`rdtime.d`) + CSR Timer (`TCFG`/`TICLR`)
// ---------------------------------------------------------------------------

/// Calibrate and cache the Stable Counter (`rdtime.d`) frequency from `CPUCFG` words 4 & 5.
pub fn detect_timer_freq() -> u64 {
    #[cfg(target_arch = "loongarch64")]
    {
        let cc_freq = csr::cpucfg(4) as u64;
        let mul_div = csr::cpucfg(5);
        let cc_mul = (mul_div & 0xFFFF) as u64;
        let cc_div = ((mul_div >> 16) & 0xFFFF) as u64;
        let hz = if cc_freq != 0 && cc_mul != 0 && cc_div != 0 {
            (cc_freq.saturating_mul(cc_mul)) / cc_div
        } else if cc_freq != 0 {
            cc_freq
        } else {
            DEFAULT_TIMER_FREQ_HZ
        };
        let hz = if hz == 0 { DEFAULT_TIMER_FREQ_HZ } else { hz };
        TIMER_FREQ_HZ.store(hz, Ordering::Release);
        hz
    }
    #[cfg(not(target_arch = "loongarch64"))]
    {
        DEFAULT_TIMER_FREQ_HZ
    }
}

/// Return the monotonic Stable Counter (`rdtime.d`) ticks.
#[inline(always)]
pub fn ticks() -> u64 {
    csr::rdtime_d().0
}

/// Return the Stable Counter frequency in Hz (100 MHz on QEMU LoongArch64 `virt`).
#[inline(always)]
pub fn ticks_per_sec() -> u64 {
    TIMER_FREQ_HZ.load(Ordering::Acquire)
}

/// Initialize the local CPU's CSR timer and clear any stale pending tick.
pub fn init_timer() {
    let _ = detect_timer_freq();
    csr::write_tcfg(0);
    csr::write_ticlr(TICLR_CLR);
    dbar_full();
}

/// Encode a one-shot `CSR.TCFG` value for `delta_ns` nanoseconds at `freq_hz`.
///
/// Per LoongArch64 ISA Volume 1, hardware loads `{InitVal, 2'b00} = TCFG & !3`
/// directly as the countdown tick count (no `<< 2` shift!).
#[inline]
pub const fn encode_tcfg_oneshot(delta_ns: u64, freq_hz: u64) -> u64 {
    let freq = if freq_hz == 0 {
        DEFAULT_TIMER_FREQ_HZ
    } else {
        freq_hz
    };
    let delta_ticks = ((delta_ns as u128 * freq as u128) / (NSEC_PER_SEC as u128)) as u64;
    let max_ticks = (1u64 << 48) - 4;
    let clamped = if delta_ticks < 4 {
        4
    } else if delta_ticks > max_ticks {
        max_ticks
    } else {
        delta_ticks & !3u64
    };
    clamped | TCFG_EN
}

/// Arm the local CPU's one-shot CSR timer to fire after `delta_ns` nanoseconds.
pub fn set_timer_ns(delta_ns: u64) {
    let tcfg = encode_tcfg_oneshot(delta_ns, ticks_per_sec());
    csr::write_ticlr(TICLR_CLR);
    csr::write_tcfg(tcfg);
}

/// Disable the local CPU's CSR timer and clear any pending interrupt.
pub fn disable_timer() {
    csr::write_tcfg(0);
    csr::write_ticlr(TICLR_CLR);
}

/// Handle a local CPU timer interrupt (`IRQ_TI`, ESTAT bit 11).
pub fn handle_timer_irq(cpu_id: usize) {
    // Acknowledge hardware timer interrupt immediately.
    csr::write_ticlr(TICLR_CLR);

    // On CPU 0, keep the shared userspace vDSO timekeeping page synchronized and
    // signal lock-free deferred network/driver poll sweeps (serviced outside IRQ locks).
    if cpu_id == 0 {
        crate::vdso::sync_vdso_time(ticks(), ticks_per_sec());
        KernelServices::request_net_poll();
        KernelServices::request_driver_poll();
    }

    // Re-arm a default tick before invoking scheduler (scheduler may override via set_timer_ns).
    set_timer_ns(DEFAULT_TICK_NS);

    if let Some(sched) = KernelServices::sched() {
        sched.on_timer_tick(cpu_id);
    }
}

// ---------------------------------------------------------------------------
// LS7A RTC (`loongson,ls7a-rtc` at `0x100D_0100`) — Real Wall-Clock Epoch
// ---------------------------------------------------------------------------

/// Convert a UTC Gregorian calendar date/time into seconds since 1970-01-01 00:00:00 UTC.
///
/// Validates year (`1970..=2100`), month (`1..=12`), per-month leap-year day bounds,
/// hour (`0..=23`), minute (`0..=59`), and second (`0..=59`).
pub const fn civil_to_unix_epoch(
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    min: u32,
    sec: u32,
) -> Option<i64> {
    if year < 1970 || year > 2100 || month < 1 || month > 12 || day < 1 {
        return None;
    }
    if hour > 23 || min > 59 || sec > 59 {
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
    // Howard Hinnant's civil-to-days formula (exact for all Gregorian dates).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days_since_epoch = era * 146_097 + (doe as i64) - 719_468;
    if days_since_epoch < 0 {
        return None;
    }
    Some(days_since_epoch * 86_400 + (hour as i64) * 3_600 + (min as i64) * 60 + (sec as i64))
}

/// Decode LS7A RTC `SYS_TOYREAD0` (`toy0`) and `SYS_TOYREAD1` (`toy1`) into a Unix epoch (seconds).
///
/// Bit layout (Linux `drivers/rtc/rtc-ls7a.c` & QEMU `hw/rtc/ls7a_rtc.c`):
/// - `toy0`: `MON[31:26]` (1..=12), `DAY[25:21]` (1..=31), `HOUR[20:16]` (0..=23),
///   `MIN[15:10]` (0..=59), `SEC[9:4]` (0..=59), `MSEC[3:0]`
/// - `toy1`: `tm_year` (years since 1900; e.g. `126` -> `2026`).
pub const fn ls7a_toy_to_unix_epoch(toy0: u32, toy1: u32) -> Option<i64> {
    if toy0 == 0 && toy1 == 0 {
        return None;
    }
    let month = (toy0 >> 26) & 0x3F;
    let day = (toy0 >> 21) & 0x1F;
    let hour = (toy0 >> 16) & 0x1F;
    let min = (toy0 >> 10) & 0x3F;
    let sec = (toy0 >> 4) & 0x3F;
    let year = if toy1 >= 1970 {
        toy1 as i64
    } else {
        1900i64 + (toy1 as i64)
    };
    civil_to_unix_epoch(year, month, day, hour, min, sec)
}

/// Read the current UTC wall-clock Unix epoch (in seconds) from the QEMU `virt` LS7A RTC
/// via uncached `DMW0` MMIO (`base_pa`, defaulting to [`LS7A_RTC_PA`] = `0x100D_0100`).
///
/// QEMU resets `SYS_RTCCTRL` to `0` at machine startup, so this enables `TOYEN | EO`
/// (`0x0900`) before sampling `SYS_TOYREAD1`/`SYS_TOYREAD0` with rollover protection.
pub fn read_ls7a_rtc_epoch(base_pa: u64) -> Option<i64> {
    let pa = if base_pa != 0 { base_pa } else { LS7A_RTC_PA };
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        let base = phys_to_uncached(pa);
        let ctrl_reg = (base + LS7A_RTC_CTRL) as *mut u32;
        let toy0_reg = (base + LS7A_RTC_TOYREAD0) as *const u32;
        let toy1_reg = (base + LS7A_RTC_TOYREAD1) as *const u32;

        let ctrl = read_volatile(ctrl_reg);
        let enable_bits = LS7A_RTC_CTRL_TOYEN | LS7A_RTC_CTRL_EO;
        if (ctrl & enable_bits) != enable_bits {
            write_volatile(ctrl_reg, ctrl | enable_bits);
            dbar_full();
        }

        // Sample `TOYREAD1` around `TOYREAD0` to prevent torn reads across a year boundary.
        for _ in 0..4 {
            let y1 = read_volatile(toy1_reg);
            let t0 = read_volatile(toy0_reg);
            let y2 = read_volatile(toy1_reg);
            if y1 == y2 {
                return ls7a_toy_to_unix_epoch(t0, y1);
            }
        }
        None
    }
    #[cfg(not(target_arch = "loongarch64"))]
    {
        let _ = pa;
        None
    }
}

// ---------------------------------------------------------------------------
// Poweroff / Reboot via QEMU ACPI GED (`0x100E_001C`)
// ---------------------------------------------------------------------------

/// Trigger clean QEMU `virt` machine poweroff by writing `0x34` to GED sleep control (`0x100E_001C`).
pub fn poweroff() -> ! {
    let _ = csr::irq_save_disable();
    uart_flush();
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        dbar_full();
        write_volatile(phys_to_uncached(VIRT_GED_SLEEP_CTL_PA) as *mut u8, VIRT_GED_POWEROFF_VAL);
        dbar_full();
    }
    loop {
        csr::idle();
    }
}

/// Trigger clean QEMU `virt` machine reboot by writing `0x42` to GED reset register (`0x100E_001E`).
pub fn reboot() -> ! {
    let _ = csr::irq_save_disable();
    uart_flush();
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        dbar_full();
        write_volatile(phys_to_uncached(VIRT_GED_RESET_REG_PA) as *mut u8, VIRT_GED_REBOOT_VAL);
        dbar_full();
    }
    loop {
        csr::idle();
    }
}
