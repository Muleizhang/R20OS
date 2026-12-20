//! POSIX time types, clock IDs, and shared vDSO timekeeping data layout.

pub const NSEC_PER_SEC: u64 = 1_000_000_000;
pub const USEC_PER_SEC: u64 = 1_000_000;
pub const MSEC_PER_SEC: u64 = 1_000;
pub const NSEC_PER_USEC: u64 = 1_000;
pub const NSEC_PER_MSEC: u64 = 1_000_000;

/// Linux `struct timespec` (64-bit).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

impl Timespec {
    pub const ZERO: Self = Self {
        tv_sec: 0,
        tv_nsec: 0,
    };

    #[inline]
    pub const fn new(tv_sec: i64, tv_nsec: i64) -> Self {
        Self { tv_sec, tv_nsec }
    }

    #[inline]
    pub const fn from_nanos(ns: u64) -> Self {
        Self {
            tv_sec: (ns / NSEC_PER_SEC) as i64,
            tv_nsec: (ns % NSEC_PER_SEC) as i64,
        }
    }

    #[inline]
    pub const fn to_nanos(self) -> u64 {
        if self.tv_sec <= 0 && self.tv_nsec <= 0 {
            return 0;
        }
        let sec = if self.tv_sec > 0 { self.tv_sec as u64 } else { 0 };
        let nsec = if self.tv_nsec > 0 { self.tv_nsec as u64 } else { 0 };
        sec.saturating_mul(NSEC_PER_SEC).saturating_add(nsec)
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.tv_sec >= 0 && self.tv_nsec >= 0 && (self.tv_nsec as u64) < NSEC_PER_SEC
    }

    /// Add `delta_ns` nanoseconds to `self`, normalizing `tv_nsec` into `[0, 10^9)`.
    #[inline]
    pub const fn add_nanos(self, delta_ns: u64) -> Self {
        let base_nsec = if self.tv_nsec >= 0 {
            self.tv_nsec as u64
        } else {
            0
        };
        let total_nsec = base_nsec.saturating_add(delta_ns);
        let extra_sec = (total_nsec / NSEC_PER_SEC) as i64;
        let rem_nsec = (total_nsec % NSEC_PER_SEC) as i64;
        Self {
            tv_sec: self.tv_sec.saturating_add(extra_sec),
            tv_nsec: rem_nsec,
        }
    }
}

/// Linux `struct timeval` (64-bit).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub struct Timeval {
    pub tv_sec: i64,
    pub tv_usec: i64,
}

impl Timeval {
    pub const ZERO: Self = Self {
        tv_sec: 0,
        tv_usec: 0,
    };

    #[inline]
    pub const fn new(tv_sec: i64, tv_usec: i64) -> Self {
        Self { tv_sec, tv_usec }
    }

    #[inline]
    pub const fn from_nanos(ns: u64) -> Self {
        Self {
            tv_sec: (ns / NSEC_PER_SEC) as i64,
            tv_usec: ((ns % NSEC_PER_SEC) / NSEC_PER_USEC) as i64,
        }
    }

    #[inline]
    pub const fn from_timespec(ts: Timespec) -> Self {
        Self {
            tv_sec: ts.tv_sec,
            tv_usec: ts.tv_nsec / (NSEC_PER_USEC as i64),
        }
    }

    #[inline]
    pub const fn to_nanos(self) -> u64 {
        if self.tv_sec <= 0 && self.tv_usec <= 0 {
            return 0;
        }
        let sec = if self.tv_sec > 0 { self.tv_sec as u64 } else { 0 };
        let usec = if self.tv_usec > 0 { self.tv_usec as u64 } else { 0 };
        sec.saturating_mul(NSEC_PER_SEC)
            .saturating_add(usec.saturating_mul(NSEC_PER_USEC))
    }
}

/// Linux `clockid_t` values.
#[repr(i32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ClockId {
    Realtime = 0,
    Monotonic = 1,
    ProcessCputimeId = 2,
    ThreadCputimeId = 3,
    MonotonicRaw = 4,
    RealtimeCoarse = 5,
    MonotonicCoarse = 6,
    Boottime = 7,
}

impl ClockId {
    #[inline]
    pub const fn from_i32(v: i32) -> Option<Self> {
        Some(match v {
            0 => Self::Realtime,
            1 => Self::Monotonic,
            2 => Self::ProcessCputimeId,
            3 => Self::ThreadCputimeId,
            4 => Self::MonotonicRaw,
            5 => Self::RealtimeCoarse,
            6 => Self::MonotonicCoarse,
            7 => Self::Boottime,
            _ => return None,
        })
    }
}

/// Compute `(mult, shift)` for fast fixed-point conversion `ns = (delta_cycles * mult) >> shift`.
pub const fn compute_mult_shift(freq_hz: u64) -> (u32, u32) {
    if freq_hz == 0 {
        return (0, 0);
    }
    let mut shift: u32 = 32;
    while shift > 0 {
        let num = (NSEC_PER_SEC as u128) << shift;
        let mult = (num + (freq_hz as u128 / 2)) / (freq_hz as u128);
        if mult <= u32::MAX as u128 && mult > 0 {
            return (mult as u32, shift);
        }
        shift -= 1;
    }
    let mult = (NSEC_PER_SEC / freq_hz) as u32;
    (mult, 0)
}

/// Shared kernel/userspace vDSO timekeeping page (cache-line aligned, seqlock protected).
///
/// Writers increment `seq` to odd before updating fields, issue a release fence, update all
/// fields, issue another release fence, and increment `seq` to even. Readers spin while `seq`
/// is odd or changes between the start and end of the read.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VdsoData {
    /// Seqlock sequence counter (even = stable, odd = write in progress).
    pub seq: u32,
    pub _pad0: u32,
    /// Base monotonic seconds at `cycle_last`.
    pub mono_sec: i64,
    /// Base monotonic nanoseconds `[0, 10^9)` at `cycle_last`.
    pub mono_nsec: i64,
    /// Base realtime seconds at `cycle_last`.
    pub real_sec: i64,
    /// Base realtime nanoseconds `[0, 10^9)` at `cycle_last`.
    pub real_nsec: i64,
    /// Hardware counter value captured at the base timestamp.
    pub cycle_last: u64,
    /// Fixed-point multiplier for `((delta * mult) >> shift)`.
    pub mult: u32,
    /// Fixed-point right shift.
    pub shift: u32,
    /// Hardware counter frequency in Hz.
    pub freq_hz: u64,
}

const _: () = assert!(core::mem::align_of::<VdsoData>() == 64);

impl VdsoData {
    pub const fn new(freq_hz: u64) -> Self {
        let (mult, shift) = compute_mult_shift(freq_hz);
        Self {
            seq: 0,
            _pad0: 0,
            mono_sec: 0,
            mono_nsec: 0,
            real_sec: 0,
            real_nsec: 0,
            cycle_last: 0,
            mult,
            shift,
            freq_hz,
        }
    }

    /// Convert a counter reading `now_cycles` into nanoseconds elapsed since `cycle_last`.
    /// Clamps small backward SMP counter skew (`now < cycle_last`) to 0 instead of wrapping.
    #[inline]
    pub const fn delta_ns(&self, now_cycles: u64) -> u64 {
        let delta = now_cycles.wrapping_sub(self.cycle_last);
        if (delta as i64) <= 0 {
            return 0;
        }
        if self.mult != 0 {
            (((delta as u128) * (self.mult as u128)) >> self.shift) as u64
        } else if self.freq_hz != 0 {
            (((delta as u128) * (NSEC_PER_SEC as u128)) / (self.freq_hz as u128)) as u64
        } else {
            0
        }
    }

    /// Compute monotonic timestamp for hardware counter reading `now_cycles`.
    #[inline]
    pub const fn read_monotonic(&self, now_cycles: u64) -> Timespec {
        Timespec::new(self.mono_sec, self.mono_nsec).add_nanos(self.delta_ns(now_cycles))
    }

    /// Compute realtime timestamp for hardware counter reading `now_cycles`.
    #[inline]
    pub const fn read_realtime(&self, now_cycles: u64) -> Timespec {
        Timespec::new(self.real_sec, self.real_nsec).add_nanos(self.delta_ns(now_cycles))
    }
}

/// Dedicated 4 KiB-aligned page holding ONLY [`VdsoData`] plus zero padding so mapping it
/// read-only into userspace never exposes adjacent kernel `.data`/`.bss` memory.
#[repr(C, align(4096))]
pub struct VdsoPage {
    pub data: VdsoData,
    _pad: [u8; 4096 - core::mem::size_of::<VdsoData>()],
}

const _: () = assert!(core::mem::size_of::<VdsoPage>() == 4096);
const _: () = assert!(core::mem::align_of::<VdsoPage>() == 4096);

impl VdsoPage {
    pub const fn new(freq_hz: u64) -> Self {
        Self {
            data: VdsoData::new(freq_hz),
            _pad: [0u8; 4096 - core::mem::size_of::<VdsoData>()],
        }
    }
}
