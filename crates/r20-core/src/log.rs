//! Minimal zero-dependency kernel console printing and logging macros.

use core::fmt::{self, Write};

use crate::sync::{IrqSpinLock, LockRank};

static CONSOLE_LOCK: IrqSpinLock<()> = IrqSpinLock::with_rank((), LockRank::Console);

struct HalWriter;

impl Write for HalWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if let Some(hal) = crate::services::hal() {
            hal.console_write(s.as_bytes());
        }
        Ok(())
    }
}

#[doc(hidden)]
pub fn _print(args: fmt::Arguments<'_>) {
    let _guard = CONSOLE_LOCK.lock();
    let mut w = HalWriter;
    let _ = w.write_fmt(args);
}

/// Lock-safe panic print path: uses `try_lock` and falls back to unlocked output so panics
/// firing while `CONSOLE_LOCK` is held never deadlock.
#[doc(hidden)]
pub fn _print_panic(args: fmt::Arguments<'_>) {
    let _guard = CONSOLE_LOCK.try_lock();
    let mut w = HalWriter;
    let _ = w.write_fmt(args);
}

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {
        $crate::log::_print(core::format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! kprintln {
    () => {
        $crate::kprint!("\n")
    };
    ($($arg:tt)*) => {
        $crate::log::_print(core::format_args!("{}\n", core::format_args!($($arg)*)))
    };
}

#[macro_export]
macro_rules! kpanic_println {
    ($($arg:tt)*) => {
        $crate::log::_print_panic(core::format_args!("{}\n", core::format_args!($($arg)*)))
    };
}

#[macro_export]
macro_rules! kinfo {
    ($($arg:tt)*) => {
        $crate::kprintln!("[INFO] {}", core::format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! kwarn {
    ($($arg:tt)*) => {
        $crate::kprintln!("[WARN] {}", core::format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! kerror {
    ($($arg:tt)*) => {
        $crate::kprintln!("[ERR ] {}", core::format_args!($($arg)*))
    };
}
