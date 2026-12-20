//! OpenSBI supervisor binary interface (SBI v0.2+ with legacy fallback).
//!
//! Covers standard extensions required on QEMU `virt -bios default`:
//! - Base (`0x10`)
//! - Timer (`0x54494D45` `"TIME"`, legacy fallback `0x00`)
//! - IPI (`0x00735049` `"sPI"`)
//! - Hart State Management (`0x0048534D` `"HSM"`) for SMP bring-up
//! - System Reset (`0x53525354` `"SRST"`) for clean poweroff / reboot
//! - Debug Console (`0x4442434E` `"DBCN"`) and legacy console (`0x01`/`0x02`)
//!
//! Note: Remote TLB shootdowns intentionally use our IPI-driven `sfence.vma`
//! protocol in [`crate::mm`] rather than SBI RFENCE (`0x52464E43`) because
//! QEMU TCG does not reliably emulate remote `sfence.vma` across SMP harts.

use r20_core::errno::{Errno, SysResult};

// --- SBI Extension IDs (EID) ---
pub const EID_LEGACY_SET_TIMER: usize = 0x00;
pub const EID_LEGACY_CONSOLE_PUTCHAR: usize = 0x01;
pub const EID_LEGACY_CONSOLE_GETCHAR: usize = 0x02;
pub const EID_LEGACY_SHUTDOWN: usize = 0x08;

pub const EID_BASE: usize = 0x10;
pub const EID_TIME: usize = 0x5449_4D45; // "TIME"
pub const EID_IPI: usize = 0x0073_5049; // "sPI"
pub const EID_RFENCE: usize = 0x5246_4E43; // "RFNC"
pub const EID_HSM: usize = 0x0048_534D; // "HSM"
pub const EID_SRST: usize = 0x5352_5354; // "SRST"
pub const EID_DBCN: usize = 0x4442_434E; // "DBCN"

// --- SBI Function IDs (FID) ---
pub const FID_BASE_GET_SPEC_VERSION: usize = 0;
pub const FID_BASE_GET_IMPL_ID: usize = 1;
pub const FID_BASE_GET_IMPL_VERSION: usize = 2;
pub const FID_BASE_PROBE_EXT: usize = 3;

pub const FID_TIME_SET_TIMER: usize = 0;
pub const FID_IPI_SEND_IPI: usize = 0;

pub const FID_HSM_HART_START: usize = 0;
pub const FID_HSM_HART_STOP: usize = 1;
pub const FID_HSM_HART_GET_STATUS: usize = 2;
pub const FID_HSM_HART_SUSPEND: usize = 3;

pub const FID_SRST_SYSTEM_RESET: usize = 0;
pub const SRST_TYPE_SHUTDOWN: usize = 0;
pub const SRST_TYPE_COLD_REBOOT: usize = 1;
pub const SRST_TYPE_WARM_REBOOT: usize = 2;
pub const SRST_REASON_NONE: usize = 0;
pub const SRST_REASON_SYSFAIL: usize = 1;

pub const FID_DBCN_WRITE_BYTE: usize = 2;

// --- SBI Error Codes ---
pub const SBI_SUCCESS: isize = 0;
pub const SBI_ERR_FAILED: isize = -1;
pub const SBI_ERR_NOT_SUPPORTED: isize = -2;
pub const SBI_ERR_INVALID_PARAM: isize = -3;
pub const SBI_ERR_DENIED: isize = -4;
pub const SBI_ERR_INVALID_ADDRESS: isize = -5;
pub const SBI_ERR_ALREADY_AVAILABLE: isize = -6;
pub const SBI_ERR_ALREADY_STARTED: isize = -7;
pub const SBI_ERR_ALREADY_STOPPED: isize = -8;

/// HSM hart states returned by [`hart_get_status`].
#[repr(isize)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HartState {
    Started = 0,
    Stopped = 1,
    StartPending = 2,
    StopPending = 3,
    Suspended = 4,
    SuspendPending = 5,
    ResumePending = 6,
}

/// Result pair returned by an SBI v0.2+ `ecall` in `(a0, a1)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SbiRet {
    pub error: isize,
    pub value: isize,
}

impl SbiRet {
    #[inline]
    pub const fn is_ok(self) -> bool {
        self.error == SBI_SUCCESS
    }

    #[inline]
    pub fn into_sys_result(self) -> SysResult<usize> {
        match self.error {
            SBI_SUCCESS => Ok(self.value as usize),
            SBI_ERR_NOT_SUPPORTED => Err(Errno::ENOSYS),
            SBI_ERR_INVALID_PARAM | SBI_ERR_INVALID_ADDRESS => Err(Errno::EINVAL),
            SBI_ERR_DENIED => Err(Errno::EPERM),
            SBI_ERR_ALREADY_AVAILABLE | SBI_ERR_ALREADY_STARTED => Err(Errno::EALREADY),
            SBI_ERR_ALREADY_STOPPED => Err(Errno::EBUSY),
            _ => Err(Errno::EIO),
        }
    }
}

/// Perform a raw RISC-V SBI `ecall` with up to 4 arguments.
#[inline]
pub fn sbi_call(
    eid: usize,
    fid: usize,
    arg0: usize,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> SbiRet {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let error: isize;
        let value: isize;
        // SAFETY: SBI ecall conforms to the RISC-V SBI calling convention:
        // inputs in a0..a3, a6 (FID), a7 (EID); outputs in a0 (error), a1 (value).
        unsafe {
            core::arch::asm!(
                "ecall",
                inout("a0") arg0 => error,
                inout("a1") arg1 => value,
                in("a2") arg2,
                in("a3") arg3,
                in("a6") fid,
                in("a7") eid,
                options(nostack),
            );
        }
        SbiRet { error, value }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = (eid, fid, arg0, arg1, arg2, arg3);
        SbiRet {
            error: SBI_ERR_NOT_SUPPORTED,
            value: 0,
        }
    }
}

/// Query SBI specification version (`major << 24 | minor`).
#[inline]
pub fn get_spec_version() -> SbiRet {
    sbi_call(EID_BASE, FID_BASE_GET_SPEC_VERSION, 0, 0, 0, 0)
}

/// Query SBI implementation ID (e.g. `1` = OpenSBI).
#[inline]
pub fn get_impl_id() -> SbiRet {
    sbi_call(EID_BASE, FID_BASE_GET_IMPL_ID, 0, 0, 0, 0)
}

/// Probe whether SBI extension `eid` is available (`value != 0`).
#[inline]
pub fn probe_extension(eid: usize) -> bool {
    let r = sbi_call(EID_BASE, FID_BASE_PROBE_EXT, eid, 0, 0, 0);
    r.is_ok() && r.value != 0
}

/// Program the supervisor timer comparator for the current hart to `stime_value`.
///
/// Uses the standard SBI v0.2+ `TIME` extension (`0x54494D45`) and falls back to
/// legacy `sbi_set_timer` (`0x00`) if the firmware does not implement `TIME`.
#[inline]
pub fn set_timer(stime_value: u64) {
    let ret = sbi_call(EID_TIME, FID_TIME_SET_TIMER, stime_value as usize, 0, 0, 0);
    if ret.error == SBI_ERR_NOT_SUPPORTED {
        let _ = sbi_call(EID_LEGACY_SET_TIMER, 0, stime_value as usize, 0, 0, 0);
    }
}

/// Send supervisor software interrupts (IPI) to the harts specified by `(hart_mask, hart_mask_base)`.
///
/// Bit `i` of `hart_mask` targets hart `hart_mask_base + i`.
/// Passing `hart_mask_base == u64::MAX` broadcasts to all harts.
#[inline]
pub fn send_ipi(hart_mask: u64, hart_mask_base: u64) -> SbiRet {
    sbi_call(
        EID_IPI,
        FID_IPI_SEND_IPI,
        hart_mask as usize,
        hart_mask_base as usize,
        0,
        0,
    )
}

/// Convenience helper to send an IPI to a single hardware `hart_id`.
#[inline]
pub fn send_ipi_single(hart_id: usize) -> SbiRet {
    send_ipi(1u64, hart_id as u64)
}

/// Start a stopped secondary hart at physical address `start_addr` with `a1 = opaque`.
#[inline]
pub fn hart_start(hart_id: usize, start_addr: u64, opaque: usize) -> SbiRet {
    sbi_call(
        EID_HSM,
        FID_HSM_HART_START,
        hart_id,
        start_addr as usize,
        opaque,
        0,
    )
}

/// Stop execution on the calling hart and return ownership to SBI.
#[inline]
pub fn hart_stop() -> SbiRet {
    sbi_call(EID_HSM, FID_HSM_HART_STOP, 0, 0, 0, 0)
}

/// Query HSM status of `hart_id`.
#[inline]
pub fn hart_get_status(hart_id: usize) -> Result<HartState, isize> {
    let ret = sbi_call(EID_HSM, FID_HSM_HART_GET_STATUS, hart_id, 0, 0, 0);
    if ret.error != SBI_SUCCESS {
        return Err(ret.error);
    }
    match ret.value {
        0 => Ok(HartState::Started),
        1 => Ok(HartState::Stopped),
        2 => Ok(HartState::StartPending),
        3 => Ok(HartState::StopPending),
        4 => Ok(HartState::Suspended),
        5 => Ok(HartState::SuspendPending),
        6 => Ok(HartState::ResumePending),
        _ => Err(SBI_ERR_FAILED),
    }
}

/// Request a system reset via SBI SRST (`0x53525354`).
#[inline]
pub fn system_reset(reset_type: usize, reset_reason: usize) -> SbiRet {
    sbi_call(EID_SRST, FID_SRST_SYSTEM_RESET, reset_type, reset_reason, 0, 0)
}

/// Cleanly power off the machine via SBI SRST, with legacy SBI and QEMU SiFive test fallbacks.
pub fn shutdown() -> ! {
    let _ = system_reset(SRST_TYPE_SHUTDOWN, SRST_REASON_NONE);
    let _ = sbi_call(EID_LEGACY_SHUTDOWN, 0, 0, 0, 0, 0);

    // Fallback: QEMU virt SiFive Test Finisher at PA 0x0010_0000 (FINISHER_PASS = 0x5555).
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let finisher = (crate::HHDM_OFFSET + 0x0010_0000) as *mut u32;
        core::ptr::write_volatile(finisher, 0x5555);
    }

    loop {
        crate::plic::halt_wfi();
    }
}

/// Cleanly reboot the machine via SBI SRST, with QEMU SiFive test finisher fallback.
pub fn reboot() -> ! {
    let _ = system_reset(SRST_TYPE_COLD_REBOOT, SRST_REASON_NONE);

    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let finisher = (crate::HHDM_OFFSET + 0x0010_0000) as *mut u32;
        core::ptr::write_volatile(finisher, 0x7777);
    }

    loop {
        crate::plic::halt_wfi();
    }
}

/// Emergency console output via SBI DBCN / legacy putchar (used only before UART is ready).
#[inline]
pub fn debug_putc(ch: u8) {
    let ret = sbi_call(EID_DBCN, FID_DBCN_WRITE_BYTE, ch as usize, 0, 0, 0);
    if ret.error == SBI_ERR_NOT_SUPPORTED {
        let _ = sbi_call(EID_LEGACY_CONSOLE_PUTCHAR, 0, ch as usize, 0, 0, 0);
    }
}

/// Legacy SBI console getchar fallback.
#[inline]
pub fn debug_getc() -> Option<u8> {
    let ret = sbi_call(EID_LEGACY_CONSOLE_GETCHAR, 0, 0, 0, 0, 0);
    if ret.error >= 0 {
        Some(ret.error as u8)
    } else {
        None
    }
}
