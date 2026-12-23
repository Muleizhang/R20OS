//! AArch64 EL1 2 KiB exception vector table, `SVC #0` syscall dispatch, page-fault dispatch,
//! `__ex_table` safe usercopy, `switch_context`, `enter_user`, and Linux aarch64 signal frames.

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{PageFaultInfo, TrapFrame, TrapRegs};
use r20_core::sched_iface::{sig, SigAction, SignalSet, SA_RESTORER};
use r20_core::services::KernelServices;

/// Maximum valid 48-bit lower-half (TTBR0) userspace address.
pub const USER_VA_LIMIT: u64 = 0x0001_0000_0000_0000;

/// Allowed user `SPSR_EL1` bits (NZCV condition flags `[31:28]` only; EL0t, AArch64, DAIF unmasked).
pub const USER_SPSR_MASK: u64 = 0xF000_0000;

// --- ESR_EL1 Exception Class (EC = ESR_EL1[31:26]) ---
pub const EC_UNKNOWN: u64 = 0x00;
pub const EC_FP_SIMD: u64 = 0x07;
pub const EC_ILLEGAL_STATE: u64 = 0x0E;
pub const EC_SVC64: u64 = 0x15;
pub const EC_SYSREG: u64 = 0x18;
pub const EC_IABT_EL0: u64 = 0x20;
pub const EC_IABT_EL1: u64 = 0x21;
pub const EC_PC_ALIGN: u64 = 0x22;
pub const EC_DABT_EL0: u64 = 0x24;
pub const EC_DABT_EL1: u64 = 0x25;
pub const EC_SP_ALIGN: u64 = 0x26;
pub const EC_FP64: u64 = 0x2C;
pub const EC_SERROR: u64 = 0x2F;
pub const EC_SWSTEP_EL0: u64 = 0x32;
pub const EC_BRK64: u64 = 0x3C;

// =============================================================================
// Trap Frame & Context Structures
// =============================================================================

/// Full AArch64 exception/syscall trap frame saved on the kernel stack (304 bytes = `0x130`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Aarch64TrapFrame {
    /// General-purpose registers `x0..=x30`.
    pub x: [u64; 31],
    /// `SP_EL0` (for EL0 traps) or pre-trap `SP_EL1` (for EL1 traps).
    pub sp: u64,
    /// `ELR_EL1` (return PC).
    pub elr: u64,
    /// `SPSR_EL1` (saved processor state).
    pub spsr: u64,
    /// `TPIDR_EL0` (user TLS pointer).
    pub tpidr_el0: u64,
    /// `ESR_EL1` (exception syndrome register).
    pub esr: u64,
    /// `FAR_EL1` (fault address register).
    pub far: u64,
    /// Original `x0` saved at entry (useful for syscall restart).
    pub orig_x0: u64,
}

const _: () = assert!(core::mem::size_of::<Aarch64TrapFrame>() == 0x130);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, x) == 0x000);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, sp) == 0x0F8);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, elr) == 0x100);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, spsr) == 0x108);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, tpidr_el0) == 0x110);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, esr) == 0x118);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, far) == 0x120);
const _: () = assert!(core::mem::offset_of!(Aarch64TrapFrame, orig_x0) == 0x128);

impl Aarch64TrapFrame {
    /// Create a fresh user-mode (EL0t) trap frame ready for [`enter_user`].
    pub const fn new_user(entry: VirtAddr, user_sp: VirtAddr, tls: usize) -> Self {
        Self {
            x: [0; 31],
            sp: user_sp.as_u64(),
            elr: entry.as_u64(),
            spsr: 0, // EL0t, AArch64, DAIF unmasked
            tpidr_el0: tls as u64,
            esr: 0,
            far: 0,
            orig_x0: 0,
        }
    }
}

impl TrapFrame for Aarch64TrapFrame {
    #[inline]
    fn syscall_nr(&self) -> usize {
        self.x[8] as usize
    }

    #[inline]
    fn args(&self) -> [usize; 6] {
        [
            self.x[0] as usize,
            self.x[1] as usize,
            self.x[2] as usize,
            self.x[3] as usize,
            self.x[4] as usize,
            self.x[5] as usize,
        ]
    }

    #[inline]
    fn ret(&self) -> usize {
        self.x[0] as usize
    }

    #[inline]
    fn set_ret(&mut self, val: usize) {
        self.x[0] = val as u64;
    }

    #[inline]
    fn ip(&self) -> usize {
        self.elr as usize
    }

    #[inline]
    fn set_ip(&mut self, ip: usize) {
        self.elr = ip as u64;
    }

    #[inline]
    fn sp(&self) -> usize {
        self.sp as usize
    }

    #[inline]
    fn set_sp(&mut self, sp: usize) {
        self.sp = sp as u64;
    }

    #[inline]
    fn tls(&self) -> usize {
        self.tpidr_el0 as usize
    }

    #[inline]
    fn set_tls(&mut self, tls: usize) {
        self.tpidr_el0 = tls as u64;
    }

    #[inline]
    fn flags(&self) -> usize {
        self.spsr as usize
    }

    #[inline]
    fn set_flags(&mut self, flags: usize) {
        self.spsr = flags as u64;
    }

    #[inline]
    fn is_user(&self) -> bool {
        (self.spsr & 0xF) == 0
    }

    #[inline]
    fn reset_for_exec(&mut self, entry: usize, sp: usize, tls: usize) {
        *self = Self::new_user(VirtAddr::new(entry as u64), VirtAddr::new(sp as u64), tls);
    }

    #[inline]
    fn as_any_mut(&mut self) -> Option<&mut dyn core::any::Any> {
        Some(self)
    }
}

/// AAPCS64 callee-saved kernel thread context plus EL0 FP/SIMD state switched by [`switch_context`].
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CpuContext {
    pub x19: u64,
    pub x20: u64,
    pub x21: u64,
    pub x22: u64,
    pub x23: u64,
    pub x24: u64,
    pub x25: u64,
    pub x26: u64,
    pub x27: u64,
    pub x28: u64,
    pub x29: u64, // FP
    pub x30: u64, // LR (return PC)
    pub sp: u64,
    pub tpidr_el0: u64,
    pub fpsimd: FpSimdState,
}

const _: () = assert!(core::mem::offset_of!(CpuContext, x19) == 0x00);
const _: () = assert!(core::mem::offset_of!(CpuContext, x29) == 0x50);
const _: () = assert!(core::mem::offset_of!(CpuContext, x30) == 0x58);
const _: () = assert!(core::mem::offset_of!(CpuContext, sp) == 0x60);
const _: () = assert!(core::mem::offset_of!(CpuContext, tpidr_el0) == 0x68);
const _: () = assert!(core::mem::offset_of!(CpuContext, fpsimd) == 0x70);
const _: () = assert!(core::mem::size_of::<CpuContext>() == 0x280);

impl CpuContext {
    /// Initialize a new kernel task context starting at `entry` with stack top `kstack_top`.
    pub const fn new_kernel(entry: usize, kstack_top: usize) -> Self {
        Self {
            x19: 0,
            x20: 0,
            x21: 0,
            x22: 0,
            x23: 0,
            x24: 0,
            x25: 0,
            x26: 0,
            x27: 0,
            x28: 0,
            x29: 0,
            x30: entry as u64,
            sp: (kstack_top as u64) & !0xFu64,
            tpidr_el0: 0,
            fpsimd: FpSimdState::ZERO,
        }
    }
}

/// AArch64 FP/SIMD (NEON) register bank for user context switching and signal frames (528B, 16B-aligned).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FpSimdState {
    pub vregs: [u128; 32],
    pub fpsr: u32,
    pub fpcr: u32,
    pub _pad: u64,
}

const _: () = assert!(core::mem::offset_of!(FpSimdState, vregs) == 0x000);
const _: () = assert!(core::mem::offset_of!(FpSimdState, fpsr) == 0x200);
const _: () = assert!(core::mem::offset_of!(FpSimdState, fpcr) == 0x204);
const _: () = assert!(core::mem::size_of::<FpSimdState>() == 0x210);

impl FpSimdState {
    pub const ZERO: Self = Self {
        vregs: [0; 32],
        fpsr: 0,
        fpcr: 0,
        _pad: 0,
    };
}

impl Default for FpSimdState {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Save live hardware AArch64 FP/SIMD registers (`q0..q31`, `fpsr`, `fpcr`) into `state`.
///
/// # Safety
/// `state` must be a valid, 16-byte-aligned pointer and `CPACR_EL1.FPEN` must be enabled.
pub unsafe fn save_fpsimd(state: *mut FpSimdState) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn __aarch64_save_fpsimd(state: *mut FpSimdState);
        }
        __aarch64_save_fpsimd(state);
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = state;
    }
}

/// Restore hardware AArch64 FP/SIMD registers (`q0..q31`, `fpsr`, `fpcr`) from `state`.
///
/// # Safety
/// `state` must be a valid, 16-byte-aligned pointer and `CPACR_EL1.FPEN` must be enabled.
pub unsafe fn restore_fpsimd(state: *const FpSimdState) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn __aarch64_restore_fpsimd(state: *const FpSimdState);
        }
        __aarch64_restore_fpsimd(state);
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = state;
    }
}

// =============================================================================
// Exception Table (`__ex_table`) Lookup
// =============================================================================

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct ExTableEntry {
    fault_pc: u64,
    fixup_pc: u64,
}

/// Look up a faulting kernel PC in `__ex_table`, returning the fixup PC if registered.
#[inline]
pub fn lookup_ex_table(fault_pc: u64) -> Option<u64> {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        extern "C" {
            static __start___ex_table: ExTableEntry;
            static __stop___ex_table: ExTableEntry;
        }
        let start = core::ptr::addr_of!(__start___ex_table) as usize;
        let stop = core::ptr::addr_of!(__stop___ex_table) as usize;
        if stop <= start {
            return None;
        }
        let count = (stop - start) / core::mem::size_of::<ExTableEntry>();
        let entries = core::slice::from_raw_parts(start as *const ExTableEntry, count);
        for e in entries {
            if e.fault_pc == fault_pc {
                return Some(e.fixup_pc);
            }
        }
        None
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = fault_pc;
        None
    }
}

// =============================================================================
// ESR_EL1 Decoding & Rust Trap Dispatchers
// =============================================================================

/// Decode `ESR_EL1` + `FAR_EL1` into an architecture-neutral [`PageFaultInfo`].
#[inline]
pub const fn decode_page_fault(esr: u64, far: u64, is_user: bool) -> PageFaultInfo {
    let ec = (esr >> 26) & 0x3F;
    let iss = esr & 0x01FF_FFFF;
    let is_exec = ec == EC_IABT_EL0 || ec == EC_IABT_EL1;
    let is_write = !is_exec && ((iss >> 6) & 1) != 0;
    // DFSC/IFSC [5:0]:
    //   0x04..=0x07 -> Translation fault (not present)
    //   0x08..=0x0B -> Access flag fault (present)
    //   0x0C..=0x0F -> Permission fault (present)
    let fsc_group = iss & 0x3C;
    let is_present = fsc_group == 0x08 || fsc_group == 0x0C;
    PageFaultInfo {
        fault_addr: VirtAddr::new(far),
        is_write,
        is_exec,
        is_user,
        is_present,
    }
}

// --- Linux `siginfo_t.si_code` constants (include/uapi/asm-generic/siginfo.h) ---
pub const SI_USER: i32 = 0;
pub const SI_KERNEL: i32 = 0x80;
pub const SEGV_MAPERR: i32 = 1;
pub const SEGV_ACCERR: i32 = 2;
pub const BUS_ADRALN: i32 = 1;
pub const BUS_ADRERR: i32 = 2;
pub const ILL_ILLOPC: i32 = 1;
pub const FPE_FLTINV: i32 = 7;
pub const TRAP_BRKPT: i32 = 1;
pub const TRAP_TRACE: i32 = 2;

/// Infer default `(si_code, si_addr)` from an [`Aarch64TrapFrame`] when delivering a fault signal.
#[inline]
pub const fn infer_fault_siginfo(frame: &Aarch64TrapFrame, sig_nr: u32) -> (i32, u64) {
    let ec = (frame.esr >> 26) & 0x3F;
    match sig_nr {
        sig::SIGSEGV => {
            if ec == EC_IABT_EL0 || ec == EC_DABT_EL0 || ec == EC_IABT_EL1 || ec == EC_DABT_EL1 {
                let info = decode_page_fault(frame.esr, frame.far, true);
                let code = if info.is_present { SEGV_ACCERR } else { SEGV_MAPERR };
                (code, frame.far)
            } else {
                (SEGV_MAPERR, frame.far)
            }
        }
        sig::SIGBUS => {
            if ec == EC_PC_ALIGN {
                (BUS_ADRALN, frame.elr)
            } else if ec == EC_SP_ALIGN {
                (BUS_ADRALN, frame.sp)
            } else {
                (BUS_ADRERR, if frame.far != 0 { frame.far } else { frame.elr })
            }
        }
        sig::SIGILL => (ILL_ILLOPC, frame.elr),
        sig::SIGFPE => (FPE_FLTINV, frame.elr),
        sig::SIGTRAP => {
            let code = if ec == EC_SWSTEP_EL0 { TRAP_TRACE } else { TRAP_BRKPT };
            (code, frame.elr)
        }
        _ => (SI_USER, 0),
    }
}

/// Deliver a synchronous hardware-fault signal (`SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE`/`SIGTRAP`)
/// with exact `(si_code, si_addr)` metadata to the current EL0 task. Gives
/// `KernelServices::on_user_return` the first chance to redirect `frame` into a registered user
/// signal handler (or apply `SIG_DFL` termination); if the signal was ignored/masked or no
/// user-return hook is active so `frame.elr` was not redirected, forces task termination so the
/// faulting instruction cannot infinite-loop.
fn deliver_sync_user_signal(frame: &mut Aarch64TrapFrame, sig_nr: u32, si_code: i32, si_addr: u64) {
    let orig_elr = frame.elr;
    let orig_sp = frame.sp;
    // Record canonical fault address in `frame.far` so `sigcontext.fault_address` & `siginfo.si_addr`
    // match even for exceptions (PC/SP align, BRK, ILL, FPE) where hardware `FAR_EL1` is UNKNOWN.
    frame.far = si_addr;
    if let Some(sched) = KernelServices::sched() {
        let tid = sched.current_tid();
        let _ = sched.send_signal_tid_info(tid, sig_nr, si_code, si_addr);
        KernelServices::on_user_return(frame);
        if frame.elr != orig_elr || frame.sp != orig_sp {
            return;
        }
        KernelServices::on_process_exit(sched.current_pid());
        sched.exit_group(128 + sig_nr as i32);
    }
    panic!("unhandled EL0 fault (signal {}) without scheduler", sig_nr);
}

/// EL0 (64-bit userspace) synchronous exception handler (`SVC #0`, page faults, FP, BRK, etc.).
#[no_mangle]
pub extern "C" fn aarch64_el0_sync(frame: &mut Aarch64TrapFrame) {
    let ec = (frame.esr >> 26) & 0x3F;

    match ec {
        EC_SVC64 => {
            // Unmask IRQs while servicing potentially blocking syscalls and user-return work.
            crate::smp::irq_enable();
            KernelServices::dispatch_syscall(frame);
            KernelServices::on_user_return(frame);
            let _ = crate::smp::irq_save_disable();
        }
        EC_IABT_EL0 | EC_DABT_EL0 => {
            crate::smp::irq_enable();
            let info = decode_page_fault(frame.esr, frame.far, true);
            if KernelServices::dispatch_page_fault(info).is_err() {
                let si_code = if info.is_present { SEGV_ACCERR } else { SEGV_MAPERR };
                deliver_sync_user_signal(frame, sig::SIGSEGV, si_code, frame.far);
            } else {
                KernelServices::on_user_return(frame);
            }
            let _ = crate::smp::irq_save_disable();
        }
        EC_FP_SIMD => {
            // Ensure EL0 FP/SIMD access is enabled and retry instruction.
            #[cfg(all(target_arch = "aarch64", target_os = "none"))]
            unsafe {
                core::arch::asm!(
                    "mov {t}, #(3 << 20)",
                    "msr cpacr_el1, {t}",
                    "isb",
                    t = out(reg) _,
                    options(nomem, nostack, preserves_flags)
                );
            }
            crate::smp::irq_enable();
            KernelServices::on_user_return(frame);
            let _ = crate::smp::irq_save_disable();
        }
        EC_BRK64 => {
            crate::smp::irq_enable();
            deliver_sync_user_signal(frame, sig::SIGTRAP, TRAP_BRKPT, frame.elr);
            let _ = crate::smp::irq_save_disable();
        }
        EC_SWSTEP_EL0 => {
            crate::smp::irq_enable();
            deliver_sync_user_signal(frame, sig::SIGTRAP, TRAP_TRACE, frame.elr);
            let _ = crate::smp::irq_save_disable();
        }
        EC_PC_ALIGN => {
            crate::smp::irq_enable();
            deliver_sync_user_signal(frame, sig::SIGBUS, BUS_ADRALN, frame.elr);
            let _ = crate::smp::irq_save_disable();
        }
        EC_SP_ALIGN => {
            crate::smp::irq_enable();
            deliver_sync_user_signal(frame, sig::SIGBUS, BUS_ADRALN, frame.sp);
            let _ = crate::smp::irq_save_disable();
        }
        EC_FP64 => {
            crate::smp::irq_enable();
            deliver_sync_user_signal(frame, sig::SIGFPE, FPE_FLTINV, frame.elr);
            let _ = crate::smp::irq_save_disable();
        }
        EC_UNKNOWN | EC_ILLEGAL_STATE | EC_SYSREG => {
            crate::smp::irq_enable();
            deliver_sync_user_signal(frame, sig::SIGILL, ILL_ILLOPC, frame.elr);
            let _ = crate::smp::irq_save_disable();
        }
        _ => {
            r20_core::kerror!(
                "EL0 unhandled sync: EC={:#x} ESR={:#x} FAR={:#x} ELR={:#x}",
                ec,
                frame.esr,
                frame.far,
                frame.elr
            );
            crate::smp::irq_enable();
            deliver_sync_user_signal(frame, sig::SIGSEGV, SEGV_MAPERR, frame.far);
            let _ = crate::smp::irq_save_disable();
        }
    }
}

/// EL1h (kernel-mode) synchronous exception handler: `__ex_table`-gated usercopy fault -> fixup -> panic.
#[no_mangle]
pub extern "C" fn aarch64_el1_sync(frame: &mut Aarch64TrapFrame) {
    let ec = (frame.esr >> 26) & 0x3F;

    if ec == EC_FP_SIMD {
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        unsafe {
            core::arch::asm!(
                "mov {t}, #(3 << 20)",
                "msr cpacr_el1, {t}",
                "isb",
                t = out(reg) _,
                options(nomem, nostack, preserves_flags)
            );
        }
        return;
    }

    // Only treat EL1 low-VA aborts as usercopy faults when `frame.elr` is explicitly registered
    // in `__ex_table`; genuine kernel null/low-pointer bugs panic immediately.
    if let Some(fixup_pc) = lookup_ex_table(frame.elr) {
        if ec == EC_DABT_EL1 && frame.far < USER_VA_LIMIT {
            let irqs_were_enabled = (frame.spsr & (1 << 7)) == 0;
            if irqs_were_enabled {
                crate::smp::irq_enable();
            }
            let info = decode_page_fault(frame.esr, frame.far, false);
            let resolved = KernelServices::dispatch_page_fault(info).is_ok();
            if irqs_were_enabled {
                let _ = crate::smp::irq_save_disable();
            }
            if resolved {
                return;
            }
        }
        frame.elr = fixup_pc;
        return;
    }

    panic!(
        "EL1 fatal sync exception: EC={:#x} ESR={:#018x} FAR={:#018x} ELR={:#018x} SP={:#018x} SPSR={:#x}",
        ec, frame.esr, frame.far, frame.elr, frame.sp, frame.spsr
    );
}

/// IRQ dispatcher invoked from both EL1h and EL0_64 IRQ vectors.
#[no_mangle]
pub extern "C" fn aarch64_irq_handler(frame: &mut Aarch64TrapFrame) {
    crate::gic::handle_irq();
    if frame.is_user() {
        crate::smp::irq_enable();
        KernelServices::on_user_return(frame);
        let _ = crate::smp::irq_save_disable();
    }
}

/// FIQ dispatcher (routes through GICv2 handler if ever asserted).
#[no_mangle]
pub extern "C" fn aarch64_fiq_handler(frame: &mut Aarch64TrapFrame) {
    crate::gic::handle_irq();
    if frame.is_user() {
        crate::smp::irq_enable();
        KernelServices::on_user_return(frame);
        let _ = crate::smp::irq_save_disable();
    }
}

/// SError dispatcher.
#[no_mangle]
pub extern "C" fn aarch64_serror_handler(frame: &mut Aarch64TrapFrame) {
    if frame.is_user() {
        crate::smp::irq_enable();
        deliver_sync_user_signal(frame, sig::SIGBUS, BUS_ADRERR, frame.elr);
        let _ = crate::smp::irq_save_disable();
        return;
    }
    panic!(
        "EL1 SError: ESR={:#018x} FAR={:#018x} ELR={:#018x} SP={:#018x}",
        frame.esr, frame.far, frame.elr, frame.sp
    );
}

/// Unhandled vector slot (SP0 or AArch32 EL0).
#[no_mangle]
pub extern "C" fn aarch64_unhandled_trap(frame: &mut Aarch64TrapFrame) {
    panic!(
        "Unhandled AArch64 vector: ESR={:#018x} FAR={:#018x} ELR={:#018x} SPSR={:#x}",
        frame.esr, frame.far, frame.elr, frame.spsr
    );
}

/// Install the 2 KiB-aligned EL1 vector table into `VBAR_EL1`.
pub fn install_vectors() {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        extern "C" {
            static __aarch64_vectors: u8;
        }
        let vbar = core::ptr::addr_of!(__aarch64_vectors) as u64;
        core::arch::asm!(
            "msr vbar_el1, {v}",
            "isb",
            v = in(reg) vbar,
            options(nomem, nostack, preserves_flags)
        );
    }
}

// =============================================================================
// Safe Usercopy Wrappers (`__ex_table` protected)
// =============================================================================

/// Validate that `[user_addr, user_addr + len)` lies strictly inside 48-bit user space.
#[inline]
pub const fn validate_user_range(user_addr: VirtAddr, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let start = user_addr.as_u64();
    if start == 0 || start >= USER_VA_LIMIT {
        return false;
    }
    match start.checked_add(len as u64) {
        Some(end) => end <= USER_VA_LIMIT,
        None => false,
    }
}

/// Safely copy `dst.len()` bytes from userspace `user_src` into kernel slice `dst`.
/// Uses unprivileged `ldtr`/`ldtrb` instructions backed by `__ex_table` fixups.
pub fn usercopy_from(dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize> {
    let len = dst.len();
    if len == 0 {
        return Ok(0);
    }
    if !validate_user_range(user_src, len) {
        return Err(Errno::EFAULT);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn __aarch64_copy_from_user(dst: *mut u8, src: *const u8, len: usize) -> usize;
        }
        // SAFETY: `dst` is a valid kernel slice of `len` bytes; `user_src` is range-checked and
        // every load from `user_src` is protected by an `__ex_table` entry.
        let rc = unsafe { __aarch64_copy_from_user(dst.as_mut_ptr(), user_src.as_ptr(), len) };
        if rc == 0 {
            Ok(len)
        } else {
            Err(Errno::EFAULT)
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = dst;
        Err(Errno::EFAULT)
    }
}

/// Safely copy `src.len()` bytes from kernel slice `src` into userspace `user_dst`.
/// Uses unprivileged `sttr`/`sttrb` instructions backed by `__ex_table` fixups.
pub fn usercopy_to(user_dst: VirtAddr, src: &[u8]) -> SysResult<usize> {
    let len = src.len();
    if len == 0 {
        return Ok(0);
    }
    if !validate_user_range(user_dst, len) {
        return Err(Errno::EFAULT);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn __aarch64_copy_to_user(dst: *mut u8, src: *const u8, len: usize) -> usize;
        }
        // SAFETY: `src` is a valid kernel slice of `len` bytes; `user_dst` is range-checked and
        // every store to `user_dst` is protected by an `__ex_table` entry.
        let rc = unsafe { __aarch64_copy_to_user(user_dst.as_mut_ptr(), src.as_ptr(), len) };
        if rc == 0 {
            Ok(len)
        } else {
            Err(Errno::EFAULT)
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = src;
        Err(Errno::EFAULT)
    }
}

// =============================================================================
// Context Switch & User-Mode Entry (`ERET`)
// =============================================================================

/// Save callee-saved kernel registers (`x19..=x30`, `sp`, `tpidr_el0`) into `prev`
/// and restore them from `next`, resuming execution at `next.x30`.
///
/// # Safety
/// Both `prev` and `next` must point to valid [`CpuContext`] instances with valid kernel stacks.
pub unsafe fn switch_context(prev: *mut CpuContext, next: *const CpuContext) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn __aarch64_switch_context(prev: *mut CpuContext, next: *const CpuContext);
        }
        __aarch64_switch_context(prev, next);
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = (prev, next);
    }
}

/// Drop to EL0 userspace restoring the full register set from `frame` and executing `eret`.
///
/// # Safety
/// `frame` must point to a valid [`Aarch64TrapFrame`] with a valid user `elr` and `sp`.
pub unsafe fn enter_user(frame: *const Aarch64TrapFrame) -> ! {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn __aarch64_enter_user(frame: *const Aarch64TrapFrame) -> !;
        }
        __aarch64_enter_user(frame)
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = frame;
        loop {
            core::hint::spin_loop();
        }
    }
}

/// Reset `SP_EL1` to `kstack_top` and drop to EL0 userspace from `frame` via `eret`.
///
/// # Safety
/// `frame` must be readable and `kstack_top` must be a valid 16-byte-aligned kernel stack top.
pub unsafe fn enter_user_with_kstack(frame: *const Aarch64TrapFrame, kstack_top: u64) -> ! {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn __aarch64_enter_user_kstack(frame: *const Aarch64TrapFrame, kstack_top: u64) -> !;
        }
        __aarch64_enter_user_kstack(frame, kstack_top & !0xFu64)
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = (frame, kstack_top);
        loop {
            core::hint::spin_loop();
        }
    }
}

/// Convenience helper entering EL0 userspace directly from portable [`TrapRegs`] and `kstack_top`.
///
/// # Safety
/// `regs.ip` and `regs.sp` must point to valid mapped user code/stack and `kstack_top` must be
/// a valid 16-byte-aligned kernel stack top.
pub unsafe fn enter_user_regs(regs: &TrapRegs, kstack_top: u64) -> ! {
    let mut frame = Aarch64TrapFrame::new_user(
        VirtAddr::new(regs.ip as u64),
        VirtAddr::new(regs.sp as u64),
        regs.tls,
    );
    frame.x[0] = regs.ret as u64;
    frame.spsr = (regs.flags as u64) & USER_SPSR_MASK;
    enter_user_with_kstack(&frame, kstack_top)
}

// =============================================================================
// Linux AArch64 Signal Frame & `rt_sigreturn` Helpers
// =============================================================================

/// Linux `siginfo_t` (128 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub _pad: i32,
    pub _fields: [u8; 112],
}

impl Default for SigInfo {
    fn default() -> Self {
        Self {
            si_signo: 0,
            si_errno: 0,
            si_code: 0,
            _pad: 0,
            _fields: [0; 112],
        }
    }
}

impl SigInfo {
    /// Return `true` for synchronous hardware fault signals carrying `si_addr` at offset `+0x10`.
    #[inline]
    pub const fn is_fault_signal(sig_nr: u32) -> bool {
        matches!(
            sig_nr,
            sig::SIGSEGV | sig::SIGBUS | sig::SIGILL | sig::SIGFPE | sig::SIGTRAP
        )
    }

    /// Write Linux `siginfo_t._sifields._sigfault._addr` (`si_addr`) at struct offset `0x10..0x18`.
    #[inline]
    pub fn set_fault_addr(&mut self, addr: u64) {
        self._fields[0..8].copy_from_slice(&addr.to_le_bytes());
    }

    /// Read Linux `siginfo_t._sifields._sigfault._addr` (`si_addr`) from offset `0x10..0x18`.
    #[inline]
    pub fn fault_addr(&self) -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&self._fields[0..8]);
        u64::from_le_bytes(b)
    }

    /// Write Linux `siginfo_t._sifields._kill.{_pid, _uid}` at struct offset `0x10..0x18`.
    #[inline]
    pub fn set_kill_sender(&mut self, pid: i32, uid: u32) {
        self._fields[0..4].copy_from_slice(&pid.to_le_bytes());
        self._fields[4..8].copy_from_slice(&uid.to_le_bytes());
    }

    /// Read Linux `siginfo_t._sifields._kill.{_pid, _uid}` from offset `0x10..0x18`.
    #[inline]
    pub fn kill_sender(&self) -> (i32, u32) {
        let mut pb = [0u8; 4];
        let mut ub = [0u8; 4];
        pb.copy_from_slice(&self._fields[0..4]);
        ub.copy_from_slice(&self._fields[4..8]);
        (i32::from_le_bytes(pb), u32::from_le_bytes(ub))
    }
}

/// Linux `stack_t` (24 bytes on 64-bit).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct StackT {
    pub ss_sp: u64,
    pub ss_flags: i32,
    pub _pad: i32,
    pub ss_size: u64,
}

/// Linux AArch64 `struct sigcontext` (`arch/arm64/include/uapi/asm/sigcontext.h`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct SigContext {
    pub fault_address: u64,
    pub regs: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub pstate: u64,
    pub _pad: u64,
    pub reserved: [u8; 4096],
}

impl Default for SigContext {
    fn default() -> Self {
        Self {
            fault_address: 0,
            regs: [0; 31],
            sp: 0,
            pc: 0,
            pstate: 0,
            _pad: 0,
            reserved: [0; 4096],
        }
    }
}

/// Linux AArch64 `struct ucontext` (`uc_mcontext` starts at offset `0xB0`, zero implicit padding).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct UContext {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: StackT,
    /// 1024-bit Linux `sigset_t` field (low 64 bits hold signals 1..=64).
    pub uc_sigmask: [u64; 16],
    /// Explicit zero-initialized alignment padding before 16-byte-aligned `uc_mcontext`.
    pub _pad_mcontext: u64,
    pub uc_mcontext: SigContext,
}

impl Default for UContext {
    fn default() -> Self {
        Self {
            uc_flags: 0,
            uc_link: 0,
            uc_stack: StackT::default(),
            uc_sigmask: [0; 16],
            _pad_mcontext: 0,
            uc_mcontext: SigContext::default(),
        }
    }
}

/// Linux AArch64 `rt_sigframe` pushed onto the 16-byte-aligned user stack.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default)]
pub struct RtSigFrame {
    pub info: SigInfo,
    pub uc: UContext,
}

const _: () = assert!(core::mem::size_of::<SigInfo>() == 128);
const _: () = assert!(core::mem::size_of::<StackT>() == 24);
const _: () = assert!(core::mem::offset_of!(SigContext, sp) == 0x100);
const _: () = assert!(core::mem::offset_of!(SigContext, pc) == 0x108);
const _: () = assert!(core::mem::offset_of!(SigContext, pstate) == 0x110);
const _: () = assert!(core::mem::offset_of!(SigContext, reserved) == 0x120);
const _: () = assert!(core::mem::size_of::<SigContext>() == 0x120 + 4096);
const _: () = assert!(core::mem::offset_of!(UContext, _pad_mcontext) == 0xA8);
const _: () = assert!(core::mem::offset_of!(UContext, uc_mcontext) == 0xB0);
const _: () = assert!(core::mem::size_of::<UContext>() == 0xB0 + core::mem::size_of::<SigContext>());
const _: () = assert!(core::mem::size_of::<RtSigFrame>() == 128 + core::mem::size_of::<UContext>());
const _: () = assert!(core::mem::align_of::<RtSigFrame>() == 16);

/// Linux AArch64 `FPSIMD_MAGIC` header value inside `sigcontext.__reserved`.
pub const FPSIMD_MAGIC: u32 = 0x4650_8001;
/// Size of Linux AArch64 `struct fpsimd_context` (`head(8) + fpsr(4) + fpcr(4) + vregs(512)`).
pub const FPSIMD_CTX_SIZE: u32 = 528;

/// Encode [`FpSimdState`] as a standard Linux AArch64 `fpsimd_context` record inside `sc.reserved`.
pub fn encode_fpsimd_into_sigcontext(sc: &mut SigContext, fp: &FpSimdState) {
    let r = &mut sc.reserved;
    r[0..4].copy_from_slice(&FPSIMD_MAGIC.to_le_bytes());
    r[4..8].copy_from_slice(&FPSIMD_CTX_SIZE.to_le_bytes());
    r[8..12].copy_from_slice(&fp.fpsr.to_le_bytes());
    r[12..16].copy_from_slice(&fp.fpcr.to_le_bytes());
    for (i, v) in fp.vregs.iter().enumerate() {
        let off = 16 + i * 16;
        r[off..off + 16].copy_from_slice(&v.to_le_bytes());
    }
    // End-of-records terminator `_aarch64_ctx { magic: 0, size: 0 }`.
    r[528..536].fill(0);
}

/// Extract [`FpSimdState`] from a Linux AArch64 `fpsimd_context` record in `sc.reserved`, if present.
pub fn decode_fpsimd_from_sigcontext(sc: &SigContext) -> Option<FpSimdState> {
    let r = &sc.reserved;
    let mut off = 0usize;
    while off + 8 <= r.len() {
        let magic = u32::from_le_bytes([r[off], r[off + 1], r[off + 2], r[off + 3]]);
        let size = u32::from_le_bytes([r[off + 4], r[off + 5], r[off + 6], r[off + 7]]) as usize;
        if magic == 0 && size == 0 {
            break;
        }
        if size < 8 || (size & 0xF) != 0 || off.checked_add(size).map_or(true, |e| e > r.len()) {
            break;
        }
        if magic == FPSIMD_MAGIC && size >= FPSIMD_CTX_SIZE as usize {
            let mut fp = FpSimdState::ZERO;
            fp.fpsr = u32::from_le_bytes([r[off + 8], r[off + 9], r[off + 10], r[off + 11]]);
            fp.fpcr = u32::from_le_bytes([r[off + 12], r[off + 13], r[off + 14], r[off + 15]]);
            for i in 0..32 {
                let vo = off + 16 + i * 16;
                let mut b = [0u8; 16];
                b.copy_from_slice(&r[vo..vo + 16]);
                fp.vregs[i] = u128::from_le_bytes(b);
            }
            return Some(fp);
        }
        off += size;
    }
    None
}

/// Build an [`RtSigFrame`] snapshot with explicit `siginfo_t` metadata (`si_code`, `si_addr`,
/// `si_pid`, `si_uid`) for `SA_SIGINFO` signal handlers.
pub fn build_rt_sigframe_with_info(
    frame: &Aarch64TrapFrame,
    sig_nr: u32,
    old_mask: SignalSet,
    si_code: i32,
    si_addr: u64,
    si_pid: i32,
    si_uid: u32,
) -> RtSigFrame {
    let mut rt = RtSigFrame::default();
    rt.info.si_signo = sig_nr as i32;
    rt.info.si_code = si_code;
    if SigInfo::is_fault_signal(sig_nr) && si_code > 0 {
        rt.info.set_fault_addr(si_addr);
        rt.uc.uc_mcontext.fault_address = si_addr;
    } else {
        rt.info.set_kill_sender(si_pid, si_uid);
        rt.uc.uc_mcontext.fault_address = frame.far;
    }
    rt.uc.uc_sigmask[0] = old_mask.bits();
    rt.uc.uc_mcontext.regs = frame.x;
    rt.uc.uc_mcontext.sp = frame.sp;
    rt.uc.uc_mcontext.pc = frame.elr;
    rt.uc.uc_mcontext.pstate = frame.spsr & USER_SPSR_MASK;
    rt
}

/// Build an [`RtSigFrame`] snapshot from `frame`, `sig_nr`, and `old_mask`, automatically
/// populating `si_code` & `si_addr` from `frame.esr`/`frame.far` for synchronous fault signals.
pub fn build_rt_sigframe(
    frame: &Aarch64TrapFrame,
    sig_nr: u32,
    old_mask: SignalSet,
) -> RtSigFrame {
    let (si_code, si_addr) = infer_fault_siginfo(frame, sig_nr);
    build_rt_sigframe_with_info(frame, sig_nr, old_mask, si_code, si_addr, 0, 0)
}

/// Apply a previously saved [`RtSigFrame`] back onto `frame`, sanitizing `SPSR_EL1`
/// so userspace cannot forge EL1 privileges or mask interrupts, and return the saved signal mask.
pub fn apply_rt_sigframe(frame: &mut Aarch64TrapFrame, rt: &RtSigFrame) -> SignalSet {
    frame.x = rt.uc.uc_mcontext.regs;
    frame.sp = rt.uc.uc_mcontext.sp;
    frame.elr = rt.uc.uc_mcontext.pc;
    // Security: ONLY allow EL0 NZCV condition flags [31:28]; force EL0t with DAIF unmasked.
    frame.spsr = rt.uc.uc_mcontext.pstate & USER_SPSR_MASK;
    SignalSet(rt.uc.uc_sigmask[0])
}

/// Push a Linux AArch64 `rt_sigframe` with explicit `SA_SIGINFO` fields and live `fpsimd_context`
/// onto the user stack and redirect `frame` to `action.handler`.
pub fn setup_signal_frame_with_info(
    frame: &mut Aarch64TrapFrame,
    sig_nr: u32,
    action: &SigAction,
    old_mask: SignalSet,
    vdso_sigreturn_va: u64,
    si_code: i32,
    si_addr: u64,
    si_pid: i32,
    si_uid: u32,
) -> SysResult<()> {
    let frame_size = core::mem::size_of::<RtSigFrame>() as u64;
    let new_sp = frame
        .sp
        .checked_sub(frame_size)
        .ok_or(Errno::EFAULT)?
        & !0xFu64;

    let mut rt = build_rt_sigframe_with_info(
        frame, sig_nr, old_mask, si_code, si_addr, si_pid, si_uid,
    );
    let mut fp = FpSimdState::ZERO;
    // SAFETY: `fp` is a valid 16-byte-aligned stack local and `CPACR_EL1.FPEN=3` is active on all CPUs.
    unsafe { save_fpsimd(&mut fp) };
    encode_fpsimd_into_sigcontext(&mut rt.uc.uc_mcontext, &fp);

    // SAFETY: `RtSigFrame` is `#[repr(C)]` plain data with zero implicit padding bytes.
    let bytes = unsafe {
        core::slice::from_raw_parts(
            (&rt as *const RtSigFrame) as *const u8,
            core::mem::size_of::<RtSigFrame>(),
        )
    };
    usercopy_to(VirtAddr::new(new_sp), bytes)?;

    let restorer = if (action.flags & SA_RESTORER) != 0 && action.restorer != 0 {
        action.restorer as u64
    } else {
        vdso_sigreturn_va
    };

    // Linux AArch64 signal handler ABI: x0 = sig, x1 = &siginfo, x2 = &ucontext, x30 = restorer.
    frame.x[0] = sig_nr as u64;
    frame.x[1] = new_sp + core::mem::offset_of!(RtSigFrame, info) as u64;
    frame.x[2] = new_sp + core::mem::offset_of!(RtSigFrame, uc) as u64;
    frame.x[30] = restorer;
    frame.sp = new_sp;
    frame.elr = action.handler as u64;
    frame.spsr &= USER_SPSR_MASK;
    Ok(())
}

/// Push a Linux AArch64 `rt_sigframe` (including live `fpsimd_context` and `SA_SIGINFO` metadata)
/// onto the user stack and redirect `frame` to `action.handler`.
///
/// `vdso_sigreturn_va` is used as `LR` (`x30`) when `SA_RESTORER` is not set (e.g.
/// `vdso_base + vdso::VDSO_OFFSETS.rt_sigreturn`).
pub fn setup_signal_frame(
    frame: &mut Aarch64TrapFrame,
    sig_nr: u32,
    action: &SigAction,
    old_mask: SignalSet,
    vdso_sigreturn_va: u64,
) -> SysResult<()> {
    let (si_code, si_addr, si_pid, si_uid) = KernelServices::sched()
        .and_then(|s| s.take_fault_siginfo())
        .filter(|&(s, _, _, _, _)| s == sig_nr)
        .map(|(_, code, addr, pid, uid)| (code, addr, pid, uid))
        .unwrap_or_else(|| {
            let (code, addr) = infer_fault_siginfo(frame, sig_nr);
            (code, addr, 0, 0)
        });
    setup_signal_frame_with_info(
        frame,
        sig_nr,
        action,
        old_mask,
        vdso_sigreturn_va,
        si_code,
        si_addr,
        si_pid,
        si_uid,
    )
}

/// Restore user register context (and `fpsimd_context` if present) from the `rt_sigframe`
/// at `frame.sp` (`rt_sigreturn` syscall).
pub fn restore_signal_frame(frame: &mut Aarch64TrapFrame) -> SysResult<SignalSet> {
    let mut rt = RtSigFrame::default();
    // SAFETY: `RtSigFrame` is `#[repr(C)]` plain data with zero implicit padding bytes.
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(
            (&mut rt as *mut RtSigFrame) as *mut u8,
            core::mem::size_of::<RtSigFrame>(),
        )
    };
    usercopy_from(bytes, VirtAddr::new(frame.sp))?;
    if let Some(fp) = decode_fpsimd_from_sigcontext(&rt.uc.uc_mcontext) {
        // SAFETY: `fp` is a valid 16-byte-aligned stack local and `CPACR_EL1.FPEN=3` is active.
        unsafe { restore_fpsimd(&fp) };
    }
    Ok(apply_rt_sigframe(frame, &rt))
}

// =============================================================================
// Bare-Metal AArch64 Assembly: Vector Table, Usercopy, Context Switch, ERET
// =============================================================================

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
core::arch::global_asm!(
    r#"
.section .text, "ax"

// --- Trap save/restore macros (frame size = 0x130 bytes) ---

.macro SAVE_EL1_FRAME
    sub     sp, sp, #0x130
    stp     x0,  x1,  [sp, #0x00]
    stp     x2,  x3,  [sp, #0x10]
    stp     x4,  x5,  [sp, #0x20]
    stp     x6,  x7,  [sp, #0x30]
    stp     x8,  x9,  [sp, #0x40]
    stp     x10, x11, [sp, #0x50]
    stp     x12, x13, [sp, #0x60]
    stp     x14, x15, [sp, #0x70]
    stp     x16, x17, [sp, #0x80]
    stp     x18, x19, [sp, #0x90]
    stp     x20, x21, [sp, #0xa0]
    stp     x22, x23, [sp, #0xb0]
    stp     x24, x25, [sp, #0xc0]
    stp     x26, x27, [sp, #0xd0]
    stp     x28, x29, [sp, #0xe0]
    add     x9,  sp,  #0x130
    stp     x30, x9,  [sp, #0xf0]
    mrs     x10, elr_el1
    mrs     x11, spsr_el1
    stp     x10, x11, [sp, #0x100]
    mrs     x12, tpidr_el0
    mrs     x13, esr_el1
    stp     x12, x13, [sp, #0x110]
    mrs     x14, far_el1
    stp     x14, x0,  [sp, #0x120]
.endm

.macro RESTORE_EL1_FRAME_AND_ERET
    msr     daifset, #0x2
    ldp     x10, x11, [sp, #0x100]
    msr     elr_el1, x10
    msr     spsr_el1, x11
    ldr     x30, [sp, #0xf0]
    ldp     x28, x29, [sp, #0xe0]
    ldp     x26, x27, [sp, #0xd0]
    ldp     x24, x25, [sp, #0xc0]
    ldp     x22, x23, [sp, #0xb0]
    ldp     x20, x21, [sp, #0xa0]
    ldp     x18, x19, [sp, #0x90]
    ldp     x16, x17, [sp, #0x80]
    ldp     x14, x15, [sp, #0x70]
    ldp     x12, x13, [sp, #0x60]
    ldp     x10, x11, [sp, #0x50]
    ldp     x8,  x9,  [sp, #0x40]
    ldp     x6,  x7,  [sp, #0x30]
    ldp     x4,  x5,  [sp, #0x20]
    ldp     x2,  x3,  [sp, #0x10]
    ldp     x0,  x1,  [sp, #0x00]
    add     sp,  sp,  #0x130
    eret
.endm

.macro SAVE_EL0_FRAME
    sub     sp, sp, #0x130
    stp     x0,  x1,  [sp, #0x00]
    stp     x2,  x3,  [sp, #0x10]
    stp     x4,  x5,  [sp, #0x20]
    stp     x6,  x7,  [sp, #0x30]
    stp     x8,  x9,  [sp, #0x40]
    stp     x10, x11, [sp, #0x50]
    stp     x12, x13, [sp, #0x60]
    stp     x14, x15, [sp, #0x70]
    stp     x16, x17, [sp, #0x80]
    stp     x18, x19, [sp, #0x90]
    stp     x20, x21, [sp, #0xa0]
    stp     x22, x23, [sp, #0xb0]
    stp     x24, x25, [sp, #0xc0]
    stp     x26, x27, [sp, #0xd0]
    stp     x28, x29, [sp, #0xe0]
    mrs     x9,  sp_el0
    stp     x30, x9,  [sp, #0xf0]
    mrs     x10, elr_el1
    mrs     x11, spsr_el1
    stp     x10, x11, [sp, #0x100]
    mrs     x12, tpidr_el0
    mrs     x13, esr_el1
    stp     x12, x13, [sp, #0x110]
    mrs     x14, far_el1
    stp     x14, x0,  [sp, #0x120]
.endm

.macro RESTORE_EL0_FRAME_AND_ERET
    msr     daifset, #0x2
    ldp     x10, x11, [sp, #0x100]
    msr     elr_el1, x10
    msr     spsr_el1, x11
    ldr     x12, [sp, #0x110]
    msr     tpidr_el0, x12
    ldp     x30, x9,  [sp, #0xf0]
    msr     sp_el0, x9
    ldp     x28, x29, [sp, #0xe0]
    ldp     x26, x27, [sp, #0xd0]
    ldp     x24, x25, [sp, #0xc0]
    ldp     x22, x23, [sp, #0xb0]
    ldp     x20, x21, [sp, #0xa0]
    ldp     x18, x19, [sp, #0x90]
    ldp     x16, x17, [sp, #0x80]
    ldp     x14, x15, [sp, #0x70]
    ldp     x12, x13, [sp, #0x60]
    ldp     x10, x11, [sp, #0x50]
    ldp     x8,  x9,  [sp, #0x40]
    ldp     x6,  x7,  [sp, #0x30]
    ldp     x4,  x5,  [sp, #0x20]
    ldp     x2,  x3,  [sp, #0x10]
    ldp     x0,  x1,  [sp, #0x00]
    add     sp,  sp,  #0x130
    eret
.endm

.macro VECTOR_SLOT target
    .balign 128
    b       \target
.endm

// --- 2 KiB-aligned EL1 Exception Vector Table ---

.balign 2048
.global __aarch64_vectors
__aarch64_vectors:
    // Group 0: Current EL with SP0 (unused; kernel runs EL1h)
    VECTOR_SLOT .Lvec_unhandled
    VECTOR_SLOT .Lvec_unhandled
    VECTOR_SLOT .Lvec_unhandled
    VECTOR_SLOT .Lvec_unhandled

    // Group 1: Current EL with SPx (EL1h)
    VECTOR_SLOT .Lvec_el1h_sync
    VECTOR_SLOT .Lvec_el1h_irq
    VECTOR_SLOT .Lvec_el1h_fiq
    VECTOR_SLOT .Lvec_el1h_serror

    // Group 2: Lower EL using AArch64 (EL0_64)
    VECTOR_SLOT .Lvec_el0_sync
    VECTOR_SLOT .Lvec_el0_irq
    VECTOR_SLOT .Lvec_el0_fiq
    VECTOR_SLOT .Lvec_el0_serror

    // Group 3: Lower EL using AArch32 (unsupported)
    VECTOR_SLOT .Lvec_unhandled
    VECTOR_SLOT .Lvec_unhandled
    VECTOR_SLOT .Lvec_unhandled
    VECTOR_SLOT .Lvec_unhandled
    .balign 128

.Lvec_el1h_sync:
    SAVE_EL1_FRAME
    mov     x0, sp
    bl      aarch64_el1_sync
    RESTORE_EL1_FRAME_AND_ERET

.Lvec_el1h_irq:
    SAVE_EL1_FRAME
    mov     x0, sp
    bl      aarch64_irq_handler
    RESTORE_EL1_FRAME_AND_ERET

.Lvec_el1h_fiq:
    SAVE_EL1_FRAME
    mov     x0, sp
    bl      aarch64_fiq_handler
    RESTORE_EL1_FRAME_AND_ERET

.Lvec_el1h_serror:
    SAVE_EL1_FRAME
    mov     x0, sp
    bl      aarch64_serror_handler
    RESTORE_EL1_FRAME_AND_ERET

.Lvec_el0_sync:
    SAVE_EL0_FRAME
    mov     x0, sp
    bl      aarch64_el0_sync
    RESTORE_EL0_FRAME_AND_ERET

.Lvec_el0_irq:
    SAVE_EL0_FRAME
    mov     x0, sp
    bl      aarch64_irq_handler
    RESTORE_EL0_FRAME_AND_ERET

.Lvec_el0_fiq:
    SAVE_EL0_FRAME
    mov     x0, sp
    bl      aarch64_fiq_handler
    RESTORE_EL0_FRAME_AND_ERET

.Lvec_el0_serror:
    SAVE_EL0_FRAME
    mov     x0, sp
    bl      aarch64_serror_handler
    RESTORE_EL0_FRAME_AND_ERET

.Lvec_unhandled:
    SAVE_EL1_FRAME
    mov     x0, sp
    bl      aarch64_unhandled_trap
    RESTORE_EL1_FRAME_AND_ERET

// --- Safe usercopy routines protected by `__ex_table` ---

// usize __aarch64_copy_from_user(dst=x0, user_src=x1, len=x2) -> 0 on success, non-zero on fault
.global __aarch64_copy_from_user
__aarch64_copy_from_user:
    cmp     x2, #8
    b.lo    .Lcfu_byte_loop
.Lcfu_word_loop:
100:
    ldtr    x3, [x1]
    str     x3, [x0], #8
    add     x1, x1, #8
    sub     x2, x2, #8
    cmp     x2, #8
    b.hs    .Lcfu_word_loop
.Lcfu_byte_loop:
    cbz     x2, .Lcfu_done
101:
    ldtrb   w3, [x1]
    strb    w3, [x0], #1
    add     x1, x1, #1
    sub     x2, x2, #1
    cbnz    x2, .Lcfu_byte_loop
.Lcfu_done:
    mov     x0, #0
    ret
.Lcfu_fault:
    mov     x0, x2
    cbnz    x0, 102f
    mov     x0, #1
102:
    ret

.pushsection __ex_table, "a"
    .balign 8
    .quad 100b
    .quad .Lcfu_fault
    .quad 101b
    .quad .Lcfu_fault
.popsection

// usize __aarch64_copy_to_user(user_dst=x0, src=x1, len=x2) -> 0 on success, non-zero on fault
.global __aarch64_copy_to_user
__aarch64_copy_to_user:
    cmp     x2, #8
    b.lo    .Lctu_byte_loop
.Lctu_word_loop:
    ldr     x3, [x1], #8
200:
    sttr    x3, [x0]
    add     x0, x0, #8
    sub     x2, x2, #8
    cmp     x2, #8
    b.hs    .Lctu_word_loop
.Lctu_byte_loop:
    cbz     x2, .Lctu_done
    ldrb    w3, [x1], #1
201:
    sttrb   w3, [x0]
    add     x0, x0, #1
    sub     x2, x2, #1
    cbnz    x2, .Lctu_byte_loop
.Lctu_done:
    mov     x0, #0
    ret
.Lctu_fault:
    mov     x0, x2
    cbnz    x0, 202f
    mov     x0, #1
202:
    ret

.pushsection __ex_table, "a"
    .balign 8
    .quad 200b
    .quad .Lctu_fault
    .quad 201b
    .quad .Lctu_fault
.popsection

// --- FP/SIMD (NEON) Save/Restore & Kernel Context Switch ---

.arch armv8-a+fp+simd

.global __aarch64_save_fpsimd
__aarch64_save_fpsimd:
    stp     q0,  q1,  [x0, #0x000]
    stp     q2,  q3,  [x0, #0x020]
    stp     q4,  q5,  [x0, #0x040]
    stp     q6,  q7,  [x0, #0x060]
    stp     q8,  q9,  [x0, #0x080]
    stp     q10, q11, [x0, #0x0a0]
    stp     q12, q13, [x0, #0x0c0]
    stp     q14, q15, [x0, #0x0e0]
    stp     q16, q17, [x0, #0x100]
    stp     q18, q19, [x0, #0x120]
    stp     q20, q21, [x0, #0x140]
    stp     q22, q23, [x0, #0x160]
    stp     q24, q25, [x0, #0x180]
    stp     q26, q27, [x0, #0x1a0]
    stp     q28, q29, [x0, #0x1c0]
    stp     q30, q31, [x0, #0x1e0]
    mrs     x9,  fpsr
    mrs     x10, fpcr
    str     w9,  [x0, #0x200]
    str     w10, [x0, #0x204]
    ret

.global __aarch64_restore_fpsimd
__aarch64_restore_fpsimd:
    ldp     q0,  q1,  [x0, #0x000]
    ldp     q2,  q3,  [x0, #0x020]
    ldp     q4,  q5,  [x0, #0x040]
    ldp     q6,  q7,  [x0, #0x060]
    ldp     q8,  q9,  [x0, #0x080]
    ldp     q10, q11, [x0, #0x0a0]
    ldp     q12, q13, [x0, #0x0c0]
    ldp     q14, q15, [x0, #0x0e0]
    ldp     q16, q17, [x0, #0x100]
    ldp     q18, q19, [x0, #0x120]
    ldp     q20, q21, [x0, #0x140]
    ldp     q22, q23, [x0, #0x160]
    ldp     q24, q25, [x0, #0x180]
    ldp     q26, q27, [x0, #0x1a0]
    ldp     q28, q29, [x0, #0x1c0]
    ldp     q30, q31, [x0, #0x1e0]
    ldr     w9,  [x0, #0x200]
    ldr     w10, [x0, #0x204]
    msr     fpsr, x9
    msr     fpcr, x10
    ret

// Kernel Context Switch (`switch_context(prev=x0, next=x1)`) including EL0 FP/SIMD bank
.global __aarch64_switch_context
__aarch64_switch_context:
    stp     x19, x20, [x0, #0x00]
    stp     x21, x22, [x0, #0x10]
    stp     x23, x24, [x0, #0x20]
    stp     x25, x26, [x0, #0x30]
    stp     x27, x28, [x0, #0x40]
    stp     x29, x30, [x0, #0x50]
    mov     x9,  sp
    mrs     x10, tpidr_el0
    stp     x9,  x10, [x0, #0x60]

    // Save EL0 FP/SIMD state at prev + 0x70
    add     x2,  x0,  #0x70
    stp     q0,  q1,  [x2, #0x000]
    stp     q2,  q3,  [x2, #0x020]
    stp     q4,  q5,  [x2, #0x040]
    stp     q6,  q7,  [x2, #0x060]
    stp     q8,  q9,  [x2, #0x080]
    stp     q10, q11, [x2, #0x0a0]
    stp     q12, q13, [x2, #0x0c0]
    stp     q14, q15, [x2, #0x0e0]
    stp     q16, q17, [x2, #0x100]
    stp     q18, q19, [x2, #0x120]
    stp     q20, q21, [x2, #0x140]
    stp     q22, q23, [x2, #0x160]
    stp     q24, q25, [x2, #0x180]
    stp     q26, q27, [x2, #0x1a0]
    stp     q28, q29, [x2, #0x1c0]
    stp     q30, q31, [x2, #0x1e0]
    mrs     x9,  fpsr
    mrs     x10, fpcr
    str     w9,  [x2, #0x200]
    str     w10, [x2, #0x204]

    // Restore next callee-saved GPRs, SP, TPIDR_EL0
    ldp     x19, x20, [x1, #0x00]
    ldp     x21, x22, [x1, #0x10]
    ldp     x23, x24, [x1, #0x20]
    ldp     x25, x26, [x1, #0x30]
    ldp     x27, x28, [x1, #0x40]
    ldp     x29, x30, [x1, #0x50]
    ldp     x9,  x10, [x1, #0x60]
    mov     sp,  x9
    msr     tpidr_el0, x10

    // Restore next EL0 FP/SIMD state at next + 0x70
    add     x2,  x1,  #0x70
    ldp     q0,  q1,  [x2, #0x000]
    ldp     q2,  q3,  [x2, #0x020]
    ldp     q4,  q5,  [x2, #0x040]
    ldp     q6,  q7,  [x2, #0x060]
    ldp     q8,  q9,  [x2, #0x080]
    ldp     q10, q11, [x2, #0x0a0]
    ldp     q12, q13, [x2, #0x0c0]
    ldp     q14, q15, [x2, #0x0e0]
    ldp     q16, q17, [x2, #0x100]
    ldp     q18, q19, [x2, #0x120]
    ldp     q20, q21, [x2, #0x140]
    ldp     q22, q23, [x2, #0x160]
    ldp     q24, q25, [x2, #0x180]
    ldp     q26, q27, [x2, #0x1a0]
    ldp     q28, q29, [x2, #0x1c0]
    ldp     q30, q31, [x2, #0x1e0]
    ldr     w9,  [x2, #0x200]
    ldr     w10, [x2, #0x204]
    msr     fpsr, x9
    msr     fpcr, x10
    isb
    ret

// --- Enter EL0 Userspace (`ERET`) ---

.global __aarch64_enter_user_kstack
__aarch64_enter_user_kstack:
    msr     daifset, #0xf
    mov     sp, x1
    b       .Lenter_user_common

.global __aarch64_enter_user
__aarch64_enter_user:
    msr     daifset, #0xf
.Lenter_user_common:
    ldp     x30, x9,  [x0, #0xf0]
    msr     sp_el0, x9
    ldp     x10, x11, [x0, #0x100]
    // Force EL0t AArch64 with interrupts unmasked (clear DAIF[9:6] and M[4:0] = 0x3df).
    mov     x12, #0x3df
    bic     x11, x11, x12
    msr     elr_el1, x10
    msr     spsr_el1, x11
    ldr     x12, [x0, #0x110]
    msr     tpidr_el0, x12
    ldp     x28, x29, [x0, #0xe0]
    ldp     x26, x27, [x0, #0xd0]
    ldp     x24, x25, [x0, #0xc0]
    ldp     x22, x23, [x0, #0xb0]
    ldp     x20, x21, [x0, #0xa0]
    ldp     x18, x19, [x0, #0x90]
    ldp     x16, x17, [x0, #0x80]
    ldp     x14, x15, [x0, #0x70]
    ldp     x12, x13, [x0, #0x60]
    ldp     x10, x11, [x0, #0x50]
    ldp     x8,  x9,  [x0, #0x40]
    ldp     x6,  x7,  [x0, #0x30]
    ldp     x4,  x5,  [x0, #0x20]
    ldp     x2,  x3,  [x0, #0x10]
    ldr     x1,  [x0, #0x08]
    ldr     x0,  [x0, #0x00]
    eret
"#
);
