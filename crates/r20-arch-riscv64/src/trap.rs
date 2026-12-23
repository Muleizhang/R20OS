//! RISC-V 64 trap entry (`stvec` + `sscratch` swap), `ECALL` syscall dispatch,
//! page-fault + `__ex_table` safe usercopy fixup, `switch_context`, `enter_user` (`SRET`),
//! and Linux `riscv64` RT signal frame / `rt_sigreturn` helpers.

use core::mem::{offset_of, size_of};
use core::sync::atomic::Ordering;

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{PageFaultInfo, TrapFrame, TrapRegs};
use r20_core::sched_iface::{sig, Pid, SigAction, SignalSet, SA_RESTORER, SIG_DFL, SIG_IGN};
use r20_core::services::KernelServices;

use crate::mm::{self, USER_VA_LIMIT};
use crate::plic::{
    self, IPI_RESCHED, IPI_STOP, SSTATUS_FS_INITIAL, SSTATUS_FS_MASK, SSTATUS_SIE, SSTATUS_SPIE,
    SSTATUS_SPP, SSTATUS_SUM,
};
use crate::sbi;

// --- RISC-V `scause` codes ---
pub const SCAUSE_INTERRUPT_BIT: usize = 1usize << (usize::BITS - 1);
pub const SCAUSE_CODE_MASK: usize = !SCAUSE_INTERRUPT_BIT;

pub const IRQ_S_SOFT: usize = 1;
pub const IRQ_S_TIMER: usize = 5;
pub const IRQ_S_EXT: usize = 9;

pub const EXC_INST_MISALIGNED: usize = 0;
pub const EXC_INST_ACCESS: usize = 1;
pub const EXC_ILLEGAL_INST: usize = 2;
pub const EXC_BREAKPOINT: usize = 3;
pub const EXC_LOAD_MISALIGNED: usize = 4;
pub const EXC_LOAD_ACCESS: usize = 5;
pub const EXC_STORE_MISALIGNED: usize = 6;
pub const EXC_STORE_ACCESS: usize = 7;
pub const EXC_ECALL_U: usize = 8;
pub const EXC_ECALL_S: usize = 9;
pub const EXC_INST_PAGE_FAULT: usize = 12;
pub const EXC_LOAD_PAGE_FAULT: usize = 13;
pub const EXC_STORE_PAGE_FAULT: usize = 15;

/// Default periodic scheduler timer interval (10 ms = 100 Hz).
pub const DEFAULT_TICK_NS: u64 = 10_000_000;

// --- Trap Frame & Task Context Layouts ---

/// Complete supervisor/user register snapshot pushed on the kernel stack at trap entry.
///
/// Size = 576 bytes (`72 * 8`), 16-byte aligned. All offsets are verified at compile time
/// to match `__r20_rv64_trap_entry` / `__r20_rv64_trap_return`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct RiscvTrapFrame {
    /// General-purpose registers `x0..x31` (`x1=ra, x2=sp, x3=gp, x4=tp, x10..x17=a0..a7`).
    pub regs: [usize; 32],
    /// Saved `sstatus` CSR at trap entry.
    pub sstatus: usize,
    /// Saved `sepc` CSR (faulting or interrupted PC).
    pub sepc: usize,
    /// Saved `scause` CSR.
    pub scause: usize,
    /// Saved `stval` CSR (faulting VA / illegal instruction encoding).
    pub stval: usize,
    /// Original `a0` captured on entry (for `SA_RESTART` / syscall restart).
    pub orig_a0: usize,
    /// Alignment padding.
    pub _pad: usize,
    /// Floating-point registers `f0..f31` (saved when `sstatus.FS != Off`).
    pub fpregs: [u64; 32],
    /// Floating-point control/status register (`fcsr`).
    pub fcsr: u64,
    /// Non-zero when `fpregs` / `fcsr` hold valid state to restore on return.
    pub fp_saved: u64,
}

pub const TRAP_FRAME_SIZE: usize = 576;

const _: () = {
    assert!(size_of::<RiscvTrapFrame>() == TRAP_FRAME_SIZE);
    assert!(offset_of!(RiscvTrapFrame, regs) == 0);
    assert!(offset_of!(RiscvTrapFrame, sstatus) == 32 * 8);
    assert!(offset_of!(RiscvTrapFrame, sepc) == 33 * 8);
    assert!(offset_of!(RiscvTrapFrame, scause) == 34 * 8);
    assert!(offset_of!(RiscvTrapFrame, stval) == 35 * 8);
    assert!(offset_of!(RiscvTrapFrame, orig_a0) == 36 * 8);
    assert!(offset_of!(RiscvTrapFrame, fpregs) == 38 * 8);
    assert!(offset_of!(RiscvTrapFrame, fcsr) == 70 * 8);
    assert!(offset_of!(RiscvTrapFrame, fp_saved) == 71 * 8);
};

impl Default for RiscvTrapFrame {
    fn default() -> Self {
        Self::new_user(VirtAddr::ZERO, VirtAddr::ZERO, 0)
    }
}

impl RiscvTrapFrame {
    /// Construct a fresh user-mode trap frame ready for [`enter_user_frame`].
    pub const fn new_user(entry: VirtAddr, user_sp: VirtAddr, user_tls: usize) -> Self {
        let mut regs = [0usize; 32];
        regs[2] = user_sp.as_usize(); // sp
        regs[4] = user_tls; // tp (user TLS)
        Self {
            regs,
            // SPP=0 (U-mode), SPIE=1 (IRQs enabled after sret), FS=Initial.
            sstatus: SSTATUS_SPIE | SSTATUS_FS_INITIAL,
            sepc: entry.as_usize(),
            scause: 0,
            stval: 0,
            orig_a0: 0,
            _pad: 0,
            fpregs: [0u64; 32],
            fcsr: 0,
            fp_saved: 1,
        }
    }

    /// Construct a user-mode trap frame from architecture-neutral [`TrapRegs`].
    pub fn from_trap_regs(r: &TrapRegs) -> Self {
        let mut frame = Self::new_user(VirtAddr::from(r.ip), VirtAddr::from(r.sp), r.tls);
        frame.regs[10] = r.args[0];
        frame.regs[11] = r.args[1];
        frame.regs[12] = r.args[2];
        frame.regs[13] = r.args[3];
        frame.regs[14] = r.args[4];
        frame.regs[15] = r.args[5];
        frame.regs[17] = r.syscall_nr;
        if r.ret != 0 {
            frame.regs[10] = r.ret;
        }
        frame.orig_a0 = r.args[0];
        if r.flags != 0 {
            // Sanitize user sstatus: never allow SPP=1, SIE=1, or SUM=1.
            frame.sstatus = (r.flags & !(SSTATUS_SPP | SSTATUS_SIE | SSTATUS_SUM)) | SSTATUS_SPIE;
        }
        frame
    }
}

impl TrapFrame for RiscvTrapFrame {
    #[inline]
    fn syscall_nr(&self) -> usize {
        self.regs[17] // a7
    }

    #[inline]
    fn args(&self) -> [usize; 6] {
        [
            self.regs[10], // a0
            self.regs[11], // a1
            self.regs[12], // a2
            self.regs[13], // a3
            self.regs[14], // a4
            self.regs[15], // a5
        ]
    }

    #[inline]
    fn ret(&self) -> usize {
        self.regs[10] // a0
    }

    #[inline]
    fn set_ret(&mut self, val: usize) {
        self.regs[10] = val;
    }

    #[inline]
    fn ip(&self) -> usize {
        self.sepc
    }

    #[inline]
    fn set_ip(&mut self, ip: usize) {
        self.sepc = ip;
    }

    #[inline]
    fn sp(&self) -> usize {
        self.regs[2] // sp
    }

    #[inline]
    fn set_sp(&mut self, sp: usize) {
        self.regs[2] = sp;
    }

    #[inline]
    fn tls(&self) -> usize {
        self.regs[4] // tp
    }

    #[inline]
    fn set_tls(&mut self, tls: usize) {
        self.regs[4] = tls;
    }

    #[inline]
    fn flags(&self) -> usize {
        self.sstatus
    }

    #[inline]
    fn set_flags(&mut self, flags: usize) {
        self.sstatus = flags;
    }

    #[inline]
    fn reset_for_exec(&mut self, entry: usize, sp: usize, tls: usize) {
        *self = Self::new_user(VirtAddr::new(entry as u64), VirtAddr::new(sp as u64), tls);
    }

    #[inline]
    fn is_user(&self) -> bool {
        (self.sstatus & SSTATUS_SPP) == 0
    }

    #[inline]
    fn as_any_mut(&mut self) -> Option<&mut dyn core::any::Any> {
        Some(self)
    }
}

/// Callee-saved kernel thread context switched by [`switch_context`].
///
/// Saves integer callee-saved registers (`ra`, `sp`, `s0..s11`), CSRs (`sstatus`, `satp`),
/// and RV64GC hard-float callee-saved registers (`fs0..fs11` = `f8, f9, f18..f27`).
/// Note: `tp` is intentionally NOT stored here because `tp` always points to the
/// running CPU's [`plic::ArchPerCpu`], allowing safe task migration across SMP CPUs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default)]
pub struct TaskContext {
    pub ra: usize,
    pub sp: usize,
    pub s: [usize; 12],
    pub sstatus: usize,
    /// Optional target `satp` value (`0` = leave current `satp` unchanged).
    pub satp: usize,
    /// Callee-saved double-precision FP registers `fs0..fs11` (`f8, f9, f18..f27`).
    pub fs: [u64; 12],
}

const _: () = {
    assert!(size_of::<TaskContext>() == 224);
    assert!(offset_of!(TaskContext, ra) == 0);
    assert!(offset_of!(TaskContext, sp) == 8);
    assert!(offset_of!(TaskContext, s) == 16);
    assert!(offset_of!(TaskContext, sstatus) == 112);
    assert!(offset_of!(TaskContext, satp) == 120);
    assert!(offset_of!(TaskContext, fs) == 128);
};

impl TaskContext {
    /// Initialize a fresh kernel thread context that begins executing `entry` on `stack_top`.
    ///
    /// Includes `SSTATUS_FS_INITIAL` so hard-float (`riscv64gc`) kernel code never traps
    /// with `EXC_ILLEGAL_INST` on first FP register access.
    pub const fn new_kernel(entry: usize, stack_top: usize, satp: usize) -> Self {
        Self {
            ra: entry,
            sp: stack_top & !0xF,
            s: [0; 12],
            sstatus: SSTATUS_SPP | SSTATUS_SPIE | SSTATUS_FS_INITIAL,
            satp,
            fs: [0; 12],
        }
    }
}

// --- Exception Table (`__ex_table`) for Safe Usercopy Fixup ---

/// Entry pairing a potentially faulting kernel instruction address with its recovery landing pad.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExTableEntry {
    pub insn_pc: usize,
    pub fixup_pc: usize,
}

/// Search the linker-collected `__ex_table` (`__ex_table_start..__ex_table_end`) for `fault_pc`.
#[inline]
pub fn lookup_ex_table(fault_pc: usize) -> Option<usize> {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        extern "C" {
            static __ex_table_start: ExTableEntry;
            static __ex_table_end: ExTableEntry;
        }
        let start = unsafe { &__ex_table_start as *const ExTableEntry };
        let end = unsafe { &__ex_table_end as *const ExTableEntry };
        let count = (end as usize).saturating_sub(start as usize) / size_of::<ExTableEntry>();
        let entries = unsafe { core::slice::from_raw_parts(start, count) };
        lookup_ex_table_in_slice(entries, fault_pc)
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = fault_pc;
        None
    }
}

/// Pure-Rust slice lookup helper (host-testable).
#[inline]
pub fn lookup_ex_table_in_slice(entries: &[ExTableEntry], fault_pc: usize) -> Option<usize> {
    for entry in entries {
        if entry.insn_pc == fault_pc {
            return Some(entry.fixup_pc);
        }
    }
    None
}

// --- Safe Usercopy (`usercopy_from` / `usercopy_to`) ---

/// Validate that `[user_addr, user_addr + len)` lies strictly inside canonical user space.
#[inline]
pub fn validate_user_range(user_addr: VirtAddr, len: usize) -> SysResult<()> {
    if len == 0 {
        return Ok(());
    }
    let start = user_addr.as_u64();
    let end = start.checked_add(len as u64).ok_or(Errno::EFAULT)?;
    if start >= USER_VA_LIMIT || end > USER_VA_LIMIT {
        return Err(Errno::EFAULT);
    }
    Ok(())
}

/// Safely copy `dst.len()` bytes from user virtual address `user_src` into kernel slice `dst`.
///
/// Uses `sstatus.SUM` bracketed around `__ex_table`-protected loads so unmapped or
/// inaccessible user pages recover cleanly with `Err(Errno::EFAULT)`.
pub fn usercopy_from(dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    validate_user_range(user_src, dst.len())?;

    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        extern "C" {
            fn __r20_rv64_usercopy_from(dst: *mut u8, user_src: usize, len: usize) -> usize;
        }
        let faulted = unsafe {
            __r20_rv64_usercopy_from(dst.as_mut_ptr(), user_src.as_usize(), dst.len())
        };
        if faulted == 0 {
            Ok(dst.len())
        } else {
            Err(Errno::EFAULT)
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        Err(Errno::ENOSYS)
    }
}

/// Safely copy `src.len()` bytes from kernel slice `src` into user virtual address `user_dst`.
///
/// Uses `sstatus.SUM` bracketed around `__ex_table`-protected stores; demand-paged or COW
/// user pages fault through `KernelServices::dispatch_page_fault` transparently, while
/// invalid user pages recover cleanly with `Err(Errno::EFAULT)`.
pub fn usercopy_to(user_dst: VirtAddr, src: &[u8]) -> SysResult<usize> {
    if src.is_empty() {
        return Ok(0);
    }
    validate_user_range(user_dst, src.len())?;

    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        extern "C" {
            fn __r20_rv64_usercopy_to(user_dst: usize, src: *const u8, len: usize) -> usize;
        }
        let faulted =
            unsafe { __r20_rv64_usercopy_to(user_dst.as_usize(), src.as_ptr(), src.len()) };
        if faulted == 0 {
            Ok(src.len())
        } else {
            Err(Errno::EFAULT)
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        Err(Errno::ENOSYS)
    }
}

// --- Trap Vector Installation, Context Switch, and User Entry ---

/// Install the unified supervisor trap vector (`__r20_rv64_trap_entry`) in `stvec` (Direct mode)
/// and clear `sscratch` (marking supervisor mode active).
pub fn init_trap_vector() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        extern "C" {
            fn __r20_rv64_trap_entry();
        }
        let entry = __r20_rv64_trap_entry as *const () as usize;
        debug_assert!((entry & 0x3) == 0, "stvec target must be 4-byte aligned");
        core::arch::asm!(
            "csrw sscratch, zero",
            "csrw stvec, {}",
            in(reg) entry,
            options(nomem, nostack),
        );
    }
}

/// Arm a one-shot SBI supervisor timer interrupt `delta_ns` nanoseconds from now.
pub fn set_timer_ns(delta_ns: u64) {
    let clamped = delta_ns.max(1_000); // >= 1 us to prevent immediate re-fire storm
    let freq = plic::timebase_hz();
    let delta_ticks = (((clamped as u128) * (freq as u128)) / 1_000_000_000u128).max(1) as u64;
    let deadline = plic::rdtime().wrapping_add(delta_ticks);
    sbi::set_timer(deadline);
}

/// Cooperative / preemptive kernel thread context switch (`prev` -> `next`).
///
/// # Safety
/// `prev` and `next` must point to valid [`TaskContext`] structures on live kernel stacks.
#[inline]
pub unsafe fn switch_context(prev: *mut TaskContext, next: *const TaskContext) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        extern "C" {
            fn __r20_rv64_switch_context(prev: *mut TaskContext, next: *const TaskContext);
        }
        __r20_rv64_switch_context(prev, next);
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = (prev, next);
    }
}

/// Enter user mode via `SRET` using a fully populated [`RiscvTrapFrame`].
///
/// Records `kernel_sp` (or current stack if `kernel_sp == 0`) in `ArchPerCpu.kernel_sp`
/// for future traps and restores registers directly from the sanitized frame without
/// copying over the active kernel stack.
///
/// # Safety
/// `frame` must specify a valid user PC/SP mapped in the active user page table, and
/// `kernel_sp` (if non-zero) must be a valid 16-byte-aligned top of the task's kernel stack.
pub unsafe fn enter_user_frame(frame: &RiscvTrapFrame, kernel_sp: VirtAddr) -> ! {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        extern "C" {
            fn __r20_rv64_enter_user_trampoline(
                frame_ptr: *const RiscvTrapFrame,
                kernel_sp: usize,
            ) -> !;
        }
        // Disable local interrupts before setting `ArchPerCpu.kernel_sp` and dropping to U-mode.
        let _ = plic::irq_save_disable();

        let mut sanitized = *frame;
        // Enforce U-mode return (SPP=0), IRQs enabled on sret (SPIE=1), SIE=0, SUM=0.
        sanitized.sstatus =
            (sanitized.sstatus & !(SSTATUS_SPP | SSTATUS_SIE | SSTATUS_SUM)) | SSTATUS_SPIE;
        if (sanitized.sstatus & SSTATUS_FS_MASK) == 0 {
            sanitized.sstatus |= SSTATUS_FS_INITIAL;
        }

        let ksp = if !kernel_sp.is_null() {
            kernel_sp.as_usize() & !0xF
        } else {
            let cur_sp: usize;
            core::arch::asm!("mv {}, sp", out(reg) cur_sp, options(nomem, nostack));
            cur_sp & !0xF
        };

        __r20_rv64_enter_user_trampoline(&sanitized as *const RiscvTrapFrame, ksp)
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = (frame, kernel_sp);
        loop {
            core::hint::spin_loop();
        }
    }
}

/// Convenience helper: enter user mode directly at `(entry, user_sp, user_tls)`.
///
/// # Safety
/// Same requirements as [`enter_user_frame`].
pub unsafe fn enter_user(
    entry: VirtAddr,
    user_sp: VirtAddr,
    user_tls: usize,
    kernel_sp: VirtAddr,
) -> ! {
    let frame = RiscvTrapFrame::new_user(entry, user_sp, user_tls);
    enter_user_frame(&frame, kernel_sp)
}

/// Convenience helper: enter user mode from portable [`TrapRegs`].
///
/// # Safety
/// Same requirements as [`enter_user_frame`].
pub unsafe fn enter_user_regs(regs: &TrapRegs, kernel_sp: VirtAddr) -> ! {
    let frame = RiscvTrapFrame::from_trap_regs(regs);
    enter_user_frame(&frame, kernel_sp)
}

// --- Rust Trap Dispatcher ---

/// Main Rust trap dispatcher invoked from `__r20_rv64_trap_entry`.
#[no_mangle]
pub extern "C" fn r20_rv64_trap_dispatch(frame: &mut RiscvTrapFrame) {
    let scause = frame.scause;
    let is_interrupt = (scause & SCAUSE_INTERRUPT_BIT) != 0;
    let code = scause & SCAUSE_CODE_MASK;

    if is_interrupt {
        handle_interrupt(code, frame);
    } else {
        handle_exception(code, frame);
    }

    // Run kernel user-return hook (preemptive reschedule + async/fault signal delivery)
    // right before returning to U-mode from any syscall, exception, or IRQ.
    // `__r20_rv64_trap_return` masks `sstatus.SIE` before touching `sscratch`/`sret`.
    if frame.is_user() {
        plic::irq_enable();
        KernelServices::on_user_return(frame);
    }
}

fn handle_interrupt(code: usize, _frame: &mut RiscvTrapFrame) {
    let pcpu = plic::current_percpu();
    pcpu.irq_depth.fetch_add(1, Ordering::Relaxed);

    match code {
        IRQ_S_SOFT => {
            // Clear pending supervisor software interrupt first so concurrent IPIs aren't lost.
            plic::clear_ssip();
            mm::service_pending_tlb_flush();

            let pending = pcpu.ipi_pending.swap(0, Ordering::AcqRel);
            if (pending & IPI_STOP) != 0 {
                let _ = plic::irq_save_disable();
                loop {
                    plic::halt_wfi();
                }
            }
            if (pending & IPI_RESCHED) != 0 {
                if let Some(sched) = KernelServices::sched() {
                    sched.on_timer_tick(pcpu.cpu_id.load(Ordering::Relaxed));
                }
            }
        }
        IRQ_S_TIMER => {
            let cpu_id = pcpu.cpu_id.load(Ordering::Relaxed);
            // Re-arm fixed periodic tick FIRST to clear `sip.STIP` and prevent immediate re-entry.
            // One-shot `set_timer_ns()` calls never corrupt the global periodic tick interval.
            set_timer_ns(DEFAULT_TICK_NS);

            // Refresh vDSO timekeeping anchor and flag deferred network/driver poll on BSP.
            if cpu_id == 0 {
                update_vdso_timekeeping();
                KernelServices::request_net_poll();
                KernelServices::request_driver_poll();
            }

            if let Some(sched) = KernelServices::sched() {
                sched.on_timer_tick(cpu_id);
            }
        }
        IRQ_S_EXT => {
            let hart_id = pcpu.hart_id.load(Ordering::Relaxed);
            let irq = plic::plic_claim(hart_id);
            if irq != 0 {
                plic::dispatch_external_irq(irq);
                plic::plic_complete(hart_id, irq);
            }
        }
        _ => {
            r20_core::kwarn!("RV64 unexpected supervisor interrupt code={}", code);
        }
    }

    pcpu.irq_depth.fetch_sub(1, Ordering::Relaxed);
}

fn update_vdso_timekeeping() {
    let now_cycles = plic::rdtime();
    KernelServices::update_vdso(|vdso| {
        let mono = vdso.read_monotonic(now_cycles);
        let real = vdso.read_realtime(now_cycles);
        vdso.mono_sec = mono.tv_sec;
        vdso.mono_nsec = mono.tv_nsec;
        vdso.real_sec = real.tv_sec;
        vdso.real_nsec = real.tv_nsec;
        vdso.cycle_last = now_cycles;
    });
}

/// Deliver a synchronous hardware exception signal strictly to the faulting thread (`tid`),
/// recording exact `siginfo_t` metadata (`si_code`, `si_addr`).
///
/// If the thread has an unmasked custom user handler registered, returns cleanly so
/// `KernelServices::on_user_return(frame)` builds the `SA_SIGINFO` `RtSigFrame`; otherwise
/// logs the fault and terminates the faulting thread with exit status `128 + signo`.
fn deliver_user_exception_signal(
    frame: &RiscvTrapFrame,
    code: usize,
    signo: u32,
    si_code: i32,
    fault_addr: u64,
) {
    // Ensure supervisor interrupts are unmasked before invoking scheduler services.
    plic::irq_enable();

    if let Some(sched) = KernelServices::sched() {
        let tid = sched.current_tid();
        let _ = sched.send_signal_tid_info(tid, signo, si_code, fault_addr);

        let has_custom_handler = sched
            .set_sigaction(signo, None)
            .map(|act| act.handler != SIG_DFL && act.handler != SIG_IGN)
            .unwrap_or(false);
        let is_blocked = sched
            .sigprocmask(0, None)
            .map(|mask| mask.contains(signo))
            .unwrap_or(false);

        if has_custom_handler && !is_blocked {
            return;
        }

        r20_core::kerror!(
            "RV64 unhandled user fault: pid={} tid={} scause={} sig={} si_code={} sepc={:#x} sp={:#x} stval={:#x}",
            sched.current_pid(),
            tid,
            code,
            signo,
            si_code,
            frame.sepc,
            frame.regs[2],
            frame.stval
        );
        KernelServices::on_process_exit(sched.current_pid());
        sched.exit_group(128 + signo as i32);
    } else {
        panic!(
            "RV64 fatal user fault without scheduler: scause={} sig={} sepc={:#x} stval={:#x}",
            code, signo, frame.sepc, frame.stval
        );
    }
}

fn handle_exception(code: usize, frame: &mut RiscvTrapFrame) {
    let from_user = frame.is_user();

    match code {
        EXC_ECALL_U => {
            // Advance past the 4-byte `ecall` instruction BEFORE dispatching so fork/clone
            // snapshots the return PC and execve/rt_sigreturn can overwrite `sepc` cleanly.
            frame.sepc = frame.sepc.wrapping_add(4);
            frame.orig_a0 = frame.regs[10];
            // Unmask supervisor interrupts during syscall handling so blocking syscalls
            // (`futex_wait`, `nanosleep`, `wait4`, `read`, `poll`) receive timer ticks & IPIs.
            // `__r20_rv64_trap_return` atomically masks `SIE` again before restoring `sscratch`/`sret`.
            plic::irq_enable();
            KernelServices::dispatch_syscall(frame);
        }
        EXC_INST_PAGE_FAULT | EXC_LOAD_PAGE_FAULT | EXC_STORE_PAGE_FAULT => {
            let fault_va = VirtAddr::new(frame.stval as u64);
            let is_write = code == EXC_STORE_PAGE_FAULT;
            let is_exec = code == EXC_INST_PAGE_FAULT;

            // Check whether this fault happened inside a protected `__ex_table` usercopy.
            let ex_fixup = if !from_user {
                lookup_ex_table(frame.sepc)
            } else {
                None
            };

            let is_user_fault = from_user || (ex_fixup.is_some() && mm::is_user_va(fault_va.as_u64()));
            let mut fault_is_present = false;

            if is_user_fault {
                fault_is_present = {
                    let satp = mm::read_satp();
                    let root_pa = r20_core::addr::PhysAddr::new(
                        (satp & ((1u64 << 44) - 1)) << r20_core::addr::PAGE_SHIFT,
                    );
                    if !root_pa.is_null() {
                        use r20_core::hal::PageTableOps;
                        let pt = unsafe { mm::Sv39PageTable::from_raw_unmanaged(root_pa, crate::HHDM_OFFSET) };
                        pt.translate(fault_va)
                            .map_or(false, |(_, flags)| flags.contains(r20_core::addr::PageFlags::PRESENT))
                    } else {
                        false
                    }
                };
                // Re-enable IRQs while servicing a user fault if interrupts were enabled at fault
                // time (allows file-backed demand paging / I/O wait without deadlocking timers).
                if from_user || (frame.sstatus & SSTATUS_SPIE) != 0 {
                    plic::irq_enable();
                }
                let info = PageFaultInfo {
                    fault_addr: fault_va,
                    is_write,
                    is_exec,
                    is_user: true,
                    is_present: fault_is_present,
                };
                if KernelServices::dispatch_page_fault(info).is_ok() {
                    return;
                }
            }

            // If a kernel usercopy faulted on an unresolvable user address, recover via `__ex_table`.
            if let Some(fixup_pc) = ex_fixup {
                frame.sepc = fixup_pc;
                return;
            }

            if from_user {
                let si_code = if fault_is_present {
                    SEGV_ACCERR
                } else {
                    SEGV_MAPERR
                };
                let fault_addr = if frame.stval != 0 {
                    frame.stval as u64
                } else {
                    frame.sepc as u64
                };
                deliver_user_exception_signal(frame, code, sig::SIGSEGV, si_code, fault_addr);
                return;
            }

            panic!(
                "RV64 fatal kernel page fault: scause={} sepc={:#x} stval={:#x} sp={:#x}",
                code, frame.sepc, frame.stval, frame.regs[2]
            );
        }
        EXC_INST_MISALIGNED
        | EXC_INST_ACCESS
        | EXC_LOAD_ACCESS
        | EXC_STORE_ACCESS
        | EXC_LOAD_MISALIGNED
        | EXC_STORE_MISALIGNED => {
            if !from_user {
                if let Some(fixup_pc) = lookup_ex_table(frame.sepc) {
                    frame.sepc = fixup_pc;
                    return;
                }
            }
            if from_user {
                let si_code = if matches!(
                    code,
                    EXC_INST_MISALIGNED | EXC_LOAD_MISALIGNED | EXC_STORE_MISALIGNED
                ) {
                    BUS_ADRALN
                } else {
                    BUS_ADRERR
                };
                let fault_addr = if frame.stval != 0 {
                    frame.stval as u64
                } else {
                    frame.sepc as u64
                };
                deliver_user_exception_signal(frame, code, sig::SIGBUS, si_code, fault_addr);
                return;
            }
            panic!(
                "RV64 fatal access/alignment fault: scause={} sepc={:#x} stval={:#x}",
                code, frame.sepc, frame.stval
            );
        }
        EXC_ILLEGAL_INST => {
            if from_user {
                deliver_user_exception_signal(
                    frame,
                    code,
                    sig::SIGILL,
                    ILL_ILLOPC,
                    frame.sepc as u64,
                );
                return;
            }
            panic!(
                "RV64 kernel illegal instruction: sepc={:#x} stval={:#x}",
                frame.sepc, frame.stval
            );
        }
        EXC_BREAKPOINT => {
            if from_user {
                deliver_user_exception_signal(
                    frame,
                    code,
                    sig::SIGTRAP,
                    TRAP_BRKPT,
                    frame.sepc as u64,
                );
                return;
            }
            panic!("RV64 kernel breakpoint at sepc={:#x}", frame.sepc);
        }
        _ => {
            panic!(
                "RV64 unhandled exception: scause={} sepc={:#x} stval={:#x} from_user={}",
                code, frame.sepc, frame.stval, from_user
            );
        }
    }
}

// --- Linux RISC-V 64 Signal Frame & `rt_sigreturn` Helpers ---

/// Linux RISC-V `__NR_rt_sigreturn` syscall number.
pub const NR_RT_SIGRETURN: usize = 139;

/// Uncompressed RV64 `rt_sigreturn` restorer trampoline:
/// `addi a7, zero, 139` (`0x08b0_0893`) + `ecall` (`0x0000_0073`).
pub const RT_SIGRETURN_TRAMPOLINE: [u32; 2] = [0x08b0_0893, 0x0000_0073];

/// Linux `siginfo_t` `si_code` constants (`include/uapi/asm-generic/siginfo.h`).
pub const SI_USER: i32 = 0;
pub const SEGV_MAPERR: i32 = 1;
pub const SEGV_ACCERR: i32 = 2;
pub const BUS_ADRALN: i32 = 1;
pub const BUS_ADRERR: i32 = 2;
pub const ILL_ILLOPC: i32 = 1;
pub const TRAP_BRKPT: i32 = 1;
pub const FPE_INTDIV: i32 = 1;

/// Linux `siginfo_t` (128 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct SigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub _pad: i32,
    pub _sifields: [u32; 28],
}

impl Default for SigInfo {
    fn default() -> Self {
        Self {
            si_signo: 0,
            si_errno: 0,
            si_code: 0,
            _pad: 0,
            _sifields: [0; 28],
        }
    }
}

impl SigInfo {
    /// Construct a fault `siginfo_t` carrying `si_signo`, `si_code`, and 64-bit `si_addr`
    /// at offset 16 (`_sifields._sigfault._addr`).
    pub fn for_fault(sig_num: u32, si_code: i32, si_addr: u64) -> Self {
        let mut info = Self::default();
        info.si_signo = sig_num as i32;
        info.si_code = si_code;
        info.set_addr(si_addr);
        info
    }

    /// Construct a user/kill `siginfo_t` carrying `si_signo`, `si_code`, `si_pid`, and `si_uid`
    /// at offset 16..24 (`_sifields._kill`).
    pub fn for_kill(sig_num: u32, si_code: i32, si_pid: Pid, si_uid: u32) -> Self {
        let mut info = Self::default();
        info.si_signo = sig_num as i32;
        info.si_code = si_code;
        info.set_sender(si_pid, si_uid);
        info
    }

    /// Store 64-bit faulting address `si_addr` into `_sifields[0..2]` (offset 16, little-endian).
    #[inline]
    pub fn set_addr(&mut self, addr: u64) {
        self._sifields[0] = (addr & 0xFFFF_FFFF) as u32;
        self._sifields[1] = (addr >> 32) as u32;
    }

    /// Read 64-bit faulting address `si_addr` from `_sifields[0..2]`.
    #[inline]
    pub fn addr(&self) -> u64 {
        (self._sifields[0] as u64) | ((self._sifields[1] as u64) << 32)
    }

    /// Store sender `(si_pid, si_uid)` into `_sifields[0..2]` (offset 16..24).
    #[inline]
    pub fn set_sender(&mut self, pid: Pid, uid: u32) {
        self._sifields[0] = pid as u32;
        self._sifields[1] = uid;
    }

    /// Read sender `(si_pid, si_uid)` from `_sifields[0..2]`.
    #[inline]
    pub fn sender(&self) -> (Pid, u32) {
        (self._sifields[0] as Pid, self._sifields[1])
    }
}

#[inline]
const fn is_fault_signal(sig_num: u32) -> bool {
    matches!(
        sig_num,
        sig::SIGSEGV | sig::SIGBUS | sig::SIGILL | sig::SIGFPE | sig::SIGTRAP
    )
}

/// Build a Linux RISC-V 64 [`SigInfo`] from scheduler-captured fault metadata (when available)
/// or directly from a synchronous hardware exception `frame`.
pub fn build_siginfo(
    frame: &RiscvTrapFrame,
    sig_num: u32,
    sched_info: Option<(u32, i32, u64, Pid, u32)>,
) -> SigInfo {
    if let Some((info_sig, si_code, si_addr, si_pid, si_uid)) = sched_info {
        if info_sig == sig_num {
            if is_fault_signal(sig_num) && si_code > 0 {
                return SigInfo::for_fault(sig_num, si_code, si_addr);
            }
            return SigInfo::for_kill(sig_num, si_code, si_pid, si_uid);
        }
    }

    if (frame.scause & SCAUSE_INTERRUPT_BIT) == 0 {
        let code = frame.scause & SCAUSE_CODE_MASK;
        let fault_addr = if frame.stval != 0 {
            frame.stval as u64
        } else {
            frame.sepc as u64
        };
        match (sig_num, code) {
            (
                sig::SIGSEGV,
                EXC_INST_PAGE_FAULT | EXC_LOAD_PAGE_FAULT | EXC_STORE_PAGE_FAULT,
            ) => return SigInfo::for_fault(sig_num, SEGV_MAPERR, fault_addr),
            (sig::SIGBUS, EXC_INST_MISALIGNED | EXC_LOAD_MISALIGNED | EXC_STORE_MISALIGNED) => {
                return SigInfo::for_fault(sig_num, BUS_ADRALN, fault_addr);
            }
            (sig::SIGBUS, EXC_INST_ACCESS | EXC_LOAD_ACCESS | EXC_STORE_ACCESS) => {
                return SigInfo::for_fault(sig_num, BUS_ADRERR, fault_addr);
            }
            (sig::SIGILL, EXC_ILLEGAL_INST) => {
                return SigInfo::for_fault(sig_num, ILL_ILLOPC, frame.sepc as u64);
            }
            (sig::SIGTRAP, EXC_BREAKPOINT) => {
                return SigInfo::for_fault(sig_num, TRAP_BRKPT, frame.sepc as u64);
            }
            _ => {}
        }
    }

    SigInfo::for_kill(sig_num, SI_USER, 0, 0)
}

/// Linux `stack_t` (`sigaltstack`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct SigAltStack {
    pub ss_sp: usize,
    pub ss_flags: i32,
    pub _pad: i32,
    pub ss_size: usize,
}

/// Linux RISC-V `struct sigcontext` (`mcontext_t`).
///
/// `sc_regs[0]` holds `pc` (`sepc`); `sc_regs[1..32]` hold `x1..x31`.
/// `sc_fpregs[0..32]` hold `f0..f31` (D extension) and `sc_fpregs[32]` holds `fcsr`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct SigContext {
    pub sc_regs: [u64; 32],
    pub sc_fpregs: [u64; 66],
}

impl Default for SigContext {
    fn default() -> Self {
        Self {
            sc_regs: [0; 32],
            sc_fpregs: [0; 66],
        }
    }
}

/// Linux RISC-V `struct ucontext` (`ucontext_t`).
///
/// Keeps exact musl/glibc/Linux ABI layout with zero implicit padding bytes:
/// `uc_mcontext` sits at byte offset **176** (8-byte kernel `sigset_t` + 120 bytes
/// padding to 128-byte userspace `sigset_t` + 8-byte explicit 16B alignment pad).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct UContext {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: SigAltStack,
    pub uc_sigmask: u64,
    pub _uc_sigmask_pad: [u64; 15],
    pub _uc_mcontext_pad: u64,
    pub uc_mcontext: SigContext,
}

impl Default for UContext {
    fn default() -> Self {
        Self {
            uc_flags: 0,
            uc_link: 0,
            uc_stack: SigAltStack::default(),
            uc_sigmask: 0,
            _uc_sigmask_pad: [0; 15],
            _uc_mcontext_pad: 0,
            uc_mcontext: SigContext::default(),
        }
    }
}

/// Linux RISC-V `struct rt_sigframe` pushed on the user stack during signal delivery.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default)]
pub struct RtSigFrame {
    pub info: SigInfo,
    pub uc: UContext,
}

const _: () = {
    assert!(size_of::<SigInfo>() == 128);
    assert!(offset_of!(SigInfo, _sifields) == 16);
    assert!(size_of::<SigAltStack>() == 24);
    assert!(offset_of!(UContext, _uc_mcontext_pad) == 168);
    assert!(offset_of!(UContext, uc_mcontext) == 176);
    assert!(size_of::<UContext>() == 176 + size_of::<SigContext>());
    assert!(offset_of!(RtSigFrame, info) == 0);
    assert!(offset_of!(RtSigFrame, uc) == 128);
    assert!(size_of::<RtSigFrame>() == size_of::<SigInfo>() + size_of::<UContext>());
    assert!(size_of::<RtSigFrame>() % 16 == 0);
};

/// Build a Linux RISC-V [`UContext`] capturing the interrupted user trap frame and signal mask.
pub fn build_ucontext(frame: &RiscvTrapFrame, old_mask: SignalSet) -> UContext {
    let mut uc = UContext::default();
    uc.uc_sigmask = old_mask.bits();
    uc.uc_mcontext.sc_regs[0] = frame.sepc as u64;
    for i in 1..32 {
        uc.uc_mcontext.sc_regs[i] = frame.regs[i] as u64;
    }
    for i in 0..32 {
        uc.uc_mcontext.sc_fpregs[i] = frame.fpregs[i];
    }
    uc.uc_mcontext.sc_fpregs[32] = frame.fcsr;
    uc
}

/// Restore user registers in `frame` from a [`UContext`] (never allowing privilege escalation).
pub fn apply_ucontext(frame: &mut RiscvTrapFrame, uc: &UContext) -> SignalSet {
    frame.sepc = uc.uc_mcontext.sc_regs[0] as usize;
    frame.regs[0] = 0;
    for i in 1..32 {
        frame.regs[i] = uc.uc_mcontext.sc_regs[i] as usize;
    }
    for i in 0..32 {
        frame.fpregs[i] = uc.uc_mcontext.sc_fpregs[i];
    }
    frame.fcsr = uc.uc_mcontext.sc_fpregs[32] & 0xFF;
    frame.fp_saved = 1;
    // Always preserve strict U-mode sstatus bits.
    frame.sstatus =
        (frame.sstatus & !(SSTATUS_SPP | SSTATUS_SIE | SSTATUS_SUM)) | SSTATUS_SPIE;
    if (frame.sstatus & SSTATUS_FS_MASK) == 0 {
        frame.sstatus |= SSTATUS_FS_INITIAL;
    }
    SignalSet(uc.uc_sigmask)
}

/// Push a Linux RISC-V [`RtSigFrame`] with explicit [`SigInfo`] onto the user stack and
/// redirect `frame` to `action.handler`.
///
/// Sets `a0 = sig`, `a1 = &sigframe.info`, `a2 = &sigframe.uc`, `sp = frame_va`,
/// `ra = restorer`, and `sepc = action.handler`.
pub fn setup_rt_sigframe_with_info(
    frame: &mut RiscvTrapFrame,
    sig_num: u32,
    action: &SigAction,
    old_mask: SignalSet,
    vdso_rt_sigreturn_va: VirtAddr,
    mut info: SigInfo,
) -> SysResult<()> {
    if info.si_signo == 0 {
        info.si_signo = sig_num as i32;
    }
    let mut rt = RtSigFrame::default();
    rt.info = info;
    rt.uc = build_ucontext(frame, old_mask);

    // Reserve 16-byte aligned RtSigFrame below user SP.
    let user_sp = frame.regs[2];
    let frame_va = user_sp
        .checked_sub(size_of::<RtSigFrame>())
        .ok_or(Errno::EFAULT)?
        & !0xF;
    let frame_vaddr = VirtAddr::from(frame_va);

    let bytes = unsafe {
        core::slice::from_raw_parts(&rt as *const RtSigFrame as *const u8, size_of::<RtSigFrame>())
    };
    usercopy_to(frame_vaddr, bytes)?;

    let restorer = if (action.flags & SA_RESTORER) != 0 && action.restorer != 0 {
        action.restorer
    } else {
        vdso_rt_sigreturn_va.as_usize()
    };

    frame.regs[1] = restorer; // ra -> rt_sigreturn trampoline
    frame.regs[2] = frame_va; // sp -> RtSigFrame
    frame.regs[10] = sig_num as usize; // a0 = signo
    frame.regs[11] = frame_va + offset_of!(RtSigFrame, info); // a1 = siginfo_t *
    frame.regs[12] = frame_va + offset_of!(RtSigFrame, uc); // a2 = ucontext_t *
    frame.sepc = action.handler;
    Ok(())
}

/// Push a Linux RISC-V [`RtSigFrame`] onto the user stack and redirect `frame` to `action.handler`,
/// automatically populating `siginfo_t.{si_signo, si_code, si_addr}` (or `{si_pid, si_uid}`).
pub fn setup_rt_sigframe(
    frame: &mut RiscvTrapFrame,
    sig: u32,
    action: &SigAction,
    old_mask: SignalSet,
    vdso_rt_sigreturn_va: VirtAddr,
) -> SysResult<()> {
    let sched_info = KernelServices::sched().and_then(|s| s.take_fault_siginfo());
    let info = build_siginfo(frame, sig, sched_info);
    setup_rt_sigframe_with_info(frame, sig, action, old_mask, vdso_rt_sigreturn_va, info)
}

/// Handle `rt_sigreturn`: copy [`RtSigFrame`] back from user `sp`, restore `frame`,
/// and return the restored [`SignalSet`] for `sigprocmask`.
pub fn restore_rt_sigframe(frame: &mut RiscvTrapFrame) -> SysResult<SignalSet> {
    let frame_vaddr = VirtAddr::from(frame.regs[2]);
    let mut rt = RtSigFrame::default();
    let dst = unsafe {
        core::slice::from_raw_parts_mut(
            &mut rt as *mut RtSigFrame as *mut u8,
            size_of::<RtSigFrame>(),
        )
    };
    usercopy_from(dst, frame_vaddr)?;
    Ok(apply_ucontext(frame, &rt.uc))
}

// --- Bare-Metal RISC-V 64 Assembly Routines ---

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
core::arch::global_asm!(
    r#"
.option push
.option arch, +m, +a, +f, +d

.section .text, "ax", @progbits

# Unified supervisor trap entry (stvec Direct mode).
# sscratch invariant:
#   - U-mode: sscratch == &ArchPerCpu (non-zero), tp == user TLS.
#   - S-mode: sscratch == 0, tp == &ArchPerCpu.
.balign 4
.globl __r20_rv64_trap_entry
__r20_rv64_trap_entry:
    csrrw   tp, sscratch, tp
    bnez    tp, .Lrv64_trap_from_user

.Lrv64_trap_from_kernel:
    # Came from S-mode: restore kernel tp and keep sscratch == 0.
    csrrw   tp, sscratch, tp
    addi    sp, sp, -576
    sd      t0, 5*8(sp)
    addi    t0, sp, 576
    sd      t0, 2*8(sp)
    sd      tp, 4*8(sp)
    j       .Lrv64_trap_save_common

.Lrv64_trap_from_user:
    # Came from U-mode: tp == &ArchPerCpu, sscratch == user_tp, sp == user_sp.
    sd      sp, 8(tp)
    ld      sp, 0(tp)
    addi    sp, sp, -576
    sd      t0, 5*8(sp)
    ld      t0, 8(tp)
    sd      t0, 2*8(sp)
    csrrw   t0, sscratch, zero
    sd      t0, 4*8(sp)

.Lrv64_trap_save_common:
    sd      zero, 0*8(sp)
    sd      x1,   1*8(sp)
    sd      x3,   3*8(sp)
    # x2, x4, x5 already saved
    sd      x6,   6*8(sp)
    sd      x7,   7*8(sp)
    sd      x8,   8*8(sp)
    sd      x9,   9*8(sp)
    sd      x10, 10*8(sp)
    sd      x11, 11*8(sp)
    sd      x12, 12*8(sp)
    sd      x13, 13*8(sp)
    sd      x14, 14*8(sp)
    sd      x15, 15*8(sp)
    sd      x16, 16*8(sp)
    sd      x17, 17*8(sp)
    sd      x18, 18*8(sp)
    sd      x19, 19*8(sp)
    sd      x20, 20*8(sp)
    sd      x21, 21*8(sp)
    sd      x22, 22*8(sp)
    sd      x23, 23*8(sp)
    sd      x24, 24*8(sp)
    sd      x25, 25*8(sp)
    sd      x26, 26*8(sp)
    sd      x27, 27*8(sp)
    sd      x28, 28*8(sp)
    sd      x29, 29*8(sp)
    sd      x30, 30*8(sp)
    sd      x31, 31*8(sp)

    csrr    t0, sstatus
    csrr    t1, sepc
    csrr    t2, scause
    csrr    t3, stval
    sd      t0, 32*8(sp)
    sd      t1, 33*8(sp)
    sd      t2, 34*8(sp)
    sd      t3, 35*8(sp)
    sd      a0, 36*8(sp)
    sd      zero, 37*8(sp)

    # Save floating-point state if sstatus.FS != Off (bits 14:13 != 0).
    li      t1, (3 << 13)
    and     t2, t0, t1
    beqz    t2, .Lrv64_skip_fp_save

    fsd     f0,  38*8(sp)
    fsd     f1,  39*8(sp)
    fsd     f2,  40*8(sp)
    fsd     f3,  41*8(sp)
    fsd     f4,  42*8(sp)
    fsd     f5,  43*8(sp)
    fsd     f6,  44*8(sp)
    fsd     f7,  45*8(sp)
    fsd     f8,  46*8(sp)
    fsd     f9,  47*8(sp)
    fsd     f10, 48*8(sp)
    fsd     f11, 49*8(sp)
    fsd     f12, 50*8(sp)
    fsd     f13, 51*8(sp)
    fsd     f14, 52*8(sp)
    fsd     f15, 53*8(sp)
    fsd     f16, 54*8(sp)
    fsd     f17, 55*8(sp)
    fsd     f18, 56*8(sp)
    fsd     f19, 57*8(sp)
    fsd     f20, 58*8(sp)
    fsd     f21, 59*8(sp)
    fsd     f22, 60*8(sp)
    fsd     f23, 61*8(sp)
    fsd     f24, 62*8(sp)
    fsd     f25, 63*8(sp)
    fsd     f26, 64*8(sp)
    fsd     f27, 65*8(sp)
    fsd     f28, 66*8(sp)
    fsd     f29, 67*8(sp)
    fsd     f30, 68*8(sp)
    fsd     f31, 69*8(sp)
    frcsr   t2
    sd      t2,  70*8(sp)
    li      t2,  1
    sd      t2,  71*8(sp)
    j       .Lrv64_fp_save_done

.Lrv64_skip_fp_save:
    sd      zero, 71*8(sp)

.Lrv64_fp_save_done:
    # Clear SUM while executing Rust trap handler (only usercopy enables SUM).
    li      t1, (1 << 18)
    csrc    sstatus, t1

    mv      a0, sp
    call    r20_rv64_trap_dispatch

.globl __r20_rv64_trap_return
__r20_rv64_trap_return:
    # Ensure interrupts remain disabled during critical CSR/frame restoration.
    csrc    sstatus, 2
    # Normal trap return: kernel stack top is sp + 576.
    addi    a1, sp, 576

.Lrv64_restore_from_sp:
    # Inputs: sp = *const RiscvTrapFrame, a1 = target ArchPerCpu.kernel_sp (for U-mode), SIE = 0.
    ld      t0, 32*8(sp)
    ld      t1, 71*8(sp)
    beqz    t1, .Lrv64_skip_fp_restore

    li      t2, (3 << 13)
    csrs    sstatus, t2
    fld     f0,  38*8(sp)
    fld     f1,  39*8(sp)
    fld     f2,  40*8(sp)
    fld     f3,  41*8(sp)
    fld     f4,  42*8(sp)
    fld     f5,  43*8(sp)
    fld     f6,  44*8(sp)
    fld     f7,  45*8(sp)
    fld     f8,  46*8(sp)
    fld     f9,  47*8(sp)
    fld     f10, 48*8(sp)
    fld     f11, 49*8(sp)
    fld     f12, 50*8(sp)
    fld     f13, 51*8(sp)
    fld     f14, 52*8(sp)
    fld     f15, 53*8(sp)
    fld     f16, 54*8(sp)
    fld     f17, 55*8(sp)
    fld     f18, 56*8(sp)
    fld     f19, 57*8(sp)
    fld     f20, 58*8(sp)
    fld     f21, 59*8(sp)
    fld     f22, 60*8(sp)
    fld     f23, 61*8(sp)
    fld     f24, 62*8(sp)
    fld     f25, 63*8(sp)
    fld     f26, 64*8(sp)
    fld     f27, 65*8(sp)
    fld     f28, 66*8(sp)
    fld     f29, 67*8(sp)
    fld     f30, 68*8(sp)
    fld     f31, 69*8(sp)
    ld      t2,  70*8(sp)
    fscsr   t2

.Lrv64_skip_fp_restore:
    # Keep SIE=0 in t0 so no IRQ fires before sret atomically restores SPIE->SIE.
    li      t2, -3
    and     t0, t0, t2

    andi    t2, t0, (1 << 8)
    bnez    t2, .Lrv64_ret_to_kernel

.Lrv64_ret_to_user:
    # Save target kernel stack top (a1) into ArchPerCpu.kernel_sp and stash tp in sscratch.
    sd      a1, 0(tp)
    csrw    sscratch, tp
    j       .Lrv64_ret_common

.Lrv64_ret_to_kernel:
    csrw    sscratch, zero

.Lrv64_ret_common:
    csrw    sstatus, t0
    ld      t1, 33*8(sp)
    csrw    sepc, t1

    ld      x1,   1*8(sp)
    ld      x3,   3*8(sp)
    ld      x4,   4*8(sp)
    ld      x5,   5*8(sp)
    ld      x6,   6*8(sp)
    ld      x7,   7*8(sp)
    ld      x8,   8*8(sp)
    ld      x9,   9*8(sp)
    ld      x10, 10*8(sp)
    ld      x11, 11*8(sp)
    ld      x12, 12*8(sp)
    ld      x13, 13*8(sp)
    ld      x14, 14*8(sp)
    ld      x15, 15*8(sp)
    ld      x16, 16*8(sp)
    ld      x17, 17*8(sp)
    ld      x18, 18*8(sp)
    ld      x19, 19*8(sp)
    ld      x20, 20*8(sp)
    ld      x21, 21*8(sp)
    ld      x22, 22*8(sp)
    ld      x23, 23*8(sp)
    ld      x24, 24*8(sp)
    ld      x25, 25*8(sp)
    ld      x26, 26*8(sp)
    ld      x27, 27*8(sp)
    ld      x28, 28*8(sp)
    ld      x29, 29*8(sp)
    ld      x30, 30*8(sp)
    ld      x31, 31*8(sp)
    # Restore sp LAST so all frame loads above stay valid.
    ld      x2,   2*8(sp)
    sret

# __r20_rv64_enter_user_trampoline(a0 = *const RiscvTrapFrame, a1 = target kernel_sp) -> !
# Restores registers directly from a0 while installing a1 into ArchPerCpu.kernel_sp (0(tp)),
# avoiding any overlapping copy onto the active kernel stack.
.balign 4
.globl __r20_rv64_enter_user_trampoline
__r20_rv64_enter_user_trampoline:
    csrc    sstatus, 2
    mv      sp, a0
    j       .Lrv64_restore_from_sp

# __r20_rv64_switch_context(a0 = *mut TaskContext prev, a1 = *const TaskContext next)
# Saves/restores ra, sp, s0..s11, sstatus, satp, and hard-float fs0..fs11 (f8, f9, f18..f27).
# Preserves tp (Per-CPU pointer) across task switches.
.balign 4
.globl __r20_rv64_switch_context
__r20_rv64_switch_context:
    sd      ra,  0*8(a0)
    sd      sp,  1*8(a0)
    sd      s0,  2*8(a0)
    sd      s1,  3*8(a0)
    sd      s2,  4*8(a0)
    sd      s3,  5*8(a0)
    sd      s4,  6*8(a0)
    sd      s5,  7*8(a0)
    sd      s6,  8*8(a0)
    sd      s7,  9*8(a0)
    sd      s8, 10*8(a0)
    sd      s9, 11*8(a0)
    sd      s10, 12*8(a0)
    sd      s11, 13*8(a0)
    csrr    t0, sstatus
    sd      t0, 14*8(a0)
    csrr    t1, satp
    sd      t1, 15*8(a0)

    # Save callee-saved FP regs fs0..fs11 if sstatus.FS != Off.
    li      t2, (3 << 13)
    and     t3, t0, t2
    beqz    t3, .Lrv64_sw_skip_fp_save
    fsd     f8,  16*8(a0)
    fsd     f9,  17*8(a0)
    fsd     f18, 18*8(a0)
    fsd     f19, 19*8(a0)
    fsd     f20, 20*8(a0)
    fsd     f21, 21*8(a0)
    fsd     f22, 22*8(a0)
    fsd     f23, 23*8(a0)
    fsd     f24, 24*8(a0)
    fsd     f25, 25*8(a0)
    fsd     f26, 26*8(a0)
    fsd     f27, 27*8(a0)
.Lrv64_sw_skip_fp_save:

    # Disable interrupts until incoming stack is live.
    csrc    sstatus, 2

    ld      t1, 15*8(a1)
    beqz    t1, .Lrv64_sw_same_satp
    csrr    t2, satp
    beq     t1, t2, .Lrv64_sw_same_satp
    fence   rw, rw
    csrw    satp, t1
    sfence.vma zero, zero
.Lrv64_sw_same_satp:

    ld      ra,  0*8(a1)
    ld      sp,  1*8(a1)
    ld      s0,  2*8(a1)
    ld      s1,  3*8(a1)
    ld      s2,  4*8(a1)
    ld      s3,  5*8(a1)
    ld      s4,  6*8(a1)
    ld      s5,  7*8(a1)
    ld      s6,  8*8(a1)
    ld      s7,  9*8(a1)
    ld      s8, 10*8(a1)
    ld      s9, 11*8(a1)
    ld      s10, 12*8(a1)
    ld      s11, 13*8(a1)
    ld      t0, 14*8(a1)

    # Restore callee-saved FP regs fs0..fs11 if incoming sstatus.FS != Off.
    li      t2, (3 << 13)
    and     t3, t0, t2
    beqz    t3, .Lrv64_sw_skip_fp_load
    csrs    sstatus, t2
    fld     f8,  16*8(a1)
    fld     f9,  17*8(a1)
    fld     f18, 18*8(a1)
    fld     f19, 19*8(a1)
    fld     f20, 20*8(a1)
    fld     f21, 21*8(a1)
    fld     f22, 22*8(a1)
    fld     f23, 23*8(a1)
    fld     f24, 24*8(a1)
    fld     f25, 25*8(a1)
    fld     f26, 26*8(a1)
    fld     f27, 27*8(a1)
.Lrv64_sw_skip_fp_load:

    csrw    sstatus, t0
    ret

# __r20_rv64_usercopy_from(a0 = dst, a1 = user_src, a2 = len) -> 0 on ok, 1 on fault
.balign 4
.globl __r20_rv64_usercopy_from
__r20_rv64_usercopy_from:
    beqz    a2, .Lucopy_ok
    li      t0, (1 << 18)
    csrs    sstatus, t0

    or      t1, a0, a1
    andi    t1, t1, 7
    bnez    t1, .Lucopy_from_byte_loop
    li      t2, 8
.Lucopy_from_qword_loop:
    bltu    a2, t2, .Lucopy_from_byte_loop
.Lucopy_from_qword_insn:
    ld      t3, 0(a1)
    sd      t3, 0(a0)
    addi    a0, a0, 8
    addi    a1, a1, 8
    addi    a2, a2, -8
    bnez    a2, .Lucopy_from_qword_loop
    j       .Lucopy_done_ok

.Lucopy_from_byte_loop:
    beqz    a2, .Lucopy_done_ok
.Lucopy_from_byte_insn:
    lbu     t3, 0(a1)
    sb      t3, 0(a0)
    addi    a0, a0, 1
    addi    a1, a1, 1
    addi    a2, a2, -1
    bnez    a2, .Lucopy_from_byte_loop
    j       .Lucopy_done_ok

# __r20_rv64_usercopy_to(a0 = user_dst, a1 = src, a2 = len) -> 0 on ok, 1 on fault
.balign 4
.globl __r20_rv64_usercopy_to
__r20_rv64_usercopy_to:
    beqz    a2, .Lucopy_ok
    li      t0, (1 << 18)
    csrs    sstatus, t0

    or      t1, a0, a1
    andi    t1, t1, 7
    bnez    t1, .Lucopy_to_byte_loop
    li      t2, 8
.Lucopy_to_qword_loop:
    bltu    a2, t2, .Lucopy_to_byte_loop
    ld      t3, 0(a1)
.Lucopy_to_qword_insn:
    sd      t3, 0(a0)
    addi    a0, a0, 8
    addi    a1, a1, 8
    addi    a2, a2, -8
    bnez    a2, .Lucopy_to_qword_loop
    j       .Lucopy_done_ok

.Lucopy_to_byte_loop:
    beqz    a2, .Lucopy_done_ok
    lbu     t3, 0(a1)
.Lucopy_to_byte_insn:
    sb      t3, 0(a0)
    addi    a0, a0, 1
    addi    a1, a1, 1
    addi    a2, a2, -1
    bnez    a2, .Lucopy_to_byte_loop

.Lucopy_done_ok:
    li      t0, (1 << 18)
    csrc    sstatus, t0
.Lucopy_ok:
    li      a0, 0
    ret

.Lucopy_fault:
    li      t0, (1 << 18)
    csrc    sstatus, t0
    li      a0, 1
    ret

.section __ex_table, "a", @progbits
.balign 8
    .quad .Lucopy_from_qword_insn
    .quad .Lucopy_fault
    .quad .Lucopy_from_byte_insn
    .quad .Lucopy_fault
    .quad .Lucopy_to_qword_insn
    .quad .Lucopy_fault
    .quad .Lucopy_to_byte_insn
    .quad .Lucopy_fault

.option pop
"#
);
