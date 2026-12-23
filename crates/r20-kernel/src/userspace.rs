//! R20 userspace runtime bridge inside `r20-kernel`:
//! - Arch vDSO ELF64 + `vvar` (`VdsoPage`) registration
//! - Per-task 64 KiB aligned kernel stacks and SMP-safe `in_switch` context-switch handoff
//! - Full-register `fork`/`clone` child cloning (`on_task_cloned` + `child_fork_trampoline`)
//! - Arch-native Linux `rt_sigframe` signal delivery & `rt_sigreturn` restoration
//! - Preemptive `on_user_return` hook & SMP secondary CPU idle loop
//! - PID 1 (`/init` -> fallback `/bin/busybox sh`) ELF64/shebang launch into userspace.

use alloc::alloc::{alloc, dealloc, Layout};
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{BootInfo, TrapFrame, TrapRegs};
use r20_core::mm_iface::AddressSpaceOps;
use r20_core::sched_iface::{
    sig, SchedOps, SigAction, TaskId, WaitStatus, SA_ONSTACK, SA_RESTORER,
};
use r20_core::services::KernelServices;
use r20_core::sync::{
    current_cpu_id, irq_restore, irq_save_disable, IrqSpinLock, LockRank, PerCpu, MAX_CPUS,
};
use r20_core::vfs_iface::{FileMode, OpenFlags};
use r20_sched::{SignalDeliveryOutcome, SIG_SETMASK};

use crate::cmdline::{BootConfig, BootMode};

/// Per-task kernel stack size (64 KiB, 4 KiB-aligned).
pub const KERNEL_STACK_SIZE: usize = 64 * 1024;
const KERNEL_STACK_ALIGN: usize = PAGE_SIZE;

// ---------------------------------------------------------------------------
// Architecture Adapter Glue (`x86_64` / `aarch64` / `riscv64` / `loongarch64`)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod arch_glue {
    use r20_core::addr::{PhysAddr, VirtAddr};
    use r20_core::errno::SysResult;
    use r20_core::sched_iface::{SigAction, SignalSet};

    pub type ArchTrapFrame = r20_arch_x86_64::trap::X86TrapFrame;
    pub type ArchKernelCtx = r20_arch_x86_64::trap::TaskContext;

    pub fn vdso_elf_bytes() -> &'static [u8] {
        r20_arch_x86_64::vdso::vdso_elf_bytes()
    }

    pub fn vdso_vvar_pa() -> PhysAddr {
        r20_arch_x86_64::vdso::vdso_vvar_pa()
    }

    pub fn vdso_rt_sigreturn_offset() -> usize {
        0
    }

    pub fn new_kernel_ctx(entry: usize, kstack_top: usize) -> ArchKernelCtx {
        ArchKernelCtx::new(entry as u64, kstack_top as u64)
    }

    pub fn new_user_frame(entry: u64, sp: u64, tls: u64) -> ArchTrapFrame {
        ArchTrapFrame::new_user(entry, sp, tls)
    }

    pub fn set_cpu_kstack(kstack_top: u64) {
        r20_arch_x86_64::smp::set_current_kernel_stack(kstack_top);
    }

    pub unsafe fn switch_ctx(prev: *mut ArchKernelCtx, next: *mut ArchKernelCtx) {
        r20_arch_x86_64::trap::switch_context(prev, next);
    }

    pub unsafe fn enter_user(frame: &ArchTrapFrame, kstack_top: VirtAddr) -> ! {
        r20_arch_x86_64::trap::enter_user(frame, kstack_top)
    }

    pub fn activate_kernel_page_table() {
        let root = r20_arch_x86_64::smp::boot_pml4_pa();
        if root != 0 {
            let cur = r20_arch_x86_64::cpu::read_cr3() & !0xFFFu64;
            if cur != (root & !0xFFFu64) {
                unsafe {
                    r20_arch_x86_64::cpu::write_cr3(root);
                }
            }
        }
    }

    pub fn current_pt_root() -> u64 {
        r20_arch_x86_64::cpu::read_cr3() & !0xFFFu64
    }

    #[inline]
    pub const fn irqs_enabled_in(flags: usize) -> bool {
        (flags & (1 << 9)) != 0
    }

    pub fn setup_sigframe(
        frame: &mut ArchTrapFrame,
        sig_num: u32,
        act: &SigAction,
        old_mask: SignalSet,
        _vdso_sigret: u64,
        alt_stack_top: Option<u64>,
        fault_info: Option<(i32, u64, i32, u32)>,
    ) -> SysResult<()> {
        let do_setup = |f: &mut ArchTrapFrame| -> SysResult<()> {
            if let Some((si_code, si_addr, si_pid, si_uid)) = fault_info {
                r20_arch_x86_64::trap::setup_rt_sigframe_with_info(
                    f, sig_num, act, old_mask, si_code, si_addr, si_pid, si_uid,
                )
            } else {
                r20_arch_x86_64::trap::setup_rt_sigframe(f, sig_num, act, old_mask, 0)
            }
        };
        if let Some(alt_top) = alt_stack_top {
            let orig_rsp = frame.rsp;
            frame.rsp = alt_top;
            if let Err(e) = do_setup(frame) {
                frame.rsp = orig_rsp;
                return Err(e);
            }
            let saved_rsp_va = frame.rsp
                + core::mem::offset_of!(r20_arch_x86_64::trap::RtSigFrame, uc) as u64
                + core::mem::offset_of!(r20_arch_x86_64::trap::LinuxUContext, uc_mcontext) as u64
                + core::mem::offset_of!(r20_arch_x86_64::trap::LinuxSigContext, rsp) as u64;
            r20_arch_x86_64::trap::usercopy_to(VirtAddr::new(saved_rsp_va), &orig_rsp.to_le_bytes())?;
            Ok(())
        } else {
            do_setup(frame)
        }
    }

    pub fn restore_sigframe(frame: &mut ArchTrapFrame) -> SysResult<SignalSet> {
        r20_arch_x86_64::trap::restore_rt_sigframe(frame)
    }
}

#[cfg(target_arch = "aarch64")]
mod arch_glue {
    use r20_core::addr::{PhysAddr, VirtAddr};
    use r20_core::errno::SysResult;
    use r20_core::sched_iface::{SigAction, SignalSet};

    pub type ArchTrapFrame = r20_arch_aarch64::trap::Aarch64TrapFrame;
    pub type ArchKernelCtx = r20_arch_aarch64::trap::CpuContext;

    pub fn vdso_elf_bytes() -> &'static [u8] {
        r20_arch_aarch64::vdso::vdso_image()
    }

    pub fn vdso_vvar_pa() -> PhysAddr {
        r20_arch_aarch64::vdso::vdso_vvar_pa()
    }

    pub fn vdso_rt_sigreturn_offset() -> usize {
        r20_arch_aarch64::vdso::lookup_vdso_symbol("__kernel_rt_sigreturn").unwrap_or(0)
    }

    pub fn new_kernel_ctx(entry: usize, kstack_top: usize) -> ArchKernelCtx {
        ArchKernelCtx::new_kernel(entry, kstack_top)
    }

    pub fn new_user_frame(entry: u64, sp: u64, tls: u64) -> ArchTrapFrame {
        ArchTrapFrame::new_user(VirtAddr::new(entry), VirtAddr::new(sp), tls as usize)
    }

    pub fn set_cpu_kstack(_kstack_top: u64) {}

    pub unsafe fn switch_ctx(prev: *mut ArchKernelCtx, next: *mut ArchKernelCtx) {
        // `r20-sched` has already updated hardware `TPIDR_EL0` to `next`'s TLS; sync it into
        // `next.tpidr_el0` so `__aarch64_switch_context` does not overwrite it with a stale copy.
        #[cfg(target_os = "none")]
        {
            let cur_tls: u64;
            core::arch::asm!("mrs {}, tpidr_el0", out(reg) cur_tls, options(nomem, nostack));
            (*next).tpidr_el0 = cur_tls;
        }
        r20_arch_aarch64::trap::switch_context(prev, next);
    }

    pub unsafe fn enter_user(frame: &ArchTrapFrame, kstack_top: VirtAddr) -> ! {
        r20_arch_aarch64::trap::enter_user_with_kstack(
            frame as *const ArchTrapFrame,
            kstack_top.as_u64(),
        )
    }

    pub fn activate_kernel_page_table() {
        r20_arch_aarch64::mm::activate_empty_ttbr0();
    }

    pub fn current_pt_root() -> u64 {
        #[cfg(target_os = "none")]
        {
            let v: u64;
            unsafe {
                core::arch::asm!("mrs {}, ttbr0_el1", out(reg) v, options(nomem, nostack));
            }
            v & 0x0000_FFFF_FFFF_F000
        }
        #[cfg(not(target_os = "none"))]
        {
            0
        }
    }

    #[inline]
    pub const fn irqs_enabled_in(flags: usize) -> bool {
        (flags & (1 << 7)) == 0
    }

    pub fn setup_sigframe(
        frame: &mut ArchTrapFrame,
        sig_num: u32,
        act: &SigAction,
        old_mask: SignalSet,
        vdso_sigret: u64,
        alt_stack_top: Option<u64>,
        fault_info: Option<(i32, u64, i32, u32)>,
    ) -> SysResult<()> {
        let do_setup = |f: &mut ArchTrapFrame| -> SysResult<()> {
            if let Some((si_code, si_addr, si_pid, si_uid)) = fault_info {
                r20_arch_aarch64::trap::setup_signal_frame_with_info(
                    f, sig_num, act, old_mask, vdso_sigret, si_code, si_addr, si_pid, si_uid,
                )
            } else {
                r20_arch_aarch64::trap::setup_signal_frame(f, sig_num, act, old_mask, vdso_sigret)
            }
        };
        if let Some(alt_top) = alt_stack_top {
            let orig_sp = frame.sp;
            frame.sp = alt_top;
            if let Err(e) = do_setup(frame) {
                frame.sp = orig_sp;
                return Err(e);
            }
            let saved_sp_va = frame.sp
                + core::mem::offset_of!(r20_arch_aarch64::trap::RtSigFrame, uc) as u64
                + core::mem::offset_of!(r20_arch_aarch64::trap::UContext, uc_mcontext) as u64
                + core::mem::offset_of!(r20_arch_aarch64::trap::SigContext, sp) as u64;
            r20_arch_aarch64::trap::usercopy_to(VirtAddr::new(saved_sp_va), &orig_sp.to_le_bytes())?;
            Ok(())
        } else {
            do_setup(frame)
        }
    }

    pub fn restore_sigframe(frame: &mut ArchTrapFrame) -> SysResult<SignalSet> {
        r20_arch_aarch64::trap::restore_signal_frame(frame)
    }
}

#[cfg(target_arch = "riscv64")]
mod arch_glue {
    use r20_core::addr::{PhysAddr, VirtAddr};
    use r20_core::errno::SysResult;
    use r20_core::sched_iface::{SigAction, SignalSet};

    pub type ArchTrapFrame = r20_arch_riscv64::trap::RiscvTrapFrame;
    pub type ArchKernelCtx = r20_arch_riscv64::trap::TaskContext;

    pub fn vdso_elf_bytes() -> &'static [u8] {
        r20_arch_riscv64::vdso::vdso_elf_image()
    }

    pub fn vdso_vvar_pa() -> PhysAddr {
        r20_arch_riscv64::vdso::vvar_page_pa()
    }

    pub fn vdso_rt_sigreturn_offset() -> usize {
        r20_arch_riscv64::vdso::rt_sigreturn_offset()
    }

    pub fn new_kernel_ctx(entry: usize, kstack_top: usize) -> ArchKernelCtx {
        ArchKernelCtx::new_kernel(entry, kstack_top, 0)
    }

    pub fn new_user_frame(entry: u64, sp: u64, tls: u64) -> ArchTrapFrame {
        ArchTrapFrame::new_user(VirtAddr::new(entry), VirtAddr::new(sp), tls as usize)
    }

    pub fn set_cpu_kstack(kstack_top: u64) {
        r20_arch_riscv64::plic::set_kernel_sp(kstack_top as usize);
    }

    pub unsafe fn switch_ctx(prev: *mut ArchKernelCtx, next: *mut ArchKernelCtx) {
        // `r20-sched` activates `next`'s page table BEFORE invoking the context-switch hook;
        // zero `next.satp` so `__r20_rv64_switch_context` never restores a stale `satp`.
        (*next).satp = 0;
        r20_arch_riscv64::trap::switch_context(prev, next);
    }

    pub unsafe fn enter_user(frame: &ArchTrapFrame, kstack_top: VirtAddr) -> ! {
        r20_arch_riscv64::trap::enter_user_frame(frame, kstack_top)
    }

    pub fn activate_kernel_page_table() {
        let kroot = r20_arch_riscv64::mm::kernel_root_pa();
        if !kroot.is_null() {
            let target = r20_arch_riscv64::mm::make_satp(kroot, 0);
            if r20_arch_riscv64::mm::read_satp() != target {
                r20_arch_riscv64::mm::write_satp(target);
            }
        }
    }

    pub fn current_pt_root() -> u64 {
        (r20_arch_riscv64::mm::read_satp() & ((1u64 << 44) - 1)) << 12
    }

    #[inline]
    pub const fn irqs_enabled_in(flags: usize) -> bool {
        (flags & (1 << 1)) != 0
    }

    pub fn setup_sigframe(
        frame: &mut ArchTrapFrame,
        sig_num: u32,
        act: &SigAction,
        old_mask: SignalSet,
        vdso_sigret: u64,
        alt_stack_top: Option<u64>,
        fault_info: Option<(i32, u64, i32, u32)>,
    ) -> SysResult<()> {
        let do_setup = |f: &mut ArchTrapFrame| -> SysResult<()> {
            if let Some((si_code, si_addr, si_pid, si_uid)) = fault_info {
                let mut info = r20_arch_riscv64::trap::SigInfo::default();
                info.si_signo = sig_num as i32;
                info.si_code = si_code;
                let is_fault = matches!(
                    sig_num,
                    r20_core::sched_iface::sig::SIGSEGV
                        | r20_core::sched_iface::sig::SIGBUS
                        | r20_core::sched_iface::sig::SIGILL
                        | r20_core::sched_iface::sig::SIGFPE
                        | r20_core::sched_iface::sig::SIGTRAP
                );
                if is_fault {
                    info._sifields[0] = si_addr as u32;
                    info._sifields[1] = (si_addr >> 32) as u32;
                } else {
                    info._sifields[0] = si_pid as u32;
                    info._sifields[1] = si_uid;
                }
                r20_arch_riscv64::trap::setup_rt_sigframe_with_info(
                    f,
                    sig_num,
                    act,
                    old_mask,
                    VirtAddr::new(vdso_sigret),
                    info,
                )
            } else {
                r20_arch_riscv64::trap::setup_rt_sigframe(
                    f,
                    sig_num,
                    act,
                    old_mask,
                    VirtAddr::new(vdso_sigret),
                )
            }
        };
        if let Some(alt_top) = alt_stack_top {
            let orig_sp = frame.regs[2];
            frame.regs[2] = alt_top as usize;
            if let Err(e) = do_setup(frame) {
                frame.regs[2] = orig_sp;
                return Err(e);
            }
            let saved_sp_va = (frame.regs[2] as u64)
                + core::mem::offset_of!(r20_arch_riscv64::trap::RtSigFrame, uc) as u64
                + core::mem::offset_of!(r20_arch_riscv64::trap::UContext, uc_mcontext) as u64
                + core::mem::offset_of!(r20_arch_riscv64::trap::SigContext, sc_regs) as u64
                + 16;
            r20_arch_riscv64::trap::usercopy_to(
                VirtAddr::new(saved_sp_va),
                &(orig_sp as u64).to_le_bytes(),
            )?;
            Ok(())
        } else {
            do_setup(frame)
        }
    }

    pub fn restore_sigframe(frame: &mut ArchTrapFrame) -> SysResult<SignalSet> {
        r20_arch_riscv64::trap::restore_rt_sigframe(frame)
    }
}

#[cfg(target_arch = "loongarch64")]
mod arch_glue {
    use r20_core::addr::{PhysAddr, VirtAddr};
    use r20_core::errno::SysResult;
    use r20_core::hal::TrapFrame;
    use r20_core::sched_iface::{SigAction, SignalSet};

    pub type ArchTrapFrame = r20_arch_loongarch64::trap::LoongArchTrapFrame;
    pub type ArchKernelCtx = r20_arch_loongarch64::trap::TaskContext;

    pub fn vdso_elf_bytes() -> &'static [u8] {
        r20_arch_loongarch64::vdso::vdso_elf_bytes()
    }

    pub fn vdso_vvar_pa() -> PhysAddr {
        r20_arch_loongarch64::vdso::vdso_vvar_pa()
    }

    pub fn vdso_rt_sigreturn_offset() -> usize {
        r20_arch_loongarch64::vdso::VDSO_RT_SIGRETURN_OFF
    }

    pub fn new_kernel_ctx(entry: usize, kstack_top: usize) -> ArchKernelCtx {
        ArchKernelCtx::new(entry as u64, kstack_top as u64, 0)
    }

    pub fn new_user_frame(entry: u64, sp: u64, tls: u64) -> ArchTrapFrame {
        let mut f = ArchTrapFrame::new_user(entry, sp, 0);
        f.set_tls(tls as usize);
        f
    }

    pub fn set_cpu_kstack(kstack_top: u64) {
        r20_arch_loongarch64::smp::set_kernel_sp(kstack_top);
    }

    pub unsafe fn switch_ctx(prev: *mut ArchKernelCtx, next: *mut ArchKernelCtx) {
        // `r20-sched` activates `next`'s PGDL BEFORE invoking the context-switch hook;
        // zero `next.pgdl` so `loongarch64_switch_context_asm` never restores a stale `PGDL`.
        (*next).pgdl = 0;
        r20_arch_loongarch64::trap::switch_context(prev, next);
    }

    pub unsafe fn enter_user(frame: &ArchTrapFrame, kstack_top: VirtAddr) -> ! {
        r20_arch_loongarch64::trap::enter_user(frame, kstack_top)
    }

    pub fn activate_kernel_page_table() {
        let safe = r20_arch_loongarch64::boot::boot_pgd_pa().as_u64() & !0xFFFu64;
        if safe != 0 && (r20_arch_loongarch64::csr::read_pgdl() & !0xFFFu64) != safe {
            r20_arch_loongarch64::csr::write_pgdl(safe);
            r20_arch_loongarch64::csr::invtlb_all_nonglobal();
        }
    }

    pub fn current_pt_root() -> u64 {
        r20_arch_loongarch64::csr::read_pgdl() & !0xFFFu64
    }

    #[inline]
    pub const fn irqs_enabled_in(flags: usize) -> bool {
        (flags & (1 << 2)) != 0
    }

    pub fn setup_sigframe(
        frame: &mut ArchTrapFrame,
        sig_num: u32,
        act: &SigAction,
        old_mask: SignalSet,
        vdso_sigret: u64,
        alt_stack_top: Option<u64>,
        fault_info: Option<(i32, u64, i32, u32)>,
    ) -> SysResult<()> {
        let vdso = if vdso_sigret != 0 {
            Some(VirtAddr::new(vdso_sigret))
        } else {
            None
        };
        let frame_va = r20_arch_loongarch64::trap::setup_rt_sigframe(
            frame,
            sig_num,
            act,
            old_mask,
            alt_stack_top.map(VirtAddr::new),
            vdso,
        )?;
        if let Some((si_code, si_addr, si_pid, si_uid)) = fault_info {
            let info_base =
                frame_va.as_u64() + core::mem::offset_of!(r20_arch_loongarch64::trap::RtSigFrame, info) as u64;
            let mut hdr = [0u8; 24];
            hdr[0..4].copy_from_slice(&(sig_num as i32).to_le_bytes());
            hdr[8..12].copy_from_slice(&si_code.to_le_bytes());
            let is_fault = matches!(
                sig_num,
                r20_core::sched_iface::sig::SIGSEGV
                    | r20_core::sched_iface::sig::SIGBUS
                    | r20_core::sched_iface::sig::SIGILL
                    | r20_core::sched_iface::sig::SIGFPE
                    | r20_core::sched_iface::sig::SIGTRAP
            );
            if is_fault {
                hdr[16..24].copy_from_slice(&si_addr.to_le_bytes());
            } else {
                hdr[16..20].copy_from_slice(&si_pid.to_le_bytes());
                hdr[20..24].copy_from_slice(&si_uid.to_le_bytes());
            }
            r20_arch_loongarch64::trap::usercopy_to(VirtAddr::new(info_base), &hdr)?;
        }
        Ok(())
    }

    pub fn restore_sigframe(frame: &mut ArchTrapFrame) -> SysResult<SignalSet> {
        r20_arch_loongarch64::trap::restore_rt_sigframe(frame)
    }
}

use arch_glue::{ArchKernelCtx, ArchTrapFrame};

// ---------------------------------------------------------------------------
// Per-Task Kernel Stack & Execution Context Table
// ---------------------------------------------------------------------------

/// Per-CPU bounce stack size (16 KiB, 4 KiB-aligned) used only on contended cross-CPU switches.
const BOUNCE_STACK_SIZE: usize = 16 * 1024;
/// Maximum number of recycled 64 KiB task kernel stacks retained in `KSTACK_CACHE`.
const KSTACK_CACHE_CAP: usize = 32;

/// Fixed-capacity inline stack pool (zero heap allocations under `LockRank::Driver`).
struct KstackPool {
    ptrs: [usize; KSTACK_CACHE_CAP],
    len: usize,
}

impl KstackPool {
    const fn new() -> Self {
        Self {
            ptrs: [0; KSTACK_CACHE_CAP],
            len: 0,
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.ptrs[self.len])
    }

    #[inline]
    fn push(&mut self, ptr: usize) -> bool {
        if self.len >= KSTACK_CACHE_CAP {
            return false;
        }
        self.ptrs[self.len] = ptr;
        self.len += 1;
        true
    }
}

/// Bounded recycled pool of 64 KiB 4 KiB-aligned kernel stacks (eliminates repeated 64 KiB
/// allocator calls and 64 KiB zeroing on `fork`/`clone` hot loops with zero heap allocation
/// under `LockRank::Driver`).
static KSTACK_CACHE: IrqSpinLock<KstackPool> =
    IrqSpinLock::with_rank(KstackPool::new(), LockRank::Driver);

struct KernelStack {
    base: *mut u8,
    size: usize,
}

unsafe impl Send for KernelStack {}
unsafe impl Sync for KernelStack {}

impl KernelStack {
    fn alloc_tracked() -> (Self, bool) {
        if let Some(raw) = KSTACK_CACHE.lock().pop() {
            return (
                Self {
                    base: raw as *mut u8,
                    size: KERNEL_STACK_SIZE,
                },
                false,
            );
        }
        (Self::alloc_size(KERNEL_STACK_SIZE), true)
    }

    #[cfg(test)]
    fn alloc() -> Self {
        Self::alloc_tracked().0
    }

    fn alloc_size(size: usize) -> Self {
        let layout = Layout::from_size_align(size, KERNEL_STACK_ALIGN)
            .expect("valid kernel stack layout");
        // SAFETY: layout has non-zero size and power-of-two alignment. Kernel stack frames
        // initialize their own slots; no full 64 KiB memset is required.
        let base = unsafe { alloc(layout) };
        assert!(!base.is_null(), "OOM allocating task kernel stack");
        Self { base, size }
    }

    #[inline]
    fn top(&self) -> u64 {
        ((self.base as usize) + self.size) as u64 & !0xFu64
    }
}

impl Drop for KernelStack {
    fn drop(&mut self) {
        if !self.base.is_null() {
            if self.size == KERNEL_STACK_SIZE && KSTACK_CACHE.lock().push(self.base as usize) {
                self.base = core::ptr::null_mut();
                return;
            }
            let layout = Layout::from_size_align(self.size, KERNEL_STACK_ALIGN).unwrap();
            unsafe {
                dealloc(self.base, layout);
            }
        }
    }
}

struct TaskExecState {
    _kstack: Option<KernelStack>,
    kstack_top: u64,
    ctx: UnsafeCell<ArchKernelCtx>,
    initial_frame: UnsafeCell<Option<ArchTrapFrame>>,
    /// `true` for the entire duration this task is executing on a CPU (from just before
    /// `switch_ctx` enters it until `finish_switch_on_current_cpu` after `switch_ctx` vacates
    /// its kernel stack). Prevents another SMP CPU from resuming a task whose `leave_cpu()`
    /// raced ahead of `context_switch_hook()`.
    on_cpu: AtomicBool,
    /// Per-task live `ArchTrapFrame` pointer captured during `kernel_syscall_entry` so
    /// `fork`/`clone` snapshots all callee-saved user registers cleanly even across SMP migration.
    active_trap_frame: AtomicUsize,
    /// Per-task re-entrancy guard for `on_user_return` (safe across preemption & CPU migration).
    in_user_return: AtomicBool,
    vdso_base: AtomicU64,
}

unsafe impl Send for TaskExecState {}
unsafe impl Sync for TaskExecState {}

const _: () = assert!(
    core::mem::align_of::<TaskExecState>() >= core::mem::align_of::<ArchKernelCtx>()
);

impl TaskExecState {
    fn new_with_stack_tracked(
        entry: usize,
        frame: Option<ArchTrapFrame>,
        vdso_base: u64,
    ) -> (Arc<Self>, bool) {
        let (stack, cache_miss) = KernelStack::alloc_tracked();
        let top = stack.top();
        let ctx = if entry != 0 {
            arch_glue::new_kernel_ctx(entry, top as usize)
        } else {
            ArchKernelCtx::default()
        };
        (
            Arc::new(Self {
                _kstack: Some(stack),
                kstack_top: top,
                ctx: UnsafeCell::new(ctx),
                initial_frame: UnsafeCell::new(frame),
                on_cpu: AtomicBool::new(false),
                active_trap_frame: AtomicUsize::new(0),
                in_user_return: AtomicBool::new(false),
                vdso_base: AtomicU64::new(vdso_base),
            }),
            cache_miss,
        )
    }

    fn new_with_stack(entry: usize, frame: Option<ArchTrapFrame>, vdso_base: u64) -> Arc<Self> {
        Self::new_with_stack_tracked(entry, frame, vdso_base).0
    }

    fn new_bounce() -> Arc<Self> {
        let stack = KernelStack::alloc_size(BOUNCE_STACK_SIZE);
        let top = stack.top();
        Arc::new(Self {
            _kstack: Some(stack),
            kstack_top: top,
            ctx: UnsafeCell::new(arch_glue::new_kernel_ctx(
                bounce_trampoline as *const () as usize,
                top as usize,
            )),
            initial_frame: UnsafeCell::new(None),
            on_cpu: AtomicBool::new(false),
            active_trap_frame: AtomicUsize::new(0),
            in_user_return: AtomicBool::new(false),
            vdso_base: AtomicU64::new(0),
        })
    }

    fn new_placeholder() -> Arc<Self> {
        Arc::new(Self {
            _kstack: None,
            kstack_top: 0,
            ctx: UnsafeCell::new(ArchKernelCtx::default()),
            initial_frame: UnsafeCell::new(None),
            on_cpu: AtomicBool::new(false),
            active_trap_frame: AtomicUsize::new(0),
            in_user_return: AtomicBool::new(false),
            vdso_base: AtomicU64::new(0),
        })
    }

    fn new_idle() -> Arc<Self> {
        // Give CPU 0 (and any CPU whose first idle entry comes from a running task blocking)
        // a real stack + `cpu_idle_trampoline` context so switching `task -> IDLE` never loads
        // a zeroed `rsp=0, rip=0` context. Secondary CPUs overwrite their slot's context on
        // their first `IDLE -> task` switch naturally.
        Self::new_with_stack(cpu_idle_trampoline as *const () as usize, None, 0)
    }
}

/// Global map from scheduler `TaskId` to per-task kernel stack & switch context.
static TASK_EXEC_TABLE: IrqSpinLock<BTreeMap<TaskId, Arc<TaskExecState>>> =
    IrqSpinLock::with_rank(BTreeMap::new(), LockRank::Driver);

/// Per-CPU idle context slots (used when switching between a task and an idle CPU loop).
static IDLE_EXEC_SLOTS: IrqSpinLock<Vec<Arc<TaskExecState>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);

/// Per-CPU bounce stack slots used only when a CPU switches `A -> B` while `B.on_cpu` is still
/// `true` on another CPU (releases `A.on_cpu` on the bounce stack before waiting for `B.on_cpu`,
/// guaranteeing zero deadlock on simultaneous `A <-> B` swaps across CPUs).
static BOUNCE_EXEC_SLOTS: IrqSpinLock<Vec<Arc<TaskExecState>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);

/// Per-CPU raw `Arc<TaskExecState>` target stashed for `bounce_trampoline`.
static BOUNCE_TARGET: PerCpu<AtomicUsize> =
    PerCpu::from_array([const { r20_core::sync::CachePadded::new(AtomicUsize::new(0)) }; MAX_CPUS]);

/// Per-CPU pointer to the outgoing `TaskExecState` whose `on_cpu` flag must be cleared by
/// `finish_switch_on_current_cpu()` once `switch_context` lands on the incoming stack.
static LAST_SWITCHED_OUT: PerCpu<AtomicUsize> =
    PerCpu::from_array([const { r20_core::sync::CachePadded::new(AtomicUsize::new(0)) }; MAX_CPUS]);

/// Lock-free per-CPU cached raw pointer to the currently executing task's `TaskExecState`
/// (`0` when IDLE or on the bounce stack). Eliminates `TASK_EXEC_TABLE` lock + `BTreeMap`
/// lookup + `Arc` refcount traffic on every syscall and user-return check.
static CURRENT_EXEC_PTR: PerCpu<AtomicUsize> =
    PerCpu::from_array([const { r20_core::sync::CachePadded::new(AtomicUsize::new(0)) }; MAX_CPUS]);

/// Per-CPU owning pin keeping the `TaskExecState` referenced by `CURRENT_EXEC_PTR[cpu]` alive
/// for the entire duration it runs on `cpu`.
static CURRENT_EXEC_PIN: PerCpu<IrqSpinLock<Option<Arc<TaskExecState>>>> =
    PerCpu::from_array([const {
        r20_core::sync::CachePadded::new(IrqSpinLock::with_rank(None, LockRank::Driver))
    }; MAX_CPUS]);

/// Update `cpu`'s cached active `TaskExecState` pointer and pin (must be called with local IRQs
/// disabled). Returns any previously pinned `Arc` for dropping outside locks.
#[inline]
#[must_use]
fn set_cpu_current_exec(
    cpu: usize,
    state: Option<&Arc<TaskExecState>>,
) -> Option<Arc<TaskExecState>> {
    let idx = cpu % MAX_CPUS;
    let ptr = state.map(|s| Arc::as_ptr(s) as usize).unwrap_or(0);
    let cloned = state.map(Arc::clone);
    let old = {
        let mut slot = CURRENT_EXEC_PIN.get_cpu(idx).lock();
        let prev = slot.take();
        *slot = cloned;
        prev
    };
    CURRENT_EXEC_PTR.get_cpu(idx).store(ptr, Ordering::Release);
    old
}

/// Lock-free O(1) lookup of the currently running task's `TaskExecState` raw pointer.
///
/// Briefly masks local IRQs for 2 loads so preemption/migration cannot read another CPU's slot.
/// The returned pointer remains valid for the duration of the current syscall/trap as long as
/// the caller stops dereferencing it before exiting the task (`TASK_EXEC_TABLE` never reaps a
/// live task or any task with `on_cpu == true`).
#[inline]
fn current_exec_state_ptr() -> *const TaskExecState {
    let flags = irq_save_disable();
    let cpu = current_cpu_id() % MAX_CPUS;
    let ptr = CURRENT_EXEC_PTR.get_cpu(cpu).load(Ordering::Acquire);
    irq_restore(flags);
    ptr as *const TaskExecState
}

/// Optional early syscall trace counter enabled only when `r20.trace=1` is on cmdline.
static TRACE_SYSCALLS_LEFT: AtomicUsize = AtomicUsize::new(0);

/// Default vDSO base VA observed during PID 1 / `execve` (used for `__vdso_rt_sigreturn`).
static GLOBAL_VDSO_BASE: AtomicU64 = AtomicU64::new(0);

/// Per-CPU pinned reference to the [`AddressSpaceOps`] currently loaded in hardware
/// (`CR3`/`TTBR0`/`SATP`/`PGDL`) on that CPU. Guarantees another SMP CPU reaping an exited
/// process can NEVER free a page-table root while this CPU still has it loaded in hardware.
static PER_CPU_ACTIVE_ASPACE: PerCpu<IrqSpinLock<Option<Arc<dyn AddressSpaceOps>>>> =
    PerCpu::from_array([const {
        r20_core::sync::CachePadded::new(IrqSpinLock::with_rank(None, LockRank::Driver))
    }; MAX_CPUS]);

/// Fast-path per-CPU cached page-table root PA matching `PER_CPU_ACTIVE_ASPACE`.
static PER_CPU_ACTIVE_ROOT: PerCpu<AtomicU64> =
    PerCpu::from_array([const { r20_core::sync::CachePadded::new(AtomicU64::new(0)) }; MAX_CPUS]);

/// Maximum pending deferred `AddressSpace` drops queued inline per CPU (zero heap alloc under
/// `LockRank::Driver` inside IRQ-disabled `context_switch_hook`).
const DEFERRED_DROP_CAP: usize = 16;

struct DeferredAspaceQueue {
    slots: [Option<Arc<dyn AddressSpaceOps>>; DEFERRED_DROP_CAP],
    len: usize,
}

impl DeferredAspaceQueue {
    const fn new() -> Self {
        Self {
            slots: [const { None }; DEFERRED_DROP_CAP],
            len: 0,
        }
    }
}

/// Per-CPU inline queue of unpinned [`AddressSpaceOps`] deferred from IRQ-disabled
/// `context_switch_hook` so `AddressSpace::drop` (which may acquire `r20-mm` locks / issue TLB
/// flushes) NEVER executes with local IRQs disabled and queuing NEVER invokes the heap allocator.
static DEFERRED_DROP_ASPACE: PerCpu<IrqSpinLock<DeferredAspaceQueue>> =
    PerCpu::from_array([const {
        r20_core::sync::CachePadded::new(IrqSpinLock::with_rank(
            DeferredAspaceQueue::new(),
            LockRank::Driver,
        ))
    }; MAX_CPUS]);

/// Fast-path per-CPU counter of deferred `AddressSpace` drops (`0` in the common case).
static DEFERRED_DROP_COUNT: PerCpu<AtomicUsize> =
    PerCpu::from_array([const { r20_core::sync::CachePadded::new(AtomicUsize::new(0)) }; MAX_CPUS]);

/// Queue `aspace` for dropping once local IRQs are enabled (safe to call under `irq_save_disable`
/// with zero heap allocations).
#[inline]
fn defer_aspace_drop(cpu: usize, aspace: Option<Arc<dyn AddressSpaceOps>>) {
    if let Some(a) = aspace {
        let idx = cpu % MAX_CPUS;
        let overflow = {
            let mut q = DEFERRED_DROP_ASPACE.get_cpu(idx).lock();
            if q.len < DEFERRED_DROP_CAP {
                let pos = q.len;
                q.slots[pos] = Some(a);
                q.len += 1;
                DEFERRED_DROP_COUNT.get_cpu(idx).fetch_add(1, Ordering::Release);
                None
            } else {
                Some(a)
            }
        };
        // Only reachable if >16 consecutive switches occur on a single CPU without draining.
        drop(overflow);
    }
}

/// Drop any deferred unpinned [`AddressSpaceOps`] on the current CPU.
/// MUST only be called when local IRQs are enabled so TLB shootdowns cannot deadlock.
#[inline]
fn drain_deferred_aspace_drops() {
    let cpu = current_cpu_id() % MAX_CPUS;
    if DEFERRED_DROP_COUNT.get_cpu(cpu).load(Ordering::Acquire) == 0 {
        return;
    }
    let mut local: [Option<Arc<dyn AddressSpaceOps>>; DEFERRED_DROP_CAP] =
        [const { None }; DEFERRED_DROP_CAP];
    let count = {
        let mut q = DEFERRED_DROP_ASPACE.get_cpu(cpu).lock();
        let n = q.len;
        for i in 0..n {
            local[i] = q.slots[i].take();
        }
        q.len = 0;
        DEFERRED_DROP_COUNT.get_cpu(cpu).store(0, Ordering::Release);
        n
    };
    for slot in &mut local[..count] {
        drop(slot.take());
    }
}

/// Pin the currently running task's [`AddressSpaceOps`] on `cpu`, returning any previously pinned
/// address space for caller-controlled dropping (strictly lock-free on `AddressSpace.inner` so
/// calling under `irq_save_disable` can never AB-BA deadlock with a remote TLB shootdown).
#[must_use]
fn sync_cpu_pinned_aspace(cpu: usize) -> Option<Arc<dyn AddressSpaceOps>> {
    let cur_aspace = KernelServices::sched().and_then(|s| s.current_address_space());
    let new_root = if cur_aspace.is_some() {
        // Lock-free hardware PT root read (`r20-sched` / `execve` already activated `cur_aspace`).
        arch_glue::current_pt_root()
    } else {
        // Kernel-only task with no user address space: switch hardware onto kernel PT BEFORE
        // unpinning any previous user address space.
        arch_glue::activate_kernel_page_table();
        0
    };
    let idx = cpu % MAX_CPUS;
    let old = {
        let mut slot = PER_CPU_ACTIVE_ASPACE.get_cpu(idx).lock();
        let prev = slot.take();
        *slot = cur_aspace.clone();
        prev
    };
    if let Some(ref prev) = old {
        let same = cur_aspace
            .as_ref()
            .map_or(false, |cur| Arc::ptr_eq(prev, cur));
        if !same {
            prev.deactivate_on_cpu(idx);
        }
    }
    PER_CPU_ACTIVE_ROOT
        .get_cpu(idx)
        .store(new_root, Ordering::Release);
    old
}

/// Switch `cpu` back to the permanent boot/kernel page table, clear `cpu` from the departing
/// address space's active-CPU TLB mask, and return its previously pinned user [`AddressSpaceOps`]
/// (never dropped while IRQs are disabled).
#[must_use]
fn release_cpu_aspace_to_kernel(cpu: usize) -> Option<Arc<dyn AddressSpaceOps>> {
    arch_glue::activate_kernel_page_table();
    let idx = cpu % MAX_CPUS;
    let old = {
        let mut slot = PER_CPU_ACTIVE_ASPACE.get_cpu(idx).lock();
        slot.take()
    };
    if let Some(ref aspace) = old {
        aspace.deactivate_on_cpu(idx);
    }
    PER_CPU_ACTIVE_ROOT
        .get_cpu(idx)
        .store(0, Ordering::Release);
    old
}

fn ensure_idle_slots() {
    let max_init = KernelServices::boot_info()
        .map(|b| (b.cpu_count as usize).max(1).min(MAX_CPUS))
        .unwrap_or(4);
    {
        let mut slots = IDLE_EXEC_SLOTS.lock();
        if slots.is_empty() {
            for i in 0..MAX_CPUS {
                if i < max_init {
                    slots.push(TaskExecState::new_idle());
                } else {
                    slots.push(TaskExecState::new_placeholder());
                }
            }
        }
    }
    {
        let mut bslots = BOUNCE_EXEC_SLOTS.lock();
        if bslots.is_empty() {
            for i in 0..MAX_CPUS {
                if i < max_init {
                    bslots.push(TaskExecState::new_bounce());
                } else {
                    bslots.push(TaskExecState::new_placeholder());
                }
            }
        }
    }
}

fn get_exec_state(tid: TaskId, cpu: usize) -> Arc<TaskExecState> {
    if tid == TaskId::INVALID {
        let slots = IDLE_EXEC_SLOTS.lock();
        return Arc::clone(&slots[cpu % MAX_CPUS]);
    }
    let mut table = TASK_EXEC_TABLE.lock();
    if let Some(st) = table.get(&tid) {
        return Arc::clone(st);
    }
    let st = TaskExecState::new_with_stack(0, None, GLOBAL_VDSO_BASE.load(Ordering::Relaxed));
    table.insert(tid, Arc::clone(&st));
    st
}

/// Complete the outgoing half of a context switch on the current CPU by clearing the outgoing
/// task's `on_cpu` flag (Linux `finish_task_switch` semantics).
#[inline]
pub fn finish_switch_on_current_cpu() {
    let ptr = LAST_SWITCHED_OUT.get().swap(0, Ordering::AcqRel);
    if ptr != 0 {
        // SAFETY: Stored by `context_switch_hook` via `Arc::into_raw`; reconstruct and release
        // `on_cpu` BEFORE dropping the temporary Arc reference.
        let prev_arc = unsafe { Arc::from_raw(ptr as *const TaskExecState) };
        prev_arc.on_cpu.store(false, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------
// Fork / Clone Trampoline & SMP Context Switch Hook
// ---------------------------------------------------------------------------

/// Invoked by `r20-sched` inside `clone_task_for` BEFORE the child task is enqueued onto any
/// runqueue. Snapshots the parent's full `ArchTrapFrame` (preserving every callee-saved GPR),
/// patches child return value `0` / stack / TLS, allocates a 64 KiB kernel stack, and installs
/// `child_fork_trampoline` as the child's initial kernel context entry.
fn on_task_cloned(parent_id: TaskId, child_id: TaskId, child_regs: &TrapRegs) {
    // Synchronously register the child's `r20-abi` ProcessContext (FdTable/CWD/rlimits) BEFORE
    // `r20-sched` enqueues `child_id` onto any SMP runqueue. Prevents a fast-exiting child from
    // racing ahead of `do_clone` and getting resurrected as a leaked zombie holding pipe FDs.
    let parent_pid = KernelServices::sched()
        .map(|s| s.current_pid())
        .unwrap_or(parent_id.as_u64() as r20_core::sched_iface::Pid);
    r20_abi::process::pre_register_cloned_process(
        parent_pid,
        parent_id.as_u64() as r20_core::sched_iface::Tid,
        child_id.as_u64() as r20_core::sched_iface::Pid,
    );

    // Snapshot both `vdso_base` and `active_trap_frame` directly from `parent_id`'s per-task
    // `TaskExecState` (immune to SMP preemption/migration during `clone_cow()`).
    let (parent_vdso, active_ptr) = TASK_EXEC_TABLE
        .lock()
        .get(&parent_id)
        .map(|s| {
            (
                s.vdso_base.load(Ordering::Relaxed),
                s.active_trap_frame.load(Ordering::Acquire),
            )
        })
        .unwrap_or_else(|| (GLOBAL_VDSO_BASE.load(Ordering::Relaxed), 0));

    let mut child_frame = if active_ptr != 0 {
        // SAFETY: `parent_state.active_trap_frame` points to the live parent `ArchTrapFrame`
        // on the parent's syscall stack for the duration of `kernel_syscall_entry`.
        unsafe { (&*(active_ptr as *const ArchTrapFrame)).clone() }
    } else {
        arch_glue::new_user_frame(
            child_regs.ip as u64,
            child_regs.sp as u64,
            child_regs.tls as u64,
        )
    };

    // Child returns `0` from `fork`/`vfork`/`clone`/`clone3`.
    child_frame.set_ret(0);
    if child_regs.sp != 0 {
        child_frame.set_sp(child_regs.sp);
    }
    if child_regs.tls != 0 {
        child_frame.set_tls(child_regs.tls);
    }
    if child_regs.ip != 0 && active_ptr == 0 {
        child_frame.set_ip(child_regs.ip);
    }

    let (state, stack_cache_miss) = TaskExecState::new_with_stack_tracked(
        child_fork_trampoline as *const () as usize,
        Some(child_frame),
        parent_vdso,
    );

    // Opportunistically reap kernel stacks of already-reaped tasks back into `KSTACK_CACHE`,
    // paced to every 16th clone (or immediately on a `KSTACK_CACHE` miss) so steady-state
    // `fork`/`pthread_create` loops skip scanning `TASK_EXEC_TABLE` & probing `sched` every call.
    static CLONE_REAP_TICK: core::sync::atomic::AtomicU32 =
        core::sync::atomic::AtomicU32::new(0);
    let do_reap_sweep =
        stack_cache_miss || (CLONE_REAP_TICK.fetch_add(1, Ordering::Relaxed) & 15) == 0;
    let maybe_reap: Option<Vec<TaskId>> = {
        let mut table = TASK_EXEC_TABLE.lock();
        table.insert(child_id, state);
        if do_reap_sweep && table.len() > 8 {
            Some(
                table
                    .iter()
                    .filter(|&(&tid, st)| {
                        tid != parent_id
                            && tid != child_id
                            && tid != TaskId(1)
                            && !st.on_cpu.load(Ordering::Acquire)
                    })
                    .map(|(&tid, _)| tid)
                    .collect(),
            )
        } else {
            None
        }
    };

    if let (Some(cands), Some(sched)) = (maybe_reap, r20_sched::scheduler()) {
        let mut dead = Vec::new();
        for tid in cands {
            if sched.is_task_reapable(tid) {
                dead.push(tid);
            }
        }
        if !dead.is_empty() {
            let mut removed = Vec::with_capacity(dead.len());
            {
                let mut table = TASK_EXEC_TABLE.lock();
                for tid in dead {
                    if let Some(st) = table.get(&tid) {
                        if !st.on_cpu.load(Ordering::Acquire) {
                            if let Some(arc) = table.remove(&tid) {
                                removed.push(arc);
                            }
                        }
                    }
                }
            }
            drop(removed);
        }
    }
}

/// Idle loop entry point used when a CPU (such as BSP CPU 0) switches from a blocked/exited
/// task into `TaskId::INVALID` for the first time.
extern "C" fn cpu_idle_trampoline() -> ! {
    let cpu = current_cpu_id() % MAX_CPUS;
    loop {
        finish_switch_on_current_cpu();
        if let Some(hal) = KernelServices::hal() {
            hal.irq_enable();
        }
        drain_deferred_aspace_drops();
        if r20_abi::process::has_active_timers() {
            r20_abi::process::check_expired_timers();
        }
        if let Some(sched) = r20_sched::scheduler() {
            let _ = sched.schedule_cpu_ex(cpu, false);
        }
        finish_switch_on_current_cpu();
        if let Some(hal) = KernelServices::hal() {
            hal.irq_enable();
            drain_deferred_aspace_drops();
            if KernelServices::has_pending_deferred_polls() {
                KernelServices::service_deferred_polls();
                continue;
            }
            let t0 = r20_core::perf::ticks_if_enabled();
            hal.halt();
            r20_core::perf::add_ticks(&r20_core::perf::PERF.idle_hlt_ticks, t0);
        } else {
            core::hint::spin_loop();
        }
    }
}

/// First kernel function executed by a newly forked/cloned child task on its fresh 64 KiB stack.
extern "C" fn child_fork_trampoline() -> ! {
    // 1. Release the previous task's `on_cpu` barrier on this CPU, then re-enable local IRQs
    //    and drain any deferred `AddressSpace` drops before touching user memory (`usercopy_to`).
    finish_switch_on_current_cpu();
    if let Some(hal) = KernelServices::hal() {
        hal.irq_enable();
    }
    drain_deferred_aspace_drops();

    // 2. Write deferred `CLONE_CHILD_SETTID` safely in the child's own address space with IRQs on
    //    (so a COW fault on the child stack/TLS page can resolve without deadlocking `schedule_cpu_ex`).
    if let Some(sched) = KernelServices::sched() {
        if let Some(ctid_ptr) = sched.take_pending_child_tid() {
            if let Some(hal) = KernelServices::hal() {
                let child_tid = sched.current_tid() as u32;
                let _ = hal.usercopy_to(VirtAddr::new(ctid_ptr as u64), &child_tid.to_le_bytes());
            }
        }
    }

    // 3. Fetch our cloned full `ArchTrapFrame` and kernel stack top.
    let tid = KernelServices::sched()
        .map(|s| s.current_task_id())
        .unwrap_or(TaskId::INVALID);
    let cpu = current_cpu_id() % MAX_CPUS;
    let state = get_exec_state(tid, cpu);
    let frame = unsafe { (*state.initial_frame.get()).take() }.unwrap_or_else(|| {
        arch_glue::new_user_frame(0, 0, 0)
    });
    let kstack_top = state.kstack_top;
    drop(state);

    // 4. Drop into userspace restoring all 16..32 GPRs with return register = 0.
    unsafe { arch_glue::enter_user(&frame, VirtAddr::new(kstack_top)) }
}

/// Per-CPU bounce trampoline invoked ONLY when switching `A -> B` while `B.on_cpu` is still
/// `true` on another CPU. Runs on CPU's private 16 KiB bounce stack so `A.on_cpu` is released
/// immediately (preventing `A <-> B` deadlock) before waiting for `B.on_cpu` and entering `B`.
extern "C" fn bounce_trampoline() -> ! {
    let _ = irq_save_disable();
    finish_switch_on_current_cpu();

    let cpu = current_cpu_id() % MAX_CPUS;
    let next_raw = BOUNCE_TARGET.get_cpu(cpu).swap(0, Ordering::AcqRel);
    assert!(next_raw != 0, "bounce_trampoline entered without target");
    // SAFETY: Stored by `context_switch_hook` via `Arc::into_raw`.
    let next_state = unsafe { Arc::from_raw(next_raw as *const TaskExecState) };

    while next_state
        .on_cpu
        .compare_exchange_weak(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        if let Some(hal) = KernelServices::hal() {
            hal.poll_tlb_shootdown();
        }
        core::hint::spin_loop();
    }

    if next_state.kstack_top != 0 {
        arch_glue::set_cpu_kstack(next_state.kstack_top);
    }
    let old_exec_pin = set_cpu_current_exec(cpu, Some(&next_state));
    drop(old_exec_pin);
    let next_ctx = next_state.ctx.get();
    drop(next_state);

    let mut scratch = ArchKernelCtx::default();
    // SAFETY: `scratch` is valid aligned local storage (never resumed) and `next_ctx` is owned
    // exclusively by this CPU via `on_cpu == true`.
    unsafe {
        arch_glue::switch_ctx(&mut scratch as *mut ArchKernelCtx, next_ctx);
    }
    unreachable!("bounce_trampoline resumed")
}

/// Registered with `r20_sched::Scheduler::register_context_switch_hook`.
/// Coordinates SMP stack handoff (`on_cpu` + deadlock-free bounce), updates per-CPU kernel trap
/// stack, maintains per-CPU page-table lifetime pins, and invokes `switch_context(prev, next)`.
fn context_switch_hook(prev_tid: TaskId, next_tid: TaskId) {
    if prev_tid == next_tid {
        return;
    }
    r20_core::perf::inc(&r20_core::perf::PERF.ctx_switches);

    let irq_flags = irq_save_disable();
    let cpu = current_cpu_id() % MAX_CPUS;

    // Maintain hardware page-table lifetime invariant across SMP CPUs without holding
    // `AddressSpace.inner` or dropping an `AddressSpace` while IRQs are disabled:
    // - Going IDLE (`next_tid == INVALID`): switch hardware off `prev`'s user root onto the
    //   permanent kernel page table BEFORE releasing `PER_CPU_ACTIVE_ASPACE[cpu]`.
    // - Switching to a task: pin `next`'s already-activated address space on `cpu`.
    // Any unpinned `AddressSpace` is deferred until local IRQs are re-enabled.
    let old_aspace = if next_tid == TaskId::INVALID {
        release_cpu_aspace_to_kernel(cpu)
    } else {
        sync_cpu_pinned_aspace(cpu)
    };
    defer_aspace_drop(cpu, old_aspace);

    let prev_state = get_exec_state(prev_tid, cpu);
    let next_state = get_exec_state(next_tid, cpu);

    // Record outgoing real task so `finish_switch_on_current_cpu()` releases `prev.on_cpu = false`
    // strictly AFTER we have moved off `prev`'s kernel stack. (Per-CPU idle slots never migrate.)
    if prev_tid != TaskId::INVALID {
        prev_state.on_cpu.store(true, Ordering::Release);
        let prev_raw = Arc::into_raw(Arc::clone(&prev_state)) as usize;
        let old = LAST_SWITCHED_OUT.get().swap(prev_raw, Ordering::AcqRel);
        if old != 0 {
            let leaked = unsafe { Arc::from_raw(old as *const TaskExecState) };
            leaked.on_cpu.store(false, Ordering::Release);
        }
    }

    let prev_ctx = prev_state.ctx.get();

    if next_tid != TaskId::INVALID {
        if prev_tid == TaskId::INVALID {
            // Switching from per-CPU IDLE -> task: nobody waits on our idle slot, so spin directly.
            while next_state
                .on_cpu
                .compare_exchange_weak(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                if let Some(hal) = KernelServices::hal() {
                    hal.poll_tlb_shootdown();
                }
                core::hint::spin_loop();
            }
        } else if next_state
            .on_cpu
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            // Contended `A -> B` switch (`B` is still vacating its stack on another CPU):
            // bounce through our private per-CPU bounce stack so `A.on_cpu` is released first.
            let bounce_state = {
                let bslots = BOUNCE_EXEC_SLOTS.lock();
                Arc::clone(&bslots[cpu % MAX_CPUS])
            };
            let bounce_ctx = bounce_state.ctx.get();
            unsafe {
                *bounce_ctx = arch_glue::new_kernel_ctx(
                    bounce_trampoline as *const () as usize,
                    bounce_state.kstack_top as usize,
                );
            }
            let target_raw = Arc::into_raw(next_state) as usize;
            let prev_target = BOUNCE_TARGET.get_cpu(cpu).swap(target_raw, Ordering::AcqRel);
            debug_assert!(prev_target == 0);
            // Clear per-CPU cached exec pointer while running on the bounce stack; `bounce_trampoline`
            // installs `next_state` once it claims `next_state.on_cpu`.
            let old_exec_pin = set_cpu_current_exec(cpu, None);
            drop(old_exec_pin);
            drop(prev_state);
            drop(bounce_state);

            unsafe {
                arch_glue::switch_ctx(prev_ctx, bounce_ctx);
            }

            finish_switch_on_current_cpu();
            irq_restore(irq_flags);
            if arch_glue::irqs_enabled_in(irq_flags) {
                drain_deferred_aspace_drops();
            }
            return;
        }
    }

    if next_state.kstack_top != 0 {
        arch_glue::set_cpu_kstack(next_state.kstack_top);
    }

    // Update per-CPU lock-free `CURRENT_EXEC_PTR` for the incoming task (or clear for IDLE).
    let old_exec_pin = if next_tid != TaskId::INVALID {
        set_cpu_current_exec(cpu, Some(&next_state))
    } else {
        set_cpu_current_exec(cpu, None)
    };
    drop(old_exec_pin);

    let next_ctx = next_state.ctx.get();

    // Drop local `Arc` clones before jumping stacks (`prev_raw` keeps `prev_state` alive until
    // `finish_switch_on_current_cpu()`, and `TASK_EXEC_TABLE`/`IDLE_EXEC_SLOTS` own both).
    drop(prev_state);
    drop(next_state);

    // SAFETY: Both `prev_ctx` and `next_ctx` are pinned inside heap `Arc<TaskExecState>`s and
    // serialized by `on_cpu`.
    unsafe {
        arch_glue::switch_ctx(prev_ctx, next_ctx);
    }

    // Back on our own stack after a future switch returns to us: release the task we switched from.
    finish_switch_on_current_cpu();
    irq_restore(irq_flags);
    if arch_glue::irqs_enabled_in(irq_flags) {
        drain_deferred_aspace_drops();
    }
}

// ---------------------------------------------------------------------------
// Syscall Wrapper, Signal Delivery, `rt_sigreturn`, and Preemptive User Return
// ---------------------------------------------------------------------------

/// Top-level syscall handler registered with `KernelServices::register_syscall_handler`.
/// Records the full `ArchTrapFrame` pointer in the per-task `TaskExecState` (via lock-free
/// per-CPU `CURRENT_EXEC_PTR`) for `fork`/`clone` and dispatches to `r20-abi`.
/// All 4 architecture trap paths invoke `KernelServices::on_user_return(frame)` right after
/// `dispatch_syscall(frame)` returns, avoiding duplicate user-return checks.
fn kernel_syscall_entry(frame: &mut dyn TrapFrame) {
    // Syscall handlers execute with IRQs enabled: drain any deferred `AddressSpace` drops first
    // (1 atomic load == 0 on the 99.9% fast path).
    drain_deferred_aspace_drops();

    let do_trace = TRACE_SYSCALLS_LEFT
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            if n > 0 { Some(n - 1) } else { None }
        })
        .is_ok();
    let (tr_nr, tr_a0, tr_a1, tr_ip) = if do_trace {
        (frame.syscall_nr(), frame.arg(0), frame.arg(1), frame.ip())
    } else {
        (0, 0, 0, 0)
    };

    if let Some(arch_frame) = frame
        .as_any_mut()
        .and_then(|a| a.downcast_mut::<ArchTrapFrame>())
    {
        // Lock-free per-CPU lookup (zero `TASK_EXEC_TABLE` lock, zero `BTreeMap`, zero `Arc` ops).
        let exec_ptr = current_exec_state_ptr();
        let frame_ptr = arch_frame as *mut ArchTrapFrame as usize;
        let saved_prev = if !exec_ptr.is_null() {
            // SAFETY: `exec_ptr` points to the current live task's `TaskExecState`, which cannot
            // be removed from `TASK_EXEC_TABLE` while the task is alive/running.
            unsafe { (*exec_ptr).active_trap_frame.swap(frame_ptr, Ordering::AcqRel) }
        } else {
            0
        };

        if do_trace {
            let pid = KernelServices::sched().map(|s| s.current_pid()).unwrap_or(0);
            r20_core::kinfo!(
                "[sc-in pid={}] nr={} a0={:#x} a1={:#x} a2={:#x} ip={:#x}",
                pid,
                tr_nr,
                tr_a0,
                tr_a1,
                arch_frame.arg(2),
                tr_ip
            );
        }

        r20_abi::syscall::dispatch_syscall_frame(arch_frame);

        // Migration-safe `execve` check: only touches `PER_CPU_ACTIVE_ASPACE` when hardware PT
        // root actually changed (`execve` replaced the process's address space).
        let cpu_hint = current_cpu_id() % MAX_CPUS;
        if arch_glue::current_pt_root() != PER_CPU_ACTIVE_ROOT.get_cpu(cpu_hint).load(Ordering::Relaxed)
        {
            let flags = irq_save_disable();
            let cur_cpu = current_cpu_id() % MAX_CPUS;
            let old = if arch_glue::current_pt_root()
                != PER_CPU_ACTIVE_ROOT.get_cpu(cur_cpu).load(Ordering::Relaxed)
            {
                sync_cpu_pinned_aspace(cur_cpu)
            } else {
                None
            };
            irq_restore(flags);
            drop(old);
            if !exec_ptr.is_null() {
                let vdso = GLOBAL_VDSO_BASE.load(Ordering::Acquire);
                if vdso != 0 {
                    unsafe {
                        (*exec_ptr).vdso_base.store(vdso, Ordering::Release);
                    }
                }
            }
        }

        if do_trace {
            let pid = KernelServices::sched().map(|s| s.current_pid()).unwrap_or(0);
            r20_core::kinfo!(
                "[sc-out pid={}] nr={} -> ret={}",
                pid,
                tr_nr,
                arch_frame.ret() as isize
            );
        }

        if !exec_ptr.is_null() {
            // SAFETY: Task is still alive (non-returning `exit`/`exit_group` never reach here).
            unsafe {
                (*exec_ptr).active_trap_frame.store(saved_prev, Ordering::Release);
            }
        }
    } else {
        r20_abi::syscall::dispatch_syscall_frame(frame);
    }
}

/// Arch-native `rt_sigreturn` handler registered with `KernelServices::register_sigreturn_hook`.
fn kernel_sigreturn(frame: &mut dyn TrapFrame) -> SysResult<()> {
    let arch_frame = frame
        .as_any_mut()
        .and_then(|a| a.downcast_mut::<ArchTrapFrame>())
        .ok_or(Errno::ENOSYS)?;

    let restored_mask = arch_glue::restore_sigframe(arch_frame)?;
    if let Some(sched) = r20_sched::scheduler() {
        let tid = sched.current_task_id();
        let mut dummy = TrapRegs::default();
        let _ = sched.rt_sigreturn_for(tid, &mut dummy);
        let _ = sched.sigprocmask_for(tid, SIG_SETMASK, Some(restored_mask));
    }
    Ok(())
}

/// Invoked before returning to userspace from syscalls, timer IRQs, and user exceptions.
/// Performs preemptive rescheduling when `need_resched` is set and delivers pending POSIX signals
/// using the architecture's native Linux `RtSigFrame` layout.
fn on_user_return(frame: &mut dyn TrapFrame) {
    if !frame.is_user() {
        return;
    }

    // Service deferred VirtIO-Net / VirtIO-Input polls safely outside IRQ spinlocks
    // (1 Relaxed atomic load on the 99.9% fast path when no tick/IRQ poll is pending).
    if KernelServices::has_pending_deferred_polls() {
        KernelServices::service_deferred_polls();
    }
    // Check armed POSIX process timers (`timer_create`/`setitimer`/`alarm`) with 0-overhead
    // fast path (1 Relaxed atomic load when no timers are armed).
    if r20_abi::process::has_active_timers() {
        r20_abi::process::check_expired_timers();
    }

    let Some(sched) = r20_sched::scheduler() else {
        return;
    };

    // 99.9% lock-free fast path: single-pass check for preemption or pending signals without
    // touching `TASK_EXEC_TABLE`, `Arc` refcounts, or repeated `cpu_id()` HAL vtable calls.
    let cpu = current_cpu_id() % MAX_CPUS;
    let has_saved_mask = r20_abi::process::has_saved_sigsuspend_masks();
    if !sched.needs_user_return_work(cpu) && !has_saved_mask {
        return;
    }
    let want_resched = sched.need_resched(cpu) && sched.can_preempt(cpu);
    let tid = sched.current_task_id();
    if tid == TaskId::INVALID {
        return;
    }
    let has_pending = !sched.pending_signals_for(tid).is_empty();
    if !want_resched && !has_pending && !has_saved_mask {
        return;
    }

    // Slow path: acquire per-task re-entrancy guard (never locks up a CPU across SMP migration).
    let task_state = get_exec_state(tid, cpu);
    if task_state.in_user_return.swap(true, Ordering::Acquire) {
        return;
    }

    // 1. Honor kernel preemption if this CPU's timer slice expired.
    if want_resched {
        let cur_cpu = current_cpu_id() % MAX_CPUS;
        if sched.need_resched(cur_cpu) && sched.can_preempt(cur_cpu) {
            let _ = sched.schedule_cpu_ex(cur_cpu, false);
        }
    }

    // 2. Re-check pending signals after potential preemption/migration.
    let saved_suspend_mask = if has_saved_mask {
        r20_abi::process::take_saved_sigsuspend_mask(sched.current_pid(), tid.as_u64() as i32)
    } else {
        None
    };
    let pending = sched.pending_signals_for(tid);
    let mut restored_via_sigframe = false;
    if !pending.is_empty() {
        let old_mask = sched
            .sigprocmask_for(tid, SIG_SETMASK, None)
            .unwrap_or_default();
        let restore_mask = saved_suspend_mask.unwrap_or(old_mask);
        // Capture pre-delivery `SigAction.flags` for the lowest unmasked pending signal so
        // `SA_SIGINFO`/`SA_ONSTACK`/`SA_RESTORER` are preserved even if `SA_RESETHAND` resets it.
        let deliverable = pending.0 & !old_mask.0;
        let predicted_sig = if deliverable != 0 {
            deliverable.trailing_zeros() + 1
        } else {
            0
        };
        let pre_flags = if predicted_sig != 0 {
            sched
                .set_sigaction_for(tid, predicted_sig, None)
                .map(|a| a.flags)
                .unwrap_or(0)
        } else {
            0
        };
        let orig_sp = frame.sp();
        let mut portable = frame.to_portable();
        let outcome =
            sched.deliver_pending_signal_with_copy(tid, &mut portable, 0, |_, _| Ok(()));

        match outcome {
            SignalDeliveryOutcome::None | SignalDeliveryOutcome::Continue => {}
            SignalDeliveryOutcome::Terminate { sig, .. } => {
                task_state.in_user_return.store(false, Ordering::Release);
                drop(task_state);
                let pid = sched.current_pid();
                if pid <= 1 {
                    r20_core::kerror!("PID 1 terminated by signal {}; powering off.", sig);
                    crate::boot::poweroff_or_halt();
                }
                r20_abi::process::unregister_process(pid);
                loop {
                    let cur_cpu = current_cpu_id() % MAX_CPUS;
                    let _ = sched.schedule_cpu_ex(cur_cpu, false);
                    if let Some(hal) = KernelServices::hal() {
                        hal.irq_enable();
                        drain_deferred_aspace_drops();
                        hal.halt();
                    } else {
                        core::hint::spin_loop();
                    }
                }
            }
            SignalDeliveryOutcome::Stop(_) => {
                task_state.in_user_return.store(false, Ordering::Release);
                drop(task_state);
                let cur_cpu = current_cpu_id() % MAX_CPUS;
                let _ = sched.schedule_cpu_ex(cur_cpu, false);
                return;
            }
            SignalDeliveryOutcome::InvokeHandler(setup) => {
                let mut vdso_base = task_state.vdso_base.load(Ordering::Relaxed);
                if vdso_base == 0 {
                    vdso_base = GLOBAL_VDSO_BASE.load(Ordering::Acquire);
                }
                let sigret_off = arch_glue::vdso_rt_sigreturn_offset() as u64;
                let vdso_sigret = if vdso_base != 0 && sigret_off != 0 {
                    vdso_base.wrapping_add(sigret_off)
                } else {
                    0
                };
                let mut flags = if setup.sig == predicted_sig {
                    pre_flags
                } else {
                    sched
                        .set_sigaction_for(tid, setup.sig, None)
                        .map(|a| a.flags)
                        .unwrap_or(0)
                };
                if setup.restorer != 0 {
                    flags |= SA_RESTORER;
                }
                if setup.on_altstack {
                    flags |= SA_ONSTACK;
                }
                let act = SigAction {
                    handler: setup.handler,
                    flags,
                    restorer: setup.restorer,
                    mask: restore_mask,
                };
                let alt_stack_top = if setup.on_altstack {
                    sched
                        .sigaltstack_for(tid, None, orig_sp)
                        .ok()
                        .and_then(|alt| alt.ss_sp.checked_add(alt.ss_size))
                        .map(|top| top as u64)
                } else {
                    None
                };

                let fault_info = KernelServices::sched()
                    .and_then(|s| s.take_fault_siginfo())
                    .filter(|&(s, _, _, _, _)| s == setup.sig)
                    .map(|(_, code, addr, pid, uid)| (code, addr, pid, uid));

                if let Some(arch_frame) = frame
                    .as_any_mut()
                    .and_then(|a| a.downcast_mut::<ArchTrapFrame>())
                {
                    if arch_glue::setup_sigframe(
                        arch_frame,
                        setup.sig,
                        &act,
                        restore_mask,
                        vdso_sigret,
                        alt_stack_top,
                        fault_info,
                    )
                    .is_err()
                    {
                        // Unwritable user stack during signal delivery -> force SIGSEGV.
                        task_state.in_user_return.store(false, Ordering::Release);
                        drop(task_state);
                        sched.do_exit_group(
                            tid,
                            WaitStatus::Signaled {
                                sig: sig::SIGSEGV,
                                core_dumped: true,
                            },
                        );
                        loop {
                            let cur_cpu = current_cpu_id() % MAX_CPUS;
                            let _ = sched.schedule_cpu_ex(cur_cpu, false);
                            if let Some(hal) = KernelServices::hal() {
                                hal.irq_enable();
                                drain_deferred_aspace_drops();
                                hal.halt();
                            }
                        }
                    }
                    restored_via_sigframe = true;
                } else {
                    frame.from_portable(&portable);
                }
            }
        }
    }
    if !restored_via_sigframe {
        if let Some(restore_mask) = saved_suspend_mask {
            let _ = sched.sigprocmask_for(tid, SIG_SETMASK, Some(restore_mask));
        }
    }

    task_state.in_user_return.store(false, Ordering::Release);
}

// ---------------------------------------------------------------------------
// Public Kernel Initialization, Secondary Idle Loop, and PID 1 Launch
// ---------------------------------------------------------------------------

/// Wire arch vDSO, syscall/signal/clone/user-return hooks, and scheduler context-switch bridge.
pub fn init_userspace_runtime(boot_info: &BootInfo) {
    ensure_idle_slots();

    // 1. Register arch embedded ELF64 vDSO image + exact `vvar` physical address.
    r20_abi::elf_loader::register_vdso_image(arch_glue::vdso_elf_bytes());
    let vvar_pa = arch_glue::vdso_vvar_pa();
    if !vvar_pa.is_null() {
        KernelServices::set_vdso_page_pa(vvar_pa);
    }

    // 2. Register syscall wrapper, full-register clone hook, user-return hook, and sigreturn hook.
    KernelServices::register_syscall_handler(kernel_syscall_entry);
    KernelServices::register_clone_task_hook(on_task_cloned);
    KernelServices::register_user_return_hook(on_user_return);
    KernelServices::register_sigreturn_hook(kernel_sigreturn);

    // 3. Pre-allocate PID 1's 64 KiB kernel stack (marked `on_cpu = true` since BSP is running it),
    //    install BSP's lock-free `CURRENT_EXEC_PTR`, and wire scheduler context switch hook.
    if let Some(sched) = r20_sched::scheduler() {
        let init_tid = sched.current_task_id();
        let init_state = TaskExecState::new_with_stack(0, None, 0);
        init_state.on_cpu.store(true, Ordering::Release);
        let flags = irq_save_disable();
        let boot_cpu = current_cpu_id() % MAX_CPUS;
        let old_pin = set_cpu_current_exec(boot_cpu, Some(&init_state));
        irq_restore(flags);
        drop(old_pin);
        TASK_EXEC_TABLE.lock().insert(init_tid, init_state);
        sched.register_context_switch_hook(context_switch_hook);
    }

    r20_core::kinfo!(
        "Userspace runtime wired: arch={} vdso={} B vvar_pa={}",
        boot_info.arch.as_str(),
        arch_glue::vdso_elf_bytes().len(),
        vvar_pa
    );
}

/// Secondary CPU (AP) idle scheduler loop. Steals and executes forked/cloned user tasks on SMP.
pub fn secondary_cpu_idle_loop(cpu_id: usize) -> ! {
    crate::boot::register_secondary_cpu_online(cpu_id);

    // Wait until BSP has finished `r20_mm::init`, `r20_sched::init`, `ensure_idle_slots()`, and
    // registered the context-switch hook. Never allocate 64 KiB idle stacks before Buddy+Slab
    // is active (early boot bump heap is only 256 KiB).
    loop {
        if let Some(sched) = r20_sched::scheduler() {
            if sched.has_context_switch_hook() {
                break;
            }
        }
        core::hint::spin_loop();
    }

    // Ensure idle slots exist even if this CPU booted lazily after `init_userspace_runtime`.
    ensure_idle_slots();

    loop {
        finish_switch_on_current_cpu();
        if let Some(hal) = KernelServices::hal() {
            hal.irq_enable();
        }
        drain_deferred_aspace_drops();
        if r20_abi::process::has_active_timers() {
            r20_abi::process::check_expired_timers();
        }
        if let Some(sched) = r20_sched::scheduler() {
            let _ = sched.schedule_cpu_ex(cpu_id, false);
        }
        finish_switch_on_current_cpu();
        if let Some(hal) = KernelServices::hal() {
            hal.irq_enable();
            drain_deferred_aspace_drops();
            if KernelServices::has_pending_deferred_polls() {
                KernelServices::service_deferred_polls();
                continue;
            }
            let t0 = r20_core::perf::ticks_if_enabled();
            hal.halt();
            r20_core::perf::add_ticks(&r20_core::perf::PERF.idle_hlt_ticks, t0);
        } else {
            core::hint::spin_loop();
        }
    }
}

/// Load PID 1 (`/init` or fallback `/bin/busybox sh`) via `r20-abi`'s ELF64/shebang loader
/// and drop into userspace on PID 1's dedicated 64 KiB kernel stack.
pub fn launch_pid1_or_poweroff(boot_info: &BootInfo, cfg: &BootConfig<'_>) -> ! {
    if cfg.trace {
        TRACE_SYSCALLS_LEFT.store(128, Ordering::Relaxed);
    }
    if cfg.mode == BootMode::Bringup {
        r20_core::kinfo!("Bringup mode complete; powering off.");
        crate::boot::poweroff_or_halt();
    }

    let envp = crate::boot::build_init_env(cfg);
    let mut candidates: Vec<(&str, Vec<String>)> = Vec::new();
    if let Some(custom) = cfg.init_path {
        candidates.push((custom, vec![String::from(custom)]));
    }
    if cfg.root_dev.is_some()
        || matches!(cfg.mode, BootMode::Desktop | BootMode::DesktopSmoke)
    {
        candidates.push((
            "/sbin/r20-desktop-init",
            vec![String::from("/sbin/r20-desktop-init")],
        ));
    }
    candidates.push(("/init", vec![String::from("/init")]));
    candidates.push((
        "/bin/busybox",
        vec![String::from("/bin/busybox"), String::from("sh")],
    ));
    candidates.push(("/bin/sh", vec![String::from("/bin/sh")]));

    let Some(vfs) = KernelServices::vfs() else {
        r20_core::kerror!("Init: VFS not registered; powering off.");
        crate::boot::poweroff_or_halt();
    };

    for (path, argv) in &candidates {
        if vfs
            .open("/", path, OpenFlags::O_RDONLY, FileMode::default())
            .is_err()
        {
            continue;
        }
        r20_core::kinfo!(
            "Init: loading PID 1 '{}' (mode={}, env={} vars)",
            path,
            cfg.mode.as_str(),
            envp.len()
        );
        match r20_abi::elf_loader::exec_from_vfs(boot_info.arch, "/", path, argv, &envp) {
            Ok(loaded) => {
                if !loaded.vdso_base.is_null() {
                    GLOBAL_VDSO_BASE.store(loaded.vdso_base.as_u64(), Ordering::Release);
                }
                let pid1_tid = r20_sched::scheduler()
                    .map(|s| s.current_task_id())
                    .unwrap_or(TaskId(1));
                let cpu = current_cpu_id() % MAX_CPUS;
                let state = get_exec_state(pid1_tid, cpu);
                if !loaded.vdso_base.is_null() {
                    state
                        .vdso_base
                        .store(loaded.vdso_base.as_u64(), Ordering::Release);
                }
                let kstack_top = state.kstack_top;
                drop(state);

                drop(sync_cpu_pinned_aspace(cpu));

                let frame = arch_glue::new_user_frame(
                    loaded.entry.as_u64(),
                    loaded.sp.as_u64(),
                    loaded.tls_base as u64,
                );
                r20_core::kinfo!(
                    "Init: entering userspace entry={} sp={} vdso={} kstack={:#x}",
                    loaded.entry,
                    loaded.sp,
                    loaded.vdso_base,
                    kstack_top
                );
                // SAFETY: `loaded` mapped the ELF segments, stack, and vDSO into PID 1's active
                // address space, and `kstack_top` is PID 1's 64 KiB aligned kernel stack.
                unsafe {
                    arch_glue::enter_user(&frame, VirtAddr::new(kstack_top));
                }
            }
            Err(e) => {
                r20_core::kwarn!("Init: failed to load '{}': {}", path, e);
            }
        }
    }

    r20_core::kerror!("Init: no runnable PID 1 image found; powering off.");
    crate::boot::poweroff_or_halt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use r20_core::sync::SpinLock;

    static TEST_GUARD: SpinLock<()> = SpinLock::with_rank((), LockRank::Vfs);

    #[test]
    fn test_kstack_cache_recycles_64k_stack() {
        let _guard = TEST_GUARD.lock();
        // Drain any preexisting cached stacks first so the test is deterministic.
        let mut drained = Vec::new();
        while let Some(p) = KSTACK_CACHE.lock().pop() {
            drained.push(p);
        }

        let s1 = KernelStack::alloc();
        let p1 = s1.base as usize;
        assert_eq!(s1.size, KERNEL_STACK_SIZE);
        assert_eq!(p1 % KERNEL_STACK_ALIGN, 0);
        assert_eq!(s1.top() % 16, 0);
        drop(s1);

        let s2 = KernelStack::alloc();
        let p2 = s2.base as usize;
        assert_eq!(p2, p1, "64 KiB KernelStack should be recycled from KSTACK_CACHE");
        drop(s2);

        // Restore drained pointers.
        for p in drained {
            if !KSTACK_CACHE.lock().push(p) {
                let layout = Layout::from_size_align(KERNEL_STACK_SIZE, KERNEL_STACK_ALIGN).unwrap();
                unsafe { dealloc(p as *mut u8, layout) };
            }
        }
    }

    #[test]
    fn test_current_exec_ptr_fast_path() {
        let _guard = TEST_GUARD.lock();
        let state = TaskExecState::new_with_stack(0, None, 0x7fff_fffe_0000);
        let expected = Arc::as_ptr(&state);
        let old1 = set_cpu_current_exec(0, Some(&state));
        drop(old1);
        assert_eq!(current_exec_state_ptr(), expected);

        let old2 = set_cpu_current_exec(0, None);
        assert!(old2.is_some());
        drop(old2);
        assert!(current_exec_state_ptr().is_null());
    }
}
