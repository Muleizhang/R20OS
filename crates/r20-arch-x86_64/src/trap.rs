//! x86_64 256-entry IDT, exception/IRQ/page-fault dispatch, `__ex_table` safe usercopy,
//! `SYSCALL`/`SYSRET` fast entry, kernel context switch (`switch_context`), ring-3 `enter_user`,
//! and Linux x86_64 `rt_sigframe` / `rt_sigreturn` helpers.

use core::any::Any;
use core::cell::UnsafeCell;
use core::mem::{offset_of, size_of};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{PageFaultInfo, TrapFrame, TrapRegs};
use r20_core::sched_iface::{sig, SigAction, SignalSet, SIG_DFL, SIG_IGN};
use r20_core::services::KernelServices;

use crate::cpu::{
    cli, hlt, is_canonical_user_range, lidt, read_cr2, rdmsr, sti, wrmsr, DescriptorTablePointer,
    EFER_LME, EFER_NXE, EFER_SCE, MSR_IA32_CSTAR, MSR_IA32_EFER, MSR_IA32_FMASK, MSR_IA32_STAR,
    RFLAGS_AC, RFLAGS_DF, RFLAGS_IF, RFLAGS_IOPL_MASK, RFLAGS_NT, RFLAGS_RESERVED1, RFLAGS_TF,
    USER_ADDR_LIMIT,
};
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use crate::cpu::MSR_IA32_LSTAR;
use crate::gdt::{SEL_UCS, SEL_UDS, STAR_MSR_VALUE};
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use crate::gdt::{IST_DOUBLE_FAULT, IST_MACHINE_CHECK, IST_NMI, SEL_KCS};
use crate::smp::{
    self, VECTOR_IPI_HALT, VECTOR_IPI_RESCHED, VECTOR_IPI_TLB, VECTOR_SPURIOUS, VECTOR_TIMER,
};
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use crate::smp::{CPU_LOCAL_OFF_KERNEL_RSP, CPU_LOCAL_OFF_USER_FS_BASE, CPU_LOCAL_OFF_USER_RSP};

/// Saved CPU register state across exceptions, hardware interrupts, and `SYSCALL`.
///
/// Total size is 192 bytes (`24 * 8`), preserving 16-byte stack alignment prior to
/// invoking Rust `extern "C"` dispatchers.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct X86TrapFrame {
    pub fs_base: u64,    // +0x00
    pub r15: u64,        // +0x08
    pub r14: u64,        // +0x10
    pub r13: u64,        // +0x18
    pub r12: u64,        // +0x20
    pub rbp: u64,        // +0x28
    pub rbx: u64,        // +0x30
    pub r11: u64,        // +0x38
    pub r10: u64,        // +0x40
    pub r9: u64,         // +0x48
    pub r8: u64,         // +0x50
    pub rax: u64,        // +0x58
    pub rcx: u64,        // +0x60
    pub rdx: u64,        // +0x68
    pub rsi: u64,        // +0x70
    pub rdi: u64,        // +0x78
    pub orig_rax: u64,   // +0x80
    pub vector: u64,     // +0x88
    pub error_code: u64, // +0x90
    pub rip: u64,        // +0x98
    pub cs: u64,         // +0xA0
    pub rflags: u64,     // +0xA8
    pub rsp: u64,        // +0xB0
    pub ss: u64,         // +0xB8
}

const _: () = {
    assert!(size_of::<X86TrapFrame>() == 192);
    assert!(offset_of!(X86TrapFrame, fs_base) == 0x00);
    assert!(offset_of!(X86TrapFrame, rax) == 0x58);
    assert!(offset_of!(X86TrapFrame, orig_rax) == 0x80);
    assert!(offset_of!(X86TrapFrame, rip) == 0x98);
    assert!(offset_of!(X86TrapFrame, cs) == 0xA0);
    assert!(offset_of!(X86TrapFrame, rflags) == 0xA8);
    assert!(offset_of!(X86TrapFrame, rsp) == 0xB0);
    assert!(offset_of!(X86TrapFrame, ss) == 0xB8);
};

impl X86TrapFrame {
    /// Create a clean ring-3 initial frame for entering userspace at `(rip, rsp, tls)`.
    pub const fn new_user(rip: u64, rsp: u64, tls: u64) -> Self {
        Self {
            fs_base: tls,
            r15: 0,
            r14: 0,
            r13: 0,
            r12: 0,
            rbp: 0,
            rbx: 0,
            r11: 0,
            r10: 0,
            r9: 0,
            r8: 0,
            rax: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
            orig_rax: 0,
            vector: 0,
            error_code: 0,
            rip,
            cs: SEL_UCS as u64,
            rflags: RFLAGS_IF | RFLAGS_RESERVED1,
            rsp,
            ss: SEL_UDS as u64,
        }
    }
}

impl TrapFrame for X86TrapFrame {
    #[inline]
    fn syscall_nr(&self) -> usize {
        self.orig_rax as usize
    }

    #[inline]
    fn args(&self) -> [usize; 6] {
        [
            self.rdi as usize,
            self.rsi as usize,
            self.rdx as usize,
            self.r10 as usize,
            self.r8 as usize,
            self.r9 as usize,
        ]
    }

    #[inline]
    fn ret(&self) -> usize {
        self.rax as usize
    }

    #[inline]
    fn set_ret(&mut self, val: usize) {
        self.rax = val as u64;
    }

    #[inline]
    fn ip(&self) -> usize {
        self.rip as usize
    }

    #[inline]
    fn set_ip(&mut self, ip: usize) {
        self.rip = ip as u64;
    }

    #[inline]
    fn sp(&self) -> usize {
        self.rsp as usize
    }

    #[inline]
    fn set_sp(&mut self, sp: usize) {
        self.rsp = sp as u64;
    }

    #[inline]
    fn tls(&self) -> usize {
        self.fs_base as usize
    }

    #[inline]
    fn set_tls(&mut self, tls: usize) {
        // Pure trap-frame mutation: never write live `MSR_IA32_FS_BASE` here because
        // `on_task_cloned` sets the child's TLS on `child_frame` while still running as parent.
        self.fs_base = tls as u64;
    }

    #[inline]
    fn flags(&self) -> usize {
        self.rflags as usize
    }

    #[inline]
    fn set_flags(&mut self, flags: usize) {
        // Keep interrupts enabled and forbid ring-3 IOPL escalation.
        let safe = ((flags as u64) & !RFLAGS_IOPL_MASK) | RFLAGS_IF | RFLAGS_RESERVED1;
        self.rflags = safe;
    }

    #[inline]
    fn reset_for_exec(&mut self, entry: usize, sp: usize, tls: usize) {
        *self = Self::new_user(entry as u64, sp as u64, tls as u64);
    }

    #[inline]
    fn is_user(&self) -> bool {
        (self.cs & 3) == 3
    }

    #[inline]
    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

// --- 256-entry 64-bit IDT ---

#[repr(C, packed)]
#[derive(Copy, Clone)]
pub struct IdtEntry {
    pub offset_lo: u16,
    pub selector: u16,
    pub ist: u8,
    pub type_attr: u8,
    pub offset_mid: u16,
    pub offset_hi: u32,
    pub zero: u32,
}

const _: () = assert!(size_of::<IdtEntry>() == 16);

impl IdtEntry {
    pub const fn missing() -> Self {
        Self {
            offset_lo: 0,
            selector: 0,
            ist: 0,
            type_attr: 0,
            offset_mid: 0,
            offset_hi: 0,
            zero: 0,
        }
    }

    pub const fn gate(handler: u64, selector: u16, ist: u8, dpl: u8, trap_gate: bool) -> Self {
        let gate_type: u8 = if trap_gate { 0x0F } else { 0x0E };
        let type_attr = 0x80 | ((dpl & 3) << 5) | gate_type;
        Self {
            offset_lo: (handler & 0xFFFF) as u16,
            selector,
            ist: ist & 0x7,
            type_attr,
            offset_mid: ((handler >> 16) & 0xFFFF) as u16,
            offset_hi: (handler >> 32) as u32,
            zero: 0,
        }
    }
}

struct SyncIdt(UnsafeCell<[IdtEntry; 256]>);
unsafe impl Sync for SyncIdt {}

static IDT: SyncIdt = SyncIdt(UnsafeCell::new([IdtEntry::missing(); 256]));

/// Optional external IRQ callback invoked for device interrupt vectors (`0x21..=0xFB`).
pub type ExternalIrqFn = fn(u8);
static EXTERNAL_IRQ_HANDLER: AtomicUsize = AtomicUsize::new(0);

/// Register a callback for external hardware IRQ vectors (`0x21..=0xFB`).
pub fn register_external_irq_handler(handler: ExternalIrqFn) {
    EXTERNAL_IRQ_HANDLER.store(handler as usize, Ordering::Release);
}

// --- `__ex_table` Safe Usercopy ---

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ExTableEntry {
    pub fault_ip: u64,
    pub fixup_ip: u64,
}

const _: () = assert!(size_of::<ExTableEntry>() == 16);

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
extern "C" {
    static __ex_table_start: ExTableEntry;
    static __ex_table_end: ExTableEntry;
    static r20_idt_stub_table: [u64; 256];
    fn r20_syscall_entry();
    fn __r20_usercopy_raw(dst: *mut u8, src: *const u8, len: usize) -> usize;
    fn r20_trap_return_now(frame_ptr: *const X86TrapFrame) -> !;
}

/// Look up a kernel faulting instruction pointer in `__ex_table`, returning its fixup RIP.
pub fn lookup_ex_table(rip: u64) -> Option<u64> {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    unsafe {
        let mut cur = core::ptr::addr_of!(__ex_table_start);
        let end = core::ptr::addr_of!(__ex_table_end);
        while cur < end {
            let entry = *cur;
            if entry.fault_ip == rip {
                return Some(entry.fixup_ip);
            }
            cur = cur.add(1);
        }
        None
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = rip;
        None
    }
}

/// Safely copy bytes from canonical user address `user_src` into kernel slice `dst`.
/// Returns `Err(Errno::EFAULT)` if the range is out of user bounds or faults.
pub fn usercopy_from(dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    if !is_canonical_user_range(user_src.as_u64(), dst.len()) {
        return Err(Errno::EFAULT);
    }
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    unsafe {
        let remaining = __r20_usercopy_raw(dst.as_mut_ptr(), user_src.as_ptr::<u8>(), dst.len());
        if remaining == 0 {
            Ok(dst.len())
        } else {
            Err(Errno::EFAULT)
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = user_src;
        Err(Errno::ENOSYS)
    }
}

/// Safely copy bytes from kernel slice `src` into canonical user address `user_dst`.
/// Returns `Err(Errno::EFAULT)` if the range is out of user bounds or faults.
pub fn usercopy_to(user_dst: VirtAddr, src: &[u8]) -> SysResult<usize> {
    if src.is_empty() {
        return Ok(0);
    }
    if !is_canonical_user_range(user_dst.as_u64(), src.len()) {
        return Err(Errno::EFAULT);
    }
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    unsafe {
        let remaining = __r20_usercopy_raw(user_dst.as_mut_ptr::<u8>(), src.as_ptr(), src.len());
        if remaining == 0 {
            Ok(src.len())
        } else {
            Err(Errno::EFAULT)
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = user_dst;
        Err(Errno::ENOSYS)
    }
}

/// Populate the global 256-entry IDT and load it on the BSP.
///
/// # Safety
/// Must be called once during BSP early boot after GDT initialization.
pub unsafe fn init_idt() {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let idt = &mut *IDT.0.get();
        for vec in 0..256usize {
            let handler = r20_idt_stub_table[vec];
            let ist = match vec {
                2 => IST_NMI,
                8 => IST_DOUBLE_FAULT,
                18 => IST_MACHINE_CHECK,
                _ => 0,
            };
            let dpl = match vec {
                3 | 0x80 => 3,
                _ => 0,
            };
            idt[vec] = IdtEntry::gate(handler, SEL_KCS, ist, dpl, false);
        }
    }
    load_idt();
}

/// Load the already-initialized IDT on the current CPU (used by both BSP and APs).
pub unsafe fn load_idt() {
    let idtr = DescriptorTablePointer {
        limit: (size_of::<[IdtEntry; 256]>() - 1) as u16,
        base: IDT.0.get() as u64,
    };
    lidt(&idtr);
}

/// Configure `IA32_EFER`, `IA32_STAR`, `IA32_LSTAR`, `IA32_CSTAR`, and `IA32_FMASK`
/// on the current CPU for fast 64-bit `SYSCALL`/`SYSRET`.
pub unsafe fn init_syscall_msrs() {
    let efer = rdmsr(MSR_IA32_EFER) | EFER_SCE | EFER_LME | EFER_NXE;
    wrmsr(MSR_IA32_EFER, efer);
    wrmsr(MSR_IA32_STAR, STAR_MSR_VALUE);
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        wrmsr(MSR_IA32_LSTAR, r20_syscall_entry as *const () as usize as u64);
    }
    wrmsr(MSR_IA32_CSTAR, 0);
    // Clear TF, IF, DF, IOPL, NT, and AC on SYSCALL entry.
    let fmask = RFLAGS_TF | RFLAGS_IF | RFLAGS_DF | RFLAGS_IOPL_MASK | RFLAGS_NT | RFLAGS_AC;
    wrmsr(MSR_IA32_FMASK, fmask);
}

// --- Rust Trap & Syscall Dispatchers ---

static BSP_TICK_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Periodically roll forward `VdsoPage` base timestamps on BSP to keep `delta * mult` small.
fn refresh_vdso_time_if_needed(cpu: usize) {
    if cpu != 0 {
        return;
    }
    let ticks = BSP_TICK_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    if ticks % 500 != 0 {
        return;
    }
    let now = crate::cpu::rdtsc();
    KernelServices::update_vdso(|v| {
        let mono = v.read_monotonic(now);
        let real = v.read_realtime(now);
        v.mono_sec = mono.tv_sec;
        v.mono_nsec = mono.tv_nsec;
        v.real_sec = real.tv_sec;
        v.real_nsec = real.tv_nsec;
        v.cycle_last = now;
    });
}

// Standard Linux `siginfo_t.si_code` values for synchronous CPU exceptions.
pub const SEGV_MAPERR: i32 = 1;
pub const SEGV_ACCERR: i32 = 2;
pub const ILL_ILLOPC: i32 = 1;
pub const FPE_INTDIV: i32 = 1;
pub const FPE_FLTINV: i32 = 7;
pub const BUS_ADRALN: i32 = 1;
pub const TRAP_BRKPT: i32 = 1;
pub const TRAP_TRACE: i32 = 2;

fn deliver_user_exception_signal(frame: &X86TrapFrame, signo: u32, si_code: i32, fault_addr: u64) {
    if let Some(sched) = KernelServices::sched() {
        let tid = sched.current_tid();
        let _ = sched.send_signal_tid_info(tid, signo, si_code, fault_addr);
        // Only force-terminate here if no custom user signal handler is installed;
        // otherwise let `KernelServices::on_user_return(frame)` deliver the signal handler.
        let has_custom_handler = sched
            .set_sigaction(signo, None)
            .map(|act| act.handler != SIG_DFL && act.handler != SIG_IGN)
            .unwrap_or(false);
        if !has_custom_handler
            && matches!(
                signo,
                sig::SIGSEGV | sig::SIGILL | sig::SIGFPE | sig::SIGBUS | sig::SIGTRAP
            )
        {
            r20_core::kerror!(
                "x86_64 unhandled user fault: pid={} vec={} sig={} code={} RIP={:#x} RSP={:#x} CR2={:#x} err={:#x}",
                sched.current_pid(),
                frame.vector,
                signo,
                si_code,
                frame.rip,
                frame.rsp,
                fault_addr,
                frame.error_code
            );
            KernelServices::on_process_exit(sched.current_pid());
            sched.exit_group(128 + signo as i32);
        }
    } else {
        panic!(
            "Unhandled user exception vec={} sig={} code={} RIP={:#x} RSP={:#x} CR2={:#x} err={:#x}",
            frame.vector, signo, si_code, frame.rip, frame.rsp, fault_addr, frame.error_code
        );
    }
}

#[no_mangle]
extern "C" fn r20_syscall_dispatch(frame: &mut X86TrapFrame) {
    KernelServices::dispatch_syscall(frame);
    KernelServices::on_user_return(frame);
}

#[no_mangle]
extern "C" fn r20_trap_dispatch(frame: &mut X86TrapFrame) {
    let vec = frame.vector as u8;
    handle_trap_inner(frame, vec);

    if frame.is_user() && !matches!(vec, 2 | 8 | 18 | VECTOR_SPURIOUS | VECTOR_IPI_HALT) {
        // Re-enable interrupts while servicing deferred polls, delivering pending user signals,
        // or preempting; `.Ltrap_iret_from_rsp` executes `cli` before `swapgs` + `iretq`.
        unsafe {
            sti();
        }
        KernelServices::on_user_return(frame);
    }
}

fn handle_trap_inner(frame: &mut X86TrapFrame, vec: u8) {
    match vec {
        // Page Fault (#PF)
        14 => {
            let cr2 = read_cr2();
            let err = frame.error_code;
            let is_present = (err & (1 << 0)) != 0;
            let is_write = (err & (1 << 1)) != 0;
            let is_user_hw = (err & (1 << 2)) != 0;
            let is_exec = (err & (1 << 4)) != 0;

            let fixup = if !frame.is_user() {
                lookup_ex_table(frame.rip)
            } else {
                None
            };

            // Dispatch demand-paging / COW faults for user addresses (including during usercopy).
            if (frame.is_user() || is_user_hw || fixup.is_some()) && cr2 < USER_ADDR_LIMIT {
                if frame.is_user() || (frame.rflags & (1 << 9)) != 0 {
                    // Preserve pre-fault IRQ enablement (mirrors Linux `exc_page_fault`):
                    // essential so kernel `usercopy` demand/COW faults do not spin on
                    // `AddressSpace` with IF=0 while another CPU waits for a TLB shootdown IPI.
                    unsafe {
                        sti();
                    }
                }
                let info = PageFaultInfo {
                    fault_addr: VirtAddr::new(cr2),
                    is_write,
                    is_exec,
                    is_user: frame.is_user() || is_user_hw || fixup.is_some(),
                    is_present,
                };
                if KernelServices::dispatch_page_fault(info).is_ok() {
                    return;
                }
            }

            if let Some(fixup_ip) = fixup {
                frame.rip = fixup_ip;
                return;
            }

            if frame.is_user() {
                let si_code = if is_present { SEGV_ACCERR } else { SEGV_MAPERR };
                deliver_user_exception_signal(frame, sig::SIGSEGV, si_code, cr2);
                return;
            }

            panic!(
                "Fatal kernel #PF at CR2={:#018x} RIP={:#018x} RSP={:#018x} err={:#x}",
                cr2, frame.rip, frame.rsp, err
            );
        }

        // Legacy `int 0x80` syscall vector (re-enable interrupts for blocking syscalls;
        // `.Ltrap_iret_from_rsp` executes `cli` before `swapgs` + `iretq`).
        0x80 => {
            unsafe {
                sti();
            }
            KernelServices::dispatch_syscall(frame);
        }

        // LAPIC Timer tick
        VECTOR_TIMER => {
            smp::lapic_eoi();
            // Re-arm default tick BEFORE `on_timer_tick` so scheduler can override with shorter deadline.
            smp::set_timer_ns(smp::DEFAULT_TICK_NS);
            let cpu = smp::current_cpu_id();
            refresh_vdso_time_if_needed(cpu);
            if cpu == 0 {
                // Lock-free signal to drain VirtIO-Net / VirtIO-Input / serial RX outside IRQ spinlocks.
                KernelServices::request_net_poll();
                KernelServices::request_driver_poll();
            }
            if let Some(sched) = KernelServices::sched() {
                sched.on_timer_tick(cpu);
            }
        }

        // TLB Shootdown IPI
        VECTOR_IPI_TLB => {
            crate::mm::handle_tlb_shootdown_ipi();
            smp::lapic_eoi();
        }

        // Reschedule IPI
        VECTOR_IPI_RESCHED => {
            smp::lapic_eoi();
        }

        // Halt IPI
        VECTOR_IPI_HALT => {
            smp::lapic_eoi();
            unsafe {
                cli();
                loop {
                    hlt();
                }
            }
        }

        // Spurious LAPIC interrupt (MUST NOT send EOI per Intel SDM)
        VECTOR_SPURIOUS => {}

        // CPU Exceptions (0..31 excluding #PF handled above)
        0..=31 => {
            if !frame.is_user() {
                if let Some(fixup_ip) = lookup_ex_table(frame.rip) {
                    frame.rip = fixup_ip;
                    return;
                }
                panic!(
                    "Fatal kernel exception vec={} err={:#x} RIP={:#018x} RSP={:#018x} CR2={:#018x}",
                    vec,
                    frame.error_code,
                    frame.rip,
                    frame.rsp,
                    read_cr2()
                );
            }
            let (signo, si_code, fault_addr) = match vec {
                0 => (sig::SIGFPE, FPE_INTDIV, frame.rip),
                1 => (sig::SIGTRAP, TRAP_TRACE, frame.rip),
                3 => (sig::SIGTRAP, TRAP_BRKPT, frame.rip),
                6 => (sig::SIGILL, ILL_ILLOPC, frame.rip),
                16 | 19 => (sig::SIGFPE, FPE_FLTINV, frame.rip),
                17 => (sig::SIGBUS, BUS_ADRALN, read_cr2()),
                _ => (sig::SIGSEGV, SEGV_ACCERR, frame.rip),
            };
            deliver_user_exception_signal(frame, signo, si_code, fault_addr);
        }

        // External device / IOAPIC / MSI IRQs
        _ => {
            let f = EXTERNAL_IRQ_HANDLER.load(Ordering::Acquire);
            if f != 0 {
                // SAFETY: only written by `register_external_irq_handler`.
                let handler: ExternalIrqFn = unsafe { core::mem::transmute(f) };
                handler(vec);
            }
            smp::lapic_eoi();
        }
    }
}

// --- Kernel Context Switch (`switch_context`) & Ring-3 Entry (`enter_user`) ---

/// Callee-saved x86_64 kernel thread context + 512-byte FXSAVE FPU/SSE state switched by [`switch_context`].
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TaskContext {
    pub rsp: u64,          // +0x00
    pub r15: u64,          // +0x08
    pub r14: u64,          // +0x10
    pub r13: u64,          // +0x18
    pub r12: u64,          // +0x20
    pub rbx: u64,          // +0x28
    pub rbp: u64,          // +0x30
    pub rip: u64,          // +0x38
    pub fxsave: [u8; 512], // +0x40 (16-byte aligned FXSAVE64 area: x87 + XMM0..15 + MXCSR)
}

const _: () = {
    assert!(size_of::<TaskContext>() == 576);
    assert!(core::mem::align_of::<TaskContext>() == 16);
    assert!(offset_of!(TaskContext, rsp) == 0x00);
    assert!(offset_of!(TaskContext, r15) == 0x08);
    assert!(offset_of!(TaskContext, rip) == 0x38);
    assert!(offset_of!(TaskContext, fxsave) == 0x40);
};

const fn default_fxsave_area() -> [u8; 512] {
    let mut fx = [0u8; 512];
    // Architectural reset values: x87 FCW = 0x037F (+0x00), MXCSR = 0x1F80 (+0x18).
    fx[0] = 0x7F;
    fx[1] = 0x03;
    fx[24] = 0x80;
    fx[25] = 0x1F;
    fx
}

impl Default for TaskContext {
    fn default() -> Self {
        Self {
            rsp: 0,
            r15: 0,
            r14: 0,
            r13: 0,
            r12: 0,
            rbx: 0,
            rbp: 0,
            rip: 0,
            fxsave: default_fxsave_area(),
        }
    }
}

impl TaskContext {
    /// Construct an initial kernel context that begins executing `entry` on `stack_top`.
    /// Leaves `rsp % 16 == 8` so an `extern "C"` entry function sees standard SysV call alignment.
    pub fn new(entry: u64, stack_top: u64) -> Self {
        Self {
            rsp: (stack_top & !0xFu64).saturating_sub(8),
            r15: 0,
            r14: 0,
            r13: 0,
            r12: 0,
            rbx: 0,
            rbp: 0,
            rip: entry,
            fxsave: default_fxsave_area(),
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
extern "C" {
    /// Switch callee-saved CPU registers and stack from `prev` to `next`.
    ///
    /// # Safety
    /// Both pointers must be valid, and `next` must reference a valid kernel stack and return RIP.
    pub fn switch_context(prev: *mut TaskContext, next: *const TaskContext);
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
pub unsafe extern "C" fn switch_context(_prev: *mut TaskContext, _next: *const TaskContext) {}

/// Enter user mode (Ring 3) directly using a complete [`X86TrapFrame`] and kernel stack top.
///
/// # Safety
/// `frame` must have a valid user `rip`/`rsp` mapped in the active CR3, and `kernel_stack_top`
/// must be a valid 16-byte-aligned kernel stack top for subsequent traps/syscalls.
pub unsafe fn enter_user(frame: &X86TrapFrame, kernel_stack_top: VirtAddr) -> ! {
    cli();
    let ksp = kernel_stack_top.as_u64() & !0xFu64;
    smp::set_current_kernel_stack(ksp);
    smp::set_user_fs_base(frame.fs_base);

    let mut sanitized = *frame;
    sanitized.cs = SEL_UCS as u64;
    sanitized.ss = SEL_UDS as u64;
    sanitized.rflags = (sanitized.rflags & !RFLAGS_IOPL_MASK) | RFLAGS_IF | RFLAGS_RESERVED1;

    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        // `iretq` replaces RSP with user RSP, and the next ring-3 trap/syscall reloads `ksp`
        // fresh from `TSS.rsp0` / `CpuLocal.kernel_rsp`, so switching RSP directly to `&sanitized`
        // is safe even when invoked from the same kernel stack.
        r20_trap_return_now(&sanitized as *const X86TrapFrame)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = sanitized;
        loop {
            core::hint::spin_loop();
        }
    }
}

/// Enter user mode (Ring 3) from a portable [`TrapRegs`] snapshot.
///
/// # Safety
/// Same requirements as [`enter_user`].
pub unsafe fn enter_user_regs(regs: &TrapRegs, kernel_stack_top: VirtAddr) -> ! {
    let mut frame = X86TrapFrame::new_user(regs.ip as u64, regs.sp as u64, regs.tls as u64);
    frame.rax = regs.ret as u64;
    frame.rdi = regs.args[0] as u64;
    frame.rsi = regs.args[1] as u64;
    frame.rdx = regs.args[2] as u64;
    frame.r10 = regs.args[3] as u64;
    frame.r8 = regs.args[4] as u64;
    frame.r9 = regs.args[5] as u64;
    if regs.flags != 0 {
        frame.rflags = regs.flags as u64;
    }
    enter_user(&frame, kernel_stack_top)
}

// --- Linux x86_64 Signal Frame (`rt_sigframe` / `rt_sigreturn`) ---

/// x86_64 ABI red zone size reserved below user RSP before pushing a signal frame.
pub const X86_RED_ZONE_SIZE: u64 = 128;

/// Linux `siginfo_t` (128 bytes).
///
/// Matches the Linux x86_64 `_sifields` union at offset `+0x10`:
/// - Fault signals (`SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE`/`SIGTRAP`, `si_code > 0`):
///   `+0x10` holds 64-bit `si_addr`.
/// - User/RT/child signals (`kill`/`tkill`/`SIGCHLD`):
///   `+0x10` holds `si_pid: i32` and `+0x14` holds `si_uid: u32`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct LinuxSigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub _pad0: i32,
    pub si_addr: u64,
    pub _pad1: [u8; 104],
}

const _: () = assert!(size_of::<LinuxSigInfo>() == 128);

impl LinuxSigInfo {
    /// Populate `siginfo_t` fields using the Linux x86_64 `_sifields` union layout.
    pub fn populate(
        &mut self,
        si_signo: i32,
        si_code: i32,
        si_addr: u64,
        si_pid: i32,
        si_uid: u32,
    ) {
        self.si_signo = si_signo;
        self.si_errno = 0;
        self.si_code = si_code;
        let is_fault_sig = matches!(
            si_signo as u32,
            sig::SIGSEGV | sig::SIGBUS | sig::SIGILL | sig::SIGFPE | sig::SIGTRAP
        );
        if (is_fault_sig && si_code > 0) || si_addr != 0 {
            self.si_addr = si_addr;
        } else {
            // Pack `_kill` / `_rt`: `si_pid` at +0x10 (lo 32) and `si_uid` at +0x14 (hi 32).
            self.si_addr = ((si_uid as u64) << 32) | (si_pid as u32 as u64);
        }
    }

    /// Extract `_kill.si_pid` from offset `+0x10`.
    #[inline]
    pub const fn si_pid(&self) -> i32 {
        (self.si_addr & 0xFFFF_FFFF) as u32 as i32
    }

    /// Extract `_kill.si_uid` from offset `+0x14`.
    #[inline]
    pub const fn si_uid(&self) -> u32 {
        (self.si_addr >> 32) as u32
    }
}

impl Default for LinuxSigInfo {
    fn default() -> Self {
        Self {
            si_signo: 0,
            si_errno: 0,
            si_code: 0,
            _pad0: 0,
            si_addr: 0,
            _pad1: [0; 104],
        }
    }
}

/// Linux `stack_t` (24 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct LinuxSigAltStack {
    pub ss_sp: u64,
    pub ss_flags: i32,
    pub _pad0: i32,
    pub ss_size: u64,
}

const _: () = assert!(size_of::<LinuxSigAltStack>() == 24);

/// Linux x86_64 `struct sigcontext` (`mcontext_t` layout).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct LinuxSigContext {
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub rdx: u64,
    pub rax: u64,
    pub rcx: u64,
    pub rsp: u64,
    pub rip: u64,
    pub eflags: u64,
    pub cs: u16,
    pub gs: u16,
    pub fs: u16,
    pub ss: u16,
    pub err: u64,
    pub trapno: u64,
    pub oldmask: u64,
    pub cr2: u64,
    pub fpstate: u64,
    pub reserved1: [u64; 8],
}

const _: () = assert!(size_of::<LinuxSigContext>() == 256);

/// Linux x86_64 `struct ucontext`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct LinuxUContext {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: LinuxSigAltStack,
    pub uc_mcontext: LinuxSigContext,
    pub uc_sigmask: u64,
}

/// Linux x86_64 `struct rt_sigframe` pushed onto the user stack on signal delivery.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct RtSigFrame {
    pub pretcode: u64,
    pub uc: LinuxUContext,
    pub info: LinuxSigInfo,
    /// Fallback inline `mov eax, 15; syscall` restorer trampoline if `SA_RESTORER` was not set.
    pub retcode_trampoline: [u8; 16],
}

const _: () = assert!(size_of::<LinuxUContext>() == 304);
const _: () = assert!(size_of::<RtSigFrame>() == 8 + 304 + 128 + 16);

/// Machine code for `mov eax, 15 (SYS_rt_sigreturn); syscall; ud2`.
pub const RT_SIGRETURN_TRAMPOLINE: [u8; 16] = [
    0xB8, 0x0F, 0x00, 0x00, 0x00, // mov eax, 15
    0x0F, 0x05, // syscall
    0x0F, 0x0B, // ud2
    0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
];

/// Build an [`RtSigFrame`] from the interrupted user trap frame with explicit `SA_SIGINFO` metadata.
pub fn build_rt_sigframe_with_info(
    frame: &X86TrapFrame,
    sig_num: u32,
    act: &SigAction,
    old_mask: SignalSet,
    si_code: i32,
    si_addr: u64,
    si_pid: i32,
    si_uid: u32,
    frame_va: u64,
) -> RtSigFrame {
    let restorer = if act.restorer != 0 {
        act.restorer as u64
    } else {
        frame_va + offset_of!(RtSigFrame, retcode_trampoline) as u64
    };

    let mut siginfo = LinuxSigInfo::default();
    siginfo.populate(sig_num as i32, si_code, si_addr, si_pid, si_uid);

    let mctx = LinuxSigContext {
        r8: frame.r8,
        r9: frame.r9,
        r10: frame.r10,
        r11: frame.r11,
        r12: frame.r12,
        r13: frame.r13,
        r14: frame.r14,
        r15: frame.r15,
        rdi: frame.rdi,
        rsi: frame.rsi,
        rbp: frame.rbp,
        rbx: frame.rbx,
        rdx: frame.rdx,
        rax: frame.rax,
        rcx: frame.rcx,
        rsp: frame.rsp,
        rip: frame.rip,
        eflags: frame.rflags,
        cs: frame.cs as u16,
        gs: 0,
        fs: 0,
        ss: frame.ss as u16,
        err: frame.error_code,
        trapno: frame.vector,
        oldmask: old_mask.bits(),
        cr2: si_addr,
        fpstate: 0,
        reserved1: [0; 8],
    };

    RtSigFrame {
        pretcode: restorer,
        uc: LinuxUContext {
            uc_flags: 0,
            uc_link: 0,
            uc_stack: LinuxSigAltStack::default(),
            uc_mcontext: mctx,
            uc_sigmask: old_mask.bits(),
        },
        info: siginfo,
        retcode_trampoline: RT_SIGRETURN_TRAMPOLINE,
    }
}

/// Build an [`RtSigFrame`] from the interrupted user trap frame.
pub fn build_rt_sigframe(
    frame: &X86TrapFrame,
    sig_num: u32,
    act: &SigAction,
    old_mask: SignalSet,
    fault_addr: u64,
    frame_va: u64,
) -> RtSigFrame {
    build_rt_sigframe_with_info(frame, sig_num, act, old_mask, 0, fault_addr, 0, 0, frame_va)
}

/// Deliver a POSIX signal by pushing `RtSigFrame` (with full `SA_SIGINFO` fields) onto the user
/// stack (respecting the 128-byte red zone and 16-byte SysV ABI alignment) and redirecting `frame`
/// to `act.handler`.
pub fn setup_rt_sigframe_with_info(
    frame: &mut X86TrapFrame,
    sig_num: u32,
    act: &SigAction,
    old_mask: SignalSet,
    si_code: i32,
    si_addr: u64,
    si_pid: i32,
    si_uid: u32,
) -> SysResult<()> {
    let frame_size = size_of::<RtSigFrame>() as u64;
    let raw_sp = frame
        .rsp
        .checked_sub(X86_RED_ZONE_SIZE + frame_size)
        .ok_or(Errno::EFAULT)?;
    // SysV x86_64 ABI requires `(rsp + 8) % 16 == 0` on function entry (`pretcode` sits at `[rsp]`).
    let aligned_sp = (raw_sp & !0xFu64).checked_sub(8).ok_or(Errno::EFAULT)?;

    let rt_frame = build_rt_sigframe_with_info(
        frame,
        sig_num,
        act,
        old_mask,
        si_code,
        si_addr,
        si_pid,
        si_uid,
        aligned_sp,
    );
    let bytes = unsafe {
        core::slice::from_raw_parts(
            (&rt_frame as *const RtSigFrame) as *const u8,
            size_of::<RtSigFrame>(),
        )
    };
    usercopy_to(VirtAddr::new(aligned_sp), bytes)?;

    frame.rsp = aligned_sp;
    frame.rip = act.handler as u64;
    frame.rdi = sig_num as u64;
    frame.rsi = aligned_sp + offset_of!(RtSigFrame, info) as u64;
    frame.rdx = aligned_sp + offset_of!(RtSigFrame, uc) as u64;
    frame.rax = 0;
    // Clear DF on handler entry per x86_64 ABI.
    frame.rflags &= !RFLAGS_DF;
    Ok(())
}

/// Deliver a POSIX signal by pushing `RtSigFrame` onto the user stack. Automatically enriches
/// `siginfo_t` (`si_code`, `si_addr`, `si_pid`, `si_uid`) from `SchedOps::take_fault_siginfo()`
/// when pending fault/sender metadata matches `sig_num`.
pub fn setup_rt_sigframe(
    frame: &mut X86TrapFrame,
    sig_num: u32,
    act: &SigAction,
    old_mask: SignalSet,
    fault_addr: u64,
) -> SysResult<()> {
    let (si_code, si_addr, si_pid, si_uid) = KernelServices::sched()
        .and_then(|s| s.take_fault_siginfo())
        .and_then(|(s_sig, code, addr, pid, uid)| {
            if s_sig == sig_num {
                let effective_addr = if addr != 0 { addr } else { fault_addr };
                Some((code, effective_addr, pid, uid))
            } else {
                None
            }
        })
        .unwrap_or((0, fault_addr, 0, 0));

    setup_rt_sigframe_with_info(
        frame, sig_num, act, old_mask, si_code, si_addr, si_pid, si_uid,
    )
}

/// Apply a previously saved `RtSigFrame` back into `frame` (used by `SYS_rt_sigreturn`).
pub fn apply_rt_sigframe(frame: &mut X86TrapFrame, rt: &RtSigFrame) -> SignalSet {
    let m = &rt.uc.uc_mcontext;
    frame.r8 = m.r8;
    frame.r9 = m.r9;
    frame.r10 = m.r10;
    frame.r11 = m.r11;
    frame.r12 = m.r12;
    frame.r13 = m.r13;
    frame.r14 = m.r14;
    frame.r15 = m.r15;
    frame.rdi = m.rdi;
    frame.rsi = m.rsi;
    frame.rbp = m.rbp;
    frame.rbx = m.rbx;
    frame.rdx = m.rdx;
    frame.rax = m.rax;
    frame.rcx = m.rcx;
    frame.rsp = m.rsp;
    frame.rip = m.rip;
    frame.rflags = (m.eflags & !RFLAGS_IOPL_MASK) | RFLAGS_IF | RFLAGS_RESERVED1;
    frame.cs = SEL_UCS as u64;
    frame.ss = SEL_UDS as u64;
    SignalSet(rt.uc.uc_sigmask)
}

/// Restore user context during `SYS_rt_sigreturn`, reading the `RtSigFrame` left on the user stack.
/// Note: `sa_restorer` is entered via `ret` from the signal handler, which popped `pretcode` (+8).
pub fn restore_rt_sigframe(frame: &mut X86TrapFrame) -> SysResult<SignalSet> {
    let frame_va = frame.rsp.checked_sub(8).ok_or(Errno::EFAULT)?;
    let mut buf = [0u8; size_of::<RtSigFrame>()];
    usercopy_from(&mut buf, VirtAddr::new(frame_va))?;
    let rt: RtSigFrame = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const RtSigFrame) };
    Ok(apply_rt_sigframe(frame, &rt))
}

// --- Minimal Assembly Stubs (IDT 256 vectors, SYSCALL/SYSRET, __ex_table usercopy, switch_context) ---

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
core::arch::global_asm!(
    r#"
    .altmacro
    .text

    .macro R20_ISR_NOERR vec
    .align 8
    r20_isr_\vec:
        push 0
        push \vec
        jmp r20_idt_common_stub
    .endm

    .macro R20_ISR_ERR vec
    .align 8
    r20_isr_\vec:
        push \vec
        jmp r20_idt_common_stub
    .endm

    .macro R20_EMIT_STUB vec
        .if \vec == 8 || \vec == 10 || \vec == 11 || \vec == 12 || \vec == 13 || \vec == 14 || \vec == 17 || \vec == 21 || \vec == 29 || \vec == 30
            R20_ISR_ERR \vec
        .else
            R20_ISR_NOERR \vec
        .endif
    .endm

    .set __v, 0
    .rept 256
        R20_EMIT_STUB %__v
        .set __v, __v + 1
    .endr

    .section .rodata
    .align 8
    .globl r20_idt_stub_table
r20_idt_stub_table:
    .macro R20_STUB_PTR vec
        .quad r20_isr_\vec
    .endm
    .set __v, 0
    .rept 256
        R20_STUB_PTR %__v
        .set __v, __v + 1
    .endr

    .text
    .align 16
r20_idt_common_stub:
    /* Stack on entry: [rsp+0]=vec, [rsp+8]=err, [rsp+16]=rip, [rsp+24]=cs, ... */
    test qword ptr [rsp + 24], 3
    jz 1f
    swapgs
1:
    push rax            /* orig_rax */
    push rdi
    push rsi
    push rdx
    push rcx
    push rax
    push r8
    push r9
    push r10
    push r11
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax, gs:[{off_fs}]
    push rax            /* fs_base */

    cld
    mov rdi, rsp
    call r20_trap_dispatch
    jmp .Ltrap_iret_from_rsp

    .align 16
    .globl r20_trap_return_now
r20_trap_return_now:
    mov rsp, rdi

    .align 16
.Ltrap_iret_from_rsp:
    cli
    pop rax             /* discard fs_base */
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    pop r11
    pop r10
    pop r9
    pop r8
    pop rax
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    add rsp, 24         /* skip orig_rax, vector, error_code */

    test qword ptr [rsp + 8], 3
    jz 2f
    swapgs
2:
    iretq

    /* Fast 64-bit SYSCALL / SYSRET entry */
    .align 16
    .globl r20_syscall_entry
r20_syscall_entry:
    swapgs
    mov gs:[{off_ursp}], rsp
    mov rsp, gs:[{off_krsp}]

    push {sel_uds}              /* ss */
    push qword ptr gs:[{off_ursp}] /* user rsp */
    push r11                    /* user rflags */
    push {sel_ucs}              /* cs */
    push rcx                    /* user rip */
    push 0                      /* error_code */
    push 0x80                   /* vector */
    push rax                    /* orig_rax (syscall_nr) */
    push rdi
    push rsi
    push rdx
    push rcx
    push rax
    push r8
    push r9
    push r10
    push r11
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push qword ptr gs:[{off_fs}] /* fs_base */

    cld
    sti
    mov rdi, rsp
    call r20_syscall_dispatch

    cli
    /* Fast SYSRETQ eligibility check:
     * 1) cs == SEL_UCS and ss == SEL_UDS
     * 2) rip is canonical user address (< 0x0000_8000_0000_0000)
     * 3) rip == rcx and rflags == r11 (no execve/sigreturn full-register hijack)
     */
    cmp qword ptr [rsp + 0xA0], {sel_ucs}
    jne .Ltrap_iret_from_rsp
    cmp qword ptr [rsp + 0xB8], {sel_uds}
    jne .Ltrap_iret_from_rsp
    mov rcx, [rsp + 0x98]       /* rip */
    mov r11, [rsp + 0xA8]       /* rflags */
    cmp rcx, [rsp + 0x60]       /* frame.rcx */
    jne .Ltrap_iret_from_rsp
    cmp r11, [rsp + 0x38]       /* frame.r11 */
    jne .Ltrap_iret_from_rsp
    mov rax, rcx
    shr rax, 47
    test rax, rax
    jnz .Ltrap_iret_from_rsp

    /* Fast SYSRETQ return */
    or r11, 0x202               /* ensure IF=1, reserved bit 1=1 */
    and r11, ~0x3000            /* clear IOPL */
    mov r15, [rsp + 0x08]
    mov r14, [rsp + 0x10]
    mov r13, [rsp + 0x18]
    mov r12, [rsp + 0x20]
    mov rbp, [rsp + 0x28]
    mov rbx, [rsp + 0x30]
    mov r10, [rsp + 0x40]
    mov r9,  [rsp + 0x48]
    mov r8,  [rsp + 0x50]
    mov rax, [rsp + 0x58]
    mov rdx, [rsp + 0x68]
    mov rsi, [rsp + 0x70]
    mov rdi, [rsp + 0x78]
    mov rsp, [rsp + 0xB0]       /* restore user rsp */
    swapgs
    sysretq

    /* __r20_usercopy_raw(rdi=dst, rsi=src, rdx=len) -> rax=remaining bytes (0=ok) */
    .align 16
    .globl __r20_usercopy_raw
__r20_usercopy_raw:
    cld
    mov rcx, rdx
    test rcx, rcx
    jz .Lusercopy_done
.Lusercopy_fault:
    rep movsb
.Lusercopy_done:
    mov rax, rcx
    ret
.Lusercopy_fixup:
    mov rax, rcx
    ret

    .section __ex_table, "a"
    .align 8
    .quad .Lusercopy_fault
    .quad .Lusercopy_fixup
    .previous

    /* switch_context(rdi=prev: *mut TaskContext, rsi=next: *const TaskContext) */
    .align 16
    .globl switch_context
switch_context:
    pop rax                     /* return address */
    mov [rdi + 0x00], rsp
    mov [rdi + 0x08], r15
    mov [rdi + 0x10], r14
    mov [rdi + 0x18], r13
    mov [rdi + 0x20], r12
    mov [rdi + 0x28], rbx
    mov [rdi + 0x30], rbp
    mov [rdi + 0x38], rax
    fxsave64 [rdi + 0x40]

    fxrstor64 [rsi + 0x40]
    mov rsp, [rsi + 0x00]
    mov r15, [rsi + 0x08]
    mov r14, [rsi + 0x10]
    mov r13, [rsi + 0x18]
    mov r12, [rsi + 0x20]
    mov rbx, [rsi + 0x28]
    mov rbp, [rsi + 0x30]
    jmp qword ptr [rsi + 0x38]
    "#,
    off_krsp = const CPU_LOCAL_OFF_KERNEL_RSP,
    off_ursp = const CPU_LOCAL_OFF_USER_RSP,
    off_fs = const CPU_LOCAL_OFF_USER_FS_BASE,
    sel_uds = const SEL_UDS,
    sel_ucs = const SEL_UCS,
);
