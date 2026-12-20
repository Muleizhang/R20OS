//! PSCI (`CPU_ON`, `SYSTEM_OFF`, `SYSTEM_RESET`), `TPIDR_EL1` Per-CPU state, and SMP bring-up.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::MAX_CPUS;

use crate::HHDM_OFFSET;

// --- PSCI 0.2+ 64-bit / SMC32 Function IDs ---

pub const PSCI_VERSION: u64 = 0x8400_0000;
pub const PSCI_SYSTEM_OFF: u64 = 0x8400_0008;
pub const PSCI_SYSTEM_RESET: u64 = 0x8400_0009;
pub const PSCI_CPU_ON_64: u64 = 0xC400_0003;

pub const PSCI_SUCCESS: i64 = 0;
pub const PSCI_NOT_SUPPORTED: i64 = -1;
pub const PSCI_INVALID_PARAMETERS: i64 = -2;
pub const PSCI_DENIED: i64 = -3;
pub const PSCI_ALREADY_ON: i64 = -4;

/// PSCI conduit method (`HVC` default on QEMU `virt`, `SMC` when running under EL3 firmware).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PsciConduit {
    Hvc = 0,
    Smc = 1,
}

static PSCI_CONDUIT: AtomicU8 = AtomicU8::new(PsciConduit::Hvc as u8);
static CPU_COUNT: AtomicUsize = AtomicUsize::new(1);

/// Per-CPU stack size for secondary CPUs (32 KiB each).
pub const SECONDARY_STACK_SIZE: usize = 32 * 1024;
/// Maximum number of statically pre-allocated secondary boot stacks (for CPUs 1..16).
pub const MAX_STATIC_SECONDARY_STACKS: usize = 15;

#[repr(C, align(16))]
struct CpuStack([u8; SECONDARY_STACK_SIZE]);

#[link_section = ".bss.stack"]
static mut SECONDARY_STACKS: [CpuStack; MAX_STATIC_SECONDARY_STACKS] =
    [const { CpuStack([0u8; SECONDARY_STACK_SIZE]) }; MAX_STATIC_SECONDARY_STACKS];

/// Cache-line-aligned per-CPU control block pointed to by `TPIDR_EL1`.
///
/// Field offsets are part of the assembly ABI (`boot.rs` & `trap.rs`):
/// - `+0x00`: `cpu_id: usize`
/// - `+0x08`: `kernel_stack_top: AtomicU64`
/// - `+0x10`: `mpidr: AtomicU64`
/// - `+0x18`: `entry_addr: AtomicU64`
#[repr(C, align(64))]
pub struct PerCpuBlock {
    pub cpu_id: usize,
    pub kernel_stack_top: AtomicU64,
    pub mpidr: AtomicU64,
    pub entry_addr: AtomicU64,
    pub online: AtomicBool,
    pub irq_depth: AtomicU32,
}

const _: () = assert!(core::mem::offset_of!(PerCpuBlock, cpu_id) == 0);
const _: () = assert!(core::mem::offset_of!(PerCpuBlock, kernel_stack_top) == 8);
const _: () = assert!(core::mem::offset_of!(PerCpuBlock, mpidr) == 16);
const _: () = assert!(core::mem::offset_of!(PerCpuBlock, entry_addr) == 24);

impl PerCpuBlock {
    const fn new(cpu_id: usize) -> Self {
        Self {
            cpu_id,
            kernel_stack_top: AtomicU64::new(0),
            mpidr: AtomicU64::new(cpu_id as u64),
            entry_addr: AtomicU64::new(0),
            online: AtomicBool::new(false),
            irq_depth: AtomicU32::new(0),
        }
    }
}

/// Global per-CPU control blocks (`TPIDR_EL1` points to `&PER_CPU[cpu_id]`).
#[no_mangle]
pub static PER_CPU: [PerCpuBlock; MAX_CPUS] = {
    let mut arr = [const { PerCpuBlock::new(0) }; MAX_CPUS];
    let mut i = 0;
    while i < MAX_CPUS {
        arr[i] = PerCpuBlock::new(i);
        i += 1;
    }
    arr
};

/// Configure the PSCI conduit (called after parsing `/psci/method` from FDT).
pub fn set_psci_conduit(conduit: PsciConduit) {
    PSCI_CONDUIT.store(conduit as u8, Ordering::Release);
}

#[inline]
pub fn psci_conduit() -> PsciConduit {
    if PSCI_CONDUIT.load(Ordering::Acquire) == PsciConduit::Smc as u8 {
        PsciConduit::Smc
    } else {
        PsciConduit::Hvc
    }
}

/// Record total logical CPU count discovered from FDT.
pub fn set_cpu_count(n: usize) {
    CPU_COUNT.store(n.clamp(1, MAX_CPUS), Ordering::Release);
}

#[inline]
pub fn cpu_count() -> usize {
    CPU_COUNT.load(Ordering::Acquire)
}

/// Record the hardware `MPIDR_EL1` affinity value (`reg` property from FDT) for `cpu_id`.
pub fn register_cpu_mpidr(cpu_id: usize, mpidr: u64) {
    if cpu_id < MAX_CPUS {
        PER_CPU[cpu_id].mpidr.store(mpidr, Ordering::Release);
    }
}

/// Read the current CPU's `MPIDR_EL1` affinity bits (`Aff3:Aff2:Aff1:Aff0`).
#[inline]
pub fn read_mpidr_affinity() -> u64 {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        let mpidr: u64;
        unsafe {
            core::arch::asm!("mrs {}, mpidr_el1", out(reg) mpidr, options(nomem, nostack, preserves_flags));
        }
        mpidr & 0x00FF_00FF_FFFF
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        0
    }
}

/// Install `TPIDR_EL1 = &PER_CPU[cpu_id]` and `TPIDRRO_EL0 = cpu_id` (for zero-trap vDSO `getcpu`).
pub fn init_percpu(cpu_id: usize, stack_top: u64) {
    let idx = cpu_id % MAX_CPUS;
    if stack_top != 0 {
        PER_CPU[idx].kernel_stack_top.store(stack_top, Ordering::Release);
    }
    PER_CPU[idx].online.store(true, Ordering::Release);

    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let ptr = &PER_CPU[idx] as *const PerCpuBlock as u64;
        core::arch::asm!(
            "msr tpidr_el1, {ptr}",
            "msr tpidrro_el0, {cid}",
            "isb",
            ptr = in(reg) ptr,
            cid = in(reg) idx as u64,
            options(nomem, nostack, preserves_flags)
        );
    }
}

/// Return the current logical CPU ID via `TPIDR_EL1` (O(1), lock-free).
#[inline]
pub fn cpu_id() -> usize {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let tpidr: u64;
        core::arch::asm!("mrs {}, tpidr_el1", out(reg) tpidr, options(nomem, nostack, preserves_flags));
        if tpidr != 0 {
            let block = &*(tpidr as *const PerCpuBlock);
            block.cpu_id
        } else {
            (read_mpidr_affinity() & 0xFF) as usize
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        0
    }
}

/// Return a reference to the current CPU's [`PerCpuBlock`].
#[inline]
pub fn current_percpu() -> &'static PerCpuBlock {
    &PER_CPU[cpu_id() % MAX_CPUS]
}

// =============================================================================
// IRQ Save/Restore & Halt
// =============================================================================

/// Save `DAIF` and mask IRQs (bit 7 = `I`). Returns previous `DAIF` value.
/// Note: intentionally omits `nomem` so the compiler cannot hoist/sink critical-section memory ops.
#[inline]
pub fn irq_save_disable() -> usize {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let daif: u64;
        core::arch::asm!(
            "mrs {}, daif",
            "msr daifset, #0x2",
            out(reg) daif,
            options(nostack, preserves_flags)
        );
        daif as usize
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        0
    }
}

/// Restore `DAIF` saved by [`irq_save_disable`].
/// Note: intentionally omits `nomem` so critical-section stores complete before IRQs re-enable.
#[inline]
pub fn irq_restore(flags: usize) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!(
            "msr daif, {}",
            in(reg) flags as u64,
            options(nostack, preserves_flags)
        );
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = flags;
    }
}

/// Unmask IRQs on the current CPU (`DAIF.I = 0`).
/// Note: intentionally omits `nomem` to preserve memory ordering across IRQ enable.
#[inline]
pub fn irq_enable() {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!("msr daifclr, #0x2", options(nostack, preserves_flags));
    }
}

/// Halt the current CPU until the next interrupt/event (`wfi`).
#[inline]
pub fn halt_cpu() {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!("wfi", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        core::hint::spin_loop();
    }
}

/// Set the EL0 user TLS register (`TPIDR_EL0`).
#[inline]
pub fn set_user_tls(tls: usize) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!("msr tpidr_el0, {}", in(reg) tls as u64, options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = tls;
    }
}

/// Read the EL0 user TLS register (`TPIDR_EL0`).
#[inline]
pub fn get_user_tls() -> usize {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let tls: u64;
        core::arch::asm!("mrs {}, tpidr_el0", out(reg) tls, options(nomem, nostack, preserves_flags));
        tls as usize
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        0
    }
}

// =============================================================================
// PSCI Calls (`HVC #0` / `SMC #0`)
// =============================================================================

/// Invoke a 4-argument PSCI call using the configured conduit (`HVC` or `SMC`).
#[inline]
pub fn psci_call(func: u64, arg0: u64, arg1: u64, arg2: u64) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let ret: i64;
        match psci_conduit() {
            PsciConduit::Hvc => {
                core::arch::asm!(
                    "hvc #0",
                    inout("x0") func => ret,
                    inout("x1") arg0 => _,
                    inout("x2") arg1 => _,
                    inout("x3") arg2 => _,
                    options(nomem, nostack)
                );
            }
            PsciConduit::Smc => {
                core::arch::asm!(
                    "smc #0",
                    inout("x0") func => ret,
                    inout("x1") arg0 => _,
                    inout("x2") arg1 => _,
                    inout("x3") arg2 => _,
                    options(nomem, nostack)
                );
            }
        }
        ret
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = (func, arg0, arg1, arg2);
        PSCI_NOT_SUPPORTED
    }
}

/// Power off the system cleanly via PSCI `SYSTEM_OFF` (`0x84000008`).
pub fn psci_system_off() -> ! {
    // Try configured conduit first, then fallback to the other conduit just in case.
    let _ = psci_call(PSCI_SYSTEM_OFF, 0, 0, 0);
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let alt = match psci_conduit() {
            PsciConduit::Hvc => PsciConduit::Smc,
            PsciConduit::Smc => PsciConduit::Hvc,
        };
        set_psci_conduit(alt);
        let _ = psci_call(PSCI_SYSTEM_OFF, 0, 0, 0);
        loop {
            core::arch::asm!("msr daifset, #0xf; wfi", options(nomem, nostack));
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    loop {
        core::hint::spin_loop();
    }
}

/// Reboot the system via PSCI `SYSTEM_RESET` (`0x84000009`).
pub fn psci_system_reset() -> ! {
    let _ = psci_call(PSCI_SYSTEM_RESET, 0, 0, 0);
    loop {
        halt_cpu();
    }
}

/// Clean data cache lines covering `[va, va + len)` to Point of Coherency (`dc cvac`)
/// using the hardware minimum data cache line size from `CTR_EL0.DminLine`,
/// so secondary CPUs booting with MMU/caches OFF observe up-to-date memory contents.
pub fn clean_dcache_poc(va: usize, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let ctr: u64;
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        let dmin_line = ((ctr >> 16) & 0xF) as u32;
        // CTR_EL0.DminLine encodes log2(number of 4-byte words); clamp conservatively to 16..=256.
        let line_size = (4usize << dmin_line.min(6)).max(16);
        let start = va & !(line_size - 1);
        let end = va.saturating_add(len);
        let mut cur = start;
        while cur < end {
            core::arch::asm!("dc cvac, {}", in(reg) cur, options(nostack, preserves_flags));
            cur = cur.saturating_add(line_size);
        }
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = (va, len);
    }
}

/// Allocate/return the static higher-half boot stack top for secondary CPU `cpu_id` (`1..=15`).
fn static_secondary_stack_top(cpu_id: usize) -> Option<u64> {
    if cpu_id == 0 || cpu_id > MAX_STATIC_SECONDARY_STACKS {
        return None;
    }
    let idx = cpu_id - 1;
    // SAFETY: Taking the raw base address of the static secondary stack array.
    let base = unsafe { core::ptr::addr_of!(SECONDARY_STACKS[idx].0) } as u64;
    Some((base + SECONDARY_STACK_SIZE as u64) & !0xFu64)
}

/// Start secondary CPU `cpu_id` via PSCI `CPU_ON` (`0xC4000003`).
///
/// - If `stack_top` is null, uses the static 32 KiB per-CPU secondary boot stack.
/// - If `entry_pa` is non-null, jumps to `entry_pa` (translated via HHDM if < HHDM_OFFSET) after
///   MMU/GIC/per-CPU bring-up; otherwise enters `r20_secondary_cpu_main(cpu_id)`.
pub fn start_cpu(cpu_id: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()> {
    if cpu_id == 0 || cpu_id >= MAX_CPUS {
        return Err(Errno::EINVAL);
    }
    if PER_CPU[cpu_id].online.load(Ordering::Acquire) {
        return Ok(());
    }

    let sp = if !stack_top.is_null() {
        stack_top.as_u64() & !0xFu64
    } else {
        static_secondary_stack_top(cpu_id).ok_or(Errno::ENOMEM)?
    };

    PER_CPU[cpu_id].kernel_stack_top.store(sp, Ordering::Release);
    if !entry_pa.is_null() {
        let entry_va = if entry_pa.as_u64() >= HHDM_OFFSET {
            entry_pa.as_u64()
        } else {
            entry_pa.as_u64() + HHDM_OFFSET
        };
        PER_CPU[cpu_id].entry_addr.store(entry_va, Ordering::Release);
    } else {
        PER_CPU[cpu_id].entry_addr.store(0, Ordering::Release);
    }

    // Flush boot page tables and PerCpuBlock to PoC for uncached secondary CPU entry.
    crate::boot::flush_boot_page_tables_poc();
    let block_va = &PER_CPU[cpu_id] as *const PerCpuBlock as usize;
    clean_dcache_poc(block_va, core::mem::size_of::<PerCpuBlock>());

    let target_mpidr = PER_CPU[cpu_id].mpidr.load(Ordering::Acquire);
    let secondary_pa = crate::boot::secondary_entry_pa();

    let rc = psci_call(PSCI_CPU_ON_64, target_mpidr, secondary_pa, cpu_id as u64);
    match rc {
        PSCI_SUCCESS | PSCI_ALREADY_ON => Ok(()),
        PSCI_INVALID_PARAMETERS => Err(Errno::EINVAL),
        PSCI_DENIED => Err(Errno::EPERM),
        _ => Err(Errno::EIO),
    }
}

/// Bring up all secondary CPUs `1..count` via PSCI `CPU_ON` and briefly wait for each to come online.
pub fn boot_secondary_cpus(count: usize) {
    let total = count.min(MAX_CPUS).min(MAX_STATIC_SECONDARY_STACKS + 1);
    if total <= 1 {
        return;
    }

    // Flush boot page tables once to PoC before waking any secondary CPU.
    crate::boot::flush_boot_page_tables_poc();

    for cpu in 1..total {
        if start_cpu(cpu, PhysAddr::ZERO, VirtAddr::ZERO).is_ok() {
            // Wait briefly for the secondary CPU to mark itself online.
            for _ in 0..2_000_000u32 {
                if PER_CPU[cpu].online.load(Ordering::Acquire) {
                    break;
                }
                core::hint::spin_loop();
            }
        }
    }
}

/// Rust entry point invoked on each secondary CPU after MMU, stack, VBAR, and `TPIDR_EL1` setup.
#[no_mangle]
pub extern "C" fn aarch64_secondary_main(cpu_id: usize) -> ! {
    // Initialize this CPU's banked GICv2 distributor state + CPU interface and local timer.
    crate::gic::init_cpu(cpu_id);
    crate::gic::timer_init_secondary();

    let idx = cpu_id % MAX_CPUS;
    PER_CPU[idx].online.store(true, Ordering::Release);

    let custom_entry = PER_CPU[idx].entry_addr.load(Ordering::Acquire);
    if custom_entry != 0 {
        // SAFETY: Caller passed a valid entry function pointer via `start_cpu`.
        let func: extern "C" fn(usize) -> ! = unsafe { core::mem::transmute(custom_entry as usize) };
        func(cpu_id);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn r20_secondary_cpu_main(cpu_id: usize) -> !;
        }
        unsafe { r20_secondary_cpu_main(cpu_id) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    loop {
        core::hint::spin_loop();
    }
}
