//! LoongArch64 Per-CPU (`CSR_SAVE0` / `CSR_TID`), IOCSR IPIs, mailbox `0x1048` SMP
//! secondary CPU bring-up, and deadlock-free remote TLB shootdown.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{checked_align_up_u64, PhysAddr, VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::MAX_CPUS;

#[cfg(target_arch = "loongarch64")]
use crate::csr::{
    dbar_release, iocsrrd_w, iocsrwr_d, iocsrwr_w, IOCSR_IPI_CLEAR, IOCSR_IPI_ENABLE,
    IOCSR_IPI_SEND, IOCSR_IPI_STATUS, IOCSR_MBUF_DATA_SHIFT, IOCSR_MBUF_SEND, IOCSR_SEND_BLOCKING,
    IOCSR_SEND_CPU_SHIFT,
};
use crate::csr::{self, dbar_full};

// ---------------------------------------------------------------------------
// IPI vector assignments
// ---------------------------------------------------------------------------

pub const IPI_BOOT_VECTOR: u32 = 0;
pub const IPI_RESCHEDULE_VECTOR: u32 = 1;
pub const IPI_TLB_FLUSH_VECTOR: u32 = 2;
pub const IPI_CALL_FUNC_VECTOR: u32 = 3;

const IPI_RESCHEDULE_BIT: u32 = 1 << IPI_RESCHEDULE_VECTOR;
const IPI_TLB_FLUSH_BIT: u32 = 1 << IPI_TLB_FLUSH_VECTOR;

/// Maximum single-page targeted invalidations before falling back to full `invtlb`.
const TLB_SHOOTDOWN_MAX_PAGES: usize = 16;

// ---------------------------------------------------------------------------
// Per-CPU state anchored in `CSR_SAVE0`
// ---------------------------------------------------------------------------

/// Cache-line-aligned per-CPU control block referenced by `CSR_SAVE0`.
///
/// Field offsets are part of the trap assembly ABI (`trap.rs`):
/// - `+0`: `kernel_sp` (loaded by `__trap_from_user`)
/// - `+8`: `cpu_id`
/// - `+16`: `current_task`
#[repr(C, align(64))]
pub struct PerCpuData {
    pub kernel_sp: UnsafeCell<u64>,
    pub cpu_id: AtomicU64,
    pub current_task: AtomicU64,
    pub hw_id: AtomicU64,
    pub need_resched: AtomicU32,
    pub online: AtomicU32,
    pub user_tls: AtomicU64,
}

// SAFETY: Each CPU mutates its own `kernel_sp` under local interrupt exclusion;
// all cross-CPU fields use atomics.
unsafe impl Sync for PerCpuData {}

pub const PERCPU_KSP_OFFSET: usize = core::mem::offset_of!(PerCpuData, kernel_sp);
pub const PERCPU_CPUID_OFFSET: usize = core::mem::offset_of!(PerCpuData, cpu_id);
pub const PERCPU_TASK_OFFSET: usize = core::mem::offset_of!(PerCpuData, current_task);

const _: () = assert!(PERCPU_KSP_OFFSET == 0);
const _: () = assert!(PERCPU_CPUID_OFFSET == 8);
const _: () = assert!(PERCPU_TASK_OFFSET == 16);

impl PerCpuData {
    const fn new() -> Self {
        Self {
            kernel_sp: UnsafeCell::new(0),
            cpu_id: AtomicU64::new(0),
            current_task: AtomicU64::new(0),
            hw_id: AtomicU64::new(0),
            need_resched: AtomicU32::new(0),
            online: AtomicU32::new(0),
            user_tls: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn set_kernel_sp(&self, ksp: u64) {
        // SAFETY: Only written by the owning CPU (or during early boot before CPU starts).
        unsafe {
            *self.kernel_sp.get() = ksp;
        }
    }

    #[inline]
    pub fn kernel_sp(&self) -> u64 {
        // SAFETY: Written only by the owning CPU.
        unsafe { *self.kernel_sp.get() }
    }
}

static PER_CPU: [PerCpuData; MAX_CPUS] = [const { PerCpuData::new() }; MAX_CPUS];

static CPU_COUNT: AtomicUsize = AtomicUsize::new(1);
static ONLINE_CPU_MASK: AtomicU64 = AtomicU64::new(1);

// Secondary CPU bring-up handoff tables (indexed by logical cpu_id).
#[no_mangle]
pub static loongarch64_secondary_stack_ptr: [AtomicU64; MAX_CPUS] =
    [const { AtomicU64::new(0) }; MAX_CPUS];
static SECONDARY_ENTRY_VA: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];

// Per-CPU remote TLB shootdown state:
// - `TLB_REQ_GEN` / `TLB_ACK_GEN`: monotonic generation counters per target CPU.
// - `TLB_PENDING_CMD`: single-word atomic command (`0` = none, `u64::MAX` = full flush,
//   or `page_aligned_start | ((pages - 1) & 0xF)` for `1..=16` targeted 4 KiB pages).
//   Concurrent senders to the same target CPU atomically escalate non-zero -> `u64::MAX`.
static TLB_REQ_GEN: [AtomicU32; MAX_CPUS] = [const { AtomicU32::new(0) }; MAX_CPUS];
static TLB_ACK_GEN: [AtomicU32; MAX_CPUS] = [const { AtomicU32::new(0) }; MAX_CPUS];
static TLB_PENDING_CMD: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];

/// Sentinel stored in `TLB_PENDING_CMD` requesting a full `invtlb 0` flush.
pub const TLB_CMD_FULL: u64 = u64::MAX;

/// Compute the exact 4 KiB page-aligned `(start_va, page_count)` covering `[va, va + len)`.
/// Returns `None` on empty range, zero VA, or address overflow (caller escalates to full flush).
#[inline]
pub const fn tlb_page_span(va: VirtAddr, len: usize) -> Option<(u64, usize)> {
    let raw = va.as_u64();
    if raw == 0 || len == 0 {
        return None;
    }
    let start = raw & !(PAGE_SIZE as u64 - 1);
    let end_raw = match raw.checked_add(len as u64) {
        Some(v) => v,
        None => return None,
    };
    let end = match checked_align_up_u64(end_raw, PAGE_SIZE as u64) {
        Some(v) => v,
        None => return None,
    };
    let pages = ((end - start) / (PAGE_SIZE as u64)) as usize;
    if pages == 0 {
        None
    } else {
        Some((start, pages))
    }
}

/// Encode `(va, len)` into a single-word `TLB_PENDING_CMD` entry.
#[inline]
pub const fn encode_tlb_cmd(va: VirtAddr, len: usize) -> u64 {
    match tlb_page_span(va, len) {
        Some((start, pages)) if pages <= TLB_SHOOTDOWN_MAX_PAGES => {
            start | ((pages as u64 - 1) & 0xF)
        }
        _ => TLB_CMD_FULL,
    }
}

/// Initialize Per-CPU control block, `CSR_SAVE0`, and `CSR_TID` on the current CPU.
pub fn init_percpu(cpu_id: usize, kernel_sp: u64) {
    let idx = cpu_id.min(MAX_CPUS - 1);
    let slot = &PER_CPU[idx];
    slot.set_kernel_sp(kernel_sp);
    slot.cpu_id.store(idx as u64, Ordering::Release);
    slot.hw_id.store(csr::read_cpuid() as u64, Ordering::Release);
    slot.online.store(1, Ordering::Release);

    // Anchor Per-CPU pointer in CSR_SAVE0 (used by trap entry & current_percpu).
    csr::write_save0(slot as *const PerCpuData as u64);
    // Expose exact logical CPU ID in CSR_TID for zero-trap userspace `rdtime.d` getcpu!
    csr::write_tid(idx as u32);

    if idx < 64 {
        ONLINE_CPU_MASK.fetch_or(1u64 << idx, Ordering::AcqRel);
    }
    dbar_full();
}

/// Return a reference to the current CPU's [`PerCpuData`] via `CSR_SAVE0`.
#[inline]
pub fn current_percpu() -> &'static PerCpuData {
    let ptr = csr::read_save0() as *const PerCpuData;
    if !ptr.is_null() {
        // SAFETY: `CSR_SAVE0` is exclusively set by `init_percpu` to `&PER_CPU[idx]`.
        unsafe { &*ptr }
    } else {
        let idx = csr::read_cpuid().min(MAX_CPUS - 1);
        &PER_CPU[idx]
    }
}

/// Return the current CPU's logical ID (`0..MAX_CPUS`).
#[inline]
pub fn cpu_id() -> usize {
    #[cfg(target_arch = "loongarch64")]
    {
        let ptr = csr::read_save0() as *const PerCpuData;
        if !ptr.is_null() {
            // SAFETY: `CSR_SAVE0` points to a `'static` `PerCpuData`.
            unsafe { (*ptr).cpu_id.load(Ordering::Relaxed) as usize }
        } else {
            csr::read_cpuid().min(MAX_CPUS - 1)
        }
    }
    #[cfg(not(target_arch = "loongarch64"))]
    {
        0
    }
}

/// Update the current CPU's kernel stack pointer used on the next user-to-kernel trap.
#[inline]
pub fn set_kernel_sp(ksp: u64) {
    current_percpu().set_kernel_sp(ksp);
}

/// Store the current task/thread pointer in both `PerCpuData` and `CSR_SAVE1`.
#[inline]
pub fn set_current_task(ptr: u64) {
    current_percpu().current_task.store(ptr, Ordering::Release);
    csr::write_save1(ptr);
}

/// Read the current task/thread pointer.
#[inline]
pub fn current_task() -> u64 {
    current_percpu().current_task.load(Ordering::Acquire)
}

/// Record the current user TLS value (`$tp`) in PerCpu without clobbering `current_task`/`CSR_SAVE1`.
#[inline]
pub fn set_user_tls(tls: u64) {
    current_percpu().user_tls.store(tls, Ordering::Release);
}

/// Read the cached user TLS value (`$tp`) for the current CPU.
#[inline]
pub fn user_tls() -> u64 {
    current_percpu().user_tls.load(Ordering::Acquire)
}

/// Atomically read and clear this CPU's pending reschedule flag (set by `IPI_RESCHEDULE`).
#[inline]
pub fn take_need_resched() -> bool {
    current_percpu().need_resched.swap(0, Ordering::AcqRel) != 0
}

/// Record total discovered CPU count (from FDT/firmware).
pub fn set_cpu_count(count: usize) {
    CPU_COUNT.store(count.clamp(1, MAX_CPUS), Ordering::Release);
}

/// Return total configured CPU count.
#[inline]
pub fn cpu_count() -> usize {
    CPU_COUNT.load(Ordering::Acquire)
}

/// Return bitmask of CPUs currently online.
#[inline]
pub fn online_cpu_mask() -> u64 {
    ONLINE_CPU_MASK.load(Ordering::Acquire)
}

/// Fetch secondary CPU handoff stack top for `cpu_id`.
#[inline]
pub fn secondary_stack_top(cpu_id: usize) -> u64 {
    if cpu_id < MAX_CPUS {
        loongarch64_secondary_stack_ptr[cpu_id].load(Ordering::Acquire)
    } else {
        0
    }
}

/// Fetch optional secondary CPU virtual entry function pointer for `cpu_id`.
#[inline]
pub fn secondary_entry_va(cpu_id: usize) -> u64 {
    if cpu_id < MAX_CPUS {
        SECONDARY_ENTRY_VA[cpu_id].load(Ordering::Acquire)
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// IOCSR IPIs & Mailbox `0x1048` SMP Bring-Up
// ---------------------------------------------------------------------------

/// Clear and enable all 32 IOCSR IPI action bits on the local CPU.
pub fn init_local_ipi() {
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        iocsrwr_w(0xFFFF_FFFF, IOCSR_IPI_CLEAR);
        iocsrwr_w(0xFFFF_FFFF, IOCSR_IPI_ENABLE);
        dbar_full();
    }
}

/// Send an IOCSR IPI to `target_cpu`.
///
/// Vectors `0..32` map directly to LoongArch IOCSR IPI action bits; higher portable
/// vectors (such as `r20-sched`'s `RESCHED_IPI_VECTOR = 0xFC`) map to
/// [`IPI_RESCHEDULE_VECTOR`] so cross-architecture scheduler IPIs wake remote CPUs.
pub fn send_ipi(target_cpu: usize, vector: u32) {
    if target_cpu >= MAX_CPUS {
        return;
    }
    let hw_vec = if vector < 32 {
        vector
    } else {
        IPI_RESCHEDULE_VECTOR
    };
    #[cfg(target_arch = "loongarch64")]
    unsafe {
        let val = (IOCSR_SEND_BLOCKING as u32)
            | (hw_vec & 0x1F)
            | (((target_cpu as u32) & 0x3FF) << IOCSR_SEND_CPU_SHIFT);
        dbar_release();
        iocsrwr_w(val, IOCSR_IPI_SEND);
    }
    #[cfg(not(target_arch = "loongarch64"))]
    let _ = hw_vec;
}

/// Start secondary CPU `target_cpu` via QEMU LoongArch64 IOCSR mailbox `0x1048`
/// (two masked 32-bit writes to mailbox 0 followed by boot IPI vector 0).
///
/// `entry_pa` is the physical entry point executed in DA mode (if zero, uses
/// the crate's `_start` DA->PG trampoline). `stack_top` is the VSEG 9 kernel
/// stack top assigned to the secondary CPU.
pub fn start_cpu(target_cpu: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()> {
    if target_cpu == 0 || target_cpu >= MAX_CPUS {
        return Err(Errno::EINVAL);
    }
    if target_cpu < 64 && (online_cpu_mask() & (1u64 << target_cpu)) != 0 {
        return Ok(());
    }

    if !stack_top.is_null() {
        loongarch64_secondary_stack_ptr[target_cpu].store(stack_top.as_u64(), Ordering::Release);
    }

    let boot_pa = if entry_pa.is_null() {
        crate::boot::secondary_trampoline_pa()
    } else {
        entry_pa.as_u64() & csr::DMW_PA_MASK
    };

    #[cfg(target_arch = "loongarch64")]
    unsafe {
        // QEMU's `loongarch_ipi` consumes 64-bit mailbox 0 via two 32-bit masked
        // `IOCSR_MBUF_SEND` (`0x1048`) writes: slot 1 (bit 2 set) carries bits [63:32],
        // and slot 0 carries bits [31:0] shifted into bits [63:32].
        let common = IOCSR_SEND_BLOCKING | ((target_cpu as u64) << IOCSR_SEND_CPU_SHIFT);
        let hi_cmd = common | (1u64 << 2) | (boot_pa & 0xFFFF_FFFF_0000_0000);
        let lo_cmd = common | (((boot_pa as u32) as u64) << IOCSR_MBUF_DATA_SHIFT);

        dbar_full();
        iocsrwr_d(hi_cmd, IOCSR_MBUF_SEND);
        iocsrwr_d(lo_cmd, IOCSR_MBUF_SEND);
        dbar_full();
        send_ipi(target_cpu, IPI_BOOT_VECTOR);
    }
    #[cfg(not(target_arch = "loongarch64"))]
    let _ = boot_pa;

    Ok(())
}

// ---------------------------------------------------------------------------
// Remote TLB Shootdown & IPI Dispatch
// ---------------------------------------------------------------------------

/// Service any pending remote TLB shootdown request targeting the local CPU.
///
/// Safe to call both from the IPI interrupt handler and while polling inside
/// `remote_tlb_flush` with local IRQs disabled (prevents mutual shootdown deadlock).
#[inline]
pub fn service_local_tlb_shootdown() {
    let self_cpu = cpu_id();
    if self_cpu >= MAX_CPUS {
        return;
    }
    loop {
        let req = TLB_REQ_GEN[self_cpu].load(Ordering::Acquire);
        let ack = TLB_ACK_GEN[self_cpu].load(Ordering::Relaxed);
        if ack == req {
            break;
        }
        let cmd = TLB_PENDING_CMD[self_cpu].swap(0, Ordering::AcqRel);
        let multi = req.wrapping_sub(ack) > 1;
        if multi || cmd == 0 || cmd == TLB_CMD_FULL {
            csr::invtlb_all();
        } else {
            let start = cmd & !(PAGE_SIZE as u64 - 1);
            let pages = ((cmd & 0xF) as usize) + 1;
            let asid = csr::read_asid();
            for i in 0..pages {
                csr::invtlb_va_all(asid, start.wrapping_add((i * PAGE_SIZE) as u64));
            }
        }
        dbar_full();
        TLB_ACK_GEN[self_cpu].store(req, Ordering::Release);
    }
}

/// Synchronously flush TLB entries on all online CPUs selected in `cpu_mask`
/// (excluding the calling CPU, which performs its own local flush).
pub fn remote_tlb_flush(cpu_mask: u64, va: VirtAddr, len: usize) {
    let self_cpu = cpu_id();
    let online = online_cpu_mask();
    let mut targets = cpu_mask & online;
    if self_cpu < 64 {
        targets &= !(1u64 << self_cpu);
    }
    if targets == 0 {
        return;
    }

    let desired_cmd = encode_tlb_cmd(va, len);
    let mut expected = [0u32; MAX_CPUS];
    let mut mask = targets;
    while mask != 0 {
        let cpu = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if cpu >= MAX_CPUS {
            break;
        }
        // Atomically install `desired_cmd` if idle (0), or escalate any concurrent
        // in-flight shootdown on `cpu` to `TLB_CMD_FULL` so no VA is ever lost.
        let mut cur = TLB_PENDING_CMD[cpu].load(Ordering::Acquire);
        loop {
            let next = if cur == 0 { desired_cmd } else { TLB_CMD_FULL };
            match TLB_PENDING_CMD[cpu].compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let gen = TLB_REQ_GEN[cpu].fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        expected[cpu] = gen;
        send_ipi(cpu, IPI_TLB_FLUSH_VECTOR);
    }

    // Wait for every targeted online CPU to acknowledge, servicing our own incoming
    // shootdown requests while spinning so concurrent IRQ-off callers never deadlock.
    let start_ticks = crate::irq::ticks();
    let timeout_ticks = crate::irq::ticks_per_sec().saturating_mul(5);
    let mut remaining = targets;
    while remaining != 0 {
        service_local_tlb_shootdown();
        let mut check = remaining;
        while check != 0 {
            let cpu = check.trailing_zeros() as usize;
            check &= check - 1;
            let ack = TLB_ACK_GEN[cpu].load(Ordering::Acquire);
            if (ack.wrapping_sub(expected[cpu]) as i32) >= 0 {
                remaining &= !(1u64 << cpu);
            }
        }
        if remaining == 0 {
            break;
        }
        if timeout_ticks > 0 && crate::irq::ticks().wrapping_sub(start_ticks) > timeout_ticks {
            break;
        }
        core::hint::spin_loop();
    }
}

/// Handle an incoming IOCSR IPI interrupt (`IRQ_IPI`, ESTAT bit 12).
pub fn handle_ipi() {
    #[cfg(target_arch = "loongarch64")]
    let action = unsafe {
        let status = iocsrrd_w(IOCSR_IPI_STATUS);
        if status != 0 {
            iocsrwr_w(status, IOCSR_IPI_CLEAR);
            dbar_full();
        }
        status
    };
    #[cfg(not(target_arch = "loongarch64"))]
    let action: u32 = 0;

    if (action & IPI_TLB_FLUSH_BIT) != 0 {
        service_local_tlb_shootdown();
    }
    if (action & IPI_RESCHEDULE_BIT) != 0 {
        current_percpu().need_resched.store(1, Ordering::Release);
    }
}
