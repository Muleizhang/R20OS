//! PLIC (`0x0C00_0000`), NS16550A UART (`0x1000_0000`), RISC-V CSR helpers,
//! and `tp`-anchored Per-CPU state for QEMU `virt`.

use core::mem::offset_of;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use r20_core::sync::{IrqSpinLock, LockRank, MAX_CPUS};

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use crate::HHDM_OFFSET;

// --- QEMU virt default hardware addresses and constants ---
pub const DEFAULT_GOLDFISH_RTC_PA: u64 = 0x0010_1000;
pub const DEFAULT_CLINT_PA: u64 = 0x0200_0000;
pub const DEFAULT_PLIC_PA: u64 = 0x0C00_0000;
pub const DEFAULT_UART0_PA: u64 = 0x1000_0000;
pub const DEFAULT_UART0_IRQ: u32 = 10;
pub const DEFAULT_TIMEBASE_HZ: u64 = 10_000_000;

/// Goldfish RTC register offsets (`google,goldfish-rtc`).
pub const GOLDFISH_RTC_TIME_LOW: usize = 0x00;
pub const GOLDFISH_RTC_TIME_HIGH: usize = 0x04;
/// Minimum plausible Unix epoch timestamp (2023-11-14) accepted from hardware RTC / cmdline.
pub const MIN_PLAUSIBLE_EPOCH_SEC: i64 = 1_700_000_000;
/// Fallback Unix epoch (2026-01-01T00:00:00Z) used only if hardware RTC is absent/zero.
pub const FALLBACK_EPOCH_SEC: i64 = 1_767_225_600;

/// Maximum number of external interrupt sources supported by QEMU virt PLIC.
pub const PLIC_MAX_IRQS: usize = 1024;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const PLIC_ENABLE_WORDS: usize = PLIC_MAX_IRQS / 32;

// --- Supervisor CSR bit definitions ---
pub const SSTATUS_SIE: usize = 1 << 1;
pub const SSTATUS_SPIE: usize = 1 << 5;
pub const SSTATUS_SPP: usize = 1 << 8;
pub const SSTATUS_FS_OFF: usize = 0 << 13;
pub const SSTATUS_FS_INITIAL: usize = 1 << 13;
pub const SSTATUS_FS_CLEAN: usize = 2 << 13;
pub const SSTATUS_FS_DIRTY: usize = 3 << 13;
pub const SSTATUS_FS_MASK: usize = 3 << 13;
pub const SSTATUS_SUM: usize = 1 << 18;
pub const SSTATUS_MXR: usize = 1 << 19;

pub const SIE_SSIE: usize = 1 << 1;
pub const SIE_STIE: usize = 1 << 5;
pub const SIE_SEIE: usize = 1 << 9;

pub const SIP_SSIP: usize = 1 << 1;
pub const SIP_STIP: usize = 1 << 5;
pub const SIP_SEIP: usize = 1 << 9;

/// IPI vector / reason flags stored in [`ArchPerCpu::ipi_pending`].
pub const IPI_RESCHED: u32 = 1 << 0;
pub const IPI_TLB_FLUSH: u32 = 1 << 1;
pub const IPI_STOP: u32 = 1 << 2;

/// Software-defined per-CPU structure pointed to by `tp` (`x4`) in supervisor mode
/// and swapped into `sscratch` while executing in user mode.
///
/// Field offsets `0`, `8`, `16`, `24` are referenced directly from `trap.rs` assembly.
#[repr(C, align(64))]
pub struct ArchPerCpu {
    /// Offset 0: Top of current task's kernel stack (loaded on U-mode trap entry).
    pub kernel_sp: AtomicUsize,
    /// Offset 8: Scratch save slot for user `sp` during U-mode trap entry.
    pub scratch_sp: AtomicUsize,
    /// Offset 16: Logical CPU ID (`0..MAX_CPUS`).
    pub cpu_id: AtomicUsize,
    /// Offset 24: Hardware RISC-V hart ID (`mhartid` passed by OpenSBI).
    pub hart_id: AtomicUsize,
    /// Offset 32: Optional current task pointer / ID cached per CPU.
    pub current_task: AtomicUsize,
    /// Offset 40: Pending user TLS value (`tp` in U-mode).
    pub user_tls: AtomicUsize,
    /// Offset 48: Non-zero once this CPU has completed early boot and is online.
    pub online: AtomicU32,
    /// Offset 52: Nesting depth of active interrupt handlers on this CPU.
    pub irq_depth: AtomicU32,
    /// Offset 56: Bitmask of pending IPI vectors (`IPI_*`).
    pub ipi_pending: AtomicU32,
    /// Offset 60: Monotonic remote TLB shootdown request generation.
    pub tlb_req_gen: AtomicU32,
    /// Offset 64: Monotonic remote TLB shootdown acknowledged generation.
    pub tlb_ack_gen: AtomicU32,
    /// Offset 68: Padding.
    pub _pad: u32,
    /// Offset 72: Pending TLB flush target (`0` = none, `1` = full, `va | 2` = single page).
    pub tlb_pending_va: AtomicU64,
    /// Offset 80: Self virtual address (set during `init_percpu` for validation).
    pub self_ptr: AtomicUsize,
}

const _: () = {
    assert!(core::mem::align_of::<ArchPerCpu>() == 64);
    assert!(offset_of!(ArchPerCpu, kernel_sp) == 0);
    assert!(offset_of!(ArchPerCpu, scratch_sp) == 8);
    assert!(offset_of!(ArchPerCpu, cpu_id) == 16);
    assert!(offset_of!(ArchPerCpu, hart_id) == 24);
};

impl ArchPerCpu {
    const fn new() -> Self {
        Self {
            kernel_sp: AtomicUsize::new(0),
            scratch_sp: AtomicUsize::new(0),
            cpu_id: AtomicUsize::new(0),
            hart_id: AtomicUsize::new(0),
            current_task: AtomicUsize::new(0),
            user_tls: AtomicUsize::new(0),
            online: AtomicU32::new(0),
            irq_depth: AtomicU32::new(0),
            ipi_pending: AtomicU32::new(0),
            tlb_req_gen: AtomicU32::new(0),
            tlb_ack_gen: AtomicU32::new(0),
            _pad: 0,
            tlb_pending_va: AtomicU64::new(0),
            self_ptr: AtomicUsize::new(0),
        }
    }
}

/// Global cache-line-aligned per-CPU table indexed by logical CPU ID (`0..MAX_CPUS`).
static PER_CPU_TABLE: [ArchPerCpu; MAX_CPUS] = [const { ArchPerCpu::new() }; MAX_CPUS];

/// Logical-to-hardware hart ID map (`usize::MAX` means unmapped).
static LOGICAL_TO_HART: [AtomicUsize; MAX_CPUS] = [const { AtomicUsize::new(usize::MAX) }; MAX_CPUS];

/// Total discovered CPUs (updated from FDT during BSP boot).
static CPU_COUNT: AtomicUsize = AtomicUsize::new(1);

/// Bitmask of currently online logical CPUs (bit `i` = logical CPU `i`).
static ONLINE_CPU_MASK: AtomicU64 = AtomicU64::new(0);

/// Hardware `time` CSR frequency in Hz (read from FDT `/cpus/timebase-frequency`).
static TIMEBASE_HZ: AtomicU64 = AtomicU64::new(DEFAULT_TIMEBASE_HZ);

/// Configured physical base addresses for PLIC, UART0, and Goldfish RTC (refined from FDT).
static PLIC_PA: AtomicU64 = AtomicU64::new(DEFAULT_PLIC_PA);
static UART0_PA: AtomicU64 = AtomicU64::new(DEFAULT_UART0_PA);
static UART0_IRQ: AtomicU32 = AtomicU32::new(DEFAULT_UART0_IRQ);
static RTC_PA: AtomicU64 = AtomicU64::new(DEFAULT_GOLDFISH_RTC_PA);

/// External PLIC IRQ handler registry (lock-free function pointer table).
pub type ExternalIrqHandler = fn(u32);
static IRQ_HANDLERS: [AtomicUsize; PLIC_MAX_IRQS] = [const { AtomicUsize::new(0) }; PLIC_MAX_IRQS];

/// Small lock-protected RX FIFO fed by UART0 RX interrupts and drained by [`uart_getc`].
const UART_RX_BUF_CAP: usize = 256;
struct UartRxFifo {
    buf: [u8; UART_RX_BUF_CAP],
    head: usize,
    #[cfg_attr(not(all(target_arch = "riscv64", target_os = "none")), allow(dead_code))]
    tail: usize,
    len: usize,
}

impl UartRxFifo {
    const fn new() -> Self {
        Self {
            buf: [0; UART_RX_BUF_CAP],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    #[cfg_attr(not(all(target_arch = "riscv64", target_os = "none")), allow(dead_code))]
    fn push(&mut self, b: u8) {
        if self.len < UART_RX_BUF_CAP {
            self.buf[self.tail] = b;
            self.tail = (self.tail + 1) % UART_RX_BUF_CAP;
            self.len += 1;
        }
    }

    fn pop(&mut self) -> Option<u8> {
        if self.len == 0 {
            return None;
        }
        let b = self.buf[self.head];
        self.head = (self.head + 1) % UART_RX_BUF_CAP;
        self.len -= 1;
        Some(b)
    }
}

static UART_RX_FIFO: IrqSpinLock<UartRxFifo> =
    IrqSpinLock::with_rank(UartRxFifo::new(), LockRank::Irq);

// --- Per-CPU & Topology API ---

/// Initialize the per-CPU slot for `(logical_cpu, hart_id)` and load its pointer into `tp`.
///
/// # Safety
/// Must be called once per CPU during early initialization on that CPU.
pub unsafe fn init_percpu(logical_cpu: usize, hart_id: usize, kernel_sp: usize) {
    let idx = logical_cpu.min(MAX_CPUS - 1);
    let slot = &PER_CPU_TABLE[idx];
    let ptr = slot as *const ArchPerCpu as usize;
    slot.kernel_sp.store(kernel_sp, Ordering::Relaxed);
    slot.scratch_sp.store(0, Ordering::Relaxed);
    slot.cpu_id.store(idx, Ordering::Relaxed);
    slot.hart_id.store(hart_id, Ordering::Relaxed);
    slot.self_ptr.store(ptr, Ordering::Relaxed);
    slot.online.store(1, Ordering::Release);

    LOGICAL_TO_HART[idx].store(hart_id, Ordering::Release);
    ONLINE_CPU_MASK.fetch_or(1u64 << idx, Ordering::Release);

    set_tp(ptr);
}

/// Record a discovered CPU in the logical-to-hart mapping table (before secondary boot).
pub fn register_cpu_topology(logical_cpu: usize, hart_id: usize) {
    if logical_cpu < MAX_CPUS {
        LOGICAL_TO_HART[logical_cpu].store(hart_id, Ordering::Release);
        PER_CPU_TABLE[logical_cpu]
            .cpu_id
            .store(logical_cpu, Ordering::Relaxed);
        PER_CPU_TABLE[logical_cpu]
            .hart_id
            .store(hart_id, Ordering::Relaxed);
    }
}

/// Set total discovered CPU count (`1..=MAX_CPUS`).
pub fn set_cpu_count(count: usize) {
    CPU_COUNT.store(count.clamp(1, MAX_CPUS), Ordering::Release);
}

#[inline]
pub fn cpu_count() -> usize {
    CPU_COUNT.load(Ordering::Acquire)
}

#[inline]
pub fn online_cpu_mask() -> u64 {
    ONLINE_CPU_MASK.load(Ordering::Acquire)
}

#[inline]
pub fn percpu_by_id(cpu_id: usize) -> Option<&'static ArchPerCpu> {
    PER_CPU_TABLE.get(cpu_id)
}

/// Return the hardware `hart_id` for a logical `cpu_id`.
#[inline]
pub fn logical_to_hart(cpu_id: usize) -> Option<usize> {
    if cpu_id >= MAX_CPUS {
        return None;
    }
    let h = LOGICAL_TO_HART[cpu_id].load(Ordering::Acquire);
    if h == usize::MAX {
        None
    } else {
        Some(h)
    }
}

/// Resolve a hardware `hart_id` to its logical CPU ID.
pub fn hart_to_logical(hart_id: usize) -> Option<usize> {
    let n = cpu_count().min(MAX_CPUS);
    for i in 0..n {
        if LOGICAL_TO_HART[i].load(Ordering::Acquire) == hart_id {
            return Some(i);
        }
    }
    None
}

/// Read the `tp` (`x4`) register holding `&ArchPerCpu` in supervisor mode.
#[inline]
pub fn read_tp() -> usize {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let val: usize;
        unsafe {
            core::arch::asm!("mv {}, tp", out(reg) val, options(nomem, nostack, preserves_flags));
        }
        val
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        &PER_CPU_TABLE[0] as *const ArchPerCpu as usize
    }
}

/// Write `tp` (`x4`) with `&ArchPerCpu`.
///
/// # Safety
/// `val` must be a valid pointer to a `'static` [`ArchPerCpu`] entry.
#[inline]
pub unsafe fn set_tp(val: usize) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        core::arch::asm!("mv tp, {}", in(reg) val, options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = val;
    }
}

/// Return a reference to the current CPU's [`ArchPerCpu`] structure via `tp`.
#[inline]
pub fn current_percpu() -> &'static ArchPerCpu {
    let tp = read_tp();
    if tp != 0 {
        let base = PER_CPU_TABLE.as_ptr() as usize;
        let end = base + core::mem::size_of_val(&PER_CPU_TABLE);
        if tp >= base && tp < end {
            // SAFETY: `tp` points inside static `'static` `PER_CPU_TABLE` aligned to `ArchPerCpu`.
            return unsafe { &*(tp as *const ArchPerCpu) };
        }
    }
    &PER_CPU_TABLE[0]
}

/// Fast, lock-free current logical CPU ID lookup via `tp`.
#[inline]
pub fn current_cpu_id() -> usize {
    current_percpu().cpu_id.load(Ordering::Relaxed)
}

/// Fast current hardware hart ID lookup via `tp`.
#[inline]
pub fn current_hart_id() -> usize {
    current_percpu().hart_id.load(Ordering::Relaxed)
}

/// Set the kernel stack top used on subsequent U-mode traps for the current CPU.
#[inline]
pub fn set_kernel_sp(sp: usize) {
    current_percpu().kernel_sp.store(sp, Ordering::Relaxed);
}

// --- Timebase & CSR helpers ---

pub fn set_timebase_hz(hz: u64) {
    if hz > 0 {
        TIMEBASE_HZ.store(hz, Ordering::Release);
    }
}

#[inline]
pub fn timebase_hz() -> u64 {
    TIMEBASE_HZ.load(Ordering::Acquire)
}

/// Read the architectural 64-bit `time` CSR (`rdtime`).
#[inline]
pub fn rdtime() -> u64 {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let t: u64;
        unsafe {
            core::arch::asm!("rdtime {}", out(reg) t, options(nomem, nostack, preserves_flags));
        }
        t
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        0
    }
}

/// Save `sstatus.SIE` and atomically disable supervisor interrupts.
///
/// Intentionally omits `nomem` so the compiler treats IRQ disable as a memory barrier
/// and cannot reorder critical-section stores before `csrrci`.
#[inline]
pub fn irq_save_disable() -> usize {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let prev: usize;
        unsafe {
            core::arch::asm!("csrrci {}, sstatus, 2", out(reg) prev, options(nostack));
        }
        prev & SSTATUS_SIE
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        0
    }
}

/// Restore previously saved `sstatus.SIE` state.
///
/// Intentionally omits `nomem` so critical-section stores complete before re-enabling IRQs.
#[inline]
pub fn irq_restore(flags: usize) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        if (flags & SSTATUS_SIE) != 0 {
            unsafe {
                core::arch::asm!("csrsi sstatus, 2", options(nostack));
            }
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = flags;
    }
}

/// Unconditionally enable supervisor interrupts (`sstatus.SIE = 1`).
///
/// Intentionally omits `nomem` to act as a compiler barrier across interrupt unmasking.
#[inline]
pub fn irq_enable() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        core::arch::asm!("csrsi sstatus, 2", options(nostack));
    }
}

/// Read `sstatus`.
#[inline]
pub fn read_sstatus() -> usize {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let v: usize;
        unsafe {
            core::arch::asm!("csrr {}, sstatus", out(reg) v, options(nomem, nostack));
        }
        v
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        0
    }
}

/// Read `sie`.
#[inline]
pub fn read_sie() -> usize {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let v: usize;
        unsafe {
            core::arch::asm!("csrr {}, sie", out(reg) v, options(nomem, nostack));
        }
        v
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        0
    }
}

/// Write `sie`.
#[inline]
pub unsafe fn write_sie(val: usize) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        core::arch::asm!("csrw sie, {}", in(reg) val, options(nomem, nostack));
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = val;
    }
}

/// Clear supervisor software interrupt pending bit (`sip.SSIP`).
#[inline]
pub fn clear_ssip() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        core::arch::asm!("csrc sip, {}", in(reg) SIP_SSIP, options(nomem, nostack));
    }
}

/// Enable user-mode access to `cycle`, `time`, and `instret` CSRs (`scounteren = 0x7`)
/// so the RISC-V vDSO can execute `rdtime` without trapping.
#[inline]
pub fn enable_user_counters() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        core::arch::asm!("csrw scounteren, {}", in(reg) 0x7usize, options(nomem, nostack));
    }
}

/// Execute `wfi` (wait for interrupt) on RISC-V or `spin_loop` on host.
#[inline]
pub fn halt_wfi() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        core::arch::asm!("wfi", options(nomem, nostack));
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        core::hint::spin_loop();
    }
}

// --- NS16550A UART Driver (`0x1000_0000`) ---

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_RBR_THR: usize = 0;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_IER: usize = 1;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_FCR: usize = 2;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_LCR: usize = 3;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_MCR: usize = 4;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_LSR: usize = 5;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_LSR_DR: u8 = 0x01; // Receiver Data Ready
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const UART_LSR_THRE: u8 = 0x20; // Transmitter Holding Register Empty

/// Override UART0 physical base address and PLIC IRQ (e.g. from FDT).
pub fn configure_uart(pa: u64, irq: u32) {
    if pa != 0 {
        UART0_PA.store(pa, Ordering::Release);
    }
    if irq != 0 {
        UART0_IRQ.store(irq, Ordering::Release);
    }
}

#[inline]
pub fn uart_irq() -> u32 {
    UART0_IRQ.load(Ordering::Acquire)
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[inline]
fn uart_base_va() -> usize {
    (HHDM_OFFSET + UART0_PA.load(Ordering::Relaxed)) as usize
}

/// Initialize the NS16550A UART (8N1, FIFO enabled, RX interrupt enabled).
pub fn uart_init() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let base = uart_base_va() as *mut u8;
        // Disable interrupts during configuration.
        core::ptr::write_volatile(base.add(UART_IER), 0x00);
        // 8 data bits, no parity, 1 stop bit (8N1), DLAB=0.
        core::ptr::write_volatile(base.add(UART_LCR), 0x03);
        // Enable and clear TX/RX FIFOs, 1-byte trigger threshold.
        core::ptr::write_volatile(base.add(UART_FCR), 0x07);
        // Assert DTR + RTS + OUT2.
        core::ptr::write_volatile(base.add(UART_MCR), 0x0B);
        // Enable Received Data Available interrupt.
        core::ptr::write_volatile(base.add(UART_IER), 0x01);
    }
}

/// Write a single byte to UART0 (blocking with bounded spin until THR is empty).
#[inline]
pub fn uart_putc(ch: u8) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let base = uart_base_va() as *mut u8;
        let mut spins = 1_000_000u32;
        while (core::ptr::read_volatile(base.add(UART_LSR)) & UART_LSR_THRE) == 0 {
            spins -= 1;
            if spins == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        core::ptr::write_volatile(base.add(UART_RBR_THR), ch);
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = ch;
    }
}

/// Poll UART0 (and RX interrupt FIFO) for an available input byte.
pub fn uart_getc() -> Option<u8> {
    if let Some(b) = UART_RX_FIFO.lock().pop() {
        return Some(b);
    }
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let base = uart_base_va() as *const u8;
        if (core::ptr::read_volatile(base.add(UART_LSR)) & UART_LSR_DR) != 0 {
            return Some(core::ptr::read_volatile(base.add(UART_RBR_THR)));
        }
    }
    None
}

/// Called from the external IRQ handler when `UART0_IRQ` fires to drain hardware RX FIFO.
pub fn uart_handle_irq() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let base = uart_base_va() as *const u8;
        let mut fifo = UART_RX_FIFO.lock();
        while (core::ptr::read_volatile(base.add(UART_LSR)) & UART_LSR_DR) != 0 {
            let b = core::ptr::read_volatile(base.add(UART_RBR_THR));
            fifo.push(b);
        }
    }
}

// --- PLIC Driver (`0x0C00_0000`) ---

/// Override PLIC physical base address (e.g. from FDT).
pub fn configure_plic(pa: u64) {
    if pa != 0 {
        PLIC_PA.store(pa, Ordering::Release);
    }
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[inline]
fn plic_base_va() -> usize {
    (HHDM_OFFSET + PLIC_PA.load(Ordering::Relaxed)) as usize
}

/// S-mode PLIC context index for hardware `hart_id` on QEMU virt (`2 * hart + 1`).
#[inline]
pub const fn plic_s_context(hart_id: usize) -> usize {
    hart_id * 2 + 1
}

/// Priority register address for IRQ source `irq` (`1..1024`).
#[inline]
pub const fn plic_priority_offset(irq: u32) -> usize {
    (irq as usize) * 4
}

/// Enable word offset for S-mode context of `hart_id` and source `irq`.
#[inline]
pub const fn plic_senable_offset(hart_id: usize, irq: u32) -> usize {
    0x2000 + plic_s_context(hart_id) * 0x80 + ((irq as usize) / 32) * 4
}

/// Priority threshold register offset for S-mode context of `hart_id`.
#[inline]
pub const fn plic_sthreshold_offset(hart_id: usize) -> usize {
    0x20_0000 + plic_s_context(hart_id) * 0x1000
}

/// Claim / Complete register offset for S-mode context of `hart_id`.
#[inline]
pub const fn plic_sclaim_offset(hart_id: usize) -> usize {
    0x20_0004 + plic_s_context(hart_id) * 0x1000
}

/// Set global priority (`0` = disabled, `1..=7` = active) for PLIC source `irq`.
pub fn plic_set_priority(irq: u32, priority: u32) {
    if irq == 0 || (irq as usize) >= PLIC_MAX_IRQS {
        return;
    }
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let reg = (plic_base_va() + plic_priority_offset(irq)) as *mut u32;
        core::ptr::write_volatile(reg, priority);
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = priority;
    }
}

/// Enable PLIC source `irq` on `hart_id`'s S-mode context.
pub fn plic_enable_irq(hart_id: usize, irq: u32) {
    if irq == 0 || (irq as usize) >= PLIC_MAX_IRQS {
        return;
    }
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let reg = (plic_base_va() + plic_senable_offset(hart_id, irq)) as *mut u32;
        let cur = core::ptr::read_volatile(reg);
        core::ptr::write_volatile(reg, cur | (1u32 << (irq % 32)));
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = hart_id;
    }
}

/// Disable PLIC source `irq` on `hart_id`'s S-mode context.
pub fn plic_disable_irq(hart_id: usize, irq: u32) {
    if irq == 0 || (irq as usize) >= PLIC_MAX_IRQS {
        return;
    }
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let reg = (plic_base_va() + plic_senable_offset(hart_id, irq)) as *mut u32;
        let cur = core::ptr::read_volatile(reg);
        core::ptr::write_volatile(reg, cur & !(1u32 << (irq % 32)));
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = hart_id;
    }
}

/// Enable PLIC source `irq` with priority 1 on all discovered harts (useful for VirtIO / PCI IRQs).
pub fn plic_enable_irq_all(irq: u32) {
    plic_set_priority(irq, 1);
    let n = cpu_count().min(MAX_CPUS);
    for cpu in 0..n {
        if let Some(hart) = logical_to_hart(cpu) {
            plic_enable_irq(hart, irq);
        }
    }
}

/// Set the S-mode priority threshold for `hart_id` (`0` admits all priority >= 1 sources).
pub fn plic_set_threshold(hart_id: usize, threshold: u32) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let reg = (plic_base_va() + plic_sthreshold_offset(hart_id)) as *mut u32;
        core::ptr::write_volatile(reg, threshold);
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = (hart_id, threshold);
    }
}

/// Claim the highest-priority pending external interrupt for `hart_id` (`0` = none).
#[inline]
pub fn plic_claim(hart_id: usize) -> u32 {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let reg = (plic_base_va() + plic_sclaim_offset(hart_id)) as *const u32;
        core::ptr::read_volatile(reg)
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = hart_id;
        0
    }
}

/// Signal completion of external interrupt `irq` on `hart_id`.
#[inline]
pub fn plic_complete(hart_id: usize, irq: u32) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let reg = (plic_base_va() + plic_sclaim_offset(hart_id)) as *mut u32;
        core::ptr::write_volatile(reg, irq);
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = (hart_id, irq);
    }
}

/// Initialize the PLIC S-mode context for `hart_id`.
///
/// Clears all enable words, configures `UART0_IRQ` priority and enable bit (on BSP),
/// sets priority threshold to `0`, and unmasks `SIE_SEIE | SIE_SSIE | SIE_STIE`.
pub fn plic_init_hart(hart_id: usize, enable_uart: bool) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let base = plic_base_va();
        let enable_base = (base + 0x2000 + plic_s_context(hart_id) * 0x80) as *mut u32;
        for w in 0..PLIC_ENABLE_WORDS {
            core::ptr::write_volatile(enable_base.add(w), 0);
        }
    }

    if enable_uart {
        let irq = uart_irq();
        plic_set_priority(irq, 1);
        plic_enable_irq(hart_id, irq);
    }

    plic_set_threshold(hart_id, 0);

    unsafe {
        let sie = read_sie();
        write_sie(sie | SIE_SSIE | SIE_STIE | SIE_SEIE);
    }
}

/// Register a callback for external PLIC source `irq` (`1..1024`).
pub fn register_irq_handler(irq: u32, handler: ExternalIrqHandler) {
    if (irq as usize) < PLIC_MAX_IRQS {
        IRQ_HANDLERS[irq as usize].store(handler as usize, Ordering::Release);
    }
}

/// Dispatch an external PLIC interrupt claimed from [`plic_claim`].
pub fn dispatch_external_irq(irq: u32) {
    if irq == 0 || (irq as usize) >= PLIC_MAX_IRQS {
        return;
    }
    let fn_ptr = IRQ_HANDLERS[irq as usize].load(Ordering::Acquire);
    if fn_ptr != 0 {
        // SAFETY: only written by `register_irq_handler` with a valid `ExternalIrqHandler`.
        let handler: ExternalIrqHandler = unsafe { core::mem::transmute(fn_ptr) };
        handler(irq);
    } else if irq == uart_irq() {
        uart_handle_irq();
    }
}

// --- Goldfish RTC (`0x0010_1000`, `google,goldfish-rtc`) ---

/// Configure the Goldfish RTC physical base address discovered from FDT.
pub fn configure_rtc(pa: u64) {
    if pa != 0 {
        RTC_PA.store(pa, Ordering::Release);
    }
}

/// Return the currently configured Goldfish RTC physical base address.
#[inline]
pub fn rtc_pa() -> u64 {
    RTC_PA.load(Ordering::Acquire)
}

/// Combine Goldfish RTC `TIME_LOW` and `TIME_HIGH` 32-bit reads into nanoseconds since Unix epoch.
#[inline]
pub const fn combine_goldfish_rtc_ns(time_low: u32, time_high: u32) -> u64 {
    ((time_high as u64) << 32) | (time_low as u64)
}

/// Convert nanoseconds since Unix epoch into `(tv_sec, tv_nsec)`.
#[inline]
pub const fn goldfish_ns_to_timespec(ns: u64) -> (i64, i64) {
    ((ns / 1_000_000_000) as i64, (ns % 1_000_000_000) as i64)
}

/// Parse an optional `r20.epoch=<unix_sec>` override from the kernel command line.
pub fn parse_cmdline_epoch(cmdline: &str) -> Option<i64> {
    for token in cmdline.split_whitespace() {
        if let Some(val) = token.strip_prefix("r20.epoch=") {
            if let Ok(sec) = val.parse::<i64>() {
                if sec >= MIN_PLAUSIBLE_EPOCH_SEC {
                    return Some(sec);
                }
            }
        }
    }
    None
}

/// Read the QEMU `virt` Goldfish RTC (`google,goldfish-rtc`) returning nanoseconds since Unix epoch.
///
/// Per the Goldfish RTC hardware specification, reading `TIME_LOW` (`+0x00`) latches the
/// full 64-bit host timestamp atomically so the subsequent `TIME_HIGH` (`+0x04`) read
/// returns the matching upper 32 bits without torn rollover.
pub fn read_goldfish_rtc_ns() -> u64 {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let base = HHDM_OFFSET.wrapping_add(RTC_PA.load(Ordering::Acquire)) as usize;
        // SAFETY: `base` is mapped in the HHDM MMIO 1 GiB gigapage (PA `0x0000_0000..0x4000_0000`)
        // and points to the Goldfish RTC device (default PA `0x0010_1000` on QEMU `virt`).
        unsafe {
            let lo = core::ptr::read_volatile((base + GOLDFISH_RTC_TIME_LOW) as *const u32);
            core::sync::atomic::compiler_fence(Ordering::SeqCst);
            let hi = core::ptr::read_volatile((base + GOLDFISH_RTC_TIME_HIGH) as *const u32);
            combine_goldfish_rtc_ns(lo, hi)
        }
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        0
    }
}

/// Read initial wall-clock `(tv_sec, tv_nsec)` from Goldfish RTC, with `r20.epoch=` and
/// [`FALLBACK_EPOCH_SEC`] fallback if the RTC device returns a zero/implausible timestamp.
pub fn read_wall_clock_timespec(cmdline: &str) -> (i64, i64) {
    let (sec, nsec) = goldfish_ns_to_timespec(read_goldfish_rtc_ns());
    if sec >= MIN_PLAUSIBLE_EPOCH_SEC {
        return (sec, nsec);
    }
    if let Some(override_sec) = parse_cmdline_epoch(cmdline) {
        return (override_sec, 0);
    }
    (FALLBACK_EPOCH_SEC, 0)
}
