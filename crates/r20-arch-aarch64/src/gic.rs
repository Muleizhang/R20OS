//! PL011 UART, GICv2 interrupt controller, and ARM Generic Timer for QEMU `virt` (Cortex-A57).

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, MAX_CPUS};
use r20_core::time::{compute_mult_shift, NSEC_PER_SEC};

use crate::HHDM_OFFSET;

// --- QEMU `virt` MMIO physical addresses ---

pub const GICD_PA: u64 = 0x0800_0000;
pub const GICC_PA: u64 = 0x0801_0000;
pub const PL011_PA: u64 = 0x0900_0000;
/// QEMU `virt` ARM PrimeCell PL031 Real-Time Clock physical address.
pub const PL031_PA: u64 = 0x0901_0000;

/// Minimum plausible Unix epoch timestamp (`2023-11-14`) accepted from PL031 RTC.
pub const MIN_PLAUSIBLE_EPOCH_SEC: u32 = 1_700_000_000;
/// Fallback Unix epoch baseline (`2026-01-01 00:00:00 UTC`) if PL031 is absent/uninitialized.
pub const FALLBACK_EPOCH_SEC: i64 = 1_767_225_600;

// --- PL031 RTC registers ---
const RTCDR: usize = 0x000;
const RTC_PERIPH_ID0: usize = 0xFE0;
const PL031_PART_NUM_LO: u32 = 0x31;

/// Non-secure EL1 physical timer PPI (GIC INTID 30).
pub const IRQ_TIMER_PHYS: u32 = 30;
/// Virtual timer PPI (GIC INTID 27).
pub const IRQ_TIMER_VIRT: u32 = 27;
/// PL011 UART0 SPI (SPI #1 = INTID 33).
pub const IRQ_UART0: u32 = 33;

/// Software Generated Interrupt (SGI) vectors (`0..=15`).
pub const IPI_RESCHED: u32 = 0;
pub const IPI_TLB_FLUSH: u32 = 1;
pub const IPI_STOP: u32 = 2;

/// Default periodic scheduler timer interval (10 ms = 100 Hz).
const DEFAULT_TICK_NS: u64 = 10_000_000;

// --- PL011 UART registers ---

const UARTDR: usize = 0x00;
const UARTFR: usize = 0x18;
const UARTLCR_H: usize = 0x2C;
const UARTCR: usize = 0x30;
const UARTIMSC: usize = 0x38;
const UARTICR: usize = 0x44;

const UARTFR_RXFE: u32 = 1 << 4;
const UARTFR_TXFF: u32 = 1 << 5;
const UARTLCR_H_FEN_8N1: u32 = (1 << 4) | (0b11 << 5); // 8-bit, FIFO enabled
const UARTCR_EN: u32 = (1 << 0) | (1 << 8) | (1 << 9); // UARTEN | TXE | RXE

// --- GICv2 Distributor (GICD) registers ---

const GICD_CTLR: usize = 0x000;
const GICD_TYPER: usize = 0x004;
const GICD_ISENABLER: usize = 0x100;
const GICD_ICENABLER: usize = 0x180;
const GICD_ICPENDR: usize = 0x280;
const GICD_ICACTIVER: usize = 0x380;
const GICD_IPRIORITYR: usize = 0x400;
const GICD_ITARGETSR: usize = 0x800;
const GICD_ICFGR: usize = 0xC00;
const GICD_SGIR: usize = 0xF00;

// --- GICv2 CPU Interface (GICC) registers ---

const GICC_CTLR: usize = 0x000;
const GICC_PMR: usize = 0x004;
const GICC_BPR: usize = 0x008;
const GICC_IAR: usize = 0x00C;
const GICC_EOIR: usize = 0x010;

const GIC_SPURIOUS_IRQ: u32 = 1020;
const MAX_IRQS: usize = 256;

/// External device IRQ callback signature.
pub type IrqHandlerFn = fn(u32);

static IRQ_HANDLERS: [AtomicUsize; MAX_IRQS] = [const { AtomicUsize::new(0) }; MAX_IRQS];
static GIC_DIST_LOCK: IrqSpinLock<()> = IrqSpinLock::with_rank((), LockRank::Irq);
static TIMER_FREQ_HZ: AtomicU64 = AtomicU64::new(62_500_000);
static BOOT_CYCLE_BASE: AtomicU64 = AtomicU64::new(0);
static CPU_GIC_TARGET: [core::sync::atomic::AtomicU8; MAX_CPUS] =
    [const { core::sync::atomic::AtomicU8::new(0) }; MAX_CPUS];

#[inline]
fn mmio_base(pa: u64) -> usize {
    (HHDM_OFFSET + pa) as usize
}

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
#[inline]
unsafe fn mmio_read32(addr: usize) -> u32 {
    core::ptr::read_volatile(addr as *const u32)
}

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
#[inline]
unsafe fn mmio_write32(addr: usize, val: u32) {
    core::ptr::write_volatile(addr as *mut u32, val);
}

#[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
#[inline]
unsafe fn mmio_read32(_addr: usize) -> u32 {
    0
}

#[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
#[inline]
unsafe fn mmio_write32(_addr: usize, _val: u32) {}

// =============================================================================
// PL011 UART
// =============================================================================

/// Initialize QEMU `virt` PL011 UART0 (8N1, FIFOs enabled, TX/RX enabled).
pub fn pl011_init() {
    let base = mmio_base(PL011_PA);
    unsafe {
        // Disable while configuring.
        mmio_write32(base + UARTCR, 0);
        // Clear pending interrupts and mask all UART IRQs initially.
        mmio_write32(base + UARTICR, 0x7FF);
        mmio_write32(base + UARTIMSC, 0);
        // 8 data bits, no parity, 1 stop bit, enable FIFOs.
        mmio_write32(base + UARTLCR_H, UARTLCR_H_FEN_8N1);
        // Enable UART, TX, and RX.
        mmio_write32(base + UARTCR, UARTCR_EN);
    }
}

/// Write a single byte to PL011 UART0, spinning briefly if the TX FIFO is full.
#[inline]
pub fn pl011_putc(ch: u8) {
    let base = mmio_base(PL011_PA);
    unsafe {
        while (mmio_read32(base + UARTFR) & UARTFR_TXFF) != 0 {
            core::hint::spin_loop();
        }
        mmio_write32(base + UARTDR, ch as u32);
    }
}

/// Non-blocking read of a single byte from PL011 UART0.
#[inline]
pub fn pl011_getc() -> Option<u8> {
    let base = mmio_base(PL011_PA);
    unsafe {
        if (mmio_read32(base + UARTFR) & UARTFR_RXFE) != 0 {
            None
        } else {
            Some((mmio_read32(base + UARTDR) & 0xFF) as u8)
        }
    }
}

/// Enable PL011 receive interrupts (RXIM + RTIM) and unmask SPI #1 in GICv2.
pub fn pl011_enable_rx_irq() {
    let base = mmio_base(PL011_PA);
    unsafe {
        mmio_write32(base + UARTICR, 0x7FF);
        mmio_write32(base + UARTIMSC, (1 << 4) | (1 << 6));
    }
    enable_irq(IRQ_UART0);
}

/// Validate a raw 32-bit PL031 `RTCDR` reading against [`MIN_PLAUSIBLE_EPOCH_SEC`].
#[inline]
pub const fn parse_pl031_epoch(raw_rtcdr: u32) -> Option<i64> {
    if raw_rtcdr >= MIN_PLAUSIBLE_EPOCH_SEC {
        Some(raw_rtcdr as i64)
    } else {
        None
    }
}

/// Read the current Unix epoch in seconds from the QEMU `virt` ARM PrimeCell PL031 RTC (`0x0901_0000`).
///
/// Verifies PL031 `PeriphID0` (`0x31`, if readable) and checks `RTCDR >= MIN_PLAUSIBLE_EPOCH_SEC`
/// so real wall-clock UTC time seeds `CLOCK_REALTIME` and `VdsoData.real_sec` (required for HTTPS/TLS).
pub fn pl031_read_epoch_sec() -> Option<i64> {
    let base = mmio_base(PL031_PA);
    unsafe {
        let pid0 = mmio_read32(base + RTC_PERIPH_ID0) & 0xFF;
        if pid0 != PL031_PART_NUM_LO {
            return None;
        }
        let sec = mmio_read32(base + RTCDR);
        parse_pl031_epoch(sec)
    }
}

// =============================================================================
// GICv2 Interrupt Controller
// =============================================================================

/// Compute GICv2 `GICD_SGIR` register value for sending SGI `vector` to `target_mask`.
#[inline]
pub const fn encode_sgir(target_mask: u8, vector: u32) -> u32 {
    ((target_mask as u32) << 16) | (vector & 0xF)
}

/// Initialize the GICv2 Distributor once on the boot CPU, then initialize the BSP CPU interface.
pub fn init_bsp() {
    let gicd = mmio_base(GICD_PA);
    let _guard = GIC_DIST_LOCK.lock();

    unsafe {
        // Disable distributor while configuring SPIs.
        mmio_write32(gicd + GICD_CTLR, 0);

        let typer = mmio_read32(gicd + GICD_TYPER);
        let max_irqs = (((typer & 0x1F) + 1) * 32).min(1020) as usize;

        // Disable, clear pending, and clear active state for all SPIs (INTID >= 32).
        for i in (32..max_irqs).step_by(32) {
            let reg = (i / 32) * 4;
            mmio_write32(gicd + GICD_ICENABLER + reg, 0xFFFF_FFFF);
            mmio_write32(gicd + GICD_ICPENDR + reg, 0xFFFF_FFFF);
            mmio_write32(gicd + GICD_ICACTIVER + reg, 0xFFFF_FFFF);
        }

        // Default priority 0xA0 and target CPU 0 for all SPIs.
        for i in (32..max_irqs).step_by(4) {
            mmio_write32(gicd + GICD_IPRIORITYR + i, 0xA0A0_A0A0);
            mmio_write32(gicd + GICD_ITARGETSR + i, 0x0101_0101);
        }

        // Configure all SPIs as level-sensitive by default.
        for i in (32..max_irqs).step_by(16) {
            mmio_write32(gicd + GICD_ICFGR + (i / 16) * 4, 0);
        }

        // Enable Distributor (Group 0 / non-secure interrupts).
        mmio_write32(gicd + GICD_CTLR, 1);
    }

    drop(_guard);
    init_cpu(0);
}

/// Initialize the per-CPU GICv2 banked distributor state (SGIs/PPIs) and CPU interface (`GICC`).
/// Must be called on BOTH the BSP and every secondary CPU brought up via PSCI.
pub fn init_cpu(cpu_id: usize) {
    let gicd = mmio_base(GICD_PA);
    let gicc = mmio_base(GICC_PA);

    unsafe {
        // Record this CPU's hardware GIC interface bitmask from banked GICD_ITARGETSR0.
        let target_mask = (mmio_read32(gicd + GICD_ITARGETSR) & 0xFF) as u8;
        if cpu_id < MAX_CPUS {
            let mask = if target_mask != 0 {
                target_mask
            } else if cpu_id < 8 {
                1u8 << cpu_id
            } else {
                0
            };
            CPU_GIC_TARGET[cpu_id].store(mask, Ordering::Release);
        }

        // Clear all PPIs (16..31) and enable all SGIs (0..15) + physical/virtual timer PPIs.
        mmio_write32(gicd + GICD_ICENABLER, 0xFFFF_0000);
        mmio_write32(gicd + GICD_ICPENDR, 0xFFFF_FFFF);
        mmio_write32(gicd + GICD_ICACTIVER, 0xFFFF_FFFF);
        mmio_write32(
            gicd + GICD_ISENABLER,
            0x0000_FFFF | (1u32 << IRQ_TIMER_PHYS) | (1u32 << IRQ_TIMER_VIRT),
        );

        // Set priority 0xA0 for SGIs and PPIs (INTIDs 0..31).
        for i in (0..32).step_by(4) {
            mmio_write32(gicd + GICD_IPRIORITYR + i, 0xA0A0_A0A0);
        }

        // Allow all interrupt priorities, no preemption grouping, enable CPU interface.
        mmio_write32(gicc + GICC_PMR, 0xFF);
        mmio_write32(gicc + GICC_BPR, 0);
        mmio_write32(gicc + GICC_CTLR, 1);
    }
}

/// Enable a GICv2 interrupt (`irq` = INTID `0..1019`) and route SPIs to CPU 0.
pub fn enable_irq(irq: u32) {
    if irq >= GIC_SPURIOUS_IRQ {
        return;
    }
    let gicd = mmio_base(GICD_PA);
    let _guard = GIC_DIST_LOCK.lock();
    let reg = ((irq / 32) * 4) as usize;
    let bit = 1u32 << (irq % 32);
    unsafe {
        if irq >= 32 {
            // Route SPI to BSP GIC target mask (or CPU 0 = 0x01).
            let target = CPU_GIC_TARGET[0].load(Ordering::Acquire).max(1) as u32;
            let shift = (irq % 4) * 8;
            let off = ((irq / 4) * 4) as usize;
            let mut val = mmio_read32(gicd + GICD_ITARGETSR + off);
            val = (val & !(0xFF << shift)) | (target << shift);
            mmio_write32(gicd + GICD_ITARGETSR + off, val);
        }
        mmio_write32(gicd + GICD_ISENABLER + reg, bit);
    }
}

/// Disable a GICv2 interrupt (`irq` = INTID `0..1019`).
pub fn disable_irq(irq: u32) {
    if irq >= GIC_SPURIOUS_IRQ {
        return;
    }
    let gicd = mmio_base(GICD_PA);
    let _guard = GIC_DIST_LOCK.lock();
    let reg = ((irq / 32) * 4) as usize;
    let bit = 1u32 << (irq % 32);
    unsafe {
        mmio_write32(gicd + GICD_ICENABLER + reg, bit);
    }
}

/// Register an external device IRQ handler for `irq` (e.g. VirtIO-MMIO SPIs `48..79` or UART `33`).
pub fn register_irq_handler(irq: u32, handler: IrqHandlerFn) {
    if (irq as usize) < MAX_IRQS {
        IRQ_HANDLERS[irq as usize].store(handler as usize, Ordering::Release);
    }
}

/// Acknowledge the highest-priority pending interrupt from `GICC_IAR`.
#[inline]
pub fn ack_irq() -> u32 {
    unsafe { mmio_read32(mmio_base(GICC_PA) + GICC_IAR) }
}

/// Signal End-Of-Interrupt to `GICC_EOIR` using the raw value returned by [`ack_irq`].
#[inline]
pub fn eoi_irq(iar: u32) {
    unsafe { mmio_write32(mmio_base(GICC_PA) + GICC_EOIR, iar) }
}

/// Send an SGI IPI to `target_cpu` via `GICD_SGIR`.
///
/// Architectural SGI vectors (`0..=15`) are forwarded verbatim; arch-neutral higher vectors
/// (such as `r20-sched`'s `RESCHED_IPI_VECTOR = 0xFC`) map cleanly to [`IPI_RESCHED`].
pub fn send_ipi(target_cpu: usize, vector: u32) {
    if target_cpu >= MAX_CPUS {
        return;
    }
    let sgi = if vector <= 15 { vector } else { IPI_RESCHED };
    let mask = CPU_GIC_TARGET[target_cpu].load(Ordering::Acquire);
    let target_mask = if mask != 0 {
        mask
    } else if target_cpu < 8 {
        1u8 << target_cpu
    } else {
        return;
    };
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!("dsb ishst", options(nostack, preserves_flags));
    }
    unsafe {
        mmio_write32(mmio_base(GICD_PA) + GICD_SGIR, encode_sgir(target_mask, sgi));
    }
}

/// Broadcast an SGI IPI (`vector` in `0..=15`) to all other online CPUs via `GICD_SGIR`.
pub fn send_ipi_others(vector: u32) {
    if vector > 15 {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!("dsb ishst", options(nostack, preserves_flags));
    }
    // TargetListFilter = 0b01 (all CPUs except requesting CPU).
    let val = (1u32 << 24) | (vector & 0xF);
    unsafe {
        mmio_write32(mmio_base(GICD_PA) + GICD_SGIR, val);
    }
}

/// Handle a GICv2 IRQ on the current CPU. Called from `trap::aarch64_irq_handler`.
pub fn handle_irq() {
    let iar = ack_irq();
    let intid = iar & 0x3FF;
    if intid >= GIC_SPURIOUS_IRQ {
        return;
    }

    let cpu_id = crate::smp::cpu_id();

    match intid {
        IRQ_TIMER_PHYS | IRQ_TIMER_VIRT => {
            // Re-arm periodic tick and update vDSO anchor before EOI & scheduler tick.
            set_timer_ns(DEFAULT_TICK_NS);
            if cpu_id == 0 {
                refresh_vdso_time();
                // Lock-free atomic signal for deferred network/driver polling outside IRQ context.
                KernelServices::request_net_poll();
                KernelServices::request_driver_poll();
            }
            // EOI BEFORE invoking scheduler tick in case `on_timer_tick` context-switches!
            eoi_irq(iar);
            if let Some(sched) = KernelServices::sched() {
                sched.on_timer_tick(cpu_id);
            }
        }
        IPI_RESCHED => {
            // Stage 1 SMP fix (#184): NEVER call `sched.yield_now()` directly from IRQ context!
            // Doing so re-enters `schedule_cpu_ex` from EL1h kernel IRQs (corrupting per-CPU
            // stacks/IDLE slots -> EL1 EC=0x21 ELR=0x0) or deadlocks non-IRQ spinlocks.
            // Senders already set `rq.set_need_resched()`:
            // - EL0 return: `aarch64_irq_handler` calls `KernelServices::on_user_return(frame)`.
            // - Idle `wfi`: the SGI wakes `wfi` so the idle loop schedules immediately.
            // - EL1h kernel code: returns safely without stack/lock corruption.
            eoi_irq(iar);
        }
        IPI_TLB_FLUSH => {
            #[cfg(all(target_arch = "aarch64", target_os = "none"))]
            unsafe {
                core::arch::asm!("tlbi vmalle1; dsb nsh; isb", options(nostack, preserves_flags));
            }
            eoi_irq(iar);
        }
        IPI_STOP => {
            eoi_irq(iar);
            loop {
                crate::smp::halt_cpu();
            }
        }
        _ => {
            let func_addr = if (intid as usize) < MAX_IRQS {
                IRQ_HANDLERS[intid as usize].load(Ordering::Acquire)
            } else {
                0
            };
            if func_addr != 0 {
                // SAFETY: only written by `register_irq_handler` with a valid `IrqHandlerFn`.
                let handler: IrqHandlerFn = unsafe { core::mem::transmute(func_addr) };
                handler(intid);
            }
            eoi_irq(iar);
        }
    }
}

// =============================================================================
// ARM Generic Timer (`CNTPCT_EL0`, `CNTFRQ_EL0`, `CNTP_TVAL_EL0`, `CNTP_CTL_EL0`)
// =============================================================================

/// Read `CNTFRQ_EL0` (counter frequency in Hz).
#[inline]
pub fn read_cntfrq() -> u64 {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        let freq: u64;
        unsafe {
            core::arch::asm!("mrs {}, cntfrq_el0", out(reg) freq, options(nomem, nostack, preserves_flags));
        }
        freq
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        TIMER_FREQ_HZ.load(Ordering::Relaxed)
    }
}

/// Read `CNTPCT_EL0` (64-bit physical counter with ordering barrier).
#[inline]
pub fn read_cntpct() -> u64 {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        let cnt: u64;
        unsafe {
            core::arch::asm!(
                "isb",
                "mrs {}, cntpct_el0",
                out(reg) cnt,
                options(nomem, nostack, preserves_flags)
            );
        }
        cnt
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        0
    }
}

/// Read `CNTVCT_EL0` (64-bit virtual counter, same as `CNTPCT_EL0` with `CNTVOFF_EL2 = 0`).
#[inline]
pub fn read_cntvct() -> u64 {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        let cnt: u64;
        unsafe {
            core::arch::asm!(
                "isb",
                "mrs {}, cntvct_el0",
                out(reg) cnt,
                options(nomem, nostack, preserves_flags)
            );
        }
        cnt
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        0
    }
}

/// Return cached counter frequency in Hz.
#[inline]
pub fn ticks_per_sec() -> u64 {
    TIMER_FREQ_HZ.load(Ordering::Relaxed)
}

/// Compute timer ticks for `delta_ns` nanoseconds at `freq_hz`.
#[inline]
pub const fn ns_to_ticks(delta_ns: u64, freq_hz: u64) -> u64 {
    if freq_hz == 0 || delta_ns == 0 {
        return 1;
    }
    let ticks = ((delta_ns as u128) * (freq_hz as u128)) / (NSEC_PER_SEC as u128);
    if ticks == 0 {
        1
    } else if ticks > u64::MAX as u128 {
        u64::MAX
    } else {
        ticks as u64
    }
}

/// Arm the EL1 non-secure physical timer to fire after `delta_ns` nanoseconds.
pub fn set_timer_ns(delta_ns: u64) {
    let freq = ticks_per_sec();
    let ticks = ns_to_ticks(delta_ns, freq);
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        if ticks <= i32::MAX as u64 {
            // Fast path: 32-bit signed down-counter `CNTP_TVAL_EL0`.
            core::arch::asm!(
                "msr cntp_tval_el0, {tval}",
                "mov {ctl}, #1",
                "msr cntp_ctl_el0, {ctl}",
                "isb",
                tval = in(reg) ticks,
                ctl = out(reg) _,
                options(nomem, nostack, preserves_flags)
            );
        } else {
            // Long timeout: 64-bit compare register `CNTP_CVAL_EL0`.
            let cval = read_cntpct().saturating_add(ticks);
            core::arch::asm!(
                "msr cntp_cval_el0, {cval}",
                "mov {ctl}, #1",
                "msr cntp_ctl_el0, {ctl}",
                "isb",
                cval = in(reg) cval,
                ctl = out(reg) _,
                options(nomem, nostack, preserves_flags)
            );
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = ticks;
    }
}

/// Disable/mask the EL1 physical timer on the current CPU.
pub fn timer_disable() {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        // ENABLE = 0, IMASK = 1 -> 0b10
        core::arch::asm!(
            "mov {ctl}, #2",
            "msr cntp_ctl_el0, {ctl}",
            "isb",
            ctl = out(reg) _,
            options(nomem, nostack, preserves_flags)
        );
    }
}

/// Initialize the ARM Generic Timer frequency, vDSO timekeeping anchor, and initial tick on BSP.
pub fn timer_init_bsp() {
    let freq = read_cntfrq();
    let freq = if freq == 0 { 62_500_000 } else { freq };
    TIMER_FREQ_HZ.store(freq, Ordering::Release);

    let now = read_cntvct();
    BOOT_CYCLE_BASE.store(now, Ordering::Release);

    let (mult, shift) = compute_mult_shift(freq);
    let boot_epoch_sec = pl031_read_epoch_sec().unwrap_or(FALLBACK_EPOCH_SEC);
    KernelServices::update_vdso(|d| {
        d.mono_sec = 0;
        d.mono_nsec = 0;
        d.real_sec = boot_epoch_sec;
        d.real_nsec = 0;
        d.cycle_last = now;
        d.mult = mult;
        d.shift = shift;
        d.freq_hz = freq;
    });
    KernelServices::set_real_epoch_sec(boot_epoch_sec as u64);

    // Arm periodic 10 ms timer tick.
    set_timer_ns(DEFAULT_TICK_NS);
}

/// Initialize the local Generic Timer on a secondary CPU.
pub fn timer_init_secondary() {
    set_timer_ns(DEFAULT_TICK_NS);
}

/// Advance the vDSO timekeeping anchor (`VdsoPage` + `VDSO_DATA`) to the current virtual counter reading.
pub fn refresh_vdso_time() {
    let now = read_cntvct();
    KernelServices::update_vdso(|d| {
        let mono = d.read_monotonic(now);
        let real = d.read_realtime(now);
        d.mono_sec = mono.tv_sec;
        d.mono_nsec = mono.tv_nsec;
        d.real_sec = real.tv_sec;
        d.real_nsec = real.tv_nsec;
        d.cycle_last = now;
    });
}
