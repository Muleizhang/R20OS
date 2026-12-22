//! Per-CPU `GS_BASE` state, LAPIC/IOAPIC drivers, PIT/TSC/LAPIC timer calibration,
//! IPI delivery, and INIT/SIPI real-mode AP trampoline SMP bring-up.

use core::cell::UnsafeCell;
use core::mem::offset_of;
use core::ptr::{read_volatile, write_volatile};
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use core::sync::atomic::AtomicU32;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::MAX_CPUS;

use crate::acpi::{self, DEFAULT_LAPIC_PA};
use crate::cpu::{
    cpuid, inb, io_wait, outb, phys_to_hhdm, rdmsr, rdtsc, wrmsr, MSR_IA32_APIC_BASE,
    MSR_IA32_FS_BASE, MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE, MSR_IA32_TSC_AUX,
};
use crate::gdt;

/// Default periodic scheduler tick interval (2 ms = 500 Hz for low-latency interactive I/O).
pub const DEFAULT_TICK_NS: u64 = 2_000_000;

/// Hardware interrupt vectors allocated in the IDT.
pub const VECTOR_TIMER: u8 = 0x20;
pub const VECTOR_COM1: u8 = 0x24;
pub const VECTOR_PCI_BASE: u8 = 0x30;
pub const VECTOR_IPI_RESCHED: u8 = 0xFC;
pub const VECTOR_IPI_HALT: u8 = 0xFD;
pub const VECTOR_IPI_TLB: u8 = 0xFE;
pub const VECTOR_SPURIOUS: u8 = 0xFF;

// LAPIC MMIO register offsets.
const LAPIC_ID: usize = 0x020;
const LAPIC_TPR: usize = 0x080;
const LAPIC_EOI: usize = 0x0B0;
const LAPIC_LDR: usize = 0x0D0;
const LAPIC_DFR: usize = 0x0E0;
const LAPIC_SVR: usize = 0x0F0;
const LAPIC_ESR: usize = 0x280;
const LAPIC_ICR_LO: usize = 0x300;
const LAPIC_ICR_HI: usize = 0x310;
const LAPIC_LVT_TIMER: usize = 0x320;
const LAPIC_LVT_THERMAL: usize = 0x330;
const LAPIC_LVT_PERF: usize = 0x340;
const LAPIC_LVT_LINT0: usize = 0x350;
const LAPIC_LVT_LINT1: usize = 0x360;
const LAPIC_LVT_ERROR: usize = 0x370;
const LAPIC_TIMER_INIT: usize = 0x380;
const LAPIC_TIMER_CUR: usize = 0x390;
const LAPIC_TIMER_DIV: usize = 0x3E0;

const LAPIC_LVT_MASKED: u32 = 1 << 16;
const LAPIC_SVR_ENABLE: u32 = 1 << 8;
const LAPIC_ICR_BUSY: u32 = 1 << 12;

/// Physical page where the 16-bit real-mode AP trampoline is copied (`SIPI vector = 0x07`).
pub const AP_TRAMPOLINE_PA: u64 = 0x7000;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const AP_SIPI_VECTOR: u32 = (AP_TRAMPOLINE_PA >> 12) as u32;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const AP_STACK_SIZE: usize = 16 * 1024;

// Offsets inside `CpuLocal` used directly by `trap.rs` `syscall_entry` (`gs:[off]`).
pub const CPU_LOCAL_OFF_SELF: usize = 0x00;
pub const CPU_LOCAL_OFF_CPU_ID: usize = 0x08;
pub const CPU_LOCAL_OFF_APIC_ID: usize = 0x10;
pub const CPU_LOCAL_OFF_KERNEL_RSP: usize = 0x18;
pub const CPU_LOCAL_OFF_USER_RSP: usize = 0x20;
pub const CPU_LOCAL_OFF_USER_FS_BASE: usize = 0x28;

/// Cache-line-aligned Per-CPU control block addressed via `IA32_GS_BASE` in kernel mode.
#[repr(C, align(64))]
pub struct CpuLocal {
    pub self_ptr: u64,
    pub cpu_id: u64,
    pub apic_id: u32,
    pub _pad0: u32,
    pub kernel_rsp: u64,
    pub user_rsp: u64,
    pub user_fs_base: u64,
    pub online: AtomicBool,
}

const _: () = {
    assert!(offset_of!(CpuLocal, self_ptr) == CPU_LOCAL_OFF_SELF);
    assert!(offset_of!(CpuLocal, cpu_id) == CPU_LOCAL_OFF_CPU_ID);
    assert!(offset_of!(CpuLocal, apic_id) == CPU_LOCAL_OFF_APIC_ID);
    assert!(offset_of!(CpuLocal, kernel_rsp) == CPU_LOCAL_OFF_KERNEL_RSP);
    assert!(offset_of!(CpuLocal, user_rsp) == CPU_LOCAL_OFF_USER_RSP);
    assert!(offset_of!(CpuLocal, user_fs_base) == CPU_LOCAL_OFF_USER_FS_BASE);
};

impl CpuLocal {
    const fn new() -> Self {
        Self {
            self_ptr: 0,
            cpu_id: 0,
            apic_id: 0,
            _pad0: 0,
            kernel_rsp: 0,
            user_rsp: 0,
            user_fs_base: 0,
            online: AtomicBool::new(false),
        }
    }
}

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}

static PER_CPU: [SyncCell<CpuLocal>; MAX_CPUS] = {
    const INIT: SyncCell<CpuLocal> = SyncCell(UnsafeCell::new(CpuLocal::new()));
    [INIT; MAX_CPUS]
};

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
#[repr(C, align(16))]
struct ApStack([u8; AP_STACK_SIZE]);

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
static AP_STACKS: [SyncCell<ApStack>; MAX_CPUS] = {
    const INIT: SyncCell<ApStack> = SyncCell(UnsafeCell::new(ApStack([0; AP_STACK_SIZE])));
    [INIT; MAX_CPUS]
};

static LAPIC_BASE_PA: AtomicU64 = AtomicU64::new(DEFAULT_LAPIC_PA);
static TSC_FREQ_HZ: AtomicU64 = AtomicU64::new(1_000_000_000);
static LAPIC_TIMER_HZ: AtomicU64 = AtomicU64::new(100_000_000);
static CPU_COUNT: AtomicUsize = AtomicUsize::new(1);
static ONLINE_CPU_MASK: AtomicU64 = AtomicU64::new(1);
static BOOT_PML4_PA: AtomicU64 = AtomicU64::new(0);
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
static AP_BOOT_ACK: AtomicU32 = AtomicU32::new(0);
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
static AP_CUSTOM_ENTRY: [AtomicU64; MAX_CPUS] = {
    const ZERO: AtomicU64 = AtomicU64::new(0);
    [ZERO; MAX_CPUS]
};
static GS_BASE_READY: AtomicBool = AtomicBool::new(false);

/// Record the boot PML4 physical address (must be < 4 GiB) for AP trampoline handoff.
pub fn set_boot_pml4_pa(pa: u64) {
    BOOT_PML4_PA.store(pa, Ordering::Release);
}

#[inline]
pub fn boot_pml4_pa() -> u64 {
    BOOT_PML4_PA.load(Ordering::Acquire)
}

/// Initialize per-CPU `GS_BASE` / `KERNEL_GS_BASE` / `TSC_AUX` for `cpu_id`.
///
/// # Safety
/// Must be called once on `cpu_id` during bring-up with interrupts disabled.
pub unsafe fn init_per_cpu(cpu_id: usize, apic_id: u32, kernel_rsp: u64) {
    assert!(cpu_id < MAX_CPUS);
    let slot = &mut *PER_CPU[cpu_id].0.get();
    let ptr = slot as *mut CpuLocal as u64;
    slot.self_ptr = ptr;
    slot.cpu_id = cpu_id as u64;
    slot.apic_id = apic_id;
    slot.kernel_rsp = kernel_rsp;
    slot.user_rsp = 0;
    slot.user_fs_base = 0;
    slot.online.store(true, Ordering::Release);

    wrmsr(MSR_IA32_GS_BASE, ptr);
    wrmsr(MSR_IA32_KERNEL_GS_BASE, 0);
    wrmsr(MSR_IA32_FS_BASE, 0);

    // Program IA32_TSC_AUX so userspace `rdtscp` (vDSO getcpu) returns `(node=0 << 12) | cpu_id`.
    let ext = cpuid(0x8000_0001, 0);
    if (ext.edx & (1 << 27)) != 0 {
        wrmsr(MSR_IA32_TSC_AUX, (cpu_id as u64) & 0xFFF);
    }

    ONLINE_CPU_MASK.fetch_or(1u64 << (cpu_id & 63), Ordering::AcqRel);
    if cpu_id == 0 {
        GS_BASE_READY.store(true, Ordering::Release);
    }
}

/// Fast O(1) lookup of the current logical CPU ID via `gs:[CPU_LOCAL_OFF_CPU_ID]`.
#[inline]
pub fn current_cpu_id() -> usize {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        if !GS_BASE_READY.load(Ordering::Relaxed) {
            return 0;
        }
        let id: u64;
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[{}]",
                out(reg) id,
                const CPU_LOCAL_OFF_CPU_ID,
                options(nomem, nostack, preserves_flags),
            );
        }
        id as usize
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        0
    }
}

/// Update current CPU's kernel stack top used by both `TSS.rsp0` and `SYSCALL` entry.
#[inline]
pub fn set_current_kernel_stack(rsp0: u64) {
    let cpu = current_cpu_id();
    gdt::set_kernel_stack(cpu, rsp0);
    if cpu < MAX_CPUS {
        unsafe {
            (*PER_CPU[cpu].0.get()).kernel_rsp = rsp0;
        }
    }
}

/// Update current CPU's cached user TLS (`FS_BASE`) and program `IA32_FS_BASE`.
#[inline]
pub fn set_user_fs_base(fs_base: u64) {
    let cpu = current_cpu_id();
    if cpu < MAX_CPUS {
        unsafe {
            (*PER_CPU[cpu].0.get()).user_fs_base = fs_base;
            wrmsr(MSR_IA32_FS_BASE, fs_base);
        }
    }
}

/// Program current CPU's user-mode `GS_BASE` by updating `IA32_KERNEL_GS_BASE`
/// (which `swapgs` moves into `GS_BASE` on ring-3 `sysretq`/`iretq` return).
#[inline]
pub fn set_user_gs_base(gs_base: u64) {
    if gs_base < crate::cpu::USER_ADDR_LIMIT {
        unsafe {
            wrmsr(MSR_IA32_KERNEL_GS_BASE, gs_base);
        }
    }
}

/// Read current CPU's cached user TLS (`FS_BASE`).
#[inline]
pub fn get_user_fs_base() -> u64 {
    let cpu = current_cpu_id();
    if cpu < MAX_CPUS {
        unsafe { (*PER_CPU[cpu].0.get()).user_fs_base }
    } else {
        0
    }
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
pub fn tsc_freq_hz() -> u64 {
    TSC_FREQ_HZ.load(Ordering::Acquire)
}

#[inline]
pub fn lapic_timer_hz() -> u64 {
    LAPIC_TIMER_HZ.load(Ordering::Acquire)
}

// --- Legacy 8259 PIC Disable ---

/// Remap legacy 8259 PIC vectors out of the CPU exception range (0..31) and mask all PIC IRQs.
pub fn disable_legacy_pic() {
    unsafe {
        // ICW1: start initialization in cascade mode
        outb(0x20, 0x11);
        io_wait();
        outb(0xA0, 0x11);
        io_wait();
        // ICW2: remap vectors to 0x20..0x27 and 0x28..0x2F
        outb(0x21, 0x20);
        io_wait();
        outb(0xA1, 0x28);
        io_wait();
        // ICW3: cascade wiring
        outb(0x21, 0x04);
        io_wait();
        outb(0xA1, 0x02);
        io_wait();
        // ICW4: 8086 mode
        outb(0x21, 0x01);
        io_wait();
        outb(0xA1, 0x01);
        io_wait();
        // Mask every IRQ line on both PICs
        outb(0x21, 0xFF);
        outb(0xA1, 0xFF);
    }
}

// --- Local APIC (xAPIC MMIO) ---

#[inline]
fn lapic_reg_ptr(offset: usize) -> *mut u32 {
    let base = phys_to_hhdm(LAPIC_BASE_PA.load(Ordering::Relaxed));
    (base as usize + offset) as *mut u32
}

#[inline]
pub fn lapic_read(offset: usize) -> u32 {
    unsafe { read_volatile(lapic_reg_ptr(offset)) }
}

#[inline]
pub fn lapic_write(offset: usize, val: u32) {
    unsafe { write_volatile(lapic_reg_ptr(offset), val) }
}

#[inline]
pub fn lapic_id() -> u32 {
    (lapic_read(LAPIC_ID) >> 24) & 0xFF
}

#[inline]
pub fn lapic_eoi() {
    lapic_write(LAPIC_EOI, 0);
}

fn lapic_wait_icr_idle() {
    for _ in 0..1_000_000u32 {
        if (lapic_read(LAPIC_ICR_LO) & LAPIC_ICR_BUSY) == 0 {
            return;
        }
        core::hint::spin_loop();
    }
}

/// Initialize the Local APIC on the currently executing CPU.
pub fn lapic_init_cpu() {
    let acpi_lapic = acpi::info().lapic_pa;
    if acpi_lapic != 0 {
        LAPIC_BASE_PA.store(acpi_lapic, Ordering::Release);
    }

    unsafe {
        // Ensure APIC Global Enable (bit 11) is set in IA32_APIC_BASE, preserving base address.
        let mut apic_base = rdmsr(MSR_IA32_APIC_BASE);
        let hw_pa = apic_base & 0x000F_FFFF_FFFF_F000;
        if hw_pa != 0 && acpi_lapic == DEFAULT_LAPIC_PA {
            LAPIC_BASE_PA.store(hw_pa, Ordering::Release);
        }
        apic_base |= 1 << 11;
        wrmsr(MSR_IA32_APIC_BASE, apic_base);
    }

    // Flat logical destination model.
    lapic_write(LAPIC_DFR, 0xFFFF_FFFF);
    let ldr = (lapic_read(LAPIC_LDR) & 0x00FF_FFFF) | (1u32 << 24);
    lapic_write(LAPIC_LDR, ldr);

    // Mask all LVT entries initially.
    lapic_write(LAPIC_LVT_TIMER, LAPIC_LVT_MASKED);
    lapic_write(LAPIC_LVT_THERMAL, LAPIC_LVT_MASKED);
    lapic_write(LAPIC_LVT_PERF, LAPIC_LVT_MASKED);
    lapic_write(LAPIC_LVT_LINT0, LAPIC_LVT_MASKED);
    lapic_write(LAPIC_LVT_LINT1, LAPIC_LVT_MASKED);
    lapic_write(LAPIC_LVT_ERROR, LAPIC_LVT_MASKED);

    // Clear Error Status Register (requires two writes on some CPUs).
    lapic_write(LAPIC_ESR, 0);
    lapic_write(LAPIC_ESR, 0);

    // Accept all interrupt priorities.
    lapic_write(LAPIC_TPR, 0);

    // Software-enable LAPIC with spurious vector 0xFF.
    lapic_write(LAPIC_SVR, LAPIC_SVR_ENABLE | (VECTOR_SPURIOUS as u32));

    // Set timer divider to divide-by-16.
    lapic_write(LAPIC_TIMER_DIV, 0x3);
    lapic_write(LAPIC_TIMER_INIT, 0);
}

/// Send an Inter-Processor Interrupt to logical `target_cpu` with `vector`.
pub fn send_ipi(target_cpu: usize, vector: u32) {
    if target_cpu >= MAX_CPUS {
        return;
    }
    let apic_id = unsafe { (*PER_CPU[target_cpu].0.get()).apic_id };
    lapic_send_raw_ipi(apic_id, (vector & 0xFF) | 0x0000_4000);
}

/// Broadcast an IPI with `vector` to all other CPUs (shorthand = All Excluding Self).
pub fn send_ipi_all_others(vector: u32) {
    let flags = crate::cpu::irq_save_disable();
    lapic_wait_icr_idle();
    lapic_write(LAPIC_ICR_HI, 0);
    // Shorthand 3 (All Excluding Self) = bits [19:18] = 0xC0000, Level Assert = 0x4000
    lapic_write(LAPIC_ICR_LO, (vector & 0xFF) | 0x000C_4000);
    lapic_wait_icr_idle();
    crate::cpu::irq_restore(flags);
}

fn lapic_send_raw_ipi(dest_apic_id: u32, icr_lo: u32) {
    let flags = crate::cpu::irq_save_disable();
    lapic_wait_icr_idle();
    lapic_write(LAPIC_ICR_HI, dest_apic_id << 24);
    lapic_write(LAPIC_ICR_LO, icr_lo);
    lapic_wait_icr_idle();
    crate::cpu::irq_restore(flags);
}

// --- I/O APIC ---

#[inline]
unsafe fn ioapic_read(base_pa: u64, reg: u32) -> u32 {
    let va = phys_to_hhdm(base_pa) as *mut u32;
    write_volatile(va, reg);
    read_volatile(va.add(4))
}

#[inline]
unsafe fn ioapic_write(base_pa: u64, reg: u32, val: u32) {
    let va = phys_to_hhdm(base_pa) as *mut u32;
    write_volatile(va, reg);
    write_volatile(va.add(4), val);
}

/// Mask all I/O APIC redirection entries across all discovered I/O APICs.
pub fn ioapic_init() {
    let acpi = acpi::info();
    for ioapic in acpi.ioapics() {
        if ioapic.phys_addr == 0 {
            continue;
        }
        unsafe {
            let ver = ioapic_read(ioapic.phys_addr, 0x01);
            let max_redir = ((ver >> 16) & 0xFF) + 1;
            for pin in 0..max_redir {
                let reg_lo = 0x10 + pin * 2;
                let reg_hi = reg_lo + 1;
                ioapic_write(ioapic.phys_addr, reg_lo, 1 << 16); // masked
                ioapic_write(ioapic.phys_addr, reg_hi, 0);
            }
        }
    }
}

/// Route a Global System Interrupt (`gsi`) through the owning I/O APIC to `vector` on `dest_apic_id`.
pub fn ioapic_route_gsi(
    gsi: u32,
    vector: u8,
    dest_apic_id: u8,
    level_triggered: bool,
    active_low: bool,
    masked: bool,
) -> bool {
    let acpi = acpi::info();
    for ioapic in acpi.ioapics() {
        if ioapic.phys_addr == 0 || gsi < ioapic.gsi_base {
            continue;
        }
        unsafe {
            let ver = ioapic_read(ioapic.phys_addr, 0x01);
            let count = ((ver >> 16) & 0xFF) + 1;
            let pin = gsi - ioapic.gsi_base;
            if pin < count {
                let mut lo: u32 = vector as u32;
                if active_low {
                    lo |= 1 << 13;
                }
                if level_triggered {
                    lo |= 1 << 15;
                }
                if masked {
                    lo |= 1 << 16;
                }
                let hi: u32 = (dest_apic_id as u32) << 24;
                let reg_lo = 0x10 + pin * 2;
                ioapic_write(ioapic.phys_addr, reg_lo + 1, hi);
                ioapic_write(ioapic.phys_addr, reg_lo, lo);
                return true;
            }
        }
    }
    false
}

/// Route an ISA IRQ (applying ACPI MADT Interrupt Source Overrides) to `vector` on BSP.
pub fn ioapic_route_isa_irq(isa_irq: u8, vector: u8, masked: bool) -> bool {
    let (gsi, level, active_low) = acpi::info().resolve_isa_irq(isa_irq);
    let bsp_apic_id = unsafe { (*PER_CPU[0].0.get()).apic_id as u8 };
    ioapic_route_gsi(gsi, vector, bsp_apic_id, level, active_low, masked)
}

// --- TSC & LAPIC Timer Calibration ---

/// Calibrate TSC and LAPIC timer frequencies using CPUID hints + PIT Channel 2 (10 ms window).
pub fn calibrate_timers() {
    // 1. Check KVM/QEMU hypervisor timing leaf 0x4000_0010 if present.
    let mut tsc_hz: u64 = 0;
    let mut lapic_hz: u64 = 0;

    let leaf1 = cpuid(1, 0);
    if (leaf1.ecx & (1 << 31)) != 0 {
        let hv_max = cpuid(0x4000_0000, 0).eax;
        if hv_max >= 0x4000_0010 {
            let hv_freq = cpuid(0x4000_0010, 0);
            if hv_freq.eax > 0 {
                tsc_hz = (hv_freq.eax as u64) * 1_000;
            }
            if hv_freq.ebx > 0 {
                // LAPIC timer divider is set to 16.
                lapic_hz = ((hv_freq.ebx as u64) * 1_000) / 16;
            }
        }
    }

    // 2. Check architectural CPUID 0x15 (TSC/crystal ratio) if TSC still unknown.
    if tsc_hz == 0 {
        let max_leaf = cpuid(0, 0).eax;
        if max_leaf >= 0x15 {
            let c15 = cpuid(0x15, 0);
            if c15.eax != 0 && c15.ebx != 0 && c15.ecx != 0 {
                tsc_hz = (c15.ecx as u64) * (c15.ebx as u64) / (c15.eax as u64);
            }
        }
    }

    // 3. Measure both TSC and LAPIC timer simultaneously over 10 ms via PIT Channel 2.
    if tsc_hz == 0 || lapic_hz == 0 {
        // PIT input clock = 1,193,182 Hz -> 10 ms = 11,932 ticks.
        const PIT_10MS_TICKS: u16 = 11_932;

        lapic_write(LAPIC_TIMER_DIV, 0x3); // Divide by 16
        lapic_write(LAPIC_LVT_TIMER, LAPIC_LVT_MASKED); // Masked one-shot

        unsafe {
            let p61 = inb(0x61);
            // Disable speaker (bit 1 = 0), enable PIT Ch2 gate (bit 0 = 1).
            outb(0x61, (p61 & !0x02) | 0x01);
            // Channel 2, lobyte/hibyte, mode 0 (interrupt on terminal count), binary.
            outb(0x43, 0xB0);
            outb(0x42, (PIT_10MS_TICKS & 0xFF) as u8);
            outb(0x42, (PIT_10MS_TICKS >> 8) as u8);

            let tsc_start = rdtsc();
            lapic_write(LAPIC_TIMER_INIT, 0xFFFF_FFFF);

            let mut spins = 0u32;
            while (inb(0x61) & 0x20) == 0 {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins > 80_000_000 {
                    break;
                }
            }

            let tsc_end = rdtsc();
            let lapic_cur = lapic_read(LAPIC_TIMER_CUR);
            lapic_write(LAPIC_TIMER_INIT, 0);

            // Restore port 0x61 gate state.
            outb(0x61, p61 & !0x03);

            if spins <= 80_000_000 {
                let dtsc = tsc_end.saturating_sub(tsc_start);
                let dlapic = 0xFFFF_FFFFu32.saturating_sub(lapic_cur) as u64;
                if tsc_hz == 0 && dtsc > 1_000 {
                    tsc_hz = dtsc.saturating_mul(100);
                }
                if lapic_hz == 0 && dlapic > 100 {
                    lapic_hz = dlapic.saturating_mul(100);
                }
            }
        }
    }

    if tsc_hz == 0 {
        tsc_hz = 1_000_000_000;
    }
    if lapic_hz == 0 {
        lapic_hz = 62_500_000;
    }

    TSC_FREQ_HZ.store(tsc_hz, Ordering::Release);
    LAPIC_TIMER_HZ.store(lapic_hz, Ordering::Release);

    // Seed shared 4 KiB-aligned vDSO timekeeping page and KernelServices boot epoch
    // with calibrated TSC frequency and real UTC Unix epoch from CMOS RTC (`0x70`/`0x71`).
    let real_epoch = crate::rtc::boot_unix_epoch_sec();
    r20_core::services::KernelServices::set_real_epoch_sec(real_epoch as u64);
    let now = rdtsc();
    let fresh = r20_core::time::VdsoData::new(tsc_hz);
    r20_core::services::KernelServices::update_vdso(|v| {
        *v = fresh;
        v.mono_sec = 0;
        v.mono_nsec = 0;
        v.real_sec = real_epoch;
        v.real_nsec = 0;
        v.cycle_last = now;
    });
}

/// Arm the current CPU's LAPIC timer in one-shot mode to fire after `delta_ns` nanoseconds.
pub fn set_timer_ns(delta_ns: u64) {
    let freq = LAPIC_TIMER_HZ.load(Ordering::Relaxed);
    let ticks_u128 = ((delta_ns as u128) * (freq as u128)) / 1_000_000_000u128;
    let ticks = if ticks_u128 == 0 {
        1u32
    } else if ticks_u128 > u32::MAX as u128 {
        u32::MAX
    } else {
        ticks_u128 as u32
    };
    lapic_write(LAPIC_TIMER_DIV, 0x3);
    lapic_write(LAPIC_LVT_TIMER, VECTOR_TIMER as u32); // One-shot, unmasked
    lapic_write(LAPIC_TIMER_INIT, ticks);
}

/// Busy-wait delay for approximately `us` microseconds using the calibrated TSC.
pub fn delay_us(us: u64) {
    let freq = TSC_FREQ_HZ.load(Ordering::Relaxed);
    let wait_ticks = ((us as u128) * (freq as u128)) / 1_000_000u128;
    let start = rdtsc();
    let mut spins = 0u64;
    while rdtsc().wrapping_sub(start) < wait_ticks as u64 {
        core::hint::spin_loop();
        spins += 1;
        if spins > 200_000_000 {
            break;
        }
    }
}

// --- Real-Mode AP Trampoline (copied to physical 0x7000) ---

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
core::arch::global_asm!(
    r#"
    .section .rodata.ap_trampoline, "a"
    .code16
    .globl r20_ap_trampoline_start
    .globl r20_ap_trampoline_end
    .globl r20_ap_trampoline_cr3
    .globl r20_ap_trampoline_stack
    .globl r20_ap_trampoline_cpu
    .globl r20_ap_trampoline_entry

    .set AP_PA, 0x7000

r20_ap_trampoline_start:
    cli
    cld
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movl $0x6FF0, %esp

    lgdtl (AP_PA + (ap_gdt_desc - r20_ap_trampoline_start))

    /* CR4: PSE (bit 4) | PAE (bit 5) | PGE (bit 7) */
    movl %cr4, %eax
    orl  $0xB0, %eax
    movl %eax, %cr4

    /* Load boot PML4 physical address */
    movl (AP_PA + (r20_ap_trampoline_cr3 - r20_ap_trampoline_start)), %eax
    movl %eax, %cr3

    /* EFER: SCE (bit 0) | LME (bit 8) | NXE (bit 11) */
    movl $0xC0000080, %ecx
    rdmsr
    orl  $0x901, %eax
    wrmsr

    /* CR0: PE | MP | WP | PG */
    movl %cr0, %eax
    orl  $0x80010003, %eax
    movl %eax, %cr0

    ljmpl $0x08, $(AP_PA + (ap_long_mode - r20_ap_trampoline_start))

    .align 8
ap_gdt:
    .quad 0x0000000000000000
    .quad 0x00AF9A000000FFFF
    .quad 0x00CF92000000FFFF
ap_gdt_desc:
    .word 23
    .long AP_PA + (ap_gdt - r20_ap_trampoline_start)

    .align 8
r20_ap_trampoline_cr3:
    .long 0
    .long 0
r20_ap_trampoline_stack:
    .quad 0
r20_ap_trampoline_cpu:
    .long 0
    .long 0
r20_ap_trampoline_entry:
    .quad 0

    .code64
ap_long_mode:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    xorw %ax, %ax
    movw %ax, %fs
    movw %ax, %gs
    movq r20_ap_trampoline_stack(%rip), %rsp
    movl r20_ap_trampoline_cpu(%rip), %edi
    movq r20_ap_trampoline_entry(%rip), %rax
    call *%rax
1:
    cli
    hlt
    jmp 1b

r20_ap_trampoline_end:
    .previous
    "#,
    options(att_syntax)
);

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
extern "C" {
    static r20_ap_trampoline_start: u8;
    static r20_ap_trampoline_end: u8;
    static r20_ap_trampoline_cr3: u32;
    static r20_ap_trampoline_stack: u64;
    static r20_ap_trampoline_cpu: u32;
    static r20_ap_trampoline_entry: u64;
    fn r20_secondary_cpu_main(cpu_id: usize) -> !;
}

/// Rust 64-bit entry point jumped to by every Application Processor from the AP trampoline.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
#[no_mangle]
extern "C" fn r20_ap_rust_entry(cpu_id: u32) -> ! {
    let cpu = cpu_id as usize;
    let stack_top = ap_stack_top(cpu);

    unsafe {
        gdt::init_for_cpu(cpu, stack_top);
        crate::trap::load_idt();
        lapic_init_cpu();
        let my_apic_id = lapic_id();
        init_per_cpu(cpu, my_apic_id, stack_top);
        crate::trap::init_syscall_msrs();
    }
    crate::boot::enable_cpu_features();

    // Signal BSP that this AP has finished architectural bring-up, then arm periodic tick.
    AP_BOOT_ACK.store(1, Ordering::Release);
    set_timer_ns(DEFAULT_TICK_NS);

    let custom = AP_CUSTOM_ENTRY[cpu].load(Ordering::Acquire);
    if custom != 0 {
        let entry_fn: extern "C" fn(usize) -> ! = unsafe { core::mem::transmute(custom as usize) };
        entry_fn(cpu)
    } else {
        unsafe { r20_secondary_cpu_main(cpu) }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
#[inline]
fn ap_stack_top(cpu_id: usize) -> u64 {
    let base = AP_STACKS[cpu_id].0.get() as u64;
    (base + AP_STACK_SIZE as u64) & !0xFu64
}

/// Copy the real-mode AP trampoline to physical `0x7000` and start a single AP via SIPI/SIPI
/// (optionally sending the preceding INIT IPI + reset delay when `send_init` is true).
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
fn boot_ap_by_apic_id(
    cpu_id: usize,
    target_apic_id: u32,
    stack_top: u64,
    send_init: bool,
) -> bool {
    let pml4_pa = BOOT_PML4_PA.load(Ordering::Acquire);
    if pml4_pa == 0 || pml4_pa >= 0x1_0000_0000 {
        return false;
    }

    unsafe {
        let start = core::ptr::addr_of!(r20_ap_trampoline_start) as usize;
        let end = core::ptr::addr_of!(r20_ap_trampoline_end) as usize;
        let len = end - start;
        if len == 0 || len > 4096 {
            return false;
        }

        let dst_base = phys_to_hhdm(AP_TRAMPOLINE_PA) as *mut u8;
        core::ptr::copy_nonoverlapping(start as *const u8, dst_base, len);

        let off_cr3 = core::ptr::addr_of!(r20_ap_trampoline_cr3) as usize - start;
        let off_stack = core::ptr::addr_of!(r20_ap_trampoline_stack) as usize - start;
        let off_cpu = core::ptr::addr_of!(r20_ap_trampoline_cpu) as usize - start;
        let off_entry = core::ptr::addr_of!(r20_ap_trampoline_entry) as usize - start;

        write_volatile(dst_base.add(off_cr3) as *mut u32, pml4_pa as u32);
        write_volatile(dst_base.add(off_stack) as *mut u64, stack_top);
        write_volatile(dst_base.add(off_cpu) as *mut u32, cpu_id as u32);
        write_volatile(
            dst_base.add(off_entry) as *mut u64,
            r20_ap_rust_entry as *const () as usize as u64,
        );
    }

    core::sync::atomic::fence(Ordering::SeqCst);
    AP_BOOT_ACK.store(0, Ordering::Release);

    if send_init {
        // 1. Send INIT IPI (Assert, Edge/Level=1, Delivery Mode = 101 INIT -> 0x4500).
        lapic_send_raw_ipi(target_apic_id, 0x0000_4500);
        let init_wait_us = if (cpuid(1, 0).ecx & (1 << 31)) != 0 {
            1_000 // Hypervisor (KVM/QEMU) emulates LAPIC INIT synchronously
        } else {
            10_000 // Intel MP spec 10 ms reset window on physical hardware
        };
        delay_us(init_wait_us);
    }

    // 2. Send first SIPI (Delivery Mode = 110 Startup -> 0x4600 | vector).
    lapic_send_raw_ipi(target_apic_id, 0x0000_4600 | AP_SIPI_VECTOR);

    for _ in 0..200u32 {
        if AP_BOOT_ACK.load(Ordering::Acquire) != 0 {
            return true;
        }
        delay_us(50);
    }

    // 3. Send second SIPI if first did not complete yet.
    lapic_send_raw_ipi(target_apic_id, 0x0000_4600 | AP_SIPI_VECTOR);

    for _ in 0..2_000u32 {
        if AP_BOOT_ACK.load(Ordering::Acquire) != 0 {
            return true;
        }
        delay_us(50);
    }

    false
}

/// Discover all CPUs from ACPI MADT and bring up every Application Processor (AP).
/// Returns the total number of online CPUs (including BSP).
pub fn bring_up_aps() -> usize {
    let acpi = acpi::info();
    let bsp_apic_id = lapic_id();

    // Ensure CPU 0's apic_id matches the live BSP LAPIC ID.
    unsafe {
        (*PER_CPU[0].0.get()).apic_id = bsp_apic_id;
    }

    let mut logical_count: usize = 1;
    let mut ap_list: [(usize, u32); MAX_CPUS] = [(0, 0); MAX_CPUS];
    let mut ap_n: usize = 0;

    for &apic in acpi.lapic_ids() {
        if apic == bsp_apic_id {
            continue;
        }
        if logical_count >= MAX_CPUS {
            break;
        }
        let cid = logical_count;
        unsafe {
            (*PER_CPU[cid].0.get()).apic_id = apic;
            (*PER_CPU[cid].0.get()).cpu_id = cid as u64;
        }
        ap_list[ap_n] = (cid, apic);
        ap_n += 1;
        logical_count += 1;
    }

    CPU_COUNT.store(logical_count, Ordering::Release);

    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        if ap_n > 0 {
            // Send INIT IPI to all APs up front so all cores share a single reset window.
            for &(_, apic) in &ap_list[..ap_n] {
                lapic_send_raw_ipi(apic, 0x0000_4500);
            }
            let init_wait_us = if (cpuid(1, 0).ecx & (1 << 31)) != 0 {
                1_000 // Hypervisor (KVM/QEMU) emulates LAPIC INIT synchronously
            } else {
                10_000 // Intel MP spec 10 ms window on bare metal
            };
            delay_us(init_wait_us);
        }
        let mut online = 1usize;
        for &(cid, apic) in &ap_list[..ap_n] {
            let stack_top = ap_stack_top(cid);
            if boot_ap_by_apic_id(cid, apic, stack_top, false) {
                online += 1;
            }
        }
        CPU_COUNT.store(online, Ordering::Release);
        online
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = ap_list;
        1
    }
}

/// Start a secondary CPU on demand (implements `ArchHalOps::start_cpu`).
pub fn start_cpu(cpu_id: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()> {
    if cpu_id == 0 || cpu_id >= MAX_CPUS {
        return Err(Errno::EINVAL);
    }
    let already_online = unsafe { (*PER_CPU[cpu_id].0.get()).online.load(Ordering::Acquire) };
    if already_online {
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let apic = unsafe { (*PER_CPU[cpu_id].0.get()).apic_id };
        if !entry_pa.is_null() {
            AP_CUSTOM_ENTRY[cpu_id].store(phys_to_hhdm(entry_pa.as_u64()), Ordering::Release);
        }
        let sp = if stack_top.is_null() {
            ap_stack_top(cpu_id)
        } else {
            stack_top.as_u64() & !0xFu64
        };
        if boot_ap_by_apic_id(cpu_id, apic, sp, true) {
            Ok(())
        } else {
            Err(Errno::EIO)
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = (entry_pa, stack_top);
        Err(Errno::ENOSYS)
    }
}
