//! Per-CPU x86_64 GDT, 64-bit TSS, and IST emergency stacks.
//!
//! Selector layout is strictly ordered to satisfy the `SYSCALL` / `SYSRET` `IA32_STAR`
//! hardware contract:
//! - `0x00`: Null descriptor
//! - `0x08`: Kernel 64-bit Code (`KCS`)
//! - `0x10`: Kernel 64-bit Data (`KDS`)
//! - `0x18`: User 32-bit Compat Code (base for `SYSRET` `STAR[63:48] = 0x1B`)
//! - `0x20`: User 64-bit Data (`UDS = 0x23` with RPL=3 -> `STAR[63:48] + 8 | 3`)
//! - `0x28`: User 64-bit Code (`UCS = 0x2B` with RPL=3 -> `STAR[63:48] + 16 | 3`)
//! - `0x30`: 16-byte 64-bit TSS descriptor (`TSS_SEL = 0x30`)

use core::cell::UnsafeCell;
use core::mem::size_of;

use r20_core::sync::MAX_CPUS;

use crate::cpu::{lgdt, ltr, reload_segments, DescriptorTablePointer};

pub const SEL_NULL: u16 = 0x00;
pub const SEL_KCS: u16 = 0x08;
pub const SEL_KDS: u16 = 0x10;
pub const SEL_UCS32: u16 = 0x18 | 3;
pub const SEL_UDS: u16 = 0x20 | 3;
pub const SEL_UCS: u16 = 0x28 | 3;
pub const SEL_TSS: u16 = 0x30;

/// Value programmed into `IA32_STAR`:
/// - `[47:32]` = `SEL_KCS` (`0x08` -> CS=0x08, SS=0x10 on SYSCALL)
/// - `[63:48]` = `SEL_UCS32` (`0x1B` -> SS=0x23, CS=0x2B on 64-bit SYSRET)
pub const STAR_MSR_VALUE: u64 = ((SEL_UCS32 as u64) << 48) | ((SEL_KCS as u64) << 32);

/// IST index for Double Fault (`#DF`).
pub const IST_DOUBLE_FAULT: u8 = 1;
/// IST index for Non-Maskable Interrupt (`NMI`).
pub const IST_NMI: u8 = 2;
/// IST index for Machine Check (`#MC`).
pub const IST_MACHINE_CHECK: u8 = 3;

const IST_STACK_SIZE: usize = 8192;

// Standard 64-bit flat code/data GDT entries.
const DESC_NULL: u64 = 0x0000_0000_0000_0000;
const DESC_KCS: u64 = 0x00AF_9A00_0000_FFFF; // L=1, D=0, G=1, P=1, DPL=0, Code RX
const DESC_KDS: u64 = 0x00CF_9200_0000_FFFF; // D=1, G=1, P=1, DPL=0, Data RW
const DESC_UCS32: u64 = 0x00CF_FA00_0000_FFFF; // 32-bit compat slot for SYSRET STAR base
const DESC_UDS: u64 = 0x00CF_F200_0000_FFFF; // D=1, G=1, P=1, DPL=3, Data RW
const DESC_UCS: u64 = 0x00AF_FA00_0000_FFFF; // L=1, D=0, G=1, P=1, DPL=3, Code RX

/// Hardware 64-bit Task State Segment (104 bytes).
#[repr(C, packed)]
#[derive(Copy, Clone)]
pub struct TaskStateSegment {
    pub reserved0: u32,
    pub rsp: [u64; 3],
    pub reserved1: u64,
    pub ist: [u64; 7],
    pub reserved2: u64,
    pub reserved3: u16,
    pub iomap_base: u16,
}

const _: () = assert!(size_of::<TaskStateSegment>() == 104);

impl TaskStateSegment {
    pub const fn new() -> Self {
        Self {
            reserved0: 0,
            rsp: [0; 3],
            reserved1: 0,
            ist: [0; 7],
            reserved2: 0,
            reserved3: 0,
            iomap_base: size_of::<TaskStateSegment>() as u16,
        }
    }
}

/// Encode a 16-byte 64-bit Available TSS system descriptor (`type = 0x9`, `P = 1`, `DPL = 0`).
#[inline]
pub const fn encode_tss_descriptor(base: u64, limit: u32) -> (u64, u64) {
    let lim_lo = (limit & 0xFFFF) as u64;
    let lim_hi = ((limit >> 16) & 0xF) as u64;
    let base_lo = base & 0x00FF_FFFF;
    let base_mid = (base >> 24) & 0xFF;
    let base_hi = (base >> 32) & 0xFFFF_FFFF;
    let access: u64 = 0x89; // Present | Available 64-bit TSS (0x9)

    let low = lim_lo | (base_lo << 16) | (access << 40) | (lim_hi << 48) | (base_mid << 56);
    let high = base_hi;
    (low, high)
}

#[repr(C, align(64))]
struct CpuGdtTss {
    gdt: [u64; 8],
    tss: TaskStateSegment,
}

impl CpuGdtTss {
    const fn new() -> Self {
        Self {
            gdt: [
                DESC_NULL,
                DESC_KCS,
                DESC_KDS,
                DESC_UCS32,
                DESC_UDS,
                DESC_UCS,
                0,
                0,
            ],
            tss: TaskStateSegment::new(),
        }
    }
}

#[repr(C, align(16))]
struct IstStacks {
    df: [u8; IST_STACK_SIZE],
    nmi: [u8; IST_STACK_SIZE],
    mc: [u8; IST_STACK_SIZE],
}

impl IstStacks {
    const fn new() -> Self {
        Self {
            df: [0; IST_STACK_SIZE],
            nmi: [0; IST_STACK_SIZE],
            mc: [0; IST_STACK_SIZE],
        }
    }
}

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}

static CPU_GDT_TSS: [SyncCell<CpuGdtTss>; MAX_CPUS] = {
    const INIT: SyncCell<CpuGdtTss> = SyncCell(UnsafeCell::new(CpuGdtTss::new()));
    [INIT; MAX_CPUS]
};

static CPU_IST_STACKS: [SyncCell<IstStacks>; MAX_CPUS] = {
    const INIT: SyncCell<IstStacks> = SyncCell(UnsafeCell::new(IstStacks::new()));
    [INIT; MAX_CPUS]
};

/// Initialize and load the GDT, segment registers, and 64-bit TSS with IST stacks for `cpu_id`.
///
/// # Safety
/// Must be called once per logical CPU during bring-up on that CPU with interrupts disabled.
pub unsafe fn init_for_cpu(cpu_id: usize, initial_rsp0: u64) {
    assert!(cpu_id < MAX_CPUS, "cpu_id out of bounds");
    let entry = &mut *CPU_GDT_TSS[cpu_id].0.get();
    let ist = &*CPU_IST_STACKS[cpu_id].0.get();

    entry.tss = TaskStateSegment::new();
    entry.tss.rsp[0] = initial_rsp0;
    entry.tss.ist[(IST_DOUBLE_FAULT - 1) as usize] =
        (ist.df.as_ptr() as u64 + IST_STACK_SIZE as u64) & !0xFu64;
    entry.tss.ist[(IST_NMI - 1) as usize] =
        (ist.nmi.as_ptr() as u64 + IST_STACK_SIZE as u64) & !0xFu64;
    entry.tss.ist[(IST_MACHINE_CHECK - 1) as usize] =
        (ist.mc.as_ptr() as u64 + IST_STACK_SIZE as u64) & !0xFu64;

    let tss_base = core::ptr::addr_of!(entry.tss) as u64;
    let tss_limit = (size_of::<TaskStateSegment>() - 1) as u32;
    let (tss_lo, tss_hi) = encode_tss_descriptor(tss_base, tss_limit);
    entry.gdt[6] = tss_lo;
    entry.gdt[7] = tss_hi;

    let gdtr = DescriptorTablePointer {
        limit: (size_of::<[u64; 8]>() - 1) as u16,
        base: entry.gdt.as_ptr() as u64,
    };

    lgdt(&gdtr);
    reload_segments(SEL_KCS, SEL_KDS);
    ltr(SEL_TSS);
}

/// Update `TSS.rsp0` for `cpu_id` (used when switching tasks or entering user mode).
#[inline]
pub fn set_kernel_stack(cpu_id: usize, rsp0: u64) {
    if cpu_id >= MAX_CPUS {
        return;
    }
    // SAFETY: Each CPU exclusively owns its own TSS slot.
    unsafe {
        let entry = &mut *CPU_GDT_TSS[cpu_id].0.get();
        entry.tss.rsp[0] = rsp0;
    }
}
