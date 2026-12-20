//! AArch64 early boot: 64-byte ARM64 Linux Image header (`ARM\x64` at `+0x38`, `text_offset=0x80000`),
//! EL3/EL2 -> EL1 drop, 4-level 48-bit `TTBR0`/`TTBR1` paging with 2 MiB block mappings for
//! RAM/MMIO, secondary CPU PSCI entry trampoline, FDT parsing into `BootInfo`, and `r20_kernel_main`.

use r20_core::addr::PhysAddr;
use r20_core::fdt::Fdt;
use r20_core::hal::{ArchKind, BootInfo, MemRegion, MemRegionKind, MAX_MEM_REGIONS};
use r20_core::services::KernelServices;
use r20_core::sync::MAX_CPUS;

use crate::smp::{self, PerCpuBlock, PsciConduit};
use crate::HHDM_OFFSET;

/// Linux ARM64 Image magic (`"ARM\x64"`, little-endian `0x644d5241`).
pub const ARM64_IMAGE_MAGIC: u32 = 0x644D_5241;
/// Standard QEMU `virt` load offset above DRAM base (`0x4000_0000 + 0x80000 = 0x4008_0000`).
pub const ARM64_TEXT_OFFSET: u64 = 0x0008_0000;
/// BSP boot stack size (64 KiB).
pub const BOOT_STACK_SIZE: usize = 64 * 1024;

const _: () = assert!(core::mem::size_of::<PerCpuBlock>() == 64);

#[repr(C, align(16))]
struct BootStack([u8; BOOT_STACK_SIZE]);

#[no_mangle]
#[link_section = ".bss.stack"]
static mut BOOT_STACK: BootStack = BootStack([0u8; BOOT_STACK_SIZE]);

/// Contiguous static 4 KiB-aligned early boot page tables (7 tables = 28 KiB):
/// - `+0x0000`: `ttbr0_l0` (identity map for MMU bring-up and secondary CPU entry)
/// - `+0x1000`: `ttbr1_l0` (higher-half direct map at `HHDM_OFFSET = 0xFFFF_8000_0000_0000`)
/// - `+0x2000`: `l1` (shared L1: L1[0]=MMIO, L1[1..4]=3 GiB RAM, L1[256]=1 GiB PCIe ECAM)
/// - `+0x3000`: `l2_mmio` (512 x 2 MiB Device-nGnRnE blocks covering PA `0x0000_0000..0x4000_0000`)
/// - `+0x4000`: `l2_ram0` (512 x 2 MiB Normal WBWA blocks covering PA `0x4000_0000..0x8000_0000`)
/// - `+0x5000`: `l2_ram1` (512 x 2 MiB Normal WBWA blocks covering PA `0x8000_0000..0xC000_0000`)
/// - `+0x6000`: `l2_ram2` (512 x 2 MiB Normal WBWA blocks covering PA `0xC000_0000..0x1_0000_0000`)
#[repr(C, align(4096))]
pub struct BootPageTables {
    pub ttbr0_l0: [u64; 512],
    pub ttbr1_l0: [u64; 512],
    pub l1: [u64; 512],
    pub l2_mmio: [u64; 512],
    pub l2_ram0: [u64; 512],
    pub l2_ram1: [u64; 512],
    pub l2_ram2: [u64; 512],
}

const _: () = assert!(core::mem::size_of::<BootPageTables>() == 7 * 4096);
const _: () = assert!(core::mem::offset_of!(BootPageTables, ttbr0_l0) == 0x0000);
const _: () = assert!(core::mem::offset_of!(BootPageTables, ttbr1_l0) == 0x1000);
const _: () = assert!(core::mem::offset_of!(BootPageTables, l1) == 0x2000);
const _: () = assert!(core::mem::offset_of!(BootPageTables, l2_mmio) == 0x3000);
const _: () = assert!(core::mem::offset_of!(BootPageTables, l2_ram0) == 0x4000);
const _: () = assert!(core::mem::offset_of!(BootPageTables, l2_ram1) == 0x5000);
const _: () = assert!(core::mem::offset_of!(BootPageTables, l2_ram2) == 0x6000);

#[no_mangle]
static mut BOOT_TABLES: BootPageTables = BootPageTables {
    ttbr0_l0: [0; 512],
    ttbr1_l0: [0; 512],
    l1: [0; 512],
    l2_mmio: [0; 512],
    l2_ram0: [0; 512],
    l2_ram1: [0; 512],
    l2_ram2: [0; 512],
};

/// Return the physical address of the kernel's `TTBR1_EL1` L0 root page table.
#[inline]
pub fn kernel_ttbr1_root_pa() -> PhysAddr {
    // SAFETY: Taking the raw address of static boot page tables does not create a reference.
    let va = unsafe { core::ptr::addr_of!(BOOT_TABLES.ttbr1_l0) } as u64;
    PhysAddr::new(va.saturating_sub(HHDM_OFFSET))
}

/// Return the physical entry address of the PSCI `CPU_ON` secondary CPU assembly trampoline.
#[inline]
pub fn secondary_entry_pa() -> u64 {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            static _secondary_start: u8;
        }
        let va = core::ptr::addr_of!(_secondary_start) as u64;
        va.saturating_sub(HHDM_OFFSET)
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        0
    }
}

/// Clean the static boot page tables to Point of Coherency so secondary CPUs booting with
/// MMU/caches disabled observe valid descriptors.
pub fn flush_boot_page_tables_poc() {
    let va = core::ptr::addr_of!(BOOT_TABLES) as usize;
    smp::clean_dcache_poc(va, core::mem::size_of::<BootPageTables>());
}

/// Parse an FDT blob into `boot_info` and configure SMP MPIDRs + PSCI conduit.
/// Exposed publicly so host unit tests can validate FDT -> `BootInfo` translation directly.
pub fn populate_boot_info_from_fdt(fdt: &Fdt<'_>, dtb_pa: PhysAddr, boot_info: &mut BootInfo) {
    boot_info.dtb_pa = dtb_pa;

    // 1. Usable DRAM regions from `/memory*`.
    let mut mem_regs = [MemRegion::default(); MAX_MEM_REGIONS];
    let n = fdt.memory_regions(&mut mem_regs);
    for r in &mem_regs[..n] {
        boot_info.add_region(r.base, r.len, MemRegionKind::Usable);
    }

    // 2. Reserve DTB blob metadata region.
    if !dtb_pa.is_null() {
        boot_info.add_region(dtb_pa, fdt.totalsize() as u64, MemRegionKind::Dtb);
    }

    // 3. Extract `/chosen/bootargs`.
    if let Some(args) = fdt.chosen_bootargs() {
        boot_info.set_cmdline(args);
    }

    // 4. Extract `/chosen` initrd (`linux,initrd-start`..`linux,initrd-end`).
    if let Some((initrd_pa, initrd_len)) = fdt.chosen_initrd() {
        boot_info.initramfs_pa = initrd_pa;
        boot_info.initramfs_len = initrd_len;
        boot_info.add_region(initrd_pa, initrd_len, MemRegionKind::Initramfs);
    }

    // 5. Enumerate CPUs under `/cpus` and record each CPU's hardware MPIDR (`reg`).
    let mut cpu_idx = 0usize;
    fdt.walk(|node| {
        if node.depth() == 2 && node.parent_name() == Some("cpus") {
            let is_cpu = node
                .property("device_type")
                .and_then(|p| p.as_str())
                .map_or(false, |s| s == "cpu")
                || node.name().starts_with("cpu@")
                || node.name() == "cpu";
            if is_cpu && cpu_idx < MAX_CPUS {
                let mpidr = node
                    .property("reg")
                    .and_then(|p| p.as_u64_or_u32())
                    .unwrap_or(cpu_idx as u64);
                smp::register_cpu_mpidr(cpu_idx, mpidr);
                cpu_idx += 1;
            }
        }
    });
    if cpu_idx > 0 {
        boot_info.cpu_count = cpu_idx as u32;
    }

    // 6. Detect PSCI conduit method (`"hvc"` vs `"smc"`) from `/psci`.
    if let Some(psci) = fdt.find_node("/psci") {
        if let Some(method) = psci.property("method").and_then(|p| p.as_str()) {
            if method == "smc" {
                smp::set_psci_conduit(PsciConduit::Smc);
            } else {
                smp::set_psci_conduit(PsciConduit::Hvc);
            }
        }
    }
}

/// Primary Rust early-boot entry point invoked from `_boot_high` in higher-half VA (`TTBR1_EL1`).
#[no_mangle]
pub extern "C" fn aarch64_boot_main(dtb_pa: u64, boot_stack_top: u64) -> ! {
    // 1. Initialize BSP Per-CPU (`TPIDR_EL1` / `TPIDRRO_EL0`) and PL011 UART console.
    smp::init_percpu(0, boot_stack_top);
    crate::gic::pl011_init();

    // 2. Register AArch64 HAL and dedicated 4 KiB vDSO vvar physical address.
    let _ = KernelServices::register_hal(&crate::HAL);
    KernelServices::set_vdso_page_pa(crate::vdso::vdso_vvar_pa());

    // 3. Initialize GICv2 Distributor + BSP CPU interface and ARM Generic Timer + vDSO anchor.
    crate::gic::init_bsp();
    crate::gic::timer_init_bsp();

    // 4. Construct `BootInfo` from linker bounds and FDT passed in `x0`.
    let mut boot_info = BootInfo::empty(ArchKind::Aarch64);
    boot_info.hhdm_offset = HHDM_OFFSET;
    boot_info.boot_cpu_id = 0;

    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            static __text_start: u8;
            static _end: u8;
        }
        let kstart_va = core::ptr::addr_of!(__text_start) as u64;
        let kend_va = core::ptr::addr_of!(_end) as u64;
        let kstart_pa = PhysAddr::new(kstart_va.saturating_sub(HHDM_OFFSET));
        let kend_pa = PhysAddr::new(kend_va.saturating_sub(HHDM_OFFSET));
        boot_info.kernel_pa_start = kstart_pa;
        boot_info.kernel_pa_end = kend_pa;
    }

    if dtb_pa != 0 && dtb_pa < 0x1_0000_0000 {
        let dtb_va = (HHDM_OFFSET + dtb_pa) as *const u8;
        // SAFETY: `BOOT_TABLES` maps physical RAM `0x4000_0000..0x1_0000_0000` into `HHDM_OFFSET`.
        if let Ok(fdt) = unsafe { Fdt::from_ptr(dtb_va) } {
            populate_boot_info_from_fdt(&fdt, PhysAddr::new(dtb_pa), &mut boot_info);
        }
    }

    // Fallback usable RAM if FDT was absent or had no `/memory` node (QEMU virt default 512 MiB).
    if boot_info.mem_region_count == 0 {
        boot_info.add_region(PhysAddr::new(0x4000_0000), 512 * 1024 * 1024, MemRegionKind::Usable);
    }

    // Record Kernel region metadata.
    if boot_info.kernel_pa_end > boot_info.kernel_pa_start {
        boot_info.add_region(
            boot_info.kernel_pa_start,
            boot_info.kernel_pa_end - boot_info.kernel_pa_start,
            MemRegionKind::Kernel,
        );
    }

    smp::set_cpu_count(boot_info.cpu_count as usize);

    // 5. Bring up secondary CPUs via PSCI `CPU_ON` (if `-smp N` with N > 1).
    if boot_info.cpu_count > 1 {
        smp::boot_secondary_cpus(boot_info.cpu_count as usize);
    }

    // 6. Hand off to architecture-independent `r20-kernel`.
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        extern "C" {
            fn r20_kernel_main(boot_info: &BootInfo) -> !;
        }
        unsafe { r20_kernel_main(&boot_info) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    loop {
        core::hint::spin_loop();
    }
}

// =============================================================================
// Bare-Metal Entry Assembly: ARM64 Image Header, EL2->EL1, MMU, Secondary Entry
// =============================================================================

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
core::arch::global_asm!(
    r#"
.section .text.entry, "ax"

// 64-byte Linux ARM64 Image Header (loaded by QEMU `virt` at PA 0x40080000 with X0 = dtb_pa)
.global _start
_start:
    b       _boot_entry              // +0x00: code0 (branch over header)
    .long   0                        // +0x04: code1
    .quad   0x00080000               // +0x08: text_offset (512 KiB -> 0x40080000)
    .quad   _end - _start            // +0x10: image_size
    .quad   0x0000000000000002       // +0x18: flags (little-endian, 4K pages, base of DRAM)
    .quad   0                        // +0x20: res2
    .quad   0                        // +0x28: res3
    .quad   0                        // +0x30: res4
    .long   0x644d5241               // +0x38: magic ("ARM\x64")
    .long   0                        // +0x3C: res5 (PE/COFF header offset = 0)

_boot_entry:
    // Preserve DTB physical address passed by QEMU in x0.
    mov     x19, x0
    msr     daifset, #0xf

    // Drop from EL3/EL2 to EL1h if needed.
    bl      .Ldrop_to_el1

    // Enable FP/SIMD (no EL0/EL1 traps) and EL0 virtual/physical counter access (zero-trap vDSO).
    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    mov     x0, #3
    msr     cntkctl_el1, x0
    isb

    // Zero .bss using PC-relative physical addresses before building boot page tables.
    adrp    x0, _bss_start
    add     x0, x0, :lo12:_bss_start
    adrp    x1, _bss_end
    add     x1, x1, :lo12:_bss_end
.Lbss_zero:
    cmp     x0, x1
    b.hs    .Lbss_done
    stp     xzr, xzr, [x0], #16
    b       .Lbss_zero
.Lbss_done:

    // Build 4-level 48-bit identity (TTBR0) and HHDM (TTBR1) boot page tables in BOOT_TABLES.
    adrp    x0, BOOT_TABLES
    add     x0, x0, :lo12:BOOT_TABLES
    // x0 = ttbr0_l0, x1 = ttbr1_l0, x2 = l1, x3 = l2_mmio, x4 = l2_ram0
    add     x1, x0, #0x1000
    add     x2, x0, #0x2000
    add     x3, x0, #0x3000
    add     x4, x0, #0x4000

    // L0 entries: ttbr0_l0[0] -> l1, ttbr1_l0[256] (0xFFFF800000000000) -> l1
    orr     x5, x2, #0x3
    str     x5, [x0, #0]
    str     x5, [x1, #0x800]

    // L1[0] -> l2_mmio, L1[1] -> l2_ram0, L1[2] -> l2_ram1, L1[3] -> l2_ram2
    orr     x5, x3, #0x3
    str     x5, [x2, #0]
    orr     x5, x4, #0x3
    str     x5, [x2, #8]
    add     x5, x4, #0x1000
    orr     x5, x5, #0x3
    str     x5, [x2, #16]
    add     x5, x4, #0x2000
    orr     x5, x5, #0x3
    str     x5, [x2, #24]

    // L1[256]: 1 GiB Device-nGnRnE block for QEMU virt high PCIe ECAM (PA 0x40_0000_0000..+1G)
    // Attrs: 0x0060_0000_0000_0401 (Block, AttrIdx=0 Device, AP=EL1 RW, AF=1, PXN=1, UXN=1)
    movz    x5, #0x0401
    movk    x5, #0x0060, lsl #48
    mov     x6, #0x40
    orr     x6, x5, x6, lsl #32      // PA 0x40_0000_0000 | Device block attrs
    str     x6, [x2, #0x800]

    // Fill l2_mmio[0..512]: 512 x 2 MiB Device-nGnRnE blocks covering PA 0x0000_0000..0x4000_0000
    mov     x6, #0                   // current PA
    mov     x7, #512                 // count
    mov     x8, x3                   // cursor
.Lfill_mmio:
    orr     x9, x6, x5
    str     x9, [x8], #8
    add     x6, x6, #0x200000
    subs    x7, x7, #1
    b.ne    .Lfill_mmio

    // Fill l2_ram0..l2_ram2 (1536 x 2 MiB Normal WBWA blocks covering PA 0x4000_0000..0x1_0000_0000)
    // Attrs: 0x0040_0000_0000_0705 (Block, AttrIdx=1 Normal, AP=EL1 RW, SH=ISH, AF=1, UXN=1)
    movz    x5, #0x0705
    movk    x5, #0x0040, lsl #48
    mov     x6, #0x40000000          // current PA
    mov     x7, #1536                // 3 * 512 entries = 3 GiB RAM
    mov     x8, x4                   // cursor (l2_ram0, contiguous with l2_ram1 & l2_ram2)
.Lfill_ram:
    orr     x9, x6, x5
    str     x9, [x8], #8
    add     x6, x6, #0x200000
    subs    x7, x7, #1
    b.ne    .Lfill_ram

    // Enable 4-level 48-bit MMU + I/D caches.
    bl      .Lenable_mmu

    // Transition PC into higher-half TTBR1 virtual address space.
    ldr     x9, =_boot_high
    br      x9

// --- Shared early helper: drop EL3 -> EL2 -> EL1h (preserves x19, x30) ---
.Ldrop_to_el1:
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    cmp     x0, #2
    b.lt    .Lin_el1
    b.eq    .Lel2_to_el1

    // EL3 -> EL2 (rare on QEMU virt, supported defensively).
    movz    x1, #0x0531              // SCR_EL3: RW=1 | HCE=1 | NS=1
    msr     scr_el3, x1
    mov     x1, #0x3c9               // SPSR_EL3: EL2h with DAIF masked
    msr     spsr_el3, x1
    adr     x1, .Lel2_to_el1
    msr     elr_el3, x1
    eret

.Lel2_to_el1:
    // Allow EL1 access to physical counter & timer and zero virtual offset (CNTVCT == CNTPCT).
    mrs     x1, cnthctl_el2
    orr     x1, x1, #3
    msr     cnthctl_el2, x1
    msr     cntvoff_el2, xzr

    // HCR_EL2: RW=1 (EL1 is AArch64), SWIO=1.
    mov     x1, #(1 << 31)
    orr     x1, x1, #(1 << 1)
    msr     hcr_el2, x1

    // Do not trap FP/SIMD to EL2.
    msr     cptr_el2, xzr

    // Safe MMU-off little-endian SCTLR_EL1 baseline.
    movz    x1, #0x0800
    movk    x1, #0x30d0, lsl #16
    msr     sctlr_el1, x1

    // Return to EL1h with DAIF masked.
    mov     x1, #0x3c5
    msr     spsr_el2, x1
    adr     x1, .Lin_el1
    msr     elr_el2, x1
    eret

.Lin_el1:
    ret

// --- Shared early helper: configure MAIR/TCR/TTBR0/TTBR1 and enable MMU + caches ---
.Lenable_mmu:
    // MAIR_EL1 = 0x0000_0000_0C44_FF00 (idx0=Device, idx1=Normal WBWA, idx2=Normal NC, idx3=GRE)
    movz    x1, #0xff00
    movk    x1, #0x0c44, lsl #16
    msr     mair_el1, x1

    // TCR_EL1 = 0xB510_3510 | (min(PARange, 5) << 32)
    movz    x1, #0x3510
    movk    x1, #0xb510, lsl #16
    mrs     x2, id_aa64mmfr0_el1
    and     x2, x2, #0xf
    cmp     x2, #5
    b.ls    1f
    mov     x2, #5
1:
    orr     x1, x1, x2, lsl #32
    msr     tcr_el1, x1

    // Load physical addresses of BOOT_TABLES.ttbr0_l0 and BOOT_TABLES.ttbr1_l0.
    adrp    x0, BOOT_TABLES
    add     x0, x0, :lo12:BOOT_TABLES
    add     x1, x0, #0x1000
    msr     ttbr0_el1, x0
    msr     ttbr1_el1, x1
    dsb     ish
    tlbi    vmalle1
    dsb     ish
    isb

    // SCTLR_EL1 = 0x34D0_D805:
    //   M=1, C=1, I=1, RES1(0x30D0_0800), DZE=1 (EL0 DC ZVA), UCT=1 (EL0 CTR_EL0), UCI=1 (EL0 cache ops)
    movz    x1, #0xd805
    movk    x1, #0x34d0, lsl #16
    msr     sctlr_el1, x1
    isb
    ret

// --- Secondary CPU PSCI `CPU_ON` entry point (entered at PA with MMU OFF, x0 = cpu_id) ---
.global _secondary_start
_secondary_start:
    mov     x19, x0
    msr     daifset, #0xf
    bl      .Ldrop_to_el1

    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    mov     x0, #3
    msr     cntkctl_el1, x0
    isb

    bl      .Lenable_mmu

    ldr     x9, =_secondary_high
    br      x9

.section .text, "ax"

// --- BSP higher-half entry (executing at 0xFFFF_8000_4008_xxxx) ---
_boot_high:
    adrp    x0, BOOT_STACK
    add     x0, x0, :lo12:BOOT_STACK
    mov     x1, #65536
    add     x0, x0, x1
    and     x0, x0, #~0xf
    mov     sp, x0

    // Install 2 KiB-aligned EL1 vector table.
    adrp    x1, __aarch64_vectors
    add     x1, x1, :lo12:__aarch64_vectors
    msr     vbar_el1, x1
    isb

    // aarch64_boot_main(dtb_pa = x19, boot_stack_top = sp)
    mov     x0, x19
    mov     x1, sp
    bl      aarch64_boot_main
1:
    wfe
    b       1b

// --- Secondary CPU higher-half entry (x19 = cpu_id) ---
_secondary_high:
    adrp    x1, PER_CPU
    add     x1, x1, :lo12:PER_CPU
    lsl     x2, x19, #6              // sizeof(PerCpuBlock) == 64
    add     x1, x1, x2
    ldr     x2, [x1, #8]             // kernel_stack_top
    and     x2, x2, #~0xf
    mov     sp, x2

    // Install Per-CPU TPIDR_EL1, user-RO TPIDRRO_EL0 (= cpu_id), and VBAR_EL1.
    msr     tpidr_el1, x1
    msr     tpidrro_el0, x19
    adrp    x3, __aarch64_vectors
    add     x3, x3, :lo12:__aarch64_vectors
    msr     vbar_el1, x3
    isb

    mov     x0, x19
    bl      aarch64_secondary_main
1:
    wfe
    b       1b
"#
);
