//! Multiboot v1 early boot path for QEMU q35 (`x86_64-unknown-none`).
//!
//! Sequence:
//! 1. Multiboot v1 header (`.multiboot`) with AOUT_KLUDGE load/BSS/entry addresses.
//! 2. 32-bit `_start` (`.text.entry`): zero `.bss`, build 2 MiB boot page tables covering
//!    identity `0..1 GiB`, HHDM `0xFFFF800000000000..+4 GiB`, and top-2GiB kernel
//!    `0xFFFFFFFF80000000..+1 GiB`, enable PAE/PGE/LME/NXE/PG, far jump to 64-bit long mode.
//! 3. 64-bit `r20_rust_boot_entry`: COM1 console, GDT/TSS/IDT/SYSCALL/Per-CPU GS_BASE,
//!    Multiboot v1 memory map / cmdline / module 0 (`initramfs`) parsing, ACPI RSDP/MADT/MCFG/FADT,
//!    LAPIC/IOAPIC/TSC/timer calibration, `KernelServices::register_hal`, SMP AP bring-up,
//!    and handoff to `r20_kernel_main(&BootInfo)`.

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use core::slice;

use r20_core::addr::{align_down_u64, align_up_u64, PhysAddr, PAGE_SIZE};
use r20_core::hal::{BootInfo, MemRegion, MemRegionKind, MAX_MEM_REGIONS};
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use r20_core::hal::ArchKind;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use r20_core::services::KernelServices;

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use crate::acpi;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use crate::cpu::{
    cpuid, phys_to_hhdm, read_cr0, read_cr4, write_cr0, write_cr4, CR0_EM, CR0_MP, CR0_NE,
    CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_SMEP, HHDM_BASE,
};
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use crate::{gdt, hal, serial, smp, trap};

/// Multiboot v1 bootloader magic left in EAX by QEMU / GRUB.
pub const MULTIBOOT_BOOTLOADER_MAGIC: u32 = 0x2BAD_B002;

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const MB_FLAG_MEM: u32 = 1 << 0;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const MB_FLAG_CMDLINE: u32 = 1 << 2;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const MB_FLAG_MODS: u32 = 1 << 3;
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const MB_FLAG_MMAP: u32 = 1 << 6;

const LOW_MEM_RESERVE_END: u64 = 0x0010_0000; // Reserve first 1 MiB (BIOS/EBDA/AP trampoline)
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const HHDM_BOOT_LIMIT: u64 = 0x4_0000_0000; // 16 GiB mapped directly in boot page tables (covers -m 8G..14G Q35 high RAM)

/// Raw Multiboot v1 information structure header passed via physical pointer in EBX.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct MultibootInfo {
    pub flags: u32,
    pub mem_lower: u32,
    pub mem_upper: u32,
    pub boot_device: u32,
    pub cmdline: u32,
    pub mods_count: u32,
    pub mods_addr: u32,
    pub syms: [u32; 4],
    pub mmap_length: u32,
    pub mmap_addr: u32,
}

/// Raw Multiboot v1 module descriptor.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct MultibootModule {
    pub mod_start: u32,
    pub mod_end: u32,
    pub string: u32,
    pub reserved: u32,
}

/// Raw Multiboot v1 E820 memory map entry (`next = ptr + size + 4`).
#[repr(C, packed)]
#[derive(Copy, Clone, Debug)]
pub struct MultibootMmapEntry {
    pub size: u32,
    pub addr: u64,
    pub len: u64,
    pub kind: u32,
}

/// Carve an excluded `[ex_start, ex_end)` range out of all `Usable` regions in `regions[..count]`.
pub fn carve_out_usable(
    regions: &mut [MemRegion; MAX_MEM_REGIONS],
    count: &mut usize,
    ex_start: u64,
    ex_end: u64,
) {
    if ex_end <= ex_start {
        return;
    }
    let mut i = 0usize;
    while i < *count {
        let r = regions[i];
        if r.kind != MemRegionKind::Usable {
            i += 1;
            continue;
        }
        let r_start = r.base.as_u64();
        let r_end = r.end().as_u64();
        if ex_end <= r_start || ex_start >= r_end {
            i += 1;
            continue;
        }

        // Overlap exists: compute optional left and right usable remainders.
        let left = if ex_start > r_start {
            Some((r_start, ex_start - r_start))
        } else {
            None
        };
        let right = if ex_end < r_end {
            Some((ex_end, r_end - ex_end))
        } else {
            None
        };

        match (left, right) {
            (None, None) => {
                // Entire usable region covered -> remove by shifting left.
                for j in i..(*count - 1) {
                    regions[j] = regions[j + 1];
                }
                *count -= 1;
                // Keep `i` at same index to re-inspect shifted entry.
            }
            (Some((b, l)), None) | (None, Some((b, l))) => {
                regions[i] = MemRegion::new(PhysAddr::new(b), l, MemRegionKind::Usable);
                i += 1;
            }
            (Some((lb, ll)), Some((rb, rl))) => {
                regions[i] = MemRegion::new(PhysAddr::new(lb), ll, MemRegionKind::Usable);
                if *count < MAX_MEM_REGIONS {
                    regions[*count] = MemRegion::new(PhysAddr::new(rb), rl, MemRegionKind::Usable);
                    *count += 1;
                }
                i += 1;
            }
        }
    }
}

/// Parse a raw Multiboot v1 mmap byte buffer into `BootInfo`, clamping usable ranges to
/// `[LOW_MEM_RESERVE_END, max_mapped_pa)` and reserving low memory.
pub fn parse_multiboot_mmap(mmap_bytes: &[u8], max_mapped_pa: u64, out: &mut BootInfo) {
    out.add_region(PhysAddr::ZERO, LOW_MEM_RESERVE_END, MemRegionKind::Reserved);

    let mut off = 0usize;
    while off + 4 <= mmap_bytes.len() {
        let entry_size = u32::from_le_bytes([
            mmap_bytes[off],
            mmap_bytes[off + 1],
            mmap_bytes[off + 2],
            mmap_bytes[off + 3],
        ]) as usize;
        let total = 4usize.saturating_add(entry_size);
        if entry_size < 20 || off + total > mmap_bytes.len() {
            break;
        }
        let base = u64::from_le_bytes([
            mmap_bytes[off + 4],
            mmap_bytes[off + 5],
            mmap_bytes[off + 6],
            mmap_bytes[off + 7],
            mmap_bytes[off + 8],
            mmap_bytes[off + 9],
            mmap_bytes[off + 10],
            mmap_bytes[off + 11],
        ]);
        let len = u64::from_le_bytes([
            mmap_bytes[off + 12],
            mmap_bytes[off + 13],
            mmap_bytes[off + 14],
            mmap_bytes[off + 15],
            mmap_bytes[off + 16],
            mmap_bytes[off + 17],
            mmap_bytes[off + 18],
            mmap_bytes[off + 19],
        ]);
        let kind_raw = u32::from_le_bytes([
            mmap_bytes[off + 20],
            mmap_bytes[off + 21],
            mmap_bytes[off + 22],
            mmap_bytes[off + 23],
        ]);

        if len > 0 {
            match kind_raw {
                1 => {
                    // Usable RAM: page-align inward and stay within HHDM-mapped physical range.
                    let raw_end = base.saturating_add(len).min(max_mapped_pa);
                    let start = align_up_u64(base.max(LOW_MEM_RESERVE_END), PAGE_SIZE as u64);
                    let end = align_down_u64(raw_end, PAGE_SIZE as u64);
                    if end > start {
                        out.add_region(PhysAddr::new(start), end - start, MemRegionKind::Usable);
                    }
                }
                3 | 4 => {
                    out.add_region(PhysAddr::new(base), len, MemRegionKind::Acpi);
                }
                _ => {
                    if base >= LOW_MEM_RESERVE_END {
                        out.add_region(PhysAddr::new(base), len, MemRegionKind::Reserved);
                    }
                }
            }
        }

        off += total;
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
core::arch::global_asm!(
    r#"
    .set MB_MAGIC,    0x1BADB002
    .set MB_FLAGS,    0x00010003   /* PAGE_ALIGN | MEMORY_INFO | AOUT_KLUDGE */
    .set MB_CHECKSUM, -(MB_MAGIC + MB_FLAGS)
    /* LOAD_DELTA = 0xFFFFFFFF80000000 = -0x80000000 (mod 2^64), so PA = VMA + 0x80000000 */
    .set PA_ADDEND,   0x80000000

    .section .multiboot, "a"
    .align 4
r20_multiboot_header:
    .long MB_MAGIC
    .long MB_FLAGS
    .long MB_CHECKSUM
    .long _kernel_pa_start
    .long _kernel_pa_start
    .long _kernel_load_end
    .long _kernel_pa_end
    .long _start_pa

    .section .text.entry, "ax"
    .code32
    .globl _start
_start:
    cli
    cld

    /* Preserve Multiboot magic (EAX) and info physical pointer (EBX) across BSS clear */
    movl %eax, %esi
    movl %ebx, %ebp

    /* Zero .bss [_bss_start_pa .. _bss_end_pa) */
    movl $_bss_start_pa, %edi
    movl $_bss_end_pa, %ecx
    subl %edi, %ecx
    xorl %eax, %eax
    rep stosb

    /* Save Multiboot handoff values into .data (guaranteed non-empty PT_LOAD) */
    movl %esi, (r20_boot_mb_magic + PA_ADDEND)
    movl %ebp, (r20_boot_mb_info + PA_ADDEND)

    /* Initialize temporary 32-bit boot stack inside .bss.stack */
    movl $(r20_boot_stack_top + PA_ADDEND), %esp

    /* Build initial 4-level 2 MiB page tables (already zeroed by BSS clear):
     *   PML4[0]   -> PDPT_id   -> PD_id[0..511]     (identity 0..1 GiB)
     *   PML4[256] -> PDPT_hhdm -> PD_hhdm[0..2047]  (HHDM 0xFFFF800000000000..+4 GiB)
     *   PML4[511] -> PDPT_k    -> PD_k[0..511]      (kernel 0xFFFFFFFF80000000..+1 GiB)
     */
    movl $(r20_boot_pml4 + PA_ADDEND), %edi

    /* PML4[0] = PDPT_id | P | RW */
    movl $(r20_boot_pdpt_id + PA_ADDEND + 0x003), %eax
    movl %eax, 0(%edi)

    /* PML4[256] (offset 2048) = PDPT_hhdm | P | RW */
    movl $(r20_boot_pdpt_hhdm + PA_ADDEND + 0x003), %eax
    movl %eax, 2048(%edi)

    /* PML4[511] (offset 4088) = PDPT_k | P | RW */
    movl $(r20_boot_pdpt_k + PA_ADDEND + 0x003), %eax
    movl %eax, 4088(%edi)

    /* PDPT_id[0] = PD_id | P | RW */
    movl $(r20_boot_pdpt_id + PA_ADDEND), %edi
    movl $(r20_boot_pd_id + PA_ADDEND + 0x003), %eax
    movl %eax, 0(%edi)

    /* PD_id[0..511]: 0..1 GiB identity (2 MiB pages, P|RW|PS = 0x83) */
    movl $(r20_boot_pd_id + PA_ADDEND), %edi
    movl $0x00000083, %eax
    movl $512, %ecx
1:
    movl %eax, 0(%edi)
    movl $0, 4(%edi)
    addl $8, %edi
    addl $0x200000, %eax
    decl %ecx
    jnz 1b

    /* PDPT_hhdm[0..15] -> 16 contiguous PD pages covering 0..16 GiB */
    movl $(r20_boot_pdpt_hhdm + PA_ADDEND), %edi
    movl $(r20_boot_pd_hhdm + PA_ADDEND + 0x003), %eax
    movl $16, %ecx
2:
    movl %eax, 0(%edi)
    movl $0, 4(%edi)
    addl $4096, %eax
    addl $8, %edi
    decl %ecx
    jnz 2b

    /* PD_hhdm[0..8191]: 0..2.75 GiB WB (0x183), 2.75..4 GiB UC/MMIO (0x19B), 4..16 GiB WB (0x183) */
    movl $(r20_boot_pd_hhdm + PA_ADDEND), %edi
    xorl %eax, %eax
    xorl %ebx, %ebx
    movl $8192, %ecx
3:
    movl %eax, %edx
    testl %ebx, %ebx
    jnz 4f
    cmpl $0xB0000000, %eax
    jb 4f
    orl  $0x19B, %edx          /* P | RW | PWT | PCD | PS | G (UC MMIO: ECAM/IOAPIC/LAPIC) */
    jmp 5f
4:
    orl  $0x183, %edx          /* P | RW | PS | G (WB RAM) */
5:
    movl %edx, 0(%edi)
    movl %ebx, 4(%edi)
    addl $8, %edi
    addl $0x200000, %eax
    adcl $0, %ebx
    decl %ecx
    jnz 3b

    /* PDPT_k[510] (offset 4080) = PD_k | P | RW (maps 0xFFFFFFFF80000000..0xFFFFFFFFBFFFFFFF) */
    movl $(r20_boot_pdpt_k + PA_ADDEND), %edi
    movl $(r20_boot_pd_k + PA_ADDEND + 0x003), %eax
    movl %eax, 4080(%edi)

    /* PD_k[0..511]: physical 0..1 GiB mapped at 0xFFFFFFFF80000000 (2 MiB, P|RW|PS|G = 0x183) */
    movl $(r20_boot_pd_k + PA_ADDEND), %edi
    movl $0x00000183, %eax
    movl $512, %ecx
6:
    movl %eax, 0(%edi)
    movl $0, 4(%edi)
    addl $8, %edi
    addl $0x200000, %eax
    decl %ecx
    jnz 6b

    /* Enable CR4.PSE (bit 4) | CR4.PAE (bit 5) | CR4.PGE (bit 7) */
    movl %cr4, %eax
    orl  $0xB0, %eax
    movl %eax, %cr4

    /* Load PML4 physical address into CR3 */
    movl $(r20_boot_pml4 + PA_ADDEND), %eax
    movl %eax, %cr3

    /* Enable EFER.SCE (bit 0) | EFER.LME (bit 8) | EFER.NXE (bit 11) */
    movl $0xC0000080, %ecx
    rdmsr
    orl  $0x901, %eax
    wrmsr

    /* Load minimal 64-bit bootstrap GDT */
    lgdtl (r20_boot_gdt_desc + PA_ADDEND)

    /* Enable CR0.PE | CR0.MP | CR0.WP | CR0.PG */
    movl %cr0, %eax
    orl  $0x80010003, %eax
    movl %eax, %cr0

    /* Far jump into 64-bit compatibility-exit code segment (CS = 0x08) */
    ljmpl $0x08, $(r20_start64_low + PA_ADDEND)

    .align 8
r20_boot_gdt:
    .quad 0x0000000000000000   /* 0x00: null */
    .quad 0x00AF9A000000FFFF   /* 0x08: 64-bit kernel code */
    .quad 0x00CF92000000FFFF   /* 0x10: 64-bit kernel data */
r20_boot_gdt_desc:
    .word (r20_boot_gdt_desc - r20_boot_gdt - 1)
    .long (r20_boot_gdt + PA_ADDEND)

    .code64
r20_start64_low:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    xorw %ax, %ax
    movw %ax, %fs
    movw %ax, %gs

    /* Jump from identity-mapped PA into top-2GiB linked VMA */
    movabsq $r20_start64_high, %rax
    jmp *%rax

r20_start64_high:
    movabsq $r20_boot_stack_top, %rsp
    andq $-16, %rsp
    xorq %rbp, %rbp

    movl r20_boot_mb_magic(%rip), %edi
    movl r20_boot_mb_info(%rip), %esi
    movl $(r20_boot_pml4 + PA_ADDEND), %edx
    call r20_rust_boot_entry

7:
    cli
    hlt
    jmp 7b

    /* Non-zero initialized .data guarantees the :data PT_LOAD segment is always emitted */
    .section .data, "aw"
    .align 8
r20_boot_mb_magic:
    .long 0xDEADBEEF
r20_boot_mb_info:
    .long 0xDEADBEEF

    /* 64 KiB BSP boot stack placed first in .bss via KEEP(*(.bss.stack)) */
    .section .bss.stack, "aw", @nobits
    .align 4096
    .globl r20_boot_stack_bottom
r20_boot_stack_bottom:
    .space 65536
    .globl r20_boot_stack_top
r20_boot_stack_top:

    /* Static 4 KiB-aligned early boot page tables in .bss (88 KiB total) */
    .section .bss, "aw", @nobits
    .align 4096
r20_boot_pml4:
    .space 4096
r20_boot_pdpt_id:
    .space 4096
r20_boot_pd_id:
    .space 4096
r20_boot_pdpt_hhdm:
    .space 4096
r20_boot_pd_hhdm:
    .space 65536               /* 16 PDs = 16 GiB HHDM */
r20_boot_pdpt_k:
    .space 4096
r20_boot_pd_k:
    .space 4096
    .previous
    "#,
    options(att_syntax)
);

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
extern "C" {
    static _kernel_pa_start: u8;
    static _kernel_pa_end: u8;
    static r20_boot_stack_top: u8;
    fn r20_kernel_main(boot_info: &BootInfo) -> !;
}

/// Enable baseline x86_64 CPU extensions (FPU/SSE state for user mode, SMEP when available).
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub(crate) fn enable_cpu_features() {
    let mut cr0 = read_cr0();
    cr0 &= !CR0_EM;
    cr0 |= CR0_MP | CR0_NE;
    unsafe {
        write_cr0(cr0);
    }

    let mut cr4 = read_cr4();
    let f1 = cpuid(1, 0);
    if (f1.edx & (1 << 24)) != 0 {
        cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT;
    }
    let max_leaf = cpuid(0, 0).eax;
    if max_leaf >= 7 {
        let f7 = cpuid(7, 0);
        if (f7.ebx & (1 << 7)) != 0 {
            cr4 |= CR4_SMEP;
        }
    }
    unsafe {
        write_cr4(cr4);
    }
}

/// Parse Multiboot v1 info structure into `BootInfo`.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
unsafe fn populate_from_multiboot(mb_magic: u32, mb_info_pa: u32, boot_info: &mut BootInfo) {
    if mb_magic != MULTIBOOT_BOOTLOADER_MAGIC || mb_info_pa == 0 {
        // Fallback minimal RAM layout if not booted via Multiboot v1.
        boot_info.add_region(PhysAddr::ZERO, LOW_MEM_RESERVE_END, MemRegionKind::Reserved);
        boot_info.add_region(
            PhysAddr::new(LOW_MEM_RESERVE_END),
            511 * 1024 * 1024,
            MemRegionKind::Usable,
        );
        return;
    }

    let mb = &*(phys_to_hhdm(mb_info_pa as u64) as *const MultibootInfo);

    // 1. Kernel command line
    if (mb.flags & MB_FLAG_CMDLINE) != 0 && mb.cmdline != 0 {
        let ptr = phys_to_hhdm(mb.cmdline as u64) as *const u8;
        let mut len = 0usize;
        while len < r20_core::hal::MAX_CMDLINE_LEN {
            if *ptr.add(len) == 0 {
                break;
            }
            len += 1;
        }
        let bytes = slice::from_raw_parts(ptr, len);
        if let Ok(s) = core::str::from_utf8(bytes) {
            boot_info.set_cmdline(s);
        }
    }

    // 2. Module 0 -> initramfs
    if (mb.flags & MB_FLAG_MODS) != 0 && mb.mods_count >= 1 && mb.mods_addr != 0 {
        let mod0 = &*(phys_to_hhdm(mb.mods_addr as u64) as *const MultibootModule);
        if mod0.mod_end > mod0.mod_start {
            boot_info.initramfs_pa = PhysAddr::new(mod0.mod_start as u64);
            boot_info.initramfs_len = (mod0.mod_end - mod0.mod_start) as u64;
        }
    }

    // 3. E820 Memory Map
    if (mb.flags & MB_FLAG_MMAP) != 0 && mb.mmap_length > 0 && mb.mmap_addr != 0 {
        let mmap_slice = slice::from_raw_parts(
            phys_to_hhdm(mb.mmap_addr as u64) as *const u8,
            mb.mmap_length as usize,
        );
        parse_multiboot_mmap(mmap_slice, HHDM_BOOT_LIMIT, boot_info);
    } else if (mb.flags & MB_FLAG_MEM) != 0 && mb.mem_upper > 0 {
        boot_info.add_region(PhysAddr::ZERO, LOW_MEM_RESERVE_END, MemRegionKind::Reserved);
        let upper_bytes = (mb.mem_upper as u64)
            .saturating_mul(1024)
            .min(HHDM_BOOT_LIMIT - LOW_MEM_RESERVE_END);
        boot_info.add_region(
            PhysAddr::new(LOW_MEM_RESERVE_END),
            align_down_u64(upper_bytes, PAGE_SIZE as u64),
            MemRegionKind::Usable,
        );
    }
}

/// 64-bit Rust entry point invoked from higher-half assembly (`r20_start64_high`).
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
#[no_mangle]
extern "C" fn r20_rust_boot_entry(mb_magic: u32, mb_info_pa: u32, boot_pml4_pa: u64) -> ! {
    // 1. Early serial console immediately available for diagnostics.
    serial::init();
    smp::set_boot_pml4_pa(boot_pml4_pa);

    let bsp_stack_top = core::ptr::addr_of!(r20_boot_stack_top) as u64;

    // 2. BSP GDT/TSS/IST, Per-CPU GS_BASE, 256-entry IDT, SYSCALL/SYSRET MSRs, CPU features.
    unsafe {
        gdt::init_for_cpu(0, bsp_stack_top);
        smp::init_per_cpu(0, 0, bsp_stack_top);
        trap::init_idt();
        trap::init_syscall_msrs();
    }
    enable_cpu_features();

    // 3. Populate BootInfo from linker symbols and Multiboot v1 handoff.
    let mut boot_info = BootInfo::empty(ArchKind::X86_64);
    boot_info.boot_cpu_id = 0;
    boot_info.hhdm_offset = HHDM_BASE;
    boot_info.kernel_pa_start = PhysAddr::new(core::ptr::addr_of!(_kernel_pa_start) as u64);
    boot_info.kernel_pa_end = PhysAddr::new(core::ptr::addr_of!(_kernel_pa_end) as u64);

    unsafe {
        populate_from_multiboot(mb_magic, mb_info_pa, &mut boot_info);
    }

    // Carve kernel image and initramfs out of usable memory regions and record them explicitly.
    let k_start = align_down_u64(boot_info.kernel_pa_start.as_u64(), PAGE_SIZE as u64);
    let k_end = align_up_u64(boot_info.kernel_pa_end.as_u64(), PAGE_SIZE as u64);
    carve_out_usable(
        &mut boot_info.mem_regions,
        &mut boot_info.mem_region_count,
        k_start,
        k_end,
    );
    if k_end > k_start {
        boot_info.add_region(PhysAddr::new(k_start), k_end - k_start, MemRegionKind::Kernel);
    }

    if boot_info.has_initramfs() {
        let ir_start = align_down_u64(boot_info.initramfs_pa.as_u64(), PAGE_SIZE as u64);
        let ir_end = align_up_u64(
            boot_info.initramfs_pa.as_u64().saturating_add(boot_info.initramfs_len),
            PAGE_SIZE as u64,
        );
        carve_out_usable(
            &mut boot_info.mem_regions,
            &mut boot_info.mem_region_count,
            ir_start,
            ir_end,
        );
        boot_info.add_region(
            PhysAddr::new(ir_start),
            ir_end - ir_start,
            MemRegionKind::Initramfs,
        );
    }

    // 4. Scan ACPI tables (RSDP/RSDT/XSDT/MADT/MCFG/FADT).
    let acpi_info = acpi::init();
    boot_info.acpi_rsdp_pa = PhysAddr::new(acpi_info.rsdp_pa);

    // 5. Disable legacy 8259 PIC, bring up BSP LAPIC & IOAPIC, calibrate TSC + LAPIC timer.
    smp::disable_legacy_pic();
    smp::lapic_init_cpu();
    unsafe {
        smp::init_per_cpu(0, smp::lapic_id(), bsp_stack_top);
    }
    smp::ioapic_init();
    smp::ioapic_route_isa_irq(serial::COM1_IRQ, smp::VECTOR_COM1, true);
    smp::calibrate_timers();

    // 6. Register ArchHalOps and exact VdsoPage physical address BEFORE starting APs.
    // Re-capture `cycle_last` right after `register_hal` (which rebuilds `VdsoData` from `REAL_EPOCH_SEC`).
    KernelServices::set_vdso_page_pa(crate::vdso::vdso_vvar_pa());
    KernelServices::register_hal(hal::hal_instance());
    let boot_tsc = crate::cpu::rdtsc();
    KernelServices::update_vdso(|v| {
        v.cycle_last = boot_tsc;
    });

    // 7. Bring up all Application Processors discovered in ACPI MADT via INIT/SIPI.
    let online_cpus = smp::bring_up_aps();
    boot_info.cpu_count = online_cpus as u32;

    // Arm BSP's periodic LAPIC scheduler tick (will fire once IRQs are enabled).
    smp::set_timer_ns(smp::DEFAULT_TICK_NS);

    // 8. Transfer control to architecture-independent R20 kernel main.
    unsafe { r20_kernel_main(&boot_info) }
}
