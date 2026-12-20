//! LoongArch64 early boot entry (`_start`), DA->PG + DMW0/DMW1 transition,
//! PWCL/PWCH/PGDL/PGDH/TLBRENTRY/EENTRY initialization, and QEMU `virt`
//! `$a1` cmdline (`r20.initrd=addr,size`) + EFI System Table + FDT parsing.

#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
use r20_core::addr::{align_up_u64, VirtAddr, PAGE_SIZE};
use r20_core::addr::PhysAddr;
#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
use r20_core::fdt::{Fdt, FDT_MAGIC};
#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
use r20_core::hal::{ArchKind, BootInfo, MemRegion, MemRegionKind, MAX_CMDLINE_LEN};
use r20_core::hal::MAX_MEM_REGIONS;
#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
use r20_core::sync::MAX_CPUS;

#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
use crate::csr::{self, dmw_to_phys, phys_to_cached, HHDM_OFFSET};
use crate::csr::DMW_PA_MASK;

/// Per-CPU early boot stack size (64 KiB).
pub const BOOT_STACK_SIZE: usize = 64 * 1024;
/// Number of statically allocated boot stacks in `.bss.stack`.
pub const BOOT_STACK_CPUS: usize = 16;

/// QEMU LoongArch64 `virt` default FDT physical address (`0x100000`).
pub const QEMU_VIRT_FDT_PA: u64 = 0x0010_0000;
/// QEMU LoongArch64 `virt` low-RAM reserved region covering `boot_info` (1 MiB) + `fdt` (1 MiB).
pub const QEMU_VIRT_LOW_RESERVED_END: u64 = 0x0020_0000;
/// Fallback QEMU `virt` high RAM window if neither FDT nor firmware reports memory nodes.
pub const QEMU_VIRT_FALLBACK_RAM_BASE: u64 = 0x8000_0000;
pub const QEMU_VIRT_FALLBACK_RAM_SIZE: u64 = 256 * 1024 * 1024;

// ---------------------------------------------------------------------------
// 4-level Page Walk Control register encodings (48-bit VA, 4 KiB base pages)
//   PT:   base = 12, width = 9  (512 entries, 4 KiB pages)
//   Dir1: base = 21, width = 9  (PMD, 2 MiB huge pages via H bit!)
//   Dir2: base = 30, width = 9  (PUD, 1 GiB)
//   Dir3: base = 39, width = 9  (PGD, 512 GiB)
//   PTEWidth = 0 (8-byte PTEs)
// ---------------------------------------------------------------------------

pub const PWCL_4LEVEL: u64 =
    12 | (9 << 5) | (21 << 10) | (9 << 15) | (30 << 20) | (9 << 25);
pub const PWCH_4LEVEL: u64 = 39 | (9 << 6);

const _: () = assert!(PWCL_4LEVEL == 0x13E4_D52C);
const _: () = assert!(PWCH_4LEVEL == 0x0267);

// ---------------------------------------------------------------------------
// EFI System Table & Configuration Table GUIDs (UEFI little-endian layout)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
const EFI_SYSTEM_TABLE_SIGNATURE: u64 = 0x5453_5953_2049_4249; // "IBI SYST"

/// `b1b621d5-f19c-41a5-830b-d9152c69aae0` (`DEVICE_TREE_GUID`)
pub const EFI_DEVICE_TREE_GUID: [u8; 16] = [
    0xd5, 0x21, 0xb6, 0xb1, 0x9c, 0xf1, 0xa5, 0x41, 0x83, 0x0b, 0xd9, 0x15, 0x2c, 0x69, 0xaa, 0xe0,
];

/// `5568e427-68fc-4f3d-ac74-ca555231cc68` (`LINUX_EFI_INITRD_MEDIA_GUID`)
pub const LINUX_EFI_INITRD_MEDIA_GUID: [u8; 16] = [
    0x27, 0xe4, 0x68, 0x55, 0xfc, 0x68, 0x3d, 0x4f, 0xac, 0x74, 0xca, 0x55, 0x52, 0x31, 0xcc, 0x68,
];

/// `8868e871-e4f1-11d3-bc22-0080c73c8881` (`ACPI_20_TABLE_GUID`)
pub const EFI_ACPI_20_TABLE_GUID: [u8; 16] = [
    0x71, 0xe8, 0x68, 0x88, 0xf1, 0xe4, 0xd3, 0x11, 0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81,
];

/// Extracted firmware pointers from an EFI System Table (if present in `$a2`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct EfiTables {
    pub dtb_pa: u64,
    pub acpi_rsdp_pa: u64,
    pub initrd_pa: u64,
    pub initrd_len: u64,
}

#[repr(C)]
struct EfiSystemTableHeader {
    signature: u64,
    revision: u32,
    header_size: u32,
    crc32: u32,
    reserved: u32,
}

#[repr(C)]
struct EfiSystemTable {
    hdr: EfiSystemTableHeader, // +0x00 (24B)
    fw_vendor: u64,            // +0x18
    fw_revision: u32,          // +0x20
    _pad0: u32,                // +0x24
    con_in_handle: u64,        // +0x28
    con_in: u64,               // +0x30
    con_out_handle: u64,       // +0x38
    con_out: u64,              // +0x40
    stderr_handle: u64,        // +0x48
    stderr: u64,               // +0x50
    runtime_services: u64,     // +0x58
    boot_services: u64,        // +0x60
    number_of_table_entries: u64, // +0x68
    configuration_table: u64,  // +0x70
}

#[repr(C)]
struct EfiConfigTableEntry {
    vendor_guid: [u8; 16],
    vendor_table: u64,
}

#[allow(dead_code)]
#[repr(C)]
struct LinuxEfiInitrd {
    base: u64,
    size: u64,
}

const _: () = assert!(core::mem::offset_of!(EfiSystemTable, number_of_table_entries) == 0x68);
const _: () = assert!(core::mem::offset_of!(EfiSystemTable, configuration_table) == 0x70);
const _: () = assert!(core::mem::size_of::<EfiConfigTableEntry>() == 24);

/// Parse an EFI configuration table slice (pure function, testable on host).
pub fn parse_efi_config_entries(entries: &[u8], count: usize) -> EfiTables {
    let mut out = EfiTables::default();
    let capped = count.min(64);
    for i in 0..capped {
        let off = i * 24;
        if off + 24 > entries.len() {
            break;
        }
        let guid = &entries[off..off + 16];
        let table_pa = u64::from_le_bytes([
            entries[off + 16],
            entries[off + 17],
            entries[off + 18],
            entries[off + 19],
            entries[off + 20],
            entries[off + 21],
            entries[off + 22],
            entries[off + 23],
        ]) & DMW_PA_MASK;

        if guid == EFI_DEVICE_TREE_GUID && table_pa != 0 {
            out.dtb_pa = table_pa;
        } else if guid == EFI_ACPI_20_TABLE_GUID && table_pa != 0 {
            out.acpi_rsdp_pa = table_pa;
        } else if guid == LINUX_EFI_INITRD_MEDIA_GUID && table_pa != 0 {
            // Store the descriptor pointer temporarily in initrd_pa; caller dereferences it.
            out.initrd_pa = table_pa;
        }
    }
    out
}

/// Parse an unsigned integer accepting optional `0x` / `0X` hexadecimal prefix or decimal.
pub fn parse_u64_auto(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if !s.is_empty() {
        s.parse::<u64>().ok()
    } else {
        None
    }
}

/// Parse `r20.initrd=<addr>,<size>` from a kernel command line string.
pub fn parse_cmdline_initrd(cmdline: &str) -> Option<(PhysAddr, u64)> {
    for token in cmdline.split_ascii_whitespace() {
        if let Some(val) = token.strip_prefix("r20.initrd=") {
            let mut parts = val.split(',');
            let addr_str = parts.next()?;
            let size_str = parts.next()?;
            let addr = parse_u64_auto(addr_str)?;
            let size = parse_u64_auto(size_str)?;
            if addr != 0 && size > 0 {
                return Some((PhysAddr::new(addr & DMW_PA_MASK), size));
            }
        }
    }
    None
}

/// Parse `r20.epoch=<unix_sec>` from a kernel command line string (decimal or `0x` hex).
pub fn parse_cmdline_epoch(cmdline: &str) -> Option<i64> {
    for token in cmdline.split_ascii_whitespace() {
        if let Some(val) = token.strip_prefix("r20.epoch=") {
            if let Some(sec) = parse_u64_auto(val) {
                if sec > 0 && sec <= i64::MAX as u64 {
                    return Some(sec as i64);
                }
            }
        }
    }
    None
}

/// Choose the boot wall-clock Unix epoch in seconds:
/// 1. Explicit `r20.epoch=<sec>` cmdline override if provided (`> 0`),
/// 2. Hardware LS7A RTC epoch if plausible (`>= MIN_VALID_EPOCH_SEC`),
/// 3. Fallback [`crate::irq::DEFAULT_FALLBACK_EPOCH_SEC`] (`1_760_000_000`, never 1970).
pub const fn select_boot_epoch(cmdline_epoch: Option<i64>, rtc_epoch: Option<i64>) -> i64 {
    if let Some(ep) = cmdline_epoch {
        if ep > 0 {
            return ep;
        }
    }
    if let Some(ep) = rtc_epoch {
        if ep >= crate::irq::MIN_VALID_EPOCH_SEC {
            return ep;
        }
    }
    crate::irq::DEFAULT_FALLBACK_EPOCH_SEC
}

/// Subtract an excluded physical range `[ex_start, ex_end)` from a list of usable ranges.
pub fn carve_out_range(
    ranges: &mut [(u64, u64); MAX_MEM_REGIONS],
    count: &mut usize,
    ex_start: u64,
    ex_end: u64,
) {
    if ex_end <= ex_start {
        return;
    }
    let mut i = 0;
    while i < *count {
        let (r_start, r_end) = ranges[i];
        if ex_end <= r_start || ex_start >= r_end {
            i += 1;
            continue;
        }
        if ex_start <= r_start && ex_end >= r_end {
            // Entire range consumed: swap-remove.
            *count -= 1;
            ranges[i] = ranges[*count];
        } else if ex_start <= r_start {
            ranges[i] = (ex_end, r_end);
            i += 1;
        } else if ex_end >= r_end {
            ranges[i] = (r_start, ex_start);
            i += 1;
        } else {
            // Split into two pieces: [r_start, ex_start) and [ex_end, r_end).
            ranges[i] = (r_start, ex_start);
            if *count < MAX_MEM_REGIONS {
                ranges[*count] = (ex_end, r_end);
                *count += 1;
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware boot assembly & bare-metal entry (`loongarch64-unknown-none`)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
mod entry {
    use core::arch::global_asm;
    use core::ptr::read_volatile;

    use r20_core::services::KernelServices;

    use super::*;

    extern "C" {
        static __text_start: u8;
        static _end: u8;
        fn r20_kernel_main(boot_info: &BootInfo) -> !;
        fn r20_secondary_cpu_main(cpu_id: usize) -> !;
    }

    /// Static boot PGD (4 KiB aligned, zeroed on BSP boot).
    #[repr(C, align(4096))]
    pub struct BootPageDir(pub [u64; 512]);

    #[no_mangle]
    pub static mut BOOT_PGD: BootPageDir = BootPageDir([0; 512]);

    /// Static early boot stacks (64 KiB x 16 CPUs = 1 MiB) placed in `.bss.stack`.
    #[repr(C, align(4096))]
    pub struct BootStacks(pub [u8; BOOT_STACK_SIZE * BOOT_STACK_CPUS]);

    #[no_mangle]
    #[link_section = ".bss.stack"]
    pub static mut BOOT_STACKS: BootStacks = BootStacks([0; BOOT_STACK_SIZE * BOOT_STACK_CPUS]);

    global_asm!(
        r#"
        .section .text.entry, "ax"
        .globl _start
        .globl _secondary_start
        .p2align 2
    _start:
    _secondary_start:
        // Entered in DA mode, PLV0, at physical address 0x8000_0000.
        // Preserve firmware boot arguments across DA -> PG transition:
        //   $s0 = $a0 (efi_boot flag)
        //   $s1 = $a1 (cmdline physical address, e.g. 0x0 on QEMU virt)
        //   $s2 = $a2 (EFI System Table or FDT physical address, e.g. 0x200 on QEMU virt)
        move        $s0, $a0
        move        $s1, $a1
        move        $s2, $a2

        // Configure Direct Mapping Windows:
        //   DMW0 (0x180) = 0x8000_0000_0000_0001 (VSEG 8, PLV0, SUC uncached MMIO)
        //   DMW1 (0x181) = 0x9000_0000_0000_0011 (VSEG 9, PLV0, CC cached direct RAM)
        //   DMW2 (0x182) = 0x0000_0000_0000_0011 (temporary identity window for PG jump)
        //   DMW3 (0x183) = 0
        li.d        $t0, 0x8000000000000001
        csrwr       $t0, 0x180
        li.d        $t0, 0x9000000000000011
        csrwr       $t0, 0x181
        li.d        $t0, 0x0000000000000011
        csrwr       $t0, 0x182
        csrwr       $zero, 0x183

        // Reset PRMD and enable FPU + 128-bit LSX (EUEN = FPE | SXE = 3).
        csrwr       $zero, 0x1
        li.d        $t0, 3
        csrwr       $t0, 0x2

        // Configure 4-level Page Walk Controller (48-bit VA, 4 KiB base / 2 MiB huge):
        //   PWCL = 12 | (9<<5) | (21<<10) | (9<<15) | (30<<20) | (9<<25) = 0x13E4_D52C
        //   PWCH = 39 | (9<<6) = 0x267
        li.d        $t0, 0x13e4d52c
        csrwr       $t0, 0x1c
        li.d        $t0, 0x267
        csrwr       $t0, 0x1d

        // Configure STLBPS = 12 (4 KiB), TLBREHI.PS = 12, ASID = 0.
        // Note: `csrwr` exchanges the GPR with the CSR, so reload `$t0` before each write.
        li.d        $t0, 12
        csrwr       $t0, 0x1e
        li.d        $t0, 12
        csrwr       $t0, 0x8e
        csrwr       $zero, 0x18

        // Set PGDL (0x19) and PGDH (0x1A) to physical address of BOOT_PGD.
        la.pcrel    $t0, BOOT_PGD
        li.d        $t1, 0x0fffffffffffffff
        and         $t0, $t0, $t1
        move        $t2, $t0
        csrwr       $t0, 0x19
        csrwr       $t2, 0x1a

        // Install TLBRENTRY (0x88, physical address, 4 KiB aligned).
        la.pcrel    $t0, tlb_refill_entry_la64
        and         $t0, $t0, $t1
        csrwr       $t0, 0x88

        // Install EENTRY (0x0C, virtual VSEG 9 address, 4 KiB aligned).
        la.pcrel    $t0, trap_entry_la64
        li.d        $t2, 0x9000000000000000
        or          $t0, $t0, $t2
        csrwr       $t0, 0xc

        invtlb      0, $zero, $zero

        // Switch from DA mode to PG mode: CRMD = PG(0x10) | DATF=CC(0x20) | DATM=CC(0x80) = 0xB0.
        li.d        $t0, 0xb0
        csrwr       $t0, 0x0

        // Jump into cached higher-half VSEG 9 (DMW1).
        la.pcrel    $t0, .Lvirt_entry
        or          $t0, $t0, $t2
        jirl        $zero, $t0, 0

    .Lvirt_entry:
        // Drop temporary identity DMW2 so VSEG 0 belongs exclusively to user PGDL.
        csrwr       $zero, 0x182
        invtlb      0, $zero, $zero

        // Branch secondary CPUs out before BSP zeroes .bss.
        csrrd       $t3, 0x20
        andi        $t3, $t3, 0x1ff
        bnez        $t3, .Lsecondary_cpu

        // Zero [_bss_start, _bss_end) on BSP (includes .bss.stack and BOOT_PGD).
        la.pcrel    $t0, _bss_start
        la.pcrel    $t1, _bss_end
    .Lbss_loop:
        bgeu        $t0, $t1, .Lbss_done
        st.d        $zero, $t0, 0
        addi.d      $t0, $t0, 8
        b           .Lbss_loop
    .Lbss_done:
        dbar        0

        // Set BSP stack pointer to top of slot 0 (BOOT_STACKS + 64 KiB).
        la.pcrel    $sp, BOOT_STACKS
        li.d        $t0, 65536
        add.d       $sp, $sp, $t0

        // Call Rust early boot: loongarch64_boot_main(efi_boot, cmdline_pa, fw_table_pa, bsp_sp)
        move        $a0, $s0
        move        $a1, $s1
        move        $a2, $s2
        move        $a3, $sp
        bl          loongarch64_boot_main

    .Lboot_halt:
        idle        0
        b           .Lboot_halt

    .Lsecondary_cpu:
        dbar        0
        // Cap CPU index against MAX_CPUS (64).
        li.d        $t0, 64
        bgeu        $t3, $t0, .Lboot_halt

        // Check if caller provided an explicit stack in SECONDARY_STACK_TOP[cpu_id].
        la.pcrel    $t1, loongarch64_secondary_stack_ptr
        slli.d      $t2, $t3, 3
        add.d       $t1, $t1, $t2
        ld.d        $sp, $t1, 0
        bnez        $sp, .Lsecondary_have_sp

        // Fall back to static boot stack slot if cpu_id < 16.
        li.d        $t0, 16
        bgeu        $t3, $t0, .Lboot_halt
        la.pcrel    $sp, BOOT_STACKS
        addi.d      $t1, $t3, 1
        slli.d      $t1, $t1, 16
        add.d       $sp, $sp, $t1

    .Lsecondary_have_sp:
        move        $a0, $t3
        move        $a1, $sp
        bl          loongarch64_secondary_boot
        b           .Lboot_halt
        "#
    );

    /// Return the physical address of `_secondary_start` for IOCSR mailbox SMP bring-up.
    pub fn secondary_trampoline_pa() -> u64 {
        extern "C" {
            fn _secondary_start();
        }
        dmw_to_phys(_secondary_start as *const () as usize as u64)
    }

    /// Return the physical address of the initial empty boot PGD.
    pub fn boot_pgd_pa() -> PhysAddr {
        let va = core::ptr::addr_of!(BOOT_PGD) as u64;
        PhysAddr::new(dmw_to_phys(va))
    }

    /// Read a NUL-terminated printable ASCII kernel command line from `cmdline_pa`.
    unsafe fn read_cmdline_from_pa(cmdline_pa: u64, buf: &mut [u8; MAX_CMDLINE_LEN]) -> usize {
        let base = phys_to_cached(cmdline_pa) as *const u8;
        let mut len = 0usize;
        while len < MAX_CMDLINE_LEN {
            let b = read_volatile(base.add(len));
            if b == 0 {
                break;
            }
            if !(0x20..=0x7E).contains(&b) && b != b'\t' {
                return 0;
            }
            buf[len] = b;
            len += 1;
        }
        len
    }

    /// Inspect `$a2` for an EFI System Table (`"IBI SYST"`) or direct FDT (`0xD00DFEED`).
    unsafe fn probe_firmware_table(fw_table_pa: u64) -> EfiTables {
        let mut out = EfiTables::default();
        let pa = fw_table_pa & DMW_PA_MASK;
        if pa == 0 {
            return out;
        }

        let ptr = phys_to_cached(pa) as *const u8;
        // Check if `$a2` points directly to a Flattened Device Tree.
        let magic_be = u32::from_be_bytes([
            read_volatile(ptr),
            read_volatile(ptr.add(1)),
            read_volatile(ptr.add(2)),
            read_volatile(ptr.add(3)),
        ]);
        if magic_be == FDT_MAGIC {
            out.dtb_pa = pa;
            return out;
        }

        // Check for UEFI System Table signature ("IBI SYST").
        let st = &*(ptr as *const EfiSystemTable);
        if read_volatile(&st.hdr.signature) != EFI_SYSTEM_TABLE_SIGNATURE {
            return out;
        }

        let count = read_volatile(&st.number_of_table_entries) as usize;
        let cfg_pa = read_volatile(&st.configuration_table) & DMW_PA_MASK;
        if count == 0 || cfg_pa == 0 {
            return out;
        }

        let capped = count.min(64);
        let cfg_ptr = phys_to_cached(cfg_pa) as *const u8;
        let slice = core::slice::from_raw_parts(cfg_ptr, capped * 24);
        out = parse_efi_config_entries(slice, capped);

        // Dereference `struct linux_efi_initrd { u64 base; u64 size; }` if present.
        if out.initrd_pa != 0 {
            let desc_ptr = phys_to_cached(out.initrd_pa) as *const LinuxEfiInitrd;
            let base = read_volatile(&(*desc_ptr).base) & DMW_PA_MASK;
            let size = read_volatile(&(*desc_ptr).size);
            if base != 0 && size > 0 {
                out.initrd_pa = base;
                out.initrd_len = size;
            } else {
                out.initrd_pa = 0;
                out.initrd_len = 0;
            }
        }
        out
    }

    /// Rust primary CPU (BSP) early initialization, `BootInfo` population, and handoff to `r20_kernel_main`.
    #[no_mangle]
    pub extern "C" fn loongarch64_boot_main(
        _efi_boot: u64,
        cmdline_pa: u64,
        fw_table_pa: u64,
        bsp_sp: u64,
    ) -> ! {
        // 1. Initialize Per-CPU (`CSR_SAVE0`/`CSR_TID`), UART16550 console, timer, and IRQ controllers.
        crate::smp::init_percpu(0, bsp_sp);
        crate::irq::uart_init();
        crate::irq::init_timer();
        crate::irq::init_cpu_irqs();
        crate::irq::init_eiointc_and_pic();
        crate::smp::init_local_ipi();

        // 2. Register HAL vtable immediately so early `kinfo!`/`kprintln!` output works.
        KernelServices::register_hal(&crate::HAL);
        crate::vdso::init_vdso(crate::irq::ticks(), crate::irq::ticks_per_sec());

        // 3. Construct BootInfo.
        let mut boot_info = BootInfo::empty(ArchKind::Loongarch64);
        boot_info.boot_cpu_id = 0;
        boot_info.hhdm_offset = HHDM_OFFSET;

        let kernel_pa_start = dmw_to_phys(core::ptr::addr_of!(__text_start) as u64);
        let kernel_pa_end = align_up_u64(
            dmw_to_phys(core::ptr::addr_of!(_end) as u64),
            PAGE_SIZE as u64,
        );
        boot_info.kernel_pa_start = PhysAddr::new(kernel_pa_start);
        boot_info.kernel_pa_end = PhysAddr::new(kernel_pa_end);

        // 4. Parse `$a1` cmdline (note: PA 0x0 is valid on QEMU LoongArch64 virt!).
        let mut cmd_buf = [0u8; MAX_CMDLINE_LEN];
        let cmd_len = unsafe { read_cmdline_from_pa(cmdline_pa, &mut cmd_buf) };
        if cmd_len > 0 {
            if let Ok(s) = core::str::from_utf8(&cmd_buf[..cmd_len]) {
                boot_info.set_cmdline(s);
                if let Some((initrd_pa, initrd_len)) = parse_cmdline_initrd(s) {
                    boot_info.initramfs_pa = initrd_pa;
                    boot_info.initramfs_len = initrd_len;
                }
            }
        }

        // 5. Probe `$a2` (EFI System Table or direct FDT), with QEMU virt FDT fallback at 0x100000.
        let efi = unsafe { probe_firmware_table(fw_table_pa) };
        if efi.acpi_rsdp_pa != 0 {
            boot_info.acpi_rsdp_pa = PhysAddr::new(efi.acpi_rsdp_pa);
        }
        if !boot_info.has_initramfs() && efi.initrd_pa != 0 && efi.initrd_len > 0 {
            boot_info.initramfs_pa = PhysAddr::new(efi.initrd_pa);
            boot_info.initramfs_len = efi.initrd_len;
        }

        let mut dtb_pa = efi.dtb_pa;
        if dtb_pa == 0 {
            let probe = phys_to_cached(QEMU_VIRT_FDT_PA) as *const u8;
            let magic = unsafe {
                u32::from_be_bytes([
                    read_volatile(probe),
                    read_volatile(probe.add(1)),
                    read_volatile(probe.add(2)),
                    read_volatile(probe.add(3)),
                ])
            };
            if magic == FDT_MAGIC {
                dtb_pa = QEMU_VIRT_FDT_PA;
            }
        }

        // 6. Parse FDT memory map, CPU topology, LS7A RTC address, and fallback bootargs/initrd.
        let mut usable_ranges = [(0u64, 0u64); MAX_MEM_REGIONS];
        let mut usable_count = 0usize;
        let mut dtb_size = 0u64;
        let mut rtc_pa = crate::irq::LS7A_RTC_PA;

        if dtb_pa != 0 {
            boot_info.dtb_pa = PhysAddr::new(dtb_pa);
            let dtb_ptr = phys_to_cached(dtb_pa) as *const u8;
            if let Ok(fdt) = unsafe { Fdt::from_ptr(dtb_ptr) } {
                dtb_size = align_up_u64(fdt.totalsize() as u64, PAGE_SIZE as u64);

                let cpus = fdt.cpu_count();
                if cpus > 0 {
                    let clamped = cpus.min(MAX_CPUS);
                    boot_info.cpu_count = clamped as u32;
                    crate::smp::set_cpu_count(clamped);
                }

                // Discover LS7A RTC base physical address from FDT (`compatible = "loongson,ls7a-rtc"`).
                let mut rtc_nodes = [None; 2];
                if fdt.find_compatible("loongson,ls7a-rtc", &mut rtc_nodes) > 0 {
                    if let Some(rtc_node) = rtc_nodes[0] {
                        let (ac, sc) = fdt.root_cells();
                        if let Some((base, _len)) = rtc_node.reg(ac, sc).next() {
                            if base != 0 {
                                rtc_pa = base;
                            }
                        }
                    }
                }

                if boot_info.cmdline_len == 0 {
                    if let Some(args) = fdt.chosen_bootargs() {
                        boot_info.set_cmdline(args);
                        if !boot_info.has_initramfs() {
                            if let Some((pa, len)) = parse_cmdline_initrd(args) {
                                boot_info.initramfs_pa = pa;
                                boot_info.initramfs_len = len;
                            }
                        }
                    }
                }

                if !boot_info.has_initramfs() {
                    if let Some((pa, len)) = fdt.chosen_initrd() {
                        boot_info.initramfs_pa = pa;
                        boot_info.initramfs_len = len;
                    }
                }

                let mut fdt_regions = [MemRegion::default(); MAX_MEM_REGIONS];
                let n = fdt.memory_regions(&mut fdt_regions);
                for reg in &fdt_regions[..n] {
                    if reg.len > 0 && usable_count < MAX_MEM_REGIONS {
                        usable_ranges[usable_count] = (reg.base.as_u64(), reg.end().as_u64());
                        usable_count += 1;
                    }
                }
            }
        }

        if usable_count == 0 {
            usable_ranges[0] = (
                QEMU_VIRT_FALLBACK_RAM_BASE,
                QEMU_VIRT_FALLBACK_RAM_BASE + QEMU_VIRT_FALLBACK_RAM_SIZE,
            );
            usable_count = 1;
        }

        // Carve out reserved low boot_info/FDT area, kernel image, and initramfs from usable RAM.
        carve_out_range(&mut usable_ranges, &mut usable_count, 0, QEMU_VIRT_LOW_RESERVED_END);
        carve_out_range(&mut usable_ranges, &mut usable_count, kernel_pa_start, kernel_pa_end);
        if boot_info.has_initramfs() {
            let initrd_start = boot_info.initramfs_pa.as_u64() & !(PAGE_SIZE as u64 - 1);
            let initrd_end = align_up_u64(
                boot_info.initramfs_pa.as_u64().saturating_add(boot_info.initramfs_len),
                PAGE_SIZE as u64,
            );
            carve_out_range(&mut usable_ranges, &mut usable_count, initrd_start, initrd_end);
        }
        if dtb_pa != 0 && dtb_size > 0 {
            carve_out_range(
                &mut usable_ranges,
                &mut usable_count,
                dtb_pa & !(PAGE_SIZE as u64 - 1),
                dtb_pa.saturating_add(dtb_size),
            );
        }

        // Publish carved Usable regions + explicit Kernel/Initramfs/Dtb/Reserved regions.
        for &(start, end) in &usable_ranges[..usable_count] {
            let aligned_start = align_up_u64(start, PAGE_SIZE as u64);
            let aligned_end = end & !(PAGE_SIZE as u64 - 1);
            if aligned_end > aligned_start {
                boot_info.add_region(
                    PhysAddr::new(aligned_start),
                    aligned_end - aligned_start,
                    MemRegionKind::Usable,
                );
            }
        }
        boot_info.add_region(
            PhysAddr::new(kernel_pa_start),
            kernel_pa_end.saturating_sub(kernel_pa_start),
            MemRegionKind::Kernel,
        );
        if boot_info.has_initramfs() {
            boot_info.add_region(
                boot_info.initramfs_pa,
                boot_info.initramfs_len,
                MemRegionKind::Initramfs,
            );
        }
        if dtb_pa != 0 && dtb_size > 0 {
            boot_info.add_region(PhysAddr::new(dtb_pa), dtb_size, MemRegionKind::Dtb);
        }

        // 6b. Seed real wall-clock epoch (cmdline `r20.epoch=` -> LS7A RTC -> plausible fallback)
        //     into both `KernelServices::real_epoch_sec` and `VdsoData.real_sec` (for CLOCK_REALTIME/TLS).
        let cmdline_epoch = parse_cmdline_epoch(boot_info.cmdline_str());
        let rtc_epoch = crate::irq::read_ls7a_rtc_epoch(rtc_pa);
        let boot_epoch = select_boot_epoch(cmdline_epoch, rtc_epoch);
        KernelServices::set_real_epoch_sec(boot_epoch as u64);
        crate::vdso::set_realtime(
            r20_core::time::Timespec::new(boot_epoch, 0),
            crate::irq::ticks(),
        );

        // 7. Bring up secondary CPUs (APs) via IOCSR mailbox 0x1048 + boot IPI.
        let ap_limit = (boot_info.cpu_count as usize).min(BOOT_STACK_CPUS);
        let freq = crate::irq::ticks_per_sec();
        let wait_ticks = (freq / 5).max(1); // 200 ms bounded wait per AP
        for ap in 1..ap_limit {
            if crate::smp::start_cpu(ap, PhysAddr::ZERO, VirtAddr::ZERO).is_ok() {
                let start = crate::irq::ticks();
                let bit = 1u64 << ap;
                while (crate::smp::online_cpu_mask() & bit) == 0 {
                    if crate::irq::ticks().wrapping_sub(start) > wait_ticks {
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
        }

        // 8. Arm periodic scheduler/vDSO timer tick on BSP and hand off to `r20_kernel_main`.
        crate::irq::set_timer_ns(crate::irq::DEFAULT_TICK_NS);
        csr::irq_enable();
        unsafe { r20_kernel_main(&boot_info) }
    }

    /// Rust secondary CPU (AP) early initialization after IOCSR mailbox bring-up.
    #[no_mangle]
    pub extern "C" fn loongarch64_secondary_boot(cpu_id: usize, default_sp: u64) -> ! {
        let custom_sp = crate::smp::secondary_stack_top(cpu_id);
        let ksp = if custom_sp != 0 { custom_sp } else { default_sp };

        crate::smp::init_percpu(cpu_id, ksp);
        crate::irq::init_timer();
        crate::irq::init_cpu_irqs();
        crate::smp::init_local_ipi();
        crate::irq::set_timer_ns(crate::irq::DEFAULT_TICK_NS);
        csr::irq_enable();

        unsafe { r20_secondary_cpu_main(cpu_id) }
    }
}

#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
pub use entry::{boot_pgd_pa, secondary_trampoline_pa};

#[cfg(not(all(target_arch = "loongarch64", target_os = "none")))]
pub fn secondary_trampoline_pa() -> u64 {
    0
}

#[cfg(not(all(target_arch = "loongarch64", target_os = "none")))]
pub fn boot_pgd_pa() -> PhysAddr {
    PhysAddr::ZERO
}
