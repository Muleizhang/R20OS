//! R20 x86_64 architecture HAL backend for QEMU q35 (`x86_64-unknown-none`).
//!
//! Pure-Rust, zero-external-dependency implementation providing:
//! - [`boot`]: Multiboot v1 header, 32-to-64-bit higher-half paging boot, memory map/initramfs/cmdline parsing
//! - [`mm`]: 4-level `PageTableOps` (4 KiB + 2 MiB huge pages, `split_2m`, `invlpg`, LAPIC IPI TLB shootdown)
//! - [`gdt`] & [`trap`]: per-CPU GDT/TSS/IST, 256-entry IDT, exception/PF dispatch, `__ex_table` usercopy,
//!   `SYSCALL`/`SYSRET`, `switch_context`, `enter_user`, Linux x86_64 `rt_sigframe`/`rt_sigreturn`
//! - [`serial`], [`acpi`], [`smp`]: COM1 console, ACPI RSDP/RSDT/XSDT/MADT/MCFG/FADT, LAPIC/IOAPIC,
//!   TSC & LAPIC timer calibration, real-mode AP trampoline SMP bring-up, Per-CPU `GS_BASE`, ISA debug-exit & ACPI poweroff
//! - [`vdso`]: embedded x86_64 ELF64 vDSO (`clock_gettime`, `gettimeofday`, `time`, `getcpu`)
//! - [`hal`]: [`hal::X86Hal`] implementing `r20_core::hal::ArchHalOps`

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod acpi;
pub mod boot;
pub mod cpu;
pub mod gdt;
pub mod hal;
pub mod mm;
pub mod rtc;
pub mod serial;
pub mod smp;
pub mod trap;
pub mod vdso;

/// Early serial & HAL hook retained for crate compatibility.
pub fn init_early() {
    serial::init();
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use r20_core::addr::{PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE};
    use r20_core::elf::{Elf64File, EM_X86_64, ET_DYN, PT_DYNAMIC, PT_LOAD};
    use r20_core::errno::Errno;
    use r20_core::hal::{ArchKind, BootInfo, MemRegionKind, PageTableOps, TrapFrame};
    use r20_core::sched_iface::{SigAction, SignalSet};
    use r20_core::time::{Timespec, Timeval, VdsoData};

    use crate::acpi::{
        checksum_valid, parse_dsdt_s5, parse_fadt, parse_madt, parse_mcfg, AcpiInfo,
    };
    use crate::boot::{carve_out_usable, parse_multiboot_mmap};
    use crate::gdt::{encode_tss_descriptor, SEL_KCS, SEL_UCS, SEL_UDS, STAR_MSR_VALUE};
    use crate::mm::{flags_to_pte, pte_to_flags, X86PageTable};
    use crate::rtc::{bcd_to_bin, datetime_to_unix, decode_raw_cmos, RawCmosTime};
    use crate::smp;
    use crate::trap::{
        apply_rt_sigframe, build_rt_sigframe, build_rt_sigframe_with_info, IdtEntry, RtSigFrame,
        X86TrapFrame, SEGV_ACCERR, SEGV_MAPERR,
    };
    use crate::vdso::{lookup_vdso_symbol, vdso_elf_bytes, VDSO_SIZE};

    fn finalize_acpi_checksum(tbl: &mut [u8]) {
        tbl[9] = 0;
        let sum: u8 = tbl.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        tbl[9] = 0u8.wrapping_sub(sum);
        assert!(checksum_valid(tbl));
    }

    #[test]
    fn test_gdt_star_tss_and_idt_encoding() {
        // Verify IA32_STAR contract: SYSCALL CS=0x08/SS=0x10, SYSRET SS=0x23/CS=0x2B
        let syscall_cs = ((STAR_MSR_VALUE >> 32) & 0xFFFF) as u16;
        let sysret_base = ((STAR_MSR_VALUE >> 48) & 0xFFFF) as u16;
        assert_eq!(syscall_cs, SEL_KCS);
        assert_eq!((sysret_base + 8) | 3, SEL_UDS);
        assert_eq!((sysret_base + 16) | 3, SEL_UCS);

        let base = 0xFFFF_FFFF_8200_1234u64;
        let (lo, hi) = encode_tss_descriptor(base, 103);
        assert_eq!(hi, 0xFFFF_FFFF);
        assert_eq!(lo & 0xFFFF, 103);
        assert_eq!((lo >> 40) & 0xFF, 0x89);

        let gate = IdtEntry::gate(0xFFFF_FFFF_8200_5678, SEL_KCS, 1, 0, false);
        let off_lo = gate.offset_lo;
        let off_mid = gate.offset_mid;
        let off_hi = gate.offset_hi;
        let reconstructed = (off_lo as u64) | ((off_mid as u64) << 16) | ((off_hi as u64) << 32);
        assert_eq!(reconstructed, 0xFFFF_FFFF_8200_5678);
        assert_eq!(gate.ist, 1);
        assert_eq!(gate.type_attr, 0x8E);
    }

    #[test]
    fn test_page_table_4k_2m_split_and_protect() {
        // Round-trip flag conversion
        let f_user_rx = PageFlags::USER_RX | PageFlags::COW;
        let pte = flags_to_pte(f_user_rx, false);
        assert_eq!(pte_to_flags(pte, false), f_user_rx);

        let f_mmio = PageFlags::KERNEL_MMIO;
        let pte_mmio = flags_to_pte(f_mmio, false);
        assert_eq!(pte_to_flags(pte_mmio, false), f_mmio);

        // Real 4-level page table walk, map, unmap, huge 2M, split_2m, and partial protect
        let mut pt = X86PageTable::new_for_host_test().expect("alloc root");

        // 1. 4 KiB map / translate / protect / unmap
        let va4 = VirtAddr::new(0x0000_0000_0040_1000);
        let pa4 = PhysAddr::new(0x0000_0000_1234_5000);
        pt.map_4k(va4, pa4, PageFlags::USER_RW).unwrap();
        let (t_pa, t_flags) = pt.translate(VirtAddr::new(va4.as_u64() + 0x234)).unwrap();
        assert_eq!(t_pa, PhysAddr::new(pa4.as_u64() + 0x234));
        assert!(t_flags.contains(PageFlags::USER_RW));
        assert!(!t_flags.contains(PageFlags::EXEC));

        pt.protect(va4, PAGE_SIZE, PageFlags::USER_RO | PageFlags::COW)
            .unwrap();
        let (_, f2) = pt.translate(va4).unwrap();
        assert!(f2.contains(PageFlags::COW));
        assert!(!f2.contains(PageFlags::WRITE));

        assert_eq!(pt.unmap_4k(va4).unwrap(), pa4);
        assert!(pt.translate(va4).is_none());

        // 2. 2 MiB huge page map, translate, partial protect triggering split_2m, and unmap
        let va2m = VirtAddr::new(0x0000_0000_0400_0000);
        let pa2m = PhysAddr::new(0x0000_0000_2000_0000);
        pt.map_2m(va2m, pa2m, PageFlags::USER_RW).unwrap();
        let (h_pa, h_flags) = pt.translate(VirtAddr::new(va2m.as_u64() + 0x12_3456)).unwrap();
        assert_eq!(h_pa, PhysAddr::new(pa2m.as_u64() + 0x12_3456));
        assert!(h_flags.contains(PageFlags::HUGE));
        assert!(h_flags.contains(PageFlags::WRITE));

        // Partial protect on second 4 KiB page inside the 2 MiB huge page auto-splits it
        let sub_va = VirtAddr::new(va2m.as_u64() + PAGE_SIZE as u64);
        pt.protect(sub_va, PAGE_SIZE, PageFlags::USER_RO).unwrap();
        let (p0, f0) = pt.translate(va2m).unwrap();
        assert_eq!(p0, pa2m);
        assert!(!f0.contains(PageFlags::HUGE));
        assert!(f0.contains(PageFlags::WRITE));

        let (p1, f1) = pt.translate(sub_va).unwrap();
        assert_eq!(p1, PhysAddr::new(pa2m.as_u64() + PAGE_SIZE as u64));
        assert!(!f1.contains(PageFlags::WRITE));

        // Unmap 4K from split 2M works cleanly
        assert_eq!(pt.unmap_4k(sub_va).unwrap(), p1);
        assert!(pt.translate(sub_va).is_none());
        assert_eq!(pt.unmap_2m(va2m), Err(Errno::ENOENT));

        // 3. Pure 2 MiB unmap
        let va2m_b = VirtAddr::new(0x0000_0000_0600_0000);
        let pa2m_b = PhysAddr::new(0x0000_0000_2200_0000);
        pt.map_2m(va2m_b, pa2m_b, PageFlags::USER_RW).unwrap();
        assert_eq!(pt.unmap_2m(va2m_b).unwrap(), pa2m_b);
        assert!(pt.translate(va2m_b).is_none());

        // 4. Partial 4 KiB unmap inside a PROT_NONE 2 MiB huge page splits cleanly
        let va2m_c = VirtAddr::new(0x0000_0000_0800_0000);
        let pa2m_c = PhysAddr::new(0x0000_0000_2400_0000);
        pt.map_2m(va2m_c, pa2m_c, PageFlags::USER_RW).unwrap();
        pt.protect(va2m_c, HUGE_PAGE_SIZE, PageFlags::USER).unwrap(); // PROT_NONE (PRESENT cleared)
        assert!(pt.translate(va2m_c).is_none());
        let sub_c = VirtAddr::new(va2m_c.as_u64() + 2 * PAGE_SIZE as u64);
        assert_eq!(
            pt.unmap_4k(sub_c).unwrap(),
            PhysAddr::new(pa2m_c.as_u64() + 2 * PAGE_SIZE as u64)
        );
        // Restoring protection on another page inside the split PROT_NONE 2M restores its frame
        pt.protect(va2m_c, PAGE_SIZE, PageFlags::USER_RO).unwrap();
        let (restored_pa, restored_flags) = pt.translate(va2m_c).unwrap();
        assert_eq!(restored_pa, pa2m_c);
        assert!(restored_flags.contains(PageFlags::USER_RO));
        assert!(pt.translate(sub_c).is_none());
        assert_eq!(HUGE_PAGE_SIZE, 2 * 1024 * 1024);

        // 5. `map_2m` rejects live 4 KiB pages with EEXIST, then reclaims the empty L1 PT once unmapped.
        let va2m_d = VirtAddr::new(0x0000_0000_0A00_0000);
        let pa2m_d = PhysAddr::new(0x0000_0000_2600_0000);
        let sub_d = VirtAddr::new(va2m_d.as_u64() + 4 * PAGE_SIZE as u64);
        pt.map_4k(sub_d, PhysAddr::new(0x0000_0000_2600_4000), PageFlags::USER_RW)
            .unwrap();
        assert_eq!(pt.map_2m(va2m_d, pa2m_d, PageFlags::USER_RW), Err(Errno::EEXIST));
        assert_eq!(
            pt.unmap_4k(sub_d).unwrap(),
            PhysAddr::new(0x0000_0000_2600_4000)
        );
        pt.map_2m(va2m_d, pa2m_d, PageFlags::USER_RW).unwrap();
        assert_eq!(pt.translate(va2m_d).unwrap().0, pa2m_d);
        assert_eq!(pt.unmap_2m(va2m_d).unwrap(), pa2m_d);
    }

    #[test]
    fn test_acpi_madt_mcfg_fadt_s5_parsers() {
        let mut info = AcpiInfo::empty();

        // Synthetic MADT: 2 LAPICs (IDs 0 and 2), 1 IOAPIC, 1 ISO (IRQ0 -> GSI2)
        let mut madt = vec![0u8; 44 + 8 + 8 + 12 + 10];
        madt[0..4].copy_from_slice(b"APIC");
        let madt_len = madt.len() as u32;
        madt[4..8].copy_from_slice(&madt_len.to_le_bytes());
        madt[36..40].copy_from_slice(&0xFEE0_0000u32.to_le_bytes());
        // Entry 0: LAPIC 0 enabled
        madt[44] = 0;
        madt[45] = 8;
        madt[47] = 0;
        madt[48..52].copy_from_slice(&1u32.to_le_bytes());
        // Entry 1: LAPIC 2 enabled
        madt[52] = 0;
        madt[53] = 8;
        madt[55] = 2;
        madt[56..60].copy_from_slice(&1u32.to_le_bytes());
        // Entry 2: IOAPIC at 0xFEC00000
        madt[60] = 1;
        madt[61] = 12;
        madt[62] = 1;
        madt[64..68].copy_from_slice(&0xFEC0_0000u32.to_le_bytes());
        madt[68..72].copy_from_slice(&0u32.to_le_bytes());
        // Entry 3: ISO IRQ 0 -> GSI 2
        madt[72] = 2;
        madt[73] = 10;
        madt[74] = 0;
        madt[75] = 0;
        madt[76..80].copy_from_slice(&2u32.to_le_bytes());
        madt[80..82].copy_from_slice(&0u16.to_le_bytes());
        finalize_acpi_checksum(&mut madt);
        parse_madt(&madt, &mut info);

        assert_eq!(info.lapic_pa, 0xFEE0_0000);
        assert_eq!(info.lapic_ids(), &[0, 2]);
        assert_eq!(info.ioapics().len(), 1);
        assert_eq!(info.ioapics()[0].phys_addr, 0xFEC0_0000);
        assert_eq!(info.resolve_isa_irq(0), (2, false, false));
        assert_eq!(info.resolve_isa_irq(4), (4, false, false));

        // Synthetic MCFG: PCIe ECAM at 0xB000_0000 (QEMU q35 default)
        let mut mcfg = vec![0u8; 44 + 16];
        mcfg[0..4].copy_from_slice(b"MCFG");
        let mcfg_len = mcfg.len() as u32;
        mcfg[4..8].copy_from_slice(&mcfg_len.to_le_bytes());
        mcfg[44..52].copy_from_slice(&0xB000_0000u64.to_le_bytes());
        mcfg[52..54].copy_from_slice(&0u16.to_le_bytes());
        mcfg[54] = 0;
        mcfg[55] = 255;
        finalize_acpi_checksum(&mut mcfg);
        parse_mcfg(&mcfg, &mut info);
        assert_eq!(info.primary_ecam_base(), Some(PhysAddr::new(0xB000_0000)));

        // Synthetic FADT + DSDT _S5_
        let mut fadt = vec![0u8; 148];
        fadt[0..4].copy_from_slice(b"FACP");
        let fadt_len = fadt.len() as u32;
        fadt[4..8].copy_from_slice(&fadt_len.to_le_bytes());
        fadt[40..44].copy_from_slice(&0x1000_0000u32.to_le_bytes());
        fadt[64..68].copy_from_slice(&0x0604u32.to_le_bytes());
        finalize_acpi_checksum(&mut fadt);
        let dsdt_pa = parse_fadt(&fadt, &mut info);
        assert_eq!(dsdt_pa, 0x1000_0000);
        assert_eq!(info.pm1a_cnt_blk, 0x0604);

        let mut dsdt = vec![0u8; 64];
        dsdt[0..4].copy_from_slice(b"DSDT");
        // AML: NameOp(0x08) "_S5_" PackageOp(0x12) PkgLen(0x06) NumElem(0x04) BytePrefix(0x0A, 5) BytePrefix(0x0A, 5)
        dsdt[36..49].copy_from_slice(&[
            0x08, b'_', b'S', b'5', b'_', 0x12, 0x06, 0x04, 0x0A, 0x05, 0x0A, 0x05, 0x00,
        ]);
        assert_eq!(parse_dsdt_s5(&dsdt), Some((5, 5)));
    }

    #[test]
    fn test_multiboot_mmap_and_carve() {
        let mut mmap = Vec::new();
        let push_entry = |v: &mut Vec<u8>, base: u64, len: u64, kind: u32| {
            v.extend_from_slice(&20u32.to_le_bytes());
            v.extend_from_slice(&base.to_le_bytes());
            v.extend_from_slice(&len.to_le_bytes());
            v.extend_from_slice(&kind.to_le_bytes());
        };
        push_entry(&mut mmap, 0x0, 0x9F000, 1);
        push_entry(&mut mmap, 0x10_0000, 511 * 1024 * 1024, 1);
        push_entry(&mut mmap, 0x3FF0_0000, 0x10_0000, 3);

        let mut bi = BootInfo::empty(ArchKind::X86_64);
        parse_multiboot_mmap(&mmap, 0x1_0000_0000, &mut bi);
        // Carve out kernel [0x0200_0000 .. 0x0240_0000)
        carve_out_usable(
            &mut bi.mem_regions,
            &mut bi.mem_region_count,
            0x0200_0000,
            0x0240_0000,
        );

        let usable: Vec<_> = bi
            .regions()
            .iter()
            .filter(|r| r.kind == MemRegionKind::Usable)
            .collect();
        assert_eq!(usable.len(), 2);
        assert_eq!(usable[0].base, PhysAddr::new(0x0010_0000));
        assert_eq!(usable[0].end(), PhysAddr::new(0x0200_0000));
        assert_eq!(usable[1].base, PhysAddr::new(0x0240_0000));
    }

    #[test]
    fn test_trap_frame_and_rt_sigframe_roundtrip() {
        let mut frame = X86TrapFrame::new_user(0x40_1234, 0x7FFF_0000, 0x7FFF_8800);
        frame.orig_rax = 1; // SYS_write
        frame.rdi = 1;
        frame.rsi = 0x50_0000;
        frame.rdx = 12;
        frame.r10 = 4;
        frame.r8 = 5;
        frame.r9 = 6;
        frame.r15 = 0xCAFE_BABE;
        assert!(frame.is_user());
        assert_eq!(frame.syscall_nr(), 1);
        assert_eq!(frame.args(), [1, 0x50_0000, 12, 4, 5, 6]);
        frame.set_ret(12);
        assert_eq!(frame.ret(), 12);
        // Verify TrapFrame::as_any_mut downcasts back to X86TrapFrame
        let dyn_frame: &mut dyn TrapFrame = &mut frame;
        let downcast = dyn_frame
            .as_any_mut()
            .and_then(|a| a.downcast_mut::<X86TrapFrame>())
            .expect("as_any_mut downcast");
        assert_eq!(downcast.r15, 0xCAFE_BABE);

        let act = SigAction {
            handler: 0x40_9999,
            flags: 0,
            restorer: 0x40_AAAA,
            mask: SignalSet::from_sig(2),
        };
        let old_mask = SignalSet::from_sig(15);
        let rt: RtSigFrame = build_rt_sigframe(&frame, 10, &act, old_mask, 0xDEAD, 0x7FFE_F008);
        assert_eq!(rt.pretcode, 0x40_AAAA);
        assert_eq!(rt.info.si_signo, 10);
        assert_eq!(rt.uc.uc_mcontext.rip, 0x40_1234);
        assert_eq!(rt.uc.uc_mcontext.r15, 0xCAFE_BABE);

        let mut restored = X86TrapFrame::default();
        let restored_mask = apply_rt_sigframe(&mut restored, &rt);
        assert_eq!(restored_mask, old_mask);
        assert_eq!(restored.rip, 0x40_1234);
        assert_eq!(restored.rsp, 0x7FFF_0000);
        assert_eq!(restored.r15, 0xCAFE_BABE);
        assert!(restored.is_user());

        // Verify `X86TrapFrame::set_tls` is pure (never clobbers live per-CPU FS_BASE)
        smp::set_user_fs_base(0x1111_2222);
        let mut child_frame = frame;
        child_frame.set_tls(0x9999_AAAA);
        assert_eq!(child_frame.tls(), 0x9999_AAAA);
        assert_eq!(smp::get_user_fs_base(), 0x1111_2222);

        // Verify SA_SIGINFO fault metadata (SEGV_MAPERR/SEGV_ACCERR + si_addr + cr2)
        let segv_rt = build_rt_sigframe_with_info(
            &frame,
            11, // SIGSEGV
            &act,
            old_mask,
            SEGV_MAPERR,
            0x0000_0000_DEAD_BEEF,
            0,
            0,
            0x7FFE_F008,
        );
        assert_eq!(segv_rt.info.si_signo, 11);
        assert_eq!(segv_rt.info.si_code, SEGV_MAPERR);
        assert_eq!(segv_rt.info.si_addr, 0x0000_0000_DEAD_BEEF);
        assert_eq!(segv_rt.uc.uc_mcontext.cr2, 0x0000_0000_DEAD_BEEF);

        let acc_rt = build_rt_sigframe_with_info(
            &frame,
            11,
            &act,
            old_mask,
            SEGV_ACCERR,
            0x40_0000,
            0,
            0,
            0x7FFE_F008,
        );
        assert_eq!(acc_rt.info.si_code, SEGV_ACCERR);
        assert_eq!(acc_rt.info.si_addr, 0x40_0000);

        // Verify non-fault SA_SIGINFO packs si_pid + si_uid in _sifields union (+0x10/+0x14)
        let kill_rt = build_rt_sigframe_with_info(
            &frame,
            15, // SIGTERM
            &act,
            old_mask,
            0, // SI_USER
            0,
            42,
            1000,
            0x7FFE_F008,
        );
        assert_eq!(kill_rt.info.si_signo, 15);
        assert_eq!(kill_rt.info.si_code, 0);
        assert_eq!(kill_rt.info.si_pid(), 42);
        assert_eq!(kill_rt.info.si_uid(), 1000);
    }

    #[test]
    fn test_cmos_rtc_decode_and_calendar() {
        assert_eq!(bcd_to_bin(0x59), 59);
        assert_eq!(bcd_to_bin(0x20), 20);
        assert_eq!(datetime_to_unix(1970, 1, 1, 0, 0, 0), Some(0));
        assert_eq!(datetime_to_unix(2000, 2, 29, 0, 0, 0), Some(951_782_400));
        assert_eq!(datetime_to_unix(2024, 2, 29, 12, 30, 45), Some(1_709_209_845));
        assert_eq!(datetime_to_unix(2023, 2, 29, 0, 0, 0), None);
        assert_eq!(datetime_to_unix(2025, 1, 1, 0, 0, 0), Some(1_735_689_600));
        assert_eq!(datetime_to_unix(2026, 12, 19, 20, 0, 0), Some(1_797_710_400));

        // BCD 24h with century 0x20: 2026-12-19 20:00:00 UTC
        let bcd24 = RawCmosTime {
            sec: 0x00,
            min: 0x00,
            hour: 0x20,
            day: 0x19,
            month: 0x12,
            year: 0x26,
            century: 0x20,
            status_b: 0x02, // 24h, BCD
        };
        assert_eq!(decode_raw_cmos(bcd24), Some(1_797_710_400));

        // Binary 12h PM (8:00:00 PM = 20:00:00) without century register
        let bin12_pm = RawCmosTime {
            sec: 0,
            min: 0,
            hour: 0x80 | 8,
            day: 19,
            month: 12,
            year: 26,
            century: 0,
            status_b: 0x04, // 12h, binary
        };
        assert_eq!(decode_raw_cmos(bin12_pm), Some(1_797_710_400));

        // BCD 12h midnight (12:00:00 AM = 00:00:00)
        let bcd12_am = RawCmosTime {
            sec: 0x00,
            min: 0x00,
            hour: 0x12,
            day: 0x01,
            month: 0x01,
            year: 0x25,
            century: 0x20,
            status_b: 0x00, // 12h, BCD
        };
        assert_eq!(decode_raw_cmos(bcd12_am), Some(1_735_689_600));
    }

    #[test]
    fn test_vdso_elf64_and_live_execution() {
        let bytes = vdso_elf_bytes();
        assert_eq!(bytes.len(), VDSO_SIZE);

        let elf = Elf64File::parse(bytes).expect("vDSO must be valid ELF64");
        assert_eq!(elf.header().e_type, ET_DYN);
        assert_eq!(elf.header().e_machine, EM_X86_64);
        assert!(elf.is_pie());

        let phdrs: Vec<_> = elf.phdrs().collect();
        assert_eq!(phdrs.len(), 2);
        assert_eq!(phdrs[0].p_type, PT_LOAD);
        assert_eq!(phdrs[1].p_type, PT_DYNAMIC);

        let off_cgt = lookup_vdso_symbol("__vdso_clock_gettime").expect("clock_gettime");
        assert_eq!(lookup_vdso_symbol("clock_gettime"), Some(off_cgt));
        let off_gtod = lookup_vdso_symbol("__vdso_gettimeofday").expect("gettimeofday");
        assert_eq!(lookup_vdso_symbol("gettimeofday"), Some(off_gtod));
        let off_getcpu = lookup_vdso_symbol("__vdso_getcpu").expect("getcpu");
        assert_eq!(lookup_vdso_symbol("getcpu"), Some(off_getcpu));
        let off_time = lookup_vdso_symbol("__vdso_time").expect("time");
        assert_eq!(lookup_vdso_symbol("time"), Some(off_time));
        assert_eq!(lookup_vdso_symbol("nonexistent_sym"), None);

        // On an x86_64 Linux host, mmap a 2-page [vvar | vdso] region and ACTUALLY EXECUTE
        // the emitted vDSO machine code against a live VdsoData page!
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        unsafe {
            extern "C" {
                fn mmap(
                    addr: *mut u8,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    off: i64,
                ) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            const PROT_RWX: i32 = 1 | 2 | 4;
            const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
            let mem = mmap(core::ptr::null_mut(), 2 * PAGE_SIZE, PROT_RWX, MAP_PRIVATE_ANON, -1, 0);
            assert!(!mem.is_null() && mem as isize != -1);

            let vvar_ptr = mem as *mut VdsoData;
            let vdso_ptr = mem.add(PAGE_SIZE);
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), vdso_ptr, VDSO_SIZE);

            // Seed VdsoData with current host rdtsc at a known 1 GHz scale
            let lo: u32;
            let hi: u32;
            core::arch::asm!("lfence; rdtsc", out("eax") lo, out("edx") hi);
            let now_tsc = ((hi as u64) << 32) | (lo as u64);

            let mut vd = VdsoData::new(1_000_000_000);
            vd.mono_sec = 100;
            vd.mono_nsec = 250_000_000;
            vd.real_sec = 1_700_000_000;
            vd.real_nsec = 500_000_000;
            vd.cycle_last = now_tsc.saturating_sub(50_000_000);
            core::ptr::write(vvar_ptr, vd);

            let fn_cgt: extern "C" fn(i32, *mut Timespec) -> i64 =
                core::mem::transmute(vdso_ptr.add(off_cgt));
            let fn_gtod: extern "C" fn(*mut Timeval, *mut [i32; 2]) -> i64 =
                core::mem::transmute(vdso_ptr.add(off_gtod));
            let fn_time: extern "C" fn(*mut i64) -> i64 =
                core::mem::transmute(vdso_ptr.add(off_time));
            let fn_getcpu: extern "C" fn(*mut u32, *mut u32, *mut u8) -> i64 =
                core::mem::transmute(vdso_ptr.add(off_getcpu));

            // 1. CLOCK_MONOTONIC
            let mut ts = Timespec::ZERO;
            assert_eq!(fn_cgt(1, &mut ts), 0);
            assert!(ts.tv_sec >= 100);
            assert!(ts.tv_nsec >= 0 && ts.tv_nsec < 1_000_000_000);

            // 2. CLOCK_REALTIME
            let mut rts = Timespec::ZERO;
            assert_eq!(fn_cgt(0, &mut rts), 0);
            assert!(rts.tv_sec >= 1_700_000_000);
            assert!(rts.tv_nsec >= 0 && rts.tv_nsec < 1_000_000_000);

            // 3. NULL pointer -> -EFAULT (-14)
            assert_eq!(fn_cgt(1, core::ptr::null_mut()), -14);

            // 4. gettimeofday
            let mut tv = Timeval::ZERO;
            let mut tz = [99i32, 99i32];
            assert_eq!(fn_gtod(&mut tv, &mut tz), 0);
            assert!(tv.tv_sec >= 1_700_000_000);
            assert!(tv.tv_usec >= 0 && tv.tv_usec < 1_000_000);
            assert_eq!(tz, [0, 0]);

            // 5. time()
            let mut tloc = 0i64;
            let tret = fn_time(&mut tloc);
            assert_eq!(tret, tloc);
            assert!(tret >= 1_700_000_000);

            // 6. getcpu()
            let mut cpu = u32::MAX;
            let mut node = u32::MAX;
            assert_eq!(fn_getcpu(&mut cpu, &mut node, core::ptr::null_mut()), 0);
            assert!(cpu < 4096);

            // 7. Backward SMP TSC skew (cycle_last > now) clamps delta to 0 cleanly
            let mut vd_skew = VdsoData::new(1_000_000_000);
            vd_skew.mono_sec = 42;
            vd_skew.mono_nsec = 123_456_789;
            vd_skew.cycle_last = now_tsc.saturating_add(10_000_000_000);
            core::ptr::write(vvar_ptr, vd_skew);
            let mut ts_skew = Timespec::ZERO;
            assert_eq!(fn_cgt(1, &mut ts_skew), 0);
            assert_eq!(ts_skew.tv_sec, 42);
            assert_eq!(ts_skew.tv_nsec, 123_456_789);

            assert_eq!(munmap(mem, 2 * PAGE_SIZE), 0);
        }
    }
}
