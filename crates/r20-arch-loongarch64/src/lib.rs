//! R20 LoongArch64 architecture HAL backend for QEMU `virt`.
//!
//! Zero external crate dependencies (`core`, `alloc`, and `r20-core` only).
//! Provides:
//! - [`boot`]: DA->PG + `DMW0`/`DMW1` early boot trampoline, `PWCL`/`PWCH`/`PGDL`/`PGDH`,
//!   `TLBRENTRY`/`EENTRY`, `$a1` cmdline (`r20.initrd=`) & EFI/FDT parsing into `BootInfo`.
//! - [`mm`]: 4-level (48-bit VA) [`mm::LoongArchPageTable`] (`PageTableOps`) with 4 KiB
//!   and 2 MiB huge-leaf PTEs, fast assembly `TLBRENTRY` refill, and `invtlb` shootdowns.
//! - [`trap`]: `EENTRY` trap entry, `SYSCALL 0` dispatch, page-fault dispatch, `.ex_table`
//!   safe usercopy, `switch_context`, `enter_user` (`ERTN`), and Linux signal frames.
//! - [`irq`] & [`smp`]: UART16550 (`0x1FE0_01E0`), EIOINTC (IOCSR `0x1400`) + PCH-PIC
//!   (`0x1000_0000`), Stable Counter (`rdtime.d`) + CSR timer, IOCSR mailbox `0x1048` SMP
//!   bring-up, Per-CPU `CSR_SAVE0`/`CSR_TID`, and GED poweroff (`0x100E_001C` <- `0x34`).
//! - [`vdso`]: Embedded 4 KiB LoongArch64 ELF64 vDSO (`__vdso_clock_gettime`,
//!   `__vdso_gettimeofday`, `__vdso_getcpu`, `__vdso_rt_sigreturn`) over `VdsoData`.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod boot;
pub mod csr;
pub mod irq;
pub mod mm;
pub mod smp;
pub mod trap;
pub mod vdso;

use alloc::boxed::Box;

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::SysResult;
use r20_core::hal::{ArchHalOps, ArchKind, PageTableOps};
use r20_core::services::KernelServices;

/// Concrete LoongArch64 [`ArchHalOps`] implementation registered with [`KernelServices`].
pub struct LoongArchHal;

/// Global singleton HAL instance for LoongArch64.
pub static HAL: LoongArchHal = LoongArchHal;

impl ArchHalOps for LoongArchHal {
    #[inline]
    fn arch(&self) -> ArchKind {
        ArchKind::Loongarch64
    }

    #[inline]
    fn console_putc(&self, ch: u8) {
        irq::uart_putc(ch);
    }

    #[inline]
    fn console_write(&self, bytes: &[u8]) {
        irq::uart_write(bytes);
    }

    #[inline]
    fn console_getc(&self) -> Option<u8> {
        irq::uart_getc()
    }

    #[inline]
    fn cpu_id(&self) -> usize {
        smp::cpu_id()
    }

    #[inline]
    fn cpu_count(&self) -> usize {
        smp::cpu_count()
    }

    #[inline]
    fn irq_save_disable(&self) -> usize {
        csr::irq_save_disable()
    }

    #[inline]
    fn irq_restore(&self, flags: usize) {
        csr::irq_restore(flags);
    }

    #[inline]
    fn irq_enable(&self) {
        csr::irq_enable();
    }

    #[inline]
    fn ticks(&self) -> u64 {
        irq::ticks()
    }

    #[inline]
    fn ticks_per_sec(&self) -> u64 {
        irq::ticks_per_sec()
    }

    #[inline]
    fn set_timer_ns(&self, delta_ns: u64) {
        irq::set_timer_ns(delta_ns);
    }

    #[inline]
    fn send_ipi(&self, target_cpu: usize, vector: u32) {
        smp::send_ipi(target_cpu, vector);
    }

    #[inline]
    fn remote_tlb_flush(&self, cpu_mask: u64, va: VirtAddr, len: usize) {
        smp::remote_tlb_flush(cpu_mask, va, len);
    }

    #[inline]
    fn start_cpu(&self, cpu_id: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()> {
        smp::start_cpu(cpu_id, entry_pa, stack_top)
    }

    #[inline]
    fn poweroff(&self) -> ! {
        irq::poweroff()
    }

    #[inline]
    fn halt(&self) {
        csr::idle();
    }

    #[inline]
    fn hhdm_offset(&self) -> u64 {
        csr::HHDM_OFFSET
    }

    #[inline]
    fn usercopy_from(&self, dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize> {
        trap::usercopy_from(dst, user_src)
    }

    #[inline]
    fn usercopy_to(&self, user_dst: VirtAddr, src: &[u8]) -> SysResult<usize> {
        trap::usercopy_to(user_dst, src)
    }

    fn new_user_page_table(&self) -> SysResult<Box<dyn PageTableOps>> {
        let pt = mm::LoongArchPageTable::new()?;
        Ok(Box::new(pt))
    }

    fn set_user_tls(&self, tls: usize) {
        // On LoongArch64 user TLS lives in GPR `$tp` (`regs[2]`), restored on trap return;
        // cache in a dedicated PerCpu slot without touching `current_task`/`CSR_SAVE1`.
        smp::set_user_tls(tls as u64);
    }

    #[inline]
    fn activate_page_table_root(&self, root_pa: PhysAddr) -> bool {
        let new_pgdl = root_pa.as_u64() & !0xFFFu64;
        if new_pgdl != 0 && new_pgdl != csr::read_pgdl() {
            csr::write_pgdl(new_pgdl);
            csr::invtlb_all_nonglobal();
            csr::dbar_full();
        }
        true
    }

    #[inline]
    fn flush_local_tlb_all(&self) {
        csr::invtlb_all_nonglobal();
        csr::dbar_full();
    }

    #[inline]
    fn poll_tlb_shootdown(&self) {
        smp::service_local_tlb_shootdown();
    }
}

/// Early initialization entry point (safe to call idempotently if HAL not yet registered).
pub fn init_early() {
    irq::uart_init();
    irq::init_timer();
    irq::init_cpu_irqs();
    irq::init_eiointc_and_pic();
    smp::init_local_ipi();
    let _ = KernelServices::register_hal(&HAL);
    vdso::init_vdso(irq::ticks(), irq::ticks_per_sec());
}

#[cfg(test)]
mod tests {
    use alloc::alloc::{alloc_zeroed, dealloc, Layout};
    use core::sync::atomic::{AtomicUsize, Ordering};

    use r20_core::addr::{PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE};
    use r20_core::elf::{Elf64File, EM_LOONGARCH, ET_DYN, PT_DYNAMIC, PT_LOAD};
    use r20_core::errno::{Errno, SysResult};
    use r20_core::hal::{PageTableOps, TrapFrame, MAX_MEM_REGIONS};
    use r20_core::mm_iface::{FrameAllocatorOps, FrameOrder, FrameRef, FrameStats};
    use r20_core::sched_iface::{sig, SignalSet};

    use crate::boot::{
        carve_out_range, parse_cmdline_initrd, parse_efi_config_entries, EFI_ACPI_20_TABLE_GUID,
        EFI_DEVICE_TREE_GUID, LINUX_EFI_INITRD_MEDIA_GUID, PWCH_4LEVEL, PWCL_4LEVEL,
    };
    use crate::irq::pci_intx_irq;
    use crate::mm::{
        decode_pte_2m, decode_pte_4k, encode_pte_2m, encode_pte_4k, LoongArchPageTable, PTE_D,
        PTE_HGLOBAL, PTE_HUGE, PTE_NR, PTE_NX, PTE_PLV3, PTE_V, USER_VA_END,
    };
    use crate::trap::{
        decode_page_fault, find_ex_table_fixup, is_valid_user_range, ExTableEntry,
        LoongArchTrapFrame, RtSigFrame, LSX_CTX_MAGIC,
    };
    use crate::vdso::{
        elf_hash, vdso_elf_bytes, VDSO_CLOCK_GETTIME_OFF, VDSO_GETCPU_OFF, VDSO_GETTIMEOFDAY_OFF,
        VDSO_RT_SIGRETURN_OFF, VDSO_SIZE,
    };

    // Host test frame allocator backed by aligned heap allocations with leak counter.
    static HOST_ALLOC_LIVE: AtomicUsize = AtomicUsize::new(0);

    fn host_clone(_pa: PhysAddr, _order: FrameOrder) {
        HOST_ALLOC_LIVE.fetch_add(1, Ordering::SeqCst);
    }

    fn host_drop(pa: PhysAddr, order: FrameOrder) {
        HOST_ALLOC_LIVE.fetch_sub(1, Ordering::SeqCst);
        let size = order.size_bytes();
        let layout = Layout::from_size_align(size, size).unwrap();
        unsafe { dealloc(pa.as_u64() as *mut u8, layout) };
    }

    struct HostFrameAlloc;
    static HOST_FA: HostFrameAlloc = HostFrameAlloc;

    impl FrameAllocatorOps for HostFrameAlloc {
        fn alloc_4k(&self) -> SysResult<FrameRef> {
            self.alloc_4k_zeroed()
        }
        fn alloc_4k_zeroed(&self) -> SysResult<FrameRef> {
            let layout = Layout::from_size_align(PAGE_SIZE, PAGE_SIZE).unwrap();
            let ptr = unsafe { alloc_zeroed(layout) };
            if ptr.is_null() {
                return Err(Errno::ENOMEM);
            }
            HOST_ALLOC_LIVE.fetch_add(1, Ordering::SeqCst);
            Ok(FrameRef::new(
                PhysAddr::new(ptr as u64),
                FrameOrder::Page4K,
                host_clone,
                host_drop,
            ))
        }
        fn alloc_2m(&self) -> SysResult<FrameRef> {
            Err(Errno::ENOMEM)
        }
        fn alloc_2m_zeroed(&self) -> SysResult<FrameRef> {
            Err(Errno::ENOMEM)
        }
        fn alloc_contiguous(&self, _pages: usize) -> SysResult<PhysAddr> {
            Err(Errno::ENOMEM)
        }
        fn free_contiguous(&self, _pa: PhysAddr, _pages: usize) {}
        fn inc_ref(&self, _pa: PhysAddr) {}
        fn dec_ref(&self, _pa: PhysAddr) -> usize {
            0
        }
        fn ref_count(&self, _pa: PhysAddr) -> usize {
            1
        }
        fn stats(&self) -> FrameStats {
            FrameStats::default()
        }
    }

    #[test]
    fn test_pte_4k_and_2m_encoding() {
        assert_eq!(PWCL_4LEVEL, 0x13E4_D52C);
        assert_eq!(PWCH_4LEVEL, 0x0267);

        let pa4 = PhysAddr::new(0x0000_0000_8123_4000);
        let flags = PageFlags::USER_RW | PageFlags::ACCESSED | PageFlags::DIRTY;
        let pte = encode_pte_4k(pa4, flags);
        assert_ne!(pte & PTE_V, 0);
        assert_ne!(pte & PTE_D, 0);
        assert_eq!(pte & PTE_PLV3, PTE_PLV3);
        assert_eq!(pte & PTE_NR, 0);
        assert_ne!(pte & PTE_NX, 0);
        let (dec_pa, dec_flags) = decode_pte_4k(pte);
        assert_eq!(dec_pa, pa4);
        assert_eq!(dec_flags, flags);

        // COW must clear hardware Dirty (D) bit so writes trap PME.
        let cow_flags = PageFlags::USER_RW | PageFlags::COW;
        let cow_pte = encode_pte_4k(pa4, cow_flags);
        assert_eq!(cow_pte & PTE_D, 0);
        let (_, dec_cow) = decode_pte_4k(cow_pte);
        assert!(dec_cow.contains(PageFlags::COW));
        assert!(!dec_cow.contains(PageFlags::WRITE));

        // 2 MiB huge page uses H (bit 6) and HG (bit 12 for global).
        let pa2m = PhysAddr::new(0x0000_0000_8200_0000);
        let hflags = PageFlags::USER_RX | PageFlags::GLOBAL | PageFlags::HUGE;
        let hpte = encode_pte_2m(pa2m, hflags);
        assert_ne!(hpte & PTE_HUGE, 0);
        assert_ne!(hpte & PTE_HGLOBAL, 0);
        assert_eq!(hpte & PTE_NX, 0);
        let (hpa, hf) = decode_pte_2m(hpte);
        assert_eq!(hpa, pa2m);
        assert_eq!(hf, hflags);
    }

    #[test]
    fn test_page_table_4k_2m_split_protect_no_leak() {
        let before = HOST_ALLOC_LIVE.load(Ordering::SeqCst);
        {
            let mut pt = LoongArchPageTable::new_with_allocator(&HOST_FA, 0).unwrap();

            // Map and translate 4 KiB page.
            let va4 = VirtAddr::new(0x0000_0000_0040_1000);
            let pa4 = PhysAddr::new(0x0000_0000_8100_1000);
            pt.map_4k(va4, pa4, PageFlags::USER_RX).unwrap();
            let (t_pa, t_flags) = pt.translate(VirtAddr::new(0x0040_1234)).unwrap();
            assert_eq!(t_pa, PhysAddr::new(0x8100_1234));
            assert_eq!(t_flags, PageFlags::USER_RX);

            // Map 2 MiB huge page and translate inside both halves.
            let va2m = VirtAddr::new(0x0000_0001_0020_0000);
            let pa2m = PhysAddr::new(0x0000_0000_8400_0000);
            pt.map_2m(va2m, pa2m, PageFlags::USER_RW).unwrap();
            let (t2_pa, t2_flags) = pt.translate(VirtAddr::new(va2m.as_u64() + 0x10_1234)).unwrap();
            assert_eq!(t2_pa, PhysAddr::new(pa2m.as_u64() + 0x10_1234));
            assert!(t2_flags.contains(PageFlags::HUGE));
            assert!(t2_flags.contains(PageFlags::WRITE));

            // Partial protect on one 4 KiB page inside the 2 MiB huge page must auto-split.
            pt.protect(
                VirtAddr::new(va2m.as_u64() + 4096),
                PAGE_SIZE,
                PageFlags::USER_RO | PageFlags::COW,
            )
            .unwrap();

            let (s0_pa, s0_f) = pt.translate(va2m).unwrap();
            assert_eq!(s0_pa, pa2m);
            assert!(!s0_f.contains(PageFlags::HUGE));
            assert!(s0_f.contains(PageFlags::WRITE));

            let (s1_pa, s1_f) = pt.translate(VirtAddr::new(va2m.as_u64() + 4096)).unwrap();
            assert_eq!(s1_pa, PhysAddr::new(pa2m.as_u64() + 4096));
            assert!(s1_f.contains(PageFlags::COW));
            assert!(!s1_f.contains(PageFlags::WRITE));

            // Unmap one 4 KiB page from split huge region.
            let unmapped = pt.unmap_4k(VirtAddr::new(va2m.as_u64() + 4096)).unwrap();
            assert_eq!(unmapped, PhysAddr::new(pa2m.as_u64() + 4096));
            assert!(pt.translate(VirtAddr::new(va2m.as_u64() + 4096)).is_none());

            // Map and unmap a second 2 MiB huge page directly.
            let va2m_b = VirtAddr::new(0x0000_0001_0040_0000);
            let pa2m_b = PhysAddr::new(0x0000_0000_8600_0000);
            pt.map_2m(va2m_b, pa2m_b, PageFlags::USER_RW).unwrap();
            assert_eq!(pt.unmap_2m(va2m_b).unwrap(), pa2m_b);
            assert!(pt.translate(va2m_b).is_none());

            // Reject unaligned 2 MiB map and kernel VA map.
            assert_eq!(
                pt.map_2m(VirtAddr::new(0x1000), pa2m_b, PageFlags::USER_RW),
                Err(Errno::EINVAL)
            );
            assert_eq!(
                pt.map_4k(VirtAddr::new(USER_VA_END), pa4, PageFlags::USER_RO),
                Err(Errno::EINVAL)
            );
            assert_eq!(HUGE_PAGE_SIZE, 2 * 1024 * 1024);

            // `map_2m` rejects live 4 KiB pages with EEXIST, then reclaims empty PT once unmapped.
            let va2m_re = VirtAddr::new(0x0000_0001_0080_0000);
            let pa2m_re = PhysAddr::new(0x0000_0000_8800_0000);
            let sub_re = VirtAddr::new(va2m_re.as_u64() + 2 * PAGE_SIZE as u64);
            pt.map_4k(sub_re, PhysAddr::new(0x0000_0000_8800_2000), PageFlags::USER_RW)
                .unwrap();
            assert_eq!(pt.map_2m(va2m_re, pa2m_re, PageFlags::USER_RW), Err(Errno::EEXIST));
            assert_eq!(
                pt.unmap_4k(sub_re).unwrap(),
                PhysAddr::new(0x0000_0000_8800_2000)
            );
            pt.map_2m(va2m_re, pa2m_re, PageFlags::USER_RW).unwrap();
            assert_eq!(pt.translate(va2m_re).unwrap().0, pa2m_re);
            assert_eq!(pt.unmap_2m(va2m_re).unwrap(), pa2m_re);
        }
        assert_eq!(HOST_ALLOC_LIVE.load(Ordering::SeqCst), before);
    }

    #[test]
    fn test_boot_cmdline_efi_and_memory_carving() {
        assert_eq!(
            parse_cmdline_initrd("r20.mode=smoke r20.initrd=0x84000000,1866752 console=ttyS0"),
            Some((PhysAddr::new(0x8400_0000), 1_866_752))
        );
        assert_eq!(
            parse_cmdline_initrd("r20.initrd=0x9000000084000000,0x1c0000"),
            Some((PhysAddr::new(0x8400_0000), 0x1c_0000))
        );
        assert_eq!(parse_cmdline_initrd("r20.mode=bringup"), None);

        // Synthetic 3-entry EFI configuration table matching QEMU virt layout.
        let mut tbl = [0u8; 72];
        tbl[0..16].copy_from_slice(&LINUX_EFI_INITRD_MEDIA_GUID);
        tbl[16..24].copy_from_slice(&0x0002_0200u64.to_le_bytes());
        tbl[24..40].copy_from_slice(&EFI_DEVICE_TREE_GUID);
        tbl[40..48].copy_from_slice(&0x0010_0000u64.to_le_bytes());
        tbl[48..64].copy_from_slice(&EFI_ACPI_20_TABLE_GUID);
        tbl[64..72].copy_from_slice(&0x0003_0000u64.to_le_bytes());
        let parsed = parse_efi_config_entries(&tbl, 3);
        assert_eq!(parsed.dtb_pa, 0x0010_0000);
        assert_eq!(parsed.initrd_pa, 0x0002_0200);
        assert_eq!(parsed.acpi_rsdp_pa, 0x0003_0000);

        // Carve kernel + initrd out of 256 MiB high RAM.
        let mut ranges = [(0u64, 0u64); MAX_MEM_REGIONS];
        ranges[0] = (0x8000_0000, 0x9000_0000);
        let mut count = 1;
        carve_out_range(&mut ranges, &mut count, 0x8000_0000, 0x8020_0000);
        carve_out_range(&mut ranges, &mut count, 0x8400_0000, 0x8420_0000);
        assert_eq!(count, 2);
        assert_eq!(ranges[0], (0x8020_0000, 0x8400_0000));
        assert_eq!(ranges[1], (0x8420_0000, 0x9000_0000));
    }

    #[test]
    fn test_trap_frame_ex_table_and_signal_roundtrip() {
        let mut tf = LoongArchTrapFrame::new_user(0x1200_0000, 0x3FFF_F000, 0x8100_0000);
        tf.regs[11] = 64; // write syscall
        tf.regs[4] = 1;
        tf.regs[5] = 0x2000;
        tf.regs[6] = 12;
        tf.set_tls(0x7000_1234);
        tf.vr[3] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
        tf.fcsr = 0x1F;
        tf.fcc = 0xA5;

        assert!(tf.is_user());
        assert_eq!(tf.syscall_nr(), 64);
        assert_eq!(tf.args()[0], 1);
        assert_eq!(tf.args()[1], 0x2000);
        assert_eq!(tf.args()[2], 12);
        assert_eq!(tf.tls(), 0x7000_1234);
        {
            let dyn_tf: &mut dyn TrapFrame = &mut tf;
            let concrete = dyn_tf
                .as_any_mut()
                .expect("as_any_mut")
                .downcast_mut::<LoongArchTrapFrame>()
                .expect("downcast LoongArchTrapFrame");
            assert_eq!(concrete.era, 0x1200_0000);
        }

        let pf = decode_page_fault(crate::csr::ECODE_PME, 0x4000, true).unwrap();
        assert!(pf.is_write && pf.is_present && pf.is_user && !pf.is_exec);

        assert!(is_valid_user_range(VirtAddr::new(0x1000), 4096));
        assert!(!is_valid_user_range(VirtAddr::new(0x9000_0000_8000_0000), 8));
        assert!(!is_valid_user_range(VirtAddr::new(USER_VA_END - 4), 8));

        let ex = [ExTableEntry {
            insn_addr: 0x9000_0000_8000_1234,
            fixup_addr: 0x9000_0000_8000_1280,
        }];
        assert_eq!(
            find_ex_table_fixup(&ex, 0x9000_0000_8000_1234),
            Some(0x9000_0000_8000_1280)
        );
        assert_eq!(find_ex_table_fixup(&ex, 0x1234), None);

        // Signal frame roundtrip + privilege escalation rejection.
        let mask = SignalSet::from_sig(sig::SIGTERM);
        let mut sf = RtSigFrame::from_trap_frame(&tf, sig::SIGUSR1, mask);
        assert_eq!(sf.info.si_signo, sig::SIGUSR1 as i32);
        assert_eq!(sf.ext.lsx_head.magic, LSX_CTX_MAGIC);
        sf.uc.uc_mcontext.sc_regs[0] = 0xDEAD; // attempt to forge $zero

        let mut restored = LoongArchTrapFrame::default();
        restored.prmd = 0; // kernel PLV0 before restore
        let out_mask = sf.restore_into(&mut restored);
        assert_eq!(out_mask, mask);
        assert_eq!(restored.regs[0], 0);
        assert_eq!(restored.era, 0x1200_0000);
        assert_eq!(restored.vr[3], [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00]);
        assert_eq!(restored.fcsr, 0x1F);
        assert_eq!(restored.fcc, 0xA5);
        assert!(restored.is_user());
    }

    #[test]
    fn test_embedded_vdso_elf64_and_pci_irq() {
        let bytes = vdso_elf_bytes();
        assert_eq!(bytes.len(), VDSO_SIZE);

        let elf = Elf64File::parse(bytes).expect("valid LoongArch64 vDSO ELF64");
        assert_eq!(elf.header().e_type, ET_DYN);
        assert_eq!(elf.header().e_machine, EM_LOONGARCH);
        assert!(elf.is_pie());

        let ph0 = elf.phdr(0).unwrap();
        assert_eq!(ph0.p_type, PT_LOAD);
        assert_eq!(ph0.p_vaddr, 0);
        assert_eq!(ph0.p_memsz, VDSO_SIZE as u64);

        let ph1 = elf.phdr(1).unwrap();
        assert_eq!(ph1.p_type, PT_DYNAMIC);

        // Verify SYSV .hash lookup resolves all 4 exported vDSO functions!
        let hash_off = 0x2E0usize;
        let dynsym_off = 0x180usize;
        let dynstr_off = 0x240usize;
        let nbucket = u32::from_le_bytes(bytes[hash_off..hash_off + 4].try_into().unwrap()) as usize;
        let lookup = |target: &[u8]| -> Option<u64> {
            let b = (elf_hash(target) as usize) % nbucket;
            let mut idx = u32::from_le_bytes(
                bytes[hash_off + 8 + b * 4..hash_off + 12 + b * 4]
                    .try_into()
                    .unwrap(),
            ) as usize;
            while idx != 0 {
                let sym = dynsym_off + idx * 24;
                let st_name =
                    u32::from_le_bytes(bytes[sym..sym + 4].try_into().unwrap()) as usize;
                let str_start = dynstr_off + st_name;
                let str_end = bytes[str_start..].iter().position(|&c| c == 0).unwrap() + str_start;
                if &bytes[str_start..str_end] == target {
                    return Some(u64::from_le_bytes(
                        bytes[sym + 8..sym + 16].try_into().unwrap(),
                    ));
                }
                idx = u32::from_le_bytes(
                    bytes[hash_off + 8 + (nbucket + idx) * 4..hash_off + 12 + (nbucket + idx) * 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
            }
            None
        };

        assert_eq!(lookup(b"__vdso_clock_gettime"), Some(VDSO_CLOCK_GETTIME_OFF as u64));
        assert_eq!(lookup(b"__vdso_gettimeofday"), Some(VDSO_GETTIMEOFDAY_OFF as u64));
        assert_eq!(lookup(b"__vdso_getcpu"), Some(VDSO_GETCPU_OFF as u64));
        assert_eq!(lookup(b"__vdso_rt_sigreturn"), Some(VDSO_RT_SIGRETURN_OFF as u64));

        // Verify QEMU virt PCI INTx swizzle matches DTB interrupt-map.
        assert_eq!(pci_intx_irq(0, 0, 0, 1), Some(16));
        assert_eq!(pci_intx_irq(0, 0, 0, 4), Some(19));
        assert_eq!(pci_intx_irq(0, 1, 0, 1), Some(17));
        assert_eq!(pci_intx_irq(0, 3, 0, 1), Some(19));
        assert_eq!(pci_intx_irq(0, 3, 0, 2), Some(16));
        assert_eq!(pci_intx_irq(0, 0, 0, 0), None);
    }

    #[test]
    fn test_audit_72_regressions() {
        // 1. Timer TCFG encoding: 10 ms @ 100 MHz = 1_000_000 ticks (NO << 2 4x bug!).
        let tcfg = crate::irq::encode_tcfg_oneshot(10_000_000, 100_000_000);
        assert_eq!(tcfg & !3, 1_000_000);
        assert_eq!(tcfg & crate::csr::TCFG_EN, crate::csr::TCFG_EN);
        // Tiny sub-4-tick interval clamps up to minimum 4 ticks.
        assert_eq!(crate::irq::encode_tcfg_oneshot(1, 100_000_000), 4 | crate::csr::TCFG_EN);

        // 2. Unaligned VA page-span & overflow handling for TLB shootdown.
        assert_eq!(
            crate::smp::tlb_page_span(VirtAddr::new(0x1800), PAGE_SIZE),
            Some((0x1000, 2))
        );
        assert_eq!(
            crate::smp::tlb_page_span(VirtAddr::new(0x1000), PAGE_SIZE),
            Some((0x1000, 1))
        );
        assert_eq!(
            crate::smp::tlb_page_span(VirtAddr::new(u64::MAX - 8), 64),
            None
        );
        assert_eq!(
            crate::smp::encode_tlb_cmd(VirtAddr::new(0x1800), PAGE_SIZE),
            0x1000 | 1 // 2 pages => (2 - 1) = 1
        );
        assert_eq!(
            crate::smp::encode_tlb_cmd(VirtAddr::new(0x1000), 32 * PAGE_SIZE),
            crate::smp::TLB_CMD_FULL
        );

        // 3. USER_VA_END bounds enforcement on unmap/split/protect/translate.
        let mut pt = LoongArchPageTable::new_with_allocator(&HOST_FA, 0).unwrap();
        let dmw_va = VirtAddr::new(0x9000_0000_8000_0000);
        assert_eq!(pt.unmap_4k(dmw_va), Err(Errno::EINVAL));
        assert_eq!(pt.unmap_2m(dmw_va), Err(Errno::EINVAL));
        assert_eq!(pt.split_2m(dmw_va), Err(Errno::EINVAL));
        assert_eq!(pt.protect(dmw_va, PAGE_SIZE, PageFlags::USER_RO), Err(Errno::EINVAL));
        assert_eq!(
            pt.protect(VirtAddr::new(USER_VA_END - PAGE_SIZE as u64), 2 * PAGE_SIZE, PageFlags::USER_RO),
            Err(Errno::EINVAL)
        );
        assert!(pt.translate(dmw_va).is_none());

        // 4. set_user_tls must NOT clobber PerCpuData.current_task.
        crate::smp::set_current_task(0xCAFE_0000);
        crate::smp::set_user_tls(0x7000_BEEF);
        assert_eq!(crate::smp::current_task(), 0xCAFE_0000);
        assert_eq!(crate::smp::user_tls(), 0x7000_BEEF);
    }

    #[test]
    fn test_ls7a_rtc_and_boot_epoch() {
        use crate::boot::{parse_cmdline_epoch, select_boot_epoch};
        use crate::irq::{
            civil_to_unix_epoch, ls7a_toy_to_unix_epoch, DEFAULT_FALLBACK_EPOCH_SEC,
            MIN_VALID_EPOCH_SEC,
        };

        // Live QEMU 11.1.3 LS7A sample: 2026-12-19 22:46:24 UTC -> toy0=0x3276b980, toy1=0x7e (126).
        assert_eq!(ls7a_toy_to_unix_epoch(0x3276_B980, 0x7E), Some(1_797_720_384));
        // Full 4-digit year tolerance.
        assert_eq!(ls7a_toy_to_unix_epoch(0x3276_B980, 2026), Some(1_797_720_384));

        // Leap years and epoch boundaries.
        assert_eq!(civil_to_unix_epoch(1970, 1, 1, 0, 0, 0), Some(0));
        assert_eq!(civil_to_unix_epoch(2000, 2, 29, 12, 34, 56), Some(951_827_696));
        assert_eq!(civil_to_unix_epoch(2024, 3, 1, 0, 0, 0), Some(1_709_251_200));
        assert_eq!(civil_to_unix_epoch(2025, 3, 1, 0, 0, 0), Some(1_740_787_200));

        // Reject invalid dates and zeroed uninitialized registers.
        assert_eq!(ls7a_toy_to_unix_epoch(0, 0), None);
        assert_eq!(civil_to_unix_epoch(2025, 2, 29, 0, 0, 0), None);
        assert_eq!(civil_to_unix_epoch(2026, 0, 1, 0, 0, 0), None);
        assert_eq!(civil_to_unix_epoch(2026, 13, 1, 0, 0, 0), None);
        assert_eq!(civil_to_unix_epoch(2026, 4, 31, 0, 0, 0), None);
        assert_eq!(civil_to_unix_epoch(2026, 1, 1, 24, 0, 0), None);

        // Cmdline `r20.epoch=` parsing (decimal and hex).
        assert_eq!(
            parse_cmdline_epoch("r20.mode=smoke r20.epoch=1765432100 console=ttyS0"),
            Some(1_765_432_100)
        );
        assert_eq!(parse_cmdline_epoch("r20.epoch=0x68e9e800"), Some(0x68e9_e800));
        assert_eq!(parse_cmdline_epoch("r20.epoch=0"), None);
        assert_eq!(parse_cmdline_epoch("r20.mode=bringup"), None);

        // Priority: cmdline override -> plausible LS7A RTC -> fallback >= 1_760_000_000.
        assert_eq!(select_boot_epoch(Some(1_777_000_000), Some(1_797_720_384)), 1_777_000_000);
        assert_eq!(select_boot_epoch(None, Some(1_797_720_384)), 1_797_720_384);
        assert_eq!(
            select_boot_epoch(None, Some(MIN_VALID_EPOCH_SEC - 1)),
            DEFAULT_FALLBACK_EPOCH_SEC
        );
        assert_eq!(select_boot_epoch(None, None), DEFAULT_FALLBACK_EPOCH_SEC);
        assert!(DEFAULT_FALLBACK_EPOCH_SEC >= 1_760_000_000);
    }

    #[test]
    fn test_fault_siginfo_and_sa_siginfo_layout() {
        use crate::csr::{
            ECODE_ADE, ECODE_ALE, ECODE_BRK, ECODE_FPE, ECODE_INE, ECODE_IPE, ECODE_PIL,
            ECODE_PME, ECODE_PNR, ECODE_PNX, ECODE_PPI, ECODE_SYS,
        };
        use crate::trap::{
            decode_user_fault_siginfo, resolve_rt_siginfo, RtSigInfo, BUS_ADRALN, FPE_FLTINV,
            ILL_ILLOPC, ILL_PRVOPC, SEGV_ACCERR, SEGV_MAPERR, SI_USER, TRAP_BRKPT,
        };

        let badv = 0x0000_003F_DEAD_BEE0u64;
        let era = 0x0000_0001_2000_0400u64;

        // Fault classification (incl. EACCES on PROT_NONE PIL -> SEGV_ACCERR).
        assert_eq!(
            decode_user_fault_siginfo(ECODE_PIL, badv, era, None),
            (sig::SIGSEGV, SEGV_MAPERR, badv)
        );
        assert_eq!(
            decode_user_fault_siginfo(ECODE_PIL, badv, era, Some(Errno::EACCES)),
            (sig::SIGSEGV, SEGV_ACCERR, badv)
        );
        for ecode in [ECODE_PME, ECODE_PNR, ECODE_PNX, ECODE_PPI] {
            assert_eq!(
                decode_user_fault_siginfo(ecode, badv, era, None),
                (sig::SIGSEGV, SEGV_ACCERR, badv)
            );
        }
        assert_eq!(
            decode_user_fault_siginfo(ECODE_ADE, badv, era, None),
            (sig::SIGSEGV, SEGV_MAPERR, badv)
        );
        assert_eq!(
            decode_user_fault_siginfo(ECODE_ALE, badv, era, None),
            (sig::SIGBUS, BUS_ADRALN, badv)
        );
        assert_eq!(
            decode_user_fault_siginfo(ECODE_INE, badv, era, None),
            (sig::SIGILL, ILL_ILLOPC, era)
        );
        assert_eq!(
            decode_user_fault_siginfo(ECODE_IPE, badv, era, None),
            (sig::SIGILL, ILL_PRVOPC, era)
        );
        assert_eq!(
            decode_user_fault_siginfo(ECODE_BRK, badv, era, None),
            (sig::SIGTRAP, TRAP_BRKPT, era)
        );
        assert_eq!(
            decode_user_fault_siginfo(ECODE_FPE, badv, era, None),
            (sig::SIGFPE, FPE_FLTINV, era)
        );

        // Verify exact Linux 64-bit `siginfo_t` byte layout (si_signo @ +0, si_code @ +8, si_addr @ +16).
        let fault_info = RtSigInfo::with_fault(sig::SIGSEGV, SEGV_ACCERR, badv);
        assert_eq!(fault_info.si_signo, sig::SIGSEGV as i32);
        assert_eq!(fault_info.si_code, SEGV_ACCERR);
        assert_eq!(fault_info.si_addr(), badv);
        let raw = unsafe {
            core::slice::from_raw_parts(
                &fault_info as *const RtSigInfo as *const u8,
                core::mem::size_of::<RtSigInfo>(),
            )
        };
        assert_eq!(i32::from_le_bytes(raw[0..4].try_into().unwrap()), sig::SIGSEGV as i32);
        assert_eq!(i32::from_le_bytes(raw[8..12].try_into().unwrap()), SEGV_ACCERR);
        assert_eq!(u64::from_le_bytes(raw[16..24].try_into().unwrap()), badv);

        // NULL dereference fault must keep si_addr == 0 (not overwritten by si_pid).
        let null_fault = RtSigInfo::with_fault(sig::SIGSEGV, SEGV_MAPERR, 0);
        assert_eq!(null_fault.si_code, SEGV_MAPERR);
        assert_eq!(null_fault.si_addr(), 0);

        // Non-fault kill signal populates si_pid @ +16 and si_uid @ +20.
        let kill_info = RtSigInfo::from_signal(sig::SIGUSR1, SI_USER, 0, 42, 1000);
        assert_eq!(kill_info.si_signo, sig::SIGUSR1 as i32);
        assert_eq!(kill_info.si_code, SI_USER);
        assert_eq!(kill_info.si_pid(), 42);
        assert_eq!(kill_info.si_uid(), 1000);

        // Trap-frame fallback resolution for synchronous fault vs `kill(pid, SIGSEGV)` syscall.
        let mut tf = LoongArchTrapFrame::new_user(era, 0x3FFF_F000, 0x8100_0000);
        tf.badv = badv;
        tf.estat = (ECODE_PME as u64) << 16;
        let resolved_fault = resolve_rt_siginfo(&tf, sig::SIGSEGV);
        assert_eq!(resolved_fault.si_signo, sig::SIGSEGV as i32);
        assert_eq!(resolved_fault.si_code, SEGV_ACCERR);
        assert_eq!(resolved_fault.si_addr(), badv);

        tf.estat = (ECODE_SYS as u64) << 16;
        let resolved_kill = resolve_rt_siginfo(&tf, sig::SIGSEGV);
        assert_eq!(resolved_kill.si_signo, sig::SIGSEGV as i32);
        assert_eq!(resolved_kill.si_code, SI_USER);
        assert_eq!(resolved_kill.si_addr(), 0);

        // RtSigFrame carries populated fault siginfo.
        let sf = RtSigFrame::from_trap_frame_with_info(&tf, SignalSet::EMPTY, resolved_fault);
        assert_eq!(sf.info.si_signo, sig::SIGSEGV as i32);
        assert_eq!(sf.info.si_code, SEGV_ACCERR);
        assert_eq!(sf.info.si_addr(), badv);
    }
}
