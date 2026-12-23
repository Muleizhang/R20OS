//! R20 RISC-V 64 architecture HAL backend for QEMU `virt -bios default`
//! (`riscv64gc-unknown-none-elf`, zero external crates).
//!
//! Modules:
//! - [`boot`]: 64-byte RISC-V Linux Image header at `_start`, early Sv39 identity + higher-half
//!   + 1 GiB/2 MiB direct-map setup, FDT parsing into `BootInfo`, SBI HSM SMP secondary bring-up.
//! - [`mm`]: Sv39 3-level `PageTableOps` (4 KiB + 2 MiB L1 megapages, `split_2m`, `protect`,
//!   `translate`), local `sfence.vma`, and IPI-driven remote `sfence.vma` TLB shootdown.
//! - [`trap`]: unified `stvec` entry (`sscratch` kernel/user swap), `ECALL` syscall dispatch,
//!   page-fault + `__ex_table` safe usercopy fixup, `switch_context`, `enter_user` (`SRET`),
//!   and Linux `riscv64` RT signal frame / `rt_sigreturn` helpers.
//! - [`sbi`]: OpenSBI v0.2+ ecalls (`HSM`, `TIME`, `sPI`, `SRST`, `DBCN`, legacy fallbacks).
//! - [`plic`]: PLIC (`0x0C00_0000`), NS16550A UART (`0x1000_0000`), CSR helpers, `tp` Per-CPU.
//! - [`vdso`]: embedded position-independent RISC-V 64 ELF64 vDSO (`LINUX_4.15`) providing
//!   zero-trap `clock_gettime` (`rdtime`) / `gettimeofday` / `getcpu` / `__vdso_rt_sigreturn`.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod boot;
pub mod mm;
pub mod plic;
pub mod sbi;
pub mod trap;
pub mod vdso;

use alloc::boxed::Box;
use core::sync::atomic::Ordering;

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::SysResult;
use r20_core::hal::{ArchHalOps, ArchKind, PageTableOps};
use r20_core::services::KernelServices;

/// Sv39 Higher-Half Direct Map offset matching `r20-kernel/ld/riscv64/ldscript.ld`
/// (`VIRT_BASE = 0xFFFFFFC080200000`, `PHYS_BASE = 0x80200000`).
pub const HHDM_OFFSET: u64 = 0xFFFF_FFC0_0000_0000;

/// Zero-sized RISC-V 64 implementation of [`ArchHalOps`].
pub struct Riscv64Hal;

/// Global static HAL instance registered with [`KernelServices::register_hal`] during boot.
pub static RISCV64_HAL: Riscv64Hal = Riscv64Hal;

impl ArchHalOps for Riscv64Hal {
    #[inline]
    fn arch(&self) -> ArchKind {
        ArchKind::Riscv64
    }

    #[inline]
    fn console_putc(&self, ch: u8) {
        plic::uart_putc(ch);
    }

    #[inline]
    fn console_getc(&self) -> Option<u8> {
        plic::uart_getc()
    }

    #[inline]
    fn cpu_id(&self) -> usize {
        plic::current_cpu_id()
    }

    #[inline]
    fn cpu_count(&self) -> usize {
        plic::cpu_count()
    }

    #[inline]
    fn irq_save_disable(&self) -> usize {
        plic::irq_save_disable()
    }

    #[inline]
    fn irq_restore(&self, flags: usize) {
        plic::irq_restore(flags);
    }

    #[inline]
    fn irq_enable(&self) {
        plic::irq_enable();
    }

    #[inline]
    fn ticks(&self) -> u64 {
        plic::rdtime()
    }

    #[inline]
    fn ticks_per_sec(&self) -> u64 {
        plic::timebase_hz()
    }

    #[inline]
    fn set_timer_ns(&self, delta_ns: u64) {
        trap::set_timer_ns(delta_ns);
    }

    fn send_ipi(&self, target_cpu: usize, vector: u32) {
        if let Some(pcpu) = plic::percpu_by_id(target_cpu) {
            // Map cross-crate IPI vectors explicitly (e.g. r20-sched RESCHED_IPI_VECTOR = 0xFC)
            // so arbitrary numeric vectors never collide with the `IPI_STOP` bitmask.
            let bit = match vector {
                0 | 0xFC | plic::IPI_RESCHED => plic::IPI_RESCHED,
                0xFE | plic::IPI_TLB_FLUSH => plic::IPI_TLB_FLUSH,
                0xFD | plic::IPI_STOP => plic::IPI_STOP,
                _ => plic::IPI_RESCHED,
            };
            pcpu.ipi_pending.fetch_or(bit, Ordering::Release);
            if let Some(hart) = plic::logical_to_hart(target_cpu) {
                let _ = sbi::send_ipi_single(hart);
            }
        }
    }

    #[inline]
    fn remote_tlb_flush(&self, cpu_mask: u64, va: VirtAddr, len: usize) {
        mm::remote_tlb_flush(cpu_mask, va, len);
    }

    #[inline]
    fn start_cpu(&self, cpu_id: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()> {
        boot::start_secondary_cpu(cpu_id, entry_pa, stack_top)
    }

    fn poweroff(&self) -> ! {
        sbi::shutdown()
    }

    #[inline]
    fn halt(&self) {
        plic::halt_wfi();
    }

    #[inline]
    fn hhdm_offset(&self) -> u64 {
        HHDM_OFFSET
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
        mm::Sv39PageTable::new_user()
    }

    #[inline]
    fn set_user_tls(&self, tls: usize) {
        plic::current_percpu()
            .user_tls
            .store(tls, Ordering::Relaxed);
    }

    #[inline]
    fn activate_page_table_root(&self, root_pa: PhysAddr) -> bool {
        mm::write_satp(mm::make_satp(root_pa, 0));
        true
    }

    #[inline]
    fn flush_local_tlb_all(&self) {
        mm::sfence_vma_all();
    }

    #[inline]
    fn poll_tlb_shootdown(&self) {
        mm::service_pending_tlb_flush();
    }
}

/// Idempotent early HAL initializer (also invoked automatically by [`boot`] before `r20_kernel_main`).
pub fn init_early() {
    plic::uart_init();
    plic::enable_user_counters();
    trap::init_trap_vector();
    let _ = KernelServices::register_hal(&RISCV64_HAL);
}

#[cfg(test)]
mod tests {
    use alloc::alloc::{alloc_zeroed, dealloc, Layout};
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicUsize, Ordering};

    use r20_core::addr::{PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE};
    use r20_core::elf::{Elf64File, EM_RISCV, ET_DYN, PT_DYNAMIC, PT_LOAD};
    use r20_core::errno::{Errno, SysResult};
    use r20_core::fdt::{Fdt, FDT_MAGIC};
    use r20_core::hal::{ArchKind, BootInfo, MemRegionKind, PageTableOps, TrapFrame};
    use r20_core::mm_iface::{FrameAllocatorOps, FrameOrder, FrameRef, FrameStats};
    use r20_core::sched_iface::SignalSet;
    use r20_core::time::VdsoData;

    use crate::{boot, mm, plic, trap, vdso};

    // --- Host Mock Frame Allocator for Testing Sv39PageTable ---
    static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
    static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);

    fn mock_clone(_pa: PhysAddr, _ord: FrameOrder) {}
    fn mock_drop(pa: PhysAddr, ord: FrameOrder) {
        let size = ord.size_bytes();
        let layout = Layout::from_size_align(size, size).unwrap();
        unsafe {
            dealloc(pa.as_usize() as *mut u8, layout);
        }
        FREE_COUNT.fetch_add(1, Ordering::SeqCst);
    }

    struct HostMockAllocator;
    impl FrameAllocatorOps for HostMockAllocator {
        fn alloc_4k(&self) -> SysResult<FrameRef> {
            self.alloc_4k_zeroed()
        }
        fn alloc_4k_zeroed(&self) -> SysResult<FrameRef> {
            let layout = Layout::from_size_align(PAGE_SIZE, PAGE_SIZE).unwrap();
            let ptr = unsafe { alloc_zeroed(layout) };
            assert!(!ptr.is_null());
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            Ok(FrameRef::new(
                PhysAddr::new(ptr as u64),
                FrameOrder::Page4K,
                mock_clone,
                mock_drop,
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

    static MOCK_ALLOC: HostMockAllocator = HostMockAllocator;

    #[test]
    fn test_sv39_map_unmap_split_protect_translate() {
        let before_alloc = ALLOC_COUNT.load(Ordering::SeqCst);
        let before_free = FREE_COUNT.load(Ordering::SeqCst);

        {
            let mut pt = mm::Sv39PageTable::new_with_allocator(&MOCK_ALLOC, 0).expect("pt");

            // 1. Canonical, alignment, and cross-half validation.
            assert_eq!(
                pt.map_4k(VirtAddr::new(0x0000_0040_0000_0000), PhysAddr::new(0x8000_0000), PageFlags::USER_RW),
                Err(Errno::EINVAL)
            );
            assert_eq!(
                pt.map_4k(VirtAddr::new(0x1001), PhysAddr::new(0x8000_0000), PageFlags::USER_RW),
                Err(Errno::EINVAL)
            );
            // Range spanning from user half across the Sv39 non-canonical hole into kernel half must fail!
            let cross_len = (mm::KERNEL_VA_START.wrapping_sub(mm::USER_VA_LIMIT - PAGE_SIZE as u64)
                + PAGE_SIZE as u64) as usize;
            assert_eq!(
                pt.protect(
                    VirtAddr::new(mm::USER_VA_LIMIT - PAGE_SIZE as u64),
                    cross_len,
                    PageFlags::USER_RO
                ),
                Err(Errno::EINVAL)
            );

            // Verify TaskContext::new_kernel enables SSTATUS_FS_INITIAL for hard-float RV64GC.
            let kctx = trap::TaskContext::new_kernel(0xFFFF_FFC0_8020_1000, 0xFFFF_FFC0_8030_0000, 0);
            assert_ne!(kctx.sstatus & plic::SSTATUS_FS_MASK, 0);

            // 2. 4 KiB map, translate, protect, PROT_NONE, unmap.
            let va4 = VirtAddr::new(0x0000_0000_1000_3000);
            let pa4 = PhysAddr::new(0x0000_0000_8123_4000);
            pt.map_4k(va4, pa4, PageFlags::USER_RW).unwrap();
            let (got_pa, got_flags) = pt.translate(VirtAddr::new(va4.as_u64() + 0x567)).unwrap();
            assert_eq!(got_pa, PhysAddr::new(pa4.as_u64() + 0x567));
            assert!(got_flags.contains(PageFlags::USER_RW));
            assert!(!got_flags.contains(PageFlags::HUGE));

            // Protect to RO + COW
            pt.protect(va4, PAGE_SIZE, PageFlags::USER_RO | PageFlags::COW)
                .unwrap();
            let (got_pa2, got_flags2) = pt.translate(va4).unwrap();
            assert_eq!(got_pa2, pa4);
            assert!(got_flags2.contains(PageFlags::USER_RO));
            assert!(got_flags2.contains(PageFlags::COW));
            assert!(!got_flags2.contains(PageFlags::WRITE));

            // Protect to PROT_NONE and back to USER_RX (preserving physical frame!)
            pt.protect(va4, PAGE_SIZE, PageFlags::USER).unwrap();
            let (pn_pa, pn_flags) = pt.translate(va4).unwrap();
            assert_eq!(pn_pa, pa4);
            assert!(!pn_flags.contains(PageFlags::PRESENT));

            pt.protect(va4, PAGE_SIZE, PageFlags::USER_RX).unwrap();
            let (rx_pa, rx_flags) = pt.translate(va4).unwrap();
            assert_eq!(rx_pa, pa4);
            assert!(rx_flags.contains(PageFlags::USER_RX));

            assert_eq!(pt.unmap_4k(va4).unwrap(), pa4);
            assert!(pt.translate(va4).is_none());
            assert_eq!(pt.unmap_4k(va4), Err(Errno::ENOENT));

            // 3. 2 MiB L1 megapage map, translate, partial protect (auto-split!), and unmap_4k.
            let va2m = VirtAddr::new(0x0000_0000_2020_0000);
            let pa2m = PhysAddr::new(0x0000_0000_8200_0000);
            pt.map_2m(va2m, pa2m, PageFlags::USER_RW).unwrap();

            let (t_pa, t_flags) = pt.translate(VirtAddr::new(va2m.as_u64() + 0x12_3456)).unwrap();
            assert_eq!(t_pa, PhysAddr::new(pa2m.as_u64() + 0x12_3456));
            assert!(t_flags.contains(PageFlags::HUGE | PageFlags::USER_RW));

            // Partial protect of 1 page inside the 2 MiB megapage triggers automatic split_2m!
            let target_4k = VirtAddr::new(va2m.as_u64() + 5 * PAGE_SIZE as u64);
            pt.protect(target_4k, PAGE_SIZE, PageFlags::USER_RO).unwrap();

            let (p5_pa, p5_flags) = pt.translate(target_4k).unwrap();
            assert_eq!(p5_pa, PhysAddr::new(pa2m.as_u64() + 5 * PAGE_SIZE as u64));
            assert!(!p5_flags.contains(PageFlags::HUGE));
            assert!(p5_flags.contains(PageFlags::USER_RO));
            assert!(!p5_flags.contains(PageFlags::WRITE));

            // Neighbor page 6 must remain USER_RW (and now 4 KiB).
            let p6 = VirtAddr::new(va2m.as_u64() + 6 * PAGE_SIZE as u64);
            let (p6_pa, p6_flags) = pt.translate(p6).unwrap();
            assert_eq!(p6_pa, PhysAddr::new(pa2m.as_u64() + 6 * PAGE_SIZE as u64));
            assert!(p6_flags.contains(PageFlags::USER_RW));
            assert!(!p6_flags.contains(PageFlags::HUGE));

            // 4. Explicit map_2m + unmap_2m.
            let va2m_b = VirtAddr::new(0x0000_0000_2040_0000);
            let pa2m_b = PhysAddr::new(0x0000_0000_8240_0000);
            pt.map_2m(va2m_b, pa2m_b, PageFlags::USER_RW).unwrap();
            assert_eq!(pt.unmap_4k(va2m_b), Err(Errno::EINVAL)); // must use unmap_2m or split_2m
            assert_eq!(pt.unmap_2m(va2m_b).unwrap(), pa2m_b);
            assert!(pt.translate(va2m_b).is_none());

            // 5. Explicit split_2m.
            pt.map_2m(va2m_b, pa2m_b, PageFlags::USER_RX).unwrap();
            pt.split_2m(va2m_b).unwrap();
            let last_page = VirtAddr::new(va2m_b.as_u64() + (HUGE_PAGE_SIZE - PAGE_SIZE) as u64);
            let (lp_pa, lp_flags) = pt.translate(last_page).unwrap();
            assert_eq!(lp_pa, PhysAddr::new(pa2m_b.as_u64() + (HUGE_PAGE_SIZE - PAGE_SIZE) as u64));
            assert!(lp_flags.contains(PageFlags::USER_RX));
            assert!(!lp_flags.contains(PageFlags::HUGE));

            // 6. `map_2m` rejects active 4 KiB L0 entries with EEXIST, then reclaims empty L0 once unmapped.
            let va2m_re = VirtAddr::new(0x0000_0000_2080_0000);
            let pa2m_re = PhysAddr::new(0x0000_0000_8400_0000);
            let sub_re = VirtAddr::new(va2m_re.as_u64() + 3 * PAGE_SIZE as u64);
            pt.map_4k(sub_re, PhysAddr::new(0x0000_0000_8400_3000), PageFlags::USER_RW)
                .unwrap();
            assert_eq!(pt.map_2m(va2m_re, pa2m_re, PageFlags::USER_RW), Err(Errno::EEXIST));
            assert_eq!(
                pt.unmap_4k(sub_re).unwrap(),
                PhysAddr::new(0x0000_0000_8400_3000)
            );
            pt.map_2m(va2m_re, pa2m_re, PageFlags::USER_RW).unwrap();
            assert_eq!(pt.translate(va2m_re).unwrap().0, pa2m_re);
            assert_eq!(pt.unmap_2m(va2m_re).unwrap(), pa2m_re);
        }

        // Verify zero page-table frame leaks on Drop!
        let alloced = ALLOC_COUNT.load(Ordering::SeqCst) - before_alloc;
        let freed = FREE_COUNT.load(Ordering::SeqCst) - before_free;
        assert!(alloced >= 4);
        assert_eq!(alloced, freed, "Sv39PageTable leaked page table frames");
    }

    #[test]
    fn test_vdso_elf64_valid_and_symbols_resolvable() {
        let img = vdso::vdso_elf_image();
        assert_eq!(img.len(), PAGE_SIZE);

        let elf = Elf64File::parse(img).expect("valid ELF64 vDSO");
        assert_eq!(elf.header().e_type, ET_DYN);
        assert_eq!(elf.header().e_machine, EM_RISCV);
        assert_eq!(elf.header().e_phnum, 2);

        let ph0 = elf.phdr(0).unwrap();
        let ph1 = elf.phdr(1).unwrap();
        assert_eq!(ph0.p_type, PT_LOAD);
        assert_eq!(ph1.p_type, PT_DYNAMIC);

        // Parse PT_DYNAMIC and look up all 4 exported symbols through the SysV DT_HASH table!
        let dyn_off = ph1.p_offset as usize;
        let dyn_sz = ph1.p_filesz as usize;
        let (mut hash_off, mut str_off, mut sym_off, mut verdef_off, mut versym_off) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut pos = dyn_off;
        while pos + 16 <= dyn_off + dyn_sz {
            let tag = u64::from_le_bytes(img[pos..pos + 8].try_into().unwrap());
            let val = u64::from_le_bytes(img[pos + 8..pos + 16].try_into().unwrap());
            match tag {
                0 => break,
                4 => hash_off = val as usize,
                5 => str_off = val as usize,
                6 => sym_off = val as usize,
                0x6FFF_FFF0 => versym_off = val as usize,
                0x6FFF_FFFC => verdef_off = val as usize,
                _ => {}
            }
            pos += 16;
        }
        assert!(hash_off > 0 && str_off > 0 && sym_off > 0 && verdef_off > 0 && versym_off > 0);

        let nbucket = u32::from_le_bytes(img[hash_off..hash_off + 4].try_into().unwrap()) as usize;
        let lookup = |needle: &[u8]| -> Option<(u64, u16)> {
            let h = vdso::elf_hash(needle) as usize;
            let b_off = hash_off + 8 + (h % nbucket) * 4;
            let mut idx = u32::from_le_bytes(img[b_off..b_off + 4].try_into().unwrap()) as usize;
            while idx != 0 {
                let s = sym_off + idx * 24;
                let st_name = u32::from_le_bytes(img[s..s + 4].try_into().unwrap()) as usize;
                let st_val = u64::from_le_bytes(img[s + 8..s + 16].try_into().unwrap());
                let name_start = str_off + st_name;
                let nul = img[name_start..].iter().position(|&c| c == 0).unwrap();
                if &img[name_start..name_start + nul] == needle {
                    let v = u16::from_le_bytes(
                        img[versym_off + idx * 2..versym_off + idx * 2 + 2]
                            .try_into()
                            .unwrap(),
                    );
                    return Some((st_val, v));
                }
                let c_off = hash_off + 8 + (nbucket + idx) * 4;
                idx = u32::from_le_bytes(img[c_off..c_off + 4].try_into().unwrap()) as usize;
            }
            None
        };

        assert_eq!(
            lookup(b"__vdso_clock_gettime"),
            Some((vdso::clock_gettime_offset() as u64, 2))
        );
        assert_eq!(
            lookup(b"__vdso_gettimeofday"),
            Some((vdso::gettimeofday_offset() as u64, 2))
        );
        assert_eq!(
            lookup(b"__vdso_getcpu"),
            Some((vdso::getcpu_offset() as u64, 2))
        );
        assert_eq!(
            lookup(b"__vdso_rt_sigreturn"),
            Some((vdso::rt_sigreturn_offset() as u64, 2))
        );

        // Verify shared VdsoPage seqlock update/read round-trip via KernelServices.
        r20_core::services::KernelServices::update_vdso(|d| {
            *d = VdsoData::new(10_000_000);
            d.mono_sec = 42;
            d.mono_nsec = 123_456_789;
            d.real_sec = 1_700_000_000;
            d.cycle_last = 999_999;
        });
        let got = vdso::read_vvar_snapshot();
        assert_eq!(got.mono_sec, 42);
        assert_eq!(got.mono_nsec, 123_456_789);
        assert_eq!(got.real_sec, 1_700_000_000);
        assert_eq!(got.cycle_last, 999_999);
        assert_eq!(got.seq & 1, 0);
    }

    #[test]
    fn test_trap_frame_and_signal_ucontext_roundtrip() {
        let mut frame = trap::RiscvTrapFrame::new_user(
            VirtAddr::new(0x10_1000),
            VirtAddr::new(0x3F_7FFF_F000),
            0x20_0000,
        );
        frame.regs[10] = 11;
        frame.regs[11] = 22;
        frame.regs[17] = 64; // write
        frame.fpregs[3] = 0x3FF0_0000_0000_0000;
        frame.fcsr = 0x1F;
        assert!(frame.is_user());
        assert_eq!(frame.syscall_nr(), 64);
        assert_eq!(frame.args()[0], 11);
        assert_eq!(frame.args()[1], 22);
        assert_eq!(frame.tls(), 0x20_0000);
        // Verify Phase-2 TrapFrame::as_any_mut downcast works.
        {
            let tf: &mut dyn TrapFrame = &mut frame;
            let downcast = tf
                .as_any_mut()
                .and_then(|a| a.downcast_mut::<trap::RiscvTrapFrame>());
            assert!(downcast.is_some());
        }

        let mut mask = SignalSet::empty();
        mask.add(15);
        let uc = trap::build_ucontext(&frame, mask);
        assert_eq!(uc.uc_mcontext.sc_regs[0], 0x10_1000);
        assert_eq!(uc.uc_mcontext.sc_regs[2], 0x3F_7FFF_F000);
        assert_eq!(uc.uc_mcontext.sc_regs[10], 11);
        assert_eq!(uc.uc_mcontext.sc_fpregs[3], 0x3FF0_0000_0000_0000);

        let mut restored = trap::RiscvTrapFrame::default();
        restored.sstatus = plic::SSTATUS_SPP | plic::SSTATUS_SUM; // verify sanitization clears these
        let got_mask = trap::apply_ucontext(&mut restored, &uc);
        assert_eq!(got_mask, mask);
        assert_eq!(restored.ip(), 0x10_1000);
        assert_eq!(restored.sp(), 0x3F_7FFF_F000);
        assert_eq!(restored.regs[10], 11);
        assert_eq!(restored.fpregs[3], 0x3FF0_0000_0000_0000);
        assert!(restored.is_user());
        assert_eq!(restored.sstatus & plic::SSTATUS_SUM, 0);

        // Exception table lookup test.
        let tbl = [
            trap::ExTableEntry {
                insn_pc: 0xFFFF_FFC0_8020_1000,
                fixup_pc: 0xFFFF_FFC0_8020_1040,
            },
        ];
        assert_eq!(
            trap::lookup_ex_table_in_slice(&tbl, 0xFFFF_FFC0_8020_1000),
            Some(0xFFFF_FFC0_8020_1040)
        );
        assert_eq!(trap::lookup_ex_table_in_slice(&tbl, 0x1234), None);

        // User range bounds checks.
        assert!(trap::validate_user_range(VirtAddr::new(0x1000), 4096).is_ok());
        assert!(trap::validate_user_range(VirtAddr::new(mm::USER_VA_LIMIT), 1).is_err());
        assert!(trap::validate_user_range(VirtAddr::new(mm::USER_VA_LIMIT - 8), 16).is_err());
        assert!(trap::validate_user_range(VirtAddr::new(u64::MAX - 4), 16).is_err());
    }

    #[test]
    fn test_fdt_boot_info_region_carving_and_plic_offsets() {
        // Verify PLIC S-mode offsets match QEMU virt spec (context = 2*hart + 1).
        assert_eq!(plic::plic_senable_offset(0, 0), 0x2080);
        assert_eq!(plic::plic_senable_offset(1, 0), 0x2180);
        assert_eq!(plic::plic_sthreshold_offset(0), 0x20_1000);
        assert_eq!(plic::plic_sclaim_offset(0), 0x20_1004);
        assert_eq!(plic::plic_sclaim_offset(1), 0x20_3004);

        // Build a synthetic QEMU virt FDT and verify non-overlapping BootInfo regions.
        let mut strings = Vec::new();
        let mut add_str = |s: &str| -> u32 {
            let off = strings.len() as u32;
            strings.extend_from_slice(s.as_bytes());
            strings.push(0);
            off
        };
        let s_ac = add_str("#address-cells");
        let s_sc = add_str("#size-cells");
        let s_dt = add_str("device_type");
        let s_reg = add_str("reg");
        let s_tb = add_str("timebase-frequency");
        let s_ba = add_str("bootargs");
        let s_is = add_str("linux,initrd-start");
        let s_ie = add_str("linux,initrd-end");
        let s_comp = add_str("compatible");

        let mut st = Vec::new();
        let push_u32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_be_bytes());
        let push_begin = |v: &mut Vec<u8>, name: &str| {
            push_u32(v, 1);
            v.extend_from_slice(name.as_bytes());
            v.push(0);
            while v.len() % 4 != 0 {
                v.push(0);
            }
        };
        let push_prop = |v: &mut Vec<u8>, noff: u32, val: &[u8]| {
            push_u32(v, 3);
            push_u32(v, val.len() as u32);
            push_u32(v, noff);
            v.extend_from_slice(val);
            while v.len() % 4 != 0 {
                v.push(0);
            }
        };
        let push_end = |v: &mut Vec<u8>| push_u32(v, 2);

        push_begin(&mut st, "");
        push_prop(&mut st, s_ac, &2u32.to_be_bytes());
        push_prop(&mut st, s_sc, &2u32.to_be_bytes());

        push_begin(&mut st, "memory@80000000");
        push_prop(&mut st, s_dt, b"memory\0");
        let mut mreg = Vec::new();
        mreg.extend_from_slice(&0x8000_0000u64.to_be_bytes());
        mreg.extend_from_slice(&(512u64 * 1024 * 1024).to_be_bytes());
        push_prop(&mut st, s_reg, &mreg);
        push_end(&mut st);

        push_begin(&mut st, "cpus");
        push_prop(&mut st, s_tb, &10_000_000u32.to_be_bytes());
        push_begin(&mut st, "cpu@0");
        push_prop(&mut st, s_dt, b"cpu\0");
        push_prop(&mut st, s_reg, &0u32.to_be_bytes());
        push_end(&mut st);
        push_begin(&mut st, "cpu@1");
        push_prop(&mut st, s_dt, b"cpu\0");
        push_prop(&mut st, s_reg, &1u32.to_be_bytes());
        push_end(&mut st);
        push_end(&mut st);

        push_begin(&mut st, "chosen");
        push_prop(&mut st, s_ba, b"r20.mode=smoke\0");
        push_prop(&mut st, s_is, &0x9020_0000u64.to_be_bytes());
        push_prop(&mut st, s_ie, &0x9040_0000u64.to_be_bytes());
        push_end(&mut st);

        push_begin(&mut st, "rtc@101000");
        push_prop(&mut st, s_comp, b"google,goldfish-rtc\0");
        let mut rreg = Vec::new();
        rreg.extend_from_slice(&0x0010_1000u64.to_be_bytes());
        rreg.extend_from_slice(&0x1000u64.to_be_bytes());
        push_prop(&mut st, s_reg, &rreg);
        push_end(&mut st);

        push_end(&mut st);
        push_u32(&mut st, 9);

        let off_rsv = 40u32;
        let off_st = off_rsv + 16;
        let sz_st = st.len() as u32;
        let off_str = off_st + sz_st;
        let sz_str = strings.len() as u32;
        let total = off_str + sz_str;
        let mut blob = Vec::new();
        push_u32(&mut blob, FDT_MAGIC);
        push_u32(&mut blob, total);
        push_u32(&mut blob, off_st);
        push_u32(&mut blob, off_str);
        push_u32(&mut blob, off_rsv);
        push_u32(&mut blob, 17);
        push_u32(&mut blob, 16);
        push_u32(&mut blob, 0);
        push_u32(&mut blob, sz_str);
        push_u32(&mut blob, sz_st);
        blob.extend_from_slice(&[0u8; 16]);
        blob.extend_from_slice(&st);
        blob.extend_from_slice(&strings);

        let fdt = Fdt::from_bytes(&blob).unwrap();
        let mut bi = BootInfo::empty(ArchKind::Riscv64);
        let plat = boot::populate_boot_info_from_fdt(
            &mut bi,
            &fdt,
            0,
            PhysAddr::new(0x8020_0000),
            PhysAddr::new(0x8030_0000),
            PhysAddr::new(0x8700_0000),
        );
        assert_eq!(plat.timebase_hz, 10_000_000);
        assert_eq!(plat.hart_count, 2);
        assert_eq!(plat.rtc_pa, Some(0x0010_1000));
        assert_eq!(bi.cpu_count, 2);
        assert_eq!(bi.cmdline_str(), "r20.mode=smoke");
        assert_eq!(bi.initramfs_pa, PhysAddr::new(0x9020_0000));
        assert_eq!(bi.initramfs_len, 0x20_0000);

        // Verify all emitted regions are non-overlapping!
        let regs = bi.regions();
        assert!(regs.iter().any(|r| r.kind == MemRegionKind::Reserved && r.base.as_u64() == 0x8000_0000));
        assert!(regs.iter().any(|r| r.kind == MemRegionKind::Kernel && r.base.as_u64() == 0x8020_0000));
        assert!(regs.iter().any(|r| r.kind == MemRegionKind::Initramfs && r.base.as_u64() == 0x9020_0000));
        assert!(regs.iter().any(|r| r.kind == MemRegionKind::Dtb && r.base.as_u64() == 0x8700_0000));
        for i in 0..regs.len() {
            for j in (i + 1)..regs.len() {
                let a = regs[i];
                let b = regs[j];
                let overlap = a.base.as_u64() < b.end().as_u64() && b.base.as_u64() < a.end().as_u64();
                assert!(!overlap, "BootInfo regions overlap: {:?} vs {:?}", a, b);
            }
        }
    }

    #[test]
    fn test_goldfish_rtc_conversion_and_cmdline_epoch() {
        // 2026-12-20T00:00:00.123456789Z = 1_797_724_800s + 123_456_789ns
        let expected_sec: u64 = 1_797_724_800;
        let expected_nsec: u64 = 123_456_789;
        let ns: u64 = expected_sec * 1_000_000_000 + expected_nsec;
        let lo = (ns & 0xFFFF_FFFF) as u32;
        let hi = (ns >> 32) as u32;
        assert_eq!(plic::combine_goldfish_rtc_ns(lo, hi), ns);
        assert_eq!(
            plic::goldfish_ns_to_timespec(ns),
            (expected_sec as i64, expected_nsec as i64)
        );

        assert_eq!(
            plic::parse_cmdline_epoch("r20.mode=smoke r20.epoch=1797724800 r20.net=1"),
            Some(1_797_724_800)
        );
        assert_eq!(plic::parse_cmdline_epoch("r20.epoch=100"), None);
        assert_eq!(plic::parse_cmdline_epoch("r20.mode=smoke"), None);

        // On host (no MMIO RTC), cmdline override wins, else FALLBACK_EPOCH_SEC.
        assert_eq!(
            plic::read_wall_clock_timespec("r20.epoch=1797724800"),
            (1_797_724_800, 0)
        );
        assert_eq!(
            plic::read_wall_clock_timespec("r20.mode=smoke"),
            (plic::FALLBACK_EPOCH_SEC, 0)
        );
    }

    #[test]
    fn test_siginfo_fault_and_kill_abi_layout() {
        use r20_core::sched_iface::sig;

        let mut frame = trap::RiscvTrapFrame::new_user(
            VirtAddr::new(0x0040_1234),
            VirtAddr::new(0x3F_7FFF_F000),
            0,
        );
        frame.scause = trap::EXC_STORE_PAGE_FAULT;
        frame.stval = 0x0000_003E_DEAD_BEE0;

        // 1. Scheduler-captured SEGV_ACCERR overrides frame fallback cleanly.
        let info = trap::build_siginfo(
            &frame,
            sig::SIGSEGV,
            Some((sig::SIGSEGV, trap::SEGV_ACCERR, 0x0000_003E_DEAD_BEE0, 7, 0)),
        );
        assert_eq!(info.si_signo, sig::SIGSEGV as i32);
        assert_eq!(info.si_code, trap::SEGV_ACCERR);
        assert_eq!(info.addr(), 0x0000_003E_DEAD_BEE0);
        // Verify raw Linux 64-bit ABI byte offset 16..24 holds little-endian si_addr.
        let raw = unsafe {
            core::slice::from_raw_parts(
                &info as *const trap::SigInfo as *const u8,
                core::mem::size_of::<trap::SigInfo>(),
            )
        };
        assert_eq!(
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            0x0000_003E_DEAD_BEE0
        );

        // 2. Fallback from synchronous page-fault frame when scheduler carries no fault info.
        let fb = trap::build_siginfo(&frame, sig::SIGSEGV, None);
        assert_eq!(fb.si_signo, sig::SIGSEGV as i32);
        assert_eq!(fb.si_code, trap::SEGV_MAPERR);
        assert_eq!(fb.addr(), 0x0000_003E_DEAD_BEE0);

        // 3. SIGILL reports faulting PC (sepc), not illegal opcode encoding (stval).
        frame.scause = trap::EXC_ILLEGAL_INST;
        frame.stval = 0xFFFF_FFFF;
        let ill = trap::build_siginfo(&frame, sig::SIGILL, None);
        assert_eq!(ill.si_code, trap::ILL_ILLOPC);
        assert_eq!(ill.addr(), 0x0040_1234);

        // 4. Non-fault ECALL + kill(SIGSEGV) must not fabricate fault si_addr.
        frame.scause = trap::EXC_ECALL_U;
        frame.stval = 0xDEAD_BEEF;
        let kill_info = trap::build_siginfo(
            &frame,
            sig::SIGSEGV,
            Some((sig::SIGSEGV, trap::SI_USER, 0, 42, 1000)),
        );
        assert_eq!(kill_info.si_code, trap::SI_USER);
        assert_eq!(kill_info.sender(), (42, 1000));
    }
}
