//! R20 AArch64 architecture HAL backend for QEMU `virt -cpu cortex-a57` (`aarch64-unknown-none`).
//!
//! Zero external dependencies; provides:
//! - [`boot`]: ARM64 Linux Image header, EL3/EL2->EL1 drop, 4-level 48-bit `TTBR0`/`TTBR1`
//!   paging with 2 MiB RAM/MMIO blocks, FDT parsing into `BootInfo`, and `r20_kernel_main` handoff.
//! - [`mm`]: 4-level 48-bit [`Aarch64PageTable`] implementing `PageTableOps` (4 KiB + 2 MiB L2
//!   blocks, Break-Before-Make `split_2m`, `tlbi vae1is` inner-shareable TLB invalidation).
//! - [`trap`]: 2 KiB-aligned EL1 exception vector table, `SVC #0` syscall dispatch, page-fault
//!   dispatch + `__ex_table` safe usercopy (`ldtr`/`sttr`), `switch_context`, `enter_user` (`ERET`),
//!   and Linux aarch64 signal frame / `rt_sigreturn` helpers.
//! - [`gic`] & [`smp`]: PL011 UART (`0x0900_0000`), GICv2 (`GICD 0x0800_0000`, `GICC 0x0801_0000`,
//!   SGI IPIs via `GICD_SGIR`), ARM Generic Timer (`CNTPCT_EL0`/`CNTFRQ_EL0`/`CNTP_TVAL_EL0`),
//!   PSCI `CPU_ON` (`0xC4000003`) SMP bring-up, `TPIDR_EL1` Per-CPU, and PSCI `SYSTEM_OFF` (`0x84000008`).
//! - [`vdso`]: Embedded 4 KiB AArch64 ELF64 vDSO implementing zero-trap `clock_gettime`
//!   (`CNTVCT_EL0`), `gettimeofday`, `clock_getres`, `getcpu` (`TPIDRRO_EL0`), and `rt_sigreturn`.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod boot;
pub mod gic;
pub mod mm;
pub mod smp;
pub mod trap;
pub mod vdso;

use alloc::boxed::Box;

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::SysResult;
use r20_core::hal::{ArchHalOps, ArchKind, PageTableOps};
use r20_core::services::KernelServices;

pub use mm::Aarch64PageTable;
pub use trap::{
    build_rt_sigframe_with_info, decode_fpsimd_from_sigcontext, encode_fpsimd_into_sigcontext,
    enter_user, enter_user_regs, enter_user_with_kstack, infer_fault_siginfo, restore_fpsimd,
    restore_signal_frame, save_fpsimd, setup_signal_frame, setup_signal_frame_with_info,
    switch_context, Aarch64TrapFrame, CpuContext, FpSimdState, RtSigFrame, SigInfo, FPSIMD_MAGIC,
};
pub use vdso::{lookup_vdso_symbol, vdso_code_pa, vdso_image, vdso_vvar_pa, VDSO_OFFSETS};

/// Higher-Half Direct Map (`TTBR1_EL1`) base virtual address matching `ld/aarch64/ldscript.ld`.
pub const HHDM_OFFSET: u64 = 0xFFFF_8000_0000_0000;
/// Kernel physical load address (`0x4000_0000 + 0x80000`).
pub const PHYS_BASE: u64 = 0x4008_0000;
/// Kernel virtual link address (`HHDM_OFFSET + PHYS_BASE`).
pub const VIRT_BASE: u64 = HHDM_OFFSET + PHYS_BASE;

#[inline]
pub const fn phys_to_virt(pa: PhysAddr) -> VirtAddr {
    pa.to_virt(HHDM_OFFSET)
}

#[inline]
pub const fn virt_to_phys(va: VirtAddr) -> PhysAddr {
    va.to_phys(HHDM_OFFSET)
}

/// Singleton AArch64 implementation of [`ArchHalOps`].
pub struct Aarch64Hal;

pub static HAL: Aarch64Hal = Aarch64Hal;

impl ArchHalOps for Aarch64Hal {
    #[inline]
    fn arch(&self) -> ArchKind {
        ArchKind::Aarch64
    }

    #[inline]
    fn console_putc(&self, ch: u8) {
        gic::pl011_putc(ch);
    }

    #[inline]
    fn console_getc(&self) -> Option<u8> {
        gic::pl011_getc()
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
        smp::irq_save_disable()
    }

    #[inline]
    fn irq_restore(&self, flags: usize) {
        smp::irq_restore(flags);
    }

    #[inline]
    fn irq_enable(&self) {
        smp::irq_enable();
    }

    #[inline]
    fn ticks(&self) -> u64 {
        gic::read_cntpct()
    }

    #[inline]
    fn ticks_per_sec(&self) -> u64 {
        gic::ticks_per_sec()
    }

    #[inline]
    fn set_timer_ns(&self, delta_ns: u64) {
        gic::set_timer_ns(delta_ns);
    }

    #[inline]
    fn send_ipi(&self, target_cpu: usize, vector: u32) {
        gic::send_ipi(target_cpu, vector);
    }

    #[inline]
    fn remote_tlb_flush(&self, cpu_mask: u64, va: VirtAddr, len: usize) {
        mm::remote_tlb_flush(cpu_mask, va, len);
    }

    #[inline]
    fn start_cpu(&self, cpu_id: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()> {
        smp::start_cpu(cpu_id, entry_pa, stack_top)
    }

    #[inline]
    fn poweroff(&self) -> ! {
        smp::psci_system_off()
    }

    #[inline]
    fn halt(&self) {
        smp::halt_cpu();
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

    #[inline]
    fn new_user_page_table(&self) -> SysResult<Box<dyn PageTableOps>> {
        mm::Aarch64PageTable::new_user_boxed()
    }

    #[inline]
    fn set_user_tls(&self, tls: usize) {
        smp::set_user_tls(tls);
    }

    #[inline]
    fn activate_page_table_root(&self, root_pa: PhysAddr) -> bool {
        mm::write_ttbr0(root_pa);
        true
    }

    #[inline]
    fn flush_local_tlb_all(&self) {
        mm::tlbi_vmalle1is();
    }
}

/// Optional early initialization hook (idempotent if already initialized by `aarch64_boot_main`).
pub fn init_early() {
    trap::install_vectors();
    gic::pl011_init();
    let _ = KernelServices::register_hal(&HAL);
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use r20_core::addr::{PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE};
    use r20_core::elf::{Elf64File, EM_AARCH64, ET_DYN, PT_DYNAMIC, PT_LOAD};
    use r20_core::errno::Errno;
    use r20_core::fdt::{Fdt, FDT_MAGIC};
    use r20_core::hal::{ArchKind, BootInfo, MemRegionKind, PageTableOps, TrapFrame};
    use r20_core::sched_iface::SignalSet;

    use crate::boot::populate_boot_info_from_fdt;
    use crate::gic::{encode_sgir, ns_to_ticks};
    use crate::mm::{decode_pte_flags, encode_pte_2m, encode_pte_4k, Aarch64PageTable};
    use crate::smp::{psci_conduit, PsciConduit};
    use crate::trap::{
        apply_rt_sigframe, build_rt_sigframe, decode_page_fault, validate_user_range,
        Aarch64TrapFrame, EC_DABT_EL0, EC_IABT_EL0, USER_VA_LIMIT,
    };
    use crate::vdso::{lookup_vdso_symbol, vdso_image, VDSO_OFFSETS, VDSO_SIZE};

    #[test]
    fn test_pte_flag_encoding_roundtrip() {
        let user_rwx = PageFlags::USER_RWX | PageFlags::COW | PageFlags::DIRTY;
        let pte = encode_pte_4k(PhysAddr::new(0x4123_4000), user_rwx);
        let decoded = decode_pte_flags(pte, false);
        assert!(decoded.contains(PageFlags::PRESENT));
        assert!(decoded.contains(PageFlags::USER));
        assert!(decoded.contains(PageFlags::WRITE));
        assert!(decoded.contains(PageFlags::EXEC));
        assert!(decoded.contains(PageFlags::COW));
        assert!(decoded.contains(PageFlags::DIRTY));
        // Hardware PXN MUST always be set on user pages.
        assert_ne!(pte & crate::mm::PTE_PXN, 0);
        // UXN must be 0 because EXEC is set.
        assert_eq!(pte & crate::mm::PTE_UXN, 0);

        let mmio = PageFlags::KERNEL_MMIO;
        let pte_dev = encode_pte_2m(PhysAddr::new(0x0800_0000), mmio);
        let dec_dev = decode_pte_flags(pte_dev, true);
        assert!(dec_dev.contains(PageFlags::DEVICE));
        assert!(dec_dev.contains(PageFlags::HUGE));
        assert!(dec_dev.contains(PageFlags::GLOBAL));
        assert!(!dec_dev.contains(PageFlags::USER));
        assert!(!dec_dev.contains(PageFlags::EXEC));
        assert_ne!(pte_dev & crate::mm::PTE_PXN, 0);
        assert_ne!(pte_dev & crate::mm::PTE_UXN, 0);
    }

    #[test]
    fn test_page_table_4k_2m_split_protect_unmap() {
        let mut pt = Aarch64PageTable::new_user().expect("alloc user page table");

        // 1. 4 KiB map, translate, protect, unmap.
        let va4k = VirtAddr::new(0x0000_0000_0040_1000);
        let pa4k = PhysAddr::new(0x0000_0000_4200_1000);
        pt.map_4k(va4k, pa4k, PageFlags::USER_RW).unwrap();
        let (tr_pa, tr_fl) = pt.translate(VirtAddr::new(va4k.as_u64() + 0x123)).unwrap();
        assert_eq!(tr_pa, PhysAddr::new(pa4k.as_u64() + 0x123));
        assert!(tr_fl.contains(PageFlags::USER_RW));
        assert!(!tr_fl.contains(PageFlags::EXEC));

        // Unaligned rejected.
        assert_eq!(
            pt.map_4k(VirtAddr::new(0x1001), pa4k, PageFlags::USER_RO),
            Err(Errno::EINVAL)
        );
        // Kernel VA rejected in user table.
        assert_eq!(
            pt.map_4k(VirtAddr::new(0xFFFF_8000_4000_0000), pa4k, PageFlags::KERNEL_RW),
            Err(Errno::EINVAL)
        );

        // Protect to RO + COW, then PROT_NONE, then restore RX.
        pt.protect(va4k, PAGE_SIZE, PageFlags::USER_RO | PageFlags::COW)
            .unwrap();
        let (_, fl2) = pt.translate(va4k).unwrap();
        assert!(!fl2.contains(PageFlags::WRITE));
        assert!(fl2.contains(PageFlags::COW));

        pt.protect(va4k, PAGE_SIZE, PageFlags::USER).unwrap(); // PROT_NONE (no PRESENT)
        assert!(pt.translate(va4k).is_none());

        pt.protect(va4k, PAGE_SIZE, PageFlags::USER_RX).unwrap();
        let (tr_pa2, fl3) = pt.translate(va4k).unwrap();
        assert_eq!(tr_pa2, pa4k);
        assert!(fl3.contains(PageFlags::EXEC));
        assert!(!fl3.contains(PageFlags::WRITE));

        assert_eq!(pt.unmap_4k(va4k), Ok(pa4k));
        assert!(pt.translate(va4k).is_none());
        assert_eq!(pt.unmap_4k(va4k), Err(Errno::ENOENT));

        // 2. 2 MiB huge page map, partial protect (auto-splits!), verify all 512 sub-pages.
        let va2m = VirtAddr::new(0x0000_0000_1000_0000);
        let pa2m = PhysAddr::new(0x0000_0000_4400_0000);
        pt.map_2m(va2m, pa2m, PageFlags::USER_RW).unwrap();
        let (hp_pa, hp_fl) = pt.translate(VirtAddr::new(va2m.as_u64() + 0x12_3456)).unwrap();
        assert_eq!(hp_pa, PhysAddr::new(pa2m.as_u64() + 0x12_3456));
        assert!(hp_fl.contains(PageFlags::HUGE));
        assert!(hp_fl.contains(PageFlags::WRITE));

        // Protect just one 4 KiB page inside the 2 MiB block -> forces `split_2m`.
        let sub_va = VirtAddr::new(va2m.as_u64() + 7 * PAGE_SIZE as u64);
        pt.protect(sub_va, PAGE_SIZE, PageFlags::USER_RO | PageFlags::COW)
            .unwrap();

        let (p0, f0) = pt.translate(va2m).unwrap();
        assert_eq!(p0, pa2m);
        assert!(!f0.contains(PageFlags::HUGE));
        assert!(f0.contains(PageFlags::WRITE));

        let (p7, f7) = pt.translate(sub_va).unwrap();
        assert_eq!(p7, PhysAddr::new(pa2m.as_u64() + 7 * PAGE_SIZE as u64));
        assert!(!f7.contains(PageFlags::WRITE));
        assert!(f7.contains(PageFlags::COW));

        let (p511, f511) = pt
            .translate(VirtAddr::new(va2m.as_u64() + 511 * PAGE_SIZE as u64))
            .unwrap();
        assert_eq!(p511, PhysAddr::new(pa2m.as_u64() + 511 * PAGE_SIZE as u64));
        assert!(f511.contains(PageFlags::WRITE));

        // 3. Another 2 MiB block unmapped directly with `unmap_2m`.
        let va2m_b = VirtAddr::new(0x0000_0000_1020_0000);
        let pa2m_b = PhysAddr::new(0x0000_0000_4420_0000);
        pt.map_2m(va2m_b, pa2m_b, PageFlags::USER_RW).unwrap();
        assert_eq!(pt.unmap_2m(va2m_b), Ok(pa2m_b));
        assert!(pt.translate(va2m_b).is_none());
        assert_eq!(HUGE_PAGE_SIZE, 2 * 1024 * 1024);

        // 4. Regression (#74 #2): `map_4k` and `unmap_4k` on a `PROT_NONE` 2 MiB block must NOT
        //    overwrite/drop the other 511 `PROT_NONE` sub-pages!
        let va2m_pn = VirtAddr::new(0x0000_0000_1040_0000);
        let pa2m_pn = PhysAddr::new(0x0000_0000_4440_0000);
        pt.map_2m(va2m_pn, pa2m_pn, PageFlags::USER_RW).unwrap();
        pt.protect(va2m_pn, HUGE_PAGE_SIZE, PageFlags::USER).unwrap(); // PROT_NONE
        assert!(pt.translate(va2m_pn).is_none());
        // `unmap_4k` on a PROT_NONE 2M block rejects with EINVAL (must split first).
        assert_eq!(pt.unmap_4k(va2m_pn), Err(Errno::EINVAL));
        // `map_4k` on page 3 auto-splits the PROT_NONE 2M block, replacing only page 3.
        let va_p3 = VirtAddr::new(va2m_pn.as_u64() + 3 * PAGE_SIZE as u64);
        let pa_p3_new = PhysAddr::new(0x0000_0000_4500_3000);
        pt.map_4k(va_p3, pa_p3_new, PageFlags::USER_RX).unwrap();
        assert_eq!(pt.translate(va_p3).unwrap().0, pa_p3_new);
        assert!(pt.translate(va2m_pn).is_none()); // page 0 still PROT_NONE
        // Restoring page 0 & page 511 back to USER_RO must recover their exact original PAs!
        pt.protect(va2m_pn, PAGE_SIZE, PageFlags::USER_RO).unwrap();
        let va_p511 = VirtAddr::new(va2m_pn.as_u64() + 511 * PAGE_SIZE as u64);
        pt.protect(va_p511, PAGE_SIZE, PageFlags::USER_RO).unwrap();
        assert_eq!(pt.translate(va2m_pn).unwrap().0, pa2m_pn);
        assert_eq!(
            pt.translate(va_p511).unwrap().0,
            PhysAddr::new(pa2m_pn.as_u64() + 511 * PAGE_SIZE as u64)
        );

        // 5. `map_2m` rejects live 4 KiB pages with EEXIST, then reclaims empty L3 once unmapped.
        let va2m_re = VirtAddr::new(0x0000_0000_1080_0000);
        let pa2m_re = PhysAddr::new(0x0000_0000_4600_0000);
        let sub_re = VirtAddr::new(va2m_re.as_u64() + 2 * PAGE_SIZE as u64);
        pt.map_4k(sub_re, PhysAddr::new(0x0000_0000_4600_2000), PageFlags::USER_RW)
            .unwrap();
        assert_eq!(pt.map_2m(va2m_re, pa2m_re, PageFlags::USER_RW), Err(Errno::EEXIST));
        assert_eq!(pt.unmap_4k(sub_re), Ok(PhysAddr::new(0x0000_0000_4600_2000)));
        pt.map_2m(va2m_re, pa2m_re, PageFlags::USER_RW).unwrap();
        assert_eq!(pt.translate(va2m_re).unwrap().0, pa2m_re);
        assert_eq!(pt.unmap_2m(va2m_re), Ok(pa2m_re));
    }

    #[test]
    fn test_vdso_elf64_and_symbols() {
        let img = vdso_image();
        assert_eq!(img.len(), VDSO_SIZE);

        let elf = Elf64File::parse(img).expect("valid ELF64 vDSO");
        assert_eq!(elf.header().e_type, ET_DYN);
        assert_eq!(elf.header().e_machine, EM_AARCH64);
        assert!(elf.is_pie());

        let phdrs: Vec<_> = elf.phdrs().collect();
        assert_eq!(phdrs.len(), 2);
        assert_eq!(phdrs[0].p_type, PT_LOAD);
        assert_eq!(phdrs[1].p_type, PT_DYNAMIC);

        assert_eq!(
            lookup_vdso_symbol("__kernel_clock_gettime"),
            Some(VDSO_OFFSETS.clock_gettime)
        );
        assert_eq!(
            lookup_vdso_symbol("__vdso_clock_gettime"),
            Some(VDSO_OFFSETS.clock_gettime)
        );
        assert_eq!(
            lookup_vdso_symbol("__kernel_gettimeofday"),
            Some(VDSO_OFFSETS.gettimeofday)
        );
        assert_eq!(
            lookup_vdso_symbol("__vdso_gettimeofday"),
            Some(VDSO_OFFSETS.gettimeofday)
        );
        assert_eq!(
            lookup_vdso_symbol("__kernel_clock_getres"),
            Some(VDSO_OFFSETS.clock_getres)
        );
        assert_eq!(lookup_vdso_symbol("__vdso_getcpu"), Some(VDSO_OFFSETS.getcpu));
        assert_eq!(lookup_vdso_symbol("__kernel_getcpu"), Some(VDSO_OFFSETS.getcpu));
        assert_eq!(
            lookup_vdso_symbol("__kernel_rt_sigreturn"),
            Some(VDSO_OFFSETS.rt_sigreturn)
        );
        assert_eq!(lookup_vdso_symbol("__nonexistent"), None);

        // Verify `ADRP x9, #-4096` (0xF0FF_FFE9) is present in clock_gettime.
        let cg_slice = &img[VDSO_OFFSETS.clock_gettime..VDSO_OFFSETS.clock_gettime + VDSO_OFFSETS.clock_gettime_size];
        let mut found_adrp = false;
        let mut found_cntvct = false;
        for chunk in cg_slice.chunks_exact(4) {
            let insn = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if insn == 0xF0FF_FFE9 {
                found_adrp = true;
            }
            if insn == 0xD53B_E04F {
                // mrs x15, cntvct_el0
                found_cntvct = true;
            }
        }
        assert!(found_adrp, "clock_gettime must address vvar via PC-relative adrp -4096");
        assert!(found_cntvct, "clock_gettime must read cntvct_el0");

        // Regression (#74 #5): clock_getres validates clk_id and forwards invalid/cputime clocks
        // to `__NR_clock_getres` (114 = 0x72 -> `mov x8, #114` = 0xD280_0E48).
        let res_slice = &img[VDSO_OFFSETS.clock_getres
            ..VDSO_OFFSETS.clock_getres + VDSO_OFFSETS.clock_getres_size];
        let found_nr_getres = res_slice.chunks_exact(4).any(|c| {
            u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0xD280_0E48
        });
        assert!(
            found_nr_getres,
            "clock_getres must forward unsupported/invalid clk_id to __NR_clock_getres (114)"
        );
    }

    #[test]
    fn test_trap_frame_esr_and_signal_frame_sanitization() {
        let mut tf = Aarch64TrapFrame::new_user(
            VirtAddr::new(0x0040_1234),
            VirtAddr::new(0x0000_7FFF_F000),
            0x0000_7000_1234,
        );
        tf.x[8] = 64; // __NR_write
        tf.x[0] = 1;
        tf.x[1] = 0x5000;
        tf.x[2] = 12;
        assert_eq!(tf.syscall_nr(), 64);
        assert_eq!(tf.args()[..3], [1, 0x5000, 12]);
        assert!(tf.is_user());
        tf.set_ret(12);
        assert_eq!(tf.ret(), 12);

        // Page-fault ESR decoding: EL0 write permission fault (DFSC = 0x0F, WnR = 1).
        let esr_wr_perm = (EC_DABT_EL0 << 26) | (1 << 6) | 0x0F;
        let pf = decode_page_fault(esr_wr_perm, 0x0040_5000, true);
        assert!(pf.is_write);
        assert!(!pf.is_exec);
        assert!(pf.is_user);
        assert!(pf.is_present);

        // EL0 exec translation fault (IFSC = 0x07).
        let esr_exec_tf = (EC_IABT_EL0 << 26) | 0x07;
        let pf2 = decode_page_fault(esr_exec_tf, 0x0040_9000, true);
        assert!(!pf2.is_write);
        assert!(pf2.is_exec);
        assert!(!pf2.is_present);

        // User range bounds checks.
        assert!(validate_user_range(VirtAddr::new(0x1000), 4096));
        assert!(!validate_user_range(VirtAddr::ZERO, 1));
        assert!(!validate_user_range(VirtAddr::new(USER_VA_LIMIT), 1));
        assert!(!validate_user_range(VirtAddr::new(USER_VA_LIMIT - 8), 16));
        assert!(validate_user_range(VirtAddr::ZERO, 0));

        // Signal frame round-trip + privilege escalation attempt sanitization.
        tf.spsr = 0x6000_0000; // NZCV flags only
        let mask = SignalSet::from_sig(15);
        let mut rt = build_rt_sigframe(&tf, 10, mask);
        // Simulate malicious userspace trying to forge EL1h (0x5) + masked DAIF (0x3C0) in ucontext!
        rt.uc.uc_mcontext.pstate = 0xA000_03C5;
        let mut restored = Aarch64TrapFrame::default();
        let restored_mask = apply_rt_sigframe(&mut restored, &rt);
        assert_eq!(restored_mask, mask);
        assert_eq!(restored.elr, tf.elr);
        assert_eq!(restored.sp, tf.sp);
        assert_eq!(restored.x[8], 64);
        assert_eq!(restored.spsr, 0xA000_0000); // ONLY NZCV preserved; EL0t + DAIF=0 enforced!
        assert!(restored.is_user());

        // Regression (#67): `TrapFrame::as_any_mut()` downcasts to `&mut Aarch64TrapFrame`.
        let dyn_frame: &mut dyn TrapFrame = &mut restored;
        let concrete = dyn_frame
            .as_any_mut()
            .expect("as_any_mut")
            .downcast_mut::<Aarch64TrapFrame>()
            .expect("downcast Aarch64TrapFrame");
        assert_eq!(concrete.x[8], 64);

        // Regression (#74 #4): Linux `fpsimd_context` (`FPSIMD_MAGIC`) round-trip inside `RtSigFrame`.
        let mut fp = crate::FpSimdState::ZERO;
        fp.fpsr = 0x0000_001F;
        fp.fpcr = 0x0100_0000;
        for i in 0..32 {
            fp.vregs[i] = ((i as u128) << 64) | (0xCAFE_BABE_0000_0000u128 + i as u128);
        }
        crate::encode_fpsimd_into_sigcontext(&mut rt.uc.uc_mcontext, &fp);
        let decoded_fp =
            crate::decode_fpsimd_from_sigcontext(&rt.uc.uc_mcontext).expect("fpsimd_context");
        assert_eq!(decoded_fp, fp);

        // Stage 3 (#187): SA_SIGINFO `si_signo`/`si_code`/`si_addr` & `si_pid`/`si_uid` checks.
        let mut fault_tf = Aarch64TrapFrame::new_user(
            VirtAddr::new(0x0040_1234),
            VirtAddr::new(0x0000_7FFF_F000),
            0,
        );
        // 1) Translation fault (unmapped page) -> SEGV_MAPERR + si_addr == FAR_EL1
        fault_tf.esr = (EC_DABT_EL0 << 26) | 0x07;
        fault_tf.far = 0x0000_0000_00DE_AD00;
        let segv_map = build_rt_sigframe(&fault_tf, r20_core::sched_iface::sig::SIGSEGV, mask);
        assert_eq!(segv_map.info.si_signo, 11);
        assert_eq!(segv_map.info.si_code, crate::trap::SEGV_MAPERR);
        assert_eq!(segv_map.info.fault_addr(), 0x0000_0000_00DE_AD00);
        assert_eq!(segv_map.uc.uc_mcontext.fault_address, 0x0000_0000_00DE_AD00);

        // 2) Permission fault (write to RO page) -> SEGV_ACCERR + si_addr == FAR_EL1
        fault_tf.esr = (EC_DABT_EL0 << 26) | (1 << 6) | 0x0F;
        fault_tf.far = 0x0000_0000_00BA_D000;
        let segv_acc = build_rt_sigframe(&fault_tf, r20_core::sched_iface::sig::SIGSEGV, mask);
        assert_eq!(segv_acc.info.si_code, crate::trap::SEGV_ACCERR);
        assert_eq!(segv_acc.info.fault_addr(), 0x0000_0000_00BA_D000);

        // 3) User-sent signal (`kill`) -> SI_USER + (si_pid, si_uid)
        let usr_rt = crate::trap::build_rt_sigframe_with_info(
            &fault_tf,
            r20_core::sched_iface::sig::SIGUSR1,
            mask,
            crate::trap::SI_USER,
            0,
            42,
            1000,
        );
        assert_eq!(usr_rt.info.si_signo, 10);
        assert_eq!(usr_rt.info.si_code, crate::trap::SI_USER);
        assert_eq!(usr_rt.info.kill_sender(), (42, 1000));
    }

    #[test]
    fn test_gic_timer_and_fdt_boot_info() {
        assert_eq!(encode_sgir(0b0010, 1), 0x0002_0001);
        assert_eq!(ns_to_ticks(10_000_000, 62_500_000), 625_000);
        assert_eq!(ns_to_ticks(0, 62_500_000), 1);

        // Stage 2 (#187): PL031 RTC epoch validation.
        assert_eq!(crate::gic::parse_pl031_epoch(0), None);
        assert_eq!(crate::gic::parse_pl031_epoch(1_699_999_999), None);
        assert_eq!(
            crate::gic::parse_pl031_epoch(1_767_225_600),
            Some(1_767_225_600)
        );
        assert_eq!(
            crate::gic::parse_pl031_epoch(1_797_700_000),
            Some(1_797_700_000)
        );

        // Build synthetic QEMU-virt-like FDT with 2 CPUs, RAM, initrd, bootargs, and `/psci`.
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
        let s_ba = add_str("bootargs");
        let s_is = add_str("linux,initrd-start");
        let s_ie = add_str("linux,initrd-end");
        let s_method = add_str("method");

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
        let push_prop = |v: &mut Vec<u8>, nameoff: u32, val: &[u8]| {
            push_u32(v, 3);
            push_u32(v, val.len() as u32);
            push_u32(v, nameoff);
            v.extend_from_slice(val);
            while v.len() % 4 != 0 {
                v.push(0);
            }
        };
        let push_end = |v: &mut Vec<u8>| push_u32(v, 2);

        push_begin(&mut st, "");
        push_prop(&mut st, s_ac, &2u32.to_be_bytes());
        push_prop(&mut st, s_sc, &2u32.to_be_bytes());

        push_begin(&mut st, "memory@40000000");
        push_prop(&mut st, s_dt, b"memory\0");
        let mut mreg = Vec::new();
        mreg.extend_from_slice(&0x4000_0000u64.to_be_bytes());
        mreg.extend_from_slice(&(512u64 * 1024 * 1024).to_be_bytes());
        push_prop(&mut st, s_reg, &mreg);
        push_end(&mut st);

        push_begin(&mut st, "cpus");
        push_begin(&mut st, "cpu@0");
        push_prop(&mut st, s_dt, b"cpu\0");
        push_prop(&mut st, s_reg, &0u32.to_be_bytes());
        push_end(&mut st);
        push_begin(&mut st, "cpu@1");
        push_prop(&mut st, s_dt, b"cpu\0");
        push_prop(&mut st, s_reg, &1u32.to_be_bytes());
        push_end(&mut st);
        push_end(&mut st);

        push_begin(&mut st, "psci");
        push_prop(&mut st, s_method, b"hvc\0");
        push_end(&mut st);

        push_begin(&mut st, "chosen");
        push_prop(&mut st, s_ba, b"r20.mode=bringup\0");
        push_prop(&mut st, s_is, &0x4800_0000u64.to_be_bytes());
        push_prop(&mut st, s_ie, &0x4810_0000u64.to_be_bytes());
        push_end(&mut st);

        push_end(&mut st);
        push_u32(&mut st, 9);

        let off_rsv = 40u32;
        let off_st = off_rsv + 16;
        let off_str = off_st + st.len() as u32;
        let total = off_str + strings.len() as u32;

        let mut blob = Vec::new();
        push_u32(&mut blob, FDT_MAGIC);
        push_u32(&mut blob, total);
        push_u32(&mut blob, off_st);
        push_u32(&mut blob, off_str);
        push_u32(&mut blob, off_rsv);
        push_u32(&mut blob, 17);
        push_u32(&mut blob, 16);
        push_u32(&mut blob, 0);
        push_u32(&mut blob, strings.len() as u32);
        push_u32(&mut blob, st.len() as u32);
        blob.extend_from_slice(&[0u8; 16]);
        blob.extend_from_slice(&st);
        blob.extend_from_slice(&strings);

        let fdt = Fdt::from_bytes(&blob).expect("parse FDT");
        let mut bi = BootInfo::empty(ArchKind::Aarch64);
        populate_boot_info_from_fdt(&fdt, PhysAddr::new(0x4820_0000), &mut bi);

        assert_eq!(bi.cpu_count, 2);
        assert_eq!(bi.cmdline_str(), "r20.mode=bringup");
        assert_eq!(bi.initramfs_pa, PhysAddr::new(0x4800_0000));
        assert_eq!(bi.initramfs_len, 0x10_0000);
        assert_eq!(bi.regions()[0].kind, MemRegionKind::Usable);
        assert_eq!(bi.regions()[0].base, PhysAddr::new(0x4000_0000));
        assert_eq!(psci_conduit(), PsciConduit::Hvc);
    }
}
