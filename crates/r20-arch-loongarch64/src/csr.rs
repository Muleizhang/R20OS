//! LoongArch64 CSR, IOCSR, barrier, CPUCFG, and TLB instruction primitives.
//!
//! All `csrwr` instructions exchange the GPR with the CSR, so every Rust `asm!`
//! wrapper models the operand as `inout(reg)` to prevent register clobbering
//! under optimization.

#![allow(dead_code)]

// ---------------------------------------------------------------------------
// Direct Mapping Window (DMW) constants and physical/virtual offsets
// ---------------------------------------------------------------------------

/// Direct-mapped uncached MMIO window base (VSEG 8 via `CSR_DMW0`).
pub const DMW0_BASE: u64 = 0x8000_0000_0000_0000;
/// Direct-mapped cached physical RAM window base (VSEG 9 via `CSR_DMW1`, HHDM).
pub const DMW1_BASE: u64 = 0x9000_0000_0000_0000;
/// Mask to strip the top 4-bit VSEG from a DMW address to obtain the physical address.
pub const DMW_PA_MASK: u64 = 0x0FFF_FFFF_FFFF_FFFF;

/// `CSR_DMW0`: VSEG=8, PLV0=1, MAT=0 (Strongly-Ordered Uncached, MMIO).
pub const DMW0_VALUE: u64 = 0x8000_0000_0000_0001;
/// `CSR_DMW1`: VSEG=9, PLV0=1, MAT=1 (Coherent Cached, direct RAM / kernel text).
pub const DMW1_VALUE: u64 = 0x9000_0000_0000_0011;
/// Temporary identity window used strictly during the DA -> PG jump to VSEG 9.
pub const DMW2_IDENTITY_TEMP: u64 = 0x0000_0000_0000_0011;

/// Higher-Half Direct Map offset exported in `BootInfo::hhdm_offset` and `ArchHalOps`.
pub const HHDM_OFFSET: u64 = DMW1_BASE;

/// Convert a physical address to its cached VSEG 9 direct-map virtual address.
#[inline]
pub const fn phys_to_cached(pa: u64) -> u64 {
    DMW1_BASE | (pa & DMW_PA_MASK)
}

/// Convert a physical address to its uncached VSEG 8 MMIO virtual address.
#[inline]
pub const fn phys_to_uncached(pa: u64) -> u64 {
    DMW0_BASE | (pa & DMW_PA_MASK)
}

/// Strip a DMW VSEG prefix (`0x8...` or `0x9...`) to recover the physical address.
#[inline]
pub const fn dmw_to_phys(va: u64) -> u64 {
    va & DMW_PA_MASK
}

// ---------------------------------------------------------------------------
// CSR addresses
// ---------------------------------------------------------------------------

pub const CSR_CRMD: u32 = 0x00;
pub const CSR_PRMD: u32 = 0x01;
pub const CSR_EUEN: u32 = 0x02;
pub const CSR_MISC: u32 = 0x03;
pub const CSR_ECFG: u32 = 0x04;
pub const CSR_ESTAT: u32 = 0x05;
pub const CSR_ERA: u32 = 0x06;
pub const CSR_BADV: u32 = 0x07;
pub const CSR_BADI: u32 = 0x08;
pub const CSR_EENTRY: u32 = 0x0C;
pub const CSR_TLBIDX: u32 = 0x10;
pub const CSR_TLBEHI: u32 = 0x11;
pub const CSR_TLBELO0: u32 = 0x12;
pub const CSR_TLBELO1: u32 = 0x13;
pub const CSR_ASID: u32 = 0x18;
pub const CSR_PGDL: u32 = 0x19;
pub const CSR_PGDH: u32 = 0x1A;
pub const CSR_PGD: u32 = 0x1B;
pub const CSR_PWCL: u32 = 0x1C;
pub const CSR_PWCH: u32 = 0x1D;
pub const CSR_STLBPS: u32 = 0x1E;
pub const CSR_RVACFG: u32 = 0x1F;
pub const CSR_CPUID: u32 = 0x20;
pub const CSR_PRCFG1: u32 = 0x21;
pub const CSR_PRCFG2: u32 = 0x22;
pub const CSR_PRCFG3: u32 = 0x23;
pub const CSR_SAVE0: u32 = 0x30;
pub const CSR_SAVE1: u32 = 0x31;
pub const CSR_SAVE2: u32 = 0x32;
pub const CSR_SAVE3: u32 = 0x33;
pub const CSR_TID: u32 = 0x40;
pub const CSR_TCFG: u32 = 0x41;
pub const CSR_TVAL: u32 = 0x42;
pub const CSR_CNTC: u32 = 0x43;
pub const CSR_TICLR: u32 = 0x44;
pub const CSR_LLBCTL: u32 = 0x60;
pub const CSR_TLBRENTRY: u32 = 0x88;
pub const CSR_TLBRBADV: u32 = 0x89;
pub const CSR_TLBRERA: u32 = 0x8A;
pub const CSR_TLBRSAVE: u32 = 0x8B;
pub const CSR_TLBRELO0: u32 = 0x8C;
pub const CSR_TLBRELO1: u32 = 0x8D;
pub const CSR_TLBREHI: u32 = 0x8E;
pub const CSR_TLBRPRMD: u32 = 0x8F;
pub const CSR_DMW0: u32 = 0x180;
pub const CSR_DMW1: u32 = 0x181;
pub const CSR_DMW2: u32 = 0x182;
pub const CSR_DMW3: u32 = 0x183;

// ---------------------------------------------------------------------------
// CRMD / PRMD / EUEN / ECFG / ESTAT bitfields
// ---------------------------------------------------------------------------

pub const CRMD_PLV_MASK: u64 = 0x3;
pub const CRMD_PLV0: u64 = 0;
pub const CRMD_PLV3: u64 = 3;
pub const CRMD_IE: u64 = 1 << 2;
pub const CRMD_DA: u64 = 1 << 3;
pub const CRMD_PG: u64 = 1 << 4;
pub const CRMD_DATF_CC: u64 = 1 << 5;
pub const CRMD_DATM_CC: u64 = 1 << 7;
/// Paging enabled, PLV0, IE=0, DATF=CC, DATM=CC (`0xB0`).
pub const CRMD_PG_KERNEL: u64 = CRMD_PG | CRMD_DATF_CC | CRMD_DATM_CC;

pub const PRMD_PPLV_MASK: u64 = 0x3;
pub const PRMD_PPLV_USER: u64 = 3;
pub const PRMD_PIE: u64 = 1 << 2;
pub const PRMD_USER_INITIAL: u64 = PRMD_PPLV_USER | PRMD_PIE;

pub const EUEN_FPE: u64 = 1 << 0;
pub const EUEN_SXE: u64 = 1 << 1; // 128-bit LSX vector extension
pub const EUEN_ASXE: u64 = 1 << 2; // 256-bit LASX vector extension

// Interrupt status / enable bit positions (ESTAT.IS[12:0] / ECFG.LIE[12:0])
pub const IRQ_SWI0: u32 = 0;
pub const IRQ_SWI1: u32 = 1;
pub const IRQ_HWI0: u32 = 2;
pub const IRQ_HWI1: u32 = 3;
pub const IRQ_TI: u32 = 11;
pub const IRQ_IPI: u32 = 12;

pub const ECFG_LIE_MASK: u64 = 0x1FFF;
pub const ECFG_VS_MASK: u64 = 0x7 << 16;

// ESTAT.Ecode values (bits [21:16])
pub const ECODE_INT: u32 = 0x00; // Interrupt
pub const ECODE_PIL: u32 = 0x01; // Page Invalid for Load
pub const ECODE_PIS: u32 = 0x02; // Page Invalid for Store
pub const ECODE_PIF: u32 = 0x03; // Page Invalid for Fetch
pub const ECODE_PME: u32 = 0x04; // Page Modification Exception (write to D=0 / COW)
pub const ECODE_PNR: u32 = 0x05; // Page Non-Readable
pub const ECODE_PNX: u32 = 0x06; // Page Non-Executable
pub const ECODE_PPI: u32 = 0x07; // Page Privilege Illegal
pub const ECODE_ADE: u32 = 0x08; // Address Error (subcode 0=ADEF, 1=ADEM)
pub const ECODE_ALE: u32 = 0x09; // Address Alignment Fault
pub const ECODE_BCE: u32 = 0x0A; // Bound Check Exception
pub const ECODE_SYS: u32 = 0x0B; // Syscall instruction
pub const ECODE_BRK: u32 = 0x0C; // Breakpoint
pub const ECODE_INE: u32 = 0x0D; // Instruction Non-Existent
pub const ECODE_IPE: u32 = 0x0E; // Instruction Privilege Error
pub const ECODE_FPD: u32 = 0x0F; // Floating-Point Disabled
pub const ECODE_SXD: u32 = 0x10; // 128-bit LSX Disabled
pub const ECODE_ASXD: u32 = 0x11; // 256-bit LASX Disabled
pub const ECODE_FPE: u32 = 0x12; // Floating-Point Exception

// TCFG / TICLR bits
pub const TCFG_EN: u64 = 1 << 0;
pub const TCFG_PERIODIC: u64 = 1 << 1;
pub const TCFG_INITVAL_SHIFT: u32 = 2;
pub const TCFG_INITVAL_MAX: u64 = (1u64 << 46) - 1;
pub const TICLR_CLR: u64 = 1 << 0;

// ---------------------------------------------------------------------------
// IOCSR addresses (QEMU LoongArch64 virt)
// ---------------------------------------------------------------------------

pub const IOCSR_FEATURES: u32 = 0x0008;
pub const IOCSR_MISC_FUNC: u32 = 0x0420;
pub const IOCSR_MISC_FUNC_EXT_IOI_EN: u64 = 1u64 << 48;

pub const IOCSR_IPI_STATUS: u32 = 0x1000;
pub const IOCSR_IPI_ENABLE: u32 = 0x1004;
pub const IOCSR_IPI_SET: u32 = 0x1008;
pub const IOCSR_IPI_CLEAR: u32 = 0x100C;
pub const IOCSR_MBUF0: u32 = 0x1020;
pub const IOCSR_MBUF1: u32 = 0x1028;
pub const IOCSR_MBUF2: u32 = 0x1030;
pub const IOCSR_MBUF3: u32 = 0x1038;
pub const IOCSR_IPI_SEND: u32 = 0x1040;
pub const IOCSR_MBUF_SEND: u32 = 0x1048;

pub const IOCSR_SEND_BLOCKING: u64 = 1u64 << 31;
pub const IOCSR_SEND_CPU_SHIFT: u32 = 16;
pub const IOCSR_MBUF_DATA_SHIFT: u32 = 32;

// EIOINTC IOCSR base and registers
pub const EIOINTC_BASE: u32 = 0x1400;
pub const EIOINTC_NODETYPE0: u32 = EIOINTC_BASE + 0x000;
pub const EIOINTC_IPMAP0: u32 = EIOINTC_BASE + 0x0C0;
pub const EIOINTC_ENABLE0: u32 = EIOINTC_BASE + 0x200;
pub const EIOINTC_BOUNCE0: u32 = EIOINTC_BASE + 0x280;
pub const EIOINTC_ISR0: u32 = EIOINTC_BASE + 0x300;
pub const EIOINTC_COREISR0: u32 = EIOINTC_BASE + 0x400;
pub const EIOINTC_COREMAP0: u32 = EIOINTC_BASE + 0x800;

// ---------------------------------------------------------------------------
// Hardware CSR / IOCSR / instruction wrappers
// ---------------------------------------------------------------------------

#[cfg(target_arch = "loongarch64")]
mod hw {
    use core::arch::asm;

    #[inline(always)]
    pub unsafe fn csrrd<const CSR: u32>() -> u64 {
        let val: u64;
        asm!("csrrd {val}, {csr}", val = out(reg) val, csr = const CSR, options(nomem, nostack));
        val
    }

    #[inline(always)]
    pub unsafe fn csrwr<const CSR: u32>(mut val: u64) -> u64 {
        asm!(
            "csrwr {val}, {csr}",
            val = inout(reg) val,
            csr = const CSR,
            options(nostack)
        );
        val
    }

    #[inline(always)]
    pub unsafe fn iocsrrd_w(reg: u32) -> u32 {
        let val: u32;
        asm!("iocsrrd.w {val}, {reg}", val = out(reg) val, reg = in(reg) reg, options(nostack));
        val
    }

    #[inline(always)]
    pub unsafe fn iocsrrd_d(reg: u32) -> u64 {
        let val: u64;
        asm!("iocsrrd.d {val}, {reg}", val = out(reg) val, reg = in(reg) reg, options(nostack));
        val
    }

    #[inline(always)]
    pub unsafe fn iocsrwr_w(val: u32, reg: u32) {
        asm!("iocsrwr.w {val}, {reg}", val = in(reg) val, reg = in(reg) reg, options(nostack));
    }

    #[inline(always)]
    pub unsafe fn iocsrwr_d(val: u64, reg: u32) {
        asm!("iocsrwr.d {val}, {reg}", val = in(reg) val, reg = in(reg) reg, options(nostack));
    }

    #[inline(always)]
    pub fn cpucfg(idx: u32) -> u32 {
        let val: u32;
        unsafe {
            asm!("cpucfg {val}, {idx}", val = out(reg) val, idx = in(reg) idx, options(nomem, nostack));
        }
        val
    }

    #[inline(always)]
    pub fn rdtime_d() -> (u64, u32) {
        let counter: u64;
        let tid: u64;
        unsafe {
            asm!("rdtime.d {cnt}, {tid}", cnt = out(reg) counter, tid = out(reg) tid, options(nomem, nostack));
        }
        (counter, tid as u32)
    }

    #[inline(always)]
    pub fn dbar_full() {
        unsafe {
            asm!("dbar 0", options(nostack));
        }
    }

    #[inline(always)]
    pub fn dbar_acquire() {
        unsafe {
            // LoongArch64 ISA hint 0x14 = Acquire (Load -> Load/Store).
            asm!("dbar 0x14", options(nostack));
        }
    }

    #[inline(always)]
    pub fn dbar_release() {
        unsafe {
            // LoongArch64 ISA hint 0x12 = Release (Load/Store -> Store).
            asm!("dbar 0x12", options(nostack));
        }
    }

    #[inline(always)]
    pub fn ibar() {
        unsafe {
            asm!("dbar 0", "ibar 0", options(nostack));
        }
    }

    #[inline(always)]
    pub fn idle() {
        unsafe {
            asm!("idle 0", options(nomem, nostack));
        }
    }

    #[inline(always)]
    pub fn invtlb_all() {
        unsafe {
            asm!("invtlb 0x0, $zero, $zero", options(nostack));
        }
    }

    #[inline(always)]
    pub fn invtlb_all_nonglobal() {
        unsafe {
            asm!("invtlb 0x3, $zero, $zero", options(nostack));
        }
    }

    #[inline(always)]
    pub fn invtlb_asid(asid: u64) {
        unsafe {
            asm!("invtlb 0x4, {asid}, $zero", asid = in(reg) asid, options(nostack));
        }
    }

    #[inline(always)]
    pub fn invtlb_va_nonglobal(asid: u64, va: u64) {
        unsafe {
            asm!(
                "invtlb 0x5, {asid}, {va}",
                asid = in(reg) asid,
                va = in(reg) va,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub fn invtlb_va_all(asid: u64, va: u64) {
        unsafe {
            asm!(
                "invtlb 0x6, {asid}, {va}",
                asid = in(reg) asid,
                va = in(reg) va,
                options(nostack)
            );
        }
    }
}

#[cfg(not(target_arch = "loongarch64"))]
mod hw {
    #[inline(always)]
    pub unsafe fn csrrd<const CSR: u32>() -> u64 {
        0
    }
    #[inline(always)]
    pub unsafe fn csrwr<const CSR: u32>(_val: u64) -> u64 {
        0
    }
    #[inline(always)]
    pub unsafe fn iocsrrd_w(_reg: u32) -> u32 {
        0
    }
    #[inline(always)]
    pub unsafe fn iocsrrd_d(_reg: u32) -> u64 {
        0
    }
    #[inline(always)]
    pub unsafe fn iocsrwr_w(_val: u32, _reg: u32) {}
    #[inline(always)]
    pub unsafe fn iocsrwr_d(_val: u64, _reg: u32) {}
    #[inline(always)]
    pub fn cpucfg(_idx: u32) -> u32 {
        0
    }
    #[inline(always)]
    pub fn rdtime_d() -> (u64, u32) {
        (0, 0)
    }
    #[inline(always)]
    pub fn dbar_full() {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
    #[inline(always)]
    pub fn dbar_acquire() {
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
    }
    #[inline(always)]
    pub fn dbar_release() {
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
    }
    #[inline(always)]
    pub fn ibar() {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
    #[inline(always)]
    pub fn idle() {
        core::hint::spin_loop();
    }
    #[inline(always)]
    pub fn invtlb_all() {}
    #[inline(always)]
    pub fn invtlb_all_nonglobal() {}
    #[inline(always)]
    pub fn invtlb_asid(_asid: u64) {}
    #[inline(always)]
    pub fn invtlb_va_nonglobal(_asid: u64, _va: u64) {}
    #[inline(always)]
    pub fn invtlb_va_all(_asid: u64, _va: u64) {}
}

pub use hw::*;

// ---------------------------------------------------------------------------
// Typed CSR convenience accessors
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn read_crmd() -> u64 {
    unsafe { csrrd::<CSR_CRMD>() }
}

#[inline(always)]
pub fn write_crmd(val: u64) -> u64 {
    unsafe { csrwr::<CSR_CRMD>(val) }
}

#[inline(always)]
pub fn read_prmd() -> u64 {
    unsafe { csrrd::<CSR_PRMD>() }
}

#[inline(always)]
pub fn write_prmd(val: u64) -> u64 {
    unsafe { csrwr::<CSR_PRMD>(val) }
}

#[inline(always)]
pub fn read_ecfg() -> u64 {
    unsafe { csrrd::<CSR_ECFG>() }
}

#[inline(always)]
pub fn write_ecfg(val: u64) -> u64 {
    unsafe { csrwr::<CSR_ECFG>(val) }
}

#[inline(always)]
pub fn read_estat() -> u64 {
    unsafe { csrrd::<CSR_ESTAT>() }
}

#[inline(always)]
pub fn read_era() -> u64 {
    unsafe { csrrd::<CSR_ERA>() }
}

#[inline(always)]
pub fn write_era(val: u64) -> u64 {
    unsafe { csrwr::<CSR_ERA>(val) }
}

#[inline(always)]
pub fn read_badv() -> u64 {
    unsafe { csrrd::<CSR_BADV>() }
}

#[inline(always)]
pub fn read_asid() -> u64 {
    unsafe { csrrd::<CSR_ASID>() & 0x3FF }
}

#[inline(always)]
pub fn write_asid(asid: u64) {
    let cur = unsafe { csrrd::<CSR_ASID>() };
    unsafe {
        csrwr::<CSR_ASID>((cur & !0x3FF) | (asid & 0x3FF));
    }
}

#[inline(always)]
pub fn read_pgdl() -> u64 {
    unsafe { csrrd::<CSR_PGDL>() }
}

#[inline(always)]
pub fn write_pgdl(pa: u64) {
    unsafe {
        csrwr::<CSR_PGDL>(pa);
    }
}

#[inline(always)]
pub fn read_pgdh() -> u64 {
    unsafe { csrrd::<CSR_PGDH>() }
}

#[inline(always)]
pub fn write_pgdh(pa: u64) {
    unsafe {
        csrwr::<CSR_PGDH>(pa);
    }
}

#[inline(always)]
pub fn read_cpuid() -> usize {
    (unsafe { csrrd::<CSR_CPUID>() } & 0x1FF) as usize
}

#[inline(always)]
pub fn read_save0() -> u64 {
    unsafe { csrrd::<CSR_SAVE0>() }
}

#[inline(always)]
pub fn write_save0(val: u64) {
    unsafe {
        csrwr::<CSR_SAVE0>(val);
    }
}

#[inline(always)]
pub fn read_save1() -> u64 {
    unsafe { csrrd::<CSR_SAVE1>() }
}

#[inline(always)]
pub fn write_save1(val: u64) {
    unsafe {
        csrwr::<CSR_SAVE1>(val);
    }
}

#[inline(always)]
pub fn read_tid() -> u32 {
    unsafe { csrrd::<CSR_TID>() as u32 }
}

#[inline(always)]
pub fn write_tid(tid: u32) {
    unsafe {
        csrwr::<CSR_TID>(tid as u64);
    }
}

#[inline(always)]
pub fn write_tcfg(val: u64) {
    unsafe {
        csrwr::<CSR_TCFG>(val);
    }
}

#[inline(always)]
pub fn read_tval() -> u64 {
    unsafe { csrrd::<CSR_TVAL>() }
}

#[inline(always)]
pub fn write_ticlr(val: u64) {
    unsafe {
        csrwr::<CSR_TICLR>(val);
    }
}

/// Disable local interrupts (`CRMD.IE = 0`) and return previous `CRMD` flags.
#[inline(always)]
pub fn irq_save_disable() -> usize {
    let crmd = read_crmd();
    if (crmd & CRMD_IE) != 0 {
        write_crmd(crmd & !CRMD_IE);
    }
    crmd as usize
}

/// Restore previous `CRMD.IE` state saved by [`irq_save_disable`].
#[inline(always)]
pub fn irq_restore(flags: usize) {
    if ((flags as u64) & CRMD_IE) != 0 {
        let crmd = read_crmd();
        write_crmd(crmd | CRMD_IE);
    }
}

/// Unconditionally enable local interrupts (`CRMD.IE = 1`).
#[inline(always)]
pub fn irq_enable() {
    let crmd = read_crmd();
    write_crmd(crmd | CRMD_IE);
}

/// Return `true` if local interrupts (`CRMD.IE`) are currently enabled.
#[inline(always)]
pub fn irqs_enabled() -> bool {
    (read_crmd() & CRMD_IE) != 0
}
