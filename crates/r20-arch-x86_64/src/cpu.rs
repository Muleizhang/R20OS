//! Low-level x86_64 CPU instructions, MSRs, control registers, port I/O, and CPUID helpers.

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
use core::arch::asm;

// Architectural MSR numbers.
pub const MSR_IA32_APIC_BASE: u32 = 0x0000_001B;
pub const MSR_IA32_EFER: u32 = 0xC000_0080;
pub const MSR_IA32_STAR: u32 = 0xC000_0081;
pub const MSR_IA32_LSTAR: u32 = 0xC000_0082;
pub const MSR_IA32_CSTAR: u32 = 0xC000_0083;
pub const MSR_IA32_FMASK: u32 = 0xC000_0084;
pub const MSR_IA32_FS_BASE: u32 = 0xC000_0100;
pub const MSR_IA32_GS_BASE: u32 = 0xC000_0101;
pub const MSR_IA32_KERNEL_GS_BASE: u32 = 0xC000_0102;
pub const MSR_IA32_TSC_AUX: u32 = 0xC000_0103;

// EFER bits.
pub const EFER_SCE: u64 = 1 << 0;
pub const EFER_LME: u64 = 1 << 8;
pub const EFER_LMA: u64 = 1 << 10;
pub const EFER_NXE: u64 = 1 << 11;

// CR0 bits.
pub const CR0_PE: u64 = 1 << 0;
pub const CR0_MP: u64 = 1 << 1;
pub const CR0_EM: u64 = 1 << 2;
pub const CR0_TS: u64 = 1 << 3;
pub const CR0_NE: u64 = 1 << 5;
pub const CR0_WP: u64 = 1 << 16;
pub const CR0_PG: u64 = 1 << 31;

// CR4 bits.
pub const CR4_PSE: u64 = 1 << 4;
pub const CR4_PAE: u64 = 1 << 5;
pub const CR4_PGE: u64 = 1 << 7;
pub const CR4_OSFXSR: u64 = 1 << 9;
pub const CR4_OSXMMEXCPT: u64 = 1 << 10;
pub const CR4_FSGSBASE: u64 = 1 << 16;
pub const CR4_SMEP: u64 = 1 << 20;

// RFLAGS bits.
pub const RFLAGS_IF: u64 = 1 << 9;
pub const RFLAGS_TF: u64 = 1 << 8;
pub const RFLAGS_DF: u64 = 1 << 10;
pub const RFLAGS_IOPL_MASK: u64 = 3 << 12;
pub const RFLAGS_NT: u64 = 1 << 14;
pub const RFLAGS_AC: u64 = 1 << 18;
pub const RFLAGS_RESERVED1: u64 = 1 << 1;

/// Physical load base of the x86_64 kernel image (matches `ldscript.ld`).
pub const KERNEL_PHYS_BASE: u64 = 0x0200_0000;
/// Virtual link base of the x86_64 kernel image (top-2GiB window, matches `ldscript.ld`).
pub const KERNEL_VIRT_BASE: u64 = 0xFFFF_FFFF_8200_0000;
/// Offset between kernel image VMA and LMA (`VIRT_BASE - PHYS_BASE`).
pub const KERNEL_LOAD_DELTA: u64 = 0xFFFF_FFFF_8000_0000;
/// Higher-Half Direct Map base (matches `ldscript.ld`).
pub const HHDM_BASE: u64 = 0xFFFF_8000_0000_0000;
/// Upper exclusive bound for canonical user-space virtual addresses.
pub const USER_ADDR_LIMIT: u64 = 0x0000_7FFF_FFFF_F000;

/// Descriptor table pointer used by `lgdt` and `lidt`.
#[repr(C, packed)]
#[derive(Copy, Clone, Debug)]
pub struct DescriptorTablePointer {
    pub limit: u16,
    pub base: u64,
}

/// CPUID result tuple.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CpuidResult {
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
}

#[inline]
pub fn phys_to_hhdm(pa: u64) -> u64 {
    pa.wrapping_add(HHDM_BASE)
}

#[inline]
pub fn hhdm_to_phys(va: u64) -> u64 {
    va.wrapping_sub(HHDM_BASE)
}

#[inline]
pub fn is_canonical_user_range(addr: u64, len: usize) -> bool {
    if addr >= USER_ADDR_LIMIT {
        return false;
    }
    match addr.checked_add(len as u64) {
        Some(end) => end <= USER_ADDR_LIMIT,
        None => false,
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
mod imp {
    use super::*;

    #[inline(always)]
    pub unsafe fn inb(port: u16) -> u8 {
        let val: u8;
        asm!("in al, dx", out("al") val, in("dx") port, options(nomem, nostack, preserves_flags));
        val
    }

    #[inline(always)]
    pub unsafe fn outb(port: u16, val: u8) {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }

    #[inline(always)]
    pub unsafe fn inw(port: u16) -> u16 {
        let val: u16;
        asm!("in ax, dx", out("ax") val, in("dx") port, options(nomem, nostack, preserves_flags));
        val
    }

    #[inline(always)]
    pub unsafe fn outw(port: u16, val: u16) {
        asm!("out dx, ax", in("dx") port, in("ax") val, options(nomem, nostack, preserves_flags));
    }

    #[inline(always)]
    pub unsafe fn inl(port: u16) -> u32 {
        let val: u32;
        asm!("in eax, dx", out("eax") val, in("dx") port, options(nomem, nostack, preserves_flags));
        val
    }

    #[inline(always)]
    pub unsafe fn outl(port: u16, val: u32) {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags));
    }

    #[inline(always)]
    pub unsafe fn io_wait() {
        outb(0x80, 0);
    }

    #[inline(always)]
    pub unsafe fn rdmsr(msr: u32) -> u64 {
        let lo: u32;
        let hi: u32;
        asm!(
            "rdmsr",
            in("ecx") msr,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
        ((hi as u64) << 32) | (lo as u64)
    }

    #[inline(always)]
    pub unsafe fn wrmsr(msr: u32, val: u64) {
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") lo,
            in("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }

    #[inline(always)]
    pub fn read_cr0() -> u64 {
        let val: u64;
        unsafe {
            asm!("mov {}, cr0", out(reg) val, options(nomem, nostack, preserves_flags));
        }
        val
    }

    #[inline(always)]
    pub unsafe fn write_cr0(val: u64) {
        asm!("mov cr0, {}", in(reg) val, options(nostack, preserves_flags));
    }

    #[inline(always)]
    pub fn read_cr2() -> u64 {
        let val: u64;
        unsafe {
            asm!("mov {}, cr2", out(reg) val, options(nomem, nostack, preserves_flags));
        }
        val
    }

    #[inline(always)]
    pub fn read_cr3() -> u64 {
        let val: u64;
        unsafe {
            asm!("mov {}, cr3", out(reg) val, options(nomem, nostack, preserves_flags));
        }
        val
    }

    #[inline(always)]
    pub unsafe fn write_cr3(val: u64) {
        asm!("mov cr3, {}", in(reg) val, options(nostack, preserves_flags));
    }

    #[inline(always)]
    pub fn read_cr4() -> u64 {
        let val: u64;
        unsafe {
            asm!("mov {}, cr4", out(reg) val, options(nomem, nostack, preserves_flags));
        }
        val
    }

    #[inline(always)]
    pub unsafe fn write_cr4(val: u64) {
        asm!("mov cr4, {}", in(reg) val, options(nostack, preserves_flags));
    }

    #[inline(always)]
    pub fn read_rflags() -> u64 {
        let val: u64;
        unsafe {
            asm!("pushfq; pop {}", out(reg) val, options(nomem, preserves_flags));
        }
        val
    }

    #[inline(always)]
    pub unsafe fn cli() {
        // Omit `nomem` so LLVM treats IRQ disable as a full compiler memory barrier.
        asm!("cli", options(nostack));
    }

    #[inline(always)]
    pub unsafe fn sti() {
        // Omit `nomem` so LLVM treats IRQ enable as a full compiler memory barrier.
        asm!("sti", options(nostack));
    }

    #[inline(always)]
    pub unsafe fn hlt() {
        asm!("hlt", options(nomem, nostack, preserves_flags));
    }

    #[inline(always)]
    pub fn irq_save_disable() -> usize {
        let flags = read_rflags();
        unsafe {
            cli();
        }
        flags as usize
    }

    #[inline(always)]
    pub fn irq_restore(flags: usize) {
        if (flags as u64 & RFLAGS_IF) != 0 {
            unsafe {
                sti();
            }
        }
    }

    #[inline(always)]
    pub fn rdtsc() -> u64 {
        let lo: u32;
        let hi: u32;
        unsafe {
            asm!(
                "lfence; rdtsc",
                out("eax") lo,
                out("edx") hi,
                options(nomem, nostack, preserves_flags),
            );
        }
        ((hi as u64) << 32) | (lo as u64)
    }

    #[inline(always)]
    pub unsafe fn invlpg(va: u64) {
        asm!("invlpg [{}]", in(reg) va, options(nostack, preserves_flags));
    }

    #[inline(always)]
    pub unsafe fn lgdt(ptr: &DescriptorTablePointer) {
        asm!("lgdt [{}]", in(reg) ptr, options(readonly, nostack, preserves_flags));
    }

    #[inline(always)]
    pub unsafe fn lidt(ptr: &DescriptorTablePointer) {
        asm!("lidt [{}]", in(reg) ptr, options(readonly, nostack, preserves_flags));
    }

    #[inline(always)]
    pub unsafe fn ltr(selector: u16) {
        asm!("ltr ax", in("ax") selector, options(nomem, nostack, preserves_flags));
    }

    #[inline(always)]
    pub fn cpuid(leaf: u32, subleaf: u32) -> CpuidResult {
        let eax: u32;
        let ebx: u32;
        let ecx: u32;
        let edx: u32;
        unsafe {
            asm!(
                "push rbx",
                "cpuid",
                "mov {ebx_out:e}, ebx",
                "pop rbx",
                inout("eax") leaf => eax,
                inout("ecx") subleaf => ecx,
                ebx_out = out(reg) ebx,
                lateout("edx") edx,
                options(nomem, preserves_flags),
            );
        }
        CpuidResult { eax, ebx, ecx, edx }
    }

    /// Reload CS via a far return and reload data segment registers with `kds`.
    #[inline(never)]
    pub unsafe fn reload_segments(kcs: u16, kds: u16) {
        asm!(
            "push {kcs}",
            "lea {tmp}, [rip + 2f]",
            "push {tmp}",
            "retfq",
            "2:",
            "mov ds, {kds:x}",
            "mov es, {kds:x}",
            "mov ss, {kds:x}",
            "xor {tmp:e}, {tmp:e}",
            "mov fs, {tmp:x}",
            "mov gs, {tmp:x}",
            kcs = in(reg) kcs as u64,
            kds = in(reg) kds as u64,
            tmp = out(reg) _,
            options(preserves_flags),
        );
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
mod imp {
    use super::*;

    pub unsafe fn inb(_port: u16) -> u8 {
        0
    }
    pub unsafe fn outb(_port: u16, _val: u8) {}
    pub unsafe fn inw(_port: u16) -> u16 {
        0
    }
    pub unsafe fn outw(_port: u16, _val: u16) {}
    pub unsafe fn inl(_port: u16) -> u32 {
        0
    }
    pub unsafe fn outl(_port: u16, _val: u32) {}
    pub unsafe fn io_wait() {}
    pub unsafe fn rdmsr(_msr: u32) -> u64 {
        0
    }
    pub unsafe fn wrmsr(_msr: u32, _val: u64) {}
    pub fn read_cr0() -> u64 {
        0
    }
    pub unsafe fn write_cr0(_val: u64) {}
    pub fn read_cr2() -> u64 {
        0
    }
    pub fn read_cr3() -> u64 {
        0
    }
    pub unsafe fn write_cr3(_val: u64) {}
    pub fn read_cr4() -> u64 {
        0
    }
    pub unsafe fn write_cr4(_val: u64) {}
    pub fn read_rflags() -> u64 {
        0
    }
    pub unsafe fn cli() {}
    pub unsafe fn sti() {}
    pub unsafe fn hlt() {}
    pub fn irq_save_disable() -> usize {
        0
    }
    pub fn irq_restore(_flags: usize) {}
    pub fn rdtsc() -> u64 {
        0
    }
    pub unsafe fn invlpg(_va: u64) {}
    pub unsafe fn lgdt(_ptr: &DescriptorTablePointer) {}
    pub unsafe fn lidt(_ptr: &DescriptorTablePointer) {}
    pub unsafe fn ltr(_selector: u16) {}
    pub fn cpuid(_leaf: u32, _subleaf: u32) -> CpuidResult {
        CpuidResult::default()
    }
    pub unsafe fn reload_segments(_kcs: u16, _kds: u16) {}
}

pub use imp::*;
