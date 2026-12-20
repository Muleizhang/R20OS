//! Embedded RISC-V 64 ELF64 vDSO (`linux-vdso.so.1`, version `LINUX_4.15`) implementing
//! zero-trap `clock_gettime` (`rdtime`), `gettimeofday`, `getcpu`, and `__vdso_rt_sigreturn`
//! backed by [`r20_core::time::VdsoData`].
//!
//! Layout when mapped into a user address space at any page-aligned base `vdso_va`
//! (matching standard Linux & `r20-mm::AddressSpace::map_vdso`):
//! - `[vdso_va - 0x1000, vdso_va)`:          R-- `vvar` data page holding live [`VdsoData`] at offset 0
//! - `[vdso_va,          vdso_va + 0x1000)`: R-X ELF64 vDSO code page (`AT_SYSINFO_EHDR = vdso_va`)
//!
//! Position-independent PC-relative addressing (`auipc t6, 0xFFFFF; srli/slli`) locates `vvar`
//! at `vdso_va - 0x1000` regardless of where the kernel maps the vDSO.

use core::mem::offset_of;

use r20_core::addr::{PhysAddr, PAGE_SIZE};
use r20_core::elf::{
    ELFCLASS64, ELFDATA2LSB, ELFMAG, EM_RISCV, ET_DYN, EV_CURRENT, PF_R, PF_X, PT_DYNAMIC, PT_LOAD,
};
use r20_core::services::KernelServices;
use r20_core::time::VdsoData;

use crate::HHDM_OFFSET;

/// Size of the vDSO ELF64 code page (4 KiB).
pub const VDSO_CODE_SIZE: usize = PAGE_SIZE;
/// Signed byte delta of the read-only `vvar` ([`VdsoData`]) page relative to `vdso_va` (`-4096`).
pub const VDSO_VVAR_DELTA: isize = -(PAGE_SIZE as isize);
/// Total virtual span of the vvar + vDSO mapping (2 pages = 8 KiB).
pub const VDSO_TOTAL_SIZE: usize = 2 * PAGE_SIZE;
/// Suggested default Sv39 user virtual address for the vDSO (position-independent; any VA works).
pub const DEFAULT_VDSO_VA: u64 = 0x0000_003F_7F90_0000;

// Compile-time verification that `VdsoData` field offsets match our RV64 machine code.
const _: () = {
    assert!(offset_of!(VdsoData, seq) == 0);
    assert!(offset_of!(VdsoData, mono_sec) == 8);
    assert!(offset_of!(VdsoData, mono_nsec) == 16);
    assert!(offset_of!(VdsoData, real_sec) == 24);
    assert!(offset_of!(VdsoData, real_nsec) == 32);
    assert!(offset_of!(VdsoData, cycle_last) == 40);
    assert!(offset_of!(VdsoData, mult) == 48);
    assert!(offset_of!(VdsoData, shift) == 52);
    assert!(offset_of!(VdsoData, freq_hz) == 56);
};

#[repr(C, align(4096))]
struct AlignedVdsoImage([u8; PAGE_SIZE]);

static VDSO_ELF_PAGE: AlignedVdsoImage = AlignedVdsoImage(VDSO_BUILD.image);

/// Return the complete, page-aligned 4 KiB RISC-V 64 ELF64 vDSO image.
#[inline]
pub fn vdso_elf_image() -> &'static [u8] {
    &VDSO_ELF_PAGE.0
}

/// Physical address of the static 4 KiB vDSO ELF code page (for R-X user mapping).
#[inline]
pub fn vdso_code_pa() -> PhysAddr {
    let va = VDSO_ELF_PAGE.0.as_ptr() as u64;
    PhysAddr::new(va.wrapping_sub(HHDM_OFFSET))
}

/// Physical address of the shared 4 KiB `vvar` ([`VdsoData`]) page owned by `r20-core`
/// (`KernelServices::vdso_page_va()`), ready for R-- user mapping at `vdso_va + 0x1000`.
#[inline]
pub fn vvar_page_pa() -> PhysAddr {
    PhysAddr::new(KernelServices::vdso_page_va().as_u64().wrapping_sub(HHDM_OFFSET))
}

/// Byte offset of `__vdso_clock_gettime` inside the vDSO ELF image.
#[inline]
pub const fn clock_gettime_offset() -> usize {
    VDSO_BUILD.off_clock_gettime
}

/// Byte offset of `__vdso_gettimeofday` inside the vDSO ELF image.
#[inline]
pub const fn gettimeofday_offset() -> usize {
    VDSO_BUILD.off_gettimeofday
}

/// Byte offset of `__vdso_getcpu` inside the vDSO ELF image.
#[inline]
pub const fn getcpu_offset() -> usize {
    VDSO_BUILD.off_getcpu
}

/// Byte offset of `__vdso_rt_sigreturn` inside the vDSO ELF image.
#[inline]
pub const fn rt_sigreturn_offset() -> usize {
    VDSO_BUILD.off_rt_sigreturn
}

/// Read the current shared `vvar` snapshot via [`KernelServices::read_vdso`].
#[inline]
pub fn read_vvar_snapshot() -> VdsoData {
    KernelServices::read_vdso()
}

// --- Compile-Time RV64IM Assembler + ELF64 Shared Object Builder ---

const ZERO: u32 = 0;
const RA: u32 = 1;
const T0: u32 = 5;
const T1: u32 = 6;
const T2: u32 = 7;
const A0: u32 = 10;
const A1: u32 = 11;
const A2: u32 = 12;
const A3: u32 = 13;
const A4: u32 = 14;
const A5: u32 = 15;
const A6: u32 = 16;
const A7: u32 = 17;
const T3: u32 = 28;
const T4: u32 = 29;
const T5: u32 = 30;
const T6: u32 = 31;

const fn r_type(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

const fn i_type(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

const fn s_type(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let u = (imm as u32) & 0xFFF;
    (((u >> 5) & 0x7F) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | ((u & 0x1F) << 7)
        | 0x23
}

const fn b_type(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let u = imm as u32;
    let bit12 = (u >> 12) & 1;
    let bits10_5 = (u >> 5) & 0x3F;
    let bits4_1 = (u >> 1) & 0xF;
    let bit11 = (u >> 11) & 1;
    (bit12 << 31)
        | (bits10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (bits4_1 << 8)
        | (bit11 << 7)
        | 0x63
}

const fn u_type(imm20: u32, rd: u32, opcode: u32) -> u32 {
    (imm20 << 12) | (rd << 7) | opcode
}

const fn j_type(imm: i32, rd: u32) -> u32 {
    let u = imm as u32;
    let bit20 = (u >> 20) & 1;
    let bits10_1 = (u >> 1) & 0x3FF;
    let bit11 = (u >> 11) & 1;
    let bits19_12 = (u >> 12) & 0xFF;
    (bit20 << 31) | (bits10_1 << 21) | (bit11 << 20) | (bits19_12 << 12) | (rd << 7) | 0x6F
}

// RV64IM instruction constructors
const fn rv_add(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x00, rs2, rs1, 0, rd, 0x33)
}
const fn rv_sub(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x20, rs2, rs1, 0, rd, 0x33)
}
const fn rv_sll(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x00, rs2, rs1, 1, rd, 0x33)
}
const fn rv_srl(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x00, rs2, rs1, 5, rd, 0x33)
}
const fn rv_or(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x00, rs2, rs1, 6, rd, 0x33)
}
const fn rv_mul(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 0, rd, 0x33)
}
const fn rv_mulhu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 3, rd, 0x33)
}
const fn rv_divu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 5, rd, 0x33)
}
const fn rv_remu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 7, rd, 0x33)
}
const fn rv_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 0, rd, 0x13)
}
const fn rv_andi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 7, rd, 0x13)
}
const fn rv_slli(rd: u32, rs1: u32, shamt: u32) -> u32 {
    ((shamt & 0x3F) << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x13
}
const fn rv_srli(rd: u32, rs1: u32, shamt: u32) -> u32 {
    ((shamt & 0x3F) << 20) | (rs1 << 15) | (5 << 12) | (rd << 7) | 0x13
}
const fn rv_lw(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 2, rd, 0x03)
}
const fn rv_ld(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 3, rd, 0x03)
}
const fn rv_lwu(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 6, rd, 0x03)
}
const fn rv_sw(rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 2)
}
const fn rv_sd(rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 3)
}
const fn rv_beq(rs1: u32, rs2: u32, off: i32) -> u32 {
    b_type(off, rs2, rs1, 0)
}
const fn rv_bne(rs1: u32, rs2: u32, off: i32) -> u32 {
    b_type(off, rs2, rs1, 1)
}
const fn rv_bge(rs1: u32, rs2: u32, off: i32) -> u32 {
    b_type(off, rs2, rs1, 5)
}
const fn rv_lui(rd: u32, imm20: u32) -> u32 {
    u_type(imm20, rd, 0x37)
}
const fn rv_auipc(rd: u32, imm20: u32) -> u32 {
    u_type(imm20, rd, 0x17)
}
const fn rv_j(off: i32) -> u32 {
    j_type(off, ZERO)
}
const fn rv_ret() -> u32 {
    i_type(0, RA, 0, ZERO, 0x67)
}
const fn rv_rdtime(rd: u32) -> u32 {
    (0xC01 << 20) | (2 << 12) | (rd << 7) | 0x73
}
const fn rv_fence_r_r() -> u32 {
    0x0220_000F // fence r, r
}
const fn rv_ecall() -> u32 {
    0x0000_0073
}

/// Standard SysV ELF symbol hash function.
pub const fn elf_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    let mut i = 0;
    while i < name.len() {
        h = (h << 4).wrapping_add(name[i] as u32);
        let g = h & 0xF000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
        i += 1;
    }
    h
}

struct VdsoBuild {
    image: [u8; PAGE_SIZE],
    off_clock_gettime: usize,
    off_gettimeofday: usize,
    off_getcpu: usize,
    off_rt_sigreturn: usize,
}

const fn put_u16(buf: &mut [u8; PAGE_SIZE], off: usize, v: u16) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
}

const fn put_u32(buf: &mut [u8; PAGE_SIZE], off: usize, v: u32) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

const fn put_u64(buf: &mut [u8; PAGE_SIZE], off: usize, v: u64) {
    let b = v.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

const fn put_bytes(buf: &mut [u8; PAGE_SIZE], off: usize, src: &[u8]) {
    let mut i = 0;
    while i < src.len() {
        buf[off + i] = src[i];
        i += 1;
    }
}

const fn emit_insns(buf: &mut [u8; PAGE_SIZE], off: usize, insns: &[u32]) -> usize {
    let mut i = 0;
    while i < insns.len() {
        put_u32(buf, off + i * 4, insns[i]);
        i += 1;
    }
    insns.len() * 4
}

/// Assemble the complete 4 KiB RISC-V 64 ELF64 vDSO at compile time.
const fn build_vdso_elf() -> VdsoBuild {
    let mut img = [0u8; PAGE_SIZE];

    // Fixed section layout within the 4096-byte page (vaddr == file offset):
    const TEXT_OFF: usize = 0x100;
    const DYN_OFF: usize = 0x400;
    const HASH_OFF: usize = 0x500;
    const STRTAB_OFF: usize = 0x600;
    const SYMTAB_OFF: usize = 0x700;
    const VERSYM_OFF: usize = 0x800;
    const VERDEF_OFF: usize = 0x820;

    // ------------------------------------------------------------------
    // 1. Assemble `.text` machine code (pure RV64IM, zero stack usage)
    // ------------------------------------------------------------------

    // (a) __vdso_clock_gettime(a0 = clk_id, a1 = *mut Timespec) -> i32
    // 61 instructions (includes 2-instruction backward SMP skew clamp after `sub a5, a5, t2`):
    //   .Lcg_syscall sits at index 58 (0->+58*4, 12->+46*4, 26->+32*4).
    //   .Lcg_retry sits at index 19 (53->-34*4).
    const CLOCK_GETTIME_INSNS: [u32; 61] = [
        rv_beq(A1, ZERO, 58 * 4),       //  0: beqz a1, .Lcg_syscall (58)
        rv_beq(A0, ZERO, 12 * 4),       //  1: beqz a0, .Lcg_is_real (13)
        rv_addi(T0, A0, -5),            //  2
        rv_beq(T0, ZERO, 10 * 4),       //  3: clk==5 -> .Lcg_is_real (13)
        rv_addi(T0, A0, -1),            //  4
        rv_beq(T0, ZERO, 10 * 4),       //  5: clk==1 -> .Lcg_is_mono (15)
        rv_addi(T0, A0, -4),            //  6
        rv_beq(T0, ZERO, 8 * 4),        //  7: clk==4 -> .Lcg_is_mono (15)
        rv_addi(T0, A0, -6),            //  8
        rv_beq(T0, ZERO, 6 * 4),        //  9: clk==6 -> .Lcg_is_mono (15)
        rv_addi(T0, A0, -7),            // 10
        rv_beq(T0, ZERO, 4 * 4),        // 11: clk==7 -> .Lcg_is_mono (15)
        rv_j(46 * 4),                   // 12: j .Lcg_syscall (58)
        rv_addi(A6, ZERO, 0),           // 13: .Lcg_is_real: a6 = 0
        rv_j(2 * 4),                    // 14: j .Lcg_vvar (16)
        rv_addi(A6, ZERO, 1),           // 15: .Lcg_is_mono: a6 = 1
        rv_auipc(T6, 0xFFFFF),          // 16: .Lcg_vvar: t6 = PC - 4096
        rv_srli(T6, T6, 12),            // 17
        rv_slli(T6, T6, 12),            // 18: t6 = vdso_va - 4096 = &VVAR_PAGE
        rv_lw(T0, T6, 0),               // 19: .Lcg_retry: t0 = vvar.seq
        rv_andi(T2, T0, 1),             // 20
        rv_bne(T2, ZERO, -2 * 4),       // 21: odd -> retry (19)
        rv_fence_r_r(),                 // 22: fence r, r
        rv_ld(T2, T6, 40),              // 23: t2 = cycle_last
        rv_lwu(T5, T6, 48),             // 24: t5 = mult
        rv_lwu(T1, T6, 52),             // 25: t1 = shift
        rv_beq(T5, ZERO, 32 * 4),       // 26: mult==0 -> .Lcg_syscall (58)
        rv_beq(A6, ZERO, 4 * 4),        // 27: real -> .Lcg_load_real (31)
        rv_ld(T3, T6, 8),               // 28: t3 = mono_sec
        rv_ld(T4, T6, 16),              // 29: t4 = mono_nsec
        rv_j(3 * 4),                    // 30: j .Lcg_calc (33)
        rv_ld(T3, T6, 24),              // 31: .Lcg_load_real: t3 = real_sec
        rv_ld(T4, T6, 32),              // 32: t4 = real_nsec
        rv_rdtime(A5),                  // 33: .Lcg_calc: a5 = rdtime()
        rv_sub(A5, A5, T2),             // 34: delta = now - cycle_last
        rv_bge(A5, ZERO, 2 * 4),        // 35: if (delta as i64) >= 0 skip clamp (37)
        rv_addi(A5, ZERO, 0),           // 36: clamp backward SMP counter skew to 0
        rv_mulhu(A4, A5, T5),           // 37: hi = mulhu(delta, mult)
        rv_mul(A5, A5, T5),             // 38: lo = mul(delta, mult)
        rv_beq(T1, ZERO, 6 * 4),        // 39: shift==0 -> .Lcg_no_shift (45)
        rv_srl(A5, A5, T1),             // 40: lo >> shift
        rv_addi(A2, ZERO, 64),          // 41
        rv_sub(A2, A2, T1),             // 42: 64 - shift
        rv_sll(A4, A4, A2),             // 43: hi << (64 - shift)
        rv_or(A5, A5, A4),              // 44: delta_ns
        rv_add(T4, T4, A5),             // 45: .Lcg_no_shift: total_nsec = base_nsec + delta_ns
        rv_lui(A4, 0x3B9AD),            // 46: a4 = 0x3B9AD000
        rv_addi(A4, A4, -1536),         // 47: a4 = 1_000_000_000
        rv_divu(A2, T4, A4),            // 48: extra_sec
        rv_remu(T4, T4, A4),            // 49: rem_nsec
        rv_add(T3, T3, A2),             // 50: sec = base_sec + extra_sec
        rv_fence_r_r(),                 // 51: fence r, r
        rv_lw(A3, T6, 0),               // 52: a3 = vvar.seq
        rv_bne(A3, T0, -34 * 4),        // 53: changed -> .Lcg_retry (19)
        rv_sd(T3, A1, 0),               // 54: tp->tv_sec
        rv_sd(T4, A1, 8),               // 55: tp->tv_nsec
        rv_addi(A0, ZERO, 0),           // 56: return 0
        rv_ret(),                       // 57: ret
        rv_addi(A7, ZERO, 113),         // 58: .Lcg_syscall: __NR_clock_gettime
        rv_ecall(),                     // 59: ecall
        rv_ret(),                       // 60: ret
    ];

    // (b) __vdso_gettimeofday(a0 = *mut Timeval, a1 = *mut Timezone) -> i32
    // 47 instructions (includes 2-instruction backward SMP skew clamp):
    //   .Lgt_tz = 39 (0->+39*4), .Lgt_done = 42 (39->+3*4), .Lgt_syscall = 44 (11->+33*4),
    //   .Lgt_retry = 4 (34->-30*4).
    const GETTIMEOFDAY_INSNS: [u32; 47] = [
        rv_beq(A0, ZERO, 39 * 4),       //  0: beqz a0, .Lgt_tz (39)
        rv_auipc(T6, 0xFFFFF),          //  1: t6 = PC - 4096
        rv_srli(T6, T6, 12),            //  2
        rv_slli(T6, T6, 12),            //  3: t6 = vdso_va - 4096 = &VVAR_PAGE
        rv_lw(T0, T6, 0),               //  4: .Lgt_retry: seq
        rv_andi(T2, T0, 1),             //  5
        rv_bne(T2, ZERO, -2 * 4),       //  6: odd -> retry (4)
        rv_fence_r_r(),                 //  7
        rv_ld(T2, T6, 40),              //  8: cycle_last
        rv_lwu(T5, T6, 48),             //  9: mult
        rv_lwu(T1, T6, 52),             // 10: shift
        rv_beq(T5, ZERO, 33 * 4),       // 11: mult==0 -> .Lgt_syscall (44)
        rv_ld(T3, T6, 24),              // 12: real_sec
        rv_ld(T4, T6, 32),              // 13: real_nsec
        rv_rdtime(A5),                  // 14: rdtime
        rv_sub(A5, A5, T2),             // 15
        rv_bge(A5, ZERO, 2 * 4),        // 16: skip clamp if (delta as i64) >= 0 (18)
        rv_addi(A5, ZERO, 0),           // 17: clamp backward SMP counter skew to 0
        rv_mulhu(A4, A5, T5),           // 18
        rv_mul(A5, A5, T5),             // 19
        rv_beq(T1, ZERO, 6 * 4),        // 20: shift==0 -> .Lgt_no_shift (26)
        rv_srl(A5, A5, T1),             // 21
        rv_addi(A2, ZERO, 64),          // 22
        rv_sub(A2, A2, T1),             // 23
        rv_sll(A4, A4, A2),             // 24
        rv_or(A5, A5, A4),              // 25
        rv_add(T4, T4, A5),             // 26: .Lgt_no_shift
        rv_lui(A4, 0x3B9AD),            // 27
        rv_addi(A4, A4, -1536),         // 28: 1_000_000_000
        rv_divu(A2, T4, A4),            // 29
        rv_remu(T4, T4, A4),            // 30
        rv_add(T3, T3, A2),             // 31
        rv_fence_r_r(),                 // 32
        rv_lw(A3, T6, 0),               // 33
        rv_bne(A3, T0, -30 * 4),        // 34: changed -> .Lgt_retry (4)
        rv_addi(A4, ZERO, 1000),        // 35
        rv_divu(T4, T4, A4),            // 36: tv_usec
        rv_sd(T3, A0, 0),               // 37: tv->tv_sec
        rv_sd(T4, A0, 8),               // 38: tv->tv_usec
        rv_beq(A1, ZERO, 3 * 4),        // 39: .Lgt_tz: beqz a1, .Lgt_done (42)
        rv_sw(ZERO, A1, 0),             // 40: tz->tz_minuteswest = 0
        rv_sw(ZERO, A1, 4),             // 41: tz->tz_dsttime = 0
        rv_addi(A0, ZERO, 0),           // 42: .Lgt_done: return 0
        rv_ret(),                       // 43: ret
        rv_addi(A7, ZERO, 169),         // 44: .Lgt_syscall: __NR_gettimeofday
        rv_ecall(),                     // 45
        rv_ret(),                       // 46
    ];

    // (c) __vdso_getcpu(a0 = *mut u32, a1 = *mut u32, a2 = *mut c_void) -> i32
    // Upstream Linux riscv64 vDSO dispatches to __NR_getcpu (168) for exact SMP CPU ID.
    const GETCPU_INSNS: [u32; 3] = [
        rv_addi(A7, ZERO, 168), // __NR_getcpu
        rv_ecall(),
        rv_ret(),
    ];

    // (d) __vdso_rt_sigreturn()
    const RT_SIGRETURN_INSNS: [u32; 2] = [
        rv_addi(A7, ZERO, 139), // __NR_rt_sigreturn
        rv_ecall(),
    ];

    let off_clock_gettime = TEXT_OFF;
    let sz_clock_gettime = emit_insns(&mut img, off_clock_gettime, &CLOCK_GETTIME_INSNS);

    let off_gettimeofday = (off_clock_gettime + sz_clock_gettime + 15) & !15;
    let sz_gettimeofday = emit_insns(&mut img, off_gettimeofday, &GETTIMEOFDAY_INSNS);

    let off_getcpu = (off_gettimeofday + sz_gettimeofday + 15) & !15;
    let sz_getcpu = emit_insns(&mut img, off_getcpu, &GETCPU_INSNS);

    let off_rt_sigreturn = (off_getcpu + sz_getcpu + 15) & !15;
    let sz_rt_sigreturn = emit_insns(&mut img, off_rt_sigreturn, &RT_SIGRETURN_INSNS);

    // Ensure .text never overlaps .dynamic at 0x400.
    assert!(off_rt_sigreturn + sz_rt_sigreturn <= DYN_OFF);

    // ------------------------------------------------------------------
    // 2. Build `.dynstr` at STRTAB_OFF (0x600)
    // ------------------------------------------------------------------
    let mut str_pos = 1usize; // index 0 is '\0'
    let off_str_soname = str_pos;
    put_bytes(&mut img, STRTAB_OFF + str_pos, b"linux-vdso.so.1\0");
    str_pos += 16;

    let off_str_ver = str_pos;
    put_bytes(&mut img, STRTAB_OFF + str_pos, b"LINUX_4.15\0");
    str_pos += 11;

    let off_str_cg = str_pos;
    put_bytes(&mut img, STRTAB_OFF + str_pos, b"__vdso_clock_gettime\0");
    str_pos += 21;

    let off_str_gtod = str_pos;
    put_bytes(&mut img, STRTAB_OFF + str_pos, b"__vdso_gettimeofday\0");
    str_pos += 20;

    let off_str_getcpu = str_pos;
    put_bytes(&mut img, STRTAB_OFF + str_pos, b"__vdso_getcpu\0");
    str_pos += 14;

    let off_str_sigret = str_pos;
    put_bytes(&mut img, STRTAB_OFF + str_pos, b"__vdso_rt_sigreturn\0");
    str_pos += 20;

    let strtab_size = str_pos;

    // ------------------------------------------------------------------
    // 3. Build `.dynsym` at SYMTAB_OFF (0x700) — 5 Elf64_Sym entries (24B each)
    // ------------------------------------------------------------------
    // Entry 0: STN_UNDEF (already zero)
    let syms: [(usize, usize, usize); 4] = [
        (off_str_cg, off_clock_gettime, sz_clock_gettime),
        (off_str_gtod, off_gettimeofday, sz_gettimeofday),
        (off_str_getcpu, off_getcpu, sz_getcpu),
        (off_str_sigret, off_rt_sigreturn, sz_rt_sigreturn),
    ];
    let mut si = 0usize;
    while si < 4 {
        let base = SYMTAB_OFF + (si + 1) * 24;
        let (name_off, val, sz) = syms[si];
        put_u32(&mut img, base, name_off as u32); // st_name
        img[base + 4] = (1 << 4) | 2; // st_info = (STB_GLOBAL << 4) | STT_FUNC
        img[base + 5] = 0; // st_other = STV_DEFAULT
        put_u16(&mut img, base + 6, 1); // st_shndx = 1 (defined)
        put_u64(&mut img, base + 8, val as u64); // st_value
        put_u64(&mut img, base + 16, sz as u64); // st_size
        si += 1;
    }

    // ------------------------------------------------------------------
    // 4. Build SysV `.hash` at HASH_OFF (0x500)
    // ------------------------------------------------------------------
    const NBUCKET: usize = 5;
    const NCHAIN: usize = 5;
    let mut buckets = [0u32; NBUCKET];
    let mut chains = [0u32; NCHAIN];
    let sym_names: [&[u8]; 4] = [
        b"__vdso_clock_gettime",
        b"__vdso_gettimeofday",
        b"__vdso_getcpu",
        b"__vdso_rt_sigreturn",
    ];
    let mut i = 0usize;
    while i < 4 {
        let sym_idx = (i + 1) as u32;
        let b = (elf_hash(sym_names[i]) as usize) % NBUCKET;
        chains[sym_idx as usize] = buckets[b];
        buckets[b] = sym_idx;
        i += 1;
    }
    put_u32(&mut img, HASH_OFF, NBUCKET as u32);
    put_u32(&mut img, HASH_OFF + 4, NCHAIN as u32);
    let mut bi = 0usize;
    while bi < NBUCKET {
        put_u32(&mut img, HASH_OFF + 8 + bi * 4, buckets[bi]);
        bi += 1;
    }
    let mut ci = 0usize;
    while ci < NCHAIN {
        put_u32(&mut img, HASH_OFF + 8 + (NBUCKET + ci) * 4, chains[ci]);
        ci += 1;
    }

    // ------------------------------------------------------------------
    // 5. Build `.gnu.version` (VERSYM_OFF) & `.gnu.version_d` (VERDEF_OFF)
    // ------------------------------------------------------------------
    // VERSYM: sym 0 -> 0 (local), syms 1..4 -> 2 (LINUX_4.15)
    put_u16(&mut img, VERSYM_OFF, 0);
    put_u16(&mut img, VERSYM_OFF + 2, 2);
    put_u16(&mut img, VERSYM_OFF + 4, 2);
    put_u16(&mut img, VERSYM_OFF + 6, 2);
    put_u16(&mut img, VERSYM_OFF + 8, 2);

    // VERDEF[0] (VER_FLG_BASE = 1, ndx = 1, "linux-vdso.so.1"): 20B verdef + 8B verdaux = 28B
    put_u16(&mut img, VERDEF_OFF, 1); // vd_version
    put_u16(&mut img, VERDEF_OFF + 2, 1); // vd_flags = VER_FLG_BASE
    put_u16(&mut img, VERDEF_OFF + 4, 1); // vd_ndx = 1
    put_u16(&mut img, VERDEF_OFF + 6, 1); // vd_cnt = 1
    put_u32(&mut img, VERDEF_OFF + 8, elf_hash(b"linux-vdso.so.1"));
    put_u32(&mut img, VERDEF_OFF + 12, 20); // vd_aux
    put_u32(&mut img, VERDEF_OFF + 16, 28); // vd_next
    put_u32(&mut img, VERDEF_OFF + 20, off_str_soname as u32); // vda_name
    put_u32(&mut img, VERDEF_OFF + 24, 0); // vda_next

    // VERDEF[1] (flags = 0, ndx = 2, "LINUX_4.15"):
    let vd1 = VERDEF_OFF + 28;
    put_u16(&mut img, vd1, 1); // vd_version
    put_u16(&mut img, vd1 + 2, 0); // vd_flags
    put_u16(&mut img, vd1 + 4, 2); // vd_ndx = 2
    put_u16(&mut img, vd1 + 6, 1); // vd_cnt = 1
    put_u32(&mut img, vd1 + 8, elf_hash(b"LINUX_4.15"));
    put_u32(&mut img, vd1 + 12, 20); // vd_aux
    put_u32(&mut img, vd1 + 16, 0); // vd_next = end
    put_u32(&mut img, vd1 + 20, off_str_ver as u32); // vda_name
    put_u32(&mut img, vd1 + 24, 0); // vda_next

    // ------------------------------------------------------------------
    // 6. Build `.dynamic` at DYN_OFF (0x400)
    // ------------------------------------------------------------------
    let dyn_entries: [(u64, u64); 10] = [
        (14, off_str_soname as u64),   // DT_SONAME
        (4, HASH_OFF as u64),          // DT_HASH
        (5, STRTAB_OFF as u64),        // DT_STRTAB
        (6, SYMTAB_OFF as u64),        // DT_SYMTAB
        (10, strtab_size as u64),      // DT_STRSZ
        (11, 24),                      // DT_SYMENT
        (0x6FFF_FFF0, VERSYM_OFF as u64), // DT_VERSYM
        (0x6FFF_FFFC, VERDEF_OFF as u64), // DT_VERDEF
        (0x6FFF_FFFD, 2),              // DT_VERDEFNUM
        (0, 0),                        // DT_NULL
    ];
    let mut di = 0usize;
    while di < dyn_entries.len() {
        put_u64(&mut img, DYN_OFF + di * 16, dyn_entries[di].0);
        put_u64(&mut img, DYN_OFF + di * 16 + 8, dyn_entries[di].1);
        di += 1;
    }
    let dyn_size = (dyn_entries.len() * 16) as u64;

    // ------------------------------------------------------------------
    // 7. Build ELF64 Header (0x00..0x40) & 2 Program Headers (0x40..0xB0)
    // ------------------------------------------------------------------
    put_bytes(&mut img, 0, &ELFMAG);
    img[4] = ELFCLASS64;
    img[5] = ELFDATA2LSB;
    img[6] = EV_CURRENT;
    put_u16(&mut img, 16, ET_DYN);
    put_u16(&mut img, 18, EM_RISCV);
    put_u32(&mut img, 20, 1); // EV_CURRENT
    put_u64(&mut img, 24, off_clock_gettime as u64); // e_entry
    put_u64(&mut img, 32, 64); // e_phoff
    put_u64(&mut img, 40, 0); // e_shoff
    put_u32(&mut img, 48, 0x5); // e_flags = EF_RISCV_RVC | EF_RISCV_FLOAT_ABI_DOUBLE
    put_u16(&mut img, 52, 64); // e_ehsize
    put_u16(&mut img, 54, 56); // e_phentsize
    put_u16(&mut img, 56, 2); // e_phnum (PT_LOAD + PT_DYNAMIC)

    // Phdr 0: PT_LOAD (entire 4 KiB page R-X)
    let p0 = 64;
    put_u32(&mut img, p0, PT_LOAD);
    put_u32(&mut img, p0 + 4, PF_R | PF_X);
    put_u64(&mut img, p0 + 8, 0); // p_offset
    put_u64(&mut img, p0 + 16, 0); // p_vaddr
    put_u64(&mut img, p0 + 24, 0); // p_paddr
    put_u64(&mut img, p0 + 32, PAGE_SIZE as u64); // p_filesz
    put_u64(&mut img, p0 + 40, PAGE_SIZE as u64); // p_memsz
    put_u64(&mut img, p0 + 48, PAGE_SIZE as u64); // p_align

    // Phdr 1: PT_DYNAMIC (R--)
    let p1 = 64 + 56;
    put_u32(&mut img, p1, PT_DYNAMIC);
    put_u32(&mut img, p1 + 4, PF_R);
    put_u64(&mut img, p1 + 8, DYN_OFF as u64);
    put_u64(&mut img, p1 + 16, DYN_OFF as u64);
    put_u64(&mut img, p1 + 24, DYN_OFF as u64);
    put_u64(&mut img, p1 + 32, dyn_size);
    put_u64(&mut img, p1 + 40, dyn_size);
    put_u64(&mut img, p1 + 48, 8);

    VdsoBuild {
        image: img,
        off_clock_gettime,
        off_gettimeofday,
        off_getcpu,
        off_rt_sigreturn,
    }
}

const VDSO_BUILD: VdsoBuild = build_vdso_elf();
