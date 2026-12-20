//! Embedded AArch64 ELF64 vDSO (`linux-vdso.so.1`) implementing zero-trap userspace
//! `clock_gettime` (`CNTVCT_EL0`), `gettimeofday`, `clock_getres`, `getcpu` (`TPIDRRO_EL0`),
//! and `rt_sigreturn` reading the `VdsoData` page mapped at `vdso_base - 4096`.

use r20_core::addr::{PhysAddr, PAGE_SIZE};
use r20_core::elf::{
    ELFCLASS64, ELFDATA2LSB, ELFMAG, EM_AARCH64, ET_DYN, EV_CURRENT, PF_R, PF_X, PT_DYNAMIC,
    PT_LOAD,
};
use r20_core::services::KernelServices;
use r20_core::time::VdsoData;

use crate::HHDM_OFFSET;

// Verify `VdsoData` field offsets used by the AArch64 vDSO machine code.
const _: () = assert!(core::mem::offset_of!(VdsoData, seq) == 0x00);
const _: () = assert!(core::mem::offset_of!(VdsoData, mono_sec) == 0x08);
const _: () = assert!(core::mem::offset_of!(VdsoData, mono_nsec) == 0x10);
const _: () = assert!(core::mem::offset_of!(VdsoData, real_sec) == 0x18);
const _: () = assert!(core::mem::offset_of!(VdsoData, real_nsec) == 0x20);
const _: () = assert!(core::mem::offset_of!(VdsoData, cycle_last) == 0x28);
const _: () = assert!(core::mem::offset_of!(VdsoData, mult) == 0x30);
const _: () = assert!(core::mem::offset_of!(VdsoData, shift) == 0x34);
const _: () = assert!(core::mem::offset_of!(VdsoData, freq_hz) == 0x38);

/// Size of the embedded AArch64 vDSO ELF64 image (one 4 KiB page).
pub const VDSO_SIZE: usize = PAGE_SIZE;

// Linux AArch64 asm-generic syscall numbers used for vDSO fallback / sigreturn.
const NR_CLOCK_GETTIME: u16 = 113;
const NR_CLOCK_GETRES: u16 = 114;
const NR_RT_SIGRETURN: u16 = 139;

// ELF64 dynamic tags.
const DT_NULL: u64 = 0;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;

// ELF64 symbol binding / type (`STB_GLOBAL = 1`, `STT_FUNC = 2`).
const ST_INFO_GLOBAL_FUNC: u8 = (1 << 4) | 2;
const SHN_TEXT: u16 = 5;

// ELF64 section header types & flags.
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHT_HASH: u32 = 5;
const SHT_DYNAMIC: u32 = 6;
const SHT_DYNSYM: u32 = 11;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

// Fixed offsets inside the 4 KiB vDSO ELF64 page (file offset == vaddr offset).
const OFF_EHDR: usize = 0x000;
const OFF_PHDR: usize = 0x040;
const OFF_DYNAMIC: usize = 0x100;
const OFF_HASH: usize = 0x180;
const OFF_DYNSYM: usize = 0x200;
const OFF_DYNSTR: usize = 0x300;
const OFF_TEXT: usize = 0x400;
const OFF_SHSTRTAB: usize = 0xD00;
const OFF_SHDR: usize = 0xE00;

const NUM_HASH_BUCKETS: usize = 8;
const NUM_SYMS: usize = 9; // STN_UNDEF + 8 exported function symbols

/// Page-aligned container holding the complete embedded AArch64 ELF64 vDSO image.
#[repr(C, align(4096))]
pub struct VdsoImagePage {
    pub bytes: [u8; VDSO_SIZE],
}

/// Resolved offsets of exported functions within the vDSO ELF64 image.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct VdsoOffsets {
    pub clock_gettime: usize,
    pub clock_gettime_size: usize,
    pub gettimeofday: usize,
    pub gettimeofday_size: usize,
    pub clock_getres: usize,
    pub clock_getres_size: usize,
    pub getcpu: usize,
    pub getcpu_size: usize,
    pub rt_sigreturn: usize,
    pub rt_sigreturn_size: usize,
}

// =============================================================================
// Minimal Exact AArch64 Machine-Code Encoder (compile-time `const fn`)
// =============================================================================

const COND_EQ: u32 = 0x0;
const COND_NE: u32 = 0x1;
const COND_HI: u32 = 0x8;
const COND_GT: u32 = 0xC;

const fn insn_adrp(rd: u32, page_delta: i32) -> u32 {
    let imm = (page_delta as u32) & 0x1F_FFFF;
    let immlo = imm & 0x3;
    let immhi = (imm >> 2) & 0x7_FFFF;
    0x9000_0000 | (immlo << 29) | (immhi << 5) | (rd & 31)
}

const fn insn_ldr_w(rt: u32, rn: u32, byte_off: u32) -> u32 {
    0xB940_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

const fn insn_ldr_x(rt: u32, rn: u32, byte_off: u32) -> u32 {
    0xF940_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

const fn insn_str_w(rt: u32, rn: u32, byte_off: u32) -> u32 {
    0xB900_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

const fn insn_str_x(rt: u32, rn: u32, byte_off: u32) -> u32 {
    0xF900_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

const fn insn_tbnz_w(rt: u32, bit: u32, rel_insns: i32) -> u32 {
    0x3700_0000 | ((bit & 31) << 19) | (((rel_insns as u32) & 0x3FFF) << 5) | (rt & 31)
}

const fn insn_cbz_w(rt: u32, rel_insns: i32) -> u32 {
    0x3400_0000 | (((rel_insns as u32) & 0x7_FFFF) << 5) | (rt & 31)
}

const fn insn_cbz_x(rt: u32, rel_insns: i32) -> u32 {
    0xB400_0000 | (((rel_insns as u32) & 0x7_FFFF) << 5) | (rt & 31)
}

const fn insn_b(rel_insns: i32) -> u32 {
    0x1400_0000 | ((rel_insns as u32) & 0x03FF_FFFF)
}

const fn insn_bcond(cond: u32, rel_insns: i32) -> u32 {
    0x5400_0000 | (((rel_insns as u32) & 0x7_FFFF) << 5) | (cond & 0xF)
}

const fn insn_cmp_w_imm(rn: u32, imm12: u32) -> u32 {
    0x7100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
}

const fn insn_cmp_w_reg(rn: u32, rm: u32) -> u32 {
    0x6B00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
}

const fn insn_subs_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0xEB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_sub_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_add_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_csel_x(rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    0x9A80_0000 | ((rm & 31) << 16) | ((cond & 0xF) << 12) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_mul_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_umulh_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9BC0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_udiv_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_msub_x(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x9B00_8000
        | ((rm & 31) << 16)
        | ((ra & 31) << 10)
        | ((rn & 31) << 5)
        | (rd & 31)
}

const fn insn_lsrv_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_2400 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_lslv_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_2000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_orr_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0xAA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

const fn insn_movz_x(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xD280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31)
}

const fn insn_movk_x(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xF280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31)
}

const fn insn_movz_w(rd: u32, imm16: u16) -> u32 {
    0x5280_0000 | ((imm16 as u32) << 5) | (rd & 31)
}

const INSN_DMB_ISHLD: u32 = 0xD503_39BF;
const INSN_ISB: u32 = 0xD503_3FDF;
const INSN_SVC0: u32 = 0xD400_0001;
const INSN_RET: u32 = 0xD65F_03C0;

const fn insn_mrs_cntvct(rt: u32) -> u32 {
    0xD53B_E040 | (rt & 31)
}

const fn insn_mrs_tpidrro(rt: u32) -> u32 {
    0xD53B_D060 | (rt & 31)
}

// =============================================================================
// Byte-Writing & ELF SysV Hash Helpers (`const fn`)
// =============================================================================

const fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
}

const fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

const fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    let b = v.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

const fn put_bytes(buf: &mut [u8], off: usize, src: &[u8]) {
    let mut i = 0;
    while i < src.len() {
        buf[off + i] = src[i];
        i += 1;
    }
}

/// Standard SysV ELF symbol hash function (`DT_HASH`).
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

/// Emit the fixed-point cycle-to-nanosecond conversion + normalization sequence.
///
/// Inputs: `x12 = base_sec`, `x13 = base_nsec`, `x14 = cycle_last`, `x11 = mult`, `x6 = shift`.
/// Outputs: `x2 = sec`, `x3 = nsec` (`[0, 1_000_000_000)`).
/// Clobbers: `x4`, `x15`, `x16`, `x17`.
const fn emit_compute_time(buf: &mut [u8], mut pc: usize) -> usize {
    // isb; mrs x15, cntvct_el0
    put_u32(buf, pc, INSN_ISB);
    pc += 4;
    put_u32(buf, pc, insn_mrs_cntvct(15));
    pc += 4;
    // subs x15, x15, x14; csel x15, x15, xzr, gt (clamp backward SMP skew to 0)
    put_u32(buf, pc, insn_subs_x(15, 15, 14));
    pc += 4;
    put_u32(buf, pc, insn_csel_x(15, 15, 31, COND_GT));
    pc += 4;
    // x2 = low64(delta * mult), x3 = high64(delta * mult)
    put_u32(buf, pc, insn_mul_x(2, 15, 11));
    pc += 4;
    put_u32(buf, pc, insn_umulh_x(3, 15, 11));
    pc += 4;
    // cbz w6, .Lskip_shift (if shift == 0, delta_ns is already in x2)
    let br_skip_shift = pc;
    pc += 4;
    // lsr x2, x2, x6
    put_u32(buf, pc, insn_lsrv_x(2, 2, 6));
    pc += 4;
    // mov x4, #64; sub x4, x4, x6; lsl x3, x3, x4; orr x2, x2, x3
    put_u32(buf, pc, insn_movz_x(4, 64, 0));
    pc += 4;
    put_u32(buf, pc, insn_sub_x(4, 4, 6));
    pc += 4;
    put_u32(buf, pc, insn_lslv_x(3, 3, 4));
    pc += 4;
    put_u32(buf, pc, insn_orr_x(2, 2, 3));
    pc += 4;
    // .Lskip_shift: total_nsec: add x3, x13, x2
    put_u32(
        buf,
        br_skip_shift,
        insn_cbz_w(6, ((pc as isize - br_skip_shift as isize) / 4) as i32),
    );
    put_u32(buf, pc, insn_add_x(3, 13, 2));
    pc += 4;
    // x17 = 1_000_000_000 (0x3B9A_CA00)
    put_u32(buf, pc, insn_movz_x(17, 0xCA00, 0));
    pc += 4;
    put_u32(buf, pc, insn_movk_x(17, 0x3B9A, 1));
    pc += 4;
    // extra_sec = total_nsec / 1e9; rem_nsec = total_nsec - extra_sec * 1e9
    put_u32(buf, pc, insn_udiv_x(4, 3, 17));
    pc += 4;
    put_u32(buf, pc, insn_msub_x(3, 4, 17, 3));
    pc += 4;
    // sec = base_sec + extra_sec
    put_u32(buf, pc, insn_add_x(2, 12, 4));
    pc += 4;
    pc
}

/// Build the complete 4 KiB AArch64 ELF64 vDSO image and symbol offsets at compile time.
const fn build_vdso() -> (VdsoImagePage, VdsoOffsets) {
    let mut page = VdsoImagePage {
        bytes: [0u8; VDSO_SIZE],
    };
    let b = &mut page.bytes;

    // -------------------------------------------------------------------------
    // 1. Emit AArch64 `.text` functions starting at OFF_TEXT (0x400)
    // -------------------------------------------------------------------------
    let mut pc = OFF_TEXT;

    // --- Function 1: __kernel_clock_gettime / __vdso_clock_gettime(w0=clk_id, x1=*mut Timespec) ---
    let fn_clock_gettime = pc;
    // Reject null timespec pointer -> fallback to syscall so kernel returns -EFAULT.
    let br_null_ts = pc;
    pc += 4; // cbz x1, .Lcg_syscall (patched below)
    // Accept CLOCK_REALTIME(0), MONOTONIC(1), MONOTONIC_RAW(4), REALTIME_COARSE(5),
    // MONOTONIC_COARSE(6), BOOTTIME(7). Reject > 7 or 2..=3 (cputime clocks).
    put_u32(b, pc, insn_cmp_w_imm(0, 7));
    pc += 4;
    let br_gt7 = pc;
    pc += 4; // b.hi .Lcg_syscall
    put_u32(b, pc, insn_cmp_w_imm(0, 2));
    pc += 4;
    let br_eq2 = pc;
    pc += 4; // b.eq .Lcg_syscall
    put_u32(b, pc, insn_cmp_w_imm(0, 3));
    pc += 4;
    let br_eq3 = pc;
    pc += 4; // b.eq .Lcg_syscall

    // x9 = vdso_base - 4096 (dedicated 4 KiB VdsoPage / vvar)
    put_u32(b, pc, insn_adrp(9, -1));
    pc += 4;

    let lbl_cg_retry = pc;
    put_u32(b, pc, insn_ldr_w(10, 9, 0x00)); // w10 = seq
    pc += 4;
    put_u32(b, pc, insn_tbnz_w(10, 0, ((lbl_cg_retry as isize - pc as isize) / 4) as i32));
    pc += 4;
    put_u32(b, pc, INSN_DMB_ISHLD);
    pc += 4;

    // Select realtime (clk_id == 0 || clk_id == 5) vs monotonic (1, 4, 6, 7).
    let br_real_0 = pc;
    pc += 4; // cbz w0, .Lcg_real
    put_u32(b, pc, insn_cmp_w_imm(0, 5));
    pc += 4;
    let br_real_5 = pc;
    pc += 4; // b.eq .Lcg_real
    // Monotonic base
    put_u32(b, pc, insn_ldr_x(12, 9, 0x08)); // mono_sec
    pc += 4;
    put_u32(b, pc, insn_ldr_x(13, 9, 0x10)); // mono_nsec
    pc += 4;
    let br_common = pc;
    pc += 4; // b .Lcg_common
    // .Lcg_real:
    let lbl_cg_real = pc;
    put_u32(
        b,
        br_real_0,
        insn_cbz_w(0, ((lbl_cg_real as isize - br_real_0 as isize) / 4) as i32),
    );
    put_u32(
        b,
        br_real_5,
        insn_bcond(
            COND_EQ,
            ((lbl_cg_real as isize - br_real_5 as isize) / 4) as i32,
        ),
    );
    put_u32(b, pc, insn_ldr_x(12, 9, 0x18)); // real_sec
    pc += 4;
    put_u32(b, pc, insn_ldr_x(13, 9, 0x20)); // real_nsec
    pc += 4;

    // .Lcg_common: load cycle_last, mult, shift
    put_u32(
        b,
        br_common,
        insn_b(((pc as isize - br_common as isize) / 4) as i32),
    );
    put_u32(b, pc, insn_ldr_x(14, 9, 0x28)); // cycle_last
    pc += 4;
    put_u32(b, pc, insn_ldr_w(11, 9, 0x30)); // mult (zero-extended into x11)
    pc += 4;
    put_u32(b, pc, insn_ldr_w(6, 9, 0x34)); // shift (zero-extended into x6)
    pc += 4;

    pc = emit_compute_time(b, pc);

    // Seqlock verify
    put_u32(b, pc, INSN_DMB_ISHLD);
    pc += 4;
    put_u32(b, pc, insn_ldr_w(4, 9, 0x00));
    pc += 4;
    put_u32(b, pc, insn_cmp_w_reg(4, 10));
    pc += 4;
    put_u32(
        b,
        pc,
        insn_bcond(COND_NE, ((lbl_cg_retry as isize - pc as isize) / 4) as i32),
    );
    pc += 4;

    // Store Timespec { tv_sec = x2, tv_nsec = x3 } and return 0.
    put_u32(b, pc, insn_str_x(2, 1, 0));
    pc += 4;
    put_u32(b, pc, insn_str_x(3, 1, 8));
    pc += 4;
    put_u32(b, pc, insn_movz_w(0, 0));
    pc += 4;
    put_u32(b, pc, INSN_RET);
    pc += 4;

    // .Lcg_syscall:
    let lbl_cg_syscall = pc;
    put_u32(
        b,
        br_null_ts,
        insn_cbz_x(1, ((lbl_cg_syscall as isize - br_null_ts as isize) / 4) as i32),
    );
    put_u32(
        b,
        br_gt7,
        insn_bcond(COND_HI, ((lbl_cg_syscall as isize - br_gt7 as isize) / 4) as i32),
    );
    put_u32(
        b,
        br_eq2,
        insn_bcond(COND_EQ, ((lbl_cg_syscall as isize - br_eq2 as isize) / 4) as i32),
    );
    put_u32(
        b,
        br_eq3,
        insn_bcond(COND_EQ, ((lbl_cg_syscall as isize - br_eq3 as isize) / 4) as i32),
    );
    put_u32(b, pc, insn_movz_x(8, NR_CLOCK_GETTIME, 0));
    pc += 4;
    put_u32(b, pc, INSN_SVC0);
    pc += 4;
    put_u32(b, pc, INSN_RET);
    pc += 4;
    let fn_clock_gettime_size = pc - fn_clock_gettime;

    // --- Function 2: __kernel_gettimeofday / __vdso_gettimeofday(x0=*mut Timeval, x1=*mut Timezone) ---
    let fn_gettimeofday = pc;
    let br_null_tv = pc;
    pc += 4; // cbz x0, .Lgt_tz (patched below)

    put_u32(b, pc, insn_adrp(9, -1));
    pc += 4;

    let lbl_gt_retry = pc;
    put_u32(b, pc, insn_ldr_w(10, 9, 0x00));
    pc += 4;
    put_u32(b, pc, insn_tbnz_w(10, 0, ((lbl_gt_retry as isize - pc as isize) / 4) as i32));
    pc += 4;
    put_u32(b, pc, INSN_DMB_ISHLD);
    pc += 4;
    put_u32(b, pc, insn_ldr_x(12, 9, 0x18)); // real_sec
    pc += 4;
    put_u32(b, pc, insn_ldr_x(13, 9, 0x20)); // real_nsec
    pc += 4;
    put_u32(b, pc, insn_ldr_x(14, 9, 0x28)); // cycle_last
    pc += 4;
    put_u32(b, pc, insn_ldr_w(11, 9, 0x30)); // mult
    pc += 4;
    put_u32(b, pc, insn_ldr_w(6, 9, 0x34)); // shift
    pc += 4;

    pc = emit_compute_time(b, pc);

    // Convert nanoseconds (x3) -> microseconds: x3 = x3 / 1000
    put_u32(b, pc, insn_movz_x(5, 1000, 0));
    pc += 4;
    put_u32(b, pc, insn_udiv_x(3, 3, 5));
    pc += 4;

    // Seqlock verify
    put_u32(b, pc, INSN_DMB_ISHLD);
    pc += 4;
    put_u32(b, pc, insn_ldr_w(4, 9, 0x00));
    pc += 4;
    put_u32(b, pc, insn_cmp_w_reg(4, 10));
    pc += 4;
    put_u32(
        b,
        pc,
        insn_bcond(COND_NE, ((lbl_gt_retry as isize - pc as isize) / 4) as i32),
    );
    pc += 4;

    // Store Timeval { tv_sec = x2, tv_usec = x3 }
    put_u32(b, pc, insn_str_x(2, 0, 0));
    pc += 4;
    put_u32(b, pc, insn_str_x(3, 0, 8));
    pc += 4;

    // .Lgt_tz:
    let lbl_gt_tz = pc;
    put_u32(
        b,
        br_null_tv,
        insn_cbz_x(0, ((lbl_gt_tz as isize - br_null_tv as isize) / 4) as i32),
    );
    put_u32(b, pc, insn_cbz_x(1, 3)); // if x1 == 0 -> .Lgt_done
    pc += 4;
    put_u32(b, pc, insn_str_w(31, 1, 0)); // tz_minuteswest = 0
    pc += 4;
    put_u32(b, pc, insn_str_w(31, 1, 4)); // tz_dsttime = 0
    pc += 4;
    // .Lgt_done:
    put_u32(b, pc, insn_movz_w(0, 0));
    pc += 4;
    put_u32(b, pc, INSN_RET);
    pc += 4;
    let fn_gettimeofday_size = pc - fn_gettimeofday;

    // --- Function 3: __kernel_clock_getres(w0=clk_id, x1=*mut Timespec) ---
    let fn_clock_getres = pc;
    // Validate clockid: fast-path clocks 0, 1, 4, 5, 6, 7; forward cputime (2, 3) and invalid (> 7)
    // clocks to `__NR_clock_getres` (114) so invalid clock IDs return `-EINVAL`.
    put_u32(b, pc, insn_cmp_w_imm(0, 7));
    pc += 4;
    let br_res_gt7 = pc;
    pc += 4; // b.hi .Lres_syscall
    put_u32(b, pc, insn_cmp_w_imm(0, 2));
    pc += 4;
    let br_res_eq2 = pc;
    pc += 4; // b.eq .Lres_syscall
    put_u32(b, pc, insn_cmp_w_imm(0, 3));
    pc += 4;
    let br_res_eq3 = pc;
    pc += 4; // b.eq .Lres_syscall
    put_u32(b, pc, insn_cbz_x(1, 4)); // if x1 == 0 -> return 0
    pc += 4;
    put_u32(b, pc, insn_str_x(31, 1, 0)); // tv_sec = 0
    pc += 4;
    put_u32(b, pc, insn_movz_x(2, 1, 0)); // tv_nsec = 1
    pc += 4;
    put_u32(b, pc, insn_str_x(2, 1, 8));
    pc += 4;
    put_u32(b, pc, insn_movz_w(0, 0));
    pc += 4;
    put_u32(b, pc, INSN_RET);
    pc += 4;
    // .Lres_syscall:
    let lbl_res_syscall = pc;
    put_u32(
        b,
        br_res_gt7,
        insn_bcond(
            COND_HI,
            ((lbl_res_syscall as isize - br_res_gt7 as isize) / 4) as i32,
        ),
    );
    put_u32(
        b,
        br_res_eq2,
        insn_bcond(
            COND_EQ,
            ((lbl_res_syscall as isize - br_res_eq2 as isize) / 4) as i32,
        ),
    );
    put_u32(
        b,
        br_res_eq3,
        insn_bcond(
            COND_EQ,
            ((lbl_res_syscall as isize - br_res_eq3 as isize) / 4) as i32,
        ),
    );
    put_u32(b, pc, insn_movz_x(8, NR_CLOCK_GETRES, 0));
    pc += 4;
    put_u32(b, pc, INSN_SVC0);
    pc += 4;
    put_u32(b, pc, INSN_RET);
    pc += 4;
    let fn_clock_getres_size = pc - fn_clock_getres;

    // --- Function 4: __vdso_getcpu / __kernel_getcpu(x0=*mut u32, x1=*mut u32, x2=*mut u8) ---
    let fn_getcpu = pc;
    put_u32(b, pc, insn_mrs_tpidrro(9)); // x9 = TPIDRRO_EL0 (per-CPU ID written by kernel!)
    pc += 4;
    put_u32(b, pc, insn_cbz_x(0, 2)); // if x0 == 0 -> skip *cpu store
    pc += 4;
    put_u32(b, pc, insn_str_w(9, 0, 0)); // *cpu = cpu_id
    pc += 4;
    put_u32(b, pc, insn_cbz_x(1, 2)); // if x1 == 0 -> skip *node store
    pc += 4;
    put_u32(b, pc, insn_str_w(31, 1, 0)); // *node = 0
    pc += 4;
    put_u32(b, pc, insn_movz_w(0, 0));
    pc += 4;
    put_u32(b, pc, INSN_RET);
    pc += 4;
    let fn_getcpu_size = pc - fn_getcpu;

    // --- Function 5: __kernel_rt_sigreturn() ---
    let fn_rt_sigreturn = pc;
    put_u32(b, pc, insn_movz_x(8, NR_RT_SIGRETURN, 0));
    pc += 4;
    put_u32(b, pc, INSN_SVC0);
    pc += 4;
    put_u32(b, pc, INSN_RET);
    pc += 4;
    let fn_rt_sigreturn_size = pc - fn_rt_sigreturn;

    let text_size = pc - OFF_TEXT;
    assert!(OFF_TEXT + text_size <= OFF_SHSTRTAB);

    // -------------------------------------------------------------------------
    // 2. Build `.dynstr`, `.dynsym`, and SysV `.hash`
    // -------------------------------------------------------------------------
    let sym_specs: [(&[u8], usize, usize); 8] = [
        (b"__kernel_clock_gettime", fn_clock_gettime, fn_clock_gettime_size),
        (b"__vdso_clock_gettime", fn_clock_gettime, fn_clock_gettime_size),
        (b"__kernel_gettimeofday", fn_gettimeofday, fn_gettimeofday_size),
        (b"__vdso_gettimeofday", fn_gettimeofday, fn_gettimeofday_size),
        (b"__kernel_clock_getres", fn_clock_getres, fn_clock_getres_size),
        (b"__vdso_getcpu", fn_getcpu, fn_getcpu_size),
        (b"__kernel_getcpu", fn_getcpu, fn_getcpu_size),
        (b"__kernel_rt_sigreturn", fn_rt_sigreturn, fn_rt_sigreturn_size),
    ];

    // `.dynstr` starts with NUL byte at index 0.
    let mut str_pos = 1usize;
    let soname = b"linux-vdso.so.1";
    let soname_off = str_pos;
    put_bytes(b, OFF_DYNSTR + str_pos, soname);
    str_pos += soname.len() + 1;

    let mut buckets = [0u32; NUM_HASH_BUCKETS];
    let mut chains = [0u32; NUM_SYMS];

    let mut i = 0usize;
    while i < sym_specs.len() {
        let (name, addr, size) = sym_specs[i];
        let sym_idx = i + 1; // index 0 is STN_UNDEF
        let name_off = str_pos;
        put_bytes(b, OFF_DYNSTR + str_pos, name);
        str_pos += name.len() + 1;

        // Elf64_Sym (24 bytes): st_name(4), st_info(1), st_other(1), st_shndx(2), st_value(8), st_size(8)
        let sym_off = OFF_DYNSYM + sym_idx * 24;
        put_u32(b, sym_off, name_off as u32);
        b[sym_off + 4] = ST_INFO_GLOBAL_FUNC;
        b[sym_off + 5] = 0; // STV_DEFAULT
        put_u16(b, sym_off + 6, SHN_TEXT);
        put_u64(b, sym_off + 8, addr as u64);
        put_u64(b, sym_off + 16, size as u64);

        // Insert into SysV hash bucket chain.
        let h = (elf_hash(name) as usize) % NUM_HASH_BUCKETS;
        chains[sym_idx] = buckets[h];
        buckets[h] = sym_idx as u32;

        i += 1;
    }
    let dynstr_size = str_pos;
    assert!(OFF_DYNSTR + dynstr_size <= OFF_TEXT);

    // Write `.hash`: nbucket, nchain, buckets[8], chains[9].
    put_u32(b, OFF_HASH, NUM_HASH_BUCKETS as u32);
    put_u32(b, OFF_HASH + 4, NUM_SYMS as u32);
    let mut bi = 0;
    while bi < NUM_HASH_BUCKETS {
        put_u32(b, OFF_HASH + 8 + bi * 4, buckets[bi]);
        bi += 1;
    }
    let mut ci = 0;
    while ci < NUM_SYMS {
        put_u32(
            b,
            OFF_HASH + 8 + NUM_HASH_BUCKETS * 4 + ci * 4,
            chains[ci],
        );
        ci += 1;
    }
    let hash_size = (2 + NUM_HASH_BUCKETS + NUM_SYMS) * 4;

    // -------------------------------------------------------------------------
    // 3. Build `.dynamic` (Elf64_Dyn = 16 bytes each)
    // -------------------------------------------------------------------------
    let dyn_entries: [(u64, u64); 7] = [
        (DT_SONAME, soname_off as u64),
        (DT_HASH, OFF_HASH as u64),
        (DT_STRTAB, OFF_DYNSTR as u64),
        (DT_SYMTAB, OFF_DYNSYM as u64),
        (DT_STRSZ, dynstr_size as u64),
        (DT_SYMENT, 24),
        (DT_NULL, 0),
    ];
    let mut di = 0;
    while di < dyn_entries.len() {
        put_u64(b, OFF_DYNAMIC + di * 16, dyn_entries[di].0);
        put_u64(b, OFF_DYNAMIC + di * 16 + 8, dyn_entries[di].1);
        di += 1;
    }
    let dynamic_size = dyn_entries.len() * 16;

    // -------------------------------------------------------------------------
    // 4. Build `.shstrtab` & Section Headers (7 sections)
    // -------------------------------------------------------------------------
    let shnames: [&[u8]; 6] = [
        b".hash",
        b".dynsym",
        b".dynstr",
        b".dynamic",
        b".text",
        b".shstrtab",
    ];
    let mut sh_name_offs = [0u32; 6];
    let mut sp = 1usize;
    let mut si = 0;
    while si < shnames.len() {
        sh_name_offs[si] = sp as u32;
        put_bytes(b, OFF_SHSTRTAB + sp, shnames[si]);
        sp += shnames[si].len() + 1;
        si += 1;
    }
    let shstrtab_size = sp;

    // Helper closure-equivalent: write Elf64_Shdr (64 bytes) at section index `idx`.
    let shdrs: [(u32, u32, u64, u64, u64, u64, u32, u32, u64, u64); 6] = [
        // (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize)
        (sh_name_offs[0], SHT_HASH, SHF_ALLOC, OFF_HASH as u64, OFF_HASH as u64, hash_size as u64, 2, 0, 4, 4),
        (sh_name_offs[1], SHT_DYNSYM, SHF_ALLOC, OFF_DYNSYM as u64, OFF_DYNSYM as u64, (NUM_SYMS * 24) as u64, 3, 1, 8, 24),
        (sh_name_offs[2], SHT_STRTAB, SHF_ALLOC, OFF_DYNSTR as u64, OFF_DYNSTR as u64, dynstr_size as u64, 0, 0, 1, 0),
        (sh_name_offs[3], SHT_DYNAMIC, SHF_ALLOC, OFF_DYNAMIC as u64, OFF_DYNAMIC as u64, dynamic_size as u64, 3, 0, 8, 16),
        (sh_name_offs[4], SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, OFF_TEXT as u64, OFF_TEXT as u64, text_size as u64, 0, 0, 16, 0),
        (sh_name_offs[5], SHT_STRTAB, 0, 0, OFF_SHSTRTAB as u64, shstrtab_size as u64, 0, 0, 1, 0),
    ];
    let mut shi = 0;
    while shi < shdrs.len() {
        let s = shdrs[shi];
        let off = OFF_SHDR + (shi + 1) * 64;
        put_u32(b, off + 0, s.0);
        put_u32(b, off + 4, s.1);
        put_u64(b, off + 8, s.2);
        put_u64(b, off + 16, s.3);
        put_u64(b, off + 24, s.4);
        put_u64(b, off + 32, s.5);
        put_u32(b, off + 40, s.6);
        put_u32(b, off + 44, s.7);
        put_u64(b, off + 48, s.8);
        put_u64(b, off + 56, s.9);
        shi += 1;
    }

    // -------------------------------------------------------------------------
    // 5. Write ELF64 Header & Program Headers (`PT_LOAD` + `PT_DYNAMIC`)
    // -------------------------------------------------------------------------
    put_bytes(b, OFF_EHDR, &ELFMAG);
    b[OFF_EHDR + 4] = ELFCLASS64;
    b[OFF_EHDR + 5] = ELFDATA2LSB;
    b[OFF_EHDR + 6] = EV_CURRENT;
    put_u16(b, OFF_EHDR + 16, ET_DYN);
    put_u16(b, OFF_EHDR + 18, EM_AARCH64);
    put_u32(b, OFF_EHDR + 20, 1);
    put_u64(b, OFF_EHDR + 24, fn_clock_gettime as u64); // e_entry
    put_u64(b, OFF_EHDR + 32, OFF_PHDR as u64); // e_phoff
    put_u64(b, OFF_EHDR + 40, OFF_SHDR as u64); // e_shoff
    put_u32(b, OFF_EHDR + 48, 0); // e_flags
    put_u16(b, OFF_EHDR + 52, 64); // e_ehsize
    put_u16(b, OFF_EHDR + 54, 56); // e_phentsize
    put_u16(b, OFF_EHDR + 56, 2); // e_phnum
    put_u16(b, OFF_EHDR + 58, 64); // e_shentsize
    put_u16(b, OFF_EHDR + 60, 7); // e_shnum
    put_u16(b, OFF_EHDR + 62, 6); // e_shstrndx (.shstrtab)

    // PT_LOAD (4 KiB R-X covering the full vDSO image)
    let p0 = OFF_PHDR;
    put_u32(b, p0 + 0, PT_LOAD);
    put_u32(b, p0 + 4, PF_R | PF_X);
    put_u64(b, p0 + 8, 0);
    put_u64(b, p0 + 16, 0);
    put_u64(b, p0 + 24, 0);
    put_u64(b, p0 + 32, VDSO_SIZE as u64);
    put_u64(b, p0 + 40, VDSO_SIZE as u64);
    put_u64(b, p0 + 48, PAGE_SIZE as u64);

    // PT_DYNAMIC (R-- pointing to `.dynamic`)
    let p1 = OFF_PHDR + 56;
    put_u32(b, p1 + 0, PT_DYNAMIC);
    put_u32(b, p1 + 4, PF_R);
    put_u64(b, p1 + 8, OFF_DYNAMIC as u64);
    put_u64(b, p1 + 16, OFF_DYNAMIC as u64);
    put_u64(b, p1 + 24, OFF_DYNAMIC as u64);
    put_u64(b, p1 + 32, dynamic_size as u64);
    put_u64(b, p1 + 40, dynamic_size as u64);
    put_u64(b, p1 + 48, 8);

    let offsets = VdsoOffsets {
        clock_gettime: fn_clock_gettime,
        clock_gettime_size: fn_clock_gettime_size,
        gettimeofday: fn_gettimeofday,
        gettimeofday_size: fn_gettimeofday_size,
        clock_getres: fn_clock_getres,
        clock_getres_size: fn_clock_getres_size,
        getcpu: fn_getcpu,
        getcpu_size: fn_getcpu_size,
        rt_sigreturn: fn_rt_sigreturn,
        rt_sigreturn_size: fn_rt_sigreturn_size,
    };

    (page, offsets)
}

const BUILT_VDSO: (VdsoImagePage, VdsoOffsets) = build_vdso();

/// Statically linked 4 KiB-aligned AArch64 ELF64 vDSO page.
pub static VDSO_PAGE: VdsoImagePage = BUILT_VDSO.0;

/// Offsets of exported functions inside [`VDSO_PAGE`].
pub const VDSO_OFFSETS: VdsoOffsets = BUILT_VDSO.1;

/// Return the raw 4 KiB AArch64 ELF64 vDSO byte slice (suitable for mapping at `AT_SYSINFO_EHDR`).
#[inline]
pub fn vdso_image() -> &'static [u8] {
    &VDSO_PAGE.bytes
}

/// Physical address of the 4 KiB-aligned vDSO ELF64 code page (map R-X at `vdso_base`).
#[inline]
pub fn vdso_code_pa() -> PhysAddr {
    let va = &VDSO_PAGE.bytes as *const u8 as u64;
    PhysAddr::new(va.saturating_sub(HHDM_OFFSET))
}

/// Physical address of the 4 KiB-aligned `VdsoData` (vvar) page (map R-- at `vdso_base - 4096`).
#[inline]
pub fn vdso_vvar_pa() -> PhysAddr {
    KernelServices::vdso_page_va().to_phys(HHDM_OFFSET)
}

/// Look up an exported symbol in the vDSO via its SysV `.hash` / `.dynsym` / `.dynstr` tables,
/// returning its offset from `vdso_base`.
pub fn lookup_vdso_symbol(name: &str) -> Option<usize> {
    let bytes = vdso_image();
    let needle = name.as_bytes();
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ])
    };

    let nbucket = read_u32(OFF_HASH) as usize;
    let nchain = read_u32(OFF_HASH + 4) as usize;
    if nbucket == 0 {
        return None;
    }

    let bucket_idx = (elf_hash(needle) as usize) % nbucket;
    let mut sym_idx = read_u32(OFF_HASH + 8 + bucket_idx * 4) as usize;

    let mut steps = 0usize;
    while sym_idx != 0 && sym_idx < nchain && steps < nchain {
        let sym_off = OFF_DYNSYM + sym_idx * 24;
        let st_name = read_u32(sym_off) as usize;
        let st_value = read_u64(sym_off + 8) as usize;

        let str_start = OFF_DYNSTR + st_name;
        if str_start < OFF_TEXT {
            let tail = &bytes[str_start..OFF_TEXT];
            if let Some(nul) = tail.iter().position(|&c| c == 0) {
                if &tail[..nul] == needle {
                    return Some(st_value);
                }
            }
        }
        sym_idx = read_u32(OFF_HASH + 8 + nbucket * 4 + sym_idx * 4) as usize;
        steps += 1;
    }
    None
}
