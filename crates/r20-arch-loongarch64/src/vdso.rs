//! Embedded LoongArch64 ELF64 vDSO (`linux-vdso.so.1`) and shared `VdsoData` page.
//!
//! Exports zero-trap `__vdso_clock_gettime` (`rdtime.d` + seqlock `VdsoData`),
//! `__vdso_gettimeofday`, `__vdso_getcpu` (`rdtime.d $zero, $t0` reading `CSR.TID`),
//! and `__vdso_rt_sigreturn` with `LINUX_5.10` symbol versioning.
//!
//! Layout contract for mapping into userspace:
//! - `[vdso_base - 0x1000, vdso_base)`: read-only `VdsoData` page (`vdso_data_pa()`)
//! - `[vdso_base, vdso_base + 0x1000)`: read+exec `VDSO_ELF` page (`vdso_elf_bytes()`)
//! The vDSO `.text` locates `VdsoData` PC-relatively via `pcalau12i $t6, -1`, so it
//! works at any user load address (including ASLR) with zero relocations.

use r20_core::addr::{PhysAddr, PAGE_SIZE};
use r20_core::elf::{
    ELFCLASS64, ELFDATA2LSB, ELFMAG, EM_LOONGARCH, ET_DYN, EV_CURRENT, PF_R, PF_X, PT_DYNAMIC,
    PT_LOAD,
};
use r20_core::services::KernelServices;
use r20_core::time::{compute_mult_shift, Timespec, VdsoData};

use crate::csr::dmw_to_phys;

/// Size of the embedded LoongArch64 vDSO ELF64 image (one 4 KiB page).
pub const VDSO_SIZE: usize = PAGE_SIZE;

// ELF64 LoongArch flags: EF_LOONGARCH_ABI_DOUBLE_FLOAT (0x3) | EF_LOONGARCH_OBJABI_V1 (0x40).
const EF_LOONGARCH_LP64D_V1: u32 = 0x43;

// Fixed offsets inside the 4 KiB vDSO image (file offset == virtual offset).
const PHDR_OFF: usize = 0x040;
const DYNAMIC_OFF: usize = 0x0B0;
const DYNAMIC_COUNT: usize = 10;
const DYNAMIC_SIZE: usize = DYNAMIC_COUNT * 16; // 0xA0 (ends at 0x150)

const DYNSYM_OFF: usize = 0x180;
const DYNSYM_COUNT: usize = 6;
const DYNSYM_ENTSIZE: usize = 24;

const DYNSTR_OFF: usize = 0x240;
const HASH_OFF: usize = 0x2E0;
const HASH_NBUCKET: usize = 7;

const VERSYM_OFF: usize = 0x340;
const VERDEF_OFF: usize = 0x360;

/// Virtual/file offset of `.text` inside the vDSO ELF64 page.
pub const VDSO_TEXT_OFF: usize = 0x400;
/// Offset of `__vdso_clock_gettime` relative to `vdso_base`.
pub const VDSO_CLOCK_GETTIME_OFF: usize = VDSO_TEXT_OFF;
/// Offset of `__vdso_gettimeofday` relative to `vdso_base`.
pub const VDSO_GETTIMEOFDAY_OFF: usize = VDSO_TEXT_OFF + 0xE4;
/// Offset of `__vdso_getcpu` relative to `vdso_base`.
pub const VDSO_GETCPU_OFF: usize = VDSO_TEXT_OFF + 0x188;
/// Offset of `__vdso_rt_sigreturn` relative to `vdso_base`.
pub const VDSO_RT_SIGRETURN_OFF: usize = VDSO_TEXT_OFF + 0x1A4;

const SHSTRTAB_OFF: usize = 0x700;
const SHDR_OFF: usize = 0x800;
const SHDR_COUNT: usize = 9;

// Dynamic tags.
const DT_NULL: u64 = 0;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;
const DT_VERSYM: u64 = 0x6FFF_FFF0;
const DT_VERDEF: u64 = 0x6FFF_FFFC;
const DT_VERDEFNUM: u64 = 0x6FFF_FFFD;

// Section header types & flags.
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHT_HASH: u32 = 5;
const SHT_DYNAMIC: u32 = 6;
const SHT_DYNSYM: u32 = 11;
const SHT_GNU_VERDEF: u32 = 0x6FFF_FFFD;
const SHT_GNU_VERSYM: u32 = 0x6FFF_FFFF;

const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

// Symbol table constants.
const STB_GLOBAL: u8 = 1;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const SHN_ABS: u16 = 0xFFF1;

// Dynamic string table bytes (offsets computed directly below).
const DYNSTR_BYTES: &[u8] =
    b"\0linux-vdso.so.1\0LINUX_5.10\0__vdso_clock_gettime\0__vdso_gettimeofday\0__vdso_getcpu\0__vdso_rt_sigreturn\0";

const STR_SONAME: u32 = 1; // "linux-vdso.so.1" (16B with NUL)
const STR_VER: u32 = 17; // "LINUX_5.10" (11B with NUL)
const STR_CLOCK_GETTIME: u32 = 28; // "__vdso_clock_gettime" (21B with NUL)
const STR_GETTIMEOFDAY: u32 = 49; // "__vdso_gettimeofday" (20B with NUL)
const STR_GETCPU: u32 = 69; // "__vdso_getcpu" (14B with NUL)
const STR_RT_SIGRETURN: u32 = 83; // "__vdso_rt_sigreturn" (20B with NUL)

const SHSTRTAB_BYTES: &[u8] =
    b"\0.text\0.dynamic\0.dynsym\0.dynstr\0.hash\0.gnu.version\0.gnu.version_d\0.shstrtab\0";

/// Verified LoongArch64 machine code for `__vdso_clock_gettime`, `__vdso_gettimeofday`,
/// `__vdso_getcpu`, and `__vdso_rt_sigreturn` (assembled and checked via `loongarch64-linux-gnu-objdump`).
const VDSO_CODE: &[u32] = &[
    // --- __vdso_clock_gettime (offset +0x000, size 0xE4) ---
    0x4000_30A0, // beqz        $a1, +48        -> .Lcg_syscall (+0x30)
    0x4000_3880, // beqz        $a0, +56        -> .Lcg_is_rt   (+0x3c)
    0x0280_140C, // li.w        $t0, 5          (CLOCK_REALTIME_COARSE)
    0x5800_308C, // beq         $a0, $t0, +48   -> .Lcg_is_rt   (+0x3c)
    0x0280_040C, // li.w        $t0, 1          (CLOCK_MONOTONIC)
    0x5800_308C, // beq         $a0, $t0, +48   -> .Lcg_is_mono (+0x44)
    0x0280_100C, // li.w        $t0, 4          (CLOCK_MONOTONIC_RAW)
    0x5800_288C, // beq         $a0, $t0, +40   -> .Lcg_is_mono (+0x44)
    0x0280_180C, // li.w        $t0, 6          (CLOCK_MONOTONIC_COARSE)
    0x5800_208C, // beq         $a0, $t0, +32   -> .Lcg_is_mono (+0x44)
    0x0280_1C0C, // li.w        $t0, 7          (CLOCK_BOOTTIME)
    0x5800_188C, // beq         $a0, $t0, +24   -> .Lcg_is_mono (+0x44)
    // .Lcg_syscall (+0x30):
    0x0281_C40B, // li.w        $a7, 113        (__NR_clock_gettime)
    0x002B_0000, // syscall     0
    0x4C00_0020, // ret
    // .Lcg_is_rt (+0x3c):
    0x0280_0414, // li.w        $t8, 1
    0x5000_0800, // b           +8              -> .Lcg_start   (+0x48)
    // .Lcg_is_mono (+0x44):
    0x0015_0014, // move        $t8, $zero
    // .Lcg_start (+0x48):
    0x1BFF_FFF2, // pcalau12i   $t6, -1         ($t6 = vdso_base - 0x1000 = &VdsoData)
    // .Lcg_retry (+0x4c):
    0x2A80_024C, // ld.wu       $t0, $t6, 0     (seq)
    0x0340_058D, // andi        $t1, $t0, 1
    0x47FF_F9BF, // bnez        $t1, -8         -> .Lcg_retry
    0x3872_0000, // dbar        0
    0x4000_1280, // beqz        $t8, +16        -> .Lcg_load_mono (+0x6c)
    0x28C0_624F, // ld.d        $t3, $t6, 24    (real_sec)
    0x28C0_8250, // ld.d        $t4, $t6, 32    (real_nsec)
    0x5000_0C00, // b           +12             -> .Lcg_load_common (+0x74)
    // .Lcg_load_mono (+0x6c):
    0x28C0_224F, // ld.d        $t3, $t6, 8     (mono_sec)
    0x28C0_4250, // ld.d        $t4, $t6, 16    (mono_nsec)
    // .Lcg_load_common (+0x74):
    0x28C0_A24E, // ld.d        $t2, $t6, 40    (cycle_last)
    0x2A80_C251, // ld.wu       $t5, $t6, 48    (mult)
    0x2A80_D253, // ld.wu       $t7, $t6, 52    (shift)
    0x0000_6809, // rdtime.d    $a5, $zero
    0x3872_0000, // dbar        0
    0x2A80_0247, // ld.wu       $a3, $t6, 0     (seq2)
    0x5FFF_C0EC, // bne         $a3, $t0, -64   -> .Lcg_retry
    0x0011_B929, // sub.d       $a5, $a5, $t2
    0x6400_0920, // bgez        $a5, +8         -> .Lcg_pos (clamp backward SMP skew)
    0x0015_0009, // move        $a5, $zero
    // .Lcg_pos (+0x9c):
    0x001E_C528, // mulh.du     $a4, $a5, $t5
    0x001D_C529, // mul.d       $a5, $a5, $t5
    0x4000_1A60, // beqz        $t7, +24        -> .Lcg_shift_done (+0xbc)
    0x0019_4D29, // srl.d       $a5, $a5, $t7
    0x0281_0006, // li.w        $a2, 64
    0x0011_4CC6, // sub.w       $a2, $a2, $t7
    0x0018_9908, // sll.d       $a4, $a4, $a2
    0x0015_2129, // or          $a5, $a5, $a4
    // .Lcg_shift_done (+0xbc):
    0x0010_A610, // add.d       $t4, $t4, $a5
    0x1477_3588, // lu12i.w     $a4, 0x3b9ac
    0x03A8_0108, // ori         $a4, $a4, 0xa00 (1_000_000_000)
    0x0023_2206, // div.du      $a2, $t4, $a4
    0x0023_A210, // mod.du      $t4, $t4, $a4
    0x0010_99EF, // add.d       $t3, $t3, $a2
    0x29C0_00AF, // st.d        $t3, $a1, 0
    0x29C0_20B0, // st.d        $t4, $a1, 8
    0x0015_0004, // move        $a0, $zero
    0x4C00_0020, // ret
    // --- __vdso_gettimeofday (offset +0x0e4, size 0xA4) ---
    0x4000_9080, // beqz        $a0, +144       -> .Lgt_tz (+0x174)
    0x1BFF_FFF2, // pcalau12i   $t6, -1
    // .Lgt_retry (+0xec):
    0x2A80_024C, // ld.wu       $t0, $t6, 0
    0x0340_058D, // andi        $t1, $t0, 1
    0x47FF_F9BF, // bnez        $t1, -8         -> .Lgt_retry
    0x3872_0000, // dbar        0
    0x28C0_624F, // ld.d        $t3, $t6, 24    (real_sec)
    0x28C0_8250, // ld.d        $t4, $t6, 32    (real_nsec)
    0x28C0_A24E, // ld.d        $t2, $t6, 40    (cycle_last)
    0x2A80_C251, // ld.wu       $t5, $t6, 48    (mult)
    0x2A80_D253, // ld.wu       $t7, $t6, 52    (shift)
    0x0000_6809, // rdtime.d    $a5, $zero
    0x3872_0000, // dbar        0
    0x2A80_0247, // ld.wu       $a3, $t6, 0
    0x5FFF_D0EC, // bne         $a3, $t0, -48   -> .Lgt_retry
    0x0011_B929, // sub.d       $a5, $a5, $t2
    0x6400_0920, // bgez        $a5, +8         -> .Lgt_pos (clamp backward SMP skew)
    0x0015_0009, // move        $a5, $zero
    // .Lgt_pos (+0x12c):
    0x001E_C528, // mulh.du     $a4, $a5, $t5
    0x001D_C529, // mul.d       $a5, $a5, $t5
    0x4000_1A60, // beqz        $t7, +24        -> .Lgt_shift_done (+0x14c)
    0x0019_4D29, // srl.d       $a5, $a5, $t7
    0x0281_0006, // li.w        $a2, 64
    0x0011_4CC6, // sub.w       $a2, $a2, $t7
    0x0018_9908, // sll.d       $a4, $a4, $a2
    0x0015_2129, // or          $a5, $a5, $a4
    // .Lgt_shift_done (+0x14c):
    0x0010_A610, // add.d       $t4, $t4, $a5
    0x1477_3588, // lu12i.w     $a4, 0x3b9ac
    0x03A8_0108, // ori         $a4, $a4, 0xa00
    0x0023_2206, // div.du      $a2, $t4, $a4
    0x0023_A210, // mod.du      $t4, $t4, $a4
    0x0010_99EF, // add.d       $t3, $t3, $a2
    0x028F_A008, // li.w        $a4, 1000
    0x0023_2210, // div.du      $t4, $t4, $a4
    0x29C0_008F, // st.d        $t3, $a0, 0
    0x29C0_2090, // st.d        $t4, $a0, 8
    // .Lgt_tz (+0x174):
    0x4000_0CA0, // beqz        $a1, +12        -> .Lgt_done (+0x180)
    0x2980_00A0, // st.w        $zero, $a1, 0
    0x2980_10A0, // st.w        $zero, $a1, 4
    // .Lgt_done (+0x180):
    0x0015_0004, // move        $a0, $zero
    0x4C00_0020, // ret
    // --- __vdso_getcpu (offset +0x188, size 0x1C) ---
    0x0000_6980, // rdtime.d    $zero, $t0      ($t0 = CSR.TID = logical cpu_id)
    0x4000_0880, // beqz        $a0, +8         -> .Lgc_node (+0x194)
    0x2980_008C, // st.w        $t0, $a0, 0
    // .Lgc_node (+0x194):
    0x4000_08A0, // beqz        $a1, +8         -> .Lgc_done (+0x19c)
    0x2980_00A0, // st.w        $zero, $a1, 0
    // .Lgc_done (+0x19c):
    0x0015_0004, // move        $a0, $zero
    0x4C00_0020, // ret
    // --- __vdso_rt_sigreturn (offset +0x1a4, size 0x08) ---
    0x0282_2C0B, // li.w        $a7, 139        (__NR_rt_sigreturn)
    0x002B_0000, // syscall     0
];

/// Standard ELF SYSV symbol hash function.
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

const fn put_u16(buf: &mut [u8; VDSO_SIZE], off: usize, v: u16) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
}

const fn put_u32(buf: &mut [u8; VDSO_SIZE], off: usize, v: u32) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

const fn put_u64(buf: &mut [u8; VDSO_SIZE], off: usize, v: u64) {
    let b = v.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

const fn put_bytes(buf: &mut [u8; VDSO_SIZE], off: usize, src: &[u8]) {
    let mut i = 0;
    while i < src.len() {
        buf[off + i] = src[i];
        i += 1;
    }
}

const fn put_phdr(
    buf: &mut [u8; VDSO_SIZE],
    idx: usize,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    let o = PHDR_OFF + idx * 56;
    put_u32(buf, o, p_type);
    put_u32(buf, o + 4, p_flags);
    put_u64(buf, o + 8, p_offset);
    put_u64(buf, o + 16, p_vaddr);
    put_u64(buf, o + 24, p_vaddr);
    put_u64(buf, o + 32, p_filesz);
    put_u64(buf, o + 40, p_memsz);
    put_u64(buf, o + 48, p_align);
}

const fn put_dyn(buf: &mut [u8; VDSO_SIZE], idx: usize, tag: u64, val: u64) {
    let o = DYNAMIC_OFF + idx * 16;
    put_u64(buf, o, tag);
    put_u64(buf, o + 8, val);
}

const fn put_sym(
    buf: &mut [u8; VDSO_SIZE],
    idx: usize,
    st_name: u32,
    st_info: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    let o = DYNSYM_OFF + idx * DYNSYM_ENTSIZE;
    put_u32(buf, o, st_name);
    buf[o + 4] = st_info;
    buf[o + 5] = 0; // STV_DEFAULT
    put_u16(buf, o + 6, st_shndx);
    put_u64(buf, o + 8, st_value);
    put_u64(buf, o + 16, st_size);
}

#[allow(clippy::too_many_arguments)]
const fn put_shdr(
    buf: &mut [u8; VDSO_SIZE],
    idx: usize,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    let o = SHDR_OFF + idx * 64;
    put_u32(buf, o, sh_name);
    put_u32(buf, o + 4, sh_type);
    put_u64(buf, o + 8, sh_flags);
    put_u64(buf, o + 16, sh_addr);
    put_u64(buf, o + 24, sh_offset);
    put_u64(buf, o + 32, sh_size);
    put_u32(buf, o + 40, sh_link);
    put_u32(buf, o + 44, sh_info);
    put_u64(buf, o + 48, sh_addralign);
    put_u64(buf, o + 56, sh_entsize);
}

/// Build the complete 4 KiB LoongArch64 ELF64 vDSO shared object at compile time.
const fn build_vdso_elf() -> [u8; VDSO_SIZE] {
    let mut img = [0u8; VDSO_SIZE];

    // 1. ELF64 Header (64 bytes)
    put_bytes(&mut img, 0, &ELFMAG);
    img[4] = ELFCLASS64;
    img[5] = ELFDATA2LSB;
    img[6] = EV_CURRENT;
    put_u16(&mut img, 16, ET_DYN);
    put_u16(&mut img, 18, EM_LOONGARCH);
    put_u32(&mut img, 20, 1); // EV_CURRENT
    put_u64(&mut img, 24, VDSO_TEXT_OFF as u64); // e_entry
    put_u64(&mut img, 32, PHDR_OFF as u64); // e_phoff
    put_u64(&mut img, 40, SHDR_OFF as u64); // e_shoff
    put_u32(&mut img, 48, EF_LOONGARCH_LP64D_V1);
    put_u16(&mut img, 52, 64); // e_ehsize
    put_u16(&mut img, 54, 56); // e_phentsize
    put_u16(&mut img, 56, 2); // e_phnum
    put_u16(&mut img, 58, 64); // e_shentsize
    put_u16(&mut img, 60, SHDR_COUNT as u16); // e_shnum
    put_u16(&mut img, 62, (SHDR_COUNT - 1) as u16); // e_shstrndx

    // 2. Program Headers: PT_LOAD (RX entire page) + PT_DYNAMIC (R)
    put_phdr(
        &mut img,
        0,
        PT_LOAD,
        PF_R | PF_X,
        0,
        0,
        VDSO_SIZE as u64,
        VDSO_SIZE as u64,
        PAGE_SIZE as u64,
    );
    put_phdr(
        &mut img,
        1,
        PT_DYNAMIC,
        PF_R,
        DYNAMIC_OFF as u64,
        DYNAMIC_OFF as u64,
        DYNAMIC_SIZE as u64,
        DYNAMIC_SIZE as u64,
        8,
    );

    // 3. `.dynamic`
    put_dyn(&mut img, 0, DT_HASH, HASH_OFF as u64);
    put_dyn(&mut img, 1, DT_STRTAB, DYNSTR_OFF as u64);
    put_dyn(&mut img, 2, DT_SYMTAB, DYNSYM_OFF as u64);
    put_dyn(&mut img, 3, DT_STRSZ, DYNSTR_BYTES.len() as u64);
    put_dyn(&mut img, 4, DT_SYMENT, DYNSYM_ENTSIZE as u64);
    put_dyn(&mut img, 5, DT_SONAME, STR_SONAME as u64);
    put_dyn(&mut img, 6, DT_VERSYM, VERSYM_OFF as u64);
    put_dyn(&mut img, 7, DT_VERDEF, VERDEF_OFF as u64);
    put_dyn(&mut img, 8, DT_VERDEFNUM, 2);
    put_dyn(&mut img, 9, DT_NULL, 0);

    // 4. `.dynsym` (6 symbols)
    // [0]: STN_UNDEF (all zeros)
    // [1]: LINUX_5.10 version marker
    put_sym(&mut img, 1, STR_VER, (STB_GLOBAL << 4) | STT_OBJECT, SHN_ABS, 0, 0);
    // [2]: __vdso_clock_gettime
    put_sym(
        &mut img,
        2,
        STR_CLOCK_GETTIME,
        (STB_GLOBAL << 4) | STT_FUNC,
        1,
        VDSO_CLOCK_GETTIME_OFF as u64,
        0xE4,
    );
    // [3]: __vdso_gettimeofday
    put_sym(
        &mut img,
        3,
        STR_GETTIMEOFDAY,
        (STB_GLOBAL << 4) | STT_FUNC,
        1,
        VDSO_GETTIMEOFDAY_OFF as u64,
        0xA4,
    );
    // [4]: __vdso_getcpu
    put_sym(
        &mut img,
        4,
        STR_GETCPU,
        (STB_GLOBAL << 4) | STT_FUNC,
        1,
        VDSO_GETCPU_OFF as u64,
        0x1C,
    );
    // [5]: __vdso_rt_sigreturn
    put_sym(
        &mut img,
        5,
        STR_RT_SIGRETURN,
        (STB_GLOBAL << 4) | STT_FUNC,
        1,
        VDSO_RT_SIGRETURN_OFF as u64,
        0x08,
    );

    // 5. `.dynstr`
    put_bytes(&mut img, DYNSTR_OFF, DYNSTR_BYTES);

    // 6. `.hash` (classic ELF SYSV hash table)
    let mut buckets = [0u32; HASH_NBUCKET];
    let mut chains = [0u32; DYNSYM_COUNT];
    let sym_names: [&[u8]; 5] = [
        b"LINUX_5.10",
        b"__vdso_clock_gettime",
        b"__vdso_gettimeofday",
        b"__vdso_getcpu",
        b"__vdso_rt_sigreturn",
    ];
    let mut i = 0;
    while i < sym_names.len() {
        let sym_idx = (i + 1) as u32;
        let b = (elf_hash(sym_names[i]) as usize) % HASH_NBUCKET;
        chains[sym_idx as usize] = buckets[b];
        buckets[b] = sym_idx;
        i += 1;
    }
    put_u32(&mut img, HASH_OFF, HASH_NBUCKET as u32);
    put_u32(&mut img, HASH_OFF + 4, DYNSYM_COUNT as u32);
    let mut b = 0;
    while b < HASH_NBUCKET {
        put_u32(&mut img, HASH_OFF + 8 + b * 4, buckets[b]);
        b += 1;
    }
    let mut c = 0;
    while c < DYNSYM_COUNT {
        put_u32(&mut img, HASH_OFF + 8 + HASH_NBUCKET * 4 + c * 4, chains[c]);
        c += 1;
    }

    // 7. `.gnu.version` (DT_VERSYM: u16 per symbol)
    put_u16(&mut img, VERSYM_OFF, 0); // STN_UNDEF
    let mut s = 1;
    while s < DYNSYM_COUNT {
        put_u16(&mut img, VERSYM_OFF + s * 2, 2); // version index 2 = LINUX_5.10
        s += 1;
    }

    // 8. `.gnu.version_d` (DT_VERDEF: base "linux-vdso.so.1" + "LINUX_5.10")
    // Entry 0 (base): Verdef (20B) + Verdaux (8B) = 28B
    put_u16(&mut img, VERDEF_OFF, 1); // vd_version
    put_u16(&mut img, VERDEF_OFF + 2, 1); // VER_FLG_BASE
    put_u16(&mut img, VERDEF_OFF + 4, 1); // vd_ndx = 1
    put_u16(&mut img, VERDEF_OFF + 6, 1); // vd_cnt = 1
    put_u32(&mut img, VERDEF_OFF + 8, elf_hash(b"linux-vdso.so.1"));
    put_u32(&mut img, VERDEF_OFF + 12, 20); // vd_aux
    put_u32(&mut img, VERDEF_OFF + 16, 28); // vd_next -> Entry 1
    put_u32(&mut img, VERDEF_OFF + 20, STR_SONAME); // vda_name
    put_u32(&mut img, VERDEF_OFF + 24, 0); // vda_next
    // Entry 1 (LINUX_5.10): Verdef (20B) + Verdaux (8B)
    let v1 = VERDEF_OFF + 28;
    put_u16(&mut img, v1, 1); // vd_version
    put_u16(&mut img, v1 + 2, 0); // vd_flags
    put_u16(&mut img, v1 + 4, 2); // vd_ndx = 2
    put_u16(&mut img, v1 + 6, 1); // vd_cnt = 1
    put_u32(&mut img, v1 + 8, elf_hash(b"LINUX_5.10"));
    put_u32(&mut img, v1 + 12, 20); // vd_aux
    put_u32(&mut img, v1 + 16, 0); // vd_next = 0 (end)
    put_u32(&mut img, v1 + 20, STR_VER); // vda_name
    put_u32(&mut img, v1 + 24, 0); // vda_next

    // 9. `.text`: LoongArch64 instructions
    let mut k = 0;
    while k < VDSO_CODE.len() {
        put_u32(&mut img, VDSO_TEXT_OFF + k * 4, VDSO_CODE[k]);
        k += 1;
    }

    // 10. `.shstrtab` & Section Headers (for readelf/objdump & symbol tools)
    put_bytes(&mut img, SHSTRTAB_OFF, SHSTRTAB_BYTES);
    // [0]: SHT_NULL (zeros)
    // [1]: .text
    put_shdr(
        &mut img,
        1,
        1,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        VDSO_TEXT_OFF as u64,
        VDSO_TEXT_OFF as u64,
        (VDSO_CODE.len() * 4) as u64,
        0,
        0,
        16,
        0,
    );
    // [2]: .dynamic
    put_shdr(
        &mut img,
        2,
        7,
        SHT_DYNAMIC,
        SHF_ALLOC,
        DYNAMIC_OFF as u64,
        DYNAMIC_OFF as u64,
        DYNAMIC_SIZE as u64,
        4,
        0,
        8,
        16,
    );
    // [3]: .dynsym
    put_shdr(
        &mut img,
        3,
        16,
        SHT_DYNSYM,
        SHF_ALLOC,
        DYNSYM_OFF as u64,
        DYNSYM_OFF as u64,
        (DYNSYM_COUNT * DYNSYM_ENTSIZE) as u64,
        4,
        1,
        8,
        DYNSYM_ENTSIZE as u64,
    );
    // [4]: .dynstr
    put_shdr(
        &mut img,
        4,
        24,
        SHT_STRTAB,
        SHF_ALLOC,
        DYNSTR_OFF as u64,
        DYNSTR_OFF as u64,
        DYNSTR_BYTES.len() as u64,
        0,
        0,
        1,
        0,
    );
    // [5]: .hash
    put_shdr(
        &mut img,
        5,
        32,
        SHT_HASH,
        SHF_ALLOC,
        HASH_OFF as u64,
        HASH_OFF as u64,
        ((2 + HASH_NBUCKET + DYNSYM_COUNT) * 4) as u64,
        3,
        0,
        4,
        4,
    );
    // [6]: .gnu.version
    put_shdr(
        &mut img,
        6,
        38,
        SHT_GNU_VERSYM,
        SHF_ALLOC,
        VERSYM_OFF as u64,
        VERSYM_OFF as u64,
        (DYNSYM_COUNT * 2) as u64,
        3,
        0,
        2,
        2,
    );
    // [7]: .gnu.version_d
    put_shdr(
        &mut img,
        7,
        51,
        SHT_GNU_VERDEF,
        SHF_ALLOC,
        VERDEF_OFF as u64,
        VERDEF_OFF as u64,
        56,
        4,
        2,
        8,
        0,
    );
    // [8]: .shstrtab
    put_shdr(
        &mut img,
        8,
        66,
        SHT_STRTAB,
        0,
        0,
        SHSTRTAB_OFF as u64,
        SHSTRTAB_BYTES.len() as u64,
        0,
        0,
        1,
        0,
    );

    img
}

/// Page-aligned embedded LoongArch64 ELF64 vDSO binary image (ready to map RX into user space).
#[repr(C, align(4096))]
pub struct VdsoImage(pub [u8; VDSO_SIZE]);

pub static VDSO_ELF: VdsoImage = VdsoImage(build_vdso_elf());

/// Return the embedded 4 KiB LoongArch64 ELF64 vDSO image slice.
#[inline]
pub fn vdso_elf_bytes() -> &'static [u8] {
    &VDSO_ELF.0
}

/// Return the physical address of the embedded 4 KiB vDSO code page (for user RX mapping).
#[inline]
pub fn vdso_elf_pa() -> PhysAddr {
    PhysAddr::new(dmw_to_phys(VDSO_ELF.0.as_ptr() as u64))
}

/// Alias matching cross-arch HAL convention (`vdso_code_pa`).
#[inline]
pub fn vdso_code_pa() -> PhysAddr {
    vdso_elf_pa()
}

/// Return the physical address of the canonical 4 KiB-aligned `VdsoPage` from `r20-core`
/// (mapped read-only into userspace at `vdso_base - 0x1000`).
#[inline]
pub fn vdso_data_pa() -> PhysAddr {
    PhysAddr::new(dmw_to_phys(KernelServices::vdso_page_va().as_u64()))
}

/// Alias matching cross-arch HAL convention (`vdso_vvar_pa`).
#[inline]
pub fn vdso_vvar_pa() -> PhysAddr {
    vdso_data_pa()
}

/// Initialize the canonical 4 KiB `VdsoPage` in `r20-core` at early boot.
pub fn init_vdso(boot_cycles: u64, freq_hz: u64) {
    KernelServices::set_vdso_page_pa(vdso_vvar_pa());
    let epoch = KernelServices::real_epoch_sec();
    KernelServices::update_vdso(|d| {
        *d = VdsoData::new(freq_hz);
        d.cycle_last = boot_cycles;
        if epoch > 0 {
            d.real_sec = epoch as i64;
        }
    });
}

/// Publish an updated monotonic/realtime anchor to `KernelServices::update_vdso`.
pub fn sync_vdso_time(now_cycles: u64, freq_hz: u64) {
    KernelServices::update_vdso(|d| {
        let mono = d.read_monotonic(now_cycles);
        let real = d.read_realtime(now_cycles);
        let (mult, shift) = if d.freq_hz == freq_hz && d.mult != 0 {
            (d.mult, d.shift)
        } else {
            compute_mult_shift(freq_hz)
        };
        d.mono_sec = mono.tv_sec;
        d.mono_nsec = mono.tv_nsec;
        d.real_sec = real.tv_sec;
        d.real_nsec = real.tv_nsec;
        d.cycle_last = now_cycles;
        d.mult = mult;
        d.shift = shift;
        d.freq_hz = freq_hz;
    });
}

/// Set the wall-clock realtime anchor while preserving monotonic time.
pub fn set_realtime(real: Timespec, now_cycles: u64) {
    KernelServices::update_vdso(|d| {
        let mono = d.read_monotonic(now_cycles);
        d.mono_sec = mono.tv_sec;
        d.mono_nsec = mono.tv_nsec;
        d.real_sec = real.tv_sec;
        d.real_nsec = real.tv_nsec;
        d.cycle_last = now_cycles;
    });
}
