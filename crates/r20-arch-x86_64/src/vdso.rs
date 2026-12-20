//! Embedded pure-Rust x86_64 ELF64 vDSO (`linux-vdso.so.1`) implementing zero-trap
//! `clock_gettime`, `gettimeofday`, `time`, and `getcpu` against the shared [`VdsoData`] page.
//!
//! Virtual memory contract (matches Linux x86_64 vDSO/vvar convention):
//! - `vvar` page (read-only user mapping of `VdsoData`) is mapped at `vdso_base - 0x1000`.
//! - `vdso` page (RX user mapping of [`vdso_elf_bytes()`]) is mapped at `vdso_base`
//!   and advertised via `AT_SYSINFO_EHDR = vdso_base`.

use r20_core::addr::PAGE_SIZE;
use r20_core::elf::{
    ELFCLASS64, ELFDATA2LSB, ELFMAG, EM_X86_64, ET_DYN, EV_CURRENT, PF_R, PF_X, PT_DYNAMIC, PT_LOAD,
};

/// Offset from `vdso_base` to the read-only `vvar` (`VdsoData`) page (`-4096`).
pub const VDSO_VVAR_OFFSET: isize = -(PAGE_SIZE as isize);

/// Size of the embedded vDSO ELF64 image (one 4 KiB page).
pub const VDSO_SIZE: usize = PAGE_SIZE;

// Fixed offsets within the 4096-byte ELF64 vDSO page.
const OFF_PHDR: usize = 0x040;
const OFF_DYNAMIC: usize = 0x100;
const OFF_HASH: usize = 0x180;
const OFF_SYMTAB: usize = 0x200;
const OFF_STRTAB: usize = 0x300;
const OFF_TEXT: usize = 0x400;

// Dynamic table tags.
const DT_NULL: u64 = 0;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;

// ELF64 symbol info: STB_GLOBAL (1) << 4 | STT_FUNC (2)
const SYM_GLOBAL_FUNC: u8 = (1 << 4) | 2;

/// Page-aligned container holding the complete 4 KiB x86_64 ELF64 vDSO image.
#[repr(C, align(4096))]
pub struct VdsoImage(pub [u8; VDSO_SIZE]);

/// Compiled x86_64 ELF64 vDSO image ready to be mapped RX into every user process.
pub static VDSO_IMAGE: VdsoImage = VdsoImage(build_vdso_elf());

/// Return the raw 4 KiB ELF64 vDSO image bytes.
#[inline]
pub fn vdso_elf_bytes() -> &'static [u8] {
    &VDSO_IMAGE.0
}

/// Return the physical address of the embedded 4 KiB vDSO ELF64 page (for mapping RX into userspace).
#[inline]
pub fn vdso_code_pa() -> r20_core::addr::PhysAddr {
    let va = VDSO_IMAGE.0.as_ptr() as u64;
    r20_core::addr::PhysAddr::new(va.wrapping_sub(crate::cpu::KERNEL_LOAD_DELTA))
}

/// Return the physical address of the 4 KiB-aligned `vvar` (`VdsoPage`) page (for mapping RO at `vdso_base - 4096`).
#[inline]
pub fn vdso_vvar_pa() -> r20_core::addr::PhysAddr {
    let va = r20_core::services::KernelServices::vdso_page_va().as_u64();
    r20_core::addr::PhysAddr::new(va.wrapping_sub(crate::cpu::KERNEL_LOAD_DELTA))
}

/// Standard ELF SysV symbol hash function.
pub const fn elf_sysv_hash(name: &[u8]) -> u32 {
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

const fn write_u16(buf: &mut [u8; VDSO_SIZE], off: usize, v: u16) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
}

const fn write_u32(buf: &mut [u8; VDSO_SIZE], off: usize, v: u32) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

const fn write_u64(buf: &mut [u8; VDSO_SIZE], off: usize, v: u64) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
    buf[off + 4] = b[4];
    buf[off + 5] = b[5];
    buf[off + 6] = b[6];
    buf[off + 7] = b[7];
}

const fn write_bytes(buf: &mut [u8; VDSO_SIZE], off: usize, src: &[u8]) -> usize {
    let mut i = 0;
    while i < src.len() {
        buf[off + i] = src[i];
        i += 1;
    }
    off + src.len()
}

/// Tiny compile-time x86_64 code emitter for guaranteed-exact branch & RIP-relative offsets.
struct CodeGen {
    pos: usize,
}

impl CodeGen {
    const fn new(start: usize) -> Self {
        Self { pos: start }
    }

    const fn emit(&mut self, buf: &mut [u8; VDSO_SIZE], bytes: &[u8]) {
        let mut i = 0;
        while i < bytes.len() {
            buf[self.pos + i] = bytes[i];
            i += 1;
        }
        self.pos += bytes.len();
    }

    const fn emit_i32(&mut self, buf: &mut [u8; VDSO_SIZE], val: i32) {
        let b = val.to_le_bytes();
        self.emit(buf, &b);
    }

    /// Emit `jcc rel8` returning the patch offset of the 1-byte displacement.
    const fn emit_jcc8(&mut self, buf: &mut [u8; VDSO_SIZE], opcode: u8) -> usize {
        self.emit(buf, &[opcode, 0x00]);
        self.pos - 1
    }

    /// Patch a previously emitted 1-byte relative branch target to `self.pos`.
    const fn patch_rel8(&self, buf: &mut [u8; VDSO_SIZE], patch_off: usize) {
        let rel = (self.pos as isize) - ((patch_off + 1) as isize);
        assert!(rel >= -128 && rel <= 127);
        buf[patch_off] = (rel as i8) as u8;
    }

    /// Emit `call rel32` to a previously recorded function address `target`.
    const fn emit_call_to(&mut self, buf: &mut [u8; VDSO_SIZE], target: usize) {
        self.emit(buf, &[0xE8]);
        let next_ip = (self.pos + 4) as isize;
        let rel = (target as isize) - next_ip;
        self.emit_i32(buf, rel as i32);
    }
}

/// Construct the complete 4096-byte ELF64 vDSO at compile time.
const fn build_vdso_elf() -> [u8; VDSO_SIZE] {
    let mut img = [0u8; VDSO_SIZE];

    // -------------------------------------------------------------------------
    // 1. Emit x86_64 PIC machine code at OFF_TEXT (0x400)
    // -------------------------------------------------------------------------
    let mut cg = CodeGen::new(OFF_TEXT);

    // === Function 1: __vdso_clock_gettime(edi=clk_id, rsi=*mut Timespec) -> rax ===
    let fn_clock_gettime = cg.pos;
    // test rsi, rsi; jnz .tp_ok; mov rax, -14 (-EFAULT); ret
    cg.emit(&mut img, &[0x48, 0x85, 0xF6]);
    let j_tp_ok = cg.emit_jcc8(&mut img, 0x75);
    cg.emit(&mut img, &[0x48, 0xC7, 0xC0, 0xF2, 0xFF, 0xFF, 0xFF, 0xC3]);
    cg.patch_rel8(&mut img, j_tp_ok);

    // Check clk_id in {0, 1, 4, 5, 6, 7}; otherwise fall back to SYS_clock_gettime (228)
    // cmp edi, 7; ja .fallback
    cg.emit(&mut img, &[0x83, 0xFF, 0x07]);
    let j_fb1 = cg.emit_jcc8(&mut img, 0x77);
    // cmp edi, 2; je .fallback
    cg.emit(&mut img, &[0x83, 0xFF, 0x02]);
    let j_fb2 = cg.emit_jcc8(&mut img, 0x74);
    // cmp edi, 3; je .fallback
    cg.emit(&mut img, &[0x83, 0xFF, 0x03]);
    let j_fb3 = cg.emit_jcc8(&mut img, 0x74);

    // lea r8, [rip + (-0x1000 - next_rip)] -> r8 = &VdsoData (vvar at vdso_base - 0x1000)
    cg.emit(&mut img, &[0x4C, 0x8D, 0x05]);
    let vvar_disp = (-0x1000i32) - ((cg.pos + 4) as i32);
    cg.emit_i32(&mut img, vvar_disp);

    // .retry: seqlock read loop
    let lbl_retry = cg.pos;
    // mov r9d, dword ptr [r8 + 0x00]  (seq1)
    cg.emit(&mut img, &[0x45, 0x8B, 0x08]);
    // test r9b, 1; jz .seq_even; pause; jmp .retry
    cg.emit(&mut img, &[0x41, 0xF6, 0xC1, 0x01]);
    let j_even = cg.emit_jcc8(&mut img, 0x74);
    cg.emit(&mut img, &[0xF3, 0x90]); // pause
    let j_back_odd = cg.emit_jcc8(&mut img, 0xEB);
    {
        let rel = (lbl_retry as isize) - ((j_back_odd + 1) as isize);
        assert!(rel >= -128 && rel <= 127);
        img[j_back_odd] = (rel as i8) as u8;
    }
    cg.patch_rel8(&mut img, j_even);

    // lfence (acquire ordering + serialize rdtsc)
    cg.emit(&mut img, &[0x0F, 0xAE, 0xE8]);

    // Select realtime (clk_id == 0 || clk_id == 5) vs monotonic
    // test edi, edi; jz .use_real
    cg.emit(&mut img, &[0x85, 0xFF]);
    let j_real1 = cg.emit_jcc8(&mut img, 0x74);
    // cmp edi, 5; jne .use_mono
    cg.emit(&mut img, &[0x83, 0xFF, 0x05]);
    let j_mono = cg.emit_jcc8(&mut img, 0x75);

    // .use_real: mov r10, [r8 + 0x18]; mov r11, [r8 + 0x20]; jmp .loaded_base
    cg.patch_rel8(&mut img, j_real1);
    cg.emit(&mut img, &[0x4D, 0x8B, 0x50, 0x18]); // r10 = real_sec
    cg.emit(&mut img, &[0x4D, 0x8B, 0x58, 0x20]); // r11 = real_nsec
    let j_base_done = cg.emit_jcc8(&mut img, 0xEB);

    // .use_mono: mov r10, [r8 + 0x08]; mov r11, [r8 + 0x10]
    cg.patch_rel8(&mut img, j_mono);
    cg.emit(&mut img, &[0x4D, 0x8B, 0x50, 0x08]); // r10 = mono_sec
    cg.emit(&mut img, &[0x4D, 0x8B, 0x58, 0x10]); // r11 = mono_nsec
    cg.patch_rel8(&mut img, j_base_done);

    // rdtsc -> rax = (rdx << 32) | eax
    cg.emit(&mut img, &[0x0F, 0x31]);
    cg.emit(&mut img, &[0x48, 0xC1, 0xE2, 0x20]); // shl rdx, 32
    cg.emit(&mut img, &[0x48, 0x09, 0xD0]); // or rax, rdx

    // sub rax, [r8 + 0x28]  (delta = now_cycles - cycle_last)
    cg.emit(&mut img, &[0x49, 0x2B, 0x40, 0x28]);
    // Clamp negative SMP TSC skew (now < cycle_last -> delta = 0): jns +2; xor eax, eax
    cg.emit(&mut img, &[0x79, 0x02, 0x31, 0xC0]);
    // mov ecx, dword ptr [r8 + 0x30]  (mult, zero-extended to rcx)
    cg.emit(&mut img, &[0x41, 0x8B, 0x48, 0x30]);
    // mul rcx  (rdx:rax = delta * mult)
    cg.emit(&mut img, &[0x48, 0xF7, 0xE1]);
    // mov ecx, dword ptr [r8 + 0x34]  (shift -> cl)
    cg.emit(&mut img, &[0x41, 0x8B, 0x48, 0x34]);
    // shrd rax, rdx, cl  (rax = ((delta * mult) >> shift))
    cg.emit(&mut img, &[0x48, 0x0F, 0xAD, 0xD0]);

    // lfence; cmp dword ptr [r8], r9d; jne .retry
    cg.emit(&mut img, &[0x0F, 0xAE, 0xE8]);
    cg.emit(&mut img, &[0x45, 0x39, 0x08]);
    let j_retry = cg.emit_jcc8(&mut img, 0x75);
    {
        let rel = (lbl_retry as isize) - ((j_retry + 1) as isize);
        assert!(rel >= -128 && rel <= 127);
        img[j_retry] = (rel as i8) as u8;
    }

    // total_nsec = r11 + rax; divide by 1_000_000_000 (0x3B9ACA00)
    cg.emit(&mut img, &[0x4C, 0x01, 0xD8]); // add rax, r11
    cg.emit(&mut img, &[0xB9, 0x00, 0xCA, 0x9A, 0x3B]); // mov ecx, 1_000_000_000
    cg.emit(&mut img, &[0x31, 0xD2]); // xor edx, edx
    cg.emit(&mut img, &[0x48, 0xF7, 0xF1]); // div rcx (rax=extra_sec, rdx=rem_nsec)
    cg.emit(&mut img, &[0x4C, 0x01, 0xD0]); // add rax, r10 (tv_sec)
    cg.emit(&mut img, &[0x48, 0x89, 0x06]); // mov [rsi], rax
    cg.emit(&mut img, &[0x48, 0x89, 0x56, 0x08]); // mov [rsi + 8], rdx
    cg.emit(&mut img, &[0x31, 0xC0, 0xC3]); // xor eax, eax; ret

    // .fallback: mov eax, 228 (SYS_clock_gettime); syscall; ret
    cg.patch_rel8(&mut img, j_fb1);
    cg.patch_rel8(&mut img, j_fb2);
    cg.patch_rel8(&mut img, j_fb3);
    cg.emit(&mut img, &[0xB8, 0xE4, 0x00, 0x00, 0x00, 0x0F, 0x05, 0xC3]);
    let fn_clock_gettime_len = cg.pos - fn_clock_gettime;

    // Align next function to 16 bytes
    while (cg.pos & 0xF) != 0 {
        cg.emit(&mut img, &[0x90]);
    }

    // === Function 2: __vdso_gettimeofday(rdi=*mut Timeval, rsi=*mut Timezone) -> rax ===
    let fn_gettimeofday = cg.pos;
    // if rsi != 0 { mov qword ptr [rsi], 0 }
    cg.emit(&mut img, &[0x48, 0x85, 0xF6]);
    let j_no_tz = cg.emit_jcc8(&mut img, 0x74);
    cg.emit(&mut img, &[0x48, 0xC7, 0x06, 0x00, 0x00, 0x00, 0x00]);
    cg.patch_rel8(&mut img, j_no_tz);

    // if rdi == 0 { xor eax, eax; ret }
    cg.emit(&mut img, &[0x48, 0x85, 0xFF]);
    let j_has_tv = cg.emit_jcc8(&mut img, 0x75);
    cg.emit(&mut img, &[0x31, 0xC0, 0xC3]);
    cg.patch_rel8(&mut img, j_has_tv);

    // push rdi; sub rsp, 16; xor edi, edi; mov rsi, rsp; call fn_clock_gettime
    cg.emit(&mut img, &[0x57, 0x48, 0x83, 0xEC, 0x10, 0x31, 0xFF, 0x48, 0x89, 0xE6]);
    cg.emit_call_to(&mut img, fn_clock_gettime);
    // mov r8, [rsp]; mov rax, [rsp + 8]; add rsp, 16; pop rdi
    cg.emit(&mut img, &[0x4C, 0x8B, 0x04, 0x24]); // r8 = tv_sec
    cg.emit(&mut img, &[0x48, 0x8B, 0x44, 0x24, 0x08]); // rax = tv_nsec
    cg.emit(&mut img, &[0x48, 0x83, 0xC4, 0x10, 0x5F]); // add rsp, 16; pop rdi
    // mov ecx, 1000; xor edx, edx; div rcx
    cg.emit(&mut img, &[0xB9, 0xE8, 0x03, 0x00, 0x00, 0x31, 0xD2, 0x48, 0xF7, 0xF1]);
    // mov [rdi], r8; mov [rdi + 8], rax; xor eax, eax; ret
    cg.emit(&mut img, &[0x4C, 0x89, 0x07, 0x48, 0x89, 0x47, 0x08, 0x31, 0xC0, 0xC3]);
    let fn_gettimeofday_len = cg.pos - fn_gettimeofday;

    while (cg.pos & 0xF) != 0 {
        cg.emit(&mut img, &[0x90]);
    }

    // === Function 3: __vdso_getcpu(rdi=*mut u32, rsi=*mut u32, rdx=unused) -> rax ===
    let fn_getcpu = cg.pos;
    // rdtscp (ecx = IA32_TSC_AUX = (node << 12) | cpu)
    cg.emit(&mut img, &[0x0F, 0x01, 0xF9]);
    // if rdi != 0 { mov eax, ecx; and eax, 0xFFF; mov [rdi], eax }
    cg.emit(&mut img, &[0x48, 0x85, 0xFF]);
    let j_no_cpu = cg.emit_jcc8(&mut img, 0x74);
    cg.emit(&mut img, &[0x89, 0xC8, 0x25, 0xFF, 0x0F, 0x00, 0x00, 0x89, 0x07]);
    cg.patch_rel8(&mut img, j_no_cpu);
    // if rsi != 0 { mov eax, ecx; shr eax, 12; mov [rsi], eax }
    cg.emit(&mut img, &[0x48, 0x85, 0xF6]);
    let j_no_node = cg.emit_jcc8(&mut img, 0x74);
    cg.emit(&mut img, &[0x89, 0xC8, 0xC1, 0xE8, 0x0C, 0x89, 0x06]);
    cg.patch_rel8(&mut img, j_no_node);
    // xor eax, eax; ret
    cg.emit(&mut img, &[0x31, 0xC0, 0xC3]);
    let fn_getcpu_len = cg.pos - fn_getcpu;

    while (cg.pos & 0xF) != 0 {
        cg.emit(&mut img, &[0x90]);
    }

    // === Function 4: __vdso_time(rdi=*mut i64) -> rax ===
    let fn_time = cg.pos;
    // push rdi; sub rsp, 16; xor edi, edi; mov rsi, rsp; call fn_clock_gettime
    cg.emit(&mut img, &[0x57, 0x48, 0x83, 0xEC, 0x10, 0x31, 0xFF, 0x48, 0x89, 0xE6]);
    cg.emit_call_to(&mut img, fn_clock_gettime);
    // mov rax, [rsp]; add rsp, 16; pop rdi
    cg.emit(&mut img, &[0x48, 0x8B, 0x04, 0x24, 0x48, 0x83, 0xC4, 0x10, 0x5F]);
    // if rdi != 0 { mov [rdi], rax }; ret
    cg.emit(&mut img, &[0x48, 0x85, 0xFF]);
    let j_no_tloc = cg.emit_jcc8(&mut img, 0x74);
    cg.emit(&mut img, &[0x48, 0x89, 0x07]);
    cg.patch_rel8(&mut img, j_no_tloc);
    cg.emit(&mut img, &[0xC3]);
    let fn_time_len = cg.pos - fn_time;

    assert!(cg.pos <= VDSO_SIZE);

    // -------------------------------------------------------------------------
    // 2. Build .dynstr string table at OFF_STRTAB (0x300)
    // -------------------------------------------------------------------------
    let mut str_pos = OFF_STRTAB + 1; // byte 0 is empty NUL string
    let off_soname = str_pos - OFF_STRTAB;
    str_pos = write_bytes(&mut img, str_pos, b"linux-vdso.so.1\0");

    let sym_names: [&[u8]; 8] = [
        b"__vdso_clock_gettime",
        b"clock_gettime",
        b"__vdso_gettimeofday",
        b"gettimeofday",
        b"__vdso_getcpu",
        b"getcpu",
        b"__vdso_time",
        b"time",
    ];
    let sym_addrs: [usize; 8] = [
        fn_clock_gettime,
        fn_clock_gettime,
        fn_gettimeofday,
        fn_gettimeofday,
        fn_getcpu,
        fn_getcpu,
        fn_time,
        fn_time,
    ];
    let sym_sizes: [usize; 8] = [
        fn_clock_gettime_len,
        fn_clock_gettime_len,
        fn_gettimeofday_len,
        fn_gettimeofday_len,
        fn_getcpu_len,
        fn_getcpu_len,
        fn_time_len,
        fn_time_len,
    ];

    let mut name_offs = [0u32; 8];
    let mut i = 0;
    while i < 8 {
        name_offs[i] = (str_pos - OFF_STRTAB) as u32;
        str_pos = write_bytes(&mut img, str_pos, sym_names[i]);
        img[str_pos] = 0;
        str_pos += 1;
        i += 1;
    }
    let strtab_size = str_pos - OFF_STRTAB;
    assert!(OFF_STRTAB + strtab_size <= OFF_TEXT);

    // -------------------------------------------------------------------------
    // 3. Build .dynsym (9 Elf64_Sym entries: STN_UNDEF + 8 functions) at OFF_SYMTAB
    // -------------------------------------------------------------------------
    let mut s = 0;
    while s < 8 {
        let off = OFF_SYMTAB + (s + 1) * 24;
        write_u32(&mut img, off, name_offs[s]); // st_name
        img[off + 4] = SYM_GLOBAL_FUNC; // st_info
        img[off + 5] = 0; // st_other (STV_DEFAULT)
        write_u16(&mut img, off + 6, 1); // st_shndx
        write_u64(&mut img, off + 8, sym_addrs[s] as u64); // st_value
        write_u64(&mut img, off + 16, sym_sizes[s] as u64); // st_size
        s += 1;
    }

    // -------------------------------------------------------------------------
    // 4. Build SysV .hash table at OFF_HASH (nbucket = 8, nchain = 9)
    // -------------------------------------------------------------------------
    const NBUCKET: usize = 8;
    const NCHAIN: usize = 9;
    let mut buckets = [0u32; NBUCKET];
    let mut chains = [0u32; NCHAIN];
    let mut sym_idx = 0;
    while sym_idx < 8 {
        let h = elf_sysv_hash(sym_names[sym_idx]);
        let b = (h as usize) % NBUCKET;
        let idx1 = (sym_idx + 1) as u32;
        chains[idx1 as usize] = buckets[b];
        buckets[b] = idx1;
        sym_idx += 1;
    }
    write_u32(&mut img, OFF_HASH, NBUCKET as u32);
    write_u32(&mut img, OFF_HASH + 4, NCHAIN as u32);
    let mut k = 0;
    while k < NBUCKET {
        write_u32(&mut img, OFF_HASH + 8 + k * 4, buckets[k]);
        k += 1;
    }
    let mut c = 0;
    while c < NCHAIN {
        write_u32(&mut img, OFF_HASH + 8 + NBUCKET * 4 + c * 4, chains[c]);
        c += 1;
    }

    // -------------------------------------------------------------------------
    // 5. Build .dynamic section at OFF_DYNAMIC (7 entries x 16B = 112B)
    // -------------------------------------------------------------------------
    let dyn_entries: [(u64, u64); 7] = [
        (DT_HASH, OFF_HASH as u64),
        (DT_STRTAB, OFF_STRTAB as u64),
        (DT_SYMTAB, OFF_SYMTAB as u64),
        (DT_STRSZ, strtab_size as u64),
        (DT_SYMENT, 24),
        (DT_SONAME, off_soname as u64),
        (DT_NULL, 0),
    ];
    let mut d = 0;
    while d < dyn_entries.len() {
        let off = OFF_DYNAMIC + d * 16;
        write_u64(&mut img, off, dyn_entries[d].0);
        write_u64(&mut img, off + 8, dyn_entries[d].1);
        d += 1;
    }
    let dyn_size = (dyn_entries.len() * 16) as u64;

    // -------------------------------------------------------------------------
    // 6. Build Elf64_Ehdr (0x000) and 2 Elf64_Phdrs (0x040)
    // -------------------------------------------------------------------------
    img[0] = ELFMAG[0];
    img[1] = ELFMAG[1];
    img[2] = ELFMAG[2];
    img[3] = ELFMAG[3];
    img[4] = ELFCLASS64;
    img[5] = ELFDATA2LSB;
    img[6] = EV_CURRENT;
    write_u16(&mut img, 16, ET_DYN);
    write_u16(&mut img, 18, EM_X86_64);
    write_u32(&mut img, 20, 1);
    write_u64(&mut img, 24, fn_clock_gettime as u64); // e_entry
    write_u64(&mut img, 32, OFF_PHDR as u64); // e_phoff
    write_u16(&mut img, 52, 64); // e_ehsize
    write_u16(&mut img, 54, 56); // e_phentsize
    write_u16(&mut img, 56, 2); // e_phnum

    // Phdr 0: PT_LOAD (RX, entire 4 KiB vDSO image)
    write_u32(&mut img, OFF_PHDR, PT_LOAD);
    write_u32(&mut img, OFF_PHDR + 4, PF_R | PF_X);
    write_u64(&mut img, OFF_PHDR + 8, 0);
    write_u64(&mut img, OFF_PHDR + 16, 0);
    write_u64(&mut img, OFF_PHDR + 24, 0);
    write_u64(&mut img, OFF_PHDR + 32, VDSO_SIZE as u64);
    write_u64(&mut img, OFF_PHDR + 40, VDSO_SIZE as u64);
    write_u64(&mut img, OFF_PHDR + 48, PAGE_SIZE as u64);

    // Phdr 1: PT_DYNAMIC (R)
    let p1 = OFF_PHDR + 56;
    write_u32(&mut img, p1, PT_DYNAMIC);
    write_u32(&mut img, p1 + 4, PF_R);
    write_u64(&mut img, p1 + 8, OFF_DYNAMIC as u64);
    write_u64(&mut img, p1 + 16, OFF_DYNAMIC as u64);
    write_u64(&mut img, p1 + 24, OFF_DYNAMIC as u64);
    write_u64(&mut img, p1 + 32, dyn_size);
    write_u64(&mut img, p1 + 40, dyn_size);
    write_u64(&mut img, p1 + 48, 8);

    img
}

/// Look up an exported symbol offset inside `vdso_elf_bytes()` using its embedded SysV `.hash` table.
pub fn lookup_vdso_symbol(name: &str) -> Option<usize> {
    let img = vdso_elf_bytes();
    let nbucket = u32::from_le_bytes(img[OFF_HASH..OFF_HASH + 4].try_into().ok()?) as usize;
    let nchain = u32::from_le_bytes(img[OFF_HASH + 4..OFF_HASH + 8].try_into().ok()?) as usize;
    if nbucket == 0 || nchain == 0 {
        return None;
    }

    let h = elf_sysv_hash(name.as_bytes());
    let b_off = OFF_HASH + 8 + ((h as usize) % nbucket) * 4;
    let mut idx = u32::from_le_bytes(img[b_off..b_off + 4].try_into().ok()?) as usize;
    let mut steps = 0usize;

    while idx != 0 && idx < nchain && steps < nchain {
        let sym_off = OFF_SYMTAB + idx * 24;
        let st_name = u32::from_le_bytes(img[sym_off..sym_off + 4].try_into().ok()?) as usize;
        let str_start = OFF_STRTAB + st_name;
        if let Some(nul_rel) = img[str_start..OFF_TEXT].iter().position(|&b| b == 0) {
            if &img[str_start..str_start + nul_rel] == name.as_bytes() {
                let st_value =
                    u64::from_le_bytes(img[sym_off + 8..sym_off + 16].try_into().ok()?) as usize;
                return Some(st_value);
            }
        }
        let c_off = OFF_HASH + 8 + nbucket * 4 + idx * 4;
        idx = u32::from_le_bytes(img[c_off..c_off + 4].try_into().ok()?) as usize;
        steps += 1;
    }
    None
}
