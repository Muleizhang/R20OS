//! Minimal zero-libc 4-arch PIE dynamic linker (`/lib/r20-ld.so`) for R20 OS.
//!
//! Loaded by the kernel's `PT_INTERP` ELF64 loader at `AT_BASE`. Validates the
//! Linux auxiliary vector (`AT_BASE`, `AT_PHDR`, `AT_PHENT`, `AT_PHNUM`,
//! `AT_ENTRY`, `AT_SYSINFO_EHDR`), walks the main executable's mapped program
//! headers in memory, prints a diagnostic banner, restores the exact initial
//! user stack pointer, and jumps to the main executable's `AT_ENTRY`.
//!
//! Built with `-C relocation-model=pic` + `-pie` and zero dynamic relocations
//! so it runs cleanly at any `AT_BASE` across x86_64, aarch64, riscv64, and
//! loongarch64 without self-relocation.

#![no_std]
#![no_main]

use core::arch::{asm, global_asm};
use core::mem::MaybeUninit;
use core::panic::PanicInfo;

// =============================================================================
// Entry point `_start` — saves initial SP, calls `r20_ld_main`, restores SP,
// and tail-jumps to the returned `AT_ENTRY` address.
// =============================================================================

#[cfg(target_arch = "x86_64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    mov r12, rsp
    mov rdi, rsp
    and rsp, -16
    call r20_ld_main
    mov rsp, r12
    xor rbp, rbp
    xor rdx, rdx
    jmp rax
"#
);

#[cfg(target_arch = "aarch64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    mov x19, sp
    mov x0, sp
    bl r20_ld_main
    mov x16, x0
    mov sp, x19
    mov x0, #0
    mov x29, #0
    mov x30, #0
    br x16
"#
);

#[cfg(target_arch = "riscv64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    mv s0, sp
    mv a0, sp
    andi sp, sp, -16
    call r20_ld_main
    mv t0, a0
    mv sp, s0
    li a0, 0
    li ra, 0
    jr t0
"#
);

#[cfg(target_arch = "loongarch64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    move $s0, $sp
    move $a0, $sp
    addi.d $t0, $zero, -16
    and $sp, $sp, $t0
    bl r20_ld_main
    move $t0, $a0
    move $sp, $s0
    move $a0, $zero
    move $ra, $zero
    jirl $zero, $t0, 0
"#
);

// =============================================================================
// Minimal raw syscalls (`write`, `exit_group`)
// =============================================================================

#[cfg(target_arch = "x86_64")]
const SYS_WRITE: usize = 1;
#[cfg(target_arch = "x86_64")]
const SYS_EXIT_GROUP: usize = 231;

#[cfg(not(target_arch = "x86_64"))]
const SYS_WRITE: usize = 64;
#[cfg(not(target_arch = "x86_64"))]
const SYS_EXIT_GROUP: usize = 94;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall3(nr: usize, a0: usize, a1: usize, a2: usize) -> isize {
    let ret: isize;
    asm!(
        "syscall",
        inlateout("rax") nr => ret,
        in("rdi") a0,
        in("rsi") a1,
        in("rdx") a2,
        out("rcx") _,
        out("r11") _,
        options(nostack)
    );
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn syscall3(nr: usize, a0: usize, a1: usize, a2: usize) -> isize {
    let ret: isize;
    asm!(
        "svc #0",
        in("x8") nr,
        inlateout("x0") a0 => ret,
        in("x1") a1,
        in("x2") a2,
        options(nostack)
    );
    ret
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
unsafe fn syscall3(nr: usize, a0: usize, a1: usize, a2: usize) -> isize {
    let ret: isize;
    asm!(
        "ecall",
        in("a7") nr,
        inlateout("a0") a0 => ret,
        in("a1") a1,
        in("a2") a2,
        options(nostack)
    );
    ret
}

#[cfg(target_arch = "loongarch64")]
#[inline(always)]
unsafe fn syscall3(nr: usize, a0: usize, a1: usize, a2: usize) -> isize {
    let ret: isize;
    asm!(
        "syscall 0",
        in("$a7") nr,
        inlateout("$a0") a0 => ret,
        in("$a1") a1,
        in("$a2") a2,
        options(nostack)
    );
    ret
}

#[inline(always)]
fn sys_write_stdout(bytes: &[u8]) {
    unsafe {
        let _ = syscall3(SYS_WRITE, 1, bytes.as_ptr() as usize, bytes.len());
    }
}

#[inline(always)]
fn sys_exit_group(code: usize) -> ! {
    unsafe {
        let _ = syscall3(SYS_EXIT_GROUP, code, 0, 0);
    }
    loop {}
}

// =============================================================================
// Zero-relocation, zero-libcore stack formatter
// =============================================================================

struct LineBuf {
    ptr: *mut u8,
    len: usize,
}

impl LineBuf {
    #[inline(always)]
    fn new(ptr: *mut u8) -> Self {
        Self { ptr, len: 0 }
    }

    #[inline(always)]
    fn push(&mut self, b: u8) {
        if self.len < 256 {
            unsafe {
                *self.ptr.add(self.len) = b;
            }
            self.len += 1;
        }
    }

    #[inline(always)]
    fn push_bytes(&mut self, s: &[u8]) {
        let mut i = 0;
        while i < s.len() {
            let b = unsafe { *s.as_ptr().add(i) };
            self.push(b);
            i += 1;
        }
    }

    fn push_hex(&mut self, mut v: u64) {
        self.push_bytes(b"0x");
        if v == 0 {
            self.push(b'0');
            return;
        }
        let mut tmp = MaybeUninit::<[u8; 16]>::uninit();
        let mut n = 0usize;
        while v != 0 && n < 16 {
            let nib = (v & 0xf) as u8;
            let ch = if nib < 10 { b'0' + nib } else { b'a' + (nib - 10) };
            unsafe {
                *(tmp.as_mut_ptr() as *mut u8).add(n) = ch;
            }
            v >>= 4;
            n += 1;
        }
        while n > 0 {
            n -= 1;
            let ch = unsafe { *(tmp.as_ptr() as *const u8).add(n) };
            self.push(ch);
        }
    }

    fn push_dec(&mut self, mut v: u64) {
        if v == 0 {
            self.push(b'0');
            return;
        }
        let mut tmp = MaybeUninit::<[u8; 20]>::uninit();
        let mut n = 0usize;
        while v != 0 && n < 20 {
            let d = (v % 10) as u8;
            unsafe {
                *(tmp.as_mut_ptr() as *mut u8).add(n) = b'0' + d;
            }
            v /= 10;
            n += 1;
        }
        while n > 0 {
            n -= 1;
            let ch = unsafe { *(tmp.as_ptr() as *const u8).add(n) };
            self.push(ch);
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

// =============================================================================
// Linux Auxiliary Vector & ELF64 Program Header verification
// =============================================================================

const AT_NULL: u64 = 0;
const AT_PHDR: u64 = 3;
const AT_PHENT: u64 = 4;
const AT_PHNUM: u64 = 5;
const AT_PAGESZ: u64 = 6;
const AT_BASE: u64 = 7;
const AT_ENTRY: u64 = 9;
const AT_SYSINFO_EHDR: u64 = 33;

const PT_LOAD: u32 = 1;
const PT_INTERP: u32 = 3;

#[repr(C)]
struct Elf64Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

#[no_mangle]
pub extern "C" fn r20_ld_main(initial_sp: usize) -> usize {
    let mut p = initial_sp as *const u64;
    let argc = unsafe { core::ptr::read(p) } as usize;
    // Skip argc + argv[0..argc] + NULL
    p = unsafe { p.add(1 + argc + 1) };
    // Skip envp[...] + NULL
    while unsafe { core::ptr::read(p) } != 0 {
        p = unsafe { p.add(1) };
    }
    p = unsafe { p.add(1) };

    let mut at_phdr: u64 = 0;
    let mut at_phent: u64 = 0;
    let mut at_phnum: u64 = 0;
    let mut at_pagesz: u64 = 0;
    let mut at_base: u64 = 0;
    let mut at_entry: u64 = 0;
    let mut at_vdso: u64 = 0;

    let mut guard = 0usize;
    while guard < 128 {
        let key = unsafe { core::ptr::read(p) };
        let val = unsafe { core::ptr::read(p.add(1)) };
        p = unsafe { p.add(2) };
        if key == AT_NULL {
            break;
        }
        match key {
            AT_PHDR => at_phdr = val,
            AT_PHENT => at_phent = val,
            AT_PHNUM => at_phnum = val,
            AT_PAGESZ => at_pagesz = val,
            AT_BASE => at_base = val,
            AT_ENTRY => at_entry = val,
            AT_SYSINFO_EHDR => at_vdso = val,
            _ => {}
        }
        guard += 1;
    }

    if at_base == 0 || at_entry == 0 || at_phdr == 0 || at_phent != 56 || at_phnum == 0 || at_pagesz != 4096 {
        let mut raw = MaybeUninit::<[u8; 256]>::uninit();
        let mut lb = LineBuf::new(raw.as_mut_ptr() as *mut u8);
        lb.push_bytes(b"[r20-ld] FAIL invalid auxv base=");
        lb.push_hex(at_base);
        lb.push_bytes(b" entry=");
        lb.push_hex(at_entry);
        lb.push_bytes(b" phdr=");
        lb.push_hex(at_phdr);
        lb.push_bytes(b" phent=");
        lb.push_dec(at_phent);
        lb.push_bytes(b" phnum=");
        lb.push_dec(at_phnum);
        lb.push(b'\n');
        sys_write_stdout(lb.as_slice());
        sys_exit_group(91);
    }

    // Walk mapped program headers of main executable directly in user memory.
    let mut load_count = 0u64;
    let mut has_interp = false;
    let mut i = 0u64;
    while i < at_phnum {
        let ph_ptr = (at_phdr as usize + (i as usize) * (at_phent as usize)) as *const Elf64Phdr;
        let p_type = unsafe { core::ptr::read(&(*ph_ptr).p_type) };
        if p_type == PT_LOAD {
            load_count += 1;
        } else if p_type == PT_INTERP {
            has_interp = true;
        }
        i += 1;
    }

    if load_count == 0 || !has_interp {
        sys_write_stdout(b"[r20-ld] FAIL phdr table missing PT_LOAD or PT_INTERP\n");
        sys_exit_group(92);
    }

    // Verify vDSO ELF magic when AT_SYSINFO_EHDR is present.
    let mut vdso_ok = false;
    if at_vdso != 0 {
        let vp = at_vdso as *const u8;
        let m0 = unsafe { core::ptr::read(vp) };
        let m1 = unsafe { core::ptr::read(vp.add(1)) };
        let m2 = unsafe { core::ptr::read(vp.add(2)) };
        let m3 = unsafe { core::ptr::read(vp.add(3)) };
        if m0 != 0x7f || m1 != b'E' || m2 != b'L' || m3 != b'F' {
            sys_write_stdout(b"[r20-ld] FAIL AT_SYSINFO_EHDR bad ELF magic\n");
            sys_exit_group(93);
        }
        vdso_ok = true;
    }

    let mut raw = MaybeUninit::<[u8; 256]>::uninit();
    let mut lb = LineBuf::new(raw.as_mut_ptr() as *mut u8);
    lb.push_bytes(b"[r20-ld] base=");
    lb.push_hex(at_base);
    lb.push_bytes(b" phdr=");
    lb.push_hex(at_phdr);
    lb.push_bytes(b" phnum=");
    lb.push_dec(at_phnum);
    lb.push_bytes(b" loads=");
    lb.push_dec(load_count);
    lb.push_bytes(b" entry=");
    lb.push_hex(at_entry);
    lb.push_bytes(b" vdso=");
    if vdso_ok {
        lb.push_hex(at_vdso);
    } else {
        lb.push_bytes(b"none");
    }
    lb.push_bytes(b" -> jump\n");
    sys_write_stdout(lb.as_slice());

    at_entry as usize
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    sys_exit_group(99)
}
