//! Standalone zero-libc 4-arch PIE dynamic ELF guest (`/bin/r20-dyn-hello`)
//! requesting `PT_INTERP = "/lib/r20-ld.so"`.
//!
//! When executed by R20's ELF64 loader:
//! 1. Kernel maps this PIE binary at `pie_base` (`0x10_0000_0000`) and `/lib/r20-ld.so`
//!    at `interp_base` (`0x30_0000_0000`), setting `AT_BASE`, `AT_PHDR`, `AT_ENTRY`,
//!    and `AT_SYSINFO_EHDR`.
//! 2. Kernel enters `/lib/r20-ld.so`, which verifies the auxiliary vector & mapped PHDRs,
//!    restores `initial_sp`, and jumps to this binary's `AT_ENTRY` (`_start`).
//! 3. This binary verifies that `initial_sp` + `auxv` arrived intact after the
//!    dynamic-linker handoff, prints `R20_DYN_ELF_OK`, and exits with code 0.

#![no_std]
#![no_main]

use core::arch::{asm, global_asm};
use core::mem::MaybeUninit;
use core::panic::PanicInfo;

/// Real ELF `PT_INTERP` program interpreter path embedded in `.interp`.
#[used]
#[link_section = ".interp"]
pub static INTERP: [u8; 15] = *b"/lib/r20-ld.so\0";

#[cfg(target_arch = "x86_64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    xor rbp, rbp
    mov rdi, rsp
    and rsp, -16
    call r20_dyn_main
    ud2
"#
);

#[cfg(target_arch = "aarch64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    mov x29, #0
    mov x30, #0
    mov x0, sp
    bl r20_dyn_main
    brk #0
"#
);

#[cfg(target_arch = "riscv64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    mv a0, sp
    andi sp, sp, -16
    call r20_dyn_main
    unimp
"#
);

#[cfg(target_arch = "loongarch64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    move $a0, $sp
    addi.d $t0, $zero, -16
    and $sp, $sp, $t0
    bl r20_dyn_main
    break 0
"#
);

#[cfg(target_arch = "x86_64")]
const SYS_WRITE: usize = 1;
#[cfg(target_arch = "x86_64")]
const SYS_GETPID: usize = 39;
#[cfg(target_arch = "x86_64")]
const SYS_EXIT_GROUP: usize = 231;

#[cfg(not(target_arch = "x86_64"))]
const SYS_WRITE: usize = 64;
#[cfg(not(target_arch = "x86_64"))]
const SYS_GETPID: usize = 172;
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
fn sys_getpid() -> u64 {
    unsafe { syscall3(SYS_GETPID, 0, 0, 0).max(0) as u64 }
}

#[inline(always)]
fn sys_exit_group(code: usize) -> ! {
    unsafe {
        let _ = syscall3(SYS_EXIT_GROUP, code, 0, 0);
    }
    loop {}
}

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

const AT_NULL: u64 = 0;
const AT_PHDR: u64 = 3;
const AT_BASE: u64 = 7;
const AT_ENTRY: u64 = 9;

#[no_mangle]
pub extern "C" fn r20_dyn_main(initial_sp: usize) -> ! {
    let mut p = initial_sp as *const u64;
    let argc = unsafe { core::ptr::read(p) } as usize;
    p = unsafe { p.add(1 + argc + 1) };
    while unsafe { core::ptr::read(p) } != 0 {
        p = unsafe { p.add(1) };
    }
    p = unsafe { p.add(1) };

    let mut at_phdr: u64 = 0;
    let mut at_base: u64 = 0;
    let mut at_entry: u64 = 0;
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
            AT_BASE => at_base = val,
            AT_ENTRY => at_entry = val,
            _ => {}
        }
        guard += 1;
    }

    if at_base == 0 || at_entry == 0 || at_phdr == 0 {
        sys_write_stdout(b"[r20-dyn] FAIL missing AT_BASE/AT_ENTRY/AT_PHDR after r20-ld handoff\n");
        sys_exit_group(1);
    }

    let pid = sys_getpid();
    let mut raw = MaybeUninit::<[u8; 256]>::uninit();
    let mut lb = LineBuf::new(raw.as_mut_ptr() as *mut u8);
    lb.push_bytes(b"[r20-dyn] pid=");
    lb.push_dec(pid);
    lb.push_bytes(b" base=");
    lb.push_hex(at_base);
    lb.push_bytes(b" entry=");
    lb.push_hex(at_entry);
    lb.push_bytes(b" phdr=");
    lb.push_hex(at_phdr);
    lb.push_bytes(b"\nR20_DYN_ELF_OK\n");
    sys_write_stdout(lb.as_slice());

    sys_exit_group(0)
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    sys_exit_group(2)
}
