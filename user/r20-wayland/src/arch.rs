//! Raw 4-architecture Linux 64-bit inline-assembly syscall wrappers
//! (`x86_64`, `aarch64`, `riscv64`, `loongarch64`).

use core::arch::asm;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn syscall6(
    nr: usize,
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> isize {
    let ret: isize;
    asm!(
        "syscall",
        inlateout("rax") nr => ret,
        in("rdi") a0,
        in("rsi") a1,
        in("rdx") a2,
        in("r10") a3,
        in("r8") a4,
        in("r9") a5,
        out("rcx") _,
        out("r11") _,
        options(nostack)
    );
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn syscall6(
    nr: usize,
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> isize {
    let ret: isize;
    asm!(
        "svc #0",
        in("x8") nr,
        inlateout("x0") a0 => ret,
        in("x1") a1,
        in("x2") a2,
        in("x3") a3,
        in("x4") a4,
        in("x5") a5,
        options(nostack)
    );
    ret
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub unsafe fn syscall6(
    nr: usize,
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> isize {
    let ret: isize;
    asm!(
        "ecall",
        in("a7") nr,
        inlateout("a0") a0 => ret,
        in("a1") a1,
        in("a2") a2,
        in("a3") a3,
        in("a4") a4,
        in("a5") a5,
        options(nostack)
    );
    ret
}

#[cfg(target_arch = "loongarch64")]
#[inline(always)]
pub unsafe fn syscall6(
    nr: usize,
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> isize {
    let ret: isize;
    asm!(
        "syscall 0",
        in("$a7") nr,
        inlateout("$a0") a0 => ret,
        in("$a1") a1,
        in("$a2") a2,
        in("$a3") a3,
        in("$a4") a4,
        in("$a5") a5,
        options(nostack)
    );
    ret
}

#[inline(always)]
pub unsafe fn syscall0(nr: usize) -> isize {
    syscall6(nr, 0, 0, 0, 0, 0, 0)
}
#[inline(always)]
pub unsafe fn syscall1(nr: usize, a0: usize) -> isize {
    syscall6(nr, a0, 0, 0, 0, 0, 0)
}
#[inline(always)]
pub unsafe fn syscall2(nr: usize, a0: usize, a1: usize) -> isize {
    syscall6(nr, a0, a1, 0, 0, 0, 0)
}
#[inline(always)]
pub unsafe fn syscall3(nr: usize, a0: usize, a1: usize, a2: usize) -> isize {
    syscall6(nr, a0, a1, a2, 0, 0, 0)
}
#[inline(always)]
pub unsafe fn syscall4(nr: usize, a0: usize, a1: usize, a2: usize, a3: usize) -> isize {
    syscall6(nr, a0, a1, a2, a3, 0, 0)
}
#[inline(always)]
pub unsafe fn syscall5(
    nr: usize,
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
) -> isize {
    syscall6(nr, a0, a1, a2, a3, a4, 0)
}

pub const fn arch_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        "x86_64"
    }
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64"
    }
    #[cfg(target_arch = "riscv64")]
    {
        "riscv64"
    }
    #[cfg(target_arch = "loongarch64")]
    {
        "loongarch64"
    }
}
