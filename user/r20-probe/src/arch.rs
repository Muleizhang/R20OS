//! Architecture-specific Linux 64-bit entry `_start`, raw inline-assembly syscall wrappers
//! (`syscall0`..`syscall6`), signal restorer trampoline, and safe `clone` thread spawner
//! for `x86_64`, `aarch64`, `riscv64`, and `loongarch64`.

use core::arch::{asm, global_asm};

// =============================================================================
// Entry point `_start` (extracts initial SP -> `r20_probe_entry(sp)`)
// =============================================================================

#[cfg(target_arch = "x86_64")]
global_asm!(
    r#"
    .section .text._start, "ax"
    .global _start
_start:
    xor rbp, rbp
    mov rdi, rsp
    and rsp, -16
    call r20_probe_entry
    ud2

    .global r20_sigreturn_trampoline
r20_sigreturn_trampoline:
    mov rax, 15
    syscall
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
    bl r20_probe_entry
    brk #0

    .global r20_sigreturn_trampoline
r20_sigreturn_trampoline:
    mov x8, #139
    svc #0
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
    call r20_probe_entry
    unimp

    .global r20_sigreturn_trampoline
r20_sigreturn_trampoline:
    li a7, 139
    ecall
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
    bl r20_probe_entry
    break 0

    .global r20_sigreturn_trampoline
r20_sigreturn_trampoline:
    ori $a7, $zero, 139
    syscall 0
    break 0
"#
);

#[allow(dead_code)]
extern "C" {
    pub fn r20_sigreturn_trampoline();
}

// =============================================================================
// Raw inline syscall wrappers (x86_64, aarch64, riscv64, loongarch64)
// =============================================================================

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

// =============================================================================
// Safe stack-switching thread spawn via Linux `clone`
// =============================================================================

/// Spawn a new thread sharing memory (`CLONE_VM|CLONE_THREAD|...`) on `stack_top`.
/// The child invokes `entry(arg)` and immediately calls `SYS_exit(0)`.
#[cfg(target_arch = "x86_64")]
pub unsafe fn clone_thread(
    flags: usize,
    stack_top: usize,
    ptid: usize,
    ctid: usize,
    tls: usize,
    entry: extern "C" fn(usize) -> !,
    arg: usize,
) -> isize {
    // Place `(entry, arg)` at the top of the child's 16-byte-aligned stack.
    let child_sp = (stack_top & !15) - 16;
    *(child_sp as *mut usize) = entry as usize;
    *((child_sp + 8) as *mut usize) = arg;

    let ret: isize;
    asm!(
        "syscall",
        "test rax, rax",
        "jnz 2f",
        "xor rbp, rbp",
        "pop r12",       // entry
        "pop rdi",       // arg
        "call r12",
        "mov edi, eax",
        "mov eax, 60",   // SYS_exit
        "syscall",
        "ud2",
        "2:",
        inlateout("rax") 56usize => ret, // NR_clone = 56
        in("rdi") flags,
        in("rsi") child_sp,
        in("rdx") ptid,
        in("r10") ctid,
        in("r8") tls,
        out("rcx") _,
        out("r11") _,
        out("r12") _,
    );
    ret
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn clone_thread(
    flags: usize,
    stack_top: usize,
    ptid: usize,
    ctid: usize,
    tls: usize,
    entry: extern "C" fn(usize) -> !,
    arg: usize,
) -> isize {
    let child_sp = (stack_top & !15) - 16;
    *(child_sp as *mut usize) = entry as usize;
    *((child_sp + 8) as *mut usize) = arg;

    let ret: isize;
    asm!(
        "svc #0",
        "cbnz x0, 2f",
        "ldr x9, [sp, #0]",
        "ldr x0, [sp, #8]",
        "add sp, sp, #16",
        "blr x9",
        "mov x8, #93",   // NR_exit
        "svc #0",
        "brk #0",
        "2:",
        in("x8") 220usize, // NR_clone
        inlateout("x0") flags => ret,
        in("x1") child_sp,
        in("x2") ptid,
        in("x3") tls,      // CLONE_BACKWARDS: tls in x3, ctid in x4
        in("x4") ctid,
        out("x9") _,
    );
    ret
}

#[cfg(target_arch = "riscv64")]
pub unsafe fn clone_thread(
    flags: usize,
    stack_top: usize,
    ptid: usize,
    ctid: usize,
    tls: usize,
    entry: extern "C" fn(usize) -> !,
    arg: usize,
) -> isize {
    let child_sp = (stack_top & !15) - 16;
    *(child_sp as *mut usize) = entry as usize;
    *((child_sp + 8) as *mut usize) = arg;

    let ret: isize;
    asm!(
        "ecall",
        "bnez a0, 2f",
        "ld t0, 0(sp)",
        "ld a0, 8(sp)",
        "addi sp, sp, 16",
        "jalr ra, t0, 0",
        "li a7, 93",
        "ecall",
        "unimp",
        "2:",
        in("a7") 220usize, // NR_clone
        inlateout("a0") flags => ret,
        in("a1") child_sp,
        in("a2") ptid,
        in("a3") tls,      // CLONE_BACKWARDS
        in("a4") ctid,
        out("t0") _,
    );
    ret
}

#[cfg(target_arch = "loongarch64")]
pub unsafe fn clone_thread(
    flags: usize,
    stack_top: usize,
    ptid: usize,
    ctid: usize,
    tls: usize,
    entry: extern "C" fn(usize) -> !,
    arg: usize,
) -> isize {
    let child_sp = (stack_top & !15) - 16;
    *(child_sp as *mut usize) = entry as usize;
    *((child_sp + 8) as *mut usize) = arg;

    let ret: isize;
    asm!(
        "syscall 0",
        "bnez $a0, 2f",
        "ld.d $t0, $sp, 0",
        "ld.d $a0, $sp, 8",
        "addi.d $sp, $sp, 16",
        "jirl $ra, $t0, 0",
        "ori $a7, $zero, 93",
        "syscall 0",
        "break 0",
        "2:",
        in("$a7") 220usize, // NR_clone
        inlateout("$a0") flags => ret,
        in("$a1") child_sp,
        in("$a2") ptid,
        in("$a3") tls,      // CLONE_BACKWARDS
        in("$a4") ctid,
        out("$t0") _,
    );
    ret
}

/// Architecture name string.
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
