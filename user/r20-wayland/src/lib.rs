//! Standalone zero-libc pure-Rust 4-arch Wayland wire-protocol library for R20.
//!
//! Shared by `r20-wl-compositor` and `r20-wl-client`.

#![no_std]

#[macro_use]
pub mod sys;
pub mod arch;
pub mod drm;
pub mod wire;

/// Emit the static Linux ELF64 `_start` entry point and `#[panic_handler]` directly
/// in each binary crate so `--gc-sections` always retains `_start`.
#[macro_export]
macro_rules! r20_wayland_entry {
    ($entry_fn:ident, $tag:literal) => {
        #[cfg(target_arch = "x86_64")]
        core::arch::global_asm!(
            concat!(
                ".section .text._start, \"ax\"\n",
                ".global _start\n",
                "_start:\n",
                "    xor rbp, rbp\n",
                "    mov rdi, rsp\n",
                "    and rsp, -16\n",
                "    call ", stringify!($entry_fn), "\n",
                "    ud2\n",
            )
        );

        #[cfg(target_arch = "aarch64")]
        core::arch::global_asm!(
            concat!(
                ".section .text._start, \"ax\"\n",
                ".global _start\n",
                "_start:\n",
                "    mov x29, #0\n",
                "    mov x30, #0\n",
                "    mov x0, sp\n",
                "    bl ", stringify!($entry_fn), "\n",
                "    brk #0\n",
            )
        );

        #[cfg(target_arch = "riscv64")]
        core::arch::global_asm!(
            concat!(
                ".section .text._start, \"ax\"\n",
                ".global _start\n",
                "_start:\n",
                "    mv a0, sp\n",
                "    andi sp, sp, -16\n",
                "    call ", stringify!($entry_fn), "\n",
                "    unimp\n",
            )
        );

        #[cfg(target_arch = "loongarch64")]
        core::arch::global_asm!(
            concat!(
                ".section .text._start, \"ax\"\n",
                ".global _start\n",
                "_start:\n",
                "    move $a0, $sp\n",
                "    addi.d $t0, $zero, -16\n",
                "    and $sp, $sp, $t0\n",
                "    bl ", stringify!($entry_fn), "\n",
                "    break 0\n",
            )
        );

        #[panic_handler]
        fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
            $crate::uprintln!("[FAIL] {} panicked!", $tag);
            $crate::sys::exit_group(1)
        }
    };
}
