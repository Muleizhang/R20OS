//! R20 Linux 64-bit ABI subsystem:
//! - Unified arch-aware syscall dispatcher (`x86_64` + `asm-generic` for `aarch64`/`riscv64`/`loongarch64`)
//! - Exact architecture-specific `struct stat`, `struct epoll_event`, `O_*` flags, and `clone` conventions
//! - Static + Dynamic ELF64 loader (`PT_LOAD`, PIE, `PT_INTERP`, `PT_TLS`, `#!` scripts, `AT_*` auxv, vDSO)
//! - Full shared SQ/CQ ring `io_uring` implementation (`FileOps` + `mmap_frame`)

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod elf_loader;
pub mod inotify;
pub mod io_uring;
pub mod process;
pub mod signalfd;
pub mod syscall;
pub mod types;
pub mod usercopy;

#[cfg(test)]
mod test_fallbacks;
#[cfg(test)]
mod tests;

use alloc::sync::Arc;

use r20_core::errno::SysResult;
use r20_core::hal::BootInfo;
use r20_core::services::KernelServices;
use r20_core::vfs_iface::FileOps;

fn abi_fd_get(fd: i32) -> Option<Arc<dyn FileOps>> {
    process::current_process()
        .fd_table
        .lock()
        .get(fd)
        .map(|e| e.file)
}

fn abi_fd_insert(file: Arc<dyn FileOps>, cloexec: bool) -> SysResult<i32> {
    process::current_process()
        .fd_table
        .lock()
        .alloc(file, cloexec, None)
}

fn abi_fd_close(fd: i32) -> SysResult<()> {
    process::current_process()
        .fd_table
        .lock()
        .remove(fd)
        .map(|_| ())
}

/// Register the Linux ABI syscall dispatcher, process FD table hooks (for DRM PRIME, etc.),
/// live procfs inspector hooks, and initialize PID 1 ABI context.
pub fn init(_boot_info: &BootInfo) {
    KernelServices::register_syscall_handler(syscall::dispatch_syscall_frame);
    KernelServices::register_fd_hooks(abi_fd_get, abi_fd_insert, abi_fd_close);
    KernelServices::register_process_exit_hook(process::unregister_process);
    KernelServices::register_proc_inspector(
        process::inspect_proc,
        process::list_proc_pids,
        process::get_proc_fd_file,
    );
    inotify::register_fs_notify_hook();
    let _ = process::process_for_pid(1);
    r20_core::kinfo!(
        "r20-abi: Linux 64-bit syscall ABI + FD + procfs inspector hooks registered ({} arch)",
        usercopy::active_arch().as_str()
    );
}
