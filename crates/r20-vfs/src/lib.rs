//! R20 Virtual File System, mount tree, 64-shard dentry cache, per-process FD table,
//! tmpfs, SVR4 newc cpio initramfs, pure-Rust RW ext4 & FAT32 drivers, devfs/procfs/sysfs,
//! zero-copy FrameRef pipes + splice/tee/sendfile, epoll (LT & ET), eventfd, and timerfd.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod dcache;
pub mod epoll;
pub mod ext4;
pub mod fat32;
pub mod fdtable;
pub mod frame_buf;
pub mod initramfs;
pub mod mount;
pub mod pipe;
pub mod pseudo;
pub mod tmpfs;
pub mod vfs;

use alloc::boxed::Box;
use core::slice;
use core::sync::atomic::{AtomicUsize, Ordering};

use r20_core::hal::BootInfo;
use r20_core::services::KernelServices;
use r20_core::vfs_iface::VfsOps;

pub use dcache::{Dcache, DcacheStats, DCACHE_SHARDS};
pub use epoll::{
    advance_monotonic_clock_ns, monotonic_now_ns, poll_fds, EpollEvent, EpollFile, EventFd,
    Itimerspec, PollFdEntry, TimerFd, EFD_CLOEXEC, EFD_NONBLOCK, EFD_SEMAPHORE, EPOLL_CLOEXEC,
    EPOLL_CTL_ADD, EPOLL_CTL_DEL, EPOLL_CTL_MOD, TFD_CLOEXEC, TFD_NONBLOCK, TFD_TIMER_ABSTIME,
};
pub use ext4::Ext4Fs;
pub use fat32::Fat32Fs;
pub use fdtable::{fcntl_cmd, FdEntry, FdTable, DEFAULT_MAX_FDS, HARD_MAX_FDS};
pub use initramfs::{makedev, parse_cpio, unpack_cpio_into, unpack_cpio_into_tmpfs};
pub use mount::{
    MountEntry, MountInfo, MountTable, MountVersion, MountedFsOps, DEVPTS_SUPER_MAGIC,
    EXT4_SUPER_MAGIC, MSDOS_SUPER_MAGIC, PROC_SUPER_MAGIC, SYSFS_MAGIC, TMPFS_MAGIC,
};
pub use pipe::{
    create_pipe, pipe_get_size, pipe_set_size, sendfile, splice, tee, PipeRead, PipeWrite,
    DEFAULT_PIPE_PAGES, SPLICE_F_GIFT, SPLICE_F_MORE, SPLICE_F_MOVE, SPLICE_F_NONBLOCK,
};
pub use pseudo::{DevFs, DevPtsFs, ProcFs, SysFs};
pub use tmpfs::{Tmpfs, TmpfsFile, TmpfsInode, XATTR_CREATE, XATTR_REPLACE};
pub use vfs::{ResolvedPath, Vfs, F_OK, MAX_SYMLINK_DEPTH, PATH_MAX, R_OK, W_OK, X_OK};

static GLOBAL_VFS_PTR: AtomicUsize = AtomicUsize::new(0);

/// Return a `'static` reference to the global kernel [`Vfs`] if initialized.
pub fn global_vfs() -> Option<&'static Vfs> {
    let ptr = GLOBAL_VFS_PTR.load(Ordering::Acquire);
    if ptr == 0 {
        None
    } else {
        // SAFETY: Written once by `init()` via `Box::leak` and never freed.
        Some(unsafe { &*(ptr as *const Vfs) })
    }
}

/// Unpack the boot initramfs into the global VFS root tmpfs (if present in `boot_info`).
pub fn unpack_boot_initramfs(boot_info: &BootInfo) {
    let Some(vfs) = global_vfs() else {
        return;
    };
    if !boot_info.has_initramfs() {
        return;
    }
    let va = boot_info.phys_to_virt(boot_info.initramfs_pa);
    let len = boot_info.initramfs_len as usize;
    if va.is_null() || len == 0 {
        return;
    }
    // SAFETY: Bootloader/arch HAL guarantees `[initramfs_pa, initramfs_pa + initramfs_len)`
    // is mapped read-only in HHDM and remains valid during boot.
    let cpio_slice = unsafe { slice::from_raw_parts(va.as_u64() as *const u8, len) };
    match vfs.mount_initramfs(cpio_slice) {
        Ok(entries) => {
            r20_core::kinfo!("r20-vfs: unpacked initramfs ({} entries, {} bytes)", entries, len);
        }
        Err(e) => {
            r20_core::kwarn!("r20-vfs: failed to unpack initramfs: {}", e);
        }
    }
}

/// Initialize the global VFS, optionally unpacking the boot initramfs, mount `/dev`, `/proc`,
/// and `/sys`, and register the VFS with [`KernelServices`].
pub fn init_with_options(boot_info: &BootInfo, unpack_initramfs: bool) {
    if GLOBAL_VFS_PTR.load(Ordering::Acquire) != 0 {
        return;
    }

    let vfs: &'static Vfs = Box::leak(Box::new(Vfs::new()));
    let raw = vfs as *const Vfs as usize;
    if GLOBAL_VFS_PTR
        .compare_exchange(0, raw, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }

    // Unpack initramfs before mounting /dev, /proc, /sys so initramfs directories exist cleanly.
    if unpack_initramfs {
        unpack_boot_initramfs(boot_info);
    }

    if let Err(e) = vfs.mount_standard_pseudo_fs() {
        r20_core::kwarn!("r20-vfs: pseudo-fs mount warning: {}", e);
    }

    KernelServices::register_vfs(vfs);
}

/// Initialize the global VFS, unpack the boot initramfs (if provided in `boot_info`), mount
/// `/dev`, `/proc`, and `/sys`, and register the VFS with [`KernelServices`].
pub fn init(boot_info: &BootInfo) {
    init_with_options(boot_info, true);
}
