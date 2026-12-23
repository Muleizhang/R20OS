//! Exact Linux 64-bit ABI structs, architecture-specific layouts, and constants.
//!
//! All structures have compile-time size assertions matching official Linux UAPI headers
//! across `x86_64` and `asm-generic` (`aarch64`, `riscv64`, `loongarch64`).

use core::mem::{size_of, MaybeUninit};
use core::ptr;

use r20_core::hal::ArchKind;
use r20_core::vfs_iface::KStat;

/// Marker trait for plain-old-data (`#[repr(C)]`, no padding invariants) Linux ABI structs
/// that may be safely serialized to/from user memory byte slices.
///
/// # Safety
/// Every bit pattern must be valid for the implementing type.
pub unsafe trait Pod: Copy + 'static {}

/// Copy a `Pod` value from raw bytes (handles arbitrary alignment safely).
#[inline]
pub fn pod_from_bytes<T: Pod>(bytes: &[u8]) -> Option<T> {
    if bytes.len() < size_of::<T>() {
        return None;
    }
    // SAFETY: `bytes` has at least `size_of::<T>()` readable bytes and `T: Pod` accepts any bits.
    Some(unsafe { ptr::read_unaligned(bytes.as_ptr() as *const T) })
}

/// View a `Pod` value as a raw byte slice of length `size_of::<T>()`.
#[inline]
pub fn pod_as_bytes<T: Pod>(val: &T) -> &[u8] {
    // SAFETY: `val` is a valid reference to `size_of::<T>()` initialized bytes (all fields
    // including explicit padding fields are initialized on our ABI structs).
    unsafe { core::slice::from_raw_parts(val as *const T as *const u8, size_of::<T>()) }
}

/// Create a zero-initialized `Pod` value.
#[inline]
pub fn pod_zeroed<T: Pod>() -> T {
    // SAFETY: all-zeros is a valid bit pattern for every `Pod` type.
    unsafe { MaybeUninit::<T>::zeroed().assume_init() }
}

unsafe impl Pod for u8 {}
unsafe impl Pod for i8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for i16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for i64 {}
unsafe impl Pod for usize {}
unsafe impl Pod for isize {}
unsafe impl Pod for [u8; 4] {}
unsafe impl Pod for [u8; 8] {}
unsafe impl Pod for [u8; 16] {}
unsafe impl Pod for [i32; 2] {}
unsafe impl Pod for r20_core::time::Timespec {}
unsafe impl Pod for r20_core::time::Timeval {}

// =============================================================================
// AT_* / FCNTL / POLL / EPOLL / MMAP / FUTEX / PRCTL / REBOOT constants
// =============================================================================

pub const AT_FDCWD: i32 = -100;
pub const AT_SYMLINK_NOFOLLOW: u32 = 0x100;
pub const AT_REMOVEDIR: u32 = 0x200;
pub const AT_SYMLINK_FOLLOW: u32 = 0x400;
pub const AT_NO_AUTOMOUNT: u32 = 0x800;
pub const AT_EMPTY_PATH: u32 = 0x1000;
pub const AT_EACCESS: u32 = 0x200;

// Seek origins
pub const SEEK_SET: i32 = 0;
pub const SEEK_CUR: i32 = 1;
pub const SEEK_END: i32 = 2;

// fcntl commands
pub const F_DUPFD: u32 = 0;
pub const F_GETFD: u32 = 1;
pub const F_SETFD: u32 = 2;
pub const F_GETFL: u32 = 3;
pub const F_SETFL: u32 = 4;
pub const F_GETLK: u32 = 5;
pub const F_SETLK: u32 = 6;
pub const F_SETLKW: u32 = 7;
pub const F_SETOWN: u32 = 8;
pub const F_GETOWN: u32 = 9;
pub const F_OFD_GETLK: u32 = 36;
pub const F_OFD_SETLK: u32 = 37;
pub const F_OFD_SETLKW: u32 = 38;
pub const F_DUPFD_CLOEXEC: u32 = 1030;
pub const F_SETPIPE_SZ: u32 = 1031;
pub const F_GETPIPE_SZ: u32 = 1032;
pub const F_ADD_SEALS: u32 = 1033;
pub const F_GET_SEALS: u32 = 1034;

// POSIX fcntl lock types (`struct flock.l_type`)
pub const F_RDLCK: i16 = 0;
pub const F_WRLCK: i16 = 1;
pub const F_UNLCK: i16 = 2;

// utimensat special tv_nsec values
pub const UTIME_NOW: i64 = 0x3fff_ffff;
pub const UTIME_OMIT: i64 = 0x3fff_fffe;

// preadv2 / pwritev2 RWF_* flags
pub const RWF_HIPRI: u32 = 0x0000_0001;
pub const RWF_DSYNC: u32 = 0x0000_0002;
pub const RWF_SYNC: u32 = 0x0000_0004;
pub const RWF_NOWAIT: u32 = 0x0000_0008;
pub const RWF_APPEND: u32 = 0x0000_0010;
pub const RWF_SUPPORTED: u32 = RWF_HIPRI | RWF_DSYNC | RWF_SYNC | RWF_NOWAIT | RWF_APPEND;

pub const FD_CLOEXEC: u32 = 1;

// memfd flags & seals
pub const MFD_CLOEXEC: u32 = 0x0001;
pub const MFD_ALLOW_SEALING: u32 = 0x0002;
pub const MFD_HUGETLB: u32 = 0x0004;

pub const F_SEAL_SEAL: u32 = 0x0001;
pub const F_SEAL_SHRINK: u32 = 0x0002;
pub const F_SEAL_GROW: u32 = 0x0004;
pub const F_SEAL_WRITE: u32 = 0x0008;
pub const F_SEAL_FUTURE_WRITE: u32 = 0x0010;

// epoll_ctl ops
pub const EPOLL_CTL_ADD: i32 = 1;
pub const EPOLL_CTL_DEL: i32 = 2;
pub const EPOLL_CTL_MOD: i32 = 3;
pub const EPOLL_CLOEXEC: u32 = 0o2000000;

// eventfd flags
pub const EFD_SEMAPHORE: u32 = 1;
pub const EFD_CLOEXEC: u32 = 0o2000000;
pub const EFD_NONBLOCK: u32 = 0o4000;

// timerfd flags
pub const TFD_CLOEXEC: u32 = 0o2000000;
pub const TFD_NONBLOCK: u32 = 0o4000;
pub const TFD_TIMER_ABSTIME: u32 = 1;

// ioctl common commands
pub const FIONBIO: usize = 0x5421;
pub const FIOCLEX: usize = 0x5451;
pub const FIONCLEX: usize = 0x5450;
pub const FIONREAD: usize = 0x541B;
pub const TCGETS: usize = 0x5401;
pub const TIOCGWINSZ: usize = 0x5413;
pub const TIOCGPGRP: usize = 0x540F;
pub const TIOCSPGRP: usize = 0x5410;

// Socket interface query ioctls (`<linux/sockios.h>`)
pub const SIOCGIFNAME: usize = 0x8910;
pub const SIOCGIFCONF: usize = 0x8912;
pub const SIOCGIFFLAGS: usize = 0x8913;
pub const SIOCGIFADDR: usize = 0x8915;
pub const SIOCGIFBRDADDR: usize = 0x8919;
pub const SIOCGIFNETMASK: usize = 0x891B;
pub const SIOCGIFMTU: usize = 0x8921;
pub const SIOCGIFHWADDR: usize = 0x8927;
pub const SIOCGIFINDEX: usize = 0x8933;
pub const SIOCGIFTXQLEN: usize = 0x8942;

pub const ARPHRD_ETHER: u16 = 1;
pub const ARPHRD_LOOPBACK: u16 = 772;

// Linux capability ABI versions (`<linux/capability.h>`)
pub const LINUX_CAPABILITY_VERSION_1: u32 = 0x1998_0330;
pub const LINUX_CAPABILITY_VERSION_2: u32 = 0x2007_1026;
pub const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

// madvise advice constants
pub const MADV_NORMAL: i32 = 0;
pub const MADV_RANDOM: i32 = 1;
pub const MADV_SEQUENTIAL: i32 = 2;
pub const MADV_WILLNEED: i32 = 3;
pub const MADV_DONTNEED: i32 = 4;
pub const MADV_FREE: i32 = 8;
pub const MADV_REMOVE: i32 = 9;
pub const MADV_DONTFORK: i32 = 10;
pub const MADV_DOFORK: i32 = 11;
pub const MADV_MERGEABLE: i32 = 12;
pub const MADV_UNMERGEABLE: i32 = 13;
pub const MADV_HUGEPAGE: i32 = 14;
pub const MADV_NOHUGEPAGE: i32 = 15;
pub const MADV_DONTDUMP: i32 = 16;
pub const MADV_DODUMP: i32 = 17;

// mremap flags
pub const MREMAP_MAYMOVE: u32 = 1;
pub const MREMAP_FIXED: u32 = 2;
pub const MREMAP_DONTUNMAP: u32 = 4;

// futex operations
pub const FUTEX_WAIT: u32 = 0;
pub const FUTEX_WAKE: u32 = 1;
pub const FUTEX_FD: u32 = 2;
pub const FUTEX_REQUEUE: u32 = 3;
pub const FUTEX_CMP_REQUEUE: u32 = 4;
pub const FUTEX_WAKE_OP: u32 = 5;
pub const FUTEX_LOCK_PI: u32 = 6;
pub const FUTEX_UNLOCK_PI: u32 = 7;
pub const FUTEX_TRYLOCK_PI: u32 = 8;
pub const FUTEX_WAIT_BITSET: u32 = 9;
pub const FUTEX_WAKE_BITSET: u32 = 10;
pub const FUTEX_PRIVATE_FLAG: u32 = 128;
pub const FUTEX_CLOCK_REALTIME: u32 = 256;
pub const FUTEX_CMD_MASK: u32 = !(FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME);
pub const FUTEX_BITSET_MATCH_ANY: u32 = 0xffff_ffff;

// sigprocmask how
pub const SIG_BLOCK: i32 = 0;
pub const SIG_UNBLOCK: i32 = 1;
pub const SIG_SETMASK: i32 = 2;

// sigaltstack flags
pub const SS_ONSTACK: i32 = 1;
pub const SS_DISABLE: i32 = 2;
pub const MINSIGSTKSZ: usize = 2048;

// wait4 / waitid options
pub const WNOHANG: u32 = 1;
pub const WUNTRACED: u32 = 2;
pub const WEXITED: u32 = 4;
pub const WCONTINUED: u32 = 8;
pub const P_ALL: u32 = 0;
pub const P_PID: u32 = 1;
pub const P_PGID: u32 = 2;

// arch_prctl codes (x86_64)
pub const ARCH_SET_GS: usize = 0x1001;
pub const ARCH_SET_FS: usize = 0x1002;
pub const ARCH_GET_FS: usize = 0x1003;
pub const ARCH_GET_GS: usize = 0x1004;

// prctl options
pub const PR_SET_PDEATHSIG: i32 = 1;
pub const PR_GET_PDEATHSIG: i32 = 2;
pub const PR_GET_DUMPABLE: i32 = 3;
pub const PR_SET_DUMPABLE: i32 = 4;
pub const PR_SET_NAME: i32 = 15;
pub const PR_GET_NAME: i32 = 16;
pub const PR_SET_NO_NEW_PRIVS: i32 = 38;
pub const PR_GET_NO_NEW_PRIVS: i32 = 39;
pub const PR_SET_THP_DISABLE: i32 = 41;
pub const PR_GET_THP_DISABLE: i32 = 42;
pub const PR_SET_VMA: i32 = 0x5356_4d41;

// reboot magic & commands
pub const LINUX_REBOOT_MAGIC1: u32 = 0xfee1_dead;
pub const LINUX_REBOOT_MAGIC2: u32 = 0x2812_1969;
pub const LINUX_REBOOT_MAGIC2A: u32 = 0x0512_1996;
pub const LINUX_REBOOT_MAGIC2B: u32 = 0x1604_1998;
pub const LINUX_REBOOT_MAGIC2C: u32 = 0x2011_2000;
pub const LINUX_REBOOT_CMD_RESTART: u32 = 0x0123_4567;
pub const LINUX_REBOOT_CMD_HALT: u32 = 0xcdef_0123;
pub const LINUX_REBOOT_CMD_CAD_ON: u32 = 0x89ab_cdef;
pub const LINUX_REBOOT_CMD_CAD_OFF: u32 = 0x0000_0000;
pub const LINUX_REBOOT_CMD_POWER_OFF: u32 = 0x4321_fedc;
pub const LINUX_REBOOT_CMD_RESTART2: u32 = 0xa1b2_c3d4;

// RLIMIT resources
pub const RLIMIT_CPU: u32 = 0;
pub const RLIMIT_FSIZE: u32 = 1;
pub const RLIMIT_DATA: u32 = 2;
pub const RLIMIT_STACK: u32 = 3;
pub const RLIMIT_CORE: u32 = 4;
pub const RLIMIT_RSS: u32 = 5;
pub const RLIMIT_NPROC: u32 = 6;
pub const RLIMIT_NOFILE: u32 = 7;
pub const RLIMIT_MEMLOCK: u32 = 8;
pub const RLIMIT_AS: u32 = 9;
pub const RLIMIT_LOCKS: u32 = 10;
pub const RLIMIT_SIGPENDING: u32 = 11;
pub const RLIMIT_MSGQUEUE: u32 = 12;
pub const RLIMIT_NICE: u32 = 13;
pub const RLIMIT_RTPRIO: u32 = 14;
pub const RLIMIT_RTTIME: u32 = 15;
pub const RLIM_NLIMITS: usize = 16;
pub const RLIM_INFINITY: u64 = u64::MAX;

// Socket/cmsg constants
pub const AF_UNSPEC: u16 = 0;
pub const AF_UNIX: u16 = 1;
pub const AF_INET: u16 = 2;
pub const AF_INET6: u16 = 10;
pub const AF_NETLINK: u16 = 16;
pub const NETLINK_ROUTE: i32 = 0;
pub const NETLINK_KOBJECT_UEVENT: i32 = 15;
pub const SOL_SOCKET: i32 = 1;
pub const SO_PASSCRED: i32 = 16;
pub const SO_PEERCRED: i32 = 17;
pub const SCM_RIGHTS: i32 = 1;
pub const SCM_CREDENTIALS: i32 = 2;
pub const SCM_MAX_FD: usize = 253;
pub const MSG_PEEK: u32 = 0x02;
pub const MSG_CTRUNC: u32 = 0x08;
pub const MSG_TRUNC: u32 = 0x20;
pub const MSG_DONTWAIT: u32 = 0x40;
pub const MSG_NOSIGNAL: u32 = 0x4000;
pub const MSG_WAITFORONE: u32 = 0x10000;
pub const MSG_CMSG_CLOEXEC: u32 = 0x4000_0000;

// flock(2) operations
pub const LOCK_SH: i32 = 1;
pub const LOCK_EX: i32 = 2;
pub const LOCK_NB: i32 = 4;
pub const LOCK_UN: i32 = 8;

// Timer flags & constants
pub const TIMER_ABSTIME: u32 = 1;
pub const ITIMER_REAL: i32 = 0;
pub const ITIMER_VIRTUAL: i32 = 1;
pub const ITIMER_PROF: i32 = 2;
pub const SIGEV_SIGNAL: i32 = 0;
pub const SIGEV_NONE: i32 = 1;
pub const SIGEV_THREAD: i32 = 2;
pub const SIGEV_THREAD_ID: i32 = 4;

// renameat2 flags
pub const RENAME_NOREPLACE: u32 = 1 << 0;
pub const RENAME_EXCHANGE: u32 = 1 << 1;

// close_range flags
pub const CLOSE_RANGE_UNSHARE: u32 = 1 << 1;
pub const CLOSE_RANGE_CLOEXEC: u32 = 1 << 2;

// STATX masks
pub const STATX_BASIC_STATS: u32 = 0x0000_07ff;

// =============================================================================
// Exact Linux 64-bit `struct stat` (arch-specific!) and `struct statx`
// =============================================================================

/// Linux `struct stat` for `x86_64` (144 bytes — `st_nlink` precedes `st_mode`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StatX86_64 {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_nlink: u64,
    pub st_mode: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub __pad0: u32,
    pub st_rdev: u64,
    pub st_size: i64,
    pub st_blksize: i64,
    pub st_blocks: i64,
    pub st_atime: i64,
    pub st_atime_nsec: u64,
    pub st_mtime: i64,
    pub st_mtime_nsec: u64,
    pub st_ctime: i64,
    pub st_ctime_nsec: u64,
    pub __unused: [i64; 3],
}

const _: () = assert!(size_of::<StatX86_64>() == 144);
unsafe impl Pod for StatX86_64 {}

impl StatX86_64 {
    pub fn from_kstat(ks: &KStat) -> Self {
        Self {
            st_dev: ks.st_dev,
            st_ino: ks.st_ino,
            st_nlink: ks.st_nlink as u64,
            st_mode: ks.st_mode,
            st_uid: ks.st_uid,
            st_gid: ks.st_gid,
            __pad0: 0,
            st_rdev: ks.st_rdev,
            st_size: ks.st_size,
            st_blksize: if ks.st_blksize > 0 { ks.st_blksize } else { 4096 },
            st_blocks: ks.st_blocks,
            st_atime: ks.st_atime.tv_sec,
            st_atime_nsec: ks.st_atime.tv_nsec.max(0) as u64,
            st_mtime: ks.st_mtime.tv_sec,
            st_mtime_nsec: ks.st_mtime.tv_nsec.max(0) as u64,
            st_ctime: ks.st_ctime.tv_sec,
            st_ctime_nsec: ks.st_ctime.tv_nsec.max(0) as u64,
            __unused: [0; 3],
        }
    }
}

/// Linux `struct stat` for `asm-generic` 64-bit (`aarch64`, `riscv64`, `loongarch64`, 128 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StatGeneric64 {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_mode: u32,
    pub st_nlink: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub st_rdev: u64,
    pub __pad1: u64,
    pub st_size: i64,
    pub st_blksize: i32,
    pub __pad2: i32,
    pub st_blocks: i64,
    pub st_atime: i64,
    pub st_atime_nsec: u64,
    pub st_mtime: i64,
    pub st_mtime_nsec: u64,
    pub st_ctime: i64,
    pub st_ctime_nsec: u64,
    pub __unused4: u32,
    pub __unused5: u32,
}

const _: () = assert!(size_of::<StatGeneric64>() == 128);
unsafe impl Pod for StatGeneric64 {}

impl StatGeneric64 {
    pub fn from_kstat(ks: &KStat) -> Self {
        Self {
            st_dev: ks.st_dev,
            st_ino: ks.st_ino,
            st_mode: ks.st_mode,
            st_nlink: ks.st_nlink,
            st_uid: ks.st_uid,
            st_gid: ks.st_gid,
            st_rdev: ks.st_rdev,
            __pad1: 0,
            st_size: ks.st_size,
            st_blksize: if ks.st_blksize > 0 { ks.st_blksize as i32 } else { 4096 },
            __pad2: 0,
            st_blocks: ks.st_blocks,
            st_atime: ks.st_atime.tv_sec,
            st_atime_nsec: ks.st_atime.tv_nsec.max(0) as u64,
            st_mtime: ks.st_mtime.tv_sec,
            st_mtime_nsec: ks.st_mtime.tv_nsec.max(0) as u64,
            st_ctime: ks.st_ctime.tv_sec,
            st_ctime_nsec: ks.st_ctime.tv_nsec.max(0) as u64,
            __unused4: 0,
            __unused5: 0,
        }
    }
}

/// Linux `struct statx_timestamp` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StatxTimestamp {
    pub tv_sec: i64,
    pub tv_nsec: u32,
    pub __reserved: i32,
}

const _: () = assert!(size_of::<StatxTimestamp>() == 16);
unsafe impl Pod for StatxTimestamp {}

/// Linux `struct statx` (256 bytes, identical across all 64-bit architectures).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Statx {
    pub stx_mask: u32,
    pub stx_blksize: u32,
    pub stx_attributes: u64,
    pub stx_nlink: u32,
    pub stx_uid: u32,
    pub stx_gid: u32,
    pub stx_mode: u16,
    pub __spare0: u16,
    pub stx_ino: u64,
    pub stx_size: u64,
    pub stx_blocks: u64,
    pub stx_attributes_mask: u64,
    pub stx_atime: StatxTimestamp,
    pub stx_btime: StatxTimestamp,
    pub stx_ctime: StatxTimestamp,
    pub stx_mtime: StatxTimestamp,
    pub stx_rdev_major: u32,
    pub stx_rdev_minor: u32,
    pub stx_dev_major: u32,
    pub stx_dev_minor: u32,
    pub stx_mnt_id: u64,
    pub stx_dio_mem_align: u32,
    pub stx_dio_offset_align: u32,
    pub __spare3: [u64; 12],
}

const _: () = assert!(size_of::<Statx>() == 256);
unsafe impl Pod for Statx {}

impl Statx {
    pub fn from_kstat(ks: &KStat) -> Self {
        Self {
            stx_mask: STATX_BASIC_STATS,
            stx_blksize: if ks.st_blksize > 0 { ks.st_blksize as u32 } else { 4096 },
            stx_attributes: 0,
            stx_nlink: ks.st_nlink,
            stx_uid: ks.st_uid,
            stx_gid: ks.st_gid,
            stx_mode: ks.st_mode as u16,
            __spare0: 0,
            stx_ino: ks.st_ino,
            stx_size: ks.st_size.max(0) as u64,
            stx_blocks: ks.st_blocks.max(0) as u64,
            stx_attributes_mask: 0,
            stx_atime: StatxTimestamp {
                tv_sec: ks.st_atime.tv_sec,
                tv_nsec: ks.st_atime.tv_nsec.max(0) as u32,
                __reserved: 0,
            },
            stx_btime: StatxTimestamp {
                tv_sec: ks.st_ctime.tv_sec,
                tv_nsec: ks.st_ctime.tv_nsec.max(0) as u32,
                __reserved: 0,
            },
            stx_ctime: StatxTimestamp {
                tv_sec: ks.st_ctime.tv_sec,
                tv_nsec: ks.st_ctime.tv_nsec.max(0) as u32,
                __reserved: 0,
            },
            stx_mtime: StatxTimestamp {
                tv_sec: ks.st_mtime.tv_sec,
                tv_nsec: ks.st_mtime.tv_nsec.max(0) as u32,
                __reserved: 0,
            },
            stx_rdev_major: r20_core::vfs_iface::dev_major(ks.st_rdev),
            stx_rdev_minor: r20_core::vfs_iface::dev_minor(ks.st_rdev),
            stx_dev_major: r20_core::vfs_iface::dev_major(ks.st_dev),
            stx_dev_minor: r20_core::vfs_iface::dev_minor(ks.st_dev),
            stx_mnt_id: 1,
            stx_dio_mem_align: 0,
            stx_dio_offset_align: 0,
            __spare3: [0; 12],
        }
    }
}

// =============================================================================
// Epoll, Poll, IoVec, OpenHow, StatFs, ITimerSpec
// =============================================================================

/// Linux `struct epoll_event` on `x86_64` (12 bytes, packed!).
#[repr(C, packed)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct EpollEventX86_64 {
    pub events: u32,
    pub data: u64,
}

const _: () = assert!(size_of::<EpollEventX86_64>() == 12);
unsafe impl Pod for EpollEventX86_64 {}

/// Linux `struct epoll_event` on `aarch64`, `riscv64`, `loongarch64` (16 bytes, aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct EpollEventGeneric {
    pub events: u32,
    pub _pad: u32,
    pub data: u64,
}

const _: () = assert!(size_of::<EpollEventGeneric>() == 16);
unsafe impl Pod for EpollEventGeneric {}

/// Architecture-neutral epoll event decoded from/encoded to user memory.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct EpollEvent {
    pub events: u32,
    pub data: u64,
}

impl EpollEvent {
    #[inline]
    pub const fn wire_size(arch: ArchKind) -> usize {
        match arch {
            ArchKind::X86_64 => size_of::<EpollEventX86_64>(),
            _ => size_of::<EpollEventGeneric>(),
        }
    }
}

/// Linux `struct pollfd` (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

const _: () = assert!(size_of::<PollFd>() == 8);
unsafe impl Pod for PollFd {}

/// Linux `struct iovec` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoVec {
    pub iov_base: u64,
    pub iov_len: u64,
}

const _: () = assert!(size_of::<IoVec>() == 16);
unsafe impl Pod for IoVec {}

/// Linux `struct open_how` for `openat2` (24 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct OpenHow {
    pub flags: u64,
    pub mode: u64,
    pub resolve: u64,
}

const _: () = assert!(size_of::<OpenHow>() == 24);
unsafe impl Pod for OpenHow {}

/// Linux 64-bit `struct statfs` (120 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct StatFs {
    pub f_type: i64,
    pub f_bsize: i64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_fsid: [i32; 2],
    pub f_namelen: i64,
    pub f_frsize: i64,
    pub f_flags: i64,
    pub f_spare: [i64; 4],
}

const _: () = assert!(size_of::<StatFs>() == 120);
unsafe impl Pod for StatFs {}

/// Linux `struct itimerspec` (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ITimerSpec {
    pub it_interval: r20_core::time::Timespec,
    pub it_value: r20_core::time::Timespec,
}

const _: () = assert!(size_of::<ITimerSpec>() == 32);
unsafe impl Pod for ITimerSpec {}

/// Linux `struct itimerval` (32 bytes, for `getitimer`/`setitimer`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ITimerVal {
    pub it_interval: r20_core::time::Timeval,
    pub it_value: r20_core::time::Timeval,
}

const _: () = assert!(size_of::<ITimerVal>() == 32);
unsafe impl Pod for ITimerVal {}

/// Linux 64-bit `struct sigevent` (64 bytes, for `timer_create`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SigEvent {
    pub sigev_value: u64,
    pub sigev_signo: i32,
    pub sigev_notify: i32,
    pub sigev_notify_thread_id: i32,
    pub _pad: [u32; 11],
}

impl Default for SigEvent {
    fn default() -> Self {
        pod_zeroed()
    }
}

const _: () = assert!(size_of::<SigEvent>() == 64);
unsafe impl Pod for SigEvent {}

// =============================================================================
// Process / Signal / System Structs
// =============================================================================

/// Linux `struct clone_args` (88 bytes, extensible via `size` parameter).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Clone3Args {
    pub flags: u64,
    pub pidfd: u64,
    pub child_tid: u64,
    pub parent_tid: u64,
    pub exit_signal: u64,
    pub stack: u64,
    pub stack_size: u64,
    pub tls: u64,
    pub set_tid: u64,
    pub set_tid_size: u64,
    pub cgroup: u64,
}

const _: () = assert!(size_of::<Clone3Args>() == 88);
pub const CLONE_ARGS_SIZE_VER0: usize = 64;
unsafe impl Pod for Clone3Args {}

/// Linux `struct rlimit` / `struct rlimit64` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RLimit {
    pub rlim_cur: u64,
    pub rlim_max: u64,
}

const _: () = assert!(size_of::<RLimit>() == 16);
unsafe impl Pod for RLimit {}

/// Linux `struct rusage` (144 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RUsage {
    pub ru_utime: r20_core::time::Timeval,
    pub ru_stime: r20_core::time::Timeval,
    pub ru_maxrss: i64,
    pub ru_ixrss: i64,
    pub ru_idrss: i64,
    pub ru_isrss: i64,
    pub ru_minflt: i64,
    pub ru_majflt: i64,
    pub ru_nswap: i64,
    pub ru_inblock: i64,
    pub ru_oublock: i64,
    pub ru_msgsnd: i64,
    pub ru_msgrcv: i64,
    pub ru_nsignals: i64,
    pub ru_nvcsw: i64,
    pub ru_nivcsw: i64,
}

const _: () = assert!(size_of::<RUsage>() == 144);
unsafe impl Pod for RUsage {}

/// Linux `struct sigaltstack` (`stack_t`, 24 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SigAltStack {
    pub ss_sp: u64,
    pub ss_flags: i32,
    pub _pad: i32,
    pub ss_size: u64,
}

const _: () = assert!(size_of::<SigAltStack>() == 24);
unsafe impl Pod for SigAltStack {}

/// Linux kernel `struct sigaction` on `x86_64` and `aarch64` (32 bytes, includes `sa_restorer`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct KSigActionRestorer {
    pub sa_handler: u64,
    pub sa_flags: u64,
    pub sa_restorer: u64,
    pub sa_mask: u64,
}

const _: () = assert!(size_of::<KSigActionRestorer>() == 32);
unsafe impl Pod for KSigActionRestorer {}

/// Linux kernel `struct sigaction` on `riscv64` and `loongarch64` (24 bytes, no `sa_restorer`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct KSigActionGeneric {
    pub sa_handler: u64,
    pub sa_flags: u64,
    pub sa_mask: u64,
}

const _: () = assert!(size_of::<KSigActionGeneric>() == 24);
unsafe impl Pod for KSigActionGeneric {}

/// Linux `struct siginfo` (128 bytes, for `waitid` / `rt_sigtimedwait`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub _pad0: i32,
    pub si_pid: i32,
    pub si_uid: u32,
    pub si_status: i32,
    pub _pad1: i32,
    pub _rest: [u64; 12],
}

const _: () = assert!(size_of::<SigInfo>() == 128);
unsafe impl Pod for SigInfo {}

impl Default for SigInfo {
    fn default() -> Self {
        pod_zeroed()
    }
}

/// Linux `struct utsname` (390 bytes = 6 x 65 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct UtsName {
    pub sysname: [u8; 65],
    pub nodename: [u8; 65],
    pub release: [u8; 65],
    pub version: [u8; 65],
    pub machine: [u8; 65],
    pub domainname: [u8; 65],
}

const _: () = assert!(size_of::<UtsName>() == 390);
unsafe impl Pod for UtsName {}

impl UtsName {
    pub fn for_arch(arch: ArchKind) -> Self {
        let mut u: Self = pod_zeroed();
        copy_cstr(&mut u.sysname, "Linux");
        copy_cstr(&mut u.nodename, "r20");
        copy_cstr(&mut u.release, "6.12.0-r20");
        copy_cstr(&mut u.version, "#1 SMP PREEMPT R20 Pure-Rust OS");
        copy_cstr(&mut u.machine, arch.as_str());
        copy_cstr(&mut u.domainname, "(none)");
        u
    }
}

fn copy_cstr(dst: &mut [u8; 65], src: &str) {
    let bytes = src.as_bytes();
    let n = bytes.len().min(64);
    dst[..n].copy_from_slice(&bytes[..n]);
    dst[n] = 0;
}

/// Linux 64-bit `struct sysinfo` (112 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SysInfo {
    pub uptime: i64,
    pub loads: [u64; 3],
    pub totalram: u64,
    pub freeram: u64,
    pub sharedram: u64,
    pub bufferram: u64,
    pub totalswap: u64,
    pub freeswap: u64,
    pub procs: u16,
    pub pad: u16,
    pub _pad2: u32,
    pub totalhigh: u64,
    pub freehigh: u64,
    pub mem_unit: u32,
    pub _pad3: u32,
}

const _: () = assert!(size_of::<SysInfo>() == 112);
unsafe impl Pod for SysInfo {}

/// Linux `struct sched_param` (4 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SchedParam {
    pub sched_priority: i32,
}

const _: () = assert!(size_of::<SchedParam>() == 4);
unsafe impl Pod for SchedParam {}

/// Linux `struct tms` (32 bytes, for `times`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Tms {
    pub tms_utime: i64,
    pub tms_stime: i64,
    pub tms_cutime: i64,
    pub tms_cstime: i64,
}

const _: () = assert!(size_of::<Tms>() == 32);
unsafe impl Pod for Tms {}

// =============================================================================
// Network Socket Structs (`sockaddr_*`, `msghdr`, `cmsghdr`)
// =============================================================================

/// Linux `struct sockaddr_in` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SockAddrIn {
    pub sin_family: u16,
    pub sin_port: u16,
    pub sin_addr: [u8; 4],
    pub sin_zero: [u8; 8],
}

const _: () = assert!(size_of::<SockAddrIn>() == 16);
unsafe impl Pod for SockAddrIn {}

/// Linux `struct sockaddr_in6` (28 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SockAddrIn6 {
    pub sin6_family: u16,
    pub sin6_port: u16,
    pub sin6_flowinfo: u32,
    pub sin6_addr: [u8; 16],
    pub sin6_scope_id: u32,
}

const _: () = assert!(size_of::<SockAddrIn6>() == 28);
unsafe impl Pod for SockAddrIn6 {}

/// Linux `struct sockaddr_un` (110 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SockAddrUn {
    pub sun_family: u16,
    pub sun_path: [u8; 108],
}

const _: () = assert!(size_of::<SockAddrUn>() == 110);
unsafe impl Pod for SockAddrUn {}

impl Default for SockAddrUn {
    fn default() -> Self {
        pod_zeroed()
    }
}

/// Linux `struct sockaddr_nl` (12 bytes) for `AF_NETLINK`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SockAddrNl {
    pub nl_family: u16,
    pub nl_pad: u16,
    pub nl_pid: u32,
    pub nl_groups: u32,
}

const _: () = assert!(size_of::<SockAddrNl>() == 12);
unsafe impl Pod for SockAddrNl {}

/// Linux `struct ucred` (12 bytes) for `SO_PEERCRED` / `SCM_CREDENTIALS`.
pub use r20_core::net_iface::UCred;

const _: () = assert!(size_of::<UCred>() == 12);
unsafe impl Pod for UCred {}

/// Linux 64-bit `struct flock` (32 bytes) for POSIX `fcntl(F_GETLK/SETLK/SETLKW)` & `F_OFD_*`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LinuxFlock {
    pub l_type: i16,
    pub l_whence: i16,
    pub _pad0: i32,
    pub l_start: i64,
    pub l_len: i64,
    pub l_pid: i32,
    pub _pad1: i32,
}

const _: () = assert!(size_of::<LinuxFlock>() == 32);
unsafe impl Pod for LinuxFlock {}

/// Linux `struct __user_cap_header_struct` (8 bytes) for `capget`/`capset`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CapUserHeader {
    pub version: u32,
    pub pid: i32,
}

const _: () = assert!(size_of::<CapUserHeader>() == 8);
unsafe impl Pod for CapUserHeader {}

/// Linux `struct __user_cap_data_struct` (12 bytes) for `capget`/`capset`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CapUserData {
    pub effective: u32,
    pub permitted: u32,
    pub inheritable: u32,
}

impl CapUserData {
    pub const FULL_ROOT: Self = Self {
        effective: 0xFFFF_FFFF,
        permitted: 0xFFFF_FFFF,
        inheritable: 0xFFFF_FFFF,
    };
}

const _: () = assert!(size_of::<CapUserData>() == 12);
unsafe impl Pod for CapUserData {}

/// Linux `struct utimbuf` (16 bytes) for legacy `utime(2)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct UtimBuf {
    pub actime: i64,
    pub modtime: i64,
}

const _: () = assert!(size_of::<UtimBuf>() == 16);
unsafe impl Pod for UtimBuf {}

/// Linux 64-bit `struct ifreq` (40 bytes) for `SIOCGIF*` socket ioctls.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct IfReq {
    pub ifr_name: [u8; 16],
    pub ifr_ifru: [u8; 24],
}

impl Default for IfReq {
    fn default() -> Self {
        Self {
            ifr_name: [0; 16],
            ifr_ifru: [0; 24],
        }
    }
}

const _: () = assert!(size_of::<IfReq>() == 40);
unsafe impl Pod for IfReq {}

/// Linux 64-bit `struct ifconf` (16 bytes) for `SIOCGIFCONF`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IfConf {
    pub ifc_len: i32,
    pub _pad: u32,
    pub ifc_buf: u64,
}

const _: () = assert!(size_of::<IfConf>() == 16);
unsafe impl Pod for IfConf {}

/// Linux 64-bit `struct msghdr` (56 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct MsgHdr {
    pub msg_name: u64,
    pub msg_namelen: u32,
    pub _pad0: u32,
    pub msg_iov: u64,
    pub msg_iovlen: u64,
    pub msg_control: u64,
    pub msg_controllen: u64,
    pub msg_flags: u32,
    pub _pad1: u32,
}

const _: () = assert!(size_of::<MsgHdr>() == 56);
unsafe impl Pod for MsgHdr {}

/// Linux 64-bit `struct cmsghdr` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CmsgHdr {
    pub cmsg_len: u64,
    pub cmsg_level: i32,
    pub cmsg_type: i32,
}

const _: () = assert!(size_of::<CmsgHdr>() == 16);
unsafe impl Pod for CmsgHdr {}

/// Align ancillary control message length to 8-byte boundary (`CMSG_ALIGN`).
#[inline]
pub const fn cmsg_align(len: usize) -> usize {
    (len + 7) & !7
}

/// Linux `struct mmsghdr` (64 bytes, for `sendmmsg`/`recvmmsg`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct MMsgHdr {
    pub msg_hdr: MsgHdr,
    pub msg_len: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<MMsgHdr>() == 64);
unsafe impl Pod for MMsgHdr {}

/// Linux `struct sigset_arg` for `pselect6` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct PselectSigArg {
    pub sigmask_ptr: u64,
    pub sigsetsize: u64,
}

const _: () = assert!(size_of::<PselectSigArg>() == 16);
unsafe impl Pod for PselectSigArg {}

/// Architecture-aware user address space layout constants.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct UserLayout {
    pub addr_limit: u64,
    pub stack_top: u64,
    pub stack_size: usize,
    pub vdso_base: u64,
    pub pie_base: u64,
    pub interp_base: u64,
}

// AArch64-specific O_* flag bits (arch/arm64/include/uapi/asm/fcntl.h).
const ARM64_O_DIRECTORY: u32 = 0o0040000;
const ARM64_O_NOFOLLOW: u32 = 0o0100000;
const ARM64_O_DIRECT: u32 = 0o0200000;
const ARM64_O_LARGEFILE: u32 = 0o0400000;

const GEN_O_DIRECT: u32 = 0o0040000;
const GEN_O_LARGEFILE: u32 = 0o0100000;
const GEN_O_DIRECTORY: u32 = 0o0200000;
const GEN_O_NOFOLLOW: u32 = 0o0400000;
const SHIFTED_O_MASK: u32 = GEN_O_DIRECT | GEN_O_LARGEFILE | GEN_O_DIRECTORY | GEN_O_NOFOLLOW;

/// Translate architecture-specific userspace `O_*` open flags into canonical
/// [`r20_core::vfs_iface::OpenFlags`] (asm-generic / x86_64 bit positions).
#[inline]
pub const fn open_flags_from_user(arch: ArchKind, raw: u32) -> r20_core::vfs_iface::OpenFlags {
    match arch {
        ArchKind::Aarch64 => {
            let mut out = raw & !SHIFTED_O_MASK;
            if (raw & ARM64_O_DIRECTORY) != 0 {
                out |= GEN_O_DIRECTORY;
            }
            if (raw & ARM64_O_NOFOLLOW) != 0 {
                out |= GEN_O_NOFOLLOW;
            }
            if (raw & ARM64_O_DIRECT) != 0 {
                out |= GEN_O_DIRECT;
            }
            if (raw & ARM64_O_LARGEFILE) != 0 {
                out |= GEN_O_LARGEFILE;
            }
            r20_core::vfs_iface::OpenFlags(out)
        }
        _ => r20_core::vfs_iface::OpenFlags(raw),
    }
}

/// Translate canonical [`r20_core::vfs_iface::OpenFlags`] back into architecture-specific
/// userspace `O_*` bits (e.g. for `fcntl(F_GETFL)`).
#[inline]
pub const fn open_flags_to_user(arch: ArchKind, flags: r20_core::vfs_iface::OpenFlags) -> u32 {
    let raw = flags.bits();
    match arch {
        ArchKind::Aarch64 => {
            let mut out = raw & !SHIFTED_O_MASK;
            if (raw & GEN_O_DIRECTORY) != 0 {
                out |= ARM64_O_DIRECTORY;
            }
            if (raw & GEN_O_NOFOLLOW) != 0 {
                out |= ARM64_O_NOFOLLOW;
            }
            if (raw & GEN_O_DIRECT) != 0 {
                out |= ARM64_O_DIRECT;
            }
            if (raw & GEN_O_LARGEFILE) != 0 {
                out |= ARM64_O_LARGEFILE;
            }
            out
        }
        _ => raw,
    }
}

impl UserLayout {
    /// Return a safe user virtual memory layout compatible with ALL 4 R20 architectures
    /// (keeps `pie_base`, `interp_base`, `stack_top`, and `vdso_base` strictly below
    /// `0x0000_003F_0000_0000` and clear of `DEFAULT_MMAP_BASE = 0x20_0000_0000` so Sv39 and
    /// `r20-mm` accept every fixed ELF/stack mapping uniformly).
    pub const fn for_arch(arch: ArchKind) -> Self {
        let addr_limit = match arch {
            ArchKind::X86_64 | ArchKind::Aarch64 => 0x0000_7FFF_FFFF_F000,
            ArchKind::Riscv64 | ArchKind::Loongarch64 => 0x0000_003F_FFFF_F000,
        };
        Self {
            addr_limit,
            stack_top: 0x0000_003E_E000_0000,
            stack_size: 8 * 1024 * 1024,
            vdso_base: 0x0000_003E_F000_0000,
            pie_base: 0x0000_0010_0000_0000,
            interp_base: 0x0000_0030_0000_0000,
        }
    }
}
