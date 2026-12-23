//! Virtual File System (VFS) types, metadata structures, and file/inode/VFS traits.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use crate::errno::{Errno, SysResult};
use crate::mm_iface::FrameRef;
use crate::sync::{PollEvents, WaitQueue};
use crate::time::{ClockId, Timespec};

pub type InodeId = u64;

/// Encode Linux `dev_t` (`st_rdev`) from `(major, minor)` matching Linux `new_encode_dev` / glibc `makedev`.
#[inline]
pub const fn makedev(major: u32, minor: u32) -> u64 {
    (((major & 0xfff) as u64) << 8)
        | ((minor & 0xff) as u64)
        | (((minor & !0xff) as u64) << 12)
        | (((major & !0xfff) as u64) << 32)
}

/// Extract Linux major device number from `dev_t`.
#[inline]
pub const fn dev_major(dev: u64) -> u32 {
    (((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff)) as u32
}

/// Extract Linux minor device number from `dev_t`.
#[inline]
pub const fn dev_minor(dev: u64) -> u32 {
    ((dev & 0xff) | ((dev >> 12) & !0xff)) as u32
}

/// POSIX file mode (file type + permission bits).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct FileMode(pub u32);

impl FileMode {
    pub const S_IFMT: u32 = 0o170000;
    pub const S_IFSOCK: u32 = 0o140000;
    pub const S_IFLNK: u32 = 0o120000;
    pub const S_IFREG: u32 = 0o100000;
    pub const S_IFBLK: u32 = 0o060000;
    pub const S_IFDIR: u32 = 0o040000;
    pub const S_IFCHR: u32 = 0o020000;
    pub const S_IFIFO: u32 = 0o010000;

    pub const S_ISUID: u32 = 0o4000;
    pub const S_ISGID: u32 = 0o2000;
    pub const S_ISVTX: u32 = 0o1000;

    #[inline]
    pub const fn new(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn reg(perm: u32) -> Self {
        Self(Self::S_IFREG | (perm & 0o7777))
    }

    #[inline]
    pub const fn dir(perm: u32) -> Self {
        Self(Self::S_IFDIR | (perm & 0o7777))
    }

    #[inline]
    pub const fn symlink() -> Self {
        Self(Self::S_IFLNK | 0o777)
    }

    #[inline]
    pub const fn chr(perm: u32) -> Self {
        Self(Self::S_IFCHR | (perm & 0o7777))
    }

    #[inline]
    pub const fn blk(perm: u32) -> Self {
        Self(Self::S_IFBLK | (perm & 0o7777))
    }

    #[inline]
    pub const fn fifo(perm: u32) -> Self {
        Self(Self::S_IFIFO | (perm & 0o7777))
    }

    #[inline]
    pub const fn sock(perm: u32) -> Self {
        Self(Self::S_IFSOCK | (perm & 0o7777))
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn file_type(self) -> u32 {
        self.0 & Self::S_IFMT
    }

    #[inline]
    pub const fn permissions(self) -> u32 {
        self.0 & 0o7777
    }

    #[inline]
    pub const fn is_reg(self) -> bool {
        self.file_type() == Self::S_IFREG
    }

    #[inline]
    pub const fn is_dir(self) -> bool {
        self.file_type() == Self::S_IFDIR
    }

    #[inline]
    pub const fn is_symlink(self) -> bool {
        self.file_type() == Self::S_IFLNK
    }

    #[inline]
    pub const fn is_chr(self) -> bool {
        self.file_type() == Self::S_IFCHR
    }

    #[inline]
    pub const fn is_blk(self) -> bool {
        self.file_type() == Self::S_IFBLK
    }

    #[inline]
    pub const fn is_fifo(self) -> bool {
        self.file_type() == Self::S_IFIFO
    }

    #[inline]
    pub const fn is_sock(self) -> bool {
        self.file_type() == Self::S_IFSOCK
    }

    /// Convert file type bits into Linux `d_type` (`DT_*`).
    #[inline]
    pub const fn to_d_type(self) -> u8 {
        match self.file_type() {
            Self::S_IFIFO => DT_FIFO,
            Self::S_IFCHR => DT_CHR,
            Self::S_IFDIR => DT_DIR,
            Self::S_IFBLK => DT_BLK,
            Self::S_IFREG => DT_REG,
            Self::S_IFLNK => DT_LNK,
            Self::S_IFSOCK => DT_SOCK,
            _ => DT_UNKNOWN,
        }
    }
}

/// Linux `open` / `openat` flags (`O_*`, generic ABI).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct OpenFlags(pub u32);

impl OpenFlags {
    pub const O_RDONLY: Self = Self(0);
    pub const O_WRONLY: Self = Self(1);
    pub const O_RDWR: Self = Self(2);
    pub const O_ACCMODE: u32 = 3;
    pub const O_CREAT: Self = Self(0o100);
    pub const O_EXCL: Self = Self(0o200);
    pub const O_NOCTTY: Self = Self(0o400);
    pub const O_TRUNC: Self = Self(0o1000);
    pub const O_APPEND: Self = Self(0o2000);
    pub const O_NONBLOCK: Self = Self(0o4000);
    pub const O_DSYNC: Self = Self(0o10000);
    pub const O_SYNC: Self = Self(0o4010000);
    pub const O_DIRECT: Self = Self(0o40000);
    pub const O_DIRECTORY: Self = Self(0o200000);
    pub const O_NOFOLLOW: Self = Self(0o400000);
    pub const O_CLOEXEC: Self = Self(0o2000000);
    pub const O_PATH: Self = Self(0o10000000);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn access_mode(self) -> u32 {
        self.0 & Self::O_ACCMODE
    }

    #[inline]
    pub const fn is_readable(self) -> bool {
        let m = self.access_mode();
        m == Self::O_RDONLY.0 || m == Self::O_RDWR.0
    }

    #[inline]
    pub const fn is_writable(self) -> bool {
        let m = self.access_mode();
        m == Self::O_WRONLY.0 || m == Self::O_RDWR.0
    }

    #[inline]
    pub const fn is_nonblock(self) -> bool {
        self.contains(Self::O_NONBLOCK)
    }

    #[inline]
    pub const fn is_append(self) -> bool {
        self.contains(Self::O_APPEND)
    }

    #[inline]
    pub const fn is_cloexec(self) -> bool {
        self.contains(Self::O_CLOEXEC)
    }
}

impl BitOr for OpenFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for OpenFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for OpenFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for OpenFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// File seek origin (`SEEK_SET`, `SEEK_CUR`, `SEEK_END`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SeekFrom {
    Start(u64),
    Current(i64),
    End(i64),
}

/// Architecture-neutral kernel file metadata (translated by `r20-abi` into target `struct stat` / `statx`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct KStat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_mode: u32,
    pub st_nlink: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub st_rdev: u64,
    pub st_size: i64,
    pub st_blksize: i64,
    pub st_blocks: i64,
    pub st_atime: Timespec,
    pub st_mtime: Timespec,
    pub st_ctime: Timespec,
}

/// Architecture-neutral filesystem statistics (`statfs` / `fstatfs`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct KStatFs {
    pub f_type: u64,
    pub f_bsize: u64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_namelen: u64,
    pub f_frsize: u64,
    pub f_flags: u64,
}

/// Directory entry type constants (`DT_*`).
pub const DT_UNKNOWN: u8 = 0;
pub const DT_FIFO: u8 = 1;
pub const DT_CHR: u8 = 2;
pub const DT_DIR: u8 = 4;
pub const DT_BLK: u8 = 6;
pub const DT_REG: u8 = 8;
pub const DT_LNK: u8 = 10;
pub const DT_SOCK: u8 = 12;

/// Directory entry returned by `readdir`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dirent {
    pub ino: InodeId,
    pub file_type: u8,
    pub name: String,
}

/// Hardware polling hints returned by [`FileOps::hw_poll_flags`] so `epoll_wait` / `poll`
/// only drive network or input/serial polling when at least one watched FD actually needs it.
pub const POLL_HW_NET: u8 = 1 << 0;
pub const POLL_HW_DRIVER: u8 = 1 << 1;

/// Open file description operations trait (files, pipes, sockets, eventfd, timerfd, epoll, devices).
pub trait FileOps: Send + Sync {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize>;
    fn write(&self, buf: &[u8]) -> SysResult<usize>;
    fn pread(&self, _offset: u64, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::ESPIPE)
    }
    fn pwrite(&self, _offset: u64, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::ESPIPE)
    }
    fn ioctl(&self, _cmd: usize, _arg: usize) -> SysResult<usize> {
        Err(Errno::ENOTTY)
    }
    fn poll(&self, _events: PollEvents) -> PollEvents {
        PollEvents::POLLIN | PollEvents::POLLOUT
    }
    /// Monotonic input/readiness generation counter bumped whenever new data, queued
    /// connections, or events arrive (used by `EPOLLET` so rapid drain+refill cycles
    /// never lose an edge).
    fn poll_event_gen(&self) -> u64 {
        0
    }
    /// Subscribe `wq` to receive targeted readiness wakeups from this file description.
    /// Returns `true` if this object natively pushes wakeups to `wq` (avoiding global
    /// `IO_EVENT_WAITQ` thundering-herd wakeups).
    fn subscribe_poll(&self, _wq: &Arc<WaitQueue>) -> bool {
        false
    }
    /// Bitmask of hardware poll engines (`POLL_HW_NET` / `POLL_HW_DRIVER`) that can advance
    /// readiness on this file description. Pure local IPC objects return `0`.
    fn hw_poll_flags(&self) -> u8 {
        0
    }
    /// Optional absolute monotonic deadline (ns) of the next internal timer expiration
    /// (e.g. `timerfd`), letting `epoll_wait`/`poll` sleep until the exact expiry.
    fn next_poll_deadline_ns(&self) -> Option<u64> {
        None
    }
    /// Return a refcounted physical frame backing file page `page_offset` for `mmap`.
    fn mmap_frame(&self, _page_offset: u64) -> SysResult<FrameRef> {
        Err(Errno::ENODEV)
    }
    /// Non-blocking batch lookup of consecutive already-cached file frames starting at
    /// `start_page` (for page-fault fault-around). Stops at the first cache miss and returns
    /// the number of consecutive entries filled in `out[0..count]`.
    fn try_cached_mmap_frames(&self, _start_page: u64, _out: &mut [Option<FrameRef>]) -> usize {
        0
    }
    fn seek(&self, _pos: SeekFrom) -> SysResult<u64> {
        Err(Errno::ESPIPE)
    }
    fn stat(&self) -> SysResult<KStat>;
    fn sync(&self) -> SysResult<()> {
        Ok(())
    }
    fn truncate(&self, _len: u64) -> SysResult<()> {
        Err(Errno::EINVAL)
    }
    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        Err(Errno::ENOTDIR)
    }
    /// Read symlink target from an `O_PATH | O_NOFOLLOW` symlink file description (`readlinkat(fd, "")`).
    fn readlink(&self) -> SysResult<String> {
        Err(Errno::EINVAL)
    }
    fn flags(&self) -> OpenFlags {
        OpenFlags::O_RDWR
    }
    fn set_flags(&self, _flags: OpenFlags) -> SysResult<()> {
        Ok(())
    }
    /// Cross-crate downcast helper returning a [`crate::net_iface::SocketOps`] reference if
    /// this file description is a socket.
    fn as_socket(&self) -> Option<&dyn crate::net_iface::SocketOps> {
        None
    }
    /// Epoll control operation (implemented by epoll file descriptions).
    fn epoll_ctl(
        &self,
        _op: i32,
        _fd: i32,
        _file: Option<Arc<dyn FileOps>>,
        _events: PollEvents,
        _data: u64,
    ) -> SysResult<()> {
        Err(Errno::EINVAL)
    }
    /// Wait on an epoll instance, writing ready `(PollEvents, user_data)` entries into `out`.
    fn epoll_wait(&self, _out: &mut [(PollEvents, u64)], _timeout_ms: i32) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }
    /// Arm or disarm a timerfd, returning `(old_interval_ns, old_value_ns)`.
    fn timerfd_settime(
        &self,
        _flags: i32,
        _interval_ns: u64,
        _value_ns: u64,
    ) -> SysResult<(u64, u64)> {
        Err(Errno::EINVAL)
    }
    /// Query remaining time on a timerfd as `(interval_ns, remaining_ns)`.
    fn timerfd_gettime(&self) -> SysResult<(u64, u64)> {
        Err(Errno::EINVAL)
    }
    /// Add `F_SEAL_*` seals to a memfd file description.
    fn memfd_add_seals(&self, _seals: u32) -> SysResult<()> {
        Err(Errno::EINVAL)
    }
    /// Query active `F_SEAL_*` seals on a memfd file description.
    fn memfd_get_seals(&self) -> SysResult<u32> {
        Err(Errno::EINVAL)
    }
    /// Zero-copy splice up to `len` bytes from `self` into `dst`.
    fn splice_to(&self, _dst: &dyn FileOps, _len: usize) -> SysResult<usize> {
        Err(Errno::ENOSYS)
    }
    /// Zero-copy `tee` up to `len` bytes from `self` into `dst` without consuming from `self`.
    fn tee_to(&self, _dst: &dyn FileOps, _len: usize) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }
    /// Streaming zero-allocation `getdents64` directory entry reader.
    /// Encodes `linux_dirent64` records directly into `out`, updating `*offset` monotonically.
    /// Returns `Err(Errno::ENOSYS)` to fall back to `self.readdir()`.
    fn read_dents(&self, _offset: &mut u64, _out: &mut [u8]) -> SysResult<usize> {
        Err(Errno::ENOSYS)
    }
    fn as_any(&self) -> &dyn Any;
}

/// Filesystem inode operations trait implemented by tmpfs, procfs, devfs, ext4, fat32, etc.
pub trait InodeOps: Send + Sync {
    fn ino(&self) -> InodeId;
    fn lookup(&self, _name: &str) -> SysResult<Arc<dyn InodeOps>> {
        Err(Errno::ENOTDIR)
    }
    fn create(&self, _name: &str, _mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        Err(Errno::ENOTDIR)
    }
    fn mkdir(&self, _name: &str, _mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        Err(Errno::ENOTDIR)
    }
    fn unlink(&self, _name: &str) -> SysResult<()> {
        Err(Errno::ENOTDIR)
    }
    fn rmdir(&self, _name: &str) -> SysResult<()> {
        Err(Errno::ENOTDIR)
    }
    fn rename(
        &self,
        _old_name: &str,
        _new_dir: &Arc<dyn InodeOps>,
        _new_name: &str,
    ) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    fn symlink(&self, _name: &str, _target: &str) -> SysResult<Arc<dyn InodeOps>> {
        Err(Errno::ENOSYS)
    }
    fn readlink(&self) -> SysResult<String> {
        Err(Errno::EINVAL)
    }
    fn link(&self, _name: &str, _target: &Arc<dyn InodeOps>) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>>;
    fn stat(&self) -> SysResult<KStat>;
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Err(Errno::EROFS)
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Err(Errno::EROFS)
    }
    fn truncate(&self, _len: u64) -> SysResult<()> {
        Err(Errno::EINVAL)
    }
    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        Err(Errno::ENOTDIR)
    }
    fn read_page(&self, _page_index: u64, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }
    fn write_page(&self, _page_index: u64, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EROFS)
    }
    /// Update inode access/modification timestamps (`utimensat`).
    fn utimens(&self, _atime: Option<Timespec>, _mtime: Option<Timespec>) -> SysResult<()> {
        Ok(())
    }
    /// Read an extended attribute (`getxattr`/`lgetxattr`/`fgetxattr`).
    fn getxattr(&self, _name: &str, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::ENODATA)
    }
    /// Set an extended attribute (`setxattr`/`lsetxattr`/`fsetxattr`).
    fn setxattr(&self, _name: &str, _val: &[u8], _flags: u32) -> SysResult<()> {
        Err(Errno::EOPNOTSUPP)
    }
    /// List extended attribute names separated by NUL bytes (`listxattr`).
    fn listxattr(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Ok(0)
    }
    /// Remove an extended attribute (`removexattr`).
    fn removexattr(&self, _name: &str) -> SysResult<()> {
        Err(Errno::ENODATA)
    }
}

/// Global Virtual File System service trait implemented by `r20-vfs`.
pub trait VfsOps: Send + Sync {
    fn open(
        &self,
        cwd: &str,
        path: &str,
        flags: OpenFlags,
        mode: FileMode,
    ) -> SysResult<Arc<dyn FileOps>>;
    /// Open `path` and optionally return its canonical resolved path when symlinks were expanded
    /// (`None` when the fast path confirmed the input path was already canonical).
    fn open_with_path(
        &self,
        cwd: &str,
        path: &str,
        flags: OpenFlags,
        mode: FileMode,
    ) -> SysResult<(Arc<dyn FileOps>, Option<String>)> {
        Ok((self.open(cwd, path, flags, mode)?, None))
    }
    fn lookup(&self, cwd: &str, path: &str, follow_symlinks: bool) -> SysResult<Arc<dyn InodeOps>>;
    fn stat(&self, cwd: &str, path: &str, follow_symlinks: bool) -> SysResult<KStat>;
    fn mkdir(&self, cwd: &str, path: &str, mode: FileMode) -> SysResult<()>;
    fn unlink(&self, cwd: &str, path: &str) -> SysResult<()>;
    fn rmdir(&self, cwd: &str, path: &str) -> SysResult<()>;
    fn rename(&self, cwd: &str, old_path: &str, new_path: &str) -> SysResult<()>;
    fn symlink(&self, cwd: &str, target: &str, linkpath: &str) -> SysResult<()>;
    fn readlink(&self, cwd: &str, path: &str) -> SysResult<String>;
    fn link(&self, cwd: &str, old_path: &str, new_path: &str) -> SysResult<()>;
    fn mount(&self, source: &str, target: &str, fstype: &str, flags: u64) -> SysResult<()>;
    fn umount(&self, target: &str, flags: u64) -> SysResult<()>;
    fn create_pipe(&self, flags: OpenFlags) -> SysResult<(Arc<dyn FileOps>, Arc<dyn FileOps>)>;
    fn create_eventfd(&self, initval: u64, flags: u32) -> SysResult<Arc<dyn FileOps>>;
    fn create_timerfd(&self, clockid: ClockId, flags: u32) -> SysResult<Arc<dyn FileOps>>;
    fn create_epoll(&self, flags: u32) -> SysResult<Arc<dyn FileOps>>;
    /// Unpack an SVR4 newc cpio initramfs archive into the root filesystem.
    fn mount_initramfs(&self, cpio_data: &[u8]) -> SysResult<usize>;
    /// Flush all mounted writable filesystems (dirty metadata & data buffers) to storage.
    fn sync_all(&self) -> SysResult<()> {
        Ok(())
    }
    /// Return filesystem statistics for `path` (`statfs`/`fstatfs`).
    fn statfs(&self, _path: &str) -> SysResult<KStatFs> {
        Err(Errno::ENOSYS)
    }
}
