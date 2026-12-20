//! Device filesystem (`devfs`) mounted at `/dev`.
//!
//! Exposes:
//! - `/dev/null`, `/dev/zero`, `/dev/urandom`, `/dev/random`
//! - `/dev/console`, `/dev/tty` (delegating to registered `CharDevice` or HAL serial)
//! - `/dev/ptmx` & `/dev/pts/*` (built-in PTY allocator or driver-provided `CharDevice`)
//! - `/dev/dri/card0` (delegating to registered `dri/card0` `CharDevice` or `GpuDevice`)
//! - `/dev/input/event*` (delegating to registered `input/event*` `CharDevice` or `InputDevice`)
//! - `/dev/vda`, `/dev/vdb`, ... (dynamically bound to registered `BlockDevice`s)
//! - `/dev/shm` (writable `tmpfs`), `/dev/stdin`, `/dev/stdout`, `/dev/stderr`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use r20_core::dev_iface::{BlockDevice, CharDevice, GpuDevice, InputDevice, InputEvent};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{FrameOrder, FrameRef};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, RingBuf, RwSpinLock, SpinLock, WaitQueue};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{
    Dirent, FileMode, FileOps, InodeId, InodeOps, KStat, KStatFs, OpenFlags, SeekFrom, DT_BLK,
    DT_CHR, DT_DIR, DT_LNK,
};

use crate::initramfs::makedev;
use crate::mount::{MountedFsOps, DEVPTS_SUPER_MAGIC, TMPFS_MAGIC};
use crate::tmpfs::Tmpfs;

const DEVFS_DEV_ID: u64 = 5;
const DEVPTS_DEV_ID: u64 = 7;

// Linux PTY & block device ioctls
pub const TIOCGPTN: usize = 0x8004_5430;
pub const TIOCSPTLCK: usize = 0x4004_5431;
pub const BLKSSZGET: usize = 0x0000_1268;
pub const BLKGETSIZE64: usize = 0x8008_1272;

/// Fast non-cryptographic xoshiro256** / SplitMix64 PRNG state for `/dev/urandom`.
static RNG_STATE: SpinLock<u64> = SpinLock::with_rank(0x9E37_79B9_7F4A_7C15, LockRank::Driver);

fn next_random_u64() -> u64 {
    let mut s = RNG_STATE.lock();
    let ticks = KernelServices::hal().map(|h| h.ticks()).unwrap_or(0);
    *s = s
        .wrapping_add(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(ticks);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Built-in PTY master/slave pair for `/dev/ptmx` -> `/dev/pts/<N>`.
struct PtyInner {
    m2s: RingBuf<u8>,
    s2m: RingBuf<u8>,
    master_open: bool,
    slave_open: usize,
    locked: bool,
}

pub struct PtyPair {
    id: u32,
    inner: SpinLock<PtyInner>,
    master_wq: WaitQueue,
    slave_wq: WaitQueue,
}

impl PtyPair {
    fn new(id: u32) -> Arc<Self> {
        Arc::new(Self {
            id,
            inner: SpinLock::with_rank(
                PtyInner {
                    m2s: RingBuf::with_capacity(4096),
                    s2m: RingBuf::with_capacity(4096),
                    master_open: true,
                    slave_open: 0,
                    locked: false,
                },
                LockRank::File,
            ),
            master_wq: WaitQueue::new(),
            slave_wq: WaitQueue::new(),
        })
    }

    pub fn id(&self) -> u32 {
        self.id
    }
}

pub struct PtyMasterFile {
    pair: Arc<PtyPair>,
    flags: AtomicU32,
}

impl PtyMasterFile {
    pub fn pty_id(&self) -> u32 {
        self.pair.id
    }
}

impl Drop for PtyMasterFile {
    fn drop(&mut self) {
        self.pair.inner.lock().master_open = false;
        self.pair.slave_wq.wake_all();
    }
}

impl FileOps for PtyMasterFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let mut inner = self.pair.inner.lock();
        if !inner.s2m.is_empty() {
            let n = inner.s2m.read_bytes(buf);
            drop(inner);
            self.pair.slave_wq.wake_all();
            return Ok(n);
        }
        if inner.slave_open == 0 {
            return Ok(0);
        }
        Err(Errno::EAGAIN)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let mut inner = self.pair.inner.lock();
        let n = inner.m2s.write_bytes(buf);
        drop(inner);
        if n > 0 {
            self.pair.slave_wq.wake_all();
            Ok(n)
        } else {
            Err(Errno::EAGAIN)
        }
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        match cmd {
            TIOCGPTN => {
                // Return PTY number; callers with user pointers can also read the return value.
                let _ = arg;
                Ok(self.pair.id as usize)
            }
            TIOCSPTLCK => {
                self.pair.inner.lock().locked = arg != 0;
                Ok(0)
            }
            _ => Err(Errno::ENOTTY),
        }
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let inner = self.pair.inner.lock();
        let mut rev = PollEvents::EMPTY;
        if !inner.s2m.is_empty() {
            rev |= PollEvents::POLLIN;
        }
        if !inner.m2s.is_full() {
            rev |= PollEvents::POLLOUT;
        }
        rev & (events | PollEvents::POLLERR | PollEvents::POLLHUP)
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.pair.master_wq.subscribe(wq);
        self.pair.slave_wq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(100 + self.pair.id as u64, makedev(5, 2)))
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct PtySlaveFile {
    pair: Arc<PtyPair>,
    flags: AtomicU32,
}

impl Drop for PtySlaveFile {
    fn drop(&mut self) {
        let mut inner = self.pair.inner.lock();
        inner.slave_open = inner.slave_open.saturating_sub(1);
        drop(inner);
        self.pair.master_wq.wake_all();
    }
}

impl FileOps for PtySlaveFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let mut inner = self.pair.inner.lock();
        if !inner.m2s.is_empty() {
            let n = inner.m2s.read_bytes(buf);
            drop(inner);
            self.pair.master_wq.wake_all();
            return Ok(n);
        }
        if !inner.master_open {
            return Ok(0);
        }
        Err(Errno::EAGAIN)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let mut inner = self.pair.inner.lock();
        if !inner.master_open {
            return Err(Errno::EIO);
        }
        let n = inner.s2m.write_bytes(buf);
        drop(inner);
        if n > 0 {
            self.pair.master_wq.wake_all();
            Ok(n)
        } else {
            Err(Errno::EAGAIN)
        }
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let inner = self.pair.inner.lock();
        let mut rev = PollEvents::EMPTY;
        if !inner.m2s.is_empty() {
            rev |= PollEvents::POLLIN;
        }
        if !inner.s2m.is_full() && inner.master_open {
            rev |= PollEvents::POLLOUT;
        }
        if !inner.master_open {
            rev |= PollEvents::POLLHUP;
        }
        rev & (events | PollEvents::POLLERR | PollEvents::POLLHUP)
    }
    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.pair.slave_wq.subscribe(wq);
        self.pair.master_wq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(
            2000 + self.pair.id as u64,
            makedev(136, self.pair.id),
        ))
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn char_stat(ino: InodeId, rdev: u64) -> KStat {
    KStat {
        st_dev: DEVFS_DEV_ID,
        st_ino: ino,
        st_mode: FileMode::chr(0o666).bits(),
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: rdev,
        st_size: 0,
        st_blksize: 4096,
        st_blocks: 0,
        st_atime: Timespec::ZERO,
        st_mtime: Timespec::ZERO,
        st_ctime: Timespec::ZERO,
    }
}

fn dir_stat(ino: InodeId) -> KStat {
    KStat {
        st_dev: DEVFS_DEV_ID,
        st_ino: ino,
        st_mode: FileMode::dir(0o755).bits(),
        st_nlink: 2,
        st_uid: 0,
        st_gid: 0,
        st_rdev: 0,
        st_size: 0,
        st_blksize: 4096,
        st_blocks: 0,
        st_atime: Timespec::ZERO,
        st_mtime: Timespec::ZERO,
        st_ctime: Timespec::ZERO,
    }
}

/// Top-level `devfs` filesystem state.
pub struct DevFs {
    ptys: RwSpinLock<BTreeMap<u32, Arc<PtyPair>>>,
    next_pty: AtomicU32,
    extra_chars: RwSpinLock<BTreeMap<String, Arc<dyn CharDevice>>>,
    extra_blocks: RwSpinLock<BTreeMap<String, Arc<dyn BlockDevice>>>,
    shm: Arc<Tmpfs>,
    has_default_vda_stub: AtomicBool,
}

impl DevFs {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            ptys: RwSpinLock::with_rank(BTreeMap::new(), LockRank::Vfs),
            next_pty: AtomicU32::new(0),
            extra_chars: RwSpinLock::with_rank(BTreeMap::new(), LockRank::Vfs),
            extra_blocks: RwSpinLock::with_rank(BTreeMap::new(), LockRank::Vfs),
            shm: Tmpfs::with_mode(0o1777),
            has_default_vda_stub: AtomicBool::new(false),
        })
    }

    pub fn root(self: &Arc<Self>) -> Arc<dyn InodeOps> {
        Arc::new(DevRootInode {
            fs: Arc::clone(self),
        })
    }

    /// Register a local char device node inside this `DevFs` instance.
    pub fn register_char(&self, name: &str, dev: Arc<dyn CharDevice>) {
        self.extra_chars.write().insert(name.to_string(), dev);
    }

    /// Register a local block device node inside this `DevFs` instance.
    pub fn register_block(&self, name: &str, dev: Arc<dyn BlockDevice>) {
        self.extra_blocks.write().insert(name.to_string(), dev);
    }

    /// Allocate a new built-in PTY pair (`/dev/pts/<N>`) and return its master handle.
    pub fn alloc_pty(&self, flags: OpenFlags) -> Arc<PtyMasterFile> {
        let id = self.next_pty.fetch_add(1, Ordering::Relaxed);
        let pair = PtyPair::new(id);
        self.ptys.write().insert(id, Arc::clone(&pair));
        Arc::new(PtyMasterFile {
            pair,
            flags: AtomicU32::new(flags.bits()),
        })
    }

    fn find_block_dev(&self, name: &str) -> Option<Arc<dyn BlockDevice>> {
        if let Some(d) = self.extra_blocks.read().get(name) {
            return Some(Arc::clone(d));
        }
        KernelServices::block_device_by_name(name)
    }

    fn find_char_dev(&self, name: &str) -> Option<Arc<dyn CharDevice>> {
        if let Some(d) = self.extra_chars.read().get(name) {
            return Some(Arc::clone(d));
        }
        KernelServices::char_device_by_name(name)
    }

    pub fn enable_vda_stub(&self, enabled: bool) {
        self.has_default_vda_stub.store(enabled, Ordering::Relaxed);
    }

    /// Return the internal writable `/dev/shm` `Tmpfs` instance.
    pub fn shm_fs(&self) -> &Arc<Tmpfs> {
        &self.shm
    }
}

impl MountedFsOps for DevFs {
    fn statfs(&self) -> SysResult<KStatFs> {
        Ok(KStatFs {
            f_type: TMPFS_MAGIC,
            f_bsize: 4096,
            f_blocks: 65536,
            f_bfree: 65536,
            f_bavail: 65536,
            f_files: 65536,
            f_ffree: 65500,
            f_namelen: 255,
            f_frsize: 4096,
            f_flags: 0,
        })
    }
}

/// Standalone `devpts` pseudo-filesystem mounted at `/dev/pts`, routing slave opens and
/// directory listings directly through `KernelServices::{open_pts, list_pts}` (with fallback
/// to the parent `DevFs` PTY table when driver PTY hooks are not registered).
pub struct DevPtsFs {
    devfs: Arc<DevFs>,
}

impl DevPtsFs {
    pub fn new(devfs: Arc<DevFs>) -> Arc<Self> {
        Arc::new(Self { devfs })
    }

    pub fn root(self: &Arc<Self>) -> Arc<dyn InodeOps> {
        Arc::new(DevPtsDirInode {
            fs: Arc::clone(&self.devfs),
        })
    }
}

impl MountedFsOps for DevPtsFs {
    fn statfs(&self) -> SysResult<KStatFs> {
        Ok(KStatFs {
            f_type: DEVPTS_SUPER_MAGIC,
            f_bsize: 4096,
            f_blocks: 0,
            f_bfree: 0,
            f_bavail: 0,
            f_files: 0,
            f_ffree: 0,
            f_namelen: 255,
            f_frsize: 4096,
            f_flags: 0,
        })
    }
}

struct DevRootInode {
    fs: Arc<DevFs>,
}

impl InodeOps for DevRootInode {
    fn ino(&self) -> InodeId {
        1
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        match name {
            "." | ".." => Ok(Arc::new(DevRootInode {
                fs: Arc::clone(&self.fs),
            })),
            "null" => Ok(Arc::new(SimpleCharInode {
                ino: 2,
                rdev: makedev(1, 3),
                kind: SimpleCharKind::Null,
            })),
            "zero" => Ok(Arc::new(SimpleCharInode {
                ino: 3,
                rdev: makedev(1, 5),
                kind: SimpleCharKind::Zero,
            })),
            "urandom" => Ok(Arc::new(SimpleCharInode {
                ino: 4,
                rdev: makedev(1, 9),
                kind: SimpleCharKind::Urandom,
            })),
            "random" => Ok(Arc::new(SimpleCharInode {
                ino: 5,
                rdev: makedev(1, 8),
                kind: SimpleCharKind::Urandom,
            })),
            "console" => Ok(Arc::new(ConsoleInode {
                fs: Arc::clone(&self.fs),
                ino: 6,
                rdev: makedev(5, 1),
                dev_name: "console",
            })),
            "tty" => Ok(Arc::new(ConsoleInode {
                fs: Arc::clone(&self.fs),
                ino: 7,
                rdev: makedev(5, 0),
                dev_name: "tty",
            })),
            "tty0" | "tty1" | "tty2" | "tty3" | "tty4" | "tty5" | "tty6" | "tty7" => {
                let vt_num = name.as_bytes()[3] - b'0';
                let ino = 30 + vt_num as u64;
                let rdev = makedev(4, vt_num as u32);
                if let Some(ch) = self.fs.find_char_dev(name) {
                    let dev_rdev = ch.dev_rdev();
                    return Ok(Arc::new(CharDeviceInode {
                        ino,
                        rdev: if dev_rdev != 0 { dev_rdev } else { rdev },
                        dev: ch,
                    }));
                }
                let static_name: &'static str = match vt_num {
                    0 => "tty0",
                    1 => "tty1",
                    2 => "tty2",
                    3 => "tty3",
                    4 => "tty4",
                    5 => "tty5",
                    6 => "tty6",
                    _ => "tty7",
                };
                Ok(Arc::new(ConsoleInode {
                    fs: Arc::clone(&self.fs),
                    ino,
                    rdev,
                    dev_name: static_name,
                }))
            }
            "ptmx" => Ok(Arc::new(PtmxInode {
                fs: Arc::clone(&self.fs),
            })),
            "pts" => Ok(Arc::new(DevPtsDirInode {
                fs: Arc::clone(&self.fs),
            })),
            "dri" => Ok(Arc::new(DevDriDirInode {
                fs: Arc::clone(&self.fs),
            })),
            "input" => Ok(Arc::new(DevInputDirInode {
                fs: Arc::clone(&self.fs),
            })),
            "shm" => Ok(self.fs.shm.root()),
            "stdin" => Ok(Arc::new(DevSymlinkInode {
                ino: 15,
                target: "/proc/self/fd/0",
            })),
            "stdout" => Ok(Arc::new(DevSymlinkInode {
                ino: 16,
                target: "/proc/self/fd/1",
            })),
            "stderr" => Ok(Arc::new(DevSymlinkInode {
                ino: 17,
                target: "/proc/self/fd/2",
            })),
            "fd" => Ok(Arc::new(DevSymlinkInode {
                ino: 18,
                target: "/proc/self/fd",
            })),
            other => {
                if let Some(blk) = self.fs.find_block_dev(other) {
                    return Ok(Arc::new(BlockDevInode {
                        ino: 500 + hash_name(other) % 1000,
                        minor: 0,
                        dev: blk,
                    }));
                }
                if let Some(ch) = self.fs.find_char_dev(other) {
                    let rdev = ch.dev_rdev();
                    return Ok(Arc::new(CharDeviceInode {
                        ino: 1500 + hash_name(other) % 1000,
                        rdev: if rdev != 0 { rdev } else { makedev(10, 0) },
                        dev: ch,
                    }));
                }
                if other == "vda" && self.fs.has_default_vda_stub.load(Ordering::Relaxed) {
                    return Err(Errno::ENODEV);
                }
                Err(Errno::ENOENT)
            }
        }
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(DevDirFile {
            inode: Arc::new(DevRootInode {
                fs: Arc::clone(&self.fs),
            }),
            flags,
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(dir_stat(1))
    }

    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }

    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut out = vec![
            Dirent { ino: 1, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
            Dirent { ino: 2, file_type: DT_CHR, name: String::from("null") },
            Dirent { ino: 3, file_type: DT_CHR, name: String::from("zero") },
            Dirent { ino: 4, file_type: DT_CHR, name: String::from("urandom") },
            Dirent { ino: 5, file_type: DT_CHR, name: String::from("random") },
            Dirent { ino: 6, file_type: DT_CHR, name: String::from("console") },
            Dirent { ino: 7, file_type: DT_CHR, name: String::from("tty") },
            Dirent { ino: 30, file_type: DT_CHR, name: String::from("tty0") },
            Dirent { ino: 31, file_type: DT_CHR, name: String::from("tty1") },
            Dirent { ino: 32, file_type: DT_CHR, name: String::from("tty2") },
            Dirent { ino: 33, file_type: DT_CHR, name: String::from("tty3") },
            Dirent { ino: 34, file_type: DT_CHR, name: String::from("tty4") },
            Dirent { ino: 35, file_type: DT_CHR, name: String::from("tty5") },
            Dirent { ino: 36, file_type: DT_CHR, name: String::from("tty6") },
            Dirent { ino: 37, file_type: DT_CHR, name: String::from("tty7") },
            Dirent { ino: 8, file_type: DT_CHR, name: String::from("ptmx") },
            Dirent { ino: 9, file_type: DT_DIR, name: String::from("pts") },
            Dirent { ino: 10, file_type: DT_DIR, name: String::from("dri") },
            Dirent { ino: 11, file_type: DT_DIR, name: String::from("input") },
            Dirent { ino: 12, file_type: DT_DIR, name: String::from("shm") },
            Dirent { ino: 15, file_type: DT_LNK, name: String::from("stdin") },
            Dirent { ino: 16, file_type: DT_LNK, name: String::from("stdout") },
            Dirent { ino: 17, file_type: DT_LNK, name: String::from("stderr") },
            Dirent { ino: 18, file_type: DT_LNK, name: String::from("fd") },
        ];

        for blk in KernelServices::block_devices() {
            let name = blk.name().to_string();
            if !out.iter().any(|e| e.name == name) {
                out.push(Dirent {
                    ino: 500 + hash_name(&name) % 1000,
                    file_type: DT_BLK,
                    name,
                });
            }
        }
        for name in self.fs.extra_blocks.read().keys() {
            if !out.iter().any(|e| e.name == *name) {
                out.push(Dirent {
                    ino: 500 + hash_name(name) % 1000,
                    file_type: DT_BLK,
                    name: name.clone(),
                });
            }
        }
        for ch in KernelServices::char_devices() {
            let name = ch.name();
            if !name.contains('/') && !out.iter().any(|e| e.name == name) {
                out.push(Dirent {
                    ino: 1500 + hash_name(name) % 1000,
                    file_type: DT_CHR,
                    name: name.to_string(),
                });
            }
        }
        Ok(out)
    }
}

fn hash_name(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

struct DevSymlinkInode {
    ino: InodeId,
    target: &'static str,
}

impl InodeOps for DevSymlinkInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn readlink(&self) -> SysResult<String> {
        Ok(self.target.to_string())
    }
    fn open(&self, _flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Err(Errno::ELOOP)
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: DEVFS_DEV_ID,
            st_ino: self.ino,
            st_mode: FileMode::symlink().bits(),
            st_nlink: 1,
            st_size: self.target.len() as i64,
            st_blksize: 4096,
            ..KStat::default()
        })
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct DevDirFile {
    inode: Arc<dyn InodeOps>,
    flags: OpenFlags,
}

impl FileOps for DevDirFile {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EISDIR)
    }
    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EISDIR)
    }
    fn stat(&self) -> SysResult<KStat> {
        self.inode.stat()
    }
    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        self.inode.readdir()
    }
    fn flags(&self) -> OpenFlags {
        self.flags
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// --- Built-in /dev/null, /dev/zero, /dev/urandom ---

#[derive(Copy, Clone)]
enum SimpleCharKind {
    Null,
    Zero,
    Urandom,
}

struct SimpleCharInode {
    ino: InodeId,
    rdev: u64,
    kind: SimpleCharKind,
}

impl InodeOps for SimpleCharInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Ok(Arc::new(SimpleCharFile {
            ino: self.ino,
            rdev: self.rdev,
            kind: self.kind,
            flags: AtomicU32::new(flags.bits()),
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, self.rdev))
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct SimpleCharFile {
    ino: InodeId,
    rdev: u64,
    kind: SimpleCharKind,
    flags: AtomicU32,
}

impl FileOps for SimpleCharFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        match self.kind {
            SimpleCharKind::Null => Ok(0),
            SimpleCharKind::Zero => {
                buf.fill(0);
                Ok(buf.len())
            }
            SimpleCharKind::Urandom => {
                let mut i = 0;
                while i < buf.len() {
                    let r = next_random_u64().to_le_bytes();
                    let n = (buf.len() - i).min(8);
                    buf[i..i + n].copy_from_slice(&r[..n]);
                    i += n;
                }
                Ok(buf.len())
            }
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        Ok(buf.len())
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        events & (PollEvents::POLLIN | PollEvents::POLLOUT)
    }

    fn subscribe_poll(&self, _wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, self.rdev))
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// --- /dev/console and /dev/tty ---

struct ConsoleInode {
    fs: Arc<DevFs>,
    ino: InodeId,
    rdev: u64,
    dev_name: &'static str,
}

impl InodeOps for ConsoleInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if self.dev_name == "tty" {
            if let Some(ctty) = KernelServices::open_controlling_tty(flags)? {
                return Ok(ctty);
            }
        }
        if let Some(ch) = self
            .fs
            .find_char_dev(self.dev_name)
            .or_else(|| self.fs.find_char_dev("console"))
            .or_else(|| self.fs.find_char_dev("tty0"))
        {
            return Ok(Arc::new(CharDeviceFile {
                ino: self.ino,
                rdev: self.rdev,
                dev: ch,
                flags: AtomicU32::new(flags.bits()),
            }));
        }
        Ok(Arc::new(HalConsoleFile {
            ino: self.ino,
            rdev: self.rdev,
            flags: AtomicU32::new(flags.bits()),
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, self.rdev))
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct HalConsoleFile {
    ino: InodeId,
    rdev: u64,
    flags: AtomicU32,
}

impl FileOps for HalConsoleFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let Some(hal) = KernelServices::hal() else {
            return Ok(0);
        };
        let mut n = 0usize;
        while n < buf.len() {
            if let Some(ch) = hal.console_getc() {
                buf[n] = ch;
                n += 1;
            } else {
                break;
            }
        }
        if n == 0 && OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
            return Err(Errno::EAGAIN);
        }
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if let Some(hal) = KernelServices::hal() {
            hal.console_write(buf);
        }
        Ok(buf.len())
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        events & (PollEvents::POLLIN | PollEvents::POLLOUT)
    }

    fn subscribe_poll(&self, _wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, self.rdev))
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// --- /dev/ptmx & /dev/pts/* ---

struct PtmxInode {
    fs: Arc<DevFs>,
}

impl InodeOps for PtmxInode {
    fn ino(&self) -> InodeId {
        8
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        // Route directly to registered POSIX PTY driver hook (`r20-drivers` `PtyRegistry`),
        // retaining per-FD `OpenFlags` without any `CharDeviceFile` wrapper.
        if let Some(res) = KernelServices::open_ptmx(flags) {
            return res;
        }
        if let Some(ch) = self.fs.find_char_dev("ptmx") {
            return Ok(Arc::new(CharDeviceFile {
                ino: 8,
                rdev: makedev(5, 2),
                dev: ch,
                flags: AtomicU32::new(flags.bits()),
            }));
        }
        Ok(self.fs.alloc_pty(flags))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(8, makedev(5, 2)))
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct DevPtsDirInode {
    fs: Arc<DevFs>,
}

impl InodeOps for DevPtsDirInode {
    fn ino(&self) -> InodeId {
        9
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        if name == "." {
            return Ok(Arc::new(DevPtsDirInode {
                fs: Arc::clone(&self.fs),
            }));
        }
        if name == ".." {
            return Ok(Arc::new(DevRootInode {
                fs: Arc::clone(&self.fs),
            }));
        }
        let id = name.parse::<u32>().map_err(|_| Errno::ENOENT)?;
        // When `r20-drivers` PTY hooks are registered, route directly to `KernelServices::open_pts`.
        if let Some(ids) = KernelServices::list_pts() {
            if ids.contains(&id) {
                return Ok(Arc::new(KernelPtsSlaveInode { id }));
            }
            return Err(Errno::ENOENT);
        }
        let full = format!("pts/{}", name);
        if let Some(ch) = self.fs.find_char_dev(&full) {
            return Ok(Arc::new(CharDeviceInode {
                ino: 2000 + id as u64,
                rdev: makedev(136, id),
                dev: ch,
            }));
        }
        let pair = self.fs.ptys.read().get(&id).cloned().ok_or(Errno::ENOENT)?;
        Ok(Arc::new(PtySlaveInode { pair }))
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(DevDirFile {
            inode: Arc::new(DevPtsDirInode {
                fs: Arc::clone(&self.fs),
            }),
            flags,
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        let mut st = dir_stat(9);
        st.st_dev = DEVPTS_DEV_ID;
        Ok(st)
    }

    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }

    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut out = vec![
            Dirent { ino: 9, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
        ];
        if let Some(mut ids) = KernelServices::list_pts() {
            ids.sort_unstable();
            ids.dedup();
            for id in ids {
                out.push(Dirent {
                    ino: 2000 + id as u64,
                    file_type: DT_CHR,
                    name: format!("{}", id),
                });
            }
            return Ok(out);
        }
        for (&id, _) in self.fs.ptys.read().iter() {
            out.push(Dirent {
                ino: 2000 + id as u64,
                file_type: DT_CHR,
                name: format!("{}", id),
            });
        }
        for ch in KernelServices::char_devices() {
            if let Some(rest) = ch.name().strip_prefix("pts/") {
                if !out.iter().any(|e| e.name == rest) {
                    let id = rest.parse::<u64>().unwrap_or(0);
                    out.push(Dirent {
                        ino: 2000 + id,
                        file_type: DT_CHR,
                        name: rest.to_string(),
                    });
                }
            }
        }
        Ok(out)
    }
}

/// Live `/dev/pts/<id>` slave inode backed directly by `KernelServices::open_pts`.
struct KernelPtsSlaveInode {
    id: u32,
}

impl InodeOps for KernelPtsSlaveInode {
    fn ino(&self) -> InodeId {
        2000 + self.id as u64
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        KernelServices::open_pts(self.id, flags).unwrap_or(Err(Errno::ENODEV))
    }
    fn stat(&self) -> SysResult<KStat> {
        let mut st = char_stat(2000 + self.id as u64, makedev(136, self.id));
        st.st_dev = DEVPTS_DEV_ID;
        Ok(st)
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct PtySlaveInode {
    pair: Arc<PtyPair>,
}

impl InodeOps for PtySlaveInode {
    fn ino(&self) -> InodeId {
        2000 + self.pair.id as u64
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        {
            let mut inner = self.pair.inner.lock();
            if inner.locked {
                return Err(Errno::EIO);
            }
            inner.slave_open += 1;
        }
        Ok(Arc::new(PtySlaveFile {
            pair: Arc::clone(&self.pair),
            flags: AtomicU32::new(flags.bits()),
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(
            2000 + self.pair.id as u64,
            makedev(136, self.pair.id),
        ))
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

// --- /dev/dri/card0 & /dev/dri/renderD128 ---

struct DevDriDirInode {
    fs: Arc<DevFs>,
}

impl InodeOps for DevDriDirInode {
    fn ino(&self) -> InodeId {
        10
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        if name == "." {
            return Ok(Arc::new(DevDriDirInode {
                fs: Arc::clone(&self.fs),
            }));
        }
        if name == ".." {
            return Ok(Arc::new(DevRootInode {
                fs: Arc::clone(&self.fs),
            }));
        }
        if let Some(idx_str) = name.strip_prefix("card") {
            if let Ok(idx) = idx_str.parse::<usize>() {
                let full = format!("dri/{}", name);
                if let Some(ch) = self.fs.find_char_dev(&full) {
                    return Ok(Arc::new(CharDeviceInode {
                        ino: 3000 + idx as u64,
                        rdev: makedev(226, idx as u32),
                        dev: ch,
                    }));
                }
                if let Some(gpu) = KernelServices::gpu_device(idx) {
                    return Ok(Arc::new(GpuCardInode {
                        ino: 3000 + idx as u64,
                        minor: idx as u32,
                        gpu: Some(gpu),
                    }));
                }
                if idx == 0 {
                    return Ok(Arc::new(GpuCardInode {
                        ino: 3000,
                        minor: 0,
                        gpu: None,
                    }));
                }
            }
        }
        if let Some(idx_str) = name.strip_prefix("renderD") {
            if let Ok(minor) = idx_str.parse::<u32>() {
                if minor >= 128 {
                    let full = format!("dri/{}", name);
                    if let Some(ch) = self
                        .fs
                        .find_char_dev(&full)
                        .or_else(|| if minor == 128 { KernelServices::drm_render_dev() } else { None })
                    {
                        return Ok(Arc::new(CharDeviceInode {
                            ino: 3000 + minor as u64,
                            rdev: makedev(226, minor),
                            dev: ch,
                        }));
                    }
                    if minor == 128 {
                        return Ok(Arc::new(GpuCardInode {
                            ino: 3128,
                            minor: 128,
                            gpu: KernelServices::gpu_device(0),
                        }));
                    }
                }
            }
        }
        Err(Errno::ENOENT)
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(DevDirFile {
            inode: Arc::new(DevDriDirInode {
                fs: Arc::clone(&self.fs),
            }),
            flags,
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(dir_stat(10))
    }

    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }

    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut out = vec![
            Dirent { ino: 10, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
            Dirent { ino: 3000, file_type: DT_CHR, name: String::from("card0") },
            Dirent { ino: 3128, file_type: DT_CHR, name: String::from("renderD128") },
        ];
        let count = KernelServices::gpu_devices().len();
        for idx in 1..count {
            out.push(Dirent {
                ino: 3000 + idx as u64,
                file_type: DT_CHR,
                name: format!("card{}", idx),
            });
        }
        Ok(out)
    }
}

struct GpuCardInode {
    ino: InodeId,
    minor: u32,
    gpu: Option<Arc<dyn GpuDevice>>,
}

impl InodeOps for GpuCardInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Ok(Arc::new(GpuCardFile {
            ino: self.ino,
            minor: self.minor,
            gpu: self.gpu.clone(),
            flags: AtomicU32::new(flags.bits()),
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, makedev(226, self.minor)))
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct GpuCardFile {
    ino: InodeId,
    minor: u32,
    gpu: Option<Arc<dyn GpuDevice>>,
    flags: AtomicU32,
}

impl FileOps for GpuCardFile {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EAGAIN)
    }
    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }
    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        let gpu = self.gpu.as_ref().ok_or(Errno::ENODEV)?;
        let info = gpu.display_info();
        let byte_off = page_offset.checked_mul(4096).ok_or(Errno::EINVAL)? as usize;
        if info.fb_pa.is_null() || byte_off >= info.fb_size {
            return Err(Errno::EINVAL);
        }
        Ok(FrameRef::from_raw_unmanaged(
            info.fb_pa + (byte_off as u64),
            FrameOrder::Page4K,
        ))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, makedev(226, self.minor)))
    }
    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }
    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// --- /dev/input/event* ---

struct DevInputDirInode {
    fs: Arc<DevFs>,
}

impl InodeOps for DevInputDirInode {
    fn ino(&self) -> InodeId {
        11
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        if name == "." {
            return Ok(Arc::new(DevInputDirInode {
                fs: Arc::clone(&self.fs),
            }));
        }
        if name == ".." {
            return Ok(Arc::new(DevRootInode {
                fs: Arc::clone(&self.fs),
            }));
        }
        if let Some(idx_str) = name.strip_prefix("event") {
            if let Ok(idx) = idx_str.parse::<usize>() {
                let full = format!("input/{}", name);
                if let Some(ch) = self.fs.find_char_dev(&full) {
                    return Ok(Arc::new(CharDeviceInode {
                        ino: 4000 + idx as u64,
                        rdev: makedev(13, 64 + idx as u32),
                        dev: ch,
                    }));
                }
                if let Some(inp) = KernelServices::input_device(idx) {
                    return Ok(Arc::new(InputEvdevInode {
                        ino: 4000 + idx as u64,
                        minor: 64 + idx as u32,
                        dev: Some(inp),
                    }));
                }
                if idx == 0 {
                    return Ok(Arc::new(InputEvdevInode {
                        ino: 4000,
                        minor: 64,
                        dev: None,
                    }));
                }
            }
        }
        Err(Errno::ENOENT)
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(DevDirFile {
            inode: Arc::new(DevInputDirInode {
                fs: Arc::clone(&self.fs),
            }),
            flags,
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(dir_stat(11))
    }

    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }

    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut out = vec![
            Dirent { ino: 11, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
            Dirent { ino: 4000, file_type: DT_CHR, name: String::from("event0") },
        ];
        let count = KernelServices::input_devices().len();
        for idx in 1..count {
            out.push(Dirent {
                ino: 4000 + idx as u64,
                file_type: DT_CHR,
                name: format!("event{}", idx),
            });
        }
        for ch in KernelServices::char_devices() {
            if let Some(rest) = ch.name().strip_prefix("input/") {
                if !out.iter().any(|e| e.name == rest) {
                    let ino = rest
                        .strip_prefix("event")
                        .and_then(|s| s.parse::<u64>().ok())
                        .map(|n| 4000 + n)
                        .unwrap_or_else(|| 4000 + hash_name(rest) % 500);
                    out.push(Dirent {
                        ino,
                        file_type: DT_CHR,
                        name: rest.to_string(),
                    });
                }
            }
        }
        for name in self.fs.extra_chars.read().keys() {
            if let Some(rest) = name.strip_prefix("input/") {
                if !out.iter().any(|e| e.name == rest) {
                    let ino = rest
                        .strip_prefix("event")
                        .and_then(|s| s.parse::<u64>().ok())
                        .map(|n| 4000 + n)
                        .unwrap_or_else(|| 4000 + hash_name(rest) % 500);
                    out.push(Dirent {
                        ino,
                        file_type: DT_CHR,
                        name: rest.to_string(),
                    });
                }
            }
        }
        Ok(out)
    }
}

struct InputEvdevInode {
    ino: InodeId,
    minor: u32,
    dev: Option<Arc<dyn InputDevice>>,
}

impl InodeOps for InputEvdevInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Ok(Arc::new(InputEvdevFile {
            ino: self.ino,
            minor: self.minor,
            dev: self.dev.clone(),
            flags: AtomicU32::new(flags.bits()),
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, makedev(13, self.minor)))
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct InputEvdevFile {
    ino: InodeId,
    minor: u32,
    dev: Option<Arc<dyn InputDevice>>,
    flags: AtomicU32,
}

impl FileOps for InputEvdevFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        const EV_SZ: usize = core::mem::size_of::<InputEvent>();
        if buf.len() < EV_SZ {
            return Err(Errno::EINVAL);
        }
        let Some(dev) = &self.dev else {
            return Err(Errno::EAGAIN);
        };
        let mut written = 0usize;
        while written + EV_SZ <= buf.len() {
            let Some(ev) = dev.poll_event() else {
                break;
            };
            buf[written..written + 8].copy_from_slice(&ev.tv_sec.to_le_bytes());
            buf[written + 8..written + 16].copy_from_slice(&ev.tv_usec.to_le_bytes());
            buf[written + 16..written + 18].copy_from_slice(&ev.kind.to_le_bytes());
            buf[written + 18..written + 20].copy_from_slice(&ev.code.to_le_bytes());
            buf[written + 20..written + 24].copy_from_slice(&ev.value.to_le_bytes());
            written += EV_SZ;
        }
        if written == 0 {
            return Err(Errno::EAGAIN);
        }
        Ok(written)
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let mut rev = PollEvents::EMPTY;
        if let Some(dev) = &self.dev {
            if dev.has_events() {
                rev |= PollEvents::POLLIN;
            }
        }
        rev & (events | PollEvents::POLLERR | PollEvents::POLLHUP)
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, makedev(13, self.minor)))
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// --- Generic CharDevice wrapper ---

struct CharDeviceInode {
    ino: InodeId,
    rdev: u64,
    dev: Arc<dyn CharDevice>,
}

impl InodeOps for CharDeviceInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Ok(Arc::new(CharDeviceFile {
            ino: self.ino,
            rdev: self.rdev,
            dev: Arc::clone(&self.dev),
            flags: AtomicU32::new(flags.bits()),
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, self.rdev))
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct CharDeviceFile {
    ino: InodeId,
    rdev: u64,
    dev: Arc<dyn CharDevice>,
    flags: AtomicU32,
}

impl FileOps for CharDeviceFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if !buf.is_empty()
            && self.flags().is_nonblock()
            && !self.dev.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN)
        {
            return Err(Errno::EAGAIN);
        }
        self.dev.read(buf)
    }
    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.dev.write(buf)
    }
    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.dev.ioctl(cmd, arg)
    }
    fn poll(&self, events: PollEvents) -> PollEvents {
        self.dev.poll(events)
    }
    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.dev.subscribe_poll(wq)
    }
    fn hw_poll_flags(&self) -> u8 {
        self.dev.hw_poll_flags()
    }
    fn next_poll_deadline_ns(&self) -> Option<u64> {
        self.dev.next_poll_deadline_ns()
    }
    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.dev.mmap_frame(page_offset)
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(char_stat(self.ino, self.rdev))
    }
    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }
    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// --- BlockDevice wrapper (/dev/vda, /dev/vdb, ...) ---

struct BlockDevInode {
    ino: InodeId,
    minor: u32,
    dev: Arc<dyn BlockDevice>,
}

impl InodeOps for BlockDevInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Ok(Arc::new(BlockDevFile {
            ino: self.ino,
            minor: self.minor,
            dev: Arc::clone(&self.dev),
            offset: AtomicU64::new(0),
            flags: AtomicU32::new(flags.bits()),
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        let bs = self.dev.block_size() as u64;
        let total = self.dev.num_blocks().saturating_mul(bs);
        Ok(KStat {
            st_dev: DEVFS_DEV_ID,
            st_ino: self.ino,
            st_mode: FileMode::blk(0o660).bits(),
            st_nlink: 1,
            st_uid: 0,
            st_gid: 0,
            st_rdev: makedev(254, self.minor),
            st_size: total as i64,
            st_blksize: bs as i64,
            st_blocks: (total / 512) as i64,
            st_atime: Timespec::ZERO,
            st_mtime: Timespec::ZERO,
            st_ctime: Timespec::ZERO,
        })
    }
    fn chmod(&self, _mode: FileMode) -> SysResult<()> {
        Ok(())
    }
    fn chown(&self, _uid: u32, _gid: u32) -> SysResult<()> {
        Ok(())
    }
}

struct BlockDevFile {
    ino: InodeId,
    minor: u32,
    dev: Arc<dyn BlockDevice>,
    offset: AtomicU64,
    flags: AtomicU32,
}

impl BlockDevFile {
    fn total_bytes(&self) -> u64 {
        self.dev.num_blocks().saturating_mul(self.dev.block_size() as u64)
    }
}

impl FileOps for BlockDevFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let off = self.offset.load(Ordering::Acquire);
        let n = self.pread(off, buf)?;
        self.offset.store(off + n as u64, Ordering::Release);
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let off = self.offset.load(Ordering::Acquire);
        let n = self.pwrite(off, buf)?;
        self.offset.store(off + n as u64, Ordering::Release);
        Ok(n)
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        let total = self.total_bytes();
        if offset >= total || buf.is_empty() {
            return Ok(0);
        }
        let bs = self.dev.block_size();
        if bs == 0 {
            return Err(Errno::EIO);
        }
        let avail = (total - offset).min(buf.len() as u64) as usize;
        let start_lba = offset / bs as u64;
        let intra = (offset % bs as u64) as usize;
        let sectors = (intra + avail + bs - 1) / bs;
        let mut tmp = vec![0u8; sectors * bs];
        self.dev.read_blocks(start_lba, &mut tmp)?;
        buf[..avail].copy_from_slice(&tmp[intra..intra + avail]);
        Ok(avail)
    }

    fn pwrite(&self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        let total = self.total_bytes();
        if offset >= total || buf.is_empty() {
            return Ok(0);
        }
        let bs = self.dev.block_size();
        if bs == 0 {
            return Err(Errno::EIO);
        }
        let avail = (total - offset).min(buf.len() as u64) as usize;
        let start_lba = offset / bs as u64;
        let intra = (offset % bs as u64) as usize;
        let sectors = (intra + avail + bs - 1) / bs;
        let mut tmp = vec![0u8; sectors * bs];
        if intra != 0 || (intra + avail) % bs != 0 {
            self.dev.read_blocks(start_lba, &mut tmp)?;
        }
        tmp[intra..intra + avail].copy_from_slice(&buf[..avail]);
        self.dev.write_blocks(start_lba, &tmp)?;
        Ok(avail)
    }

    fn ioctl(&self, cmd: usize, _arg: usize) -> SysResult<usize> {
        match cmd {
            BLKSSZGET => Ok(self.dev.block_size()),
            BLKGETSIZE64 => Ok(self.total_bytes() as usize),
            _ => Err(Errno::ENOTTY),
        }
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let size = self.total_bytes() as i64;
        let next = match pos {
            SeekFrom::Start(v) => v as i64,
            SeekFrom::Current(d) => cur.checked_add(d).ok_or(Errno::EOVERFLOW)?,
            SeekFrom::End(d) => size.checked_add(d).ok_or(Errno::EOVERFLOW)?,
        };
        if next < 0 {
            return Err(Errno::EINVAL);
        }
        self.offset.store(next as u64, Ordering::Release);
        Ok(next as u64)
    }

    fn stat(&self) -> SysResult<KStat> {
        BlockDevInode {
            ino: self.ino,
            minor: self.minor,
            dev: Arc::clone(&self.dev),
        }
        .stat()
    }

    fn sync(&self) -> SysResult<()> {
        self.dev.flush()
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
