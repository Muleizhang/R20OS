//! Linux `inotify` filesystem event notification subsystem (`FileOps` + `epoll` / `poll`
//! integration + global weak-reference registry wired to `KernelServices::register_fs_notify`).

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock, WaitQueue};
use r20_core::vfs_iface::{FileMode, FileOps, KStat, OpenFlags};

use crate::process::{current_process, next_anon_ino, normalize_path};
use crate::types::{FIONREAD, SIG_BLOCK};

// =============================================================================
// Linux UAPI `inotify` Constants (`include/uapi/linux/inotify.h`)
// =============================================================================

/// `inotify_init1` non-blocking file status flag (`O_NONBLOCK`).
pub const IN_NONBLOCK: u32 = 0o4000;
/// `inotify_init1` close-on-exec descriptor flag (`O_CLOEXEC`).
pub const IN_CLOEXEC: u32 = 0o2000000;

const IN_INIT_VALID_FLAGS: u32 = IN_NONBLOCK | IN_CLOEXEC;

/// Watchable filesystem event mask bits.
pub const IN_ACCESS: u32 = 0x0000_0001;
pub const IN_MODIFY: u32 = 0x0000_0002;
pub const IN_ATTRIB: u32 = 0x0000_0004;
pub const IN_CLOSE_WRITE: u32 = 0x0000_0008;
pub const IN_CLOSE_NOWRITE: u32 = 0x0000_0010;
pub const IN_CLOSE: u32 = IN_CLOSE_WRITE | IN_CLOSE_NOWRITE;
pub const IN_OPEN: u32 = 0x0000_0020;
pub const IN_MOVED_FROM: u32 = 0x0000_0040;
pub const IN_MOVED_TO: u32 = 0x0000_0080;
pub const IN_MOVE: u32 = IN_MOVED_FROM | IN_MOVED_TO;
pub const IN_CREATE: u32 = 0x0000_0100;
pub const IN_DELETE: u32 = 0x0000_0200;
pub const IN_DELETE_SELF: u32 = 0x0000_0400;
pub const IN_MOVE_SELF: u32 = 0x0000_0800;

/// Bitwise union of all watchable `inotify` events.
pub const IN_ALL_EVENTS: u32 = IN_ACCESS
    | IN_MODIFY
    | IN_ATTRIB
    | IN_CLOSE_WRITE
    | IN_CLOSE_NOWRITE
    | IN_OPEN
    | IN_MOVED_FROM
    | IN_MOVED_TO
    | IN_CREATE
    | IN_DELETE
    | IN_DELETE_SELF
    | IN_MOVE_SELF;

/// Events delivered by the kernel regardless of watch mask.
pub const IN_UNMOUNT: u32 = 0x0000_2000;
pub const IN_Q_OVERFLOW: u32 = 0x0000_4000;
pub const IN_IGNORED: u32 = 0x0000_8000;

/// Control flags accepted by `inotify_add_watch` and status flags emitted in events.
pub const IN_ONLYDIR: u32 = 0x0100_0000;
pub const IN_DONT_FOLLOW: u32 = 0x0200_0000;
pub const IN_EXCL_UNLINK: u32 = 0x0400_0000;
pub const IN_MASK_CREATE: u32 = 0x1000_0000;
pub const IN_MASK_ADD: u32 = 0x2000_0000;
pub const IN_ISDIR: u32 = 0x4000_0000;
pub const IN_ONESHOT: u32 = 0x8000_0000;

/// Maximum queued events per `InotifyFile` before queuing `IN_Q_OVERFLOW`.
const MAX_QUEUED_EVENTS: usize = 1024;

// =============================================================================
// Wire Format (`struct inotify_event`, 16-byte header + 4-byte-aligned NUL name)
// =============================================================================

/// Exact 16-byte Linux `struct inotify_event` header.
///
/// Followed on the wire by `len` bytes of NUL-terminated, 4-byte-aligned filename padding
/// (`len == 0` when no filename is associated with the event).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct InotifyEventHeader {
    pub wd: i32,
    pub mask: u32,
    pub cookie: u32,
    pub len: u32,
}

const _: () = assert!(size_of::<InotifyEventHeader>() == 16);

impl InotifyEventHeader {
    /// Decode a 16-byte `InotifyEventHeader` from native-endian bytes.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 16 {
            return None;
        }
        Some(Self {
            wd: i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            mask: u32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            cookie: u32::from_ne_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            len: u32::from_ne_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        })
    }
}

/// Compute the 4-byte-aligned NUL-padded wire length of an event filename.
#[inline]
pub const fn aligned_name_len(name_len: usize) -> usize {
    if name_len == 0 {
        0
    } else {
        (name_len + 1 + 3) & !3
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct QueuedInotifyEvent {
    wd: i32,
    mask: u32,
    cookie: u32,
    name: String,
}

impl QueuedInotifyEvent {
    #[inline]
    fn name_wire_len(&self) -> usize {
        aligned_name_len(self.name.len())
    }

    #[inline]
    fn wire_size(&self) -> usize {
        size_of::<InotifyEventHeader>() + self.name_wire_len()
    }

    /// Encode this event into `dst` (which must have length `>= self.wire_size()`).
    fn encode_into(&self, dst: &mut [u8]) -> usize {
        let padded_name = self.name_wire_len();
        let total = size_of::<InotifyEventHeader>() + padded_name;
        dst[0..4].copy_from_slice(&self.wd.to_ne_bytes());
        dst[4..8].copy_from_slice(&self.mask.to_ne_bytes());
        dst[8..12].copy_from_slice(&self.cookie.to_ne_bytes());
        dst[12..16].copy_from_slice(&(padded_name as u32).to_ne_bytes());
        if padded_name > 0 {
            let nb = self.name.as_bytes();
            dst[16..16 + nb.len()].copy_from_slice(nb);
            dst[16 + nb.len()..total].fill(0);
        }
        total
    }
}

// =============================================================================
// Global Weak-Reference Watcher Registry & VFS Hook
// =============================================================================

/// Global registry of active `InotifyFile` instances via weak references (automatically
/// pruned on drop/close so closed inotify FDs never leak memory).
static INOTIFY_REGISTRY: SpinLock<Vec<Weak<InotifyFile>>> =
    SpinLock::with_rank(Vec::new(), LockRank::File);

/// Monotonic rename cookie generator for paired `IN_MOVED_FROM` / `IN_MOVED_TO` events.
static RENAME_COOKIE: AtomicU32 = AtomicU32::new(1);

/// Return a fresh non-zero rename cookie for pairing `IN_MOVED_FROM` and `IN_MOVED_TO`.
#[inline]
pub fn next_rename_cookie() -> u32 {
    let c = RENAME_COOKIE.fetch_add(1, Ordering::Relaxed);
    if c == 0 {
        RENAME_COOKIE.fetch_add(1, Ordering::Relaxed)
    } else {
        c
    }
}

/// Register [`notify_fs_event`] with `KernelServices::register_fs_notify`.
#[inline]
pub fn register_fs_notify_hook() {
    KernelServices::register_fs_notify(notify_fs_event);
}

/// Broadcast a filesystem event (`parent_path`, `name`, `IN_*` mask) to all matching
/// active `InotifyFile` instances. Registered via `KernelServices::register_fs_notify`.
pub fn notify_fs_event(parent_path: &str, name: &str, mask: u32) {
    notify_fs_event_with_cookie(parent_path, name, mask, 0);
}

/// Broadcast a filesystem event with an explicit rename `cookie` to matching `InotifyFile`s.
pub fn notify_fs_event_with_cookie(parent_path: &str, name: &str, mask: u32, cookie: u32) {
    // Snapshot live strong refs and prune dropped watchers without holding the registry
    // lock across per-instance locks (strict single-lock discipline).
    let targets: Vec<Arc<InotifyFile>> = {
        let mut reg = INOTIFY_REGISTRY.lock();
        if reg.is_empty() {
            return;
        }
        let mut live = Vec::with_capacity(reg.len());
        reg.retain(|w| match w.upgrade() {
            Some(arc) => {
                live.push(arc);
                true
            }
            None => false,
        });
        live
    };

    if targets.is_empty() {
        return;
    }

    let norm_parent = normalize_path("/", parent_path);
    let clean_name = name.trim_matches('/');
    let full_child = if clean_name.is_empty() {
        None
    } else if norm_parent == "/" {
        let mut s = String::with_capacity(1 + clean_name.len());
        s.push('/');
        s.push_str(clean_name);
        Some(s)
    } else {
        let mut s = String::with_capacity(norm_parent.len() + 1 + clean_name.len());
        s.push_str(&norm_parent);
        s.push('/');
        s.push_str(clean_name);
        Some(s)
    };

    for inst in targets {
        inst.deliver_fs_event(&norm_parent, full_child.as_deref(), clean_name, mask, cookie);
    }
    KernelServices::notify_io_event();
}

// =============================================================================
// InotifyFile — `FileOps` implementation
// =============================================================================

#[derive(Clone, Debug)]
struct WatchEntry {
    path: String,
    mask: u32,
}

struct InotifyState {
    next_wd: i32,
    watches: BTreeMap<i32, WatchEntry>,
    path_to_wd: BTreeMap<String, i32>,
    events: VecDeque<QueuedInotifyEvent>,
    queued_bytes: usize,
}

impl InotifyState {
    fn push_event(&mut self, ev: QueuedInotifyEvent) {
        if self.events.len() >= MAX_QUEUED_EVENTS {
            let already_overflow = self
                .events
                .back()
                .is_some_and(|e| (e.mask & IN_Q_OVERFLOW) != 0);
            if !already_overflow {
                let ov = QueuedInotifyEvent {
                    wd: -1,
                    mask: IN_Q_OVERFLOW,
                    cookie: 0,
                    name: String::new(),
                };
                self.queued_bytes += ov.wire_size();
                self.events.push_back(ov);
            }
            return;
        }
        self.queued_bytes += ev.wire_size();
        self.events.push_back(ev);
    }

    fn pop_event(&mut self) -> Option<QueuedInotifyEvent> {
        let ev = self.events.pop_front()?;
        self.queued_bytes = self.queued_bytes.saturating_sub(ev.wire_size());
        Some(ev)
    }
}

/// Linux `inotify` open file description implementing [`FileOps`] and `epoll`/`poll`.
pub struct InotifyFile {
    ino: u64,
    state: SpinLock<InotifyState>,
    waitq: WaitQueue,
    nonblock: AtomicBool,
}

impl InotifyFile {
    /// Create a new `InotifyFile` (`flags` must only contain `IN_NONBLOCK | IN_CLOEXEC`),
    /// register it in the global weak-reference registry, and ensure the VFS notify hook is armed.
    pub fn new(flags: u32) -> SysResult<Arc<Self>> {
        if (flags & !IN_INIT_VALID_FLAGS) != 0 {
            return Err(Errno::EINVAL);
        }
        let inst = Arc::new(Self {
            ino: next_anon_ino(),
            state: SpinLock::with_rank(
                InotifyState {
                    next_wd: 1,
                    watches: BTreeMap::new(),
                    path_to_wd: BTreeMap::new(),
                    events: VecDeque::new(),
                    queued_bytes: 0,
                },
                LockRank::File,
            ),
            waitq: WaitQueue::new(),
            nonblock: AtomicBool::new((flags & IN_NONBLOCK) != 0),
        });
        {
            let mut reg = INOTIFY_REGISTRY.lock();
            reg.retain(|w| w.strong_count() > 0);
            reg.push(Arc::downgrade(&inst));
        }
        register_fs_notify_hook();
        Ok(inst)
    }

    /// Add or update a watch on `path` for events matching `mask`.
    ///
    /// Returns a monotonic positive watch descriptor (`wd >= 1`). If `path` is already watched
    /// by this instance, updates its mask (respecting `IN_MASK_ADD` and `IN_MASK_CREATE`) and
    /// returns the existing `wd`.
    pub fn add_watch(&self, path: &str, mask: u32) -> SysResult<i32> {
        if path.is_empty() {
            return Err(Errno::ENOENT);
        }
        if (mask & IN_ALL_EVENTS) == 0 {
            return Err(Errno::EINVAL);
        }
        if (mask & IN_MASK_ADD) != 0 && (mask & IN_MASK_CREATE) != 0 {
            return Err(Errno::EINVAL);
        }

        let cwd = current_process().cwd.lock().clone();
        let norm_path = normalize_path(&cwd, path);

        // When VFS is active, verify the target exists and enforce IN_ONLYDIR.
        if let Some(vfs) = KernelServices::vfs() {
            let follow = (mask & IN_DONT_FOLLOW) == 0;
            let st = vfs.stat("/", &norm_path, follow)?;
            if (mask & IN_ONLYDIR) != 0 && !FileMode::new(st.st_mode).is_dir() {
                return Err(Errno::ENOTDIR);
            }
        }

        let mut st = self.state.lock();
        if let Some(&existing_wd) = st.path_to_wd.get(&norm_path) {
            if (mask & IN_MASK_CREATE) != 0 {
                return Err(Errno::EEXIST);
            }
            if let Some(entry) = st.watches.get_mut(&existing_wd) {
                if (mask & IN_MASK_ADD) != 0 {
                    entry.mask |= mask & !IN_MASK_ADD;
                } else {
                    entry.mask = mask;
                }
            }
            return Ok(existing_wd);
        }

        let wd = st.next_wd;
        st.next_wd = st.next_wd.checked_add(1).ok_or(Errno::ENOSPC)?;
        st.watches.insert(
            wd,
            WatchEntry {
                path: norm_path.clone(),
                mask,
            },
        );
        st.path_to_wd.insert(norm_path, wd);
        Ok(wd)
    }

    /// Remove watch descriptor `wd` and queue an `IN_IGNORED` notification event.
    pub fn rm_watch(&self, wd: i32) -> SysResult<()> {
        if wd < 1 {
            return Err(Errno::EINVAL);
        }
        let mut st = self.state.lock();
        let entry = st.watches.remove(&wd).ok_or(Errno::EINVAL)?;
        st.path_to_wd.remove(&entry.path);
        st.push_event(QueuedInotifyEvent {
            wd,
            mask: IN_IGNORED,
            cookie: 0,
            name: String::new(),
        });
        drop(st);
        self.waitq.wake_all();
        Ok(())
    }

    /// Return whether `O_NONBLOCK` / `IN_NONBLOCK` is enabled.
    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Relaxed)
    }

    /// Deliver a normalized filesystem event to any matching watches in this instance.
    fn deliver_fs_event(
        &self,
        norm_parent: &str,
        full_child: Option<&str>,
        clean_name: &str,
        mask: u32,
        cookie: u32,
    ) {
        let event_bits = mask & IN_ALL_EVENTS;
        let dir_flag = mask & IN_ISDIR;
        if event_bits == 0 && (mask & IN_UNMOUNT) == 0 {
            return;
        }

        let mut st = self.state.lock();
        if st.watches.is_empty() {
            return;
        }

        let mut oneshot_remove: Vec<i32> = Vec::new();
        let mut to_push: Vec<QueuedInotifyEvent> = Vec::new();

        // 1. Check watch on the parent directory itself (carries child `name`).
        if let Some(&wd) = st.path_to_wd.get(norm_parent) {
            if let Some(w) = st.watches.get(&wd) {
                let matched = (w.mask & event_bits) | (mask & IN_UNMOUNT);
                if matched != 0 {
                    to_push.push(QueuedInotifyEvent {
                        wd,
                        mask: matched | dir_flag,
                        cookie,
                        name: clean_name.to_string(),
                    });
                    if (w.mask & IN_ONESHOT) != 0 {
                        oneshot_remove.push(wd);
                    }
                }
            }
        }

        // 2. Check watch directly on the child path itself (carries empty `name`).
        if let Some(child_path) = full_child {
            if let Some(&wd) = st.path_to_wd.get(child_path) {
                if let Some(w) = st.watches.get(&wd) {
                    let mut self_bits = event_bits;
                    if (event_bits & IN_DELETE) != 0 {
                        self_bits |= IN_DELETE_SELF;
                    }
                    if (event_bits & IN_MOVED_FROM) != 0 {
                        self_bits |= IN_MOVE_SELF;
                    }
                    let matched = (w.mask & self_bits) | (mask & IN_UNMOUNT);
                    if matched != 0 {
                        to_push.push(QueuedInotifyEvent {
                            wd,
                            mask: matched | dir_flag,
                            cookie,
                            name: String::new(),
                        });
                        if (w.mask & IN_ONESHOT) != 0 || (matched & IN_DELETE_SELF) != 0 {
                            oneshot_remove.push(wd);
                        }
                    }
                }
            }
        }

        let mut pushed_any = !to_push.is_empty();
        for ev in to_push {
            st.push_event(ev);
        }

        for wd in oneshot_remove {
            if let Some(entry) = st.watches.remove(&wd) {
                st.path_to_wd.remove(&entry.path);
                st.push_event(QueuedInotifyEvent {
                    wd,
                    mask: IN_IGNORED,
                    cookie: 0,
                    name: String::new(),
                });
                pushed_any = true;
            }
        }
        drop(st);
        if pushed_any {
            self.waitq.wake_all();
        }
    }
}

impl FileOps for InotifyFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        loop {
            {
                let mut st = self.state.lock();
                if let Some(front) = st.events.front() {
                    let first_size = front.wire_size();
                    if buf.len() < first_size {
                        return Err(Errno::EINVAL);
                    }
                    let mut offset = 0usize;
                    while let Some(next_ev) = st.events.front() {
                        let sz = next_ev.wire_size();
                        if offset + sz > buf.len() {
                            break;
                        }
                        if let Some(ev) = st.pop_event() {
                            offset += ev.encode_into(&mut buf[offset..offset + sz]);
                        } else {
                            break;
                        }
                    }
                    return Ok(offset);
                }
            }

            if self.nonblock.load(Ordering::Relaxed) {
                return Err(Errno::EAGAIN);
            }

            let Some(sched) = KernelServices::sched() else {
                return Err(Errno::EAGAIN);
            };
            if let Ok(blocked) = sched.sigprocmask(SIG_BLOCK, None) {
                if !sched.pending_signals().difference(blocked).is_empty() {
                    return Err(Errno::EINTR);
                }
            }
            match sched.sleep_ns(200_000) {
                Ok(()) => {}
                Err(Errno::EINTR) => {
                    if self.state.lock().events.is_empty() {
                        return Err(Errno::EINTR);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        if cmd == FIONREAD {
            let n = self.state.lock().queued_bytes as i32;
            crate::usercopy::write_user_val(VirtAddr::new(arg as u64), &n)?;
            return Ok(0);
        }
        Err(Errno::ENOTTY)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        if !self.state.lock().events.is_empty() {
            (PollEvents::POLLIN | PollEvents::POLLRDNORM) & events
        } else {
            PollEvents::EMPTY
        }
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.waitq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 3,
            st_ino: self.ino,
            st_mode: FileMode::reg(0o600).bits(),
            st_nlink: 1,
            st_blksize: 4096,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        if self.nonblock.load(Ordering::Relaxed) {
            OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK
        } else {
            OpenFlags::O_RDWR
        }
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.nonblock
            .store(flags.is_nonblock(), Ordering::Relaxed);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Downcast a [`FileOps`] reference to [`InotifyFile`] via `as_any()`.
#[inline]
pub fn as_inotify(file: &dyn FileOps) -> Option<&InotifyFile> {
    file.as_any().downcast_ref::<InotifyFile>()
}

/// Create a new `InotifyFile` and allocate a file descriptor in the current process's FD table
/// (`inotify_init` / `inotify_init1` syscall backend).
pub fn create_inotify_fd(flags: u32) -> SysResult<i32> {
    if (flags & !IN_INIT_VALID_FLAGS) != 0 {
        return Err(Errno::EINVAL);
    }
    let cloexec = (flags & IN_CLOEXEC) != 0;
    let file: Arc<dyn FileOps> = InotifyFile::new(flags)?;
    let fd = current_process()
        .fd_table
        .lock()
        .alloc(file, cloexec, None)?;
    Ok(fd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::AbiEpoll;
    use crate::types::{EpollEvent, EPOLL_CTL_ADD};

    fn parse_name(bytes: &[u8]) -> &str {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        core::str::from_utf8(&bytes[..end]).unwrap()
    }

    #[test]
    fn test_inotify_wire_alignment_and_constants() {
        assert_eq!(size_of::<InotifyEventHeader>(), 16);
        assert_eq!(IN_NONBLOCK, 0o4000);
        assert_eq!(IN_CLOEXEC, 0o2000000);
        assert_eq!(IN_MODIFY, 0x2);
        assert_eq!(IN_ATTRIB, 0x4);
        assert_eq!(IN_CLOSE_WRITE, 0x8);
        assert_eq!(IN_MOVED_FROM, 0x40);
        assert_eq!(IN_MOVED_TO, 0x80);
        assert_eq!(IN_CREATE, 0x100);
        assert_eq!(IN_DELETE, 0x200);
        assert_eq!(IN_Q_OVERFLOW, 0x4000);
        assert_eq!(IN_IGNORED, 0x8000);
        assert_eq!(IN_ALL_EVENTS, 0x0fff);

        assert_eq!(aligned_name_len(0), 0);
        assert_eq!(aligned_name_len(1), 4);
        assert_eq!(aligned_name_len(3), 4);
        assert_eq!(aligned_name_len(4), 8);
        assert_eq!(aligned_name_len(7), 8);
        assert_eq!(aligned_name_len(8), 12);
    }

    #[test]
    fn test_inotify_watch_notify_read_rm_and_epoll() {
        assert_eq!(InotifyFile::new(0x1234).err(), Some(Errno::EINVAL));

        let ino = InotifyFile::new(IN_NONBLOCK | IN_CLOEXEC).unwrap();
        assert!(ino.is_nonblock());

        // Empty read -> EAGAIN; poll -> empty.
        let mut buf = [0u8; 256];
        assert_eq!(ino.read(&mut buf), Err(Errno::EAGAIN));
        assert_eq!(ino.poll(PollEvents::POLLIN), PollEvents::EMPTY);

        // Register in epoll.
        let ep = AbiEpoll::new();
        let ino_file: Arc<dyn FileOps> = Arc::clone(&ino) as Arc<dyn FileOps>;
        ep.ctl(
            EPOLL_CTL_ADD,
            9,
            Some(Arc::clone(&ino_file)),
            Some(EpollEvent {
                events: PollEvents::POLLIN.bits(),
                data: 0x1234_5678,
            }),
        )
        .unwrap();
        assert!(ep.poll_once(4).is_empty());

        // Add watch with trailing slash normalization & update existing watch.
        assert_eq!(ino.add_watch("/tmp/ino_watch_test", 0), Err(Errno::EINVAL));
        let wd1 = ino.add_watch("/tmp/ino_watch_test/", IN_CREATE).unwrap();
        assert!(wd1 >= 1);
        let wd1_upd = ino
            .add_watch("/tmp/ino_watch_test", IN_CREATE | IN_DELETE | IN_MODIFY)
            .unwrap();
        assert_eq!(wd1_upd, wd1);
        assert_eq!(
            ino.add_watch("/tmp/ino_watch_test", IN_CREATE | IN_MASK_CREATE),
            Err(Errno::EEXIST)
        );
        let wd2 = ino.add_watch("/run/wayland_ino_test", IN_CREATE).unwrap();
        assert!(wd2 > wd1);

        // Emit via KernelServices::emit_fs_notify (proves hook registration works!).
        KernelServices::emit_fs_notify("/tmp/ino_watch_test", "a", IN_CREATE);
        KernelServices::emit_fs_notify("/tmp/ino_watch_test/", "wayland-0", IN_DELETE);
        // Unmatched event bit (IN_ATTRIB not watched) is filtered out.
        KernelServices::emit_fs_notify("/tmp/ino_watch_test", "ignored", IN_ATTRIB);

        let ready = ep.poll_once(4);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].data, 0x1234_5678);

        // Buffer smaller than first event (16 + 4 = 20B) -> EINVAL without losing event.
        let mut tiny = [0u8; 19];
        assert_eq!(ino.read(&mut tiny), Err(Errno::EINVAL));

        // Read both events in one call and validate exact 4-byte alignment & NUL padding.
        let n = ino.read(&mut buf).unwrap();
        // Event 1: "a" -> len=4 (total 20B); Event 2: "wayland-0" (9B) -> len=12 (total 28B).
        assert_eq!(n, 20 + 28);

        let h1 = InotifyEventHeader::from_bytes(&buf[0..16]).unwrap();
        assert_eq!(h1.wd, wd1);
        assert_eq!(h1.mask, IN_CREATE);
        assert_eq!(h1.cookie, 0);
        assert_eq!(h1.len, 4);
        assert_eq!(parse_name(&buf[16..20]), "a");
        assert_eq!(&buf[17..20], &[0, 0, 0]);

        let h2 = InotifyEventHeader::from_bytes(&buf[20..36]).unwrap();
        assert_eq!(h2.wd, wd1);
        assert_eq!(h2.mask, IN_DELETE);
        assert_eq!(h2.len, 12);
        assert_eq!(parse_name(&buf[36..48]), "wayland-0");
        assert_eq!(&buf[45..48], &[0, 0, 0]);

        // Drained -> EAGAIN & epoll empty.
        assert_eq!(ino.read(&mut buf), Err(Errno::EAGAIN));
        assert!(ep.poll_once(4).is_empty());

        // rm_watch queues IN_IGNORED (len = 0, total 16B).
        ino.rm_watch(wd1).unwrap();
        assert_eq!(ino.rm_watch(wd1), Err(Errno::EINVAL));
        let n2 = ino.read(&mut buf).unwrap();
        assert_eq!(n2, 16);
        let h3 = InotifyEventHeader::from_bytes(&buf[0..16]).unwrap();
        assert_eq!(h3.wd, wd1);
        assert_eq!(h3.mask, IN_IGNORED);
        assert_eq!(h3.len, 0);

        // Subsequent events on removed watch are not delivered.
        notify_fs_event("/tmp/ino_watch_test", "after_rm", IN_CREATE);
        assert_eq!(ino.read(&mut buf), Err(Errno::EAGAIN));
        assert!(as_inotify(ino_file.as_ref()).is_some());
    }

    #[test]
    fn test_inotify_fd_creation_and_self_watch() {
        let fd = create_inotify_fd(IN_NONBLOCK | IN_CLOEXEC).unwrap();
        assert!(fd >= 0);
        let entry = current_process().fd_table.lock().get(fd).unwrap();
        assert!(entry.cloexec);
        let ino = as_inotify(entry.file.as_ref()).unwrap();

        // Watch a specific file directly and deliver IN_MODIFY + IN_DELETE.
        let wd = ino
            .add_watch("/tmp/ino_self_test/seat.conf", IN_MODIFY | IN_DELETE_SELF)
            .unwrap();
        notify_fs_event("/tmp/ino_self_test", "seat.conf", IN_MODIFY);
        let mut buf = [0u8; 64];
        let n = ino.read(&mut buf).unwrap();
        assert_eq!(n, 16);
        let h = InotifyEventHeader::from_bytes(&buf[0..16]).unwrap();
        assert_eq!(h.wd, wd);
        assert_eq!(h.mask, IN_MODIFY);
        assert_eq!(h.len, 0);

        let _ = current_process().fd_table.lock().remove(fd);
    }

    #[test]
    fn test_inotify_oneshot_rename_cookie_overflow_and_weak_prune() {
        let ino = InotifyFile::new(IN_NONBLOCK).unwrap();
        let wd_one = ino.add_watch("/tmp/oneshot_dir", IN_CREATE | IN_ONESHOT).unwrap();
        let wd_mv = ino
            .add_watch("/tmp/mv_dir", IN_MOVED_FROM | IN_MOVED_TO)
            .unwrap();

        // IN_ONESHOT fires once then auto-removes watch and queues IN_IGNORED.
        notify_fs_event("/tmp/oneshot_dir", "hit", IN_CREATE | IN_ISDIR);
        notify_fs_event("/tmp/oneshot_dir", "missed", IN_CREATE);

        let mut buf = [0u8; 128];
        let n = ino.read(&mut buf).unwrap();
        // Event 1: "hit" (3B -> len=4, total 20B) + Event 2: IN_IGNORED (len=0, total 16B).
        assert_eq!(n, 36);
        let h1 = InotifyEventHeader::from_bytes(&buf[0..16]).unwrap();
        assert_eq!(h1.wd, wd_one);
        assert_eq!(h1.mask, IN_CREATE | IN_ISDIR);
        assert_eq!(h1.len, 4);
        assert_eq!(parse_name(&buf[16..20]), "hit");
        let h2 = InotifyEventHeader::from_bytes(&buf[20..36]).unwrap();
        assert_eq!(h2.wd, wd_one);
        assert_eq!(h2.mask, IN_IGNORED);
        assert_eq!(h2.len, 0);

        // Paired rename cookie.
        let cookie = next_rename_cookie();
        assert_ne!(cookie, 0);
        notify_fs_event_with_cookie("/tmp/mv_dir", "old", IN_MOVED_FROM, cookie);
        notify_fs_event_with_cookie("/tmp/mv_dir", "new", IN_MOVED_TO, cookie);

        // Partial read: buffer of 24B fits only first event (20B), leaves 2nd intact.
        let mut small = [0u8; 24];
        assert_eq!(ino.read(&mut small).unwrap(), 20);
        let hm1 = InotifyEventHeader::from_bytes(&small[0..16]).unwrap();
        assert_eq!(hm1.wd, wd_mv);
        assert_eq!(hm1.mask, IN_MOVED_FROM);
        assert_eq!(hm1.cookie, cookie);
        assert_eq!(ino.read(&mut small).unwrap(), 20);
        let hm2 = InotifyEventHeader::from_bytes(&small[0..16]).unwrap();
        assert_eq!(hm2.mask, IN_MOVED_TO);
        assert_eq!(hm2.cookie, cookie);

        // Queue overflow appends a single IN_Q_OVERFLOW with wd == -1.
        for _ in 0..(MAX_QUEUED_EVENTS + 10) {
            notify_fs_event("/tmp/mv_dir", "x", IN_MOVED_TO);
        }
        assert_eq!(ino.state.lock().events.len(), MAX_QUEUED_EVENTS + 1);
        let tail = ino.state.lock().events.back().unwrap().clone();
        assert_eq!(tail.wd, -1);
        assert_eq!(tail.mask, IN_Q_OVERFLOW);

        // Dropping an InotifyFile lets subsequent notifications prune its Weak entry cleanly.
        drop(ino);
        notify_fs_event("/tmp/mv_dir", "after_drop", IN_MOVED_TO);
    }
}
