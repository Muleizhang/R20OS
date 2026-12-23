//! Per-process Linux ABI context: FD table, CWD, credentials, rlimits, epoll, timerfd,
//! eventfd, pipe, memfd, and socket FileOps adapters.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::TrapRegs;
use r20_core::net_iface::SocketOps;
use r20_core::sched_iface::{sig, CloneFlags, Pid, SignalSet, Tid};
use r20_core::services::{KernelServices, ProcInfo};
use r20_core::sync::{CachePadded, LockRank, PollEvents, SpinLock, WaitQueue, WaitToken};
use r20_core::time::{ClockId, Timespec, NSEC_PER_SEC};
use r20_core::vfs_iface::{
    FileMode, FileOps, KStat, OpenFlags, SeekFrom, POLL_HW_DRIVER, POLL_HW_NET,
};

use crate::types::{
    CapUserData, EpollEvent, LinuxFlock, RLimit, SigAltStack, EPOLL_CTL_ADD, EPOLL_CTL_DEL,
    EPOLL_CTL_MOD, F_GETLK, F_OFD_GETLK, F_OFD_SETLK, F_OFD_SETLKW, F_RDLCK, F_SETLKW, F_UNLCK,
    F_WRLCK, LOCK_EX, LOCK_NB, LOCK_SH, LOCK_UN, RLIMIT_AS, RLIMIT_CORE, RLIMIT_CPU, RLIMIT_DATA,
    RLIMIT_FSIZE, RLIMIT_LOCKS, RLIMIT_MEMLOCK, RLIMIT_MSGQUEUE, RLIMIT_NICE, RLIMIT_NOFILE,
    RLIMIT_NPROC, RLIMIT_RSS, RLIMIT_RTPRIO, RLIMIT_RTTIME, RLIMIT_SIGPENDING, RLIMIT_STACK,
    RLIM_INFINITY, RLIM_NLIMITS, SEEK_CUR, SEEK_END, SEEK_SET, TCGETS, TIOCGPGRP, TIOCGWINSZ,
    TIOCSPGRP,
};

/// Drive one pass of network RX/TX + timer progress and driver polling.
#[inline]
pub fn drive_io_poll_once() {
    if let Some(net) = KernelServices::net() {
        net.poll_network();
    }
    KernelServices::poll_drivers();
}

/// Selectively drive ONLY the hardware poll engines requested by watched FDs
/// (`POLL_HW_NET` for inet sockets, `POLL_HW_DRIVER` for evdev/serial).
#[inline]
pub fn drive_io_poll_flags(hw_flags: u8) {
    if (hw_flags & POLL_HW_NET) != 0 {
        if let Some(net) = KernelServices::net() {
            net.poll_network();
        }
    }
    if (hw_flags & POLL_HW_DRIVER) != 0 {
        KernelServices::poll_drivers();
    }
}

/// Monotonic fallback counter when HAL ticks are unavailable (e.g. unit tests without mock HAL).
static FALLBACK_CLOCK_NS: AtomicU64 = AtomicU64::new(1_000_000_000);
/// Global monotonic inode generator for anonymous ABI file objects (pipes, eventfd, epoll, memfd).
static NEXT_ANON_INO: AtomicU64 = AtomicU64::new(0x1000_0000);

#[inline]
pub fn next_anon_ino() -> u64 {
    NEXT_ANON_INO.fetch_add(1, Ordering::Relaxed)
}

/// Read current kernel clock (`ClockId`) in nanoseconds since boot or Unix epoch.
pub fn current_clock_timespec(clock: ClockId) -> Timespec {
    if let Some(hal) = KernelServices::hal() {
        let ticks = hal.ticks();
        let freq = hal.ticks_per_sec();
        let vdso = KernelServices::vdso_data().read();
        let ts = match clock {
            ClockId::Realtime | ClockId::RealtimeCoarse => {
                if vdso.real_sec != 0 || vdso.freq_hz != 0 {
                    vdso.read_realtime(ticks)
                } else if freq > 0 {
                    let ns = ((ticks as u128 * NSEC_PER_SEC as u128) / freq as u128) as u64;
                    Timespec::from_nanos(ns)
                } else {
                    Timespec::ZERO
                }
            }
            _ => {
                if vdso.freq_hz != 0 {
                    vdso.read_monotonic(ticks)
                } else if freq > 0 {
                    let ns = ((ticks as u128 * NSEC_PER_SEC as u128) / freq as u128) as u64;
                    Timespec::from_nanos(ns)
                } else {
                    Timespec::ZERO
                }
            }
        };
        return ts;
    }
    let ns = FALLBACK_CLOCK_NS.fetch_add(1_000, Ordering::Relaxed);
    Timespec::from_nanos(ns)
}

/// Return current monotonic time in nanoseconds.
#[inline]
pub fn monotonic_now_ns() -> u64 {
    current_clock_timespec(ClockId::Monotonic).to_nanos()
}

/// Return current PID from `SchedOps` (or `1` if scheduler is not registered yet).
#[inline]
pub fn current_pid() -> Pid {
    KernelServices::sched().map(|s| s.current_pid()).unwrap_or(1)
}

/// Return current TID from `SchedOps` (or `1` if scheduler is not registered yet).
#[inline]
pub fn current_tid() -> Tid {
    KernelServices::sched().map(|s| s.current_tid()).unwrap_or(1)
}

// =============================================================================
// SocketFdAdapter — preserves `Arc<dyn SocketOps>` across `Arc<dyn FileOps>` & SCM_RIGHTS
// =============================================================================

/// Wrapper implementing [`FileOps`] for any [`SocketOps`] so that sockets can travel through
/// generic `Arc<dyn FileOps>` channels (including `AF_UNIX SCM_RIGHTS`) and still be downcast
/// back to `Arc<dyn SocketOps>` in socket syscalls.
pub struct SocketFdAdapter {
    pub inner: Arc<dyn SocketOps>,
}

impl SocketFdAdapter {
    #[inline]
    pub fn new(sock: Arc<dyn SocketOps>) -> Arc<Self> {
        Arc::new(Self { inner: sock })
    }

    #[inline]
    pub fn extract(file: &Arc<dyn FileOps>) -> Option<Arc<dyn SocketOps>> {
        file.as_any()
            .downcast_ref::<Self>()
            .map(|a| Arc::clone(&a.inner))
    }
}

impl FileOps for SocketFdAdapter {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.inner.read(buf)
    }
    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.inner.write(buf)
    }
    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.inner.ioctl(cmd, arg)
    }
    fn poll(&self, events: PollEvents) -> PollEvents {
        self.inner.poll(events)
    }
    fn poll_event_gen(&self) -> u64 {
        self.inner.poll_event_gen()
    }
    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.inner.subscribe_poll(wq)
    }
    fn hw_poll_flags(&self) -> u8 {
        self.inner.hw_poll_flags()
    }
    fn next_poll_deadline_ns(&self) -> Option<u64> {
        self.inner.next_poll_deadline_ns()
    }
    fn stat(&self) -> SysResult<KStat> {
        self.inner.stat()
    }
    fn sync(&self) -> SysResult<()> {
        self.inner.sync()
    }
    fn flags(&self) -> OpenFlags {
        self.inner.flags()
    }
    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.inner.set_flags(flags)
    }
    fn as_socket(&self) -> Option<&dyn SocketOps> {
        Some(self.inner.as_ref())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// =============================================================================
// ConsoleFile — default stdio FileOps backed by HAL serial / char device
// =============================================================================

pub struct ConsoleFile {
    ino: u64,
    flags: AtomicU32,
}

impl ConsoleFile {
    pub fn new(flags: OpenFlags) -> Arc<Self> {
        Arc::new(Self {
            ino: next_anon_ino(),
            flags: AtomicU32::new(flags.bits()),
        })
    }
}

impl FileOps for ConsoleFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if let Some(ch_dev) = KernelServices::char_device_by_name("console") {
            return ch_dev.read(buf);
        }
        if let Some(hal) = KernelServices::hal() {
            let mut n = 0;
            while n < buf.len() {
                if let Some(b) = hal.console_getc() {
                    buf[n] = b;
                    n += 1;
                    if b == b'\n' || b == b'\r' {
                        break;
                    }
                } else if n > 0 || OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
                    break;
                } else if let Some(sched) = KernelServices::sched() {
                    sched.yield_now();
                } else {
                    break;
                }
            }
            if n == 0 && OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
                return Err(Errno::EAGAIN);
            }
            return Ok(n);
        }
        Ok(0)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if let Some(ch_dev) = KernelServices::char_device_by_name("console") {
            return ch_dev.write(buf);
        }
        if let Some(hal) = KernelServices::hal() {
            hal.console_write(buf);
        }
        Ok(buf.len())
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        if let Some(ch_dev) = KernelServices::char_device_by_name("console") {
            if let Ok(r) = ch_dev.ioctl(cmd, arg) {
                return Ok(r);
            }
        }
        match cmd {
            TCGETS => {
                // Minimal termios struct (36 bytes on x86_64/asm-generic)
                let zeros = [0u8; 36];
                crate::usercopy::copy_to_user(VirtAddr::new(arg as u64), &zeros)?;
                Ok(0)
            }
            TIOCGWINSZ => {
                // struct winsize { u16 ws_row, ws_col, ws_xpixel, ws_ypixel }
                let mut bytes = [0u8; 8];
                bytes[0..2].copy_from_slice(&25u16.to_ne_bytes());
                bytes[2..4].copy_from_slice(&80u16.to_ne_bytes());
                crate::usercopy::copy_to_user(VirtAddr::new(arg as u64), &bytes)?;
                Ok(0)
            }
            TIOCGPGRP => {
                let pgrp = KernelServices::sched()
                    .map(|s| s.current_pgid())
                    .unwrap_or(1);
                crate::usercopy::write_user_val(VirtAddr::new(arg as u64), &pgrp)?;
                Ok(0)
            }
            TIOCSPGRP => Ok(0),
            _ => Err(Errno::ENOTTY),
        }
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let mut ready = PollEvents::POLLOUT;
        if let Some(ch_dev) = KernelServices::char_device_by_name("console") {
            return ch_dev.poll(events);
        }
        ready &= events;
        ready
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 1,
            st_ino: self.ino,
            st_mode: FileMode::chr(0o620).bits(),
            st_nlink: 1,
            st_rdev: (5 << 8) | 1,
            st_blksize: 4096,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Relaxed);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Default Linux pipe buffer capacity (64 KiB).
pub const DEFAULT_PIPE_CAPACITY: usize = 65536;

#[cfg(test)]
pub use crate::test_fallbacks::{
    create_abi_pipe, AbiEventFd, AbiMemFd, AbiPipeRead, AbiPipeWrite, AbiTimerFd,
};

// =============================================================================
// AbiEpoll — full Linux epoll (LT, EPOLLET, EPOLLONESHOT) implementation
// =============================================================================

#[derive(Clone)]
struct EpollInterest {
    fd: i32,
    file: Arc<dyn FileOps>,
    events: PollEvents,
    data: u64,
    /// Last observed ready mask for `EPOLLET` edge detection.
    last_ready: PollEvents,
    /// Last observed readable byte count for `EPOLLET` new-arrival edge detection on partial reads.
    last_readable: usize,
    /// Monotonic edge sequence counter incremented on every delivered `EPOLLET` edge.
    /// Last observed monotonic event generation (`FileOps::poll_event_gen`) for `EPOLLET`.
    last_event_gen: u64,
    edge_seq: u64,
    /// Armed state for `EPOLLONESHOT` (disarmed once delivered until `EPOLL_CTL_MOD`).
    armed: bool,
    /// True if `file.subscribe_poll(&self.wake_wq)` succeeded (native targeted wakeups).
    subscribed: bool,
}

#[inline]
fn readable_bytes_hint(file: &Arc<dyn FileOps>) -> usize {
    if let Some(sock) = file.as_socket() {
        return sock.readable_bytes();
    }
    if let Some(sock) = SocketFdAdapter::extract(file) {
        return sock.readable_bytes();
    }
    #[cfg(test)]
    if let Some(pipe) = file.as_any().downcast_ref::<AbiPipeRead>() {
        return pipe.available();
    }
    0
}

/// Cached immutable snapshot of armed `epoll` interests + precomputed wait metadata.
/// Rebuilt lazily only on `EPOLL_CTL_*` or `EPOLLET`/`EPOLLONESHOT` state changes, turning
/// every `epoll_wait` over 100+ FDs from O(N) `Arc::clone`/heap allocs into 1 `Arc::clone`.
struct EpollSnapshot {
    items: Vec<EpollInterest>,
    hw_flags: u8,
    all_subscribed: bool,
    has_deadlines: bool,
}

struct EpollState {
    map: BTreeMap<i32, EpollInterest>,
    rev: u64,
    cached: Option<Arc<EpollSnapshot>>,
}

pub struct AbiEpoll {
    ino: u64,
    state: SpinLock<EpollState>,
    wake_wq: Arc<WaitQueue>,
    scan_cursor: AtomicUsize,
}

impl AbiEpoll {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            ino: next_anon_ino(),
            state: SpinLock::with_rank(
                EpollState {
                    map: BTreeMap::new(),
                    rev: 0,
                    cached: None,
                },
                LockRank::File,
            ),
            wake_wq: Arc::new(WaitQueue::new()),
            scan_cursor: AtomicUsize::new(0),
        })
    }

    pub fn ctl(&self, op: i32, fd: i32, file: Option<Arc<dyn FileOps>>, ev: Option<EpollEvent>) -> SysResult<()> {
        match op {
            EPOLL_CTL_ADD => {
                let file = file.ok_or(Errno::EBADF)?;
                let ev = ev.ok_or(Errno::EFAULT)?;
                let mask = PollEvents::from_bits_truncate(ev.events)
                    | PollEvents::POLLERR
                    | PollEvents::POLLHUP;
                // Subscribe outside `self.state` lock to preserve strict LockRank!
                let subscribed = file.subscribe_poll(&self.wake_wq);
                let mut st = self.state.lock();
                if st.map.contains_key(&fd) {
                    return Err(Errno::EEXIST);
                }
                st.map.insert(
                    fd,
                    EpollInterest {
                        fd,
                        file,
                        events: mask,
                        data: ev.data,
                        last_ready: PollEvents::EMPTY,
                        last_readable: 0,
                        last_event_gen: 0,
                        edge_seq: 0,
                        armed: true,
                        subscribed,
                    },
                );
                st.rev = st.rev.wrapping_add(1);
                st.cached = None;
                Ok(())
            }
            EPOLL_CTL_MOD => {
                let ev = ev.ok_or(Errno::EFAULT)?;
                let sub_new = file.as_ref().map(|f| f.subscribe_poll(&self.wake_wq));
                let mut st = self.state.lock();
                let entry = st.map.get_mut(&fd).ok_or(Errno::ENOENT)?;
                if let Some(f) = file {
                    entry.file = f;
                    entry.subscribed = sub_new.unwrap_or(false);
                }
                entry.events = PollEvents::from_bits_truncate(ev.events)
                    | PollEvents::POLLERR
                    | PollEvents::POLLHUP;
                entry.data = ev.data;
                entry.last_ready = PollEvents::EMPTY;
                entry.last_readable = 0;
                entry.last_event_gen = 0;
                entry.armed = true;
                st.rev = st.rev.wrapping_add(1);
                st.cached = None;
                Ok(())
            }
            EPOLL_CTL_DEL => {
                let mut st = self.state.lock();
                st.map.remove(&fd).ok_or(Errno::ENOENT)?;
                st.rev = st.rev.wrapping_add(1);
                st.cached = None;
                Ok(())
            }
            _ => Err(Errno::EINVAL),
        }
    }

    /// Return a cached `Arc<EpollSnapshot>` of armed interests + wait metadata with 1 `Arc::clone`.
    fn snapshot(&self) -> Arc<EpollSnapshot> {
        let (rev, items) = {
            let st = self.state.lock();
            if let Some(ref snap) = st.cached {
                return Arc::clone(snap);
            }
            let items: Vec<EpollInterest> =
                st.map.values().filter(|e| e.armed).cloned().collect();
            (st.rev, items)
        };
        // Probe child `FileOps` metadata outside `self.state` lock (safe for nested epoll).
        let mut hw_flags = 0u8;
        let mut all_subscribed = true;
        let mut has_deadlines = false;
        for item in &items {
            if !item.subscribed {
                all_subscribed = false;
            }
            hw_flags |= item.file.hw_poll_flags();
            if item.file.next_poll_deadline_ns().is_some() {
                has_deadlines = true;
            }
        }
        let snap = Arc::new(EpollSnapshot {
            items,
            hw_flags,
            all_subscribed,
            has_deadlines,
        });
        let mut st = self.state.lock();
        if st.rev == rev && st.cached.is_none() {
            st.cached = Some(Arc::clone(&snap));
        }
        snap
    }

    /// Collect `(hw_poll_flags, all_subscribed, min_timer_deadline_ns)` from `snap` in O(1)
    /// unless a watched FD carries a dynamic timer deadline (e.g. timerfd / DRM VBlank).
    #[inline]
    fn snap_wait_meta(snap: &EpollSnapshot) -> (u8, bool, Option<u64>) {
        let min_deadline = if snap.has_deadlines {
            let mut best: Option<u64> = None;
            for item in &snap.items {
                if let Some(d) = item.file.next_poll_deadline_ns() {
                    best = Some(best.map_or(d, |cur| cur.min(d)));
                }
            }
            best
        } else {
            None
        };
        (snap.hw_flags, snap.all_subscribed, min_deadline)
    }

    /// Scan armed interests in `snap` into `out`, rotating start index to `scan_cursor` so
    /// active FDs are hit immediately and returning early once `out` is filled.
    fn poll_snap_into(&self, snap: &EpollSnapshot, out: &mut [(PollEvents, u64)]) -> usize {
        let maxevents = out.len();
        let n_items = snap.items.len();
        if maxevents == 0 || n_items == 0 {
            return 0;
        }

        let mut ready_count = 0usize;
        // (fd, new_ready, new_readable, new_event_gen, stay_armed, triggered)
        let mut fast_updates: [(i32, PollEvents, usize, u64, bool, bool); 8] =
            [(0, PollEvents::EMPTY, 0, 0, false, false); 8];
        let mut fast_upd_len = 0usize;
        let mut heap_updates: Vec<(i32, PollEvents, usize, u64, bool, bool)> = Vec::new();

        let query_mask = (PollEvents::POLLIN
            | PollEvents::POLLPRI
            | PollEvents::POLLOUT
            | PollEvents::POLLERR
            | PollEvents::POLLHUP
            | PollEvents::POLLRDNORM
            | PollEvents::POLLWRNORM
            | PollEvents::POLLRDHUP)
            .bits();

        let start = self.scan_cursor.load(Ordering::Relaxed) % n_items;
        let mut first_hit_idx: Option<usize> = None;

        for step in 0..n_items {
            let idx = (start + step) % n_items;
            let item = &snap.items[idx];
            let query = item.events & PollEvents::from_bits_truncate(query_mask);
            let cur = item.file.poll(query) & (query | PollEvents::POLLERR | PollEvents::POLLHUP);
            let is_et = item.events.contains(PollEvents::EPOLLET);
            let is_oneshot = item.events.contains(PollEvents::EPOLLONESHOT);
            let cur_gen = if is_et { item.file.poll_event_gen() } else { 0 };
            let cur_readable = if is_et && cur.contains(PollEvents::POLLIN) {
                readable_bytes_hint(&item.file)
            } else {
                0
            };

            let trigger = if is_et {
                let bit_edges = PollEvents::from_bits_truncate(cur.bits() & !item.last_ready.bits());
                let data_edge = if cur.contains(PollEvents::POLLIN)
                    && ((cur_gen != 0 && cur_gen != item.last_event_gen)
                        || cur_readable > item.last_readable)
                {
                    PollEvents::POLLIN
                } else {
                    PollEvents::EMPTY
                };
                bit_edges | data_edge
            } else {
                cur
            };

            if !trigger.is_empty() {
                if first_hit_idx.is_none() {
                    first_hit_idx = Some(idx);
                }
                out[ready_count] = (cur, item.data);
                ready_count += 1;
                if is_et || is_oneshot {
                    let upd = (item.fd, cur, cur_readable, cur_gen, !is_oneshot, true);
                    if fast_upd_len < 8 {
                        fast_updates[fast_upd_len] = upd;
                        fast_upd_len += 1;
                    } else {
                        heap_updates.push(upd);
                    }
                }
                if ready_count >= maxevents {
                    break;
                }
            } else if is_et
                && (cur != item.last_ready
                    || cur_readable != item.last_readable
                    || cur_gen != item.last_event_gen)
            {
                let upd = (item.fd, cur, cur_readable, cur_gen, true, false);
                if fast_upd_len < 8 {
                    fast_updates[fast_upd_len] = upd;
                    fast_upd_len += 1;
                } else {
                    heap_updates.push(upd);
                }
            }
        }

        if let Some(hit) = first_hit_idx {
            if hit != start {
                self.scan_cursor.store(hit, Ordering::Relaxed);
            }
        }

        if fast_upd_len > 0 || !heap_updates.is_empty() {
            let mut st = self.state.lock();
            for &(fd, new_ready, new_readable, new_gen, stay_armed, triggered) in
                fast_updates.iter().take(fast_upd_len)
            {
                if let Some(entry) = st.map.get_mut(&fd) {
                    entry.last_ready = new_ready;
                    entry.last_readable = new_readable;
                    entry.last_event_gen = new_gen;
                    entry.armed = stay_armed;
                    if triggered {
                        entry.edge_seq = entry.edge_seq.wrapping_add(1);
                    }
                }
            }
            for (fd, new_ready, new_readable, new_gen, stay_armed, triggered) in heap_updates {
                if let Some(entry) = st.map.get_mut(&fd) {
                    entry.last_ready = new_ready;
                    entry.last_readable = new_readable;
                    entry.last_event_gen = new_gen;
                    entry.armed = stay_armed;
                    if triggered {
                        entry.edge_seq = entry.edge_seq.wrapping_add(1);
                    }
                }
            }
            st.rev = st.rev.wrapping_add(1);
            st.cached = None;
        }

        ready_count
    }

    /// Scan all registered FDs into `out`, returning count written.
    pub fn poll_into(&self, out: &mut [(PollEvents, u64)]) -> usize {
        let snap = self.snapshot();
        self.poll_snap_into(&snap, out)
    }

    /// Non-consuming readiness probe for nested `epoll` (`FileOps::poll` on an `AbiEpoll`).
    /// Never mutates `EPOLLET` edge latches or disarms `EPOLLONESHOT` interests, so the inner
    /// `epoll_wait` still observes every pending edge when the outer epoll wakes up (e.g.
    /// `libinput`'s internal epoll fd watched inside `wl_event_loop`'s epoll fd).
    fn has_ready_events(&self) -> bool {
        let snap = self.snapshot();
        let query_mask = (PollEvents::POLLIN
            | PollEvents::POLLPRI
            | PollEvents::POLLOUT
            | PollEvents::POLLERR
            | PollEvents::POLLHUP
            | PollEvents::POLLRDNORM
            | PollEvents::POLLWRNORM
            | PollEvents::POLLRDHUP)
            .bits();
        snap.items.iter().any(|item| {
            let query = item.events & PollEvents::from_bits_truncate(query_mask);
            let cur = item.file.poll(query) & (query | PollEvents::POLLERR | PollEvents::POLLHUP);
            if item.events.contains(PollEvents::EPOLLET) {
                let bit_edges = cur.bits() & !item.last_ready.bits();
                if bit_edges != 0 {
                    return true;
                }
                let cur_gen = item.file.poll_event_gen();
                if cur.contains(PollEvents::POLLIN)
                    && ((cur_gen != 0 && cur_gen != item.last_event_gen)
                        || readable_bytes_hint(&item.file) > item.last_readable)
                {
                    return true;
                }
                false
            } else {
                !cur.is_empty()
            }
        })
    }

    pub fn poll_once(&self, maxevents: usize) -> Vec<EpollEvent> {
        let mut buf = vec![(PollEvents::EMPTY, 0u64); maxevents];
        let n = self.poll_into(&mut buf);
        buf.into_iter()
            .take(n)
            .map(|(ev, data)| EpollEvent {
                events: ev.bits(),
                data,
            })
            .collect()
    }
}

impl FileOps for AbiEpoll {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }
    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }
    fn poll(&self, events: PollEvents) -> PollEvents {
        if events.contains(PollEvents::POLLIN) && self.has_ready_events() {
            PollEvents::POLLIN
        } else {
            PollEvents::EMPTY
        }
    }
    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.wake_wq.subscribe(wq);
        true
    }
    fn hw_poll_flags(&self) -> u8 {
        self.snapshot().hw_flags
    }
    fn next_poll_deadline_ns(&self) -> Option<u64> {
        let snap = self.snapshot();
        Self::snap_wait_meta(&snap).2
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
    fn epoll_ctl(
        &self,
        op: i32,
        fd: i32,
        file: Option<Arc<dyn FileOps>>,
        events: PollEvents,
        data: u64,
    ) -> SysResult<()> {
        self.ctl(
            op,
            fd,
            file,
            Some(EpollEvent {
                events: events.bits(),
                data,
            }),
        )
    }
    fn epoll_wait(&self, out: &mut [(PollEvents, u64)], timeout_ms: i32) -> SysResult<usize> {
        let maxevents = out.len();
        if maxevents == 0 {
            return Ok(0);
        }
        let deadline = if timeout_ms < 0 {
            u64::MAX
        } else {
            monotonic_now_ns().saturating_add((timeout_ms as u64).saturating_mul(1_000_000))
        };
        let wait_start = monotonic_now_ns();
        let mut net_fast_polls: u32 = 0;
        let mut idle_parks: u32 = 0;
        loop {
            r20_core::perf::inc(&r20_core::perf::PERF.epoll_loops);
            let snap = self.snapshot();
            let n = self.poll_snap_into(&snap, out);
            if n > 0 {
                return Ok(n);
            }
            let (hw_flags, all_subscribed, timer_deadline) = Self::snap_wait_meta(&snap);
            if hw_flags != 0 {
                drive_io_poll_flags(hw_flags);
                let n = self.poll_snap_into(&snap, out);
                if n > 0 {
                    return Ok(n);
                }
            }
            r20_core::perf::inc(&r20_core::perf::PERF.epoll_empty_loops);
            let now = monotonic_now_ns();
            if timeout_ms == 0 || now >= deadline {
                return Ok(0);
            }
            let Some(sched) = KernelServices::sched() else {
                return Ok(0);
            };
            // Adaptive NAPI-style low-latency poll window (~200 us) for active network sockets
            // before parking, eliminating 1-2 ms timer-tick stalls during SLIRP/TLS downloads.
            if (hw_flags & POLL_HW_NET) != 0
                && now.saturating_sub(wait_start) < 200_000
                && net_fast_polls < 64
            {
                net_fast_polls += 1;
                if (net_fast_polls & 7) == 0 {
                    sched.yield_now();
                } else {
                    core::hint::spin_loop();
                }
                continue;
            }
            let wq: &WaitQueue = if all_subscribed {
                &self.wake_wq
            } else {
                KernelServices::io_event_waitq()
            };
            let task_id = sched.current_task_id();
            let task_wake_seq = sched.current_wake_seq();
            let q_token = wq.prepare_wait(task_id);
            // Re-probe after queueing on `wq` to close any lost-wakeup window.
            let n2 = self.poll_snap_into(&snap, out);
            if n2 > 0 {
                wq.finish_wait(q_token);
                return Ok(n2);
            }
            if wq.is_token_woken(q_token) {
                wq.finish_wait(q_token);
                continue;
            }
            let eff_deadline = match timer_deadline {
                Some(td) => deadline.min(td),
                None => deadline,
            };
            let max_quantum = if (hw_flags & POLL_HW_NET) != 0 {
                idle_parks = idle_parks.saturating_add(1);
                if idle_parks <= 4 { 250_000 } else { 1_000_000 }
            } else if hw_flags != 0 || !all_subscribed {
                2_000_000
            } else {
                500_000_000
            };
            let rem = eff_deadline
                .saturating_sub(monotonic_now_ns())
                .min(max_quantum);
            if rem == 0 {
                wq.finish_wait(q_token);
                continue;
            }
            let park_token = WaitToken {
                task_id,
                wait_seq: if task_wake_seq != 0 {
                    task_wake_seq
                } else {
                    q_token.wait_seq
                },
            };
            let res = sched.park_task_timeout(park_token, rem);
            wq.finish_wait(q_token);
            res?;
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// =============================================================================
// Per-process File Descriptor Table (`FdTable`) — O(1) fast array for FDs 0..32
// =============================================================================

const FAST_FD_COUNT: usize = 32;

#[derive(Clone)]
pub struct FdEntry {
    pub file: Arc<dyn FileOps>,
    pub cloexec: bool,
    pub path: Option<Arc<str>>,
    pub dir_offset: usize,
}

#[derive(Clone)]
pub struct FdTable {
    fast: [Option<FdEntry>; FAST_FD_COUNT],
    overflow: BTreeMap<i32, FdEntry>,
    limit: usize,
}

impl FdTable {
    pub fn new(limit: usize) -> Self {
        Self {
            fast: core::array::from_fn(|_| None),
            overflow: BTreeMap::new(),
            limit,
        }
    }

    pub fn with_stdio() -> Self {
        let mut t = Self::new(1024);
        let stdin = ConsoleFile::new(OpenFlags::O_RDONLY);
        let stdout = ConsoleFile::new(OpenFlags::O_WRONLY);
        let stderr = ConsoleFile::new(OpenFlags::O_WRONLY);
        let console_path: Arc<str> = Arc::from("/dev/console");
        t.fast[0] = Some(FdEntry {
            file: stdin,
            cloexec: false,
            path: Some(Arc::clone(&console_path)),
            dir_offset: 0,
        });
        t.fast[1] = Some(FdEntry {
            file: stdout,
            cloexec: false,
            path: Some(Arc::clone(&console_path)),
            dir_offset: 0,
        });
        t.fast[2] = Some(FdEntry {
            file: stderr,
            cloexec: false,
            path: Some(console_path),
            dir_offset: 0,
        });
        t
    }

    pub fn set_limit(&mut self, limit: usize) {
        self.limit = limit.max(3);
    }

    #[inline]
    pub fn get_ref(&self, fd: i32) -> Option<&FdEntry> {
        if fd < 0 {
            return None;
        }
        let u = fd as usize;
        if u < FAST_FD_COUNT {
            self.fast[u].as_ref()
        } else {
            self.overflow.get(&fd)
        }
    }

    #[inline]
    pub fn get(&self, fd: i32) -> Option<FdEntry> {
        self.get_ref(fd).cloned()
    }

    #[inline]
    pub fn get_file(&self, fd: i32) -> SysResult<Arc<dyn FileOps>> {
        self.get_ref(fd)
            .map(|e| Arc::clone(&e.file))
            .ok_or(Errno::EBADF)
    }

    /// Look up two FDs in a single lock acquisition (hot path for `splice`/`sendfile`/`tee`).
    #[inline]
    pub fn get_two_files(&self, fd1: i32, fd2: i32) -> SysResult<(Arc<dyn FileOps>, Arc<dyn FileOps>)> {
        Ok((self.get_file(fd1)?, self.get_file(fd2)?))
    }

    /// Allocate the lowest available FD `>= min_fd`.
    pub fn alloc_from(
        &mut self,
        min_fd: i32,
        file: Arc<dyn FileOps>,
        cloexec: bool,
        path: Option<Arc<str>>,
    ) -> SysResult<i32> {
        if min_fd < 0 {
            return Err(Errno::EINVAL);
        }
        let max_fd = self.limit as i32;
        let start = min_fd as usize;
        let fast_end = FAST_FD_COUNT.min(self.limit);
        for u in start..fast_end {
            if self.fast[u].is_none() {
                self.fast[u] = Some(FdEntry {
                    file,
                    cloexec,
                    path,
                    dir_offset: 0,
                });
                return Ok(u as i32);
            }
        }
        let overflow_start = min_fd.max(FAST_FD_COUNT as i32);
        for fd in overflow_start..max_fd {
            if !self.overflow.contains_key(&fd) {
                self.overflow.insert(
                    fd,
                    FdEntry {
                        file,
                        cloexec,
                        path,
                        dir_offset: 0,
                    },
                );
                return Ok(fd);
            }
        }
        Err(Errno::EMFILE)
    }

    #[inline]
    pub fn alloc(&mut self, file: Arc<dyn FileOps>, cloexec: bool, path: Option<Arc<str>>) -> SysResult<i32> {
        self.alloc_from(0, file, cloexec, path)
    }

    pub fn insert_at(&mut self, fd: i32, entry: FdEntry) -> SysResult<()> {
        if fd < 0 || (fd as usize) >= self.limit {
            return Err(Errno::EBADF);
        }
        let u = fd as usize;
        if u < FAST_FD_COUNT {
            self.fast[u] = Some(entry);
        } else {
            self.overflow.insert(fd, entry);
        }
        Ok(())
    }

    pub fn remove(&mut self, fd: i32) -> SysResult<FdEntry> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let u = fd as usize;
        if u < FAST_FD_COUNT {
            self.fast[u].take().ok_or(Errno::EBADF)
        } else {
            self.overflow.remove(&fd).ok_or(Errno::EBADF)
        }
    }

    pub fn set_cloexec(&mut self, fd: i32, cloexec: bool) -> SysResult<()> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let u = fd as usize;
        if u < FAST_FD_COUNT {
            let entry = self.fast[u].as_mut().ok_or(Errno::EBADF)?;
            entry.cloexec = cloexec;
        } else {
            let entry = self.overflow.get_mut(&fd).ok_or(Errno::EBADF)?;
            entry.cloexec = cloexec;
        }
        Ok(())
    }

    pub fn set_dir_offset(&mut self, fd: i32, off: usize) -> SysResult<()> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let u = fd as usize;
        if u < FAST_FD_COUNT {
            let entry = self.fast[u].as_mut().ok_or(Errno::EBADF)?;
            entry.dir_offset = off;
        } else {
            let entry = self.overflow.get_mut(&fd).ok_or(Errno::EBADF)?;
            entry.dir_offset = off;
        }
        Ok(())
    }

    pub fn close_on_exec(&mut self) {
        for slot in self.fast.iter_mut() {
            if slot.as_ref().is_some_and(|e| e.cloexec) {
                *slot = None;
            }
        }
        self.overflow.retain(|_, entry| !entry.cloexec);
    }

    pub fn close_range(&mut self, first: u32, last: u32, cloexec_only: bool) {
        for (i, slot) in self.fast.iter_mut().enumerate() {
            let ufd = i as u32;
            if ufd >= first && ufd <= last {
                if cloexec_only {
                    if let Some(entry) = slot.as_mut() {
                        entry.cloexec = true;
                    }
                } else {
                    *slot = None;
                }
            }
        }
        if cloexec_only {
            for (&fd, entry) in self.overflow.iter_mut() {
                let ufd = fd as u32;
                if ufd >= first && ufd <= last {
                    entry.cloexec = true;
                }
            }
        } else {
            self.overflow.retain(|&fd, _| {
                let ufd = fd as u32;
                ufd < first || ufd > last
            });
        }
    }

    /// Snapshot all currently open `(fd, target_label)` pairs for `/proc/<pid>/fd`.
    pub fn list_fds(&self) -> Vec<(i32, String)> {
        let mut out = Vec::new();
        for (idx, slot) in self.fast.iter().enumerate() {
            if let Some(entry) = slot {
                out.push((
                    idx as i32,
                    describe_fd_target(&entry.file, entry.path.as_deref()),
                ));
            }
        }
        for (&fd, entry) in &self.overflow {
            out.push((fd, describe_fd_target(&entry.file, entry.path.as_deref())));
        }
        out
    }
}

fn describe_fd_target(file: &Arc<dyn FileOps>, path: Option<&str>) -> String {
    if let Some(p) = path {
        if !p.is_empty() {
            return String::from(p);
        }
    }
    let st = file.stat().ok();
    let ino = st.map(|s| s.st_ino).unwrap_or(0);
    if let Some(s) = st {
        if (s.st_mode & FileMode::S_IFMT) == FileMode::S_IFCHR {
            let major = (((s.st_rdev >> 8) & 0xfff) | ((s.st_rdev >> 32) & !0xfff)) as u32;
            let minor = ((s.st_rdev & 0xff) | ((s.st_rdev >> 12) & !0xff)) as u32;
            match (major, minor) {
                (136, m) => return format!("/dev/pts/{}", m),
                (5, 1) => return String::from("/dev/console"),
                (5, 2) => return String::from("/dev/ptmx"),
                (4, m) => return format!("/dev/tty{}", m),
                (226, m) if m < 128 => return format!("/dev/dri/card{}", m),
                (226, m) if m >= 128 => return format!("/dev/dri/renderD{}", m),
                (13, m) if m >= 64 => return format!("/dev/input/event{}", m - 64),
                _ => {}
            }
        }
    }
    if file.as_socket().is_some() || SocketFdAdapter::extract(file).is_some() {
        return format!("socket:[{}]", ino);
    }
    if file.as_any().downcast_ref::<AbiEpoll>().is_some() {
        return String::from("anon_inode:[eventpoll]");
    }
    #[cfg(test)]
    {
        if file.as_any().downcast_ref::<AbiPipeRead>().is_some()
            || file.as_any().downcast_ref::<AbiPipeWrite>().is_some()
        {
            return format!("pipe:[{}]", ino);
        }
        if file.as_any().downcast_ref::<AbiEventFd>().is_some() {
            return String::from("anon_inode:[eventfd]");
        }
        if file.as_any().downcast_ref::<AbiTimerFd>().is_some() {
            return String::from("anon_inode:[timerfd]");
        }
        if let Some(mfd) = file.as_any().downcast_ref::<AbiMemFd>() {
            return format!("/memfd:{} (deleted)", mfd.name());
        }
    }
    if crate::signalfd::as_signalfd(file.as_ref()).is_some() {
        return String::from("anon_inode:[signalfd]");
    }
    if crate::inotify::as_inotify(file.as_ref()).is_some() {
        return String::from("anon_inode:inotify");
    }
    format!("anon_inode:[{}]", ino)
}

// =============================================================================
// ProcessContext & Global ProcessAbiTable
// =============================================================================

/// Saved signal delivery frame for `rt_sigreturn`.
#[derive(Clone, Debug)]
pub struct SavedSigFrame {
    pub regs: TrapRegs,
    pub old_mask: SignalSet,
}

#[derive(Copy, Clone, Debug)]
pub struct Credentials {
    pub uid: u32,
    pub euid: u32,
    pub suid: u32,
    pub gid: u32,
    pub egid: u32,
    pub sgid: u32,
}

impl Default for Credentials {
    fn default() -> Self {
        Self {
            uid: 0,
            euid: 0,
            suid: 0,
            gid: 0,
            egid: 0,
            sgid: 0,
        }
    }
}

pub fn default_rlimits() -> [RLimit; RLIM_NLIMITS] {
    let mut r = [RLimit {
        rlim_cur: RLIM_INFINITY,
        rlim_max: RLIM_INFINITY,
    }; RLIM_NLIMITS];
    r[RLIMIT_CPU as usize] = RLimit { rlim_cur: RLIM_INFINITY, rlim_max: RLIM_INFINITY };
    r[RLIMIT_FSIZE as usize] = RLimit { rlim_cur: RLIM_INFINITY, rlim_max: RLIM_INFINITY };
    r[RLIMIT_DATA as usize] = RLimit { rlim_cur: RLIM_INFINITY, rlim_max: RLIM_INFINITY };
    r[RLIMIT_STACK as usize] = RLimit { rlim_cur: 8 * 1024 * 1024, rlim_max: RLIM_INFINITY };
    r[RLIMIT_CORE as usize] = RLimit { rlim_cur: 0, rlim_max: RLIM_INFINITY };
    r[RLIMIT_RSS as usize] = RLimit { rlim_cur: RLIM_INFINITY, rlim_max: RLIM_INFINITY };
    r[RLIMIT_NPROC as usize] = RLimit { rlim_cur: 4096, rlim_max: 4096 };
    r[RLIMIT_NOFILE as usize] = RLimit { rlim_cur: 1024, rlim_max: 65536 };
    r[RLIMIT_MEMLOCK as usize] = RLimit { rlim_cur: 64 * 1024 * 1024, rlim_max: 64 * 1024 * 1024 };
    r[RLIMIT_AS as usize] = RLimit { rlim_cur: RLIM_INFINITY, rlim_max: RLIM_INFINITY };
    r[RLIMIT_LOCKS as usize] = RLimit { rlim_cur: RLIM_INFINITY, rlim_max: RLIM_INFINITY };
    r[RLIMIT_SIGPENDING as usize] = RLimit { rlim_cur: 1024, rlim_max: 1024 };
    r[RLIMIT_MSGQUEUE as usize] = RLimit { rlim_cur: 819200, rlim_max: 819200 };
    r[RLIMIT_NICE as usize] = RLimit { rlim_cur: 0, rlim_max: 0 };
    r[RLIMIT_RTPRIO as usize] = RLimit { rlim_cur: 99, rlim_max: 99 };
    r[RLIMIT_RTTIME as usize] = RLimit { rlim_cur: RLIM_INFINITY, rlim_max: RLIM_INFINITY };
    r
}

/// Per-process POSIX `timer_create(2)` timer entry.
#[derive(Copy, Clone, Debug)]
pub struct PosixTimer {
    pub clock: ClockId,
    pub notify: i32,
    pub signo: u32,
    pub target_tid: Tid,
    /// Monotonic deadline in nanoseconds (`0` = disarmed).
    pub deadline_ns: u64,
    /// Periodic reload interval in nanoseconds (`0` = one-shot).
    pub interval_ns: u64,
    pub overrun: i32,
}

/// Per-process BSD/POSIX interval timer entry (`ITIMER_REAL`, `ITIMER_VIRTUAL`, `ITIMER_PROF`).
#[derive(Copy, Clone, Debug, Default)]
pub struct ItimerEntry {
    /// Monotonic deadline in nanoseconds (`0` = disarmed).
    pub deadline_ns: u64,
    /// Periodic reload interval in nanoseconds (`0` = one-shot).
    pub interval_ns: u64,
}

/// Container for all POSIX process timers and interval timers owned by a process.
#[derive(Default)]
pub struct ProcessTimers {
    pub next_id: i32,
    pub posix: BTreeMap<i32, PosixTimer>,
    pub itimers: [ItimerEntry; 3],
    pub armed_count: usize,
}

impl ProcessTimers {
    /// Recompute `self.armed_count`, update global `ACTIVE_TIMERS_COUNT`, and return
    /// `(became_armed, became_empty)` so the caller can update `ARMED_TIMER_PIDS` lock-free.
    pub fn sync_armed_state(&mut self) -> (bool, bool) {
        let prev = self.armed_count;
        let mut now_armed = 0usize;
        for t in self.posix.values() {
            if t.deadline_ns != 0 {
                now_armed += 1;
            }
        }
        for it in &self.itimers {
            if it.deadline_ns != 0 {
                now_armed += 1;
            }
        }
        self.armed_count = now_armed;
        if now_armed > prev {
            ACTIVE_TIMERS_COUNT.fetch_add(now_armed - prev, Ordering::Release);
        } else if prev > now_armed {
            ACTIVE_TIMERS_COUNT.fetch_sub(prev - now_armed, Ordering::AcqRel);
        }
        (prev == 0 && now_armed > 0, prev > 0 && now_armed == 0)
    }

    /// Disarm and clear all timers (on `execve` or process exit). Returns `true` if any were armed.
    pub fn clear_all(&mut self) -> bool {
        let prev = self.armed_count;
        self.posix.clear();
        self.itimers = [ItimerEntry::default(); 3];
        self.next_id = 0;
        self.armed_count = 0;
        if prev > 0 {
            ACTIVE_TIMERS_COUNT.fetch_sub(prev, Ordering::AcqRel);
            true
        } else {
            false
        }
    }
}

/// Global lock-free count of armed POSIX/interval timers across all processes.
static ACTIVE_TIMERS_COUNT: AtomicUsize = AtomicUsize::new(0);
/// PIDs that currently have at least one armed POSIX or interval timer.
static ARMED_TIMER_PIDS: SpinLock<Vec<Pid>> = SpinLock::with_rank(Vec::new(), LockRank::File);

/// Fast 0-lock check for `on_user_return` whether any process has an armed POSIX/interval timer.
#[inline]
pub fn has_active_timers() -> bool {
    ACTIVE_TIMERS_COUNT.load(Ordering::Relaxed) != 0
}

pub fn register_armed_timer_pid(pid: Pid) {
    let mut pids = ARMED_TIMER_PIDS.lock();
    if !pids.contains(&pid) {
        pids.push(pid);
    }
}

pub fn unregister_armed_timer_pid(pid: Pid) {
    let mut pids = ARMED_TIMER_PIDS.lock();
    pids.retain(|&p| p != pid);
}

/// Check all processes with armed POSIX timers / itimers and deliver signals for any expired ones.
/// Strictly releases every process/timer lock before invoking `sched.send_signal*`.
pub fn check_expired_timers() {
    if ACTIVE_TIMERS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let pids: Vec<Pid> = {
        let list = ARMED_TIMER_PIDS.lock();
        if list.is_empty() {
            return;
        }
        list.clone()
    };
    let now = monotonic_now_ns();
    let mut pending_sigs: Vec<(Pid, Tid, u32)> = Vec::new();
    let mut empty_pids: Vec<Pid> = Vec::new();

    for pid in pids {
        let Some(ctx) = shard_get(&proc_shard(pid).lock(), pid) else {
            empty_pids.push(pid);
            continue;
        };
        let became_empty = {
            let mut tm = ctx.timers.lock();
            for t in tm.posix.values_mut() {
                if t.deadline_ns != 0 && now >= t.deadline_ns {
                    let mut fires = 1u64;
                    if t.interval_ns > 0 {
                        let extra = (now - t.deadline_ns) / t.interval_ns;
                        fires = fires.saturating_add(extra);
                        t.deadline_ns = t
                            .deadline_ns
                            .saturating_add(fires.saturating_mul(t.interval_ns));
                    } else {
                        t.deadline_ns = 0;
                    }
                    t.overrun = (fires.saturating_sub(1)).min(i32::MAX as u64) as i32;
                    if t.notify != crate::types::SIGEV_NONE && t.signo != 0 {
                        let target_tid = if (t.notify & crate::types::SIGEV_THREAD_ID) != 0 {
                            t.target_tid
                        } else {
                            0
                        };
                        pending_sigs.push((pid, target_tid, t.signo));
                    }
                }
            }
            const ITIMER_SIGS: [u32; 3] = [sig::SIGALRM, sig::SIGVTALRM, sig::SIGPROF];
            for (idx, it) in tm.itimers.iter_mut().enumerate() {
                if it.deadline_ns != 0 && now >= it.deadline_ns {
                    if it.interval_ns > 0 {
                        let steps = ((now - it.deadline_ns) / it.interval_ns).saturating_add(1);
                        it.deadline_ns = it
                            .deadline_ns
                            .saturating_add(steps.saturating_mul(it.interval_ns));
                    } else {
                        it.deadline_ns = 0;
                    }
                    pending_sigs.push((pid, 0, ITIMER_SIGS[idx]));
                }
            }
            let (_, empty) = tm.sync_armed_state();
            empty
        };
        if became_empty {
            empty_pids.push(pid);
        }
    }

    if !empty_pids.is_empty() {
        let mut list = ARMED_TIMER_PIDS.lock();
        list.retain(|p| !empty_pids.contains(p));
    }

    if !pending_sigs.is_empty() {
        if let Some(sched) = KernelServices::sched() {
            for (pid, tid, signo) in pending_sigs {
                if tid > 0 {
                    let _ = sched.send_signal_tid(tid, signo);
                } else {
                    let _ = sched.send_signal(pid, signo);
                }
            }
        }
    }
}

/// Global lock-free count of threads holding a saved pre-`rt_sigsuspend` signal mask.
static SAVED_SIGSUSPEND_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Fast 0-lock check for `on_user_return` whether any thread has a saved `rt_sigsuspend` mask.
#[inline]
pub fn has_saved_sigsuspend_masks() -> bool {
    SAVED_SIGSUSPEND_COUNT.load(Ordering::Relaxed) != 0
}

/// Record `old_mask` to be restored by `on_user_return` (or `rt_sigreturn` after handler run).
pub fn set_saved_sigsuspend_mask(pid: Pid, tid: Tid, old_mask: SignalSet) {
    let ctx = process_for_pid(pid);
    let mut map = ctx.saved_sigsuspend_masks.lock();
    if map.insert(tid, old_mask).is_none() {
        SAVED_SIGSUSPEND_COUNT.fetch_add(1, Ordering::Release);
    }
}

/// Take and clear a thread's saved pre-`rt_sigsuspend` signal mask (if any).
pub fn take_saved_sigsuspend_mask(pid: Pid, tid: Tid) -> Option<SignalSet> {
    if SAVED_SIGSUSPEND_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let ctx = shard_get(&proc_shard(pid).lock(), pid)?;
    let removed = ctx.saved_sigsuspend_masks.lock().remove(&tid);
    if removed.is_some() {
        SAVED_SIGSUSPEND_COUNT.fetch_sub(1, Ordering::AcqRel);
    }
    removed
}

/// Per-process Linux ABI metadata shared across threads of the same process (PID).
pub struct ProcessContext {
    pub pid: Pid,
    pub parent_pid: AtomicI32,
    pub fd_table: Arc<SpinLock<FdTable>>,
    pub cwd: Arc<SpinLock<String>>,
    pub umask: AtomicU32,
    pub creds: SpinLock<Credentials>,
    pub capabilities: SpinLock<[CapUserData; 2]>,
    pub rlimits: SpinLock<[RLimit; RLIM_NLIMITS]>,
    pub comm: SpinLock<[u8; 16]>,
    /// Per-thread names set via `prctl(PR_SET_NAME)` by non-leader threads (`tid != pid`).
    pub thread_comms: SpinLock<BTreeMap<Tid, [u8; 16]>>,
    pub exe_path: SpinLock<String>,
    pub cmdline: SpinLock<Vec<u8>>,
    pub pdeathsig: AtomicU32,
    pub dumpable: AtomicU32,
    pub no_new_privs: AtomicBool,
    pub thp_disable: AtomicBool,
    pub sigaltstacks: SpinLock<BTreeMap<Tid, SigAltStack>>,
    pub robust_lists: SpinLock<BTreeMap<Tid, (VirtAddr, usize)>>,
    pub affinities: SpinLock<BTreeMap<Tid, u64>>,
    pub sched_params: SpinLock<BTreeMap<Tid, (u32, i32)>>,
    pub saved_sigframes: SpinLock<BTreeMap<Tid, Vec<SavedSigFrame>>>,
    /// Per-thread pre-`rt_sigsuspend` masks (`TIF_RESTORE_SIGMASK` semantics).
    pub saved_sigsuspend_masks: SpinLock<BTreeMap<Tid, SignalSet>>,
    /// Fallback brk pointer used only when no `AddressSpaceOps` is attached.
    pub fallback_brk: AtomicU64,
    /// Seals tracked for external `FileOps` memfds whose `ioctl` does not implement seal commands.
    pub external_seals: SpinLock<BTreeMap<u64, u32>>,
    /// Per-thread x86_64 FS/GS base mirror for `arch_prctl(ARCH_GET_FS / ARCH_GET_GS)`.
    pub thread_tls: SpinLock<BTreeMap<Tid, (usize, usize)>>,
    /// Per-process POSIX timers (`timer_create`) and interval timers (`setitimer`/`alarm`).
    pub timers: SpinLock<ProcessTimers>,
}

impl ProcessContext {
    pub fn new(pid: Pid) -> Arc<Self> {
        let mut comm = [0u8; 16];
        comm[..4].copy_from_slice(b"init");
        Arc::new(Self {
            pid,
            parent_pid: AtomicI32::new(0),
            fd_table: Arc::new(SpinLock::with_rank(FdTable::with_stdio(), LockRank::File)),
            cwd: Arc::new(SpinLock::with_rank(String::from("/"), LockRank::File)),
            umask: AtomicU32::new(0o022),
            creds: SpinLock::with_rank(Credentials::default(), LockRank::File),
            capabilities: SpinLock::with_rank(
                [CapUserData::FULL_ROOT, CapUserData::FULL_ROOT],
                LockRank::File,
            ),
            rlimits: SpinLock::with_rank(default_rlimits(), LockRank::File),
            comm: SpinLock::with_rank(comm, LockRank::File),
            thread_comms: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            exe_path: SpinLock::with_rank(String::from("/init"), LockRank::File),
            cmdline: SpinLock::with_rank(b"/init\0".to_vec(), LockRank::File),
            pdeathsig: AtomicU32::new(0),
            dumpable: AtomicU32::new(1),
            no_new_privs: AtomicBool::new(false),
            thp_disable: AtomicBool::new(false),
            sigaltstacks: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            robust_lists: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            affinities: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            sched_params: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            saved_sigframes: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            saved_sigsuspend_masks: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            fallback_brk: AtomicU64::new(0x0000_0000_1000_0000),
            external_seals: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            thread_tls: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            timers: SpinLock::with_rank(ProcessTimers::default(), LockRank::File),
        })
    }

    pub fn fork_from(parent: &Arc<Self>, child_pid: Pid, flags: CloneFlags) -> Arc<Self> {
        let fd_table = if flags.contains(CloneFlags::FILES) {
            Arc::clone(&parent.fd_table)
        } else {
            let cloned = parent.fd_table.lock().clone();
            Arc::new(SpinLock::with_rank(cloned, LockRank::File))
        };
        let cwd = if flags.contains(CloneFlags::FS) {
            Arc::clone(&parent.cwd)
        } else {
            let cloned = parent.cwd.lock().clone();
            Arc::new(SpinLock::with_rank(cloned, LockRank::File))
        };
        let creds = *parent.creds.lock();
        let capabilities = *parent.capabilities.lock();
        let rlimits = *parent.rlimits.lock();
        let comm = *parent.comm.lock();
        let exe_path = parent.exe_path.lock().clone();
        let cmdline = parent.cmdline.lock().clone();

        Arc::new(Self {
            pid: child_pid,
            parent_pid: AtomicI32::new(parent.pid),
            fd_table,
            cwd,
            umask: AtomicU32::new(parent.umask.load(Ordering::Relaxed)),
            creds: SpinLock::with_rank(creds, LockRank::File),
            capabilities: SpinLock::with_rank(capabilities, LockRank::File),
            rlimits: SpinLock::with_rank(rlimits, LockRank::File),
            comm: SpinLock::with_rank(comm, LockRank::File),
            thread_comms: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            exe_path: SpinLock::with_rank(exe_path, LockRank::File),
            cmdline: SpinLock::with_rank(cmdline, LockRank::File),
            pdeathsig: AtomicU32::new(0),
            dumpable: AtomicU32::new(parent.dumpable.load(Ordering::Relaxed)),
            no_new_privs: AtomicBool::new(parent.no_new_privs.load(Ordering::Relaxed)),
            thp_disable: AtomicBool::new(parent.thp_disable.load(Ordering::Relaxed)),
            sigaltstacks: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            robust_lists: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            affinities: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            sched_params: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            saved_sigframes: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            saved_sigsuspend_masks: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            fallback_brk: AtomicU64::new(parent.fallback_brk.load(Ordering::Relaxed)),
            external_seals: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            thread_tls: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            timers: SpinLock::with_rank(ProcessTimers::default(), LockRank::File),
        })
    }

    pub fn on_execve(&self, exec_name: &str) {
        self.on_execve_with_args(exec_name, &[]);
    }

    pub fn on_execve_with_args(&self, exec_path: &str, argv: &[String]) {
        self.fd_table.lock().close_on_exec();
        self.sigaltstacks.lock().clear();
        self.robust_lists.lock().clear();
        self.saved_sigframes.lock().clear();
        self.thread_comms.lock().clear();
        {
            let mut sm = self.saved_sigsuspend_masks.lock();
            if !sm.is_empty() {
                SAVED_SIGSUSPEND_COUNT.fetch_sub(sm.len(), Ordering::AcqRel);
                sm.clear();
            }
        }
        let had_timers = self.timers.lock().clear_all();
        if had_timers {
            unregister_armed_timer_pid(self.pid);
        }
        // Linux `execve(2)` clears `PR_SET_PDEATHSIG` on exec (and resets creds-dependent state).
        self.pdeathsig.store(0, Ordering::Release);
        let base = exec_path.rsplit('/').next().unwrap_or(exec_path);
        let mut comm = [0u8; 16];
        let b = base.as_bytes();
        let n = b.len().min(15);
        comm[..n].copy_from_slice(&b[..n]);
        *self.comm.lock() = comm;
        *self.exe_path.lock() = String::from(exec_path);
        let mut cmd = Vec::new();
        if argv.is_empty() {
            cmd.extend_from_slice(exec_path.as_bytes());
            cmd.push(0);
        } else {
            for a in argv {
                cmd.extend_from_slice(a.as_bytes());
                cmd.push(0);
            }
        }
        *self.cmdline.lock() = cmd;
    }

    /// Resolve a `dirfd` + `path` pair into a base directory `&str` with zero heap allocation
    /// for absolute paths (`"/"`), `AT_FDCWD` (stack-copied short CWD), or dirfd `Arc<str>` paths.
    #[inline]
    pub fn with_at_base<R>(
        &self,
        dirfd: i32,
        path: &str,
        f: impl FnOnce(&str) -> SysResult<R>,
    ) -> SysResult<R> {
        if path.starts_with('/') {
            return f("/");
        }
        if dirfd == crate::types::AT_FDCWD {
            let mut stack_cwd = [0u8; 256];
            let heap_cwd: Option<String>;
            let cwd_len = {
                let g = self.cwd.lock();
                if g.len() <= stack_cwd.len() {
                    stack_cwd[..g.len()].copy_from_slice(g.as_bytes());
                    heap_cwd = None;
                    g.len()
                } else {
                    heap_cwd = Some(g.clone());
                    0
                }
            };
            if let Some(ref h) = heap_cwd {
                return f(h);
            }
            let s = core::str::from_utf8(&stack_cwd[..cwd_len]).unwrap_or("/");
            return f(s);
        }
        let path_arc = {
            let tbl = self.fd_table.lock();
            let entry = tbl.get_ref(dirfd).ok_or(Errno::EBADF)?;
            entry.path.as_ref().map(Arc::clone).ok_or(Errno::ENOTDIR)?
        };
        f(&path_arc)
    }

    /// Resolve a `dirfd` + `path` pair into `(base_dir, path)` suitable for `VfsOps`.
    pub fn resolve_at_base(&self, dirfd: i32, path: &str) -> SysResult<String> {
        if path.starts_with('/') {
            return Ok(String::from("/"));
        }
        if dirfd == crate::types::AT_FDCWD {
            return Ok(self.cwd.lock().clone());
        }
        let tbl = self.fd_table.lock();
        let entry = tbl.get_ref(dirfd).ok_or(Errno::EBADF)?;
        if let Some(ref p) = entry.path {
            Ok(String::from(&**p))
        } else {
            Err(Errno::ENOTDIR)
        }
    }
}

/// Fast flag tracking whether any process has ever called `set*uid`/`set*gid` so default-root
/// `getuid`/`geteuid`/`getgid`/`getegid` avoid locking `PROCESS_TABLE` and `creds`.
pub static CREDS_MODIFIED: AtomicBool = AtomicBool::new(false);

const PROC_SHARDS: usize = 64;

/// Cache-line-isolated sharded PID -> `ProcessContext` table using compact flat `Vec` buckets
/// (normally 0–1 live PID per shard: single cache-line scan, zero BTreeMap node pointer chasing).
static PROCESS_TABLE: [CachePadded<SpinLock<Vec<(Pid, Arc<ProcessContext>)>>>; PROC_SHARDS] =
    [const { CachePadded::new(SpinLock::with_rank(Vec::new(), LockRank::Process)) }; PROC_SHARDS];

#[inline]
fn proc_shard(pid: Pid) -> &'static SpinLock<Vec<(Pid, Arc<ProcessContext>)>> {
    &PROCESS_TABLE[(pid as usize) & (PROC_SHARDS - 1)].0
}

#[inline]
fn shard_get(entries: &[(Pid, Arc<ProcessContext>)], pid: Pid) -> Option<Arc<ProcessContext>> {
    for (p, ctx) in entries {
        if *p == pid {
            return Some(Arc::clone(ctx));
        }
    }
    None
}

#[inline]
fn shard_get_or_insert(
    entries: &mut Vec<(Pid, Arc<ProcessContext>)>,
    pid: Pid,
    created: Arc<ProcessContext>,
) -> Arc<ProcessContext> {
    for (p, ctx) in entries.iter() {
        if *p == pid {
            return Arc::clone(ctx);
        }
    }
    entries.push((pid, Arc::clone(&created)));
    created
}

/// In-flight non-`CLONE_THREAD` `clone`/`fork` state indexed by `parent_pid`, storing a
/// `(parent_tid, CloneFlags, pre_registered)` entry per cloning thread so concurrent
/// multi-threaded `clone`/`fork` calls never overwrite each other AND pre-enqueue registration
/// prevents `finish_clone_tid` from resurrecting a fast-exiting child (leaking open pipe FDs).
static INFLIGHT_CLONES: SpinLock<BTreeMap<Pid, Vec<(Tid, CloneFlags, bool)>>> =
    SpinLock::with_rank(BTreeMap::new(), LockRank::Process);
static INFLIGHT_CLONE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Global hostname/domainname state for `uname`/`sethostname`/`setdomainname`.
static HOSTNAME: SpinLock<String> = SpinLock::with_rank(String::new(), LockRank::File);
static DOMAINNAME: SpinLock<String> = SpinLock::with_rank(String::new(), LockRank::File);

pub fn get_hostname() -> String {
    let h = HOSTNAME.lock();
    if h.is_empty() {
        String::from("r20")
    } else {
        h.clone()
    }
}

pub fn set_hostname(name: &str) {
    *HOSTNAME.lock() = name.to_string();
}

pub fn get_domainname() -> String {
    let d = DOMAINNAME.lock();
    if d.is_empty() {
        String::from("(none)")
    } else {
        d.clone()
    }
}

pub fn set_domainname(name: &str) {
    *DOMAINNAME.lock() = name.to_string();
}

/// Mark `(parent_pid, parent_tid)` as starting a process-creating `clone`/`fork` with `flags`
/// BEFORE calling `sched.clone_task`. Skips `CLONE_THREAD` (which shares `parent_pid`'s context).
pub fn begin_clone_tid(parent_pid: Pid, parent_tid: Tid, flags: CloneFlags) {
    if flags.contains(CloneFlags::THREAD) {
        return;
    }
    let mut map = INFLIGHT_CLONES.lock();
    let list = map.entry(parent_pid).or_default();
    if let Some(existing) = list.iter_mut().find(|(t, _, _)| *t == parent_tid) {
        existing.1 = flags;
        existing.2 = false;
    } else {
        list.push((parent_tid, flags, false));
        INFLIGHT_CLONE_COUNT.fetch_add(1, Ordering::Release);
    }
}

/// Register the newly created child's [`ProcessContext`] synchronously from `on_task_cloned`
/// **BEFORE** `r20-sched` enqueues the child onto any SMP runqueue.
///
/// Eliminates the SMP fork/exit resurrection race where a short-lived child runs and calls
/// `exit_group -> unregister_process(child_pid)` on another CPU before the parent reaches
/// `do_clone`'s epilogue (which previously re-inserted a phantom `ProcessContext` holding a
/// permanent leaked pipe write FD, deadlocking the parent in `read(pipe)`).
pub fn pre_register_cloned_process(parent_pid: Pid, parent_tid: Tid, child_pid: Pid) {
    if child_pid <= 0
        || child_pid == parent_pid
        || INFLIGHT_CLONE_COUNT.load(Ordering::Acquire) == 0
    {
        return;
    }
    let flags = {
        let mut map = INFLIGHT_CLONES.lock();
        let Some(list) = map.get_mut(&parent_pid) else {
            return;
        };
        let Some(entry) = list.iter_mut().find(|(t, _, _)| *t == parent_tid) else {
            return;
        };
        entry.2 = true;
        entry.1
    };
    register_cloned_process(parent_pid, child_pid, flags);
}

/// Complete an in-flight `clone`/`fork` for `(parent_pid, parent_tid)` after `sched.clone_task`
/// returns `child_pid`: clears the tracking entry and registers `child_pid` ONLY if
/// [`pre_register_cloned_process`] did not already register it prior to enqueue (e.g., unit tests).
pub fn finish_clone_tid(parent_pid: Pid, parent_tid: Tid, child_pid: Pid, flags: CloneFlags) {
    if flags.contains(CloneFlags::THREAD) || child_pid == parent_pid {
        return;
    }
    let already_registered = {
        let mut map = INFLIGHT_CLONES.lock();
        let mut pre = false;
        if let Some(list) = map.get_mut(&parent_pid) {
            if let Some(pos) = list.iter().position(|&(t, _, _)| t == parent_tid) {
                pre = list[pos].2;
                list.remove(pos);
                INFLIGHT_CLONE_COUNT.fetch_sub(1, Ordering::AcqRel);
            }
            if list.is_empty() {
                map.remove(&parent_pid);
            }
        }
        pre
    };
    if !already_registered {
        register_cloned_process(parent_pid, child_pid, flags);
    }
}

/// Clear the in-flight `clone` marker for `(parent_pid, parent_tid)` without disturbing sibling
/// threads concurrently cloning from the same `parent_pid`.
pub fn end_clone_tid(parent_pid: Pid, parent_tid: Tid) {
    if INFLIGHT_CLONE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut map = INFLIGHT_CLONES.lock();
    if let Some(list) = map.get_mut(&parent_pid) {
        let before = list.len();
        list.retain(|&(t, _, _)| t != parent_tid);
        let removed = before.saturating_sub(list.len());
        if removed > 0 {
            INFLIGHT_CLONE_COUNT.fetch_sub(removed, Ordering::AcqRel);
        }
        if list.is_empty() {
            map.remove(&parent_pid);
        }
    }
}

/// Mark `parent_pid` (using `current_tid()`) as starting a `clone`/`fork` with `flags`.
pub fn begin_clone(parent_pid: Pid, flags: CloneFlags) {
    begin_clone_tid(parent_pid, current_tid(), flags);
}

/// Clear the in-flight `clone` marker for `parent_pid` (using `current_tid()`).
pub fn end_clone(parent_pid: Pid) {
    end_clone_tid(parent_pid, current_tid());
}

/// Look up (or lazily initialize) the [`ProcessContext`] for `pid`.
///
/// Sharded across 64 cache-line-isolated buckets for zero SMP contention; if `pid` is a newly
/// cloned child scheduled before its parent ran [`register_cloned_process`], it inherits the
/// parent's context via `ppid` without holding any shard lock across `fork_from`.
pub fn process_for_pid(pid: Pid) -> Arc<ProcessContext> {
    if let Some(ctx) = shard_get(&proc_shard(pid).lock(), pid) {
        return ctx;
    }

    let ppid = KernelServices::sched()
        .filter(|s| s.current_pid() == pid)
        .map(|s| s.current_ppid())
        .unwrap_or(0);
    let parent_opt = if ppid > 0 && ppid != pid {
        shard_get(&proc_shard(ppid).lock(), ppid).map(|p| (ppid, p))
    } else {
        None
    };

    let created = if let Some((ppid, parent)) = parent_opt {
        let flags = INFLIGHT_CLONES
            .lock()
            .get(&ppid)
            .and_then(|list| list.last().map(|&(_, f, _)| f))
            .unwrap_or(CloneFlags::default());
        ProcessContext::fork_from(&parent, pid, flags)
    } else {
        ProcessContext::new(pid)
    };

    let mut tbl = proc_shard(pid).lock();
    shard_get_or_insert(&mut tbl, pid, created)
}

/// Inspect live ABI metadata for `pid` without creating ghost PIDs (registered as `procfs` hook).
pub fn inspect_proc(pid: Pid) -> Option<ProcInfo> {
    if pid <= 0 {
        return None;
    }
    // Clone `Arc<ProcessContext>` and release `LockRank::Process` shard lock BEFORE taking
    // any `LockRank::File` field locks on `ctx`.
    let ctx = shard_get(&proc_shard(pid).lock(), pid)?;
    let comm_raw = *ctx.comm.lock();
    let comm_len = comm_raw.iter().position(|&c| c == 0).unwrap_or(comm_raw.len());
    let comm = core::str::from_utf8(&comm_raw[..comm_len])
        .unwrap_or("r20-task")
        .to_string();
    let exe = ctx.exe_path.lock().clone();
    let cwd = ctx.cwd.lock().clone();
    let cmdline = ctx.cmdline.lock().clone();
    let fds = ctx.fd_table.lock().list_fds();
    let mut ppid = ctx.parent_pid.load(Ordering::Acquire);
    let mut pgid = pid;
    let mut maps = String::new();
    if let Some(sched) = KernelServices::sched() {
        if sched.current_pid() == pid {
            if ppid == 0 {
                ppid = sched.current_ppid();
            }
            let cur_pgid = sched.current_pgid();
            if cur_pgid > 0 {
                pgid = cur_pgid;
            }
            if let Some(aspace) = sched.current_address_space() {
                maps = aspace.format_maps();
            }
        }
    }
    Some(ProcInfo {
        pid,
        ppid,
        pgid,
        comm,
        exe,
        cwd,
        cmdline,
        maps,
        fds,
    })
}

/// List all live process PIDs registered in `PROCESS_TABLE` (sorted, for `/proc` readdir).
pub fn list_proc_pids() -> Vec<Pid> {
    let mut pids = Vec::new();
    for shard in &PROCESS_TABLE {
        let entries = shard.0.lock();
        pids.extend(entries.iter().map(|(p, _)| *p));
    }
    pids.sort_unstable();
    pids.dedup();
    pids
}

/// Resolve an open file description for `/proc/<pid>/fd/<fd>` without creating ghost PIDs.
pub fn get_proc_fd_file(pid: Pid, fd: i32) -> Option<Arc<dyn FileOps>> {
    if pid <= 0 || fd < 0 {
        return None;
    }
    let ctx = shard_get(&proc_shard(pid).lock(), pid)?;
    let res = ctx.fd_table.lock().get_file(fd).ok();
    res
}

/// Return the [`ProcessContext`] of the currently executing process.
#[inline]
pub fn current_process() -> Arc<ProcessContext> {
    process_for_pid(current_pid())
}

/// Register a cloned child process inheriting or sharing ABI resources per `CloneFlags`.
/// Uses `shard_get_or_insert` so if the child already lazily inherited its context on another
/// SMP CPU (and potentially opened new FDs), its live `ProcessContext` is never overwritten.
pub fn register_cloned_process(parent_pid: Pid, child_pid: Pid, flags: CloneFlags) {
    if flags.contains(CloneFlags::THREAD) || child_pid == parent_pid {
        return;
    }
    if proc_shard(child_pid).lock().iter().any(|(p, _)| *p == child_pid) {
        return;
    }
    let parent = process_for_pid(parent_pid);
    let child = ProcessContext::fork_from(&parent, child_pid, flags);
    let mut tbl = proc_shard(child_pid).lock();
    let _ = shard_get_or_insert(&mut tbl, child_pid, child);
}

/// Clean up per-thread state (leaving the shared process `FdTable`/CWD intact for sibling
/// `CLONE_THREAD` threads) when a single thread calls `exit()`.
pub fn cleanup_thread(pid: Pid, tid: Tid) {
    let ctx = shard_get(&proc_shard(pid).lock(), pid);
    if let Some(proc) = ctx {
        proc.sigaltstacks.lock().remove(&tid);
        proc.robust_lists.lock().remove(&tid);
        proc.saved_sigframes.lock().remove(&tid);
        proc.thread_comms.lock().remove(&tid);
        if proc.saved_sigsuspend_masks.lock().remove(&tid).is_some() {
            SAVED_SIGSUSPEND_COUNT.fetch_sub(1, Ordering::AcqRel);
        }
        proc.thread_tls.lock().remove(&tid);
        proc.affinities.lock().remove(&tid);
        proc.sched_params.lock().remove(&tid);
    }
    if pid == tid {
        deliver_pdeathsig_for_parent(pid);
    }
}

/// Deliver configured `PR_SET_PDEATHSIG` signals to all live direct children of `dying_pid`.
/// Collects targets across shards before releasing all shard locks so `sched.send_signal`
/// never nests under `LockRank::Process`.
pub fn deliver_pdeathsig_for_parent(dying_pid: Pid) {
    if dying_pid <= 0 {
        return;
    }
    let mut targets: Vec<(Pid, u32)> = Vec::new();
    for shard in &PROCESS_TABLE {
        let entries = shard.0.lock();
        for &(child_pid, ref ctx) in entries.iter() {
            if child_pid != dying_pid
                && ctx
                    .parent_pid
                    .compare_exchange(dying_pid, 0, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                let sig = ctx.pdeathsig.load(Ordering::Acquire);
                if sig != 0 {
                    targets.push((child_pid, sig));
                }
            }
        }
    }
    if !targets.is_empty() {
        if let Some(sched) = KernelServices::sched() {
            for (child_pid, sig) in targets {
                let _ = sched.send_signal(child_pid, sig);
            }
        }
    }
}

/// Remove a terminated process's ABI context from the global table (`exit_group`).
pub fn unregister_process(pid: Pid) {
    deliver_pdeathsig_for_parent(pid);
    release_posix_locks_for_pid(pid);
    let removed = {
        let mut entries = proc_shard(pid).lock();
        if let Some(pos) = entries.iter().position(|(p, _)| *p == pid) {
            Some(entries.swap_remove(pos))
        } else {
            None
        }
    };
    if let Some((_, ref ctx)) = removed {
        let had_timers = ctx.timers.lock().clear_all();
        if had_timers {
            unregister_armed_timer_pid(pid);
        }
        let mut sm = ctx.saved_sigsuspend_masks.lock();
        if !sm.is_empty() {
            SAVED_SIGSUSPEND_COUNT.fetch_sub(sm.len(), Ordering::AcqRel);
            sm.clear();
        }
    }
    drop(removed);
}

// =============================================================================
// Advisory `flock(2)` table (keyed by `(st_dev, st_ino)` with `Weak` auto-release)
// =============================================================================

struct FlockHolder {
    owner_id: usize,
    owner_weak: Weak<dyn FileOps>,
    exclusive: bool,
}

static FLOCK_TABLE: SpinLock<BTreeMap<(u64, u64), Vec<FlockHolder>>> =
    SpinLock::with_rank(BTreeMap::new(), LockRank::File);
/// Lock-free count of active inode keys in `FLOCK_TABLE`; skips `stat()` + mutex on `close()`.
static FLOCK_ACTIVE_KEYS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn flock_key_and_owner(file: &Arc<dyn FileOps>) -> ((u64, u64), usize) {
    let owner_id = Arc::as_ptr(file) as *const () as usize;
    let key = match file.stat() {
        Ok(st) if st.st_ino != 0 => (st.st_dev, st.st_ino),
        _ => (u64::MAX, owner_id as u64),
    };
    (key, owner_id)
}

/// Apply or release a BSD advisory lock (`LOCK_SH`, `LOCK_EX`, `LOCK_UN`, optional `LOCK_NB`)
/// associated with the open file description (`Arc<dyn FileOps>`).
/// Locks are automatically released when all FDs referencing the open file description close.
pub fn flock_file(file: &Arc<dyn FileOps>, op: i32) -> SysResult<()> {
    let known = LOCK_SH | LOCK_EX | LOCK_UN | LOCK_NB;
    if (op & !known) != 0 {
        return Err(Errno::EINVAL);
    }
    let cmd = op & !LOCK_NB;
    let nonblock = (op & LOCK_NB) != 0;
    if cmd != LOCK_SH && cmd != LOCK_EX && cmd != LOCK_UN {
        return Err(Errno::EINVAL);
    }

    let (key, owner_id) = flock_key_and_owner(file);

    loop {
        {
            let mut tbl = FLOCK_TABLE.lock();
            if let Some(holders) = tbl.get_mut(&key) {
                holders.retain(|h| h.owner_weak.strong_count() > 0);
                if holders.is_empty() {
                    tbl.remove(&key);
                }
            }

            if cmd == LOCK_UN {
                if let Some(holders) = tbl.get_mut(&key) {
                    holders.retain(|h| h.owner_id != owner_id);
                    if holders.is_empty() {
                        tbl.remove(&key);
                    }
                }
                FLOCK_ACTIVE_KEYS.store(tbl.len(), Ordering::Release);
                return Ok(());
            }

            let want_excl = cmd == LOCK_EX;
            let conflict = tbl.get(&key).map_or(false, |holders| {
                holders.iter().any(|h| {
                    h.owner_id != owner_id && (want_excl || h.exclusive)
                })
            });

            if !conflict {
                let holders = tbl.entry(key).or_default();
                holders.retain(|h| h.owner_id != owner_id);
                holders.push(FlockHolder {
                    owner_id,
                    owner_weak: Arc::downgrade(file),
                    exclusive: want_excl,
                });
                FLOCK_ACTIVE_KEYS.store(tbl.len(), Ordering::Release);
                return Ok(());
            }
        }

        if nonblock {
            return Err(Errno::EAGAIN);
        }
        if let Some(sched) = KernelServices::sched() {
            sched.sleep_ns(500_000)?;
        } else {
            return Err(Errno::EAGAIN);
        }
    }
}

/// Opportunistically prune any dead `flock` entries when an open file description closes.
#[inline]
pub fn prune_flocks_for_file(file: &Arc<dyn FileOps>) {
    if FLOCK_ACTIVE_KEYS.load(Ordering::Acquire) == 0 || Arc::strong_count(file) > 1 {
        return;
    }
    let (key, owner_id) = flock_key_and_owner(file);
    let mut tbl = FLOCK_TABLE.lock();
    if let Some(holders) = tbl.get_mut(&key) {
        holders.retain(|h| h.owner_id != owner_id && h.owner_weak.strong_count() > 0);
        if holders.is_empty() {
            tbl.remove(&key);
        }
    }
    FLOCK_ACTIVE_KEYS.store(tbl.len(), Ordering::Release);
}

// =============================================================================
// POSIX & OFD byte-range record locks (`fcntl` F_GETLK/SETLK/SETLKW & F_OFD_*)
// =============================================================================

#[derive(Clone)]
enum PosixLockOwner {
    Process(Pid),
    Ofd(usize, Weak<dyn FileOps>),
}

impl PosixLockOwner {
    #[inline]
    fn is_alive(&self) -> bool {
        match self {
            Self::Process(_) => true,
            Self::Ofd(_, w) => w.strong_count() > 0,
        }
    }

    #[inline]
    fn same_owner(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Process(a), Self::Process(b)) => a == b,
            (Self::Ofd(a, _), Self::Ofd(b, _)) => a == b,
            _ => false,
        }
    }

    #[inline]
    fn report_pid(&self) -> i32 {
        match self {
            Self::Process(p) => *p,
            Self::Ofd(_, _) => -1,
        }
    }
}

#[derive(Clone)]
struct PosixLockEntry {
    owner: PosixLockOwner,
    start: u64,
    /// Inclusive end offset (`u64::MAX` means to EOF / infinity).
    end: u64,
    exclusive: bool,
}

static POSIX_LOCK_TABLE: SpinLock<BTreeMap<(u64, u64), Vec<PosixLockEntry>>> =
    SpinLock::with_rank(BTreeMap::new(), LockRank::File);
/// Lock-free count of active inode keys in `POSIX_LOCK_TABLE`; skips `stat()` + mutex on `close()`.
static POSIX_LOCK_ACTIVE_KEYS: AtomicUsize = AtomicUsize::new(0);

fn resolve_lock_range(file: &Arc<dyn FileOps>, fl: &LinuxFlock) -> SysResult<(u64, u64)> {
    let base: i64 = match fl.l_whence as i32 {
        SEEK_SET => 0,
        SEEK_CUR => file.seek(SeekFrom::Current(0)).unwrap_or(0) as i64,
        SEEK_END => file.stat().map(|s| s.st_size.max(0)).unwrap_or(0),
        _ => return Err(Errno::EINVAL),
    };
    let anchor = base.checked_add(fl.l_start).ok_or(Errno::EOVERFLOW)?;
    let (start_i64, end_u64) = if fl.l_len == 0 {
        (anchor, u64::MAX)
    } else if fl.l_len > 0 {
        let end = anchor
            .checked_add(fl.l_len - 1)
            .ok_or(Errno::EOVERFLOW)?;
        if anchor < 0 || end < 0 {
            return Err(Errno::EINVAL);
        }
        (anchor, end as u64)
    } else {
        let start = anchor.checked_add(fl.l_len).ok_or(Errno::EOVERFLOW)?;
        let end = anchor.checked_sub(1).ok_or(Errno::EOVERFLOW)?;
        if start < 0 || end < 0 {
            return Err(Errno::EINVAL);
        }
        (start, end as u64)
    };
    if start_i64 < 0 {
        return Err(Errno::EINVAL);
    }
    Ok((start_i64 as u64, end_u64))
}

#[inline]
fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start <= b_end && b_start <= a_end
}

fn subtract_owner_range(
    locks: &mut Vec<PosixLockEntry>,
    owner: &PosixLockOwner,
    rm_start: u64,
    rm_end: u64,
) {
    let mut next = Vec::with_capacity(locks.len() + 1);
    for entry in locks.drain(..) {
        if !entry.owner.same_owner(owner) || !ranges_overlap(entry.start, entry.end, rm_start, rm_end) {
            next.push(entry);
            continue;
        }
        if entry.start < rm_start {
            next.push(PosixLockEntry {
                owner: entry.owner.clone(),
                start: entry.start,
                end: rm_start - 1,
                exclusive: entry.exclusive,
            });
        }
        if rm_end != u64::MAX && entry.end > rm_end {
            next.push(PosixLockEntry {
                owner: entry.owner.clone(),
                start: rm_end + 1,
                end: entry.end,
                exclusive: entry.exclusive,
            });
        }
    }
    *locks = next;
}

/// Apply or query a POSIX (`F_GETLK`/`F_SETLK`/`F_SETLKW`) or Open File Description
/// (`F_OFD_GETLK`/`F_OFD_SETLK`/`F_OFD_SETLKW`) byte-range advisory lock.
pub fn fcntl_record_lock(
    file: &Arc<dyn FileOps>,
    pid: Pid,
    cmd: u32,
    fl: &mut LinuxFlock,
) -> SysResult<()> {
    let is_ofd = matches!(cmd, F_OFD_GETLK | F_OFD_SETLK | F_OFD_SETLKW);
    if is_ofd && fl.l_pid != 0 {
        return Err(Errno::EINVAL);
    }
    let is_get = matches!(cmd, F_GETLK | F_OFD_GETLK);
    let is_wait = matches!(cmd, F_SETLKW | F_OFD_SETLKW);

    if fl.l_type != F_RDLCK && fl.l_type != F_WRLCK && fl.l_type != F_UNLCK {
        return Err(Errno::EINVAL);
    }
    if is_get && fl.l_type == F_UNLCK {
        return Err(Errno::EINVAL);
    }

    let (start, end) = resolve_lock_range(file, fl)?;
    let (key, owner_id) = flock_key_and_owner(file);
    let owner = if is_ofd {
        PosixLockOwner::Ofd(owner_id, Arc::downgrade(file))
    } else {
        PosixLockOwner::Process(pid)
    };

    loop {
        {
            let mut tbl = POSIX_LOCK_TABLE.lock();
            if let Some(locks) = tbl.get_mut(&key) {
                locks.retain(|l| l.owner.is_alive());
                if locks.is_empty() {
                    tbl.remove(&key);
                }
            }

            if is_get {
                let want_excl = fl.l_type == F_WRLCK;
                if let Some(conflict) = tbl.get(&key).and_then(|locks| {
                    locks.iter().find(|l| {
                        !l.owner.same_owner(&owner)
                            && (want_excl || l.exclusive)
                            && ranges_overlap(l.start, l.end, start, end)
                    })
                }) {
                    fl.l_type = if conflict.exclusive { F_WRLCK } else { F_RDLCK };
                    fl.l_whence = SEEK_SET as i16;
                    fl.l_start = conflict.start as i64;
                    fl.l_len = if conflict.end == u64::MAX {
                        0
                    } else {
                        (conflict.end - conflict.start + 1) as i64
                    };
                    fl.l_pid = conflict.owner.report_pid();
                } else {
                    fl.l_type = F_UNLCK;
                }
                return Ok(());
            }

            if fl.l_type == F_UNLCK {
                if let Some(locks) = tbl.get_mut(&key) {
                    subtract_owner_range(locks, &owner, start, end);
                    if locks.is_empty() {
                        tbl.remove(&key);
                    }
                }
                POSIX_LOCK_ACTIVE_KEYS.store(tbl.len(), Ordering::Release);
                return Ok(());
            }

            let want_excl = fl.l_type == F_WRLCK;
            let conflict = tbl.get(&key).map_or(false, |locks| {
                locks.iter().any(|l| {
                    !l.owner.same_owner(&owner)
                        && (want_excl || l.exclusive)
                        && ranges_overlap(l.start, l.end, start, end)
                })
            });

            if !conflict {
                let locks = tbl.entry(key).or_default();
                subtract_owner_range(locks, &owner, start, end);
                locks.push(PosixLockEntry {
                    owner,
                    start,
                    end,
                    exclusive: want_excl,
                });
                POSIX_LOCK_ACTIVE_KEYS.store(tbl.len(), Ordering::Release);
                return Ok(());
            }
        }

        if !is_wait {
            return Err(Errno::EAGAIN);
        }
        if let Some(sched) = KernelServices::sched() {
            sched.sleep_ns(500_000)?;
        } else {
            return Err(Errno::EAGAIN);
        }
    }
}

/// Release POSIX per-PID locks on `file`'s inode and prune dead OFD locks when an FD closes.
#[inline]
pub fn release_posix_locks_on_close(pid: Pid, file: &Arc<dyn FileOps>) {
    if POSIX_LOCK_ACTIVE_KEYS.load(Ordering::Acquire) == 0 {
        return;
    }
    let (key, owner_id) = flock_key_and_owner(file);
    let drop_ofd = Arc::strong_count(file) <= 1;
    let mut tbl = POSIX_LOCK_TABLE.lock();
    if let Some(locks) = tbl.get_mut(&key) {
        locks.retain(|l| match &l.owner {
            PosixLockOwner::Process(p) => *p != pid,
            PosixLockOwner::Ofd(id, w) => {
                if drop_ofd && *id == owner_id {
                    false
                } else {
                    w.strong_count() > 0
                }
            }
        });
        if locks.is_empty() {
            tbl.remove(&key);
        }
    }
    POSIX_LOCK_ACTIVE_KEYS.store(tbl.len(), Ordering::Release);
}

/// Release all POSIX per-PID locks held by `pid` on process exit.
#[inline]
pub fn release_posix_locks_for_pid(pid: Pid) {
    if POSIX_LOCK_ACTIVE_KEYS.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut tbl = POSIX_LOCK_TABLE.lock();
    tbl.retain(|_, locks| {
        locks.retain(|l| match &l.owner {
            PosixLockOwner::Process(p) => *p != pid,
            PosixLockOwner::Ofd(_, w) => w.strong_count() > 0,
        });
        !locks.is_empty()
    });
    POSIX_LOCK_ACTIVE_KEYS.store(tbl.len(), Ordering::Release);
}

/// Fast predicate checking whether `path` is already a clean canonical absolute path
/// (starts with `/`, no `//`, no trailing `/` unless `"/"`, no `.` or `..` components).
#[inline]
pub fn is_clean_abs_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() || bytes[0] != b'/' {
        return false;
    }
    if bytes.len() == 1 {
        return true;
    }
    if bytes[bytes.len() - 1] == b'/' {
        return false;
    }
    let mut prev_slash = false;
    for &b in bytes {
        if b == b'/' {
            if prev_slash {
                return false;
            }
            prev_slash = true;
        } else {
            prev_slash = false;
        }
    }
    for comp in path[1..].split('/') {
        if comp == "." || comp == ".." {
            return false;
        }
    }
    true
}

/// Normalize a POSIX path by resolving `.` and `..` components cleanly against `base`.
pub fn normalize_path(base: &str, path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let full_is_abs = path.starts_with('/');
    if !full_is_abs {
        for comp in base.split('/') {
            match comp {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                other => parts.push(other),
            }
        }
    }
    for comp in path.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        String::from("/")
    } else {
        let mut out = String::new();
        for p in parts {
            out.push('/');
            out.push_str(p);
        }
        out
    }
}
