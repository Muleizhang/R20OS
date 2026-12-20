//! Linux `epoll` (Level-Triggered, Edge-Triggered `EPOLLET`, `EPOLLONESHOT`), `poll`,
//! `eventfd`, and `timerfd` implementations.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use core::any::Any;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock, WaitQueue};
use r20_core::time::{ClockId, Timespec};
use r20_core::vfs_iface::{FileMode, FileOps, InodeId, KStat, OpenFlags};

// --- epoll constants & types ---

pub const EPOLL_CTL_ADD: i32 = 1;
pub const EPOLL_CTL_DEL: i32 = 2;
pub const EPOLL_CTL_MOD: i32 = 3;
pub const EPOLL_CLOEXEC: u32 = 0o2000000;

/// Linux `eventfd2` flags.
pub const EFD_SEMAPHORE: u32 = 0x0000_0001;
pub const EFD_NONBLOCK: u32 = 0o4000;
pub const EFD_CLOEXEC: u32 = 0o2000000;

/// Linux `timerfd` flags.
pub const TFD_TIMER_ABSTIME: u32 = 0x0000_0001;
pub const TFD_NONBLOCK: u32 = 0o4000;
pub const TFD_CLOEXEC: u32 = 0o2000000;

/// Linux `struct epoll_event` (packed on x86_64; portable kernel representation here).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct EpollEvent {
    pub events: u32,
    pub data: u64,
}

/// Linux `struct itimerspec` for `timerfd_settime` / `timerfd_gettime`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Itimerspec {
    pub it_interval: Timespec,
    pub it_value: Timespec,
}

static NEXT_ANON_INO: AtomicU64 = AtomicU64::new(0x1000_0000);

/// Optional monotonic clock offset for deterministic host unit tests (0 in production).
static TEST_CLOCK_OFFSET_NS: AtomicU64 = AtomicU64::new(0);

/// Advance the fallback/test monotonic clock by `delta_ns` nanoseconds (useful in unit tests).
pub fn advance_monotonic_clock_ns(delta_ns: u64) {
    TEST_CLOCK_OFFSET_NS.fetch_add(delta_ns, Ordering::Relaxed);
}

/// Return current monotonic timestamp in nanoseconds.
pub fn monotonic_now_ns() -> u64 {
    let offset = TEST_CLOCK_OFFSET_NS.load(Ordering::Relaxed);
    if let Some(hal) = KernelServices::hal() {
        let vdso = KernelServices::vdso_data().read();
        return vdso.read_monotonic(hal.ticks()).to_nanos().saturating_add(offset);
    }
    #[cfg(test)]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        let base = START.get_or_init(Instant::now);
        return (base.elapsed().as_nanos() as u64).saturating_add(offset);
    }
    #[cfg(not(test))]
    {
        offset
    }
}

fn anon_stat(ino: InodeId) -> KStat {
    KStat {
        st_dev: 9,
        st_ino: ino,
        st_mode: FileMode::reg(0o600).bits(),
        st_nlink: 1,
        st_blksize: 4096,
        ..KStat::default()
    }
}

/// Query optional `(read_edge, write_edge)` counters from pipe / eventfd / timerfd for accurate
/// edge-triggered (`EPOLLET`) wakeups even when readiness stays continuously asserted.
fn file_edge_seq(file: &dyn FileOps) -> Option<(u64, u64)> {
    if let Some(p) = crate::pipe::pipe_edge_seq(file) {
        return Some(p);
    }
    if let Some(ev) = file.as_any().downcast_ref::<EventFd>() {
        return Some(ev.edge_seq());
    }
    if let Some(tf) = file.as_any().downcast_ref::<TimerFd>() {
        return Some(tf.edge_seq());
    }
    None
}

// --- EpollFile ---

struct EpollWatch {
    file: Arc<dyn FileOps>,
    events: PollEvents,
    data: u64,
    last_revents: PollEvents,
    last_edge_seq: Option<(u64, u64)>,
    armed: bool,
    needs_initial_check: bool,
}

/// Linux `epoll` instance supporting Level-Triggered, Edge-Triggered (`EPOLLET`), and
/// `EPOLLONESHOT` readiness notifications.
pub struct EpollFile {
    ino: InodeId,
    flags: AtomicU32,
    watches: SpinLock<BTreeMap<i32, EpollWatch>>,
}

impl EpollFile {
    pub fn new(flags: u32) -> SysResult<Arc<Self>> {
        if (flags & !EPOLL_CLOEXEC) != 0 {
            return Err(Errno::EINVAL);
        }
        Ok(Arc::new(Self {
            ino: NEXT_ANON_INO.fetch_add(1, Ordering::Relaxed),
            flags: AtomicU32::new(flags),
            watches: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
        }))
    }

    /// Perform `epoll_ctl(ADD | DEL | MOD)` on `(fd, file, event)`.
    pub fn ctl(
        &self,
        op: i32,
        fd: i32,
        file: Option<Arc<dyn FileOps>>,
        event: Option<EpollEvent>,
    ) -> SysResult<()> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        match op {
            EPOLL_CTL_ADD => {
                let target = file.ok_or(Errno::EBADF)?;
                let ev = event.ok_or(Errno::EINVAL)?;
                // Prevent an epoll instance from watching itself.
                if let Some(other_ep) = target.as_any().downcast_ref::<EpollFile>() {
                    if other_ep.ino == self.ino {
                        return Err(Errno::EINVAL);
                    }
                }
                let mut map = self.watches.lock();
                if map.contains_key(&fd) {
                    return Err(Errno::EEXIST);
                }
                let init_edge = file_edge_seq(target.as_ref());
                map.insert(
                    fd,
                    EpollWatch {
                        file: target,
                        events: PollEvents::from_bits_truncate(ev.events),
                        data: ev.data,
                        last_revents: PollEvents::EMPTY,
                        last_edge_seq: init_edge,
                        armed: true,
                        needs_initial_check: true,
                    },
                );
                Ok(())
            }
            EPOLL_CTL_MOD => {
                let ev = event.ok_or(Errno::EINVAL)?;
                let mut map = self.watches.lock();
                let entry = map.get_mut(&fd).ok_or(Errno::ENOENT)?;
                entry.events = PollEvents::from_bits_truncate(ev.events);
                entry.data = ev.data;
                entry.armed = true;
                entry.needs_initial_check = true;
                entry.last_revents = PollEvents::EMPTY;
                entry.last_edge_seq = file_edge_seq(entry.file.as_ref());
                Ok(())
            }
            EPOLL_CTL_DEL => {
                let mut map = self.watches.lock();
                map.remove(&fd).ok_or(Errno::ENOENT)?;
                Ok(())
            }
            _ => Err(Errno::EINVAL),
        }
    }

    /// Scan all watched descriptors once and populate `out` with ready events.
    pub fn poll_once(&self, out: &mut [EpollEvent]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let mut map = self.watches.lock();
        let mut count = 0usize;

        for watch in map.values_mut() {
            if count >= out.len() {
                break;
            }
            if !watch.armed {
                continue;
            }
            let interest = watch.events
                & !(PollEvents::EPOLLET | PollEvents::EPOLLONESHOT | PollEvents::EPOLLEXCLUSIVE);
            let always = PollEvents::POLLERR | PollEvents::POLLHUP;
            let rev = watch.file.poll(interest | always) & (interest | always);
            let cur_edge = file_edge_seq(watch.file.as_ref());

            let is_et = watch.events.contains(PollEvents::EPOLLET);
            let ready = if !is_et {
                !rev.is_empty()
            } else {
                // Edge-triggered: fire on initial readiness after ADD/MOD, on any 0->1 bit edge,
                // or on an underlying data/space edge counter change while ready.
                let gained = rev & !watch.last_revents;
                let edge_delta = match (watch.last_edge_seq, cur_edge) {
                    (Some((old_r, old_w)), Some((new_r, new_w))) => {
                        let r_edge = new_r != old_r
                            && rev.intersects(PollEvents::POLLIN | PollEvents::POLLHUP);
                        let w_edge = new_w != old_w
                            && rev.intersects(PollEvents::POLLOUT | PollEvents::POLLERR);
                        r_edge || w_edge
                    }
                    _ => false,
                };
                !rev.is_empty()
                    && (watch.needs_initial_check || !gained.is_empty() || edge_delta)
            };

            watch.last_revents = rev;
            watch.last_edge_seq = cur_edge;
            watch.needs_initial_check = false;

            if ready {
                out[count] = EpollEvent {
                    events: rev.bits(),
                    data: watch.data,
                };
                count += 1;
                if watch.events.contains(PollEvents::EPOLLONESHOT) {
                    watch.armed = false;
                }
            }
        }
        count
    }

    /// Perform `epoll_wait` / `epoll_pwait` with timeout in milliseconds (`-1` = infinite, `0` = nonblock).
    pub fn wait(&self, out: &mut [EpollEvent], timeout_ms: i32) -> SysResult<usize> {
        if out.is_empty() {
            return Err(Errno::EINVAL);
        }
        let deadline = if timeout_ms > 0 {
            Some(monotonic_now_ns().saturating_add((timeout_ms as u64).saturating_mul(1_000_000)))
        } else {
            None
        };

        loop {
            let n = self.poll_once(out);
            if n > 0 || timeout_ms == 0 {
                return Ok(n);
            }
            if let Some(dl) = deadline {
                let now = monotonic_now_ns();
                if now >= dl {
                    return Ok(0);
                }
                if let Some(sched) = KernelServices::sched() {
                    let rem = (dl - now).min(1_000_000); // sleep up to 1 ms per poll slice
                    sched.sleep_ns(rem)?;
                } else {
                    #[cfg(test)]
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    #[cfg(not(test))]
                    return Ok(0);
                }
            } else if let Some(sched) = KernelServices::sched() {
                // Sleep in 1 ms slices so infinite waits avoid 100% busy-spin and return EINTR on signals.
                sched.sleep_ns(1_000_000)?;
            } else {
                return Ok(0);
            }
        }
    }

    /// Number of descriptors currently registered in this epoll set.
    pub fn watch_count(&self) -> usize {
        self.watches.lock().len()
    }
}

impl FileOps for EpollFile {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        // Peek whether any watched descriptor is ready (without consuming ET state).
        // Use `try_lock` to stay deadlock-free if nested epoll instances reference each other.
        let Some(map) = self.watches.try_lock() else {
            return PollEvents::EMPTY;
        };
        let any_ready = map.values().any(|w| {
            if !w.armed {
                return false;
            }
            let interest = w.events
                & !(PollEvents::EPOLLET | PollEvents::EPOLLONESHOT | PollEvents::EPOLLEXCLUSIVE);
            let mask = interest | PollEvents::POLLERR | PollEvents::POLLHUP;
            !(w.file.poll(mask) & mask).is_empty()
        });
        if any_ready {
            events & PollEvents::POLLIN
        } else {
            PollEvents::EMPTY
        }
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(anon_stat(self.ino))
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn epoll_ctl(
        &self,
        op: i32,
        fd: i32,
        file: Option<Arc<dyn FileOps>>,
        events: PollEvents,
        data: u64,
    ) -> SysResult<()> {
        let ev = if op == EPOLL_CTL_DEL {
            None
        } else {
            Some(EpollEvent {
                events: events.bits(),
                data,
            })
        };
        self.ctl(op, fd, file, ev)
    }

    fn epoll_wait(&self, out: &mut [(PollEvents, u64)], timeout_ms: i32) -> SysResult<usize> {
        if out.is_empty() {
            return Err(Errno::EINVAL);
        }
        let mut tmp = alloc::vec![EpollEvent::default(); out.len()];
        let n = self.wait(&mut tmp, timeout_ms)?;
        for i in 0..n {
            out[i] = (PollEvents::from_bits_truncate(tmp[i].events), tmp[i].data);
        }
        Ok(n)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// --- POSIX poll() helper ---

/// One entry passed to [`poll_fds`].
pub struct PollFdEntry {
    pub file: Option<Arc<dyn FileOps>>,
    pub events: PollEvents,
    pub revents: PollEvents,
}

/// Evaluate POSIX `poll` / `ppoll` readiness across a slice of open files with optional timeout.
pub fn poll_fds(entries: &mut [PollFdEntry], timeout_ms: i32) -> SysResult<usize> {
    let deadline = if timeout_ms > 0 {
        Some(monotonic_now_ns().saturating_add((timeout_ms as u64).saturating_mul(1_000_000)))
    } else {
        None
    };

    loop {
        let mut ready = 0usize;
        for entry in entries.iter_mut() {
            match &entry.file {
                Some(file) => {
                    let mask = entry.events | PollEvents::POLLERR | PollEvents::POLLHUP;
                    let rev = file.poll(mask) & mask;
                    entry.revents = rev;
                    if !rev.is_empty() {
                        ready += 1;
                    }
                }
                None => {
                    entry.revents = PollEvents::POLLNVAL;
                    ready += 1;
                }
            }
        }
        if ready > 0 || timeout_ms == 0 {
            return Ok(ready);
        }
        if let Some(dl) = deadline {
            let now = monotonic_now_ns();
            if now >= dl {
                return Ok(0);
            }
            if let Some(sched) = KernelServices::sched() {
                let rem = (dl - now).min(1_000_000);
                sched.sleep_ns(rem)?;
            } else {
                #[cfg(test)]
                std::thread::sleep(std::time::Duration::from_millis(1));
                #[cfg(not(test))]
                return Ok(0);
            }
        } else if let Some(sched) = KernelServices::sched() {
            // Sleep in 1 ms slices so infinite poll() avoids busy-spin and returns EINTR on signals.
            sched.sleep_ns(1_000_000)?;
        } else {
            return Ok(0);
        }
    }
}

// --- EventFd ---

struct EventFdInner {
    counter: u64,
    read_edge: u64,
    write_edge: u64,
}

/// Linux `eventfd2` object implementing [`FileOps`].
pub struct EventFd {
    ino: InodeId,
    semaphore: bool,
    flags: AtomicU32,
    inner: SpinLock<EventFdInner>,
    read_wq: WaitQueue,
    write_wq: WaitQueue,
}

impl EventFd {
    pub fn new(initval: u64, flags: u32) -> SysResult<Arc<Self>> {
        let valid = EFD_SEMAPHORE | EFD_NONBLOCK | EFD_CLOEXEC;
        if (flags & !valid) != 0 {
            return Err(Errno::EINVAL);
        }
        let open_flags = if (flags & EFD_NONBLOCK) != 0 {
            OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK
        } else {
            OpenFlags::O_RDWR
        };
        Ok(Arc::new(Self {
            ino: NEXT_ANON_INO.fetch_add(1, Ordering::Relaxed),
            semaphore: (flags & EFD_SEMAPHORE) != 0,
            flags: AtomicU32::new(open_flags.bits()),
            inner: SpinLock::with_rank(
                EventFdInner {
                    counter: initval,
                    read_edge: 0,
                    write_edge: 0,
                },
                LockRank::File,
            ),
            read_wq: WaitQueue::new(),
            write_wq: WaitQueue::new(),
        }))
    }

    pub(crate) fn edge_seq(&self) -> (u64, u64) {
        let g = self.inner.lock();
        (g.read_edge, g.write_edge)
    }

    pub fn counter(&self) -> u64 {
        self.inner.lock().counter
    }
}

impl FileOps for EventFd {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.len() < 8 {
            return Err(Errno::EINVAL);
        }
        loop {
            {
                let mut inner = self.inner.lock();
                if inner.counter > 0 {
                    let val = if self.semaphore {
                        inner.counter -= 1;
                        1u64
                    } else {
                        let v = inner.counter;
                        inner.counter = 0;
                        v
                    };
                    inner.write_edge = inner.write_edge.wrapping_add(1);
                    drop(inner);
                    self.write_wq.wake_all();
                    buf[..8].copy_from_slice(&val.to_le_bytes());
                    return Ok(8);
                }
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
                return Err(Errno::EAGAIN);
            }
            self.read_wq.wait_until(|| self.inner.lock().counter > 0)?;
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if buf.len() < 8 {
            return Err(Errno::EINVAL);
        }
        let add = u64::from_le_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        if add == u64::MAX {
            return Err(Errno::EINVAL);
        }
        loop {
            {
                let mut inner = self.inner.lock();
                if inner.counter <= (u64::MAX - 1) - add {
                    inner.counter += add;
                    inner.read_edge = inner.read_edge.wrapping_add(1);
                    drop(inner);
                    self.read_wq.wake_all();
                    return Ok(8);
                }
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
                return Err(Errno::EAGAIN);
            }
            self.write_wq
                .wait_until(|| self.inner.lock().counter <= (u64::MAX - 1) - add)?;
        }
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let c = self.inner.lock().counter;
        let mut rev = PollEvents::EMPTY;
        if c > 0 {
            rev |= PollEvents::POLLIN;
        }
        if c < u64::MAX - 1 {
            rev |= PollEvents::POLLOUT;
        }
        rev & (events | PollEvents::POLLERR | PollEvents::POLLHUP)
    }

    fn poll_event_gen(&self) -> u64 {
        self.read_wq.current_seq().wrapping_add(1)
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.read_wq.subscribe(wq);
        self.write_wq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(anon_stat(self.ino))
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

// --- TimerFd ---

struct TimerFdInner {
    /// Absolute expiration time in nanoseconds (0 = disarmed).
    next_expiry_ns: u64,
    /// Periodic reload interval in nanoseconds (0 = one-shot).
    interval_ns: u64,
    /// Accumulated expirations already accounted for, plus edge counter.
    pending_expirations: u64,
    edge_seq: u64,
}

impl TimerFdInner {
    fn sample_expirations(&mut self, now_ns: u64) -> u64 {
        if self.next_expiry_ns != 0 && now_ns >= self.next_expiry_ns {
            let elapsed = now_ns - self.next_expiry_ns;
            if self.interval_ns > 0 {
                let extra = elapsed / self.interval_ns;
                let fired = 1 + extra;
                self.pending_expirations = self.pending_expirations.saturating_add(fired);
                self.next_expiry_ns = self
                    .next_expiry_ns
                    .saturating_add(fired.saturating_mul(self.interval_ns));
            } else {
                self.pending_expirations = self.pending_expirations.saturating_add(1);
                self.next_expiry_ns = 0;
            }
            self.edge_seq = self.edge_seq.wrapping_add(1);
        }
        self.pending_expirations
    }
}

/// Linux `timerfd` object implementing [`FileOps`].
pub struct TimerFd {
    ino: InodeId,
    clockid: ClockId,
    flags: AtomicU32,
    inner: SpinLock<TimerFdInner>,
    waitq: WaitQueue,
}

impl TimerFd {
    pub fn new(clockid: ClockId, flags: u32) -> SysResult<Arc<Self>> {
        let valid = TFD_NONBLOCK | TFD_CLOEXEC;
        if (flags & !valid) != 0 {
            return Err(Errno::EINVAL);
        }
        let open_flags = if (flags & TFD_NONBLOCK) != 0 {
            OpenFlags::O_RDONLY | OpenFlags::O_NONBLOCK
        } else {
            OpenFlags::O_RDONLY
        };
        Ok(Arc::new(Self {
            ino: NEXT_ANON_INO.fetch_add(1, Ordering::Relaxed),
            clockid,
            flags: AtomicU32::new(open_flags.bits()),
            inner: SpinLock::with_rank(
                TimerFdInner {
                    next_expiry_ns: 0,
                    interval_ns: 0,
                    pending_expirations: 0,
                    edge_seq: 0,
                },
                LockRank::File,
            ),
            waitq: WaitQueue::new(),
        }))
    }

    pub fn clockid(&self) -> ClockId {
        self.clockid
    }

    /// Arm or disarm the timer (`timerfd_settime`), returning the previous timer specification.
    pub fn settime(&self, flags: u32, new_val: Itimerspec) -> SysResult<Itimerspec> {
        if !new_val.it_value.is_valid() || !new_val.it_interval.is_valid() {
            return Err(Errno::EINVAL);
        }
        let now = monotonic_now_ns();
        let mut inner = self.inner.lock();
        let old = self.gettime_locked(&inner, now);

        let val_ns = new_val.it_value.to_nanos();
        let int_ns = new_val.it_interval.to_nanos();
        inner.pending_expirations = 0;
        inner.interval_ns = int_ns;
        if val_ns == 0 {
            inner.next_expiry_ns = 0;
        } else if (flags & TFD_TIMER_ABSTIME) != 0 {
            inner.next_expiry_ns = val_ns;
        } else {
            inner.next_expiry_ns = now.saturating_add(val_ns);
        }
        inner.edge_seq = inner.edge_seq.wrapping_add(1);
        drop(inner);
        self.waitq.wake_all();
        Ok(old)
    }

    /// Query remaining time and interval (`timerfd_gettime`).
    pub fn gettime(&self) -> Itimerspec {
        let now = monotonic_now_ns();
        let inner = self.inner.lock();
        self.gettime_locked(&inner, now)
    }

    fn gettime_locked(&self, inner: &TimerFdInner, now: u64) -> Itimerspec {
        let rem = if inner.next_expiry_ns > now {
            inner.next_expiry_ns - now
        } else {
            0
        };
        Itimerspec {
            it_interval: Timespec::from_nanos(inner.interval_ns),
            it_value: Timespec::from_nanos(rem),
        }
    }

    pub(crate) fn edge_seq(&self) -> (u64, u64) {
        let now = monotonic_now_ns();
        let mut inner = self.inner.lock();
        let _ = inner.sample_expirations(now);
        (inner.edge_seq, 0)
    }
}

impl FileOps for TimerFd {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.len() < 8 {
            return Err(Errno::EINVAL);
        }
        loop {
            let now = monotonic_now_ns();
            let next_exp = {
                let mut inner = self.inner.lock();
                let exp = inner.sample_expirations(now);
                if exp > 0 {
                    inner.pending_expirations = 0;
                    buf[..8].copy_from_slice(&exp.to_le_bytes());
                    return Ok(8);
                }
                inner.next_expiry_ns
            };
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() || next_exp == 0 {
                return Err(Errno::EAGAIN);
            }
            let sleep_ns = next_exp.saturating_sub(now);
            if let Some(sched) = KernelServices::sched() {
                sched.sleep_ns(sleep_ns)?;
            } else {
                #[cfg(test)]
                std::thread::sleep(std::time::Duration::from_nanos(sleep_ns.min(10_000_000)));
                #[cfg(not(test))]
                return Err(Errno::EAGAIN);
            }
        }
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let now = monotonic_now_ns();
        let mut inner = self.inner.lock();
        let exp = inner.sample_expirations(now);
        if exp > 0 {
            events & PollEvents::POLLIN
        } else {
            PollEvents::EMPTY
        }
    }

    fn poll_event_gen(&self) -> u64 {
        self.edge_seq().0.wrapping_add(1)
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.waitq.subscribe(wq);
        true
    }

    fn next_poll_deadline_ns(&self) -> Option<u64> {
        let inner = self.inner.lock();
        if inner.pending_expirations > 0 {
            return Some(monotonic_now_ns());
        }
        if inner.next_expiry_ns == 0 {
            None
        } else {
            Some(inner.next_expiry_ns)
        }
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(anon_stat(self.ino))
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn timerfd_settime(
        &self,
        flags: i32,
        interval_ns: u64,
        value_ns: u64,
    ) -> SysResult<(u64, u64)> {
        let old = self.settime(
            flags as u32,
            Itimerspec {
                it_interval: Timespec::from_nanos(interval_ns),
                it_value: Timespec::from_nanos(value_ns),
            },
        )?;
        Ok((old.it_interval.to_nanos(), old.it_value.to_nanos()))
    }

    fn timerfd_gettime(&self) -> SysResult<(u64, u64)> {
        let cur = self.gettime();
        Ok((cur.it_interval.to_nanos(), cur.it_value.to_nanos()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
