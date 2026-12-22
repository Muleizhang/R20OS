//! Test-only fallback implementations of `pipe`, `eventfd`, `timerfd`, and `memfd`
//! used strictly when `r20-abi` host unit tests run without `r20-vfs` / `r20-mm` registered.
//! Completely excluded from production kernel binaries via `#[cfg(test)]`.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use r20_core::addr::{VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::FrameRef;
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock, WaitQueue};
use r20_core::time::{ClockId, Timespec};
use r20_core::vfs_iface::{FileMode, FileOps, KStat, OpenFlags, SeekFrom};

use crate::process::{current_clock_timespec, monotonic_now_ns, next_anon_ino};
use crate::types::{
    ITimerSpec, EFD_NONBLOCK, EFD_SEMAPHORE, FIONREAD, F_SEAL_GROW, F_SEAL_SEAL, F_SEAL_SHRINK,
    F_SEAL_WRITE, TFD_NONBLOCK, TFD_TIMER_ABSTIME,
};

use crate::process::DEFAULT_PIPE_CAPACITY;

// =============================================================================
// AbiPipe — zero-copy page-chunked pipe with O(1) `splice_to` and `tee_to`
// =============================================================================

const ABI_PIPE_MAX_CHUNKS: usize = DEFAULT_PIPE_CAPACITY / PAGE_SIZE;

#[derive(Clone)]
struct AbiPipeChunk {
    page: Arc<[u8; PAGE_SIZE]>,
    offset: usize,
    len: usize,
}

struct PipeInner {
    chunks: VecDeque<AbiPipeChunk>,
    total_bytes: usize,
    readers: usize,
    writers: usize,
}

impl PipeInner {
    fn free_bytes(&self) -> usize {
        DEFAULT_PIPE_CAPACITY.saturating_sub(self.total_bytes)
    }

    fn write_bytes(&mut self, mut src: &[u8]) -> usize {
        let mut written = 0usize;
        while !src.is_empty() && self.chunks.len() < ABI_PIPE_MAX_CHUNKS && self.free_bytes() > 0 {
            let take = src.len().min(PAGE_SIZE).min(self.free_bytes());
            // Coalesce into tail chunk if exclusively owned and space remains.
            if let Some(back) = self.chunks.back_mut() {
                let tail_end = back.offset + back.len;
                let rem = PAGE_SIZE - tail_end;
                if rem > 0 {
                    if let Some(buf) = Arc::get_mut(&mut back.page) {
                        let c = take.min(rem);
                        buf[tail_end..tail_end + c].copy_from_slice(&src[..c]);
                        back.len += c;
                        self.total_bytes += c;
                        written += c;
                        src = &src[c..];
                        continue;
                    }
                }
            }
            let mut page = Arc::new([0u8; PAGE_SIZE]);
            // SAFETY/uniqueness: freshly created `Arc`, `get_mut` always succeeds.
            if let Some(buf) = Arc::get_mut(&mut page) {
                buf[..take].copy_from_slice(&src[..take]);
            }
            self.chunks.push_back(AbiPipeChunk {
                page,
                offset: 0,
                len: take,
            });
            self.total_bytes += take;
            written += take;
            src = &src[take..];
        }
        written
    }

    fn read_bytes(&mut self, mut dst: &mut [u8]) -> usize {
        let mut read = 0usize;
        while !dst.is_empty() {
            let Some(front) = self.chunks.front_mut() else {
                break;
            };
            let take = dst.len().min(front.len);
            dst[..take].copy_from_slice(&front.page[front.offset..front.offset + take]);
            front.offset += take;
            front.len -= take;
            self.total_bytes -= take;
            read += take;
            if front.len == 0 {
                self.chunks.pop_front();
            }
            dst = &mut dst[take..];
        }
        read
    }
}

pub struct AbiPipeRead {
    ino: u64,
    inner: Arc<SpinLock<PipeInner>>,
    read_wq: Arc<WaitQueue>,
    write_wq: Arc<WaitQueue>,
    flags: AtomicU32,
}

pub struct AbiPipeWrite {
    ino: u64,
    inner: Arc<SpinLock<PipeInner>>,
    read_wq: Arc<WaitQueue>,
    write_wq: Arc<WaitQueue>,
    flags: AtomicU32,
}

/// Create a connected `(read_end, write_end)` zero-copy chunked pipe pair.
pub fn create_abi_pipe(flags: OpenFlags) -> (Arc<AbiPipeRead>, Arc<AbiPipeWrite>) {
    let ino = next_anon_ino();
    let inner = Arc::new(SpinLock::with_rank(
        PipeInner {
            chunks: VecDeque::with_capacity(ABI_PIPE_MAX_CHUNKS),
            total_bytes: 0,
            readers: 1,
            writers: 1,
        },
        LockRank::File,
    ));
    let read_wq = Arc::new(WaitQueue::new());
    let write_wq = Arc::new(WaitQueue::new());
    let r = Arc::new(AbiPipeRead {
        ino,
        inner: Arc::clone(&inner),
        read_wq: Arc::clone(&read_wq),
        write_wq: Arc::clone(&write_wq),
        flags: AtomicU32::new((flags & OpenFlags::O_NONBLOCK).bits() | OpenFlags::O_RDONLY.bits()),
    });
    let w = Arc::new(AbiPipeWrite {
        ino,
        inner,
        read_wq,
        write_wq,
        flags: AtomicU32::new((flags & OpenFlags::O_NONBLOCK).bits() | OpenFlags::O_WRONLY.bits()),
    });
    (r, w)
}

impl AbiPipeRead {
    /// Zero-copy move of refcounted page chunks into `dst` pipe (canonical lock order by pointer).
    pub fn splice_to_abi_pipe(&self, dst: &AbiPipeWrite, len: usize) -> SysResult<usize> {
        if len == 0 {
            return Ok(0);
        }
        let s_ptr = Arc::as_ptr(&self.inner) as usize;
        let d_ptr = Arc::as_ptr(&dst.inner) as usize;
        if s_ptr == d_ptr {
            return Err(Errno::EINVAL);
        }
        let (mut s_in, mut d_in) = if s_ptr < d_ptr {
            let s = self.inner.lock();
            let d = dst.inner.lock();
            (s, d)
        } else {
            let d = dst.inner.lock();
            let s = self.inner.lock();
            (s, d)
        };
        if d_in.readers == 0 {
            return Err(Errno::EPIPE);
        }
        if s_in.total_bytes == 0 {
            return if s_in.writers == 0 {
                Ok(0)
            } else {
                Err(Errno::EAGAIN)
            };
        }
        let mut moved = 0usize;
        while moved < len && d_in.chunks.len() < ABI_PIPE_MAX_CHUNKS && d_in.free_bytes() > 0 {
            let Some(mut front) = s_in.chunks.pop_front() else {
                break;
            };
            let want = (len - moved).min(d_in.free_bytes());
            if front.len <= want {
                let n = front.len;
                s_in.total_bytes -= n;
                d_in.total_bytes += n;
                d_in.chunks.push_back(front);
                moved += n;
            } else {
                let take_chunk = AbiPipeChunk {
                    page: Arc::clone(&front.page),
                    offset: front.offset,
                    len: want,
                };
                front.offset += want;
                front.len -= want;
                s_in.total_bytes -= want;
                s_in.chunks.push_front(front);
                d_in.total_bytes += want;
                d_in.chunks.push_back(take_chunk);
                moved += want;
            }
        }
        if moved > 0 {
            dst.read_wq.wake_all();
            self.write_wq.wake_all();
            KernelServices::notify_io_event();
            Ok(moved)
        } else {
            Err(Errno::EAGAIN)
        }
    }

    /// Zero-copy non-destructive duplication of page chunks into `dst` pipe (`sys_tee`).
    pub fn tee_to_abi_pipe(&self, dst: &AbiPipeWrite, len: usize) -> SysResult<usize> {
        if len == 0 {
            return Ok(0);
        }
        let s_ptr = Arc::as_ptr(&self.inner) as usize;
        let d_ptr = Arc::as_ptr(&dst.inner) as usize;
        if s_ptr == d_ptr {
            return Err(Errno::EINVAL);
        }
        let (s_in, mut d_in) = if s_ptr < d_ptr {
            let s = self.inner.lock();
            let d = dst.inner.lock();
            (s, d)
        } else {
            let d = dst.inner.lock();
            let s = self.inner.lock();
            (s, d)
        };
        if d_in.readers == 0 {
            return Err(Errno::EPIPE);
        }
        if s_in.total_bytes == 0 {
            return if s_in.writers == 0 {
                Ok(0)
            } else {
                Err(Errno::EAGAIN)
            };
        }
        let mut copied = 0usize;
        for chunk in s_in.chunks.iter() {
            if copied >= len || d_in.chunks.len() >= ABI_PIPE_MAX_CHUNKS || d_in.free_bytes() == 0 {
                break;
            }
            let take = chunk.len.min(len - copied).min(d_in.free_bytes());
            d_in.chunks.push_back(AbiPipeChunk {
                page: Arc::clone(&chunk.page),
                offset: chunk.offset,
                len: take,
            });
            d_in.total_bytes += take;
            copied += take;
        }
        if copied > 0 {
            dst.read_wq.wake_all();
            KernelServices::notify_io_event();
            Ok(copied)
        } else {
            Err(Errno::EAGAIN)
        }
    }

    /// Non-destructively copy up to `dst.len()` buffered bytes (fallback for non-AbiPipe `tee`).
    pub fn peek(&self, dst: &mut [u8]) -> SysResult<usize> {
        let g = self.inner.lock();
        if g.total_bytes == 0 {
            if g.writers == 0 {
                return Ok(0);
            }
            return Err(Errno::EAGAIN);
        }
        let mut copied = 0usize;
        for chunk in g.chunks.iter() {
            if copied >= dst.len() {
                break;
            }
            let take = chunk.len.min(dst.len() - copied);
            dst[copied..copied + take]
                .copy_from_slice(&chunk.page[chunk.offset..chunk.offset + take]);
            copied += take;
        }
        Ok(copied)
    }

    pub fn capacity(&self) -> usize {
        DEFAULT_PIPE_CAPACITY
    }

    pub fn available(&self) -> usize {
        self.inner.lock().total_bytes
    }
}

impl Drop for AbiPipeRead {
    fn drop(&mut self) {
        {
            let mut g = self.inner.lock();
            g.readers = g.readers.saturating_sub(1);
        }
        self.write_wq.wake_all();
        KernelServices::notify_io_event();
    }
}

impl Drop for AbiPipeWrite {
    fn drop(&mut self) {
        {
            let mut g = self.inner.lock();
            g.writers = g.writers.saturating_sub(1);
        }
        self.read_wq.wake_all();
        KernelServices::notify_io_event();
    }
}

impl FileOps for AbiPipeRead {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let res_opt = {
                let mut g = self.inner.lock();
                if g.total_bytes > 0 {
                    Some(g.read_bytes(buf))
                } else if g.writers == 0 {
                    Some(0) // EOF
                } else {
                    None
                }
            };
            if let Some(n) = res_opt {
                if n > 0 {
                    self.write_wq.wake_all();
                    KernelServices::notify_io_event();
                }
                return Ok(n);
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock()
                || KernelServices::sched().is_none()
            {
                return Err(Errno::EAGAIN);
            }
            self.read_wq.wait_until(|| {
                let g = self.inner.lock();
                g.total_bytes > 0 || g.writers == 0
            })?;
        }
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        if cmd == FIONREAD {
            let n = self.inner.lock().total_bytes as i32;
            crate::usercopy::write_user_val(VirtAddr::new(arg as u64), &n)?;
            return Ok(0);
        }
        Err(Errno::ENOTTY)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let g = self.inner.lock();
        let mut out = PollEvents::EMPTY;
        if g.total_bytes > 0 && events.contains(PollEvents::POLLIN) {
            out |= PollEvents::POLLIN;
        }
        if g.writers == 0 {
            out |= PollEvents::POLLHUP;
        }
        out
    }

    fn poll_event_gen(&self) -> u64 {
        self.read_wq.current_seq().wrapping_add(1)
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.read_wq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 2,
            st_ino: self.ino,
            st_mode: FileMode::fifo(0o600).bits(),
            st_nlink: 1,
            st_blksize: 4096,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        let nb = (flags & OpenFlags::O_NONBLOCK).bits();
        self.flags
            .store(nb | OpenFlags::O_RDONLY.bits(), Ordering::Relaxed);
        Ok(())
    }

    fn splice_to(&self, dst: &dyn FileOps, len: usize) -> SysResult<usize> {
        if let Some(pw) = dst.as_any().downcast_ref::<AbiPipeWrite>() {
            return self.splice_to_abi_pipe(pw, len);
        }
        Err(Errno::ENOSYS)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl FileOps for AbiPipeWrite {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let wrote = {
                let mut g = self.inner.lock();
                if g.readers == 0 {
                    return Err(Errno::EPIPE);
                }
                if g.free_bytes() > 0 && g.chunks.len() < ABI_PIPE_MAX_CHUNKS {
                    Some(g.write_bytes(buf))
                } else {
                    None
                }
            };
            if let Some(n) = wrote {
                if n > 0 {
                    self.read_wq.wake_all();
                    KernelServices::notify_io_event();
                }
                return Ok(n);
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock()
                || KernelServices::sched().is_none()
            {
                return Err(Errno::EAGAIN);
            }
            self.write_wq.wait_until(|| {
                let g = self.inner.lock();
                g.readers == 0 || (g.free_bytes() > 0 && g.chunks.len() < ABI_PIPE_MAX_CHUNKS)
            })?;
        }
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let g = self.inner.lock();
        let mut out = PollEvents::EMPTY;
        if g.readers == 0 {
            out |= PollEvents::POLLERR;
        } else if g.free_bytes() > 0
            && g.chunks.len() < ABI_PIPE_MAX_CHUNKS
            && events.contains(PollEvents::POLLOUT)
        {
            out |= PollEvents::POLLOUT;
        }
        out
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.write_wq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 2,
            st_ino: self.ino,
            st_mode: FileMode::fifo(0o600).bits(),
            st_nlink: 1,
            st_blksize: 4096,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        let nb = (flags & OpenFlags::O_NONBLOCK).bits();
        self.flags
            .store(nb | OpenFlags::O_WRONLY.bits(), Ordering::Relaxed);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// =============================================================================
// AbiEventFd — Linux eventfd2 implementation
// =============================================================================

pub struct AbiEventFd {
    ino: u64,
    counter: SpinLock<u64>,
    waitq: WaitQueue,
    event_gen: AtomicU64,
    semaphore: bool,
    flags: AtomicU32,
}

impl AbiEventFd {
    pub fn new(initval: u64, efd_flags: u32) -> Arc<Self> {
        let open_flags = if (efd_flags & EFD_NONBLOCK) != 0 {
            OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK
        } else {
            OpenFlags::O_RDWR
        };
        Arc::new(Self {
            ino: next_anon_ino(),
            counter: SpinLock::with_rank(initval, LockRank::File),
            waitq: WaitQueue::new(),
            event_gen: AtomicU64::new(1),
            semaphore: (efd_flags & EFD_SEMAPHORE) != 0,
            flags: AtomicU32::new(open_flags.bits()),
        })
    }
}

impl FileOps for AbiEventFd {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.len() < 8 {
            return Err(Errno::EINVAL);
        }
        loop {
            let val_opt = {
                let mut cnt = self.counter.lock();
                if *cnt > 0 {
                    let val = if self.semaphore {
                        *cnt -= 1;
                        1u64
                    } else {
                        let v = *cnt;
                        *cnt = 0;
                        v
                    };
                    Some(val)
                } else {
                    None
                }
            };
            if let Some(val) = val_opt {
                buf[..8].copy_from_slice(&val.to_ne_bytes());
                self.waitq.wake_all();
                KernelServices::notify_io_event();
                return Ok(8);
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock()
                || KernelServices::sched().is_none()
            {
                return Err(Errno::EAGAIN);
            }
            self.waitq.wait_until(|| *self.counter.lock() > 0)?;
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if buf.len() < 8 {
            return Err(Errno::EINVAL);
        }
        let add = u64::from_ne_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        if add == u64::MAX {
            return Err(Errno::EINVAL);
        }
        loop {
            let written = {
                let mut cnt = self.counter.lock();
                if let Some(new_val) = cnt.checked_add(add) {
                    if new_val < u64::MAX {
                        *cnt = new_val;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if written {
                self.event_gen.fetch_add(1, Ordering::Release);
                self.waitq.wake_all();
                KernelServices::notify_io_event();
                return Ok(8);
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock()
                || KernelServices::sched().is_none()
            {
                return Err(Errno::EAGAIN);
            }
            self.waitq.wait_until(|| {
                let cnt = *self.counter.lock();
                cnt.checked_add(add).map_or(false, |v| v < u64::MAX)
            })?;
        }
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let cnt = *self.counter.lock();
        let mut out = PollEvents::EMPTY;
        if cnt > 0 && events.contains(PollEvents::POLLIN) {
            out |= PollEvents::POLLIN;
        }
        if cnt < u64::MAX - 1 && events.contains(PollEvents::POLLOUT) {
            out |= PollEvents::POLLOUT;
        }
        out
    }

    fn poll_event_gen(&self) -> u64 {
        self.event_gen.load(Ordering::Acquire)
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

// =============================================================================
// AbiTimerFd — Linux timerfd_create / settime / gettime implementation
// =============================================================================

struct TimerFdState {
    next_expire_ns: u64, // 0 = disarmed
    interval_ns: u64,
    expirations: u64,
}

pub struct AbiTimerFd {
    ino: u64,
    clock: ClockId,
    state: SpinLock<TimerFdState>,
    waitq: WaitQueue,
    event_gen: AtomicU64,
    flags: AtomicU32,
}

impl AbiTimerFd {
    pub fn new(clock: ClockId, tfd_flags: u32) -> Arc<Self> {
        let open_flags = if (tfd_flags & TFD_NONBLOCK) != 0 {
            OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK
        } else {
            OpenFlags::O_RDWR
        };
        Arc::new(Self {
            ino: next_anon_ino(),
            clock,
            state: SpinLock::with_rank(
                TimerFdState {
                    next_expire_ns: 0,
                    interval_ns: 0,
                    expirations: 0,
                },
                LockRank::File,
            ),
            waitq: WaitQueue::new(),
            event_gen: AtomicU64::new(1),
            flags: AtomicU32::new(open_flags.bits()),
        })
    }

    fn now_ns(&self) -> u64 {
        current_clock_timespec(self.clock).to_nanos()
    }

    fn advance_locked(&self, st: &mut TimerFdState, now: u64) {
        if st.next_expire_ns == 0 || now < st.next_expire_ns {
            return;
        }
        if st.interval_ns == 0 {
            st.expirations = st.expirations.saturating_add(1);
            st.next_expire_ns = 0;
        } else {
            let elapsed = now - st.next_expire_ns;
            let ticks = (elapsed / st.interval_ns) + 1;
            st.expirations = st.expirations.saturating_add(ticks);
            st.next_expire_ns = st
                .next_expire_ns
                .saturating_add(ticks.saturating_mul(st.interval_ns));
        }
        self.event_gen.fetch_add(1, Ordering::Release);
    }

    pub fn settime(&self, flags: u32, new_val: &ITimerSpec) -> SysResult<ITimerSpec> {
        if !new_val.it_value.is_valid() || !new_val.it_interval.is_valid() {
            return Err(Errno::EINVAL);
        }
        let now = self.now_ns();
        let mut st = self.state.lock();
        let old = self.gettime_locked(&mut st, now);

        let val_ns = new_val.it_value.to_nanos();
        let int_ns = new_val.it_interval.to_nanos();
        st.expirations = 0;
        st.interval_ns = int_ns;
        if val_ns == 0 {
            st.next_expire_ns = 0;
        } else if (flags & TFD_TIMER_ABSTIME) != 0 {
            st.next_expire_ns = val_ns;
        } else {
            st.next_expire_ns = now.saturating_add(val_ns);
        }
        drop(st);
        self.waitq.wake_all();
        Ok(old)
    }

    pub fn gettime(&self) -> ITimerSpec {
        let now = self.now_ns();
        let mut st = self.state.lock();
        self.gettime_locked(&mut st, now)
    }

    fn gettime_locked(&self, st: &mut TimerFdState, now: u64) -> ITimerSpec {
        self.advance_locked(st, now);
        let rem = if st.next_expire_ns > now {
            st.next_expire_ns - now
        } else {
            0
        };
        ITimerSpec {
            it_interval: Timespec::from_nanos(st.interval_ns),
            it_value: Timespec::from_nanos(rem),
        }
    }
}

impl FileOps for AbiTimerFd {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.len() < 8 {
            return Err(Errno::EINVAL);
        }
        loop {
            let now = self.now_ns();
            let sleep_hint = {
                let mut st = self.state.lock();
                self.advance_locked(&mut st, now);
                if st.expirations > 0 {
                    let count = st.expirations;
                    st.expirations = 0;
                    buf[..8].copy_from_slice(&count.to_ne_bytes());
                    return Ok(8);
                }
                if st.next_expire_ns == 0 {
                    return Err(Errno::EAGAIN);
                }
                st.next_expire_ns.saturating_sub(now)
            };
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
                return Err(Errno::EAGAIN);
            }
            if let Some(sched) = KernelServices::sched() {
                sched.sleep_ns(sleep_hint.min(10_000_000))?;
            } else {
                return Err(Errno::EAGAIN);
            }
        }
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let now = self.now_ns();
        let mut st = self.state.lock();
        self.advance_locked(&mut st, now);
        if st.expirations > 0 && events.contains(PollEvents::POLLIN) {
            PollEvents::POLLIN
        } else {
            PollEvents::EMPTY
        }
    }

    fn poll_event_gen(&self) -> u64 {
        self.event_gen.load(Ordering::Acquire)
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.waitq.subscribe(wq);
        true
    }

    fn next_poll_deadline_ns(&self) -> Option<u64> {
        let st = self.state.lock();
        if st.expirations > 0 {
            return Some(monotonic_now_ns());
        }
        if st.next_expire_ns == 0 {
            return None;
        }
        let target = st.next_expire_ns;
        drop(st);
        match self.clock {
            ClockId::Monotonic
            | ClockId::MonotonicCoarse
            | ClockId::MonotonicRaw
            | ClockId::Boottime => Some(target),
            _ => {
                let rem = target.saturating_sub(self.now_ns());
                Some(monotonic_now_ns().saturating_add(rem))
            }
        }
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
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Relaxed);
        Ok(())
    }

    fn timerfd_settime(&self, flags: i32, interval_ns: u64, value_ns: u64) -> SysResult<(u64, u64)> {
        let spec = ITimerSpec {
            it_interval: Timespec::from_nanos(interval_ns),
            it_value: Timespec::from_nanos(value_ns),
        };
        let old = self.settime(flags as u32, &spec)?;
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


// =============================================================================
// AbiMemFd — fallback in-memory file with Linux seals & mmap_frame support
// =============================================================================

struct MemFdInner {
    data: Vec<u8>,
    frames: BTreeMap<u64, FrameRef>,
    offset: usize,
    seals: u32,
    allow_sealing: bool,
}

pub struct AbiMemFd {
    ino: u64,
    name: String,
    inner: SpinLock<MemFdInner>,
    flags: AtomicU32,
}

impl AbiMemFd {
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn new(name: &str, mfd_flags: u32) -> Arc<Self> {
        let allow_sealing = (mfd_flags & crate::types::MFD_ALLOW_SEALING) != 0;
        let initial_seals = if allow_sealing { 0 } else { F_SEAL_SEAL };
        Arc::new(Self {
            ino: next_anon_ino(),
            name: name.to_string(),
            inner: SpinLock::with_rank(
                MemFdInner {
                    data: Vec::new(),
                    frames: BTreeMap::new(),
                    offset: 0,
                    seals: initial_seals,
                    allow_sealing,
                },
                LockRank::File,
            ),
            flags: AtomicU32::new(OpenFlags::O_RDWR.bits()),
        })
    }

    pub fn add_seals(&self, seals: u32) -> SysResult<()> {
        let mut g = self.inner.lock();
        if !g.allow_sealing || (g.seals & F_SEAL_SEAL) != 0 {
            return Err(Errno::EPERM);
        }
        let known = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE
            | crate::types::F_SEAL_FUTURE_WRITE;
        if (seals & !known) != 0 {
            return Err(Errno::EINVAL);
        }
        g.seals |= seals;
        Ok(())
    }

    pub fn get_seals(&self) -> u32 {
        self.inner.lock().seals
    }
}

impl FileOps for AbiMemFd {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let mut g = self.inner.lock();
        if g.offset >= g.data.len() {
            return Ok(0);
        }
        let n = buf.len().min(g.data.len() - g.offset);
        buf[..n].copy_from_slice(&g.data[g.offset..g.offset + n]);
        g.offset += n;
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let mut g = self.inner.lock();
        if (g.seals & F_SEAL_WRITE) != 0 {
            return Err(Errno::EPERM);
        }
        let end = g.offset.checked_add(buf.len()).ok_or(Errno::EFBIG)?;
        if end > g.data.len() {
            if (g.seals & F_SEAL_GROW) != 0 {
                return Err(Errno::EPERM);
            }
            g.data.resize(end, 0);
        }
        let off = g.offset;
        g.data[off..end].copy_from_slice(buf);
        g.offset = end;
        Ok(buf.len())
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        let g = self.inner.lock();
        let off = offset as usize;
        if off >= g.data.len() {
            return Ok(0);
        }
        let n = buf.len().min(g.data.len() - off);
        buf[..n].copy_from_slice(&g.data[off..off + n]);
        Ok(n)
    }

    fn pwrite(&self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        let mut g = self.inner.lock();
        if (g.seals & F_SEAL_WRITE) != 0 {
            return Err(Errno::EPERM);
        }
        let off = offset as usize;
        let end = off.checked_add(buf.len()).ok_or(Errno::EFBIG)?;
        if end > g.data.len() {
            if (g.seals & F_SEAL_GROW) != 0 {
                return Err(Errno::EPERM);
            }
            g.data.resize(end, 0);
        }
        g.data[off..end].copy_from_slice(buf);
        Ok(buf.len())
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let mut g = self.inner.lock();
        let base: i64 = match pos {
            SeekFrom::Start(o) => o as i64,
            SeekFrom::Current(d) => (g.offset as i64).checked_add(d).ok_or(Errno::EINVAL)?,
            SeekFrom::End(d) => (g.data.len() as i64).checked_add(d).ok_or(Errno::EINVAL)?,
        };
        if base < 0 {
            return Err(Errno::EINVAL);
        }
        g.offset = base as usize;
        Ok(base as u64)
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        let mut g = self.inner.lock();
        let new_len = len as usize;
        if new_len < g.data.len() && (g.seals & F_SEAL_SHRINK) != 0 {
            return Err(Errno::EPERM);
        }
        if new_len > g.data.len() && (g.seals & F_SEAL_GROW) != 0 {
            return Err(Errno::EPERM);
        }
        g.data.resize(new_len, 0);
        Ok(())
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        let mut g = self.inner.lock();
        if let Some(frame) = g.frames.get(&page_offset) {
            return Ok(frame.clone());
        }
        let fa = KernelServices::frame_alloc().ok_or(Errno::ENOMEM)?;
        let frame = fa.alloc_4k_zeroed()?;
        let hhdm = KernelServices::hal().map(|h| h.hhdm_offset()).unwrap_or(0);
        let byte_off = (page_offset as usize).saturating_mul(PAGE_SIZE);
        if byte_off < g.data.len() {
            let n = PAGE_SIZE.min(g.data.len() - byte_off);
            let dst = frame.pa().to_virt(hhdm).as_mut_ptr::<u8>();
            // SAFETY: freshly allocated 4 KiB physical page accessible via HHDM.
            unsafe {
                core::ptr::copy_nonoverlapping(g.data.as_ptr().add(byte_off), dst, n);
            }
        }
        g.frames.insert(page_offset, frame.clone());
        Ok(frame)
    }

    fn stat(&self) -> SysResult<KStat> {
        let len = self.inner.lock().data.len();
        Ok(KStat {
            st_dev: 4,
            st_ino: self.ino,
            st_mode: FileMode::reg(0o600).bits(),
            st_nlink: 1,
            st_size: len as i64,
            st_blksize: 4096,
            st_blocks: ((len + 511) / 512) as i64,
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

    fn memfd_add_seals(&self, seals: u32) -> SysResult<()> {
        self.add_seals(seals)
    }

    fn memfd_get_seals(&self) -> SysResult<u32> {
        Ok(self.get_seals())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

