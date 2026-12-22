//! Per-process Linux ABI context: FD table, CWD, credentials, rlimits, epoll, timerfd,
//! eventfd, pipe, memfd, and socket FileOps adapters.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};

use r20_core::addr::{VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::TrapRegs;
use r20_core::mm_iface::FrameRef;
use r20_core::net_iface::SocketOps;
use r20_core::sched_iface::{CloneFlags, Pid, SignalSet, Tid};
use r20_core::services::{KernelServices, ProcInfo};
use r20_core::sync::{CachePadded, LockRank, PollEvents, SpinLock, WaitQueue, WaitToken};
use r20_core::time::{ClockId, Timespec, NSEC_PER_SEC};
use r20_core::vfs_iface::{
    FileMode, FileOps, KStat, OpenFlags, SeekFrom, POLL_HW_DRIVER, POLL_HW_NET,
};

use crate::types::{
    CapUserData, EpollEvent, ITimerSpec, LinuxFlock, RLimit, SigAltStack, EFD_NONBLOCK,
    EFD_SEMAPHORE, EPOLL_CTL_ADD, EPOLL_CTL_DEL, EPOLL_CTL_MOD, FIONREAD, F_GETLK, F_OFD_GETLK,
    F_OFD_SETLK, F_OFD_SETLKW, F_RDLCK, F_SEAL_GROW, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_WRITE,
    F_SETLKW, F_UNLCK, F_WRLCK, LOCK_EX, LOCK_NB, LOCK_SH, LOCK_UN, RLIMIT_AS,
    RLIMIT_CORE, RLIMIT_CPU, RLIMIT_DATA, RLIMIT_FSIZE, RLIMIT_LOCKS, RLIMIT_MEMLOCK,
    RLIMIT_MSGQUEUE, RLIMIT_NICE, RLIMIT_NOFILE, RLIMIT_NPROC, RLIMIT_RSS, RLIMIT_RTPRIO,
    RLIMIT_RTTIME, RLIMIT_SIGPENDING, RLIMIT_STACK, RLIM_INFINITY, RLIM_NLIMITS, SEEK_CUR,
    SEEK_END, SEEK_SET, TCGETS, TFD_NONBLOCK, TFD_TIMER_ABSTIME, TIOCGPGRP, TIOCGWINSZ, TIOCSPGRP,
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

// =============================================================================
// AbiPipe — zero-copy page-chunked pipe with O(1) `splice_to` and `tee_to`
// =============================================================================

pub const DEFAULT_PIPE_CAPACITY: usize = 65536;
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
    if let Some(pipe) = file.as_any().downcast_ref::<AbiPipeRead>() {
        return pipe.available();
    }
    0
}

pub struct AbiEpoll {
    ino: u64,
    interests: SpinLock<BTreeMap<i32, EpollInterest>>,
    wake_wq: Arc<WaitQueue>,
}

impl AbiEpoll {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            ino: next_anon_ino(),
            interests: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            wake_wq: Arc::new(WaitQueue::new()),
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
                // Subscribe outside `self.interests` lock to preserve strict LockRank!
                let subscribed = file.subscribe_poll(&self.wake_wq);
                let mut map = self.interests.lock();
                if map.contains_key(&fd) {
                    return Err(Errno::EEXIST);
                }
                map.insert(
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
                Ok(())
            }
            EPOLL_CTL_MOD => {
                let ev = ev.ok_or(Errno::EFAULT)?;
                let sub_new = file.as_ref().map(|f| f.subscribe_poll(&self.wake_wq));
                let mut map = self.interests.lock();
                let entry = map.get_mut(&fd).ok_or(Errno::ENOENT)?;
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
                Ok(())
            }
            EPOLL_CTL_DEL => {
                let mut map = self.interests.lock();
                map.remove(&fd).ok_or(Errno::ENOENT)?;
                Ok(())
            }
            _ => Err(Errno::EINVAL),
        }
    }

    /// Collect `(hw_poll_flags, all_subscribed, min_timer_deadline_ns)` across armed interests
    /// without holding `self.interests` across child `FileOps` calls.
    fn poll_wait_meta(&self) -> (u8, bool, Option<u64>) {
        let mut fast_files: [Option<(Arc<dyn FileOps>, bool)>; 8] =
            [None, None, None, None, None, None, None, None];
        let mut fast_len = 0usize;
        let mut heap_files: Vec<(Arc<dyn FileOps>, bool)> = Vec::new();
        {
            let map = self.interests.lock();
            if map.len() <= 8 {
                for entry in map.values() {
                    if entry.armed {
                        fast_files[fast_len] = Some((Arc::clone(&entry.file), entry.subscribed));
                        fast_len += 1;
                    }
                }
            } else {
                heap_files.extend(
                    map.values()
                        .filter(|e| e.armed)
                        .map(|e| (Arc::clone(&e.file), e.subscribed)),
                );
            }
        }
        let mut hw_flags = 0u8;
        let mut all_subscribed = true;
        let mut min_deadline: Option<u64> = None;
        let mut visit = |(f, sub): &(Arc<dyn FileOps>, bool)| {
            if !*sub {
                all_subscribed = false;
            }
            hw_flags |= f.hw_poll_flags();
            if let Some(d) = f.next_poll_deadline_ns() {
                min_deadline = Some(min_deadline.map_or(d, |cur| cur.min(d)));
            }
        };
        if heap_files.is_empty() {
            for item in fast_files.iter().take(fast_len).flatten() {
                visit(item);
            }
        } else {
            for item in &heap_files {
                visit(item);
            }
        }
        (hw_flags, all_subscribed, min_deadline)
    }

    /// Scan all registered FDs into `out`, returning count written.
    /// Uses a zero-heap-allocation fast path when `<= 8` FDs are watched (common case).
    pub fn poll_into(&self, out: &mut [(PollEvents, u64)]) -> usize {
        let maxevents = out.len();
        if maxevents == 0 {
            return 0;
        }
        let mut fast_snap: [Option<EpollInterest>; 8] = [None, None, None, None, None, None, None, None];
        let mut fast_len = 0usize;
        let mut heap_snap: Vec<EpollInterest> = Vec::new();
        {
            let map = self.interests.lock();
            if map.len() <= 8 {
                for entry in map.values() {
                    if entry.armed {
                        fast_snap[fast_len] = Some(entry.clone());
                        fast_len += 1;
                    }
                }
            } else {
                heap_snap.extend(map.values().filter(|e| e.armed).cloned());
            }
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

        let mut eval_item = |item: &EpollInterest| {
            if ready_count >= maxevents {
                return;
            }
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
        };

        if heap_snap.is_empty() {
            for slot in fast_snap.iter().take(fast_len) {
                if let Some(ref item) = slot {
                    eval_item(item);
                }
            }
        } else {
            for item in &heap_snap {
                eval_item(item);
            }
        }

        if fast_upd_len > 0 || !heap_updates.is_empty() {
            let mut map = self.interests.lock();
            for &(fd, new_ready, new_readable, new_gen, stay_armed, triggered) in
                fast_updates.iter().take(fast_upd_len)
            {
                if let Some(entry) = map.get_mut(&fd) {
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
                if let Some(entry) = map.get_mut(&fd) {
                    entry.last_ready = new_ready;
                    entry.last_readable = new_readable;
                    entry.last_event_gen = new_gen;
                    entry.armed = stay_armed;
                    if triggered {
                        entry.edge_seq = entry.edge_seq.wrapping_add(1);
                    }
                }
            }
        }

        ready_count
    }

    /// Non-consuming readiness probe for nested `epoll` (`FileOps::poll` on an `AbiEpoll`).
    /// Never mutates `EPOLLET` edge latches or disarms `EPOLLONESHOT` interests, so the inner
    /// `epoll_wait` still observes every pending edge when the outer epoll wakes up (e.g.
    /// `libinput`'s internal epoll fd watched inside `wl_event_loop`'s epoll fd).
    fn has_ready_events(&self) -> bool {
        let mut fast_snap: [Option<EpollInterest>; 8] =
            [None, None, None, None, None, None, None, None];
        let mut fast_len = 0usize;
        let mut heap_snap: Vec<EpollInterest> = Vec::new();
        {
            let map = self.interests.lock();
            if map.len() <= 8 {
                for entry in map.values() {
                    if entry.armed {
                        fast_snap[fast_len] = Some(entry.clone());
                        fast_len += 1;
                    }
                }
            } else {
                heap_snap.extend(map.values().filter(|e| e.armed).cloned());
            }
        }
        let query_mask = (PollEvents::POLLIN
            | PollEvents::POLLPRI
            | PollEvents::POLLOUT
            | PollEvents::POLLERR
            | PollEvents::POLLHUP
            | PollEvents::POLLRDNORM
            | PollEvents::POLLWRNORM
            | PollEvents::POLLRDHUP)
            .bits();
        let check = |item: &EpollInterest| -> bool {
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
        };
        if heap_snap.is_empty() {
            fast_snap
                .iter()
                .take(fast_len)
                .flatten()
                .any(check)
        } else {
            heap_snap.iter().any(check)
        }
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
        self.poll_wait_meta().0
    }
    fn next_poll_deadline_ns(&self) -> Option<u64> {
        self.poll_wait_meta().2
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
            let n = self.poll_into(out);
            if n > 0 {
                return Ok(n);
            }
            let (hw_flags, all_subscribed, timer_deadline) = self.poll_wait_meta();
            if hw_flags != 0 {
                drive_io_poll_flags(hw_flags);
                let n = self.poll_into(out);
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
            let n2 = self.poll_into(out);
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

// =============================================================================
// Per-process File Descriptor Table (`FdTable`) — O(1) fast array for FDs 0..32
// =============================================================================

const FAST_FD_COUNT: usize = 32;

#[derive(Clone)]
pub struct FdEntry {
    pub file: Arc<dyn FileOps>,
    pub cloexec: bool,
    pub path: Option<String>,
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
        t.fast[0] = Some(FdEntry {
            file: stdin,
            cloexec: false,
            path: Some(String::from("/dev/console")),
            dir_offset: 0,
        });
        t.fast[1] = Some(FdEntry {
            file: stdout,
            cloexec: false,
            path: Some(String::from("/dev/console")),
            dir_offset: 0,
        });
        t.fast[2] = Some(FdEntry {
            file: stderr,
            cloexec: false,
            path: Some(String::from("/dev/console")),
            dir_offset: 0,
        });
        t
    }

    pub fn set_limit(&mut self, limit: usize) {
        self.limit = limit.max(3);
    }

    #[inline]
    pub fn get(&self, fd: i32) -> Option<FdEntry> {
        if fd < 0 {
            return None;
        }
        let u = fd as usize;
        if u < FAST_FD_COUNT {
            self.fast[u].clone()
        } else {
            self.overflow.get(&fd).cloned()
        }
    }

    #[inline]
    pub fn get_file(&self, fd: i32) -> SysResult<Arc<dyn FileOps>> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let u = fd as usize;
        if u < FAST_FD_COUNT {
            self.fast[u]
                .as_ref()
                .map(|e| Arc::clone(&e.file))
                .ok_or(Errno::EBADF)
        } else {
            self.overflow
                .get(&fd)
                .map(|e| Arc::clone(&e.file))
                .ok_or(Errno::EBADF)
        }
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
        path: Option<String>,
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
    pub fn alloc(&mut self, file: Arc<dyn FileOps>, cloexec: bool, path: Option<String>) -> SysResult<i32> {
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
    if file.as_any().downcast_ref::<AbiPipeRead>().is_some()
        || file.as_any().downcast_ref::<AbiPipeWrite>().is_some()
    {
        return format!("pipe:[{}]", ino);
    }
    if file.as_any().downcast_ref::<AbiEpoll>().is_some() {
        return String::from("anon_inode:[eventpoll]");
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
    /// Fallback brk pointer used only when no `AddressSpaceOps` is attached.
    pub fallback_brk: AtomicU64,
    /// Seals tracked for external `FileOps` memfds whose `ioctl` does not implement seal commands.
    pub external_seals: SpinLock<BTreeMap<u64, u32>>,
    /// Per-thread x86_64 FS/GS base mirror for `arch_prctl(ARCH_GET_FS / ARCH_GET_GS)`.
    pub thread_tls: SpinLock<BTreeMap<Tid, (usize, usize)>>,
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
            fallback_brk: AtomicU64::new(0x0000_0000_1000_0000),
            external_seals: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            thread_tls: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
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
            fallback_brk: AtomicU64::new(parent.fallback_brk.load(Ordering::Relaxed)),
            external_seals: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
            thread_tls: SpinLock::with_rank(BTreeMap::new(), LockRank::File),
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

    /// Resolve a `dirfd` + `path` pair into `(base_dir, path)` suitable for `VfsOps`.
    pub fn resolve_at_base(&self, dirfd: i32, path: &str) -> SysResult<String> {
        if path.starts_with('/') {
            return Ok(String::from("/"));
        }
        if dirfd == crate::types::AT_FDCWD {
            return Ok(self.cwd.lock().clone());
        }
        let entry = self.fd_table.lock().get(dirfd).ok_or(Errno::EBADF)?;
        if let Some(p) = entry.path {
            Ok(p)
        } else {
            Err(Errno::ENOTDIR)
        }
    }
}

/// Fast flag tracking whether any process has ever called `set*uid`/`set*gid` so default-root
/// `getuid`/`geteuid`/`getgid`/`getegid` avoid locking `PROCESS_TABLE` and `creds`.
pub static CREDS_MODIFIED: AtomicBool = AtomicBool::new(false);

const PROC_SHARDS: usize = 64;

/// Cache-line-isolated sharded PID -> `ProcessContext` table (eliminates global lock contention
/// on SMP syscall hot paths).
static PROCESS_TABLE: [CachePadded<SpinLock<BTreeMap<Pid, Arc<ProcessContext>>>>; PROC_SHARDS] =
    [const { CachePadded::new(SpinLock::with_rank(BTreeMap::new(), LockRank::Process)) }; PROC_SHARDS];

#[inline]
fn proc_shard(pid: Pid) -> &'static SpinLock<BTreeMap<Pid, Arc<ProcessContext>>> {
    &PROCESS_TABLE[(pid as usize) & (PROC_SHARDS - 1)].0
}

/// In-flight non-`CLONE_THREAD` `clone`/`fork` state indexed by `parent_pid`, storing a
/// `(parent_tid, CloneFlags, pre_registered)` entry per cloning thread so concurrent
/// multi-threaded `clone`/`fork` calls never overwrite each other AND pre-enqueue registration
/// prevents `finish_clone_tid` from resurrecting a fast-exiting child (leaking open pipe FDs).
static INFLIGHT_CLONES: SpinLock<BTreeMap<Pid, Vec<(Tid, CloneFlags, bool)>>> =
    SpinLock::with_rank(BTreeMap::new(), LockRank::Process);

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
    if child_pid <= 0 || child_pid == parent_pid {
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
    let mut map = INFLIGHT_CLONES.lock();
    if let Some(list) = map.get_mut(&parent_pid) {
        list.retain(|&(t, _, _)| t != parent_tid);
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
    if let Some(ctx) = proc_shard(pid).lock().get(&pid).cloned() {
        return ctx;
    }

    let ppid = KernelServices::sched()
        .filter(|s| s.current_pid() == pid)
        .map(|s| s.current_ppid())
        .unwrap_or(0);
    let parent_opt = if ppid > 0 && ppid != pid {
        proc_shard(ppid).lock().get(&ppid).cloned().map(|p| (ppid, p))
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
    Arc::clone(tbl.entry(pid).or_insert(created))
}

/// Inspect live ABI metadata for `pid` without creating ghost PIDs (registered as `procfs` hook).
pub fn inspect_proc(pid: Pid) -> Option<ProcInfo> {
    if pid <= 0 {
        return None;
    }
    // Clone `Arc<ProcessContext>` and release `LockRank::Process` shard lock BEFORE taking
    // any `LockRank::File` field locks on `ctx`.
    let ctx = proc_shard(pid).lock().get(&pid).cloned()?;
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
        let map = shard.0.lock();
        pids.extend(map.keys().copied());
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
    let ctx = proc_shard(pid).lock().get(&pid).cloned()?;
    let res = ctx.fd_table.lock().get_file(fd).ok();
    res
}

/// Return the [`ProcessContext`] of the currently executing process.
#[inline]
pub fn current_process() -> Arc<ProcessContext> {
    process_for_pid(current_pid())
}

/// Register a cloned child process inheriting or sharing ABI resources per `CloneFlags`.
/// Uses `entry().or_insert(...)` so if the child already lazily inherited its context on another
/// SMP CPU (and potentially opened new FDs), its live `ProcessContext` is never overwritten.
pub fn register_cloned_process(parent_pid: Pid, child_pid: Pid, flags: CloneFlags) {
    if flags.contains(CloneFlags::THREAD) || child_pid == parent_pid {
        return;
    }
    if proc_shard(child_pid).lock().contains_key(&child_pid) {
        return;
    }
    let parent = process_for_pid(parent_pid);
    let child = ProcessContext::fork_from(&parent, child_pid, flags);
    proc_shard(child_pid).lock().entry(child_pid).or_insert(child);
}

/// Clean up per-thread state (leaving the shared process `FdTable`/CWD intact for sibling
/// `CLONE_THREAD` threads) when a single thread calls `exit()`.
pub fn cleanup_thread(pid: Pid, tid: Tid) {
    let ctx = proc_shard(pid).lock().get(&pid).cloned();
    if let Some(proc) = ctx {
        proc.sigaltstacks.lock().remove(&tid);
        proc.robust_lists.lock().remove(&tid);
        proc.saved_sigframes.lock().remove(&tid);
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
        let map = shard.0.lock();
        for (&child_pid, ctx) in map.iter() {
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
    let _removed = proc_shard(pid).lock().remove(&pid);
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
pub fn prune_flocks_for_file(file: &Arc<dyn FileOps>) {
    if Arc::strong_count(file) > 1 {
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
pub fn release_posix_locks_on_close(pid: Pid, file: &Arc<dyn FileOps>) {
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
}

/// Release all POSIX per-PID locks held by `pid` on process exit.
pub fn release_posix_locks_for_pid(pid: Pid) {
    let mut tbl = POSIX_LOCK_TABLE.lock();
    tbl.retain(|_, locks| {
        locks.retain(|l| match &l.owner {
            PosixLockOwner::Process(p) => *p != pid,
            PosixLockOwner::Ofd(_, w) => w.strong_count() > 0,
        });
        !locks.is_empty()
    });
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
