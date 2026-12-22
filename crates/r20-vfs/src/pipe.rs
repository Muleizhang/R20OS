//! Zero-copy [`FrameRef`]-backed POSIX Pipe + `splice`, `tee`, and `sendfile` helpers.

use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use r20_core::addr::PAGE_SIZE;
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::FrameRef;
use r20_core::sched_iface::sig;
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock, WaitQueue};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{FileMode, FileOps, InodeId, KStat, OpenFlags, SeekFrom};

use crate::frame_buf::{alloc_page_frame, read_frame_bytes, write_frame_bytes};

/// Default pipe capacity in 4 KiB pages (16 * 4 KiB = 64 KiB, matching Linux default).
pub const DEFAULT_PIPE_PAGES: usize = 16;
pub const MIN_PIPE_PAGES: usize = 1;
pub const MAX_PIPE_PAGES: usize = 256; // 1 MiB

/// Linux `splice` / `tee` flags.
pub const SPLICE_F_MOVE: u32 = 1;
pub const SPLICE_F_NONBLOCK: u32 = 2;
pub const SPLICE_F_MORE: u32 = 4;
pub const SPLICE_F_GIFT: u32 = 8;

static NEXT_PIPE_INO: AtomicU64 = AtomicU64::new(1);

/// One zero-copy page slice stored in a pipe's ring buffer.
#[derive(Clone)]
pub(crate) struct PipeChunk {
    pub frame: FrameRef,
    pub offset: u16,
    pub len: u16,
    /// True if this chunk's frame is exclusively owned by this pipe and may be appended to in place.
    pub writable: bool,
}

struct PipeInner {
    chunks: VecDeque<PipeChunk>,
    max_pages: usize,
    total_bytes: usize,
    readers: usize,
    writers: usize,
    /// Monotonic counter bumped on data arrival or writer close (for `EPOLLET` readers).
    read_edge: u64,
    /// Monotonic counter bumped on space freed or reader close (for `EPOLLET` writers).
    write_edge: u64,
}

impl PipeInner {
    fn new(max_pages: usize) -> Self {
        Self {
            chunks: VecDeque::with_capacity(max_pages),
            max_pages,
            total_bytes: 0,
            readers: 1,
            writers: 1,
            read_edge: 0,
            write_edge: 0,
        }
    }

    #[inline]
    fn capacity_bytes(&self) -> usize {
        self.max_pages * PAGE_SIZE
    }

    #[inline]
    fn can_accept_page(&self) -> bool {
        self.chunks.len() < self.max_pages
    }

    fn push_chunk(&mut self, chunk: PipeChunk) {
        self.total_bytes += chunk.len as usize;
        self.chunks.push_back(chunk);
        self.read_edge = self.read_edge.wrapping_add(1);
    }

    fn pop_bytes(&mut self, dst: &mut [u8]) -> SysResult<usize> {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(front) = self.chunks.front_mut() else {
                break;
            };
            let take = (dst.len() - done).min(front.len as usize);
            read_frame_bytes(
                &front.frame,
                front.offset as usize,
                &mut dst[done..done + take],
            )?;
            front.offset += take as u16;
            front.len -= take as u16;
            self.total_bytes -= take;
            done += take;
            if front.len == 0 {
                self.chunks.pop_front();
            }
        }
        if done > 0 {
            self.write_edge = self.write_edge.wrapping_add(1);
        }
        Ok(done)
    }

    /// Detach chunks covering up to `max_bytes` from the front of the pipe without losing
    /// ownership, so unwritten bytes can be restored atomically if a downstream write fails/shortens.
    fn take_chunks(&mut self, max_bytes: usize) -> (Vec<PipeChunk>, usize) {
        let mut out = Vec::new();
        let mut taken = 0usize;
        while taken < max_bytes {
            let Some(mut front) = self.chunks.pop_front() else {
                break;
            };
            let want = max_bytes - taken;
            if (front.len as usize) <= want {
                taken += front.len as usize;
                self.total_bytes -= front.len as usize;
                front.writable = false;
                out.push(front);
            } else {
                let slice_chunk = PipeChunk {
                    frame: front.frame.clone(),
                    offset: front.offset,
                    len: want as u16,
                    writable: false,
                };
                front.offset += want as u16;
                front.len -= want as u16;
                front.writable = false;
                self.total_bytes -= want;
                self.chunks.push_front(front);
                out.push(slice_chunk);
                taken += want;
            }
        }
        (out, taken)
    }

    /// Restore any unwritten suffix of previously detached chunks (`skip_bytes` already consumed)
    /// back onto the front of the pipe in exact FIFO order.
    fn restore_chunks_after(&mut self, chunks: Vec<PipeChunk>, mut skip_bytes: usize) {
        let mut remain = Vec::new();
        for mut c in chunks {
            let clen = c.len as usize;
            if skip_bytes >= clen {
                skip_bytes -= clen;
                continue;
            }
            if skip_bytes > 0 {
                c.offset += skip_bytes as u16;
                c.len -= skip_bytes as u16;
                skip_bytes = 0;
            }
            c.writable = false;
            remain.push(c);
        }
        for c in remain.into_iter().rev() {
            self.total_bytes += c.len as usize;
            self.chunks.push_front(c);
        }
    }

    fn write_bytes(&mut self, src: &[u8]) -> SysResult<usize> {
        let mut done = 0usize;
        while done < src.len() {
            // Try appending to the tail chunk if it is uniquely owned and has trailing room.
            if let Some(back) = self.chunks.back_mut() {
                let tail_end = (back.offset as usize) + (back.len as usize);
                if back.writable && tail_end < PAGE_SIZE {
                    let room = PAGE_SIZE - tail_end;
                    let put = (src.len() - done).min(room);
                    write_frame_bytes(&back.frame, tail_end, &src[done..done + put])?;
                    back.len += put as u16;
                    self.total_bytes += put;
                    done += put;
                    continue;
                }
            }
            if !self.can_accept_page() {
                break;
            }
            let frame = alloc_page_frame()?;
            let put = (src.len() - done).min(PAGE_SIZE);
            write_frame_bytes(&frame, 0, &src[done..done + put])?;
            self.chunks.push_back(PipeChunk {
                frame,
                offset: 0,
                len: put as u16,
                writable: true,
            });
            self.total_bytes += put;
            done += put;
        }
        if done > 0 {
            self.read_edge = self.read_edge.wrapping_add(1);
        }
        Ok(done)
    }
}

struct PipeShared {
    ino: InodeId,
    inner: SpinLock<PipeInner>,
    read_wq: WaitQueue,
    write_wq: WaitQueue,
}

impl PipeShared {
    fn new(max_pages: usize) -> Arc<Self> {
        Arc::new(Self {
            ino: NEXT_PIPE_INO.fetch_add(1, Ordering::Relaxed),
            inner: SpinLock::with_rank(PipeInner::new(max_pages), LockRank::File),
            read_wq: WaitQueue::new(),
            write_wq: WaitQueue::new(),
        })
    }

    fn stat(&self) -> KStat {
        let inner = self.inner.lock();
        KStat {
            st_dev: 8,
            st_ino: self.ino,
            st_mode: FileMode::fifo(0o600).bits(),
            st_nlink: 1,
            st_size: inner.total_bytes as i64,
            st_blksize: PAGE_SIZE as i64,
            st_atime: Timespec::ZERO,
            st_mtime: Timespec::ZERO,
            st_ctime: Timespec::ZERO,
            ..KStat::default()
        }
    }

    fn get_size(&self) -> usize {
        self.inner.lock().capacity_bytes()
    }

    fn set_size(&self, requested: usize) -> SysResult<usize> {
        let max_bytes = MAX_PIPE_PAGES * PAGE_SIZE;
        let clamped = requested.clamp(PAGE_SIZE, max_bytes);
        let pages = (clamped + PAGE_SIZE - 1) / PAGE_SIZE;
        let mut inner = self.inner.lock();
        if pages < inner.chunks.len() {
            return Err(Errno::EBUSY);
        }
        inner.max_pages = pages;
        Ok(pages * PAGE_SIZE)
    }

    pub(crate) fn edge_seq(&self) -> (u64, u64) {
        let inner = self.inner.lock();
        (inner.read_edge, inner.write_edge)
    }
}

/// Read end of a zero-copy [`FrameRef`]-backed pipe.
pub struct PipeRead {
    shared: Arc<PipeShared>,
    flags: AtomicU32,
}

/// Write end of a zero-copy [`FrameRef`]-backed pipe.
pub struct PipeWrite {
    shared: Arc<PipeShared>,
    flags: AtomicU32,
}

/// Create a connected `(PipeRead, PipeWrite)` pair backed by refcounted 4 KiB [`FrameRef`]s.
pub fn create_pipe(flags: OpenFlags) -> SysResult<(Arc<dyn FileOps>, Arc<dyn FileOps>)> {
    let shared = PipeShared::new(DEFAULT_PIPE_PAGES);
    let nonblock = if flags.is_nonblock() {
        OpenFlags::O_NONBLOCK
    } else {
        OpenFlags(0)
    };
    let reader = Arc::new(PipeRead {
        shared: Arc::clone(&shared),
        flags: AtomicU32::new((OpenFlags::O_RDONLY | nonblock).bits()),
    });
    let writer = Arc::new(PipeWrite {
        shared,
        flags: AtomicU32::new((OpenFlags::O_WRONLY | nonblock).bits()),
    });
    Ok((reader, writer))
}

/// Query pipe buffer capacity (`fcntl(F_GETPIPE_SZ)`).
pub fn pipe_get_size(file: &dyn FileOps) -> SysResult<usize> {
    if let Some(r) = file.as_any().downcast_ref::<PipeRead>() {
        return Ok(r.shared.get_size());
    }
    if let Some(w) = file.as_any().downcast_ref::<PipeWrite>() {
        return Ok(w.shared.get_size());
    }
    Err(Errno::EINVAL)
}

/// Resize pipe buffer capacity (`fcntl(F_SETPIPE_SZ)`).
pub fn pipe_set_size(file: &dyn FileOps, size: usize) -> SysResult<usize> {
    if let Some(r) = file.as_any().downcast_ref::<PipeRead>() {
        return r.shared.set_size(size);
    }
    if let Some(w) = file.as_any().downcast_ref::<PipeWrite>() {
        return w.shared.set_size(size);
    }
    Err(Errno::EINVAL)
}

/// Return `(read_edge, write_edge)` sequence numbers for edge-triggered `epoll` detection.
pub(crate) fn pipe_edge_seq(file: &dyn FileOps) -> Option<(u64, u64)> {
    if let Some(r) = file.as_any().downcast_ref::<PipeRead>() {
        return Some(r.shared.edge_seq());
    }
    if let Some(w) = file.as_any().downcast_ref::<PipeWrite>() {
        return Some(w.shared.edge_seq());
    }
    None
}

impl Drop for PipeRead {
    fn drop(&mut self) {
        {
            let mut inner = self.shared.inner.lock();
            inner.readers = inner.readers.saturating_sub(1);
            inner.write_edge = inner.write_edge.wrapping_add(1);
        }
        self.shared.write_wq.wake_all();
    }
}

impl Drop for PipeWrite {
    fn drop(&mut self) {
        {
            let mut inner = self.shared.inner.lock();
            inner.writers = inner.writers.saturating_sub(1);
            inner.read_edge = inner.read_edge.wrapping_add(1);
        }
        self.shared.read_wq.wake_all();
    }
}

impl FileOps for PipeRead {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            {
                let mut inner = self.shared.inner.lock();
                if inner.total_bytes > 0 {
                    let n = inner.pop_bytes(buf)?;
                    drop(inner);
                    self.shared.write_wq.wake_all();
                    return Ok(n);
                }
                if inner.writers == 0 {
                    return Ok(0);
                }
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
                return Err(Errno::EAGAIN);
            }
            self.shared.read_wq.wait_until(|| {
                let inner = self.shared.inner.lock();
                inner.total_bytes > 0 || inner.writers == 0
            })?;
        }
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let inner = self.shared.inner.lock();
        let mut rev = PollEvents::EMPTY;
        if inner.total_bytes > 0 {
            rev |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
        }
        if inner.writers == 0 {
            rev |= PollEvents::POLLHUP;
        }
        rev & (events | PollEvents::POLLERR | PollEvents::POLLHUP)
    }

    fn poll_event_gen(&self) -> u64 {
        self.shared.read_wq.current_seq().wrapping_add(1)
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.shared.read_wq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(self.shared.stat())
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn splice_to(&self, dst: &dyn FileOps, len: usize) -> SysResult<usize> {
        splice(self, None, dst, None, len, 0)
    }

    fn tee_to(&self, dst: &dyn FileOps, len: usize) -> SysResult<usize> {
        tee(self, dst, len, 0)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl FileOps for PipeWrite {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut written = 0usize;
        while written < buf.len() {
            {
                let mut inner = self.shared.inner.lock();
                if inner.readers == 0 {
                    drop(inner);
                    if let Some(sched) = KernelServices::sched() {
                        let _ = sched.send_signal(sched.current_pid(), sig::SIGPIPE);
                    }
                    return if written > 0 {
                        Ok(written)
                    } else {
                        Err(Errno::EPIPE)
                    };
                }
                let n = inner.write_bytes(&buf[written..])?;
                if n > 0 {
                    written += n;
                    drop(inner);
                    self.shared.read_wq.wake_all();
                    // Non-blocking or satisfied write returns immediately.
                    if written == buf.len()
                        || OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock()
                    {
                        return Ok(written);
                    }
                    continue;
                }
            }
            if OpenFlags(self.flags.load(Ordering::Relaxed)).is_nonblock() {
                return if written > 0 {
                    Ok(written)
                } else {
                    Err(Errno::EAGAIN)
                };
            }
            match self.shared.write_wq.wait_until(|| {
                let inner = self.shared.inner.lock();
                inner.can_accept_page() || inner.readers == 0
            }) {
                Ok(()) => {}
                Err(e) => {
                    return if written > 0 { Ok(written) } else { Err(e) };
                }
            }
        }
        Ok(written)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let inner = self.shared.inner.lock();
        let mut rev = PollEvents::EMPTY;
        if inner.readers == 0 {
            rev |= PollEvents::POLLERR;
        } else if inner.can_accept_page() {
            rev |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
        }
        rev & (events | PollEvents::POLLERR | PollEvents::POLLHUP)
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.shared.write_wq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(self.shared.stat())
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

/// Zero-copy `splice(src, src_off, dst, dst_off, len, flags)`.
///
/// Transfers up to `len` bytes between a file and a pipe (or between two pipes) without copying
/// data through userspace, reusing [`FrameRef`] handles whenever the source supports `mmap_frame`
/// or is itself a [`PipeRead`].
pub fn splice(
    src: &dyn FileOps,
    mut src_off: Option<&mut u64>,
    dst: &dyn FileOps,
    mut dst_off: Option<&mut u64>,
    len: usize,
    flags: u32,
) -> SysResult<usize> {
    let src_pipe = src.as_any().downcast_ref::<PipeRead>();
    let dst_pipe = dst.as_any().downcast_ref::<PipeWrite>();

    if src_pipe.is_none() && dst_pipe.is_none() {
        return Err(Errno::EINVAL);
    }
    if (src_pipe.is_some() && src_off.is_some()) || (dst_pipe.is_some() && dst_off.is_some()) {
        return Err(Errno::ESPIPE);
    }
    if len == 0 {
        return Ok(0);
    }

    let nonblock = (flags & SPLICE_F_NONBLOCK) != 0;

    match (src_pipe, dst_pipe) {
        // Case 1: Pipe -> Pipe (pure FrameRef ownership transfer, zero byte copies!).
        (Some(sp), Some(dp)) => {
            if sp.shared.ino == dp.shared.ino {
                return Err(Errno::EINVAL);
            }
            let src_first = sp.shared.ino < dp.shared.ino;
            let (mut s_in, mut d_in) = if src_first {
                let s = sp.shared.inner.lock();
                let d = dp.shared.inner.lock();
                (s, d)
            } else {
                let d = dp.shared.inner.lock();
                let s = sp.shared.inner.lock();
                (s, d)
            };

            if d_in.readers == 0 {
                return Err(Errno::EPIPE);
            }
            if s_in.total_bytes == 0 {
                return if s_in.writers == 0 {
                    Ok(0)
                } else if nonblock || sp.flags().is_nonblock() {
                    Err(Errno::EAGAIN)
                } else {
                    Err(Errno::EAGAIN)
                };
            }

            let mut moved = 0usize;
            while moved < len && d_in.can_accept_page() {
                let Some(mut front) = s_in.chunks.pop_front() else {
                    break;
                };
                let want = len - moved;
                if (front.len as usize) <= want {
                    let n = front.len as usize;
                    s_in.total_bytes -= n;
                    front.writable = false;
                    d_in.push_chunk(front);
                    moved += n;
                } else {
                    // Zero-copy split of the same FrameRef between source and destination!
                    let take_chunk = PipeChunk {
                        frame: front.frame.clone(),
                        offset: front.offset,
                        len: want as u16,
                        writable: false,
                    };
                    front.offset += want as u16;
                    front.len -= want as u16;
                    front.writable = false;
                    s_in.total_bytes -= want;
                    s_in.chunks.push_front(front);
                    d_in.push_chunk(take_chunk);
                    moved += want;
                }
            }
            if moved > 0 {
                s_in.write_edge = s_in.write_edge.wrapping_add(1);
            }
            drop(s_in);
            drop(d_in);
            if moved > 0 {
                sp.shared.write_wq.wake_all();
                dp.shared.read_wq.wake_all();
                Ok(moved)
            } else {
                Err(Errno::EAGAIN)
            }
        }

        // Case 2: File -> Pipe (zero-copy via `src.mmap_frame` whenever available!).
        (None, Some(dp)) => {
            let file_size = src.stat()?.st_size.max(0) as u64;
            let start_off = match src_off.as_deref() {
                Some(&o) => o,
                None => src.seek(SeekFrom::Current(0)).unwrap_or(0),
            };
            if start_off >= file_size {
                return Ok(0);
            }
            let max_bytes = (file_size - start_off).min(len as u64) as usize;
            let mut moved = 0usize;

            while moved < max_bytes {
                {
                    let d_in = dp.shared.inner.lock();
                    if d_in.readers == 0 {
                        return if moved > 0 {
                            Ok(moved)
                        } else {
                            Err(Errno::EPIPE)
                        };
                    }
                    if !d_in.can_accept_page() {
                        break;
                    }
                }
                let cur = start_off + moved as u64;
                let page_idx = cur / PAGE_SIZE as u64;
                let page_off = (cur % PAGE_SIZE as u64) as usize;
                let chunk_len = (max_bytes - moved).min(PAGE_SIZE - page_off);

                let chunk = match src.mmap_frame(page_idx) {
                    Ok(frame) => PipeChunk {
                        frame,
                        offset: page_off as u16,
                        len: chunk_len as u16,
                        writable: false,
                    },
                    Err(_) => {
                        // Fallback when file doesn't expose mmap frames: read into a pipe frame once.
                        let mut tmp = vec![0u8; chunk_len];
                        let n = match src.pread(cur, &mut tmp) {
                            Ok(n) => n,
                            Err(Errno::ESPIPE) => src.read(&mut tmp)?,
                            Err(e) => return Err(e),
                        };
                        if n == 0 {
                            break;
                        }
                        let frame = alloc_page_frame()?;
                        write_frame_bytes(&frame, 0, &tmp[..n])?;
                        PipeChunk {
                            frame,
                            offset: 0,
                            len: n as u16,
                            writable: true,
                        }
                    }
                };

                let pushed = chunk.len as usize;
                {
                    let mut d_in = dp.shared.inner.lock();
                    if d_in.readers == 0 {
                        return if moved > 0 {
                            Ok(moved)
                        } else {
                            Err(Errno::EPIPE)
                        };
                    }
                    if !d_in.can_accept_page() {
                        break;
                    }
                    d_in.push_chunk(chunk);
                }
                moved += pushed;
            }

            if moved > 0 {
                if let Some(off_ref) = src_off.as_deref_mut() {
                    *off_ref += moved as u64;
                } else {
                    let _ = src.seek(SeekFrom::Start(start_off + moved as u64));
                }
                dp.shared.read_wq.wake_all();
                Ok(moved)
            } else if nonblock || dp.flags().is_nonblock() {
                Err(Errno::EAGAIN)
            } else {
                Err(Errno::EAGAIN)
            }
        }

        // Case 3: Pipe -> File (lossless transfer: restores unwritten chunks on short write or error).
        (Some(sp), None) => {
            let mut moved = 0usize;
            let mut cur_off = dst_off.as_deref().copied();
            let mut tmp = vec![0u8; PAGE_SIZE];

            while moved < len {
                let want = (len - moved).min(PAGE_SIZE);
                let (taken, got) = {
                    let mut s_in = sp.shared.inner.lock();
                    if s_in.total_bytes == 0 {
                        if moved > 0 || s_in.writers == 0 {
                            break;
                        }
                        return Err(Errno::EAGAIN);
                    }
                    s_in.take_chunks(want)
                };
                if got == 0 {
                    break;
                }

                // Materialize detached chunks into `tmp[..got]`.
                let mut pos = 0usize;
                let mut read_err = None;
                for c in &taken {
                    match read_frame_bytes(
                        &c.frame,
                        c.offset as usize,
                        &mut tmp[pos..pos + c.len as usize],
                    ) {
                        Ok(n) => pos += n,
                        Err(e) => {
                            read_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = read_err {
                    sp.shared.inner.lock().restore_chunks_after(taken, 0);
                    return if moved > 0 { Ok(moved) } else { Err(e) };
                }

                let write_res = if let Some(off) = cur_off.as_mut() {
                    match dst.pwrite(*off, &tmp[..pos]) {
                        Ok(w) => {
                            *off += w as u64;
                            Ok(w)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    dst.write(&tmp[..pos])
                };

                match write_res {
                    Ok(written) => {
                        if written < got {
                            sp.shared.inner.lock().restore_chunks_after(taken, written);
                        }
                        if written > 0 {
                            let mut s_in = sp.shared.inner.lock();
                            s_in.write_edge = s_in.write_edge.wrapping_add(1);
                        }
                        moved += written;
                        if written < pos {
                            break;
                        }
                    }
                    Err(e) => {
                        sp.shared.inner.lock().restore_chunks_after(taken, 0);
                        if let (Some(out_ref), Some(new_off)) = (dst_off.as_deref_mut(), cur_off) {
                            *out_ref = new_off;
                        }
                        if moved > 0 {
                            sp.shared.write_wq.wake_all();
                            return Ok(moved);
                        }
                        return Err(e);
                    }
                }
            }

            if let (Some(out_ref), Some(new_off)) = (dst_off.as_deref_mut(), cur_off) {
                *out_ref = new_off;
            }
            if moved > 0 {
                sp.shared.write_wq.wake_all();
            }
            Ok(moved)
        }

        (None, None) => Err(Errno::EINVAL),
    }
}

/// Zero-copy `tee(src, dst, len, flags)`: duplicates [`FrameRef`] references from `src` pipe into
/// `dst` pipe without consuming bytes from `src`.
pub fn tee(src: &dyn FileOps, dst: &dyn FileOps, len: usize, flags: u32) -> SysResult<usize> {
    let sp = src
        .as_any()
        .downcast_ref::<PipeRead>()
        .ok_or(Errno::EINVAL)?;
    let dp = dst
        .as_any()
        .downcast_ref::<PipeWrite>()
        .ok_or(Errno::EINVAL)?;
    if sp.shared.ino == dp.shared.ino {
        return Err(Errno::EINVAL);
    }
    if len == 0 {
        return Ok(0);
    }

    let nonblock = (flags & SPLICE_F_NONBLOCK) != 0;
    let src_first = sp.shared.ino < dp.shared.ino;
    let (s_in, mut d_in) = if src_first {
        let s = sp.shared.inner.lock();
        let d = dp.shared.inner.lock();
        (s, d)
    } else {
        let d = dp.shared.inner.lock();
        let s = sp.shared.inner.lock();
        (s, d)
    };

    if d_in.readers == 0 {
        return Err(Errno::EPIPE);
    }
    if s_in.total_bytes == 0 {
        return if s_in.writers == 0 {
            Ok(0)
        } else if nonblock {
            Err(Errno::EAGAIN)
        } else {
            Err(Errno::EAGAIN)
        };
    }

    let mut copied = 0usize;
    for chunk in s_in.chunks.iter() {
        if copied >= len || !d_in.can_accept_page() {
            break;
        }
        let take = (len - copied).min(chunk.len as usize);
        d_in.push_chunk(PipeChunk {
            frame: chunk.frame.clone(),
            offset: chunk.offset,
            len: take as u16,
            writable: false,
        });
        copied += take;
    }
    drop(s_in);
    drop(d_in);

    if copied > 0 {
        dp.shared.read_wq.wake_all();
        Ok(copied)
    } else {
        Err(Errno::EAGAIN)
    }
}

/// Zero-copy-assisted `sendfile(out_file, in_file, offset, count)`.
///
/// Uses zero-copy `splice` directly when `out_file` is a pipe, or reads directly out of
/// `in_file.mmap_frame` pages into `out_file.write` (falling back to `pread`/`read` if unmapped).
pub fn sendfile(
    out_file: &dyn FileOps,
    in_file: &dyn FileOps,
    mut offset: Option<&mut u64>,
    count: usize,
) -> SysResult<usize> {
    if count == 0 {
        return Ok(0);
    }
    // Direct zero-copy FrameRef push if destination is a pipe!
    if out_file.as_any().downcast_ref::<PipeWrite>().is_some() {
        return splice(in_file, offset, out_file, None, count, 0);
    }

    let file_size = in_file.stat()?.st_size.max(0) as u64;
    let start_off = match offset.as_deref() {
        Some(&o) => o,
        None => in_file.seek(SeekFrom::Current(0)).unwrap_or(0),
    };
    if start_off >= file_size {
        return Ok(0);
    }

    let max_bytes = (file_size - start_off).min(count as u64) as usize;
    let mut sent = 0usize;
    let mut page_buf = vec![0u8; PAGE_SIZE];

    while sent < max_bytes {
        let cur = start_off + sent as u64;
        let page_idx = cur / PAGE_SIZE as u64;
        let page_off = (cur % PAGE_SIZE as u64) as usize;
        let want = (max_bytes - sent).min(PAGE_SIZE - page_off);

        let n = match in_file.mmap_frame(page_idx) {
            Ok(frame) => read_frame_bytes(&frame, page_off, &mut page_buf[..want])?,
            Err(_) => match in_file.pread(cur, &mut page_buf[..want]) {
                Ok(n) => n,
                Err(Errno::ESPIPE) => in_file.read(&mut page_buf[..want])?,
                Err(e) => {
                    return if sent > 0 { Ok(sent) } else { Err(e) };
                }
            },
        };
        if n == 0 {
            break;
        }
        match out_file.write(&page_buf[..n]) {
            Ok(0) => break,
            Ok(w) => {
                sent += w;
                if w < n {
                    break;
                }
            }
            Err(e) => {
                return if sent > 0 { Ok(sent) } else { Err(e) };
            }
        }
    }

    if sent > 0 {
        if let Some(off_ref) = offset.as_deref_mut() {
            *off_ref += sent as u64;
        } else {
            let _ = in_file.seek(SeekFrom::Start(start_off + sent as u64));
        }
    }
    Ok(sent)
}
