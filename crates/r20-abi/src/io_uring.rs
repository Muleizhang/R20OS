//! Full shared SQ/CQ ring `io_uring` implementation (`io_uring_setup`, `io_uring_enter`,
//! `io_uring_register`) implementing `FileOps` + `mmap_frame`.
//!
//! Layout and constants strictly conform to Linux `include/uapi/linux/io_uring.h`.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use r20_core::addr::{PhysAddr, VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{FrameOrder, FrameRef};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock};
use r20_core::vfs_iface::{FileMode, FileOps, KStat, OpenFlags};

use crate::process::{current_process, next_anon_ino, SocketFdAdapter};
use crate::syscall::{fs, net};
use crate::types::{pod_zeroed, IoVec, Pod};
use crate::usercopy::{
    copy_from_user, copy_to_user, read_user_val, validate_user_range, write_user_val,
    MAX_USER_RW_LEN,
};

// =============================================================================
// Exact Linux `io_uring` UAPI Constants & Structs
// =============================================================================

pub const IORING_OFF_SQ_RING: u64 = 0;
pub const IORING_OFF_CQ_RING: u64 = 0x0800_0000;
pub const IORING_OFF_SQES: u64 = 0x1000_0000;

pub const IORING_SETUP_CQSIZE: u32 = 1 << 3;

pub const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
pub const IORING_FEAT_NODROP: u32 = 1 << 1;
pub const IORING_FEAT_SUBMIT_STABLE: u32 = 1 << 2;
pub const IORING_FEAT_RW_CUR_POS: u32 = 1 << 3;
pub const IORING_FEAT_FAST_POLL: u32 = 1 << 5;

pub const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
pub const IORING_ENTER_SQ_WAKEUP: u32 = 1 << 1;

pub const IOSQE_FIXED_FILE: u8 = 1 << 0;
pub const IOSQE_IO_DRAIN: u8 = 1 << 1;
pub const IOSQE_IO_LINK: u8 = 1 << 2;
pub const IOSQE_IO_HARDLINK: u8 = 1 << 3;

// Opcodes (matching `enum io_uring_op`)
pub const IORING_OP_NOP: u8 = 0;
pub const IORING_OP_READV: u8 = 1;
pub const IORING_OP_WRITEV: u8 = 2;
pub const IORING_OP_FSYNC: u8 = 3;
pub const IORING_OP_READ_FIXED: u8 = 4;
pub const IORING_OP_WRITE_FIXED: u8 = 5;
pub const IORING_OP_POLL_ADD: u8 = 6;
pub const IORING_OP_POLL_REMOVE: u8 = 7;
pub const IORING_OP_ACCEPT: u8 = 13;
pub const IORING_OP_OPENAT: u8 = 18;
pub const IORING_OP_CLOSE: u8 = 19;
pub const IORING_OP_STATX: u8 = 21;
pub const IORING_OP_READ: u8 = 22;
pub const IORING_OP_WRITE: u8 = 23;
pub const IORING_OP_SEND: u8 = 26;
pub const IORING_OP_RECV: u8 = 27;
pub const IORING_OP_SPLICE: u8 = 30;
pub const IORING_OP_TEE: u8 = 33;

// `io_uring_register` opcodes
pub const IORING_REGISTER_BUFFERS: u32 = 0;
pub const IORING_UNREGISTER_BUFFERS: u32 = 1;
pub const IORING_REGISTER_FILES: u32 = 2;
pub const IORING_UNREGISTER_FILES: u32 = 3;
pub const IORING_REGISTER_EVENTFD: u32 = 4;
pub const IORING_UNREGISTER_EVENTFD: u32 = 5;
pub const IORING_REGISTER_PROBE: u32 = 8;

pub const IO_URING_OP_SUPPORTED: u16 = 1 << 0;

/// Linux `struct io_sqring_offsets` (40 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoSqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub flags: u32,
    pub dropped: u32,
    pub array: u32,
    pub resv1: u32,
    pub user_addr: u64,
}

const _: () = assert!(size_of::<IoSqringOffsets>() == 40);
unsafe impl Pod for IoSqringOffsets {}

/// Linux `struct io_cqring_offsets` (40 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoCqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub overflow: u32,
    pub cqes: u32,
    pub flags: u32,
    pub resv1: u32,
    pub user_addr: u64,
}

const _: () = assert!(size_of::<IoCqringOffsets>() == 40);
unsafe impl Pod for IoCqringOffsets {}

/// Linux `struct io_uring_params` (120 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoUringParams {
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub flags: u32,
    pub sq_thread_cpu: u32,
    pub sq_thread_idle: u32,
    pub features: u32,
    pub wq_fd: u32,
    pub resv: [u32; 3],
    pub sq_off: IoSqringOffsets,
    pub cq_off: IoCqringOffsets,
}

const _: () = assert!(size_of::<IoUringParams>() == 120);
unsafe impl Pod for IoUringParams {}

/// Linux `struct io_uring_sqe` (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoUringSqe {
    pub opcode: u8,
    pub flags: u8,
    pub ioprio: u16,
    pub fd: i32,
    pub off: u64,
    pub addr: u64,
    pub len: u32,
    pub op_flags: u32,
    pub user_data: u64,
    pub buf_index: u16,
    pub personality: u16,
    pub splice_fd_in: i32,
    pub addr3: u64,
    pub _pad2: u64,
}

const _: () = assert!(size_of::<IoUringSqe>() == 64);
unsafe impl Pod for IoUringSqe {}

/// Linux `struct io_uring_cqe` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoUringCqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}

const _: () = assert!(size_of::<IoUringCqe>() == 16);
unsafe impl Pod for IoUringCqe {}

/// Linux `struct io_uring_probe_op` (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoUringProbeOp {
    pub op: u8,
    pub resv: u8,
    pub flags: u16,
    pub resv2: u32,
}

const _: () = assert!(size_of::<IoUringProbeOp>() == 8);
unsafe impl Pod for IoUringProbeOp {}

/// Linux `struct io_uring_probe` header (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoUringProbeHeader {
    pub last_op: u8,
    pub ops_len: u8,
    pub resv: u16,
    pub resv2: [u32; 3],
}

const _: () = assert!(size_of::<IoUringProbeHeader>() == 16);
unsafe impl Pod for IoUringProbeHeader {}

// =============================================================================
// Shared Ring Backing Memory (FrameAllocator in kernel, page-aligned heap in tests)
// =============================================================================

/// Contiguous page-backed shared memory region accessible by both kernel and userspace `mmap`.
struct SharedPages {
    frames: Vec<FrameRef>,
    hhdm_offset: u64,
    /// Fallback heap storage used ONLY when no kernel `FrameAllocatorOps` is registered (host tests).
    fallback_heap: Option<Vec<u8>>,
    byte_len: usize,
}

// SAFETY: `SharedPages` owns its backing frames or heap buffer exclusively behind `IoUringInstance`.
unsafe impl Send for SharedPages {}
unsafe impl Sync for SharedPages {}

impl SharedPages {
    fn alloc(byte_len: usize) -> SysResult<Self> {
        let num_pages = (byte_len + PAGE_SIZE - 1) / PAGE_SIZE;
        let num_pages = num_pages.max(1);
        let hhdm_offset = KernelServices::hal().map(|h| h.hhdm_offset()).unwrap_or(0);

        if let Some(fa) = KernelServices::frame_alloc() {
            let mut frames = Vec::with_capacity(num_pages);
            for _ in 0..num_pages {
                frames.push(fa.alloc_4k_zeroed()?);
            }
            return Ok(Self {
                frames,
                hhdm_offset,
                fallback_heap: None,
                byte_len: num_pages * PAGE_SIZE,
            });
        }

        // Host unit test fallback: allocate zeroed heap buffer with page-aligned view.
        let total = num_pages * PAGE_SIZE;
        let heap = vec![0u8; total];
        let base_ptr = heap.as_ptr() as u64;
        let mut frames = Vec::with_capacity(num_pages);
        for i in 0..num_pages {
            frames.push(FrameRef::from_raw_unmanaged(
                PhysAddr::new(base_ptr + (i * PAGE_SIZE) as u64),
                FrameOrder::Page4K,
            ));
        }
        Ok(Self {
            frames,
            hhdm_offset: 0,
            fallback_heap: Some(heap),
            byte_len: total,
        })
    }

    #[inline]
    fn page_count(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    fn get_frame(&self, page_idx: usize) -> SysResult<FrameRef> {
        self.frames
            .get(page_idx)
            .cloned()
            .ok_or(Errno::EINVAL)
    }

    /// Return a kernel pointer to byte `offset` (valid within the page containing `offset`).
    #[inline]
    fn ptr_at(&self, offset: usize) -> *mut u8 {
        debug_assert!(offset < self.byte_len);
        if let Some(ref heap) = self.fallback_heap {
            unsafe { (heap.as_ptr() as *mut u8).add(offset) }
        } else {
            let p_idx = offset / PAGE_SIZE;
            let p_off = offset % PAGE_SIZE;
            self.frames[p_idx]
                .pa()
                .offset(p_off as u64)
                .to_virt(self.hhdm_offset)
                .as_mut_ptr::<u8>()
        }
    }

    #[inline]
    fn read_u32_atomic(&self, offset: usize, order: Ordering) -> u32 {
        debug_assert!(offset + 4 <= self.byte_len && (offset & 3) == 0);
        let p = self.ptr_at(offset) as *const AtomicU32;
        // SAFETY: 4-byte aligned offset inside owned shared page.
        unsafe { (*p).load(order) }
    }

    #[inline]
    fn write_u32_atomic(&self, offset: usize, val: u32, order: Ordering) {
        debug_assert!(offset + 4 <= self.byte_len && (offset & 3) == 0);
        let p = self.ptr_at(offset) as *const AtomicU32;
        // SAFETY: 4-byte aligned offset inside owned shared page.
        unsafe { (*p).store(val, order) }
    }

    fn read_bytes(&self, offset: usize, dst: &mut [u8]) {
        if offset.checked_add(dst.len()).map_or(true, |end| end > self.byte_len) {
            return;
        }
        let mut done = 0;
        while done < dst.len() {
            let cur = offset + done;
            let page_rem = PAGE_SIZE - (cur % PAGE_SIZE);
            let n = page_rem.min(dst.len() - done);
            let src = self.ptr_at(cur);
            // SAFETY: checked `offset + dst.len() <= self.byte_len` above.
            unsafe {
                core::ptr::copy_nonoverlapping(src, dst.as_mut_ptr().add(done), n);
            }
            done += n;
        }
    }

    fn write_bytes(&self, offset: usize, src: &[u8]) {
        if offset.checked_add(src.len()).map_or(true, |end| end > self.byte_len) {
            return;
        }
        let mut done = 0;
        while done < src.len() {
            let cur = offset + done;
            let page_rem = PAGE_SIZE - (cur % PAGE_SIZE);
            let n = page_rem.min(src.len() - done);
            let dst = self.ptr_at(cur);
            // SAFETY: checked `offset + src.len() <= self.byte_len` above.
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), dst, n);
            }
            done += n;
        }
    }
}

// Ring header field offsets inside the single shared ring allocation.
const OFF_SQ_HEAD: usize = 0;
const OFF_SQ_TAIL: usize = 4;
const OFF_SQ_MASK: usize = 8;
const OFF_SQ_ENTRIES: usize = 12;
const OFF_SQ_FLAGS: usize = 16;
const OFF_SQ_DROPPED: usize = 20;
const OFF_CQ_HEAD: usize = 24;
const OFF_CQ_TAIL: usize = 28;
const OFF_CQ_MASK: usize = 32;
const OFF_CQ_ENTRIES: usize = 36;
const OFF_CQ_OVERFLOW: usize = 40;
const OFF_CQ_FLAGS: usize = 44;
const OFF_CQES_BASE: usize = 64;

#[derive(Clone)]
struct PendingPoll {
    user_data: u64,
    file: Arc<dyn FileOps>,
    events: PollEvents,
}

struct RingResources {
    registered_buffers: Vec<IoVec>,
    registered_files: Vec<Option<Arc<dyn FileOps>>>,
    eventfd: Option<Arc<dyn FileOps>>,
    pending_polls: Vec<PendingPoll>,
}

/// Stack buffer threshold for zero-heap-allocation `io_uring` read/write/send/recv SQEs.
const IO_URING_STACK_BUF: usize = 4096;
/// Stack batch size for zero-heap-allocation `io_uring_enter` SQE pulling.
const IO_URING_STACK_BATCH: usize = 32;

/// Shared-ring `io_uring` file descriptor object implementing [`FileOps`].
pub struct IoUringInstance {
    ino: u64,
    sq_entries: u32,
    cq_entries: u32,
    sq_mask: u32,
    cq_mask: u32,
    sq_array_off: usize,
    ring_pages: SharedPages,
    sqe_pages: SharedPages,
    submit_lock: SpinLock<()>,
    resources: SpinLock<RingResources>,
    has_eventfd: AtomicBool,
    has_pending_polls: AtomicBool,
}

impl IoUringInstance {
    pub fn new(entries: u32, params: &mut IoUringParams) -> SysResult<Arc<Self>> {
        if entries == 0 || entries > 4096 {
            return Err(Errno::EINVAL);
        }
        let sq_entries = entries.next_power_of_two().clamp(1, 4096);
        let cq_entries = if (params.flags & IORING_SETUP_CQSIZE) != 0 {
            if params.cq_entries < sq_entries || params.cq_entries > 8192 {
                return Err(Errno::EINVAL);
            }
            params.cq_entries.next_power_of_two().clamp(sq_entries, 8192)
        } else {
            (sq_entries * 2).min(8192)
        };

        let sq_array_off = OFF_CQES_BASE + (cq_entries as usize) * size_of::<IoUringCqe>();
        let ring_bytes = sq_array_off + (sq_entries as usize) * size_of::<u32>();
        let sqe_bytes = (sq_entries as usize) * size_of::<IoUringSqe>();

        let ring_pages = SharedPages::alloc(ring_bytes)?;
        let sqe_pages = SharedPages::alloc(sqe_bytes)?;

        let sq_mask = sq_entries - 1;
        let cq_mask = cq_entries - 1;

        // Initialize shared ring metadata fields.
        ring_pages.write_u32_atomic(OFF_SQ_HEAD, 0, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_SQ_TAIL, 0, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_SQ_MASK, sq_mask, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_SQ_ENTRIES, sq_entries, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_SQ_FLAGS, 0, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_SQ_DROPPED, 0, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_CQ_HEAD, 0, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_CQ_TAIL, 0, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_CQ_MASK, cq_mask, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_CQ_ENTRIES, cq_entries, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_CQ_OVERFLOW, 0, Ordering::Relaxed);
        ring_pages.write_u32_atomic(OFF_CQ_FLAGS, 0, Ordering::Relaxed);

        // Initialize identity SQ index array `[0, 1, ..., sq_entries - 1]` as a convenience.
        for i in 0..sq_entries {
            ring_pages.write_u32_atomic(sq_array_off + (i as usize) * 4, i, Ordering::Relaxed);
        }

        // Populate `io_uring_params` for userspace.
        params.sq_entries = sq_entries;
        params.cq_entries = cq_entries;
        params.features = IORING_FEAT_SINGLE_MMAP
            | IORING_FEAT_NODROP
            | IORING_FEAT_SUBMIT_STABLE
            | IORING_FEAT_RW_CUR_POS
            | IORING_FEAT_FAST_POLL;
        params.sq_off = IoSqringOffsets {
            head: OFF_SQ_HEAD as u32,
            tail: OFF_SQ_TAIL as u32,
            ring_mask: OFF_SQ_MASK as u32,
            ring_entries: OFF_SQ_ENTRIES as u32,
            flags: OFF_SQ_FLAGS as u32,
            dropped: OFF_SQ_DROPPED as u32,
            array: sq_array_off as u32,
            resv1: 0,
            user_addr: 0,
        };
        params.cq_off = IoCqringOffsets {
            head: OFF_CQ_HEAD as u32,
            tail: OFF_CQ_TAIL as u32,
            ring_mask: OFF_CQ_MASK as u32,
            ring_entries: OFF_CQ_ENTRIES as u32,
            overflow: OFF_CQ_OVERFLOW as u32,
            cqes: OFF_CQES_BASE as u32,
            flags: OFF_CQ_FLAGS as u32,
            resv1: 0,
            user_addr: 0,
        };

        Ok(Arc::new(Self {
            ino: next_anon_ino(),
            sq_entries,
            cq_entries,
            sq_mask,
            cq_mask,
            sq_array_off,
            ring_pages,
            sqe_pages,
            submit_lock: SpinLock::with_rank((), LockRank::File),
            resources: SpinLock::with_rank(
                RingResources {
                    registered_buffers: Vec::new(),
                    registered_files: Vec::new(),
                    eventfd: None,
                    pending_polls: Vec::new(),
                },
                LockRank::File,
            ),
            has_eventfd: AtomicBool::new(false),
            has_pending_polls: AtomicBool::new(false),
        }))
    }

    /// Direct kernel pointer to the shared SQ/CQ ring base (useful for host unit tests).
    #[cfg(test)]
    pub fn ring_base_ptr(&self) -> *mut u8 {
        self.ring_pages.ptr_at(0)
    }

    /// Direct kernel pointer to the shared SQE array base (useful for host unit tests).
    #[cfg(test)]
    pub fn sqes_base_ptr(&self) -> *mut u8 {
        self.sqe_pages.ptr_at(0)
    }

    fn cq_ready_count(&self) -> u32 {
        let head = self.ring_pages.read_u32_atomic(OFF_CQ_HEAD, Ordering::Acquire);
        let tail = self.ring_pages.read_u32_atomic(OFF_CQ_TAIL, Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    fn post_cqe(&self, user_data: u64, res: i32, flags: u32) {
        let head = self.ring_pages.read_u32_atomic(OFF_CQ_HEAD, Ordering::Acquire);
        let tail = self.ring_pages.read_u32_atomic(OFF_CQ_TAIL, Ordering::Relaxed);
        if tail.wrapping_sub(head) >= self.cq_entries {
            let ov = self
                .ring_pages
                .read_u32_atomic(OFF_CQ_OVERFLOW, Ordering::Relaxed);
            self.ring_pages
                .write_u32_atomic(OFF_CQ_OVERFLOW, ov.wrapping_add(1), Ordering::Release);
            return;
        }
        let slot = (tail & self.cq_mask) as usize;
        let off = OFF_CQES_BASE + slot * size_of::<IoUringCqe>();
        let cqe = IoUringCqe {
            user_data,
            res,
            flags,
        };
        let bytes = crate::types::pod_as_bytes(&cqe);
        self.ring_pages.write_bytes(off, bytes);
        self.ring_pages
            .write_u32_atomic(OFF_CQ_TAIL, tail.wrapping_add(1), Ordering::Release);

        // Notify registered eventfd if configured (skip lock when none registered).
        if self.has_eventfd.load(Ordering::Acquire) {
            let efd = self.resources.lock().eventfd.clone();
            if let Some(f) = efd {
                let _ = f.write(&1u64.to_ne_bytes());
            }
        }
    }

    fn resolve_sqe_file(&self, sqe: &IoUringSqe) -> SysResult<Arc<dyn FileOps>> {
        if (sqe.flags & IOSQE_FIXED_FILE) != 0 {
            let idx = sqe.fd as usize;
            let res = self.resources.lock();
            res.registered_files
                .get(idx)
                .and_then(|o| o.clone())
                .ok_or(Errno::EBADF)
        } else {
            current_process().fd_table.lock().get_file(sqe.fd)
        }
    }

    /// Execute a single SQE and return `Some(res)` if completed synchronously, or `None` if
    /// queued asynchronously (e.g. non-ready `POLL_ADD`).
    fn execute_sqe(&self, sqe: &IoUringSqe) -> Option<i32> {
        let r: SysResult<usize> = match sqe.opcode {
            IORING_OP_NOP => Ok(0),
            IORING_OP_READ => {
                let file = match self.resolve_sqe_file(sqe) {
                    Ok(f) => f,
                    Err(e) => return Some(e.to_isize() as i32),
                };
                let len = (sqe.len as usize).min(MAX_USER_RW_LEN);
                let va = VirtAddr::new(sqe.addr);
                if let Err(e) = validate_user_range(va, len) {
                    return Some(e.to_isize() as i32);
                }
                let mut stack_buf = [0u8; IO_URING_STACK_BUF];
                let mut heap_buf: Vec<u8> = if len > IO_URING_STACK_BUF {
                    vec![0u8; len]
                } else {
                    Vec::new()
                };
                let kbuf: &mut [u8] = if heap_buf.is_empty() {
                    &mut stack_buf[..len]
                } else {
                    &mut heap_buf[..]
                };
                let res = if sqe.off == u64::MAX {
                    file.read(kbuf)
                } else {
                    match file.pread(sqe.off, kbuf) {
                        Err(Errno::ESPIPE) => file.read(kbuf),
                        other => other,
                    }
                };
                res.and_then(|n| {
                    if n > 0 {
                        copy_to_user(va, &kbuf[..n])?;
                    }
                    Ok(n)
                })
            }
            IORING_OP_WRITE => {
                let file = match self.resolve_sqe_file(sqe) {
                    Ok(f) => f,
                    Err(e) => return Some(e.to_isize() as i32),
                };
                let len = (sqe.len as usize).min(MAX_USER_RW_LEN);
                let mut stack_buf = [0u8; IO_URING_STACK_BUF];
                let mut heap_buf: Vec<u8> = if len > IO_URING_STACK_BUF {
                    vec![0u8; len]
                } else {
                    Vec::new()
                };
                let kbuf: &mut [u8] = if heap_buf.is_empty() {
                    &mut stack_buf[..len]
                } else {
                    &mut heap_buf[..]
                };
                if len > 0 {
                    if let Err(e) = copy_from_user(kbuf, VirtAddr::new(sqe.addr)) {
                        return Some(e.to_isize() as i32);
                    }
                }
                if sqe.off == u64::MAX {
                    file.write(kbuf)
                } else {
                    match file.pwrite(sqe.off, kbuf) {
                        Err(Errno::ESPIPE) => file.write(kbuf),
                        other => other,
                    }
                }
            }
            IORING_OP_READV => {
                if sqe.off == u64::MAX {
                    fs::sys_readv(sqe.fd, sqe.addr as usize, sqe.len as usize)
                } else {
                    match fs::sys_preadv(sqe.fd, sqe.addr as usize, sqe.len as usize, sqe.off as i64)
                    {
                        Err(Errno::ESPIPE) => {
                            fs::sys_readv(sqe.fd, sqe.addr as usize, sqe.len as usize)
                        }
                        other => other,
                    }
                }
            }
            IORING_OP_WRITEV => {
                if sqe.off == u64::MAX {
                    fs::sys_writev(sqe.fd, sqe.addr as usize, sqe.len as usize)
                } else {
                    match fs::sys_pwritev(
                        sqe.fd,
                        sqe.addr as usize,
                        sqe.len as usize,
                        sqe.off as i64,
                    ) {
                        Err(Errno::ESPIPE) => {
                            fs::sys_writev(sqe.fd, sqe.addr as usize, sqe.len as usize)
                        }
                        other => other,
                    }
                }
            }
            IORING_OP_READ_FIXED => {
                let buf_opt = self
                    .resources
                    .lock()
                    .registered_buffers
                    .get(sqe.buf_index as usize)
                    .copied();
                let Some(reg) = buf_opt else {
                    return Some(Errno::EFAULT.to_isize() as i32);
                };
                let (Some(sqe_end), Some(reg_end)) = (
                    sqe.addr.checked_add(sqe.len as u64),
                    reg.iov_base.checked_add(reg.iov_len),
                ) else {
                    return Some(Errno::EFAULT.to_isize() as i32);
                };
                if sqe.addr < reg.iov_base || sqe_end > reg_end {
                    return Some(Errno::EFAULT.to_isize() as i32);
                }
                let mut tmp = *sqe;
                tmp.opcode = IORING_OP_READ;
                return self.execute_sqe(&tmp);
            }
            IORING_OP_WRITE_FIXED => {
                let buf_opt = self
                    .resources
                    .lock()
                    .registered_buffers
                    .get(sqe.buf_index as usize)
                    .copied();
                let Some(reg) = buf_opt else {
                    return Some(Errno::EFAULT.to_isize() as i32);
                };
                let (Some(sqe_end), Some(reg_end)) = (
                    sqe.addr.checked_add(sqe.len as u64),
                    reg.iov_base.checked_add(reg.iov_len),
                ) else {
                    return Some(Errno::EFAULT.to_isize() as i32);
                };
                if sqe.addr < reg.iov_base || sqe_end > reg_end {
                    return Some(Errno::EFAULT.to_isize() as i32);
                }
                let mut tmp = *sqe;
                tmp.opcode = IORING_OP_WRITE;
                return self.execute_sqe(&tmp);
            }
            IORING_OP_FSYNC => match self.resolve_sqe_file(sqe) {
                Ok(f) => f.sync().map(|()| 0),
                Err(e) => Err(e),
            },
            IORING_OP_POLL_ADD => {
                let file = match self.resolve_sqe_file(sqe) {
                    Ok(f) => f,
                    Err(e) => return Some(e.to_isize() as i32),
                };
                let mask = PollEvents::from_bits_truncate(sqe.op_flags & 0xffff)
                    | PollEvents::POLLERR
                    | PollEvents::POLLHUP;
                let ready = file.poll(mask) & mask;
                if !ready.is_empty() {
                    Ok(ready.bits() as usize)
                } else {
                    let mut res = self.resources.lock();
                    res.pending_polls.push(PendingPoll {
                        user_data: sqe.user_data,
                        file,
                        events: mask,
                    });
                    self.has_pending_polls.store(true, Ordering::Release);
                    return None;
                }
            }
            IORING_OP_POLL_REMOVE => {
                let target_ud = sqe.addr;
                let mut res = self.resources.lock();
                if let Some(pos) = res
                    .pending_polls
                    .iter()
                    .position(|p| p.user_data == target_ud)
                {
                    res.pending_polls.remove(pos);
                    if res.pending_polls.is_empty() {
                        self.has_pending_polls.store(false, Ordering::Release);
                    }
                    drop(res);
                    self.post_cqe(target_ud, Errno::ECANCELED.to_isize() as i32, 0);
                    Ok(0)
                } else {
                    Err(Errno::ENOENT)
                }
            }
            IORING_OP_ACCEPT => net::sys_accept4(
                sqe.fd,
                sqe.addr as usize,
                sqe.off as usize,
                sqe.op_flags,
            ),
            IORING_OP_OPENAT => fs::sys_openat(
                crate::usercopy::active_arch(),
                sqe.fd,
                sqe.addr as usize,
                sqe.op_flags,
                sqe.len,
            ),
            IORING_OP_CLOSE => fs::sys_close(sqe.fd),
            IORING_OP_STATX => fs::sys_statx(
                sqe.fd,
                sqe.addr as usize,
                sqe.op_flags,
                sqe.len,
                sqe.off as usize,
            ),
            IORING_OP_SEND => {
                let file = match self.resolve_sqe_file(sqe) {
                    Ok(f) => f,
                    Err(e) => return Some(e.to_isize() as i32),
                };
                let len = (sqe.len as usize).min(MAX_USER_RW_LEN);
                let mut stack_buf = [0u8; IO_URING_STACK_BUF];
                let mut heap_buf: Vec<u8> = if len > IO_URING_STACK_BUF {
                    vec![0u8; len]
                } else {
                    Vec::new()
                };
                let kbuf: &mut [u8] = if heap_buf.is_empty() {
                    &mut stack_buf[..len]
                } else {
                    &mut heap_buf[..]
                };
                if len > 0 {
                    if let Err(e) = copy_from_user(kbuf, VirtAddr::new(sqe.addr)) {
                        return Some(e.to_isize() as i32);
                    }
                }
                if let Some(sock) = file.as_socket() {
                    sock.sendto(kbuf, sqe.op_flags, None)
                } else if let Some(sock) = SocketFdAdapter::extract(&file) {
                    sock.sendto(kbuf, sqe.op_flags, None)
                } else {
                    Err(Errno::ENOTSOCK)
                }
            }
            IORING_OP_RECV => {
                let file = match self.resolve_sqe_file(sqe) {
                    Ok(f) => f,
                    Err(e) => return Some(e.to_isize() as i32),
                };
                let len = (sqe.len as usize).min(MAX_USER_RW_LEN);
                let va = VirtAddr::new(sqe.addr);
                if let Err(e) = validate_user_range(va, len) {
                    return Some(e.to_isize() as i32);
                }
                let mut stack_buf = [0u8; IO_URING_STACK_BUF];
                let mut heap_buf: Vec<u8> = if len > IO_URING_STACK_BUF {
                    vec![0u8; len]
                } else {
                    Vec::new()
                };
                let kbuf: &mut [u8] = if heap_buf.is_empty() {
                    &mut stack_buf[..len]
                } else {
                    &mut heap_buf[..]
                };
                let recv_res = if let Some(sock) = file.as_socket() {
                    sock.recvfrom(kbuf, sqe.op_flags)
                } else if let Some(sock) = SocketFdAdapter::extract(&file) {
                    sock.recvfrom(kbuf, sqe.op_flags)
                } else {
                    Err(Errno::ENOTSOCK)
                };
                recv_res.and_then(|(n, _)| {
                    if n > 0 {
                        copy_to_user(va, &kbuf[..n])?;
                    }
                    Ok(n)
                })
            }
            IORING_OP_SPLICE => fs::sys_splice(
                sqe.splice_fd_in,
                0,
                sqe.fd,
                0,
                sqe.len as usize,
                sqe.op_flags,
            ),
            IORING_OP_TEE => fs::sys_tee(sqe.splice_fd_in, sqe.fd, sqe.len as usize, sqe.op_flags),
            _ => Err(Errno::EINVAL),
        };
        Some(match r {
            Ok(n) => n as i32,
            Err(e) => e.to_isize() as i32,
        })
    }

    /// Re-check pending asynchronous `POLL_ADD` requests and post CQEs for any that became ready.
    fn drain_pending_polls(&self) -> usize {
        if !self.has_pending_polls.load(Ordering::Acquire) {
            return 0;
        }
        let polls: Vec<PendingPoll> = {
            let res = self.resources.lock();
            if res.pending_polls.is_empty() {
                self.has_pending_polls.store(false, Ordering::Release);
                return 0;
            }
            res.pending_polls.clone()
        };

        let mut completed = Vec::new();
        for p in &polls {
            let got = p.file.poll(p.events) & p.events;
            if !got.is_empty() {
                completed.push((p.user_data, got.bits() as i32));
            }
        }
        if !completed.is_empty() {
            let mut res = self.resources.lock();
            for (ud, _) in &completed {
                if let Some(pos) = res.pending_polls.iter().position(|p| p.user_data == *ud) {
                    res.pending_polls.remove(pos);
                }
            }
            if res.pending_polls.is_empty() {
                self.has_pending_polls.store(false, Ordering::Release);
            }
            drop(res);
            for (ud, bits) in &completed {
                self.post_cqe(*ud, *bits, 0);
            }
        }
        completed.len()
    }

    fn execute_sqe_batch(&self, sqes: &[IoUringSqe]) {
        let mut cancel_chain = false;
        for sqe in sqes {
            let is_link = (sqe.flags & IOSQE_IO_LINK) != 0;
            let is_hardlink = (sqe.flags & IOSQE_IO_HARDLINK) != 0;
            if cancel_chain {
                self.post_cqe(sqe.user_data, Errno::ECANCELED.to_isize() as i32, 0);
                if !is_link && !is_hardlink {
                    cancel_chain = false;
                }
                continue;
            }
            if let Some(res_code) = self.execute_sqe(sqe) {
                self.post_cqe(sqe.user_data, res_code, 0);
                if is_link && !is_hardlink && res_code < 0 {
                    cancel_chain = true;
                } else if !is_link && !is_hardlink {
                    cancel_chain = false;
                }
            }
        }
    }

    pub fn enter(&self, to_submit: u32, min_complete: u32, flags: u32) -> SysResult<usize> {
        let mut submitted = 0u32;

        // 1. Pull up to `to_submit` SQEs from the shared submission ring.
        // Uses a zero-heap-allocation stack batch when `<= 32` SQEs are requested.
        if to_submit > 0 {
            let max_pull = to_submit.min(self.sq_entries) as usize;
            let mut stack_sqes = [pod_zeroed::<IoUringSqe>(); IO_URING_STACK_BATCH];
            let mut stack_len = 0usize;
            let mut heap_sqes: Vec<IoUringSqe> = if max_pull > IO_URING_STACK_BATCH {
                Vec::with_capacity(max_pull)
            } else {
                Vec::new()
            };
            {
                let _guard = self.submit_lock.lock();
                let mut head = self.ring_pages.read_u32_atomic(OFF_SQ_HEAD, Ordering::Relaxed);
                let tail = self.ring_pages.read_u32_atomic(OFF_SQ_TAIL, Ordering::Acquire);
                let avail = tail.wrapping_sub(head).min(max_pull as u32);
                for _ in 0..avail {
                    let ring_idx = (head & self.sq_mask) as usize;
                    let sqe_idx = self
                        .ring_pages
                        .read_u32_atomic(self.sq_array_off + ring_idx * 4, Ordering::Relaxed);
                    head = head.wrapping_add(1);
                    if sqe_idx >= self.sq_entries {
                        let d = self
                            .ring_pages
                            .read_u32_atomic(OFF_SQ_DROPPED, Ordering::Relaxed);
                        self.ring_pages.write_u32_atomic(
                            OFF_SQ_DROPPED,
                            d.wrapping_add(1),
                            Ordering::Release,
                        );
                        continue;
                    }
                    let mut raw = [0u8; size_of::<IoUringSqe>()];
                    self.sqe_pages
                        .read_bytes((sqe_idx as usize) * size_of::<IoUringSqe>(), &mut raw);
                    if let Some(sqe) = crate::types::pod_from_bytes::<IoUringSqe>(&raw) {
                        if max_pull <= IO_URING_STACK_BATCH {
                            stack_sqes[stack_len] = sqe;
                            stack_len += 1;
                        } else {
                            heap_sqes.push(sqe);
                        }
                        submitted += 1;
                    }
                }
                self.ring_pages
                    .write_u32_atomic(OFF_SQ_HEAD, head, Ordering::Release);
            }

            // Execute pulled SQEs outside `submit_lock` so re-entrant ops cannot deadlock.
            if max_pull <= IO_URING_STACK_BATCH {
                self.execute_sqe_batch(&stack_sqes[..stack_len]);
            } else {
                self.execute_sqe_batch(&heap_sqes);
            }
        }

        // 2. Drain any pending polls and optionally wait for `min_complete` CQEs.
        self.drain_pending_polls();
        if (flags & IORING_ENTER_GETEVENTS) != 0 && min_complete > 0 {
            let mut spins = 0u32;
            while self.cq_ready_count() < min_complete {
                self.drain_pending_polls();
                if self.cq_ready_count() >= min_complete {
                    break;
                }
                if !self.has_pending_polls.load(Ordering::Acquire) {
                    break;
                }
                if let Some(sched) = KernelServices::sched() {
                    if let Err(Errno::EINTR) = sched.sleep_ns(500_000) {
                        if submitted > 0 {
                            break;
                        }
                        return Err(Errno::EINTR);
                    }
                } else {
                    break;
                }
                spins += 1;
                if spins > 2000 {
                    break;
                }
            }
        }

        Ok(submitted as usize)
    }

    pub fn register(&self, opcode: u32, arg_ptr: usize, nr_args: u32) -> SysResult<usize> {
        match opcode {
            IORING_REGISTER_BUFFERS => {
                if arg_ptr == 0 || nr_args == 0 || nr_args > 1024 {
                    return Err(Errno::EINVAL);
                }
                let mut bufs = Vec::with_capacity(nr_args as usize);
                let base = VirtAddr::new(arg_ptr as u64);
                for i in 0..(nr_args as usize) {
                    let va = base
                        .checked_add((i * size_of::<IoVec>()) as u64)
                        .ok_or(Errno::EFAULT)?;
                    let iv: IoVec = read_user_val(va)?;
                    if iv.iov_len > 0 {
                        validate_user_range(VirtAddr::new(iv.iov_base), iv.iov_len as usize)?;
                    }
                    bufs.push(iv);
                }
                self.resources.lock().registered_buffers = bufs;
                Ok(0)
            }
            IORING_UNREGISTER_BUFFERS => {
                self.resources.lock().registered_buffers.clear();
                Ok(0)
            }
            IORING_REGISTER_FILES => {
                if arg_ptr == 0 || nr_args == 0 || nr_args > 1024 {
                    return Err(Errno::EINVAL);
                }
                let proc = current_process();
                let mut files = Vec::with_capacity(nr_args as usize);
                let base = VirtAddr::new(arg_ptr as u64);
                for i in 0..(nr_args as usize) {
                    let va = base
                        .checked_add((i * size_of::<i32>()) as u64)
                        .ok_or(Errno::EFAULT)?;
                    let fd: i32 = read_user_val(va)?;
                    if fd == -1 {
                        files.push(None);
                    } else {
                        files.push(Some(proc.fd_table.lock().get_file(fd)?));
                    }
                }
                self.resources.lock().registered_files = files;
                Ok(0)
            }
            IORING_UNREGISTER_FILES => {
                self.resources.lock().registered_files.clear();
                Ok(0)
            }
            IORING_REGISTER_EVENTFD => {
                if arg_ptr == 0 || nr_args != 1 {
                    return Err(Errno::EINVAL);
                }
                let efd: i32 = read_user_val(VirtAddr::new(arg_ptr as u64))?;
                let file = current_process().fd_table.lock().get_file(efd)?;
                self.resources.lock().eventfd = Some(file);
                self.has_eventfd.store(true, Ordering::Release);
                Ok(0)
            }
            IORING_UNREGISTER_EVENTFD => {
                self.resources.lock().eventfd = None;
                self.has_eventfd.store(false, Ordering::Release);
                Ok(0)
            }
            IORING_REGISTER_PROBE => {
                if arg_ptr == 0 {
                    return Err(Errno::EFAULT);
                }
                let count = (nr_args as usize).min(64);
                let hdr = IoUringProbeHeader {
                    last_op: IORING_OP_TEE,
                    ops_len: count as u8,
                    resv: 0,
                    resv2: [0; 3],
                };
                write_user_val(VirtAddr::new(arg_ptr as u64), &hdr)?;
                let ops_base = VirtAddr::new(arg_ptr as u64)
                    .checked_add(size_of::<IoUringProbeHeader>() as u64)
                    .ok_or(Errno::EFAULT)?;
                for i in 0..count {
                    let op = i as u8;
                    let supported = matches!(
                        op,
                        IORING_OP_NOP
                            | IORING_OP_READV
                            | IORING_OP_WRITEV
                            | IORING_OP_FSYNC
                            | IORING_OP_READ_FIXED
                            | IORING_OP_WRITE_FIXED
                            | IORING_OP_POLL_ADD
                            | IORING_OP_POLL_REMOVE
                            | IORING_OP_ACCEPT
                            | IORING_OP_OPENAT
                            | IORING_OP_CLOSE
                            | IORING_OP_STATX
                            | IORING_OP_READ
                            | IORING_OP_WRITE
                            | IORING_OP_SEND
                            | IORING_OP_RECV
                            | IORING_OP_SPLICE
                            | IORING_OP_TEE
                    );
                    let entry = IoUringProbeOp {
                        op,
                        resv: 0,
                        flags: if supported { IO_URING_OP_SUPPORTED } else { 0 },
                        resv2: 0,
                    };
                    let va = ops_base
                        .checked_add((i * size_of::<IoUringProbeOp>()) as u64)
                        .ok_or(Errno::EFAULT)?;
                    write_user_val(va, &entry)?;
                }
                Ok(0)
            }
            _ => Err(Errno::EINVAL),
        }
    }
}

impl FileOps for IoUringInstance {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        self.drain_pending_polls();
        if events.contains(PollEvents::POLLIN) && self.cq_ready_count() > 0 {
            PollEvents::POLLIN
        } else {
            PollEvents::EMPTY
        }
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        let byte_off = page_offset.saturating_mul(PAGE_SIZE as u64);
        if byte_off >= IORING_OFF_SQES {
            let idx = ((byte_off - IORING_OFF_SQES) / PAGE_SIZE as u64) as usize;
            self.sqe_pages.get_frame(idx)
        } else if byte_off >= IORING_OFF_CQ_RING {
            let idx = ((byte_off - IORING_OFF_CQ_RING) / PAGE_SIZE as u64) as usize;
            self.ring_pages.get_frame(idx)
        } else {
            let idx = (byte_off / PAGE_SIZE as u64) as usize;
            self.ring_pages.get_frame(idx)
        }
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 5,
            st_ino: self.ino,
            st_mode: FileMode::reg(0o600).bits(),
            st_nlink: 1,
            st_size: (self.ring_pages.page_count() * PAGE_SIZE) as i64,
            st_blksize: PAGE_SIZE as i64,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags::O_RDWR
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// =============================================================================
// Syscall Entry Points
// =============================================================================

pub fn sys_io_uring_setup(entries: u32, params_ptr: usize) -> SysResult<usize> {
    if params_ptr == 0 {
        return Err(Errno::EFAULT);
    }
    let va = VirtAddr::new(params_ptr as u64);
    let mut params: IoUringParams = read_user_val(va)?;
    if params.resv != [0, 0, 0] {
        return Err(Errno::EINVAL);
    }
    let ring = IoUringInstance::new(entries, &mut params)?;
    write_user_val(va, &params)?;
    let fd = current_process().fd_table.lock().alloc(ring, true, None)?;
    Ok(fd as usize)
}

pub fn sys_io_uring_enter(
    fd: i32,
    to_submit: u32,
    min_complete: u32,
    flags: u32,
    _sig_ptr: usize,
    _sigsz: usize,
) -> SysResult<usize> {
    let file = current_process().fd_table.lock().get_file(fd)?;
    let ring = file
        .as_any()
        .downcast_ref::<IoUringInstance>()
        .ok_or(Errno::EOPNOTSUPP)?;
    ring.enter(to_submit, min_complete, flags)
}

pub fn sys_io_uring_register(
    fd: i32,
    opcode: u32,
    arg_ptr: usize,
    nr_args: u32,
) -> SysResult<usize> {
    let file = current_process().fd_table.lock().get_file(fd)?;
    let ring = file
        .as_any()
        .downcast_ref::<IoUringInstance>()
        .ok_or(Errno::EOPNOTSUPP)?;
    ring.register(opcode, arg_ptr, nr_args)
}

/// Helper to create a zeroed [`IoUringSqe`] with explicit opcode/user_data.
#[inline]
pub fn empty_sqe() -> IoUringSqe {
    pod_zeroed()
}
