//! Linux-compatible `memfd_create(2)` anonymous in-memory file backed by zero-copy
//! refcounted [`FrameRef`]s with full `F_ADD_SEALS` / `F_GET_SEALS` seal enforcement.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};

use r20_core::addr::PAGE_SIZE;
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{FrameAllocatorOps, FrameRef};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock};
use r20_core::vfs_iface::{FileMode, FileOps, InodeId, KStat, OpenFlags, SeekFrom};

use crate::buddy::global_buddy;

/// `memfd_create` flags (`MFD_*`).
pub const MFD_CLOEXEC: u32 = 0x0001;
pub const MFD_ALLOW_SEALING: u32 = 0x0002;
pub const MFD_HUGETLB: u32 = 0x0004;
const KNOWN_MFD_FLAGS: u32 = MFD_CLOEXEC | MFD_ALLOW_SEALING | MFD_HUGETLB;

/// `fcntl` commands for memfd file sealing (Linux generic ABI).
pub const F_ADD_SEALS: usize = 1033;
pub const F_GET_SEALS: usize = 1034;

/// Linux memfd seal bitflags (`F_SEAL_*`).
pub const F_SEAL_SEAL: u32 = 0x0001;
pub const F_SEAL_SHRINK: u32 = 0x0002;
pub const F_SEAL_GROW: u32 = 0x0004;
pub const F_SEAL_WRITE: u32 = 0x0008;
pub const F_SEAL_FUTURE_WRITE: u32 = 0x0010;
const KNOWN_SEALS: u32 =
    F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_FUTURE_WRITE;

/// Maximum Linux memfd name length (`NAME_MAX - strlen("memfd:")`).
const MAX_MEMFD_NAME_LEN: usize = 249;

/// Lock-free bit-packed atomic encoding write-seal bits alongside active writable shared page
/// counts so `AddressSpace` (`LockRank::AddressSpace = 60`) can atomically check seals and
/// update mapping counts under its own lock with zero TOCTOU and zero lock-rank inversion:
/// - bit 63: `F_SEAL_WRITE` active (rejects both new mappings and adding seal when count > 0)
/// - bit 62: `F_SEAL_FUTURE_WRITE` active (rejects new mappings, permits fork of existing ones)
/// - bits 0..62: exact number of active `MAP_SHARED | PROT_WRITE` mapped pages
const SEAL_WRITE_BIT: u64 = 1u64 << 63;
const SEAL_FUTURE_WRITE_BIT: u64 = 1u64 << 62;
const SEAL_FLAGS_MASK: u64 = SEAL_WRITE_BIT | SEAL_FUTURE_WRITE_BIT;
const MAP_COUNT_MASK: u64 = !SEAL_FLAGS_MASK;

static NEXT_MEMFD_INO: AtomicU64 = AtomicU64::new(0x0001_0000_0000_0001);

struct MemfdInner {
    pages: BTreeMap<u64, FrameRef>,
    size: u64,
    cursor: u64,
    seals: u32,
    open_flags: OpenFlags,
}

/// Anonymous RAM-backed file created by [`memfd_create`], implementing [`FileOps`] with
/// zero-copy [`FileOps::mmap_frame`] and Linux sealing semantics.
pub struct MemfdFile {
    ino: InodeId,
    name: String,
    inner: SpinLock<MemfdInner>,
    /// Lock-free write-seal + writable shared mapped page counter.
    seal_map_state: AtomicU64,
    custom_alloc: Option<Arc<dyn FrameAllocatorOps>>,
    hhdm_offset: u64,
}

impl MemfdFile {
    /// Create a new `MemfdFile` using the global frame allocator.
    pub fn new(name: &str, flags: u32) -> SysResult<Arc<Self>> {
        let hhdm = if let Some(hal) = KernelServices::hal() {
            hal.hhdm_offset()
        } else {
            global_buddy().hhdm_offset()
        };
        Self::new_internal(name, flags, None, hhdm)
    }

    /// Create a new `MemfdFile` with an explicit frame allocator and HHDM offset
    /// (for isolated unit tests or custom memory pools).
    pub fn with_backend(
        name: &str,
        flags: u32,
        frame_alloc: Arc<dyn FrameAllocatorOps>,
        hhdm_offset: u64,
    ) -> SysResult<Arc<Self>> {
        Self::new_internal(name, flags, Some(frame_alloc), hhdm_offset)
    }

    fn new_internal(
        name: &str,
        flags: u32,
        custom_alloc: Option<Arc<dyn FrameAllocatorOps>>,
        hhdm_offset: u64,
    ) -> SysResult<Arc<Self>> {
        if (flags & !KNOWN_MFD_FLAGS) != 0 || name.len() > MAX_MEMFD_NAME_LEN {
            return Err(Errno::EINVAL);
        }
        let initial_seals = if (flags & MFD_ALLOW_SEALING) != 0 {
            0
        } else {
            // Linux semantics: sealing is permanently blocked unless MFD_ALLOW_SEALING is set.
            F_SEAL_SEAL
        };
        let mut open_flags = OpenFlags::O_RDWR;
        if (flags & MFD_CLOEXEC) != 0 {
            open_flags |= OpenFlags::O_CLOEXEC;
        }

        let ino = NEXT_MEMFD_INO.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Self {
            ino,
            name: String::from(name),
            inner: SpinLock::with_rank(
                MemfdInner {
                    pages: BTreeMap::new(),
                    size: 0,
                    cursor: 0,
                    seals: initial_seals,
                    open_flags,
                },
                LockRank::File,
            ),
            seal_map_state: AtomicU64::new(0),
            custom_alloc,
            hhdm_offset,
        }))
    }

    #[inline]
    pub fn ino(&self) -> InodeId {
        self.ino
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    fn hhdm(&self) -> u64 {
        if self.custom_alloc.is_some() || self.hhdm_offset != 0 {
            self.hhdm_offset
        } else {
            global_buddy().hhdm_offset()
        }
    }

    #[inline]
    fn alloc_4k_zeroed(&self) -> SysResult<FrameRef> {
        if let Some(ref fa) = self.custom_alloc {
            fa.alloc_4k_zeroed()
        } else if let Some(fa) = KernelServices::frame_alloc() {
            fa.alloc_4k_zeroed()
        } else {
            global_buddy().alloc_4k_zeroed()
        }
    }

    /// Return current seal bitmask (`F_GET_SEALS`).
    pub fn get_seals(&self) -> u32 {
        self.inner.lock().seals
    }

    /// Add one or more seal bits (`F_ADD_SEALS`).
    ///
    /// Fails with:
    /// - `EINVAL` if unknown seal bits are present
    /// - `EPERM` if `F_SEAL_SEAL` is already set
    /// - `EBUSY` if adding `F_SEAL_WRITE` while active writable shared mappings exist
    pub fn add_seals(&self, new_seals: u32) -> SysResult<()> {
        if (new_seals & !KNOWN_SEALS) != 0 {
            return Err(Errno::EINVAL);
        }
        let mut inner = self.inner.lock();
        if (inner.seals & F_SEAL_SEAL) != 0 {
            return Err(Errno::EPERM);
        }

        let want_write_seal = (new_seals & F_SEAL_WRITE) != 0;
        let want_future_seal = (new_seals & F_SEAL_FUTURE_WRITE) != 0;
        if want_write_seal || want_future_seal {
            let mut add_bits = 0u64;
            if want_write_seal {
                add_bits |= SEAL_WRITE_BIT;
            }
            if want_future_seal {
                add_bits |= SEAL_FUTURE_WRITE_BIT;
            }
            let mut cur = self.seal_map_state.load(Ordering::Acquire);
            loop {
                if want_write_seal && (cur & MAP_COUNT_MASK) > 0 {
                    return Err(Errno::EBUSY);
                }
                let next = cur | add_bits;
                match self.seal_map_state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(observed) => cur = observed,
                }
            }
        }

        inner.seals |= new_seals;
        Ok(())
    }

    /// Current logical file size in bytes.
    pub fn size(&self) -> u64 {
        self.inner.lock().size
    }

    /// Number of currently materialized 4 KiB physical pages backing this memfd.
    pub fn resident_pages(&self) -> usize {
        self.inner.lock().pages.len()
    }

    /// Lock-free atomic check & increment called by `AddressSpace` (safely inside
    /// `LockRank::AddressSpace`) when establishing `pages` of `MAP_SHARED | PROT_WRITE` mapping.
    /// Rejects with `EPERM` if `F_SEAL_WRITE` or `F_SEAL_FUTURE_WRITE` is set.
    pub fn acquire_writable_shared_pages(&self, pages: usize) -> SysResult<()> {
        if pages == 0 {
            return Ok(());
        }
        let delta = pages as u64;
        let mut cur = self.seal_map_state.load(Ordering::Acquire);
        loop {
            if (cur & SEAL_FLAGS_MASK) != 0 {
                return Err(Errno::EPERM);
            }
            let count = cur & MAP_COUNT_MASK;
            let new_count = count.checked_add(delta).ok_or(Errno::ENOMEM)?;
            if new_count > MAP_COUNT_MASK {
                return Err(Errno::ENOMEM);
            }
            match self.seal_map_state.compare_exchange_weak(
                cur,
                new_count,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(observed) => cur = observed,
            }
        }
    }

    /// Lock-free atomic increment called by `AddressSpace::clone_cow` (safely inside
    /// `LockRank::AddressSpace`) when inheriting an existing `MAP_SHARED | PROT_WRITE` mapping
    /// across `fork` (preserves existing mappings even under `F_SEAL_FUTURE_WRITE`).
    pub fn clone_writable_shared_pages(&self, pages: usize) {
        if pages == 0 {
            return;
        }
        let delta = pages as u64;
        let mut cur = self.seal_map_state.load(Ordering::Acquire);
        loop {
            let flags = cur & SEAL_FLAGS_MASK;
            let count = (cur & MAP_COUNT_MASK).saturating_add(delta).min(MAP_COUNT_MASK);
            match self.seal_map_state.compare_exchange_weak(
                cur,
                flags | count,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Lock-free atomic decrement called by `AddressSpace` when `pages` of
    /// `MAP_SHARED | PROT_WRITE` mapping are unmapped, downgraded, or dropped.
    pub fn release_writable_shared_pages(&self, pages: usize) {
        if pages == 0 {
            return;
        }
        let delta = pages as u64;
        let mut cur = self.seal_map_state.load(Ordering::Acquire);
        loop {
            let flags = cur & SEAL_FLAGS_MASK;
            let count = (cur & MAP_COUNT_MASK).saturating_sub(delta);
            match self.seal_map_state.compare_exchange_weak(
                cur,
                flags | count,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Number of active writable shared mapped pages tracked on this memfd.
    pub fn writable_shared_pages(&self) -> usize {
        (self.seal_map_state.load(Ordering::Acquire) & MAP_COUNT_MASK) as usize
    }

    fn pwrite_inner(&self, offset: u64, buf: &[u8], use_cursor: bool) -> SysResult<usize> {
        let hhdm = self.hhdm();
        let mut inner = self.inner.lock();
        if (inner.seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE)) != 0 {
            return Err(Errno::EPERM);
        }

        let start_off = if use_cursor {
            if inner.open_flags.is_append() {
                inner.size
            } else {
                inner.cursor
            }
        } else {
            offset
        };

        if buf.is_empty() {
            return Ok(0);
        }
        let end_off = start_off
            .checked_add(buf.len() as u64)
            .ok_or(Errno::EFBIG)?;
        if end_off > inner.size && (inner.seals & F_SEAL_GROW) != 0 {
            return Err(Errno::EPERM);
        }

        let mut done = 0usize;
        while done < buf.len() {
            let pos = start_off + done as u64;
            let page_idx = pos / PAGE_SIZE as u64;
            let page_off = (pos % PAGE_SIZE as u64) as usize;
            let chunk = (PAGE_SIZE - page_off).min(buf.len() - done);

            let frame_pa = if let Some(existing) = inner.pages.get(&page_idx) {
                existing.pa()
            } else {
                // `LockRank::File (40) < LockRank::FrameAlloc (110)`, so allocation is lock-order safe.
                let new_frame = self.alloc_4k_zeroed()?;
                let pa = new_frame.pa();
                inner.pages.insert(page_idx, new_frame);
                pa
            };

            let dst = frame_pa.to_virt(hhdm).as_mut_ptr::<u8>();
            // SAFETY: `frame_pa` is owned by `inner.pages` under lock and `page_off + chunk <= PAGE_SIZE`.
            unsafe {
                core::ptr::copy_nonoverlapping(buf.as_ptr().add(done), dst.add(page_off), chunk);
            }
            done += chunk;
        }

        if end_off > inner.size {
            inner.size = end_off;
        }
        if use_cursor {
            inner.cursor = end_off;
        }
        Ok(done)
    }

    fn pread_inner(&self, offset: u64, buf: &mut [u8], use_cursor: bool) -> SysResult<usize> {
        let hhdm = self.hhdm();
        let mut inner = self.inner.lock();
        let start_off = if use_cursor { inner.cursor } else { offset };
        if start_off >= inner.size || buf.is_empty() {
            return Ok(0);
        }
        let avail = (inner.size - start_off).min(buf.len() as u64) as usize;
        let mut done = 0usize;

        while done < avail {
            let pos = start_off + done as u64;
            let page_idx = pos / PAGE_SIZE as u64;
            let page_off = (pos % PAGE_SIZE as u64) as usize;
            let chunk = (PAGE_SIZE - page_off).min(avail - done);

            if let Some(frame) = inner.pages.get(&page_idx) {
                let src = frame.pa().to_virt(hhdm).as_ptr::<u8>();
                // SAFETY: `frame` is live under lock and `page_off + chunk <= PAGE_SIZE`.
                unsafe {
                    core::ptr::copy_nonoverlapping(src.add(page_off), buf.as_mut_ptr().add(done), chunk);
                }
            } else {
                // Sparse unallocated hole reads as zeroes.
                buf[done..done + chunk].fill(0);
            }
            done += chunk;
        }

        if use_cursor {
            inner.cursor = start_off + done as u64;
        }
        Ok(done)
    }
}

impl FileOps for MemfdFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.pread_inner(0, buf, true)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.pwrite_inner(0, buf, true)
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        self.pread_inner(offset, buf, false)
    }

    fn pwrite(&self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        self.pwrite_inner(offset, buf, false)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        match cmd {
            F_GET_SEALS => Ok(self.get_seals() as usize),
            F_ADD_SEALS => {
                self.add_seals(arg as u32)?;
                Ok(0)
            }
            _ => Err(Errno::ENOTTY),
        }
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        let inner = self.inner.lock();
        let mut ready = PollEvents::POLLIN;
        if (inner.seals & (F_SEAL_WRITE | F_SEAL_FUTURE_WRITE)) == 0 {
            ready |= PollEvents::POLLOUT;
        }
        ready & events
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        let mut inner = self.inner.lock();
        if let Some(existing) = inner.pages.get(&page_offset) {
            return Ok(existing.clone());
        }
        let frame = self.alloc_4k_zeroed()?;
        let cloned = frame.clone();
        inner.pages.insert(page_offset, frame);
        Ok(cloned)
    }

    fn try_cached_mmap_frames(&self, start_page: u64, out: &mut [Option<FrameRef>]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let inner = self.inner.lock();
        let mut count = 0usize;
        for (&pg, frame) in inner.pages.range(start_page..) {
            let expected = start_page + count as u64;
            if pg != expected || count >= out.len() {
                break;
            }
            out[count] = Some(frame.clone());
            count += 1;
        }
        count
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let mut inner = self.inner.lock();
        let new_pos: i128 = match pos {
            SeekFrom::Start(off) => off as i128,
            SeekFrom::Current(delta) => (inner.cursor as i128) + (delta as i128),
            SeekFrom::End(delta) => (inner.size as i128) + (delta as i128),
        };
        if new_pos < 0 || new_pos > i64::MAX as i128 {
            return Err(Errno::EINVAL);
        }
        inner.cursor = new_pos as u64;
        Ok(inner.cursor)
    }

    fn stat(&self) -> SysResult<KStat> {
        let inner = self.inner.lock();
        Ok(KStat {
            st_dev: 0,
            st_ino: self.ino,
            st_mode: FileMode::reg(0o600).bits(),
            st_nlink: 1,
            st_uid: 0,
            st_gid: 0,
            st_rdev: 0,
            st_size: inner.size as i64,
            st_blksize: PAGE_SIZE as i64,
            st_blocks: (inner.pages.len() as i64) * ((PAGE_SIZE / 512) as i64),
            ..Default::default()
        })
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        let hhdm = self.hhdm();
        let mut dropped_frames: Vec<FrameRef> = Vec::new();
        {
            let mut inner = self.inner.lock();
            if len < inner.size && (inner.seals & F_SEAL_SHRINK) != 0 {
                return Err(Errno::EPERM);
            }
            if len > inner.size && (inner.seals & F_SEAL_GROW) != 0 {
                return Err(Errno::EPERM);
            }
            if len < inner.size {
                let keep_pages = (len.saturating_add(PAGE_SIZE as u64 - 1)) / PAGE_SIZE as u64;
                let remove_keys: Vec<u64> = inner
                    .pages
                    .range(keep_pages..)
                    .map(|(&k, _)| k)
                    .collect();
                for k in remove_keys {
                    if let Some(f) = inner.pages.remove(&k) {
                        dropped_frames.push(f);
                    }
                }
                let tail_off = (len % PAGE_SIZE as u64) as usize;
                if tail_off != 0 {
                    let last_page = len / PAGE_SIZE as u64;
                    if let Some(frame) = inner.pages.get(&last_page) {
                        let ptr = frame.pa().to_virt(hhdm).as_mut_ptr::<u8>();
                        // SAFETY: `frame` is live under lock and `tail_off < PAGE_SIZE`.
                        unsafe {
                            core::ptr::write_bytes(ptr.add(tail_off), 0, PAGE_SIZE - tail_off);
                        }
                    }
                }
            }
            inner.size = len;
        }
        // Drop truncated frames outside `inner` lock.
        drop(dropped_frames);
        Ok(())
    }

    fn flags(&self) -> OpenFlags {
        self.inner.lock().open_flags
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        let mut inner = self.inner.lock();
        let preserve = OpenFlags(inner.open_flags.bits() & (OpenFlags::O_ACCMODE | OpenFlags::O_CLOEXEC.bits()));
        let mutable_mask = OpenFlags::O_APPEND.bits() | OpenFlags::O_NONBLOCK.bits();
        inner.open_flags = OpenFlags(preserve.bits() | (flags.bits() & mutable_mask));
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

/// Create a Linux `memfd_create(name, flags)` file handle using the global frame allocator.
pub fn memfd_create(name: &str, flags: u32) -> SysResult<Arc<dyn FileOps>> {
    Ok(MemfdFile::new(name, flags)?)
}
