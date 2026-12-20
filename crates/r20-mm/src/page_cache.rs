//! Sharded `(InodeId, page_idx)` unified Page Cache returning zero-copy [`FrameRef`]s,
//! with concurrent read-side locking, dirty-page writeback, truncation, and LRU-clock eviction.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::PAGE_SIZE;
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{FrameAllocatorOps, FrameRef};
use r20_core::services::KernelServices;
use r20_core::sync::{CachePadded, LockRank, RwSpinLock};
use r20_core::vfs_iface::{InodeId, InodeOps};

use crate::buddy::global_buddy;

/// Number of cache-line-isolated lock-striped shards in [`PageCache`].
pub const PAGE_CACHE_SHARDS: usize = 64;
/// Default soft page capacity (16,384 pages = 64 MiB).
pub const DEFAULT_PAGE_CACHE_MAX_PAGES: usize = 16_384;

/// Diagnostic counters for [`PageCache`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct PageCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_pages: usize,
    pub dirty_pages: usize,
    pub evictions: u64,
}

struct CachedPage {
    frame: FrameRef,
    dirty: AtomicBool,
    access_clock: AtomicU64,
}

struct PageCacheShard {
    pages: BTreeMap<(InodeId, u64), CachedPage>,
}

impl PageCacheShard {
    const fn new() -> Self {
        Self {
            pages: BTreeMap::new(),
        }
    }
}

#[inline]
const fn shard_index(ino: InodeId, page_idx: u64) -> usize {
    // SplitMix64-inspired mixing for even distribution across 64 shards.
    let mut h = ino.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ page_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h as usize) & (PAGE_CACHE_SHARDS - 1)
}

const EMPTY_SHARD: CachePadded<RwSpinLock<PageCacheShard>> =
    CachePadded::new(RwSpinLock::with_rank(PageCacheShard::new(), LockRank::File));

/// Sharded unified `(InodeId, page_idx) -> FrameRef` page cache.
pub struct PageCache {
    shards: [CachePadded<RwSpinLock<PageCacheShard>>; PAGE_CACHE_SHARDS],
    max_pages: AtomicUsize,
    cached_pages: AtomicUsize,
    dirty_pages: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    clock: AtomicU64,
    evict_hand: AtomicUsize,
    custom_alloc: Option<Arc<dyn FrameAllocatorOps>>,
    hhdm_offset: AtomicU64,
}

// SAFETY: All interior state is synchronized via `RwSpinLock` or atomics.
unsafe impl Send for PageCache {}
unsafe impl Sync for PageCache {}

impl PageCache {
    /// Construct a `PageCache` backed by the global `KernelServices::frame_alloc()` / `BuddyAllocator`.
    pub const fn new(max_pages: usize) -> Self {
        Self {
            shards: [EMPTY_SHARD; PAGE_CACHE_SHARDS],
            max_pages: AtomicUsize::new(max_pages),
            cached_pages: AtomicUsize::new(0),
            dirty_pages: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            clock: AtomicU64::new(1),
            evict_hand: AtomicUsize::new(0),
            custom_alloc: None,
            hhdm_offset: AtomicU64::new(0),
        }
    }

    /// Construct an isolated `PageCache` with an explicit frame allocator and HHDM offset
    /// (ideal for unit tests and dedicated caches).
    pub fn with_backend(
        max_pages: usize,
        frame_alloc: Arc<dyn FrameAllocatorOps>,
        hhdm_offset: u64,
    ) -> Self {
        Self {
            shards: [EMPTY_SHARD; PAGE_CACHE_SHARDS],
            max_pages: AtomicUsize::new(max_pages),
            cached_pages: AtomicUsize::new(0),
            dirty_pages: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            clock: AtomicU64::new(1),
            evict_hand: AtomicUsize::new(0),
            custom_alloc: Some(frame_alloc),
            hhdm_offset: AtomicU64::new(hhdm_offset),
        }
    }

    /// Set the HHDM offset used when reading/writing physical page contents.
    pub fn set_hhdm_offset(&self, hhdm_offset: u64) {
        self.hhdm_offset.store(hhdm_offset, Ordering::Release);
    }

    /// Configure the soft maximum number of cached pages before clean eviction runs.
    pub fn set_max_pages(&self, max_pages: usize) {
        self.max_pages.store(max_pages, Ordering::Release);
    }

    #[inline]
    fn hhdm(&self) -> u64 {
        let off = self.hhdm_offset.load(Ordering::Acquire);
        if off != 0 || self.custom_alloc.is_some() {
            off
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

    #[inline]
    fn frame_ref_count(&self, frame: &FrameRef) -> usize {
        if let Some(ref fa) = self.custom_alloc {
            fa.ref_count(frame.pa())
        } else if let Some(fa) = KernelServices::frame_alloc() {
            fa.ref_count(frame.pa())
        } else {
            global_buddy().ref_count(frame.pa())
        }
    }

    #[inline]
    fn next_clock(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Look up `(ino, page_idx)` and return a zero-copy [`FrameRef`] clone on cache hit.
    pub fn get(&self, ino: InodeId, page_idx: u64) -> Option<FrameRef> {
        let shard = self.shards[shard_index(ino, page_idx)].read();
        if let Some(entry) = shard.pages.get(&(ino, page_idx)) {
            entry.access_clock.store(self.next_clock(), Ordering::Relaxed);
            let cloned = entry.frame.clone();
            drop(shard);
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(cloned)
        } else {
            drop(shard);
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Insert (or replace) a cached [`FrameRef`] for `(ino, page_idx)`.
    pub fn insert(&self, ino: InodeId, page_idx: u64, frame: FrameRef, dirty: bool) {
        let tick = self.next_clock();
        let replaced = {
            let mut shard = self.shards[shard_index(ino, page_idx)].write();
            shard.pages.insert(
                (ino, page_idx),
                CachedPage {
                    frame,
                    dirty: AtomicBool::new(dirty),
                    access_clock: AtomicU64::new(tick),
                },
            )
        };

        match replaced {
            Some(old) => {
                let was_dirty = old.dirty.load(Ordering::Relaxed);
                if was_dirty && !dirty {
                    self.dirty_pages.fetch_sub(1, Ordering::Relaxed);
                } else if !was_dirty && dirty {
                    self.dirty_pages.fetch_add(1, Ordering::Relaxed);
                }
                // Drop `old.frame` strictly outside the shard lock.
                drop(old);
            }
            None => {
                let total = self.cached_pages.fetch_add(1, Ordering::Relaxed) + 1;
                if dirty {
                    self.dirty_pages.fetch_add(1, Ordering::Relaxed);
                }
                let limit = self.max_pages.load(Ordering::Acquire);
                if limit > 0 && total > limit {
                    let over = (total - limit).max(1);
                    self.evict_clean(over);
                }
            }
        }
    }

    /// Look up `(ino, page_idx)` or load it via `loader` into a newly allocated zeroed 4 KiB
    /// frame without holding any shard lock during I/O, returning a zero-copy [`FrameRef`].
    pub fn get_or_load<F>(&self, ino: InodeId, page_idx: u64, loader: F) -> SysResult<FrameRef>
    where
        F: FnOnce(&mut [u8]) -> SysResult<usize>,
    {
        // Fast concurrent read-lock lookup.
        {
            let shard = self.shards[shard_index(ino, page_idx)].read();
            if let Some(entry) = shard.pages.get(&(ino, page_idx)) {
                entry.access_clock.store(self.next_clock(), Ordering::Relaxed);
                let cloned = entry.frame.clone();
                drop(shard);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(cloned);
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);

        // Allocate frame and execute `loader` completely lock-free.
        let frame = self.alloc_4k_zeroed()?;
        let hhdm = self.hhdm();
        {
            let ptr = frame.pa().to_virt(hhdm).as_mut_ptr::<u8>();
            // SAFETY: `frame` is newly allocated and exclusively owned here.
            let slice = unsafe { core::slice::from_raw_parts_mut(ptr, PAGE_SIZE) };
            loader(slice)?;
        }

        let tick = self.next_clock();
        let (result, speculative_drop) = {
            let mut shard = self.shards[shard_index(ino, page_idx)].write();
            if let Some(existing) = shard.pages.get(&(ino, page_idx)) {
                // Another CPU raced and populated `(ino, page_idx)` first; reuse it.
                existing.access_clock.store(tick, Ordering::Relaxed);
                (existing.frame.clone(), Some(frame))
            } else {
                let ret = frame.clone();
                shard.pages.insert(
                    (ino, page_idx),
                    CachedPage {
                        frame,
                        dirty: AtomicBool::new(false),
                        access_clock: AtomicU64::new(tick),
                    },
                );
                (ret, None)
            }
        };

        if let Some(unused) = speculative_drop {
            // Drop unused speculative frame outside shard lock.
            drop(unused);
        } else {
            let total = self.cached_pages.fetch_add(1, Ordering::Relaxed) + 1;
            let limit = self.max_pages.load(Ordering::Acquire);
            if limit > 0 && total > limit {
                self.evict_clean((total - limit).max(1));
            }
        }

        Ok(result)
    }

    /// Convenience wrapper loading a missing page from an [`InodeOps`] implementation.
    pub fn get_or_load_inode(&self, inode: &dyn InodeOps, page_idx: u64) -> SysResult<FrameRef> {
        let ino = inode.ino();
        self.get_or_load(ino, page_idx, |buf| inode.read_page(page_idx, buf))
    }

    /// Read bytes starting at byte `offset` for `ino` using the page cache and `loader`.
    pub fn read_at<F>(
        &self,
        ino: InodeId,
        offset: u64,
        buf: &mut [u8],
        mut loader: F,
    ) -> SysResult<usize>
    where
        F: FnMut(u64, &mut [u8]) -> SysResult<usize>,
    {
        if buf.is_empty() {
            return Ok(0);
        }
        let hhdm = self.hhdm();
        let mut done = 0usize;
        while done < buf.len() {
            let pos = offset.checked_add(done as u64).ok_or(Errno::EOVERFLOW)?;
            let page_idx = pos / PAGE_SIZE as u64;
            let page_off = (pos % PAGE_SIZE as u64) as usize;
            let chunk = (PAGE_SIZE - page_off).min(buf.len() - done);

            let frame = self.get_or_load(ino, page_idx, |page_buf| loader(page_idx, page_buf))?;
            let src_ptr = frame.pa().to_virt(hhdm).as_ptr::<u8>();
            // SAFETY: `frame` holds a live refcount while we copy `[page_off..page_off + chunk]`.
            unsafe {
                core::ptr::copy_nonoverlapping(src_ptr.add(page_off), buf.as_mut_ptr().add(done), chunk);
            }
            done += chunk;
        }
        Ok(done)
    }

    /// Write bytes starting at byte `offset` for `ino` through the page cache, marking written
    /// pages dirty. Partial-page writes invoke `loader` if the page is not yet cached.
    pub fn write_at<F>(
        &self,
        ino: InodeId,
        offset: u64,
        buf: &[u8],
        mut loader: F,
    ) -> SysResult<usize>
    where
        F: FnMut(u64, &mut [u8]) -> SysResult<usize>,
    {
        if buf.is_empty() {
            return Ok(0);
        }
        let hhdm = self.hhdm();
        let mut done = 0usize;
        while done < buf.len() {
            let pos = offset.checked_add(done as u64).ok_or(Errno::EOVERFLOW)?;
            let page_idx = pos / PAGE_SIZE as u64;
            let page_off = (pos % PAGE_SIZE as u64) as usize;
            let chunk = (PAGE_SIZE - page_off).min(buf.len() - done);

            if chunk == PAGE_SIZE {
                if let Some(existing) = self.get(ino, page_idx) {
                    let dst_ptr = existing.pa().to_virt(hhdm).as_mut_ptr::<u8>();
                    // SAFETY: `existing` holds a live refcount and `chunk == PAGE_SIZE`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(buf.as_ptr().add(done), dst_ptr, PAGE_SIZE);
                    }
                    self.mark_dirty(ino, page_idx);
                } else {
                    // Populate the freshly allocated page BEFORE publishing it to the cache.
                    let f = self.alloc_4k_zeroed()?;
                    let dst_ptr = f.pa().to_virt(hhdm).as_mut_ptr::<u8>();
                    // SAFETY: `f` is exclusively owned here and `chunk == PAGE_SIZE`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(buf.as_ptr().add(done), dst_ptr, PAGE_SIZE);
                    }
                    self.insert(ino, page_idx, f, true);
                }
            } else {
                let frame =
                    self.get_or_load(ino, page_idx, |page_buf| loader(page_idx, page_buf))?;
                let dst_ptr = frame.pa().to_virt(hhdm).as_mut_ptr::<u8>();
                // SAFETY: `frame` is live and `page_off + chunk <= PAGE_SIZE`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        buf.as_ptr().add(done),
                        dst_ptr.add(page_off),
                        chunk,
                    );
                }
                self.mark_dirty(ino, page_idx);
            }
            done += chunk;
        }
        Ok(done)
    }

    /// Mark `(ino, page_idx)` as dirty. Returns `true` if the page exists in cache.
    pub fn mark_dirty(&self, ino: InodeId, page_idx: u64) -> bool {
        let shard = self.shards[shard_index(ino, page_idx)].read();
        if let Some(entry) = shard.pages.get(&(ino, page_idx)) {
            if !entry.dirty.swap(true, Ordering::AcqRel) {
                self.dirty_pages.fetch_add(1, Ordering::Relaxed);
            }
            true
        } else {
            false
        }
    }

    /// Clear the dirty flag on `(ino, page_idx)`. Returns `true` if it was previously dirty.
    pub fn clear_dirty(&self, ino: InodeId, page_idx: u64) -> bool {
        let shard = self.shards[shard_index(ino, page_idx)].read();
        if let Some(entry) = shard.pages.get(&(ino, page_idx)) {
            if entry.dirty.swap(false, Ordering::AcqRel) {
                self.dirty_pages.fetch_sub(1, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Check whether `(ino, page_idx)` is cached and dirty.
    pub fn is_dirty(&self, ino: InodeId, page_idx: u64) -> bool {
        let shard = self.shards[shard_index(ino, page_idx)].read();
        shard
            .pages
            .get(&(ino, page_idx))
            .map_or(false, |e| e.dirty.load(Ordering::Acquire))
    }

    /// Remove a single cached page `(ino, page_idx)`. Returns `true` if removed.
    pub fn invalidate_page(&self, ino: InodeId, page_idx: u64) -> bool {
        let removed = {
            let mut shard = self.shards[shard_index(ino, page_idx)].write();
            shard.pages.remove(&(ino, page_idx))
        };
        if let Some(entry) = removed {
            self.cached_pages.fetch_sub(1, Ordering::Relaxed);
            if entry.dirty.load(Ordering::Relaxed) {
                self.dirty_pages.fetch_sub(1, Ordering::Relaxed);
            }
            drop(entry);
            true
        } else {
            false
        }
    }

    /// Remove all cached pages belonging to `ino`, returning how many were dropped.
    pub fn invalidate_inode(&self, ino: InodeId) -> usize {
        self.truncate_inode(ino, 0)
    }

    /// Remove all cached pages belonging to `ino` with `page_idx >= from_page_idx`.
    pub fn truncate_inode(&self, ino: InodeId, from_page_idx: u64) -> usize {
        let mut total_removed = 0usize;
        let mut dirty_removed = 0usize;
        let mut to_drop = Vec::new();

        for shard_lock in &self.shards {
            let mut shard = shard_lock.write();
            let keys: Vec<(InodeId, u64)> = shard
                .pages
                .range((ino, from_page_idx)..=(ino, u64::MAX))
                .map(|(&k, _)| k)
                .collect();
            for k in keys {
                if let Some(entry) = shard.pages.remove(&k) {
                    if entry.dirty.load(Ordering::Relaxed) {
                        dirty_removed += 1;
                    }
                    to_drop.push(entry);
                    total_removed += 1;
                }
            }
        }

        if total_removed > 0 {
            self.cached_pages.fetch_sub(total_removed, Ordering::Relaxed);
        }
        if dirty_removed > 0 {
            self.dirty_pages.fetch_sub(dirty_removed, Ordering::Relaxed);
        }
        // Drop all removed `FrameRef`s outside any shard lock.
        drop(to_drop);
        total_removed
    }

    /// Write back all dirty pages of `ino` in ascending page order via `writer`, clearing their
    /// dirty bits on success. Returns the number of pages flushed.
    pub fn writeback_inode<F>(&self, ino: InodeId, mut writer: F) -> SysResult<usize>
    where
        F: FnMut(u64, &[u8]) -> SysResult<usize>,
    {
        let mut dirty_list: Vec<(u64, FrameRef)> = Vec::new();
        for shard_lock in &self.shards {
            let shard = shard_lock.read();
            for (&(_, page_idx), entry) in shard.pages.range((ino, 0)..=(ino, u64::MAX)) {
                if entry.dirty.load(Ordering::Acquire) {
                    dirty_list.push((page_idx, entry.frame.clone()));
                }
            }
        }
        dirty_list.sort_unstable_by_key(|(idx, _)| *idx);

        let hhdm = self.hhdm();
        let mut flushed = 0usize;
        for (page_idx, frame) in dirty_list {
            // Clear dirty BEFORE invoking `writer` so any concurrent `write_at` during I/O
            // re-dirties the page instead of having its dirty mark clobbered on completion.
            if !self.clear_dirty(ino, page_idx) {
                continue;
            }
            let ptr = frame.pa().to_virt(hhdm).as_ptr::<u8>();
            // SAFETY: `frame` keeps the physical page pinned while writing out its 4 KiB bytes.
            let slice = unsafe { core::slice::from_raw_parts(ptr, PAGE_SIZE) };
            if let Err(e) = writer(page_idx, slice) {
                self.mark_dirty(ino, page_idx);
                return Err(e);
            }
            flushed += 1;
        }
        Ok(flushed)
    }

    /// Flush all dirty pages of `inode` through [`InodeOps::write_page`].
    pub fn flush_inode(&self, inode: &dyn InodeOps) -> SysResult<usize> {
        let ino = inode.ino();
        self.writeback_inode(ino, |page_idx, data| inode.write_page(page_idx, data))
    }

    /// Evict up to `target_pages` clean, externally unreferenced (`ref_count == 1`) pages using
    /// an LRU-clock scan across shards. Returns the number of pages evicted.
    pub fn evict_clean(&self, target_pages: usize) -> usize {
        if target_pages == 0 {
            return 0;
        }
        let start_shard = self.evict_hand.fetch_add(1, Ordering::Relaxed) & (PAGE_CACHE_SHARDS - 1);
        let mut evicted_total = 0usize;
        let mut to_drop = Vec::new();

        for offset in 0..PAGE_CACHE_SHARDS {
            if evicted_total >= target_pages {
                break;
            }
            let idx = (start_shard + offset) & (PAGE_CACHE_SHARDS - 1);
            let mut shard = self.shards[idx].write();
            if shard.pages.is_empty() {
                continue;
            }
            let need = target_pages - evicted_total;
            let mut candidates: Vec<(u64, (InodeId, u64))> = Vec::new();
            for (&k, entry) in &shard.pages {
                if !entry.dirty.load(Ordering::Acquire) && self.frame_ref_count(&entry.frame) <= 1 {
                    candidates.push((entry.access_clock.load(Ordering::Relaxed), k));
                }
            }
            candidates.sort_unstable_by_key(|(clk, _)| *clk);
            for (_, k) in candidates.into_iter().take(need) {
                if let Some(entry) = shard.pages.remove(&k) {
                    to_drop.push(entry);
                    evicted_total += 1;
                }
            }
        }

        if evicted_total > 0 {
            self.cached_pages.fetch_sub(evicted_total, Ordering::Relaxed);
            self.evictions.fetch_add(evicted_total as u64, Ordering::Relaxed);
        }
        drop(to_drop);
        evicted_total
    }

    /// Return current [`PageCacheStats`].
    pub fn stats(&self) -> PageCacheStats {
        PageCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            cached_pages: self.cached_pages.load(Ordering::Relaxed),
            dirty_pages: self.dirty_pages.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

static GLOBAL_PAGE_CACHE: PageCache = PageCache::new(DEFAULT_PAGE_CACHE_MAX_PAGES);

/// Access the global unified Page Cache.
#[inline]
pub fn global_page_cache() -> &'static PageCache {
    &GLOBAL_PAGE_CACHE
}

/// Configure the global Page Cache HHDM offset during early boot.
pub fn init_global(hhdm_offset: u64) {
    GLOBAL_PAGE_CACHE.set_hhdm_offset(hhdm_offset);
}
