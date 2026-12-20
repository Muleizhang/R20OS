//! Pure-Rust read-write ext4 filesystem driver over `Arc<dyn BlockDevice>`.
//!
//! Features:
//! - Superblock & 32/64-byte Block Group Descriptor parsing/serialization
//! - Full CRC32C (`metadata_csum`) verification and live checksum maintenance across superblock,
//!   group descriptors, block/inode bitmaps, inodes, directory tails, and external extent blocks
//! - Extent trees (lookup, merge, split depth 0 -> 1, truncation) + legacy block-map read fallback
//! - Linear & HTree (`dir_index` Half-MD4 / TEA / Legacy) directory lookup
//! - Ordered metadata flush (`data=ordered`: data blocks -> device barrier -> metadata -> barrier)
//! - Full VFS `InodeOps` & `FileOps` support: read, write, create, mkdir, unlink, rmdir, rename,
//!   symlink, readlink, link, chmod, chown, truncate, readdir, sync, mmap_frame.

pub mod checksum;
pub mod dir;
pub mod extent;
pub mod inode;
pub mod superblock;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use r20_core::addr::PAGE_SIZE;
use r20_core::dev_iface::BlockDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::FrameRef;
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{
    Dirent, FileMode, FileOps, InodeId, InodeOps, KStat, KStatFs, OpenFlags, SeekFrom,
};

use crate::frame_buf::{alloc_page_frame, read_frame_bytes, write_frame_bytes, zero_frame_bytes};
use crate::mount::{MountedFsOps, EXT4_SUPER_MAGIC};

use self::checksum::bitmap_checksum;
use self::dir::{
    dir_add_entry, dir_init_empty, dir_is_empty, dir_lookup, dir_readdir, dir_remove_entry,
    dir_update_entry, mode_to_ext4_ft, EXT4_FT_DIR, EXT4_FT_SYMLINK,
};
use self::extent::{
    insert_extent_block, lookup_block, lookup_extent_run, mark_extent_block_initialized,
    truncate_extents,
};
use self::inode::{Ext4DiskInode, EXT4_EXTENTS_FL};
use self::superblock::{
    Ext4GroupDesc, Ext4Superblock, COMPAT_RESIZE_INODE, EXT4_BG_BLOCK_UNINIT,
    EXT4_BG_INODE_UNINIT, EXT4_BG_INODE_ZEROED, EXT4_ROOT_INO,
};

static NEXT_EXT4_DEV: AtomicU64 = AtomicU64::new(1000);
const DEFAULT_CLEAN_CACHE_BLOCKS: usize = 4096;
const DEFAULT_MMAP_CACHE_PAGES: usize = 4096;
const MAX_INODE_CACHE_ENTRIES: usize = 16_384;
/// Flush dirty buffers automatically once buffered dirty blocks reach ~8 MiB (2048 x 4 KiB).
const DIRTY_FLUSH_THRESHOLD_BLOCKS: usize = 2048;
/// Max contiguous blocks read/written in a single VirtIO-Blk request (256 KiB for 4 KiB blocks).
const MAX_IO_RUN_BLOCKS: usize = 64;
/// Max contiguous pages prefetched on an ext4 `mmap_frame` miss (64 KiB fault-around window).
const MMAP_READAHEAD_PAGES: u32 = 16;

/// Mutable filesystem state protected by an internal [`SpinLock`].
pub struct Ext4Core {
    pub(crate) dev: Arc<dyn BlockDevice>,
    pub(crate) sb: Ext4Superblock,
    pub(crate) groups: Vec<Ext4GroupDesc>,
    data_dirty: BTreeMap<u64, Vec<u8>>,
    meta_dirty: BTreeMap<u64, Vec<u8>>,
    clean_cache: BTreeMap<u64, (u64, Arc<Vec<u8>>)>,
    clean_lru: BTreeSet<(u64, u64)>,
    max_clean_blocks: usize,
    cache_clock: u64,
    mmap_cache: BTreeMap<(u32, u64), (u64, FrameRef)>,
    mmap_lru: BTreeSet<(u64, u32, u64)>,
    mmap_writable: BTreeSet<(u32, u64)>,
    max_mmap_pages: usize,
    inode_cache: BTreeMap<u32, Ext4DiskInode>,
    open_counts: BTreeMap<u32, usize>,
    sb_dirty: bool,
    dirty_groups: Vec<bool>,
}

impl Ext4Core {
    fn raw_read_bytes(dev: &dyn BlockDevice, byte_off: u64, len: usize) -> SysResult<Vec<u8>> {
        let sec_sz = dev.block_size();
        if sec_sz == 0 || !sec_sz.is_power_of_two() {
            return Err(Errno::EIO);
        }
        let start_lba = byte_off / sec_sz as u64;
        let intra = (byte_off % sec_sz as u64) as usize;
        let total = intra + len;
        let sectors = (total + sec_sz - 1) / sec_sz;
        let mut tmp = vec![0u8; sectors * sec_sz];
        let mut done = 0usize;
        while done < sectors {
            let lba = start_lba + done as u64;
            let off = done * sec_sz;
            let n = dev.read_blocks(lba, &mut tmp[off..])?;
            if n < sec_sz {
                return Err(Errno::EIO);
            }
            done += n / sec_sz;
        }
        if intra == 0 && len == tmp.len() {
            Ok(tmp)
        } else {
            Ok(tmp[intra..intra + len].to_vec())
        }
    }

    fn raw_write_blocks(
        dev: &dyn BlockDevice,
        start_blk: u64,
        block_size: usize,
        data: &[u8],
    ) -> SysResult<()> {
        let sec_sz = dev.block_size();
        if sec_sz == 0 || block_size % sec_sz != 0 || data.len() % block_size != 0 {
            return Err(Errno::EIO);
        }
        let lba = start_blk
            .checked_mul((block_size / sec_sz) as u64)
            .ok_or(Errno::EIO)?;
        let n = dev.write_blocks(lba, data)?;
        if n != data.len() {
            return Err(Errno::EIO);
        }
        Ok(())
    }

    fn next_cache_tick(&mut self) -> u64 {
        self.cache_clock = self.cache_clock.wrapping_add(1);
        self.cache_clock
    }

    fn clean_cache_get_shared(&mut self, blk: u64) -> Option<Arc<Vec<u8>>> {
        let now = self.next_cache_tick();
        if let Some((tick, data)) = self.clean_cache.get_mut(&blk) {
            let old = *tick;
            *tick = now;
            let out = Arc::clone(data);
            self.clean_lru.remove(&(old, blk));
            self.clean_lru.insert((now, blk));
            return Some(out);
        }
        None
    }

    fn clean_cache_insert_shared(&mut self, blk: u64, data: Arc<Vec<u8>>) {
        if let Some((old_tick, _)) = self.clean_cache.remove(&blk) {
            self.clean_lru.remove(&(old_tick, blk));
        }
        while self.clean_cache.len() >= self.max_clean_blocks {
            if let Some(&(evict_tick, evict_blk)) = self.clean_lru.iter().next() {
                self.clean_lru.remove(&(evict_tick, evict_blk));
                self.clean_cache.remove(&evict_blk);
            } else {
                break;
            }
        }
        let now = self.next_cache_tick();
        self.clean_cache.insert(blk, (now, data));
        self.clean_lru.insert((now, blk));
    }

    fn clean_cache_insert(&mut self, blk: u64, data: Vec<u8>) {
        self.clean_cache_insert_shared(blk, Arc::new(data));
    }

    fn clean_cache_remove(&mut self, blk: u64) {
        if let Some((old_tick, _)) = self.clean_cache.remove(&blk) {
            self.clean_lru.remove(&(old_tick, blk));
        }
    }

    /// Write back a single writable cached mmap page if its contents differ from the file.
    fn writeback_mmap_page(&mut self, ino: u32, page_offset: u64) -> SysResult<()> {
        let Some((_, frame)) = self.mmap_cache.get(&(ino, page_offset)) else {
            return Ok(());
        };
        let frame = frame.clone();
        let inode = match self.read_inode(ino) {
            Ok(i) if i.mode != 0 && i.is_reg() => i,
            _ => return Ok(()),
        };
        let Some(byte_off) = page_offset.checked_mul(PAGE_SIZE as u64) else {
            return Ok(());
        };
        if byte_off >= inode.size {
            return Ok(());
        }
        let len = (inode.size - byte_off).min(PAGE_SIZE as u64) as usize;
        let mut frame_bytes = vec![0u8; len];
        read_frame_bytes(&frame, 0, &mut frame_bytes)?;
        let mut disk_bytes = vec![0u8; len];
        let _ = self.read_file_bytes(ino, byte_off, &mut disk_bytes)?;
        if frame_bytes != disk_bytes {
            let _ = self.write_file_bytes_inner(ino, byte_off, &frame_bytes, false)?;
        }
        Ok(())
    }

    fn flush_mmap_writable(&mut self) -> SysResult<()> {
        if self.mmap_writable.is_empty() {
            return Ok(());
        }
        let keys: Vec<(u32, u64)> = self.mmap_writable.iter().copied().collect();
        for (ino, page_offset) in keys {
            self.writeback_mmap_page(ino, page_offset)?;
        }
        Ok(())
    }

    fn flush_mmap_writable_for_inode(&mut self, target_ino: u32) -> SysResult<()> {
        if self.mmap_writable.is_empty() {
            return Ok(());
        }
        let keys: Vec<(u32, u64)> = self
            .mmap_writable
            .range((target_ino, 0)..=(target_ino, u64::MAX))
            .copied()
            .collect();
        for (ino, page_offset) in keys {
            self.writeback_mmap_page(ino, page_offset)?;
        }
        Ok(())
    }

    fn insert_mmap_frame(
        &mut self,
        ino: u32,
        page_offset: u64,
        frame: FrameRef,
        writable: bool,
    ) {
        let key = (ino, page_offset);
        if let Some((old_tick, _)) = self.mmap_cache.remove(&key) {
            self.mmap_lru.remove(&(old_tick, ino, page_offset));
        }
        while self.mmap_cache.len() >= self.max_mmap_pages {
            if let Some(&(ev_tick, ev_ino, ev_page)) = self.mmap_lru.iter().next() {
                if self.mmap_writable.remove(&(ev_ino, ev_page)) {
                    let _ = self.writeback_mmap_page(ev_ino, ev_page);
                }
                self.mmap_lru.remove(&(ev_tick, ev_ino, ev_page));
                self.mmap_cache.remove(&(ev_ino, ev_page));
            } else {
                break;
            }
        }
        let now = self.next_cache_tick();
        self.mmap_cache.insert(key, (now, frame));
        self.mmap_lru.insert((now, ino, page_offset));
        if writable {
            self.mmap_writable.insert(key);
        }
    }

    fn get_or_load_mmap_frame(
        &mut self,
        ino: u32,
        page_offset: u64,
        writable: bool,
    ) -> SysResult<FrameRef> {
        let key = (ino, page_offset);
        if let Some((tick, frame)) = self.mmap_cache.get_mut(&key) {
            r20_core::perf::PERF
                .ext4_mmap_hits
                .fetch_add(1, Ordering::Relaxed);
            let old = *tick;
            let frame_clone = frame.clone();
            let now = self.cache_clock.wrapping_add(1);
            self.cache_clock = now;
            *tick = now;
            self.mmap_lru.remove(&(old, ino, page_offset));
            self.mmap_lru.insert((now, ino, page_offset));
            if writable {
                self.mmap_writable.insert(key);
            }
            return Ok(frame_clone);
        }

        r20_core::perf::PERF
            .ext4_mmap_misses
            .fetch_add(1, Ordering::Relaxed);
        let byte_off = page_offset
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;

        // Fast 4 KiB-aligned path with contiguous extent read-ahead straight into `mmap_cache`
        // (avoids polluting `clean_cache` and populates up to 16 pages in a single VirtIO-Blk read!).
        if self.sb.block_size == PAGE_SIZE {
            let inode = self.read_inode(ino)?;
            if inode.is_dir() {
                return Err(Errno::EISDIR);
            }
            if byte_off >= inode.size || page_offset > u32::MAX as u64 {
                let frame = alloc_page_frame()?;
                self.insert_mmap_frame(ino, page_offset, frame.clone(), writable);
                return Ok(frame);
            }
            let pages_to_eof = (((inode.size - byte_off) + PAGE_SIZE as u64 - 1) / PAGE_SIZE as u64)
                .min(MMAP_READAHEAD_PAGES as u64) as u32;
            match lookup_extent_run(self, &inode, page_offset as u32, pages_to_eof)? {
                None | Some((_, _, true)) => {
                    let frame = alloc_page_frame()?;
                    self.insert_mmap_frame(ino, page_offset, frame.clone(), writable);
                    return Ok(frame);
                }
                Some((phys_start, raw_run, false)) => {
                    // Stop read-ahead at the first page already resident in `mmap_cache`.
                    let mut run_len = raw_run as usize;
                    for k in 1..run_len {
                        if self.mmap_cache.contains_key(&(ino, page_offset + k as u64)) {
                            run_len = k;
                            break;
                        }
                    }

                    let mut target_frame: Option<FrameRef> = None;
                    let mut idx = 0usize;
                    while idx < run_len {
                        let phys = phys_start + idx as u64;
                        let cached_slice: Option<Arc<Vec<u8>>> =
                            if let Some(b) = self.meta_dirty.get(&phys) {
                                Some(Arc::new(b.clone()))
                            } else if let Some(b) = self.data_dirty.get(&phys) {
                                Some(Arc::new(b.clone()))
                            } else {
                                self.clean_cache_get_shared(phys)
                            };

                        if let Some(blk) = cached_slice {
                            r20_core::perf::PERF
                                .ext4_blk_hits
                                .fetch_add(1, Ordering::Relaxed);
                            let pg = page_offset + idx as u64;
                            let pg_off = pg * PAGE_SIZE as u64;
                            let copy_len =
                                (inode.size.saturating_sub(pg_off)).min(PAGE_SIZE as u64) as usize;
                            let frame = alloc_page_frame()?;
                            if copy_len > 0 {
                                write_frame_bytes(&frame, 0, &blk[..copy_len])?;
                            }
                            self.insert_mmap_frame(ino, pg, frame.clone(), idx == 0 && writable);
                            if idx == 0 {
                                target_frame = Some(frame);
                            }
                            idx += 1;
                        } else {
                            // Batch all consecutive uncached blocks into ONE VirtIO-Blk read!
                            let mut miss_len = 1usize;
                            while idx + miss_len < run_len {
                                let next_phys = phys_start + (idx + miss_len) as u64;
                                if self.meta_dirty.contains_key(&next_phys)
                                    || self.data_dirty.contains_key(&next_phys)
                                    || self.clean_cache.contains_key(&next_phys)
                                {
                                    break;
                                }
                                miss_len += 1;
                            }
                            let disk_off = phys
                                .checked_mul(PAGE_SIZE as u64)
                                .ok_or(Errno::EIO)?;
                            let raw = Self::raw_read_bytes(
                                self.dev.as_ref(),
                                disk_off,
                                miss_len * PAGE_SIZE,
                            )?;
                            r20_core::perf::PERF
                                .ext4_blk_misses
                                .fetch_add(miss_len as u64, Ordering::Relaxed);
                            for k in 0..miss_len {
                                let pg = page_offset + (idx + k) as u64;
                                let pg_off = pg * PAGE_SIZE as u64;
                                let copy_len = (inode.size.saturating_sub(pg_off))
                                    .min(PAGE_SIZE as u64)
                                    as usize;
                                let frame = alloc_page_frame()?;
                                if copy_len > 0 {
                                    let slice_off = k * PAGE_SIZE;
                                    write_frame_bytes(
                                        &frame,
                                        0,
                                        &raw[slice_off..slice_off + copy_len],
                                    )?;
                                }
                                self.insert_mmap_frame(
                                    ino,
                                    pg,
                                    frame.clone(),
                                    idx + k == 0 && writable,
                                );
                                if idx + k == 0 {
                                    target_frame = Some(frame);
                                }
                            }
                            idx += miss_len;
                        }
                    }
                    if let Some(frame) = target_frame {
                        return Ok(frame);
                    }
                }
            }
        }

        // Generic fallback for non-4KiB ext4 block sizes (e.g. 1 KiB / 2 KiB).
        let mut tmp = vec![0u8; PAGE_SIZE];
        let n = self.read_file_bytes(ino, byte_off, &mut tmp)?;
        let frame = alloc_page_frame()?;
        if n > 0 {
            write_frame_bytes(&frame, 0, &tmp[..n])?;
        }
        self.insert_mmap_frame(ino, page_offset, frame.clone(), writable);
        Ok(frame)
    }

    fn try_cached_mmap_frames(
        &mut self,
        ino: u32,
        start_page: u64,
        writable: bool,
        out: &mut [Option<FrameRef>],
    ) -> usize {
        let mut count = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let pg = start_page + i as u64;
            let key = (ino, pg);
            if let Some((tick, frame)) = self.mmap_cache.get_mut(&key) {
                r20_core::perf::PERF
                    .ext4_mmap_hits
                    .fetch_add(1, Ordering::Relaxed);
                let old = *tick;
                let frame_clone = frame.clone();
                let now = self.cache_clock.wrapping_add(1);
                self.cache_clock = now;
                *tick = now;
                self.mmap_lru.remove(&(old, ino, pg));
                self.mmap_lru.insert((now, ino, pg));
                if writable {
                    self.mmap_writable.insert(key);
                }
                *slot = Some(frame_clone);
                count += 1;
            } else {
                break;
            }
        }
        count
    }

    fn invalidate_mmap_cache_for_inode(&mut self, ino: u32) {
        let keys: Vec<(u32, u64)> = self
            .mmap_cache
            .range((ino, 0)..=(ino, u64::MAX))
            .map(|(&k, _)| k)
            .collect();
        for k in keys {
            if let Some((tick, _)) = self.mmap_cache.remove(&k) {
                self.mmap_lru.remove(&(tick, k.0, k.1));
            }
            self.mmap_writable.remove(&k);
        }
    }

    fn invalidate_mmap_cache_from(&mut self, ino: u32, from_page: u64) {
        let keys: Vec<(u32, u64)> = self
            .mmap_cache
            .range((ino, from_page)..=(ino, u64::MAX))
            .map(|(&k, _)| k)
            .collect();
        for k in keys {
            if let Some((tick, _)) = self.mmap_cache.remove(&k) {
                self.mmap_lru.remove(&(tick, k.0, k.1));
            }
            self.mmap_writable.remove(&k);
        }
    }

    /// Build the initial block bitmap for a block group whose `EXT4_BG_BLOCK_UNINIT` flag is set,
    /// marking group backup SB/GDT/reserved-GDT, all groups' bitmaps & inode tables falling inside
    /// group `g` (including `flex_bg`), and tail-padding bits beyond `group_blocks` as `1`.
    fn init_uninit_block_bitmap(&self, g: usize) -> Vec<u8> {
        let bs = self.sb.block_size;
        let mut bm = vec![0u8; bs];
        let bpg = self.sb.blocks_per_group as u64;
        let group_start = self.sb.first_data_block as u64 + (g as u64) * bpg;
        let group_blocks = self
            .sb
            .blocks_count
            .saturating_sub(group_start)
            .min(bpg) as usize;
        let group_end = group_start + group_blocks as u64;
        let ngroups = self.groups.len();

        let mark_blk = |bm: &mut [u8], blk: u64| {
            if blk >= group_start && blk < group_end {
                let bit = (blk - group_start) as usize;
                bm[bit / 8] |= 1u8 << (bit % 8);
            }
        };

        // 1. Primary/backup superblock, GDT, and reserved GDT blocks in this group.
        if self.sb.bg_has_super(g as u32) {
            let gdt_blocks = ((ngroups * self.sb.desc_size) + bs - 1) / bs;
            let res_gdt_blocks = if (self.sb.feature_compat & COMPAT_RESIZE_INODE) != 0 {
                self.sb.reserved_gdt_blocks as usize
            } else {
                0
            };
            let sb_gdt_total = 1 + gdt_blocks + res_gdt_blocks;
            for i in 0..sb_gdt_total {
                mark_blk(&mut bm, group_start + i as u64);
            }
        }

        // 2. Block bitmap, inode bitmap, and inode table blocks of ALL groups whose metadata
        //    resides in this group (handles both standard layout and `flex_bg`).
        let itable_blocks =
            (((self.sb.inodes_per_group as usize) * self.sb.inode_size) + bs - 1) / bs;
        for gd in &self.groups {
            mark_blk(&mut bm, gd.block_bitmap);
            mark_blk(&mut bm, gd.inode_bitmap);
            let it_start = gd.inode_table;
            let it_end = it_start.saturating_add(itable_blocks as u64);
            if it_end > group_start && it_start < group_end {
                let lo = it_start.max(group_start);
                let hi = it_end.min(group_end);
                for blk in lo..hi {
                    let bit = (blk - group_start) as usize;
                    bm[bit / 8] |= 1u8 << (bit % 8);
                }
            }
        }

        // 3. Mark tail-padding bits beyond `group_blocks` (up to bitmap block end) as used (`1`).
        for bit in group_blocks..(bs * 8) {
            bm[bit / 8] |= 1u8 << (bit % 8);
        }

        bm
    }

    /// Read filesystem block `blk` as a shared zero-clone buffer, checking dirty metadata,
    /// dirty data, then LRU clean cache.
    pub fn read_block_shared(&mut self, blk: u64) -> SysResult<Arc<Vec<u8>>> {
        if blk >= self.sb.blocks_count {
            return Err(Errno::EIO);
        }
        if let Some(b) = self.meta_dirty.get(&blk) {
            return Ok(Arc::new(b.clone()));
        }
        if let Some(b) = self.data_dirty.get(&blk) {
            return Ok(Arc::new(b.clone()));
        }
        if let Some(b) = self.clean_cache_get_shared(blk) {
            r20_core::perf::PERF
                .ext4_blk_hits
                .fetch_add(1, Ordering::Relaxed);
            return Ok(b);
        }
        r20_core::perf::PERF
            .ext4_blk_misses
            .fetch_add(1, Ordering::Relaxed);
        let bs = self.sb.block_size;
        let byte_off = blk.checked_mul(bs as u64).ok_or(Errno::EIO)?;
        let data = Arc::new(Self::raw_read_bytes(self.dev.as_ref(), byte_off, bs)?);
        self.clean_cache_insert_shared(blk, Arc::clone(&data));
        Ok(data)
    }

    /// Read filesystem block `blk` as an owned mutable `Vec<u8>` (for write-modify paths).
    pub fn read_block(&mut self, blk: u64) -> SysResult<Vec<u8>> {
        if blk >= self.sb.blocks_count {
            return Err(Errno::EIO);
        }
        if let Some(b) = self.meta_dirty.get(&blk) {
            return Ok(b.clone());
        }
        if let Some(b) = self.data_dirty.get(&blk) {
            return Ok(b.clone());
        }
        let shared = self.read_block_shared(blk)?;
        Ok((*shared).clone())
    }

    /// Stage a file data block write (flushed BEFORE metadata during ordered flush).
    pub fn write_data_block(&mut self, blk: u64, data: Vec<u8>) {
        self.clean_cache_remove(blk);
        self.meta_dirty.remove(&blk);
        self.data_dirty.insert(blk, data);
    }

    /// Stage a metadata block write (flushed AFTER data blocks during ordered flush).
    pub fn write_meta_block(&mut self, blk: u64, data: Vec<u8>) {
        self.clean_cache_remove(blk);
        self.data_dirty.remove(&blk);
        self.meta_dirty.insert(blk, data);
    }

    /// Read and parse inode `ino` (1-based), hitting the coherent in-memory inode cache first.
    pub fn read_inode(&mut self, ino: u32) -> SysResult<Ext4DiskInode> {
        r20_core::perf::PERF
            .ext4_inode_reads
            .fetch_add(1, Ordering::Relaxed);
        if ino == 0 || ino > self.sb.inodes_count {
            return Err(Errno::ENOENT);
        }
        if let Some(cached) = self.inode_cache.get(&ino) {
            return Ok(cached.clone());
        }
        let group = ((ino - 1) / self.sb.inodes_per_group) as usize;
        let local = ((ino - 1) % self.sb.inodes_per_group) as usize;
        if group >= self.groups.len() {
            return Err(Errno::ENOENT);
        }
        let table_blk = self.groups[group].inode_table;
        let byte_off = local * self.sb.inode_size;
        let blk_num = table_blk + (byte_off / self.sb.block_size) as u64;
        let in_blk_off = byte_off % self.sb.block_size;
        let blk = self.read_block_shared(blk_num)?;
        if in_blk_off + self.sb.inode_size > blk.len() {
            return Err(Errno::EIO);
        }
        let parsed =
            Ext4DiskInode::parse(ino, &blk[in_blk_off..in_blk_off + self.sb.inode_size], &self.sb)?;
        if self.inode_cache.len() >= MAX_INODE_CACHE_ENTRIES {
            self.inode_cache.clear();
        }
        self.inode_cache.insert(ino, parsed.clone());
        Ok(parsed)
    }

    /// Serialize `inode` (updating CRC32C), update `inode_cache`, and stage its inode table block.
    pub fn write_inode(&mut self, inode: &mut Ext4DiskInode) -> SysResult<()> {
        let ino = inode.ino;
        if ino == 0 || ino > self.sb.inodes_count {
            return Err(Errno::EINVAL);
        }
        let group = ((ino - 1) / self.sb.inodes_per_group) as usize;
        let local = ((ino - 1) % self.sb.inodes_per_group) as usize;
        if group >= self.groups.len() {
            return Err(Errno::EINVAL);
        }
        let table_blk = self.groups[group].inode_table;
        let byte_off = local * self.sb.inode_size;
        let blk_num = table_blk + (byte_off / self.sb.block_size) as u64;
        let in_blk_off = byte_off % self.sb.block_size;
        let mut blk = self.read_block(blk_num)?;
        let raw_bytes = inode.serialize(&self.sb);
        blk[in_blk_off..in_blk_off + raw_bytes.len()].copy_from_slice(raw_bytes);
        self.write_meta_block(blk_num, blk);
        if self.inode_cache.len() >= MAX_INODE_CACHE_ENTRIES && !self.inode_cache.contains_key(&ino)
        {
            self.inode_cache.clear();
        }
        self.inode_cache.insert(ino, inode.clone());
        Ok(())
    }

    /// Allocate one free data/metadata block, updating bitmaps, counts, and CRC32C checksums.
    pub fn alloc_block(&mut self, pref_group: u32) -> SysResult<u64> {
        if self.sb.free_blocks_count == 0 {
            return Err(Errno::ENOSPC);
        }
        let ngroups = self.groups.len();
        let bpg = self.sb.blocks_per_group as u64;
        let bm_bytes = ((self.sb.blocks_per_group as usize) / 8).min(self.sb.block_size);

        for offset in 0..ngroups {
            let g = ((pref_group as usize) + offset) % ngroups;
            if self.groups[g].free_blocks_count == 0 {
                continue;
            }
            let bm_blk = self.groups[g].block_bitmap;
            let mut bm = if (self.groups[g].flags & EXT4_BG_BLOCK_UNINIT) != 0 {
                let init_bm = self.init_uninit_block_bitmap(g);
                self.groups[g].flags &= !EXT4_BG_BLOCK_UNINIT;
                init_bm
            } else {
                self.read_block(bm_blk)?
            };

            let group_start = self.sb.first_data_block as u64 + (g as u64) * bpg;
            let group_blocks = self
                .sb
                .blocks_count
                .saturating_sub(group_start)
                .min(bpg) as usize;

            for bit in 0..group_blocks {
                let byte_i = bit / 8;
                let mask = 1u8 << (bit % 8);
                if (bm[byte_i] & mask) == 0 {
                    bm[byte_i] |= mask;
                    if self.sb.has_metadata_csum() {
                        self.groups[g].block_bitmap_csum =
                            bitmap_checksum(self.sb.csum_seed, &bm[..bm_bytes]);
                    }
                    self.groups[g].free_blocks_count =
                        self.groups[g].free_blocks_count.saturating_sub(1);
                    self.sb.free_blocks_count = self.sb.free_blocks_count.saturating_sub(1);
                    self.dirty_groups[g] = true;
                    self.sb_dirty = true;
                    self.write_meta_block(bm_blk, bm);
                    return Ok(group_start + bit as u64);
                }
            }
        }
        Err(Errno::ENOSPC)
    }

    /// Free physical block `blk`, updating bitmaps, counts, and CRC32C checksums.
    pub fn free_block(&mut self, blk: u64) -> SysResult<()> {
        if blk < self.sb.first_data_block as u64 || blk >= self.sb.blocks_count {
            return Err(Errno::EINVAL);
        }
        let rel = blk - self.sb.first_data_block as u64;
        let g = (rel / self.sb.blocks_per_group as u64) as usize;
        let bit = (rel % self.sb.blocks_per_group as u64) as usize;
        if g >= self.groups.len() {
            return Err(Errno::EINVAL);
        }
        let bm_blk = self.groups[g].block_bitmap;
        let mut bm = self.read_block(bm_blk)?;
        let byte_i = bit / 8;
        let mask = 1u8 << (bit % 8);
        if (bm[byte_i] & mask) == 0 {
            return Ok(());
        }
        bm[byte_i] &= !mask;
        let bm_bytes = ((self.sb.blocks_per_group as usize) / 8).min(self.sb.block_size);
        if self.sb.has_metadata_csum() {
            self.groups[g].block_bitmap_csum = bitmap_checksum(self.sb.csum_seed, &bm[..bm_bytes]);
        }
        self.groups[g].free_blocks_count = self.groups[g].free_blocks_count.saturating_add(1);
        self.sb.free_blocks_count = self.sb.free_blocks_count.saturating_add(1);
        self.dirty_groups[g] = true;
        self.sb_dirty = true;
        self.write_meta_block(bm_blk, bm);
        Ok(())
    }

    /// Allocate one free inode number (1-based), maintaining `itable_unused`, bitmap checksums,
    /// and group/superblock free inode counters.
    pub fn alloc_inode(&mut self, pref_group: u32, is_dir: bool) -> SysResult<u32> {
        if self.sb.free_inodes_count == 0 {
            return Err(Errno::ENOSPC);
        }
        let ngroups = self.groups.len();
        let ipg = self.sb.inodes_per_group as usize;
        let bm_bytes = (ipg / 8).min(self.sb.block_size);

        for offset in 0..ngroups {
            let g = ((pref_group as usize) + offset) % ngroups;
            if self.groups[g].free_inodes_count == 0 {
                continue;
            }
            let bm_blk = self.groups[g].inode_bitmap;
            let mut bm = if (self.groups[g].flags & EXT4_BG_INODE_UNINIT) != 0 {
                self.groups[g].flags &= !EXT4_BG_INODE_UNINIT;
                self.groups[g].itable_unused = self.sb.inodes_per_group;
                // In ext4, `BLOCK_UNINIT` cannot remain set once `INODE_UNINIT` is cleared
                // (`e2fsck` rejects a group with initialized inode bitmap + uninit block bitmap).
                if (self.groups[g].flags & EXT4_BG_BLOCK_UNINIT) != 0 {
                    let bbm = self.init_uninit_block_bitmap(g);
                    let bbm_bytes =
                        ((self.sb.blocks_per_group as usize) / 8).min(self.sb.block_size);
                    if self.sb.has_metadata_csum() {
                        self.groups[g].block_bitmap_csum =
                            bitmap_checksum(self.sb.csum_seed, &bbm[..bbm_bytes]);
                    }
                    self.groups[g].flags &= !EXT4_BG_BLOCK_UNINIT;
                    let bbm_blk = self.groups[g].block_bitmap;
                    self.write_meta_block(bbm_blk, bbm);
                }
                let mut init_ibm = vec![0u8; self.sb.block_size];
                for bit in ipg..(self.sb.block_size * 8) {
                    init_ibm[bit / 8] |= 1u8 << (bit % 8);
                }
                init_ibm
            } else {
                self.read_block(bm_blk)?
            };

            let start_bit = if g == 0 {
                (self.sb.first_ino as usize).saturating_sub(1)
            } else {
                0
            };

            for bit in start_bit..ipg {
                let byte_i = bit / 8;
                let mask = 1u8 << (bit % 8);
                if (bm[byte_i] & mask) == 0 {
                    bm[byte_i] |= mask;
                    if self.sb.has_metadata_csum() {
                        self.groups[g].inode_bitmap_csum =
                            bitmap_checksum(self.sb.csum_seed, &bm[..bm_bytes]);
                    }

                    // Keep `bg_itable_unused` consistent with highest allocated inode in group.
                    let old_used_end = self
                        .sb
                        .inodes_per_group
                        .saturating_sub(self.groups[g].itable_unused);
                    let needed_end = (bit as u32) + 1;
                    if needed_end > old_used_end {
                        // Zero any newly exposed inode slots if inode table wasn't pre-zeroed.
                        if (self.groups[g].flags & EXT4_BG_INODE_ZEROED) == 0 {
                            let table_blk = self.groups[g].inode_table;
                            for slot in old_used_end..needed_end {
                                let byte_off = (slot as usize) * self.sb.inode_size;
                                let blk_num = table_blk + (byte_off / self.sb.block_size) as u64;
                                let in_off = byte_off % self.sb.block_size;
                                let mut iblk = self.read_block(blk_num)?;
                                iblk[in_off..in_off + self.sb.inode_size].fill(0);
                                self.write_meta_block(blk_num, iblk);
                            }
                        }
                        self.groups[g].itable_unused =
                            self.sb.inodes_per_group.saturating_sub(needed_end);
                    }

                    self.groups[g].free_inodes_count =
                        self.groups[g].free_inodes_count.saturating_sub(1);
                    if is_dir {
                        self.groups[g].used_dirs_count =
                            self.groups[g].used_dirs_count.saturating_add(1);
                    }
                    self.sb.free_inodes_count = self.sb.free_inodes_count.saturating_sub(1);
                    self.dirty_groups[g] = true;
                    self.sb_dirty = true;
                    self.write_meta_block(bm_blk, bm);

                    let ino = (g as u32) * self.sb.inodes_per_group + (bit as u32) + 1;
                    self.inode_cache.remove(&ino);
                    return Ok(ino);
                }
            }
        }
        Err(Errno::ENOSPC)
    }

    /// Free inode `ino` (1-based), updating bitmaps, counts, and CRC32C checksums.
    pub fn free_inode(&mut self, ino: u32, is_dir: bool) -> SysResult<()> {
        if ino == 0 || ino > self.sb.inodes_count {
            return Err(Errno::EINVAL);
        }
        let g = ((ino - 1) / self.sb.inodes_per_group) as usize;
        let bit = ((ino - 1) % self.sb.inodes_per_group) as usize;
        if g >= self.groups.len() {
            return Err(Errno::EINVAL);
        }
        let bm_blk = self.groups[g].inode_bitmap;
        let mut bm = self.read_block(bm_blk)?;
        let byte_i = bit / 8;
        let mask = 1u8 << (bit % 8);
        if (bm[byte_i] & mask) == 0 {
            return Ok(());
        }
        bm[byte_i] &= !mask;
        let bm_bytes = ((self.sb.inodes_per_group as usize) / 8).min(self.sb.block_size);
        if self.sb.has_metadata_csum() {
            self.groups[g].inode_bitmap_csum = bitmap_checksum(self.sb.csum_seed, &bm[..bm_bytes]);
        }
        self.groups[g].free_inodes_count = self.groups[g].free_inodes_count.saturating_add(1);
        if is_dir {
            self.groups[g].used_dirs_count = self.groups[g].used_dirs_count.saturating_sub(1);
        }
        self.sb.free_inodes_count = self.sb.free_inodes_count.saturating_add(1);
        self.dirty_groups[g] = true;
        self.sb_dirty = true;
        self.write_meta_block(bm_blk, bm);
        self.inode_cache.remove(&ino);
        Ok(())
    }

    /// Flush dirty buffers automatically only when buffered dirty blocks exceed the watermark,
    /// turning thousands of tiny per-syscall write barriers into coalesced delayed writeback
    /// (explicit `fsync`/`sync`/`umount`/`reboot`/`O_SYNC` still flush immediately).
    #[inline]
    pub fn maybe_flush_dirty(&mut self) -> SysResult<()> {
        if self.data_dirty.len() + self.meta_dirty.len() >= DIRTY_FLUSH_THRESHOLD_BLOCKS {
            self.flush_ordered()?;
        }
        Ok(())
    }

    /// Coalesce physically contiguous dirty blocks (already sorted by block number in `BTreeMap`)
    /// into multi-block `VirtIO-Blk` writes up to `MAX_IO_RUN_BLOCKS` (256 KiB) per request.
    fn flush_dirty_blocks_coalesced(&mut self, pending: BTreeMap<u64, Vec<u8>>) -> SysResult<()> {
        let bs = self.sb.block_size;
        let mut run_start: u64 = 0;
        let mut run_blocks: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut coalesced = Vec::new();

        let flush_run = |dev: &dyn BlockDevice,
                         start: u64,
                         blocks: &mut Vec<(u64, Vec<u8>)>,
                         buf: &mut Vec<u8>,
                         core_clean: &mut Ext4Core|
         -> SysResult<()> {
            if blocks.is_empty() {
                return Ok(());
            }
            if blocks.len() == 1 {
                Self::raw_write_blocks(dev, start, bs, &blocks[0].1)?;
            } else {
                buf.clear();
                buf.reserve(blocks.len() * bs);
                for (_, data) in blocks.iter() {
                    buf.extend_from_slice(data);
                }
                Self::raw_write_blocks(dev, start, bs, buf)?;
            }
            for (b, data) in blocks.drain(..) {
                core_clean.clean_cache_insert(b, data);
            }
            Ok(())
        };

        let dev = Arc::clone(&self.dev);
        for (blk, data) in pending {
            if !run_blocks.is_empty()
                && (blk != run_start + run_blocks.len() as u64
                    || run_blocks.len() >= MAX_IO_RUN_BLOCKS)
            {
                flush_run(dev.as_ref(), run_start, &mut run_blocks, &mut coalesced, self)?;
            }
            if run_blocks.is_empty() {
                run_start = blk;
            }
            run_blocks.push((blk, data));
        }
        flush_run(dev.as_ref(), run_start, &mut run_blocks, &mut coalesced, self)?;
        Ok(())
    }

    /// Ordered metadata flush (`data=ordered`):
    /// 1. Write all dirty data blocks (coalesced) -> device barrier (`dev.flush()`)
    /// 2. Serialize dirty group descriptors & superblock (recomputing CRC32C)
    /// 3. Write all dirty metadata blocks (coalesced) -> device barrier (`dev.flush()`)
    pub fn flush_ordered(&mut self) -> SysResult<()> {
        let bs = self.sb.block_size;

        // Phase 1: Flush dirty file data blocks first (coalesced multi-block writes).
        if !self.data_dirty.is_empty() {
            let pending_data = core::mem::take(&mut self.data_dirty);
            self.flush_dirty_blocks_coalesced(pending_data)?;
            // Write barrier before metadata points to the new data blocks.
            self.dev.flush()?;
        }

        // Phase 2: Materialize dirty group descriptors into GDT metadata blocks.
        let gdt_start = self.sb.gdt_start_block();
        let desc_sz = self.sb.desc_size;
        let ngroups = self.groups.len();
        for g in 0..ngroups {
            if !self.dirty_groups[g] {
                continue;
            }
            let byte_off = g * desc_sz;
            let gdt_blk = gdt_start + (byte_off / bs) as u64;
            let in_off = byte_off % bs;
            let mut blk = self.read_block(gdt_blk)?;
            let mut gd = self.groups[g].clone();
            gd.serialize(&mut blk[in_off..in_off + desc_sz], g as u32, &self.sb);
            self.groups[g] = gd;
            self.write_meta_block(gdt_blk, blk);
            self.dirty_groups[g] = false;
        }

        // Materialize dirty superblock (with updated CRC32C).
        if self.sb_dirty {
            let sb_bytes = self.sb.serialize();
            if bs == 1024 {
                self.write_meta_block(1, sb_bytes.to_vec());
            } else {
                let mut blk0 = self.read_block(0)?;
                blk0[1024..2048].copy_from_slice(&sb_bytes);
                self.write_meta_block(0, blk0);
            }
            self.sb_dirty = false;
        }

        // Phase 3: Flush all metadata blocks (coalesced), followed by final device barrier.
        if !self.meta_dirty.is_empty() {
            let pending_meta = core::mem::take(&mut self.meta_dirty);
            self.flush_dirty_blocks_coalesced(pending_meta)?;
            self.dev.flush()?;
        }
        Ok(())
    }

    fn read_file_bytes(&mut self, ino: u32, offset: u64, dst: &mut [u8]) -> SysResult<usize> {
        let t0 = r20_core::perf::ticks_now();
        r20_core::perf::PERF
            .ext4_read_calls
            .fetch_add(1, Ordering::Relaxed);
        let res = self.read_file_bytes_inner(ino, offset, dst);
        r20_core::perf::PERF
            .ext4_read_ticks
            .fetch_add(r20_core::perf::ticks_now().wrapping_sub(t0), Ordering::Relaxed);
        res
    }

    fn read_file_bytes_inner(&mut self, ino: u32, offset: u64, dst: &mut [u8]) -> SysResult<usize> {
        let inode = self.read_inode(ino)?;
        if inode.is_dir() {
            return Err(Errno::EISDIR);
        }
        if offset >= inode.size || dst.is_empty() {
            return Ok(0);
        }
        let bs = self.sb.block_size;
        let bs_u64 = bs as u64;
        let avail = (inode.size - offset).min(dst.len() as u64) as usize;
        let mut done = 0usize;

        while done < avail {
            let cur = offset + done as u64;
            let lb = (cur / bs_u64) as u32;
            let blk_off = (cur % bs_u64) as usize;
            let remain = avail - done;
            let blocks_needed = ((remain + blk_off + bs - 1) / bs).min(MAX_IO_RUN_BLOCKS) as u32;

            match lookup_extent_run(self, &inode, lb, blocks_needed)? {
                Some((phys_start, run_len, false)) => {
                    let run_len = run_len as usize;
                    let mut idx = 0usize;
                    while idx < run_len && done < avail {
                        let phys = phys_start + idx as u64;
                        let in_off = if idx == 0 { blk_off } else { 0 };
                        let cached: Option<Arc<Vec<u8>>> =
                            if let Some(b) = self.meta_dirty.get(&phys) {
                                Some(Arc::new(b.clone()))
                            } else if let Some(b) = self.data_dirty.get(&phys) {
                                Some(Arc::new(b.clone()))
                            } else {
                                self.clean_cache_get_shared(phys)
                            };

                        if let Some(blk) = cached {
                            r20_core::perf::PERF
                                .ext4_blk_hits
                                .fetch_add(1, Ordering::Relaxed);
                            let chunk = (avail - done).min(bs - in_off);
                            dst[done..done + chunk].copy_from_slice(&blk[in_off..in_off + chunk]);
                            done += chunk;
                            idx += 1;
                        } else {
                            // Batch all consecutive uncached blocks in this extent into ONE I/O!
                            let max_by_bytes = (MAX_IO_RUN_BLOCKS * PAGE_SIZE / bs).max(1);
                            let mut miss_len = 1usize;
                            while idx + miss_len < run_len && miss_len < max_by_bytes {
                                let next_phys = phys_start + (idx + miss_len) as u64;
                                if self.meta_dirty.contains_key(&next_phys)
                                    || self.data_dirty.contains_key(&next_phys)
                                    || self.clean_cache.contains_key(&next_phys)
                                {
                                    break;
                                }
                                miss_len += 1;
                            }
                            let disk_off = phys.checked_mul(bs_u64).ok_or(Errno::EIO)?;
                            let raw = Self::raw_read_bytes(
                                self.dev.as_ref(),
                                disk_off,
                                miss_len * bs,
                            )?;
                            r20_core::perf::PERF
                                .ext4_blk_misses
                                .fetch_add(miss_len as u64, Ordering::Relaxed);

                            let copy_total = (avail - done).min(miss_len * bs - in_off);
                            dst[done..done + copy_total]
                                .copy_from_slice(&raw[in_off..in_off + copy_total]);
                            done += copy_total;

                            for k in 0..miss_len {
                                let off_k = k * bs;
                                self.clean_cache_insert(
                                    phys + k as u64,
                                    raw[off_k..off_k + bs].to_vec(),
                                );
                            }
                            idx += miss_len;
                        }
                    }
                }
                Some((_, run_len, true)) => {
                    let zero_bytes = (avail - done).min((run_len as usize) * bs - blk_off);
                    dst[done..done + zero_bytes].fill(0);
                    done += zero_bytes;
                }
                None => {
                    let chunk = (avail - done).min(bs - blk_off);
                    dst[done..done + chunk].fill(0);
                    done += chunk;
                }
            }
        }
        Ok(done)
    }

    fn write_file_bytes(&mut self, ino: u32, offset: u64, src: &[u8]) -> SysResult<usize> {
        self.write_file_bytes_inner(ino, offset, src, true)
    }

    fn write_file_bytes_inner(
        &mut self,
        ino: u32,
        offset: u64,
        src: &[u8],
        update_mmap: bool,
    ) -> SysResult<usize> {
        if src.is_empty() {
            return Ok(0);
        }
        let mut inode = self.read_inode(ino)?;
        if inode.is_dir() {
            return Err(Errno::EISDIR);
        }
        if !inode.uses_extents() {
            return Err(Errno::EOPNOTSUPP);
        }
        let end = offset.checked_add(src.len() as u64).ok_or(Errno::EFBIG)?;
        let bs = self.sb.block_size as u64;
        let pref_group = (ino - 1) / self.sb.inodes_per_group;
        let mut done = 0usize;

        while done < src.len() {
            let cur = offset + done as u64;
            let lb = (cur / bs) as u32;
            let blk_off = (cur % bs) as usize;
            let chunk = (src.len() - done).min(self.sb.block_size - blk_off);

            let (phys, mut blk) = match lookup_block(self, &inode, lb)? {
                Some((p, false)) => {
                    let b = if blk_off == 0 && chunk == self.sb.block_size {
                        vec![0u8; self.sb.block_size]
                    } else {
                        self.read_block(p)?
                    };
                    (p, b)
                }
                Some((p, true)) => {
                    mark_extent_block_initialized(self, &mut inode, lb)?;
                    (p, vec![0u8; self.sb.block_size])
                }
                None => {
                    let p = self.alloc_block(pref_group)?;
                    insert_extent_block(self, &mut inode, lb, p)?;
                    (p, vec![0u8; self.sb.block_size])
                }
            };

            blk[blk_off..blk_off + chunk].copy_from_slice(&src[done..done + chunk]);
            self.write_data_block(phys, blk);
            done += chunk;
        }

        if end > inode.size {
            inode.size = end;
        }
        self.write_inode(&mut inode)?;

        // Keep shared mmap page cache coherent with explicit `write()`/`pwrite()`.
        if update_mmap && !self.mmap_cache.is_empty() {
            let start_page = offset / PAGE_SIZE as u64;
            let end_page = (end - 1) / PAGE_SIZE as u64;
            for p in start_page..=end_page {
                if let Some((_, frame)) = self.mmap_cache.get(&(ino, p)) {
                    let page_start = p * PAGE_SIZE as u64;
                    let copy_start = offset.max(page_start);
                    let copy_end = end.min(page_start + PAGE_SIZE as u64);
                    let frame_off = (copy_start - page_start) as usize;
                    let src_off = (copy_start - offset) as usize;
                    let len = (copy_end - copy_start) as usize;
                    let _ = write_frame_bytes(frame, frame_off, &src[src_off..src_off + len]);
                }
            }
        }
        Ok(done)
    }

    fn truncate_inode(&mut self, ino: u32, new_len: u64) -> SysResult<()> {
        let mut inode = self.read_inode(ino)?;
        if inode.is_dir() {
            return Err(Errno::EISDIR);
        }
        let bs = self.sb.block_size as u64;
        if new_len < inode.size {
            let keep_blocks = ((new_len + bs - 1) / bs) as u32;
            truncate_extents(self, &mut inode, keep_blocks)?;
            let tail_off = (new_len % bs) as usize;
            if tail_off != 0 {
                let last_lb = (new_len / bs) as u32;
                if let Some((phys, false)) = lookup_block(self, &inode, last_lb)? {
                    let mut blk = self.read_block(phys)?;
                    blk[tail_off..].fill(0);
                    self.write_data_block(phys, blk);
                }
            }
            let first_drop_page = (new_len + PAGE_SIZE as u64 - 1) / PAGE_SIZE as u64;
            self.invalidate_mmap_cache_from(ino, first_drop_page);
            let page_tail = (new_len % PAGE_SIZE as u64) as usize;
            if page_tail != 0 {
                let last_page = new_len / PAGE_SIZE as u64;
                if let Some((_, frame)) = self.mmap_cache.get(&(ino, last_page)) {
                    let _ = zero_frame_bytes(frame, page_tail, PAGE_SIZE - page_tail);
                }
            }
        }
        inode.size = new_len;
        self.write_inode(&mut inode)?;
        Ok(())
    }

    fn destroy_inode_if_unlinked(&mut self, mut inode: Ext4DiskInode) -> SysResult<()> {
        // Defer inode/block destruction while any open `Ext4File` handle still references it.
        let open_cnt = self.open_counts.get(&inode.ino).copied().unwrap_or(0);
        if inode.links_count > 0 || open_cnt > 0 {
            self.write_inode(&mut inode)?;
            return Ok(());
        }
        self.invalidate_mmap_cache_for_inode(inode.ino);
        let is_dir = inode.is_dir();
        if inode.uses_extents() {
            truncate_extents(self, &mut inode, 0)?;
        }
        inode.mode = 0;
        inode.size = 0;
        inode.blocks_512 = 0;
        inode.dtime = 0;
        inode.flags = 0;
        inode.block.fill(0);
        self.write_inode(&mut inode)?;
        self.free_inode(inode.ino, is_dir)?;
        Ok(())
    }
}

/// Mounted pure-Rust ext4 filesystem instance.
pub struct Ext4Fs {
    dev_id: u64,
    core: SpinLock<Ext4Core>,
}

impl Ext4Fs {
    /// Mount an ext4 filesystem from `dev`, verifying superblock magic, features, and CRC32C
    /// checksums on the superblock and all block group descriptors.
    pub fn mount(dev: Arc<dyn BlockDevice>) -> SysResult<Arc<Self>> {
        let sb_vec = Ext4Core::raw_read_bytes(dev.as_ref(), 1024, 1024)?;
        let mut sb_raw = [0u8; 1024];
        sb_raw.copy_from_slice(&sb_vec);
        let sb = Ext4Superblock::parse(&sb_raw)?;

        let ngroups = sb.group_count() as usize;
        let gdt_bytes = ngroups * sb.desc_size;
        let gdt_byte_off = sb.gdt_start_block() * sb.block_size as u64;
        let gdt_raw = Ext4Core::raw_read_bytes(dev.as_ref(), gdt_byte_off, gdt_bytes)?;

        let mut groups = Vec::with_capacity(ngroups);
        for g in 0..ngroups {
            let off = g * sb.desc_size;
            let gd = Ext4GroupDesc::parse(&gdt_raw[off..off + sb.desc_size], g as u32, &sb)?;
            groups.push(gd);
        }

        // Size block & mmap page caches dynamically based on available physical RAM so desktop
        // workloads (3 GiB RAM) keep `libxul.so` + Mesa + GTK + metadata 100% resident in RAM,
        // while small 256 MiB smoke/unit tests stay compact.
        let total_frames = KernelServices::frame_alloc()
            .map(|fa| fa.stats().total_4k)
            .unwrap_or(0);
        let (max_clean_blocks, max_mmap_pages) = if total_frames >= 524_288 {
            // >= 2 GiB RAM: 192 MiB block cache + 384 MiB mmap page cache
            (49_152, 98_304)
        } else if total_frames >= 262_144 {
            // >= 1 GiB RAM: 96 MiB block cache + 256 MiB mmap page cache
            (24_576, 65_536)
        } else if total_frames >= 65_536 {
            // >= 256 MiB RAM: 32 MiB block cache + 32 MiB mmap page cache
            (8_192, 8_192)
        } else {
            (DEFAULT_CLEAN_CACHE_BLOCKS, DEFAULT_MMAP_CACHE_PAGES)
        };

        let dev_id = NEXT_EXT4_DEV.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Self {
            dev_id,
            core: SpinLock::with_rank(
                Ext4Core {
                    dev,
                    sb,
                    groups,
                    data_dirty: BTreeMap::new(),
                    meta_dirty: BTreeMap::new(),
                    clean_cache: BTreeMap::new(),
                    clean_lru: BTreeSet::new(),
                    max_clean_blocks,
                    cache_clock: 0,
                    mmap_cache: BTreeMap::new(),
                    mmap_lru: BTreeSet::new(),
                    mmap_writable: BTreeSet::new(),
                    max_mmap_pages,
                    inode_cache: BTreeMap::new(),
                    open_counts: BTreeMap::new(),
                    sb_dirty: false,
                    dirty_groups: vec![false; ngroups],
                },
                LockRank::Inode,
            ),
        }))
    }

    /// Return the root directory inode (`ino = 2`).
    pub fn root(self: &Arc<Self>) -> Arc<dyn InodeOps> {
        Arc::new(Ext4Inode {
            fs: Arc::clone(self),
            ino: EXT4_ROOT_INO,
        })
    }

    /// Perform an ordered flush of all pending writable mmap pages, data blocks, and metadata
    /// writes to the underlying device.
    pub fn sync(&self) -> SysResult<()> {
        let mut core = self.core.lock();
        core.flush_mmap_writable()?;
        core.flush_ordered()?;
        core.dev.flush()
    }

    /// Return real ext4 filesystem statistics (`statfs`).
    pub fn statfs_info(&self) -> KStatFs {
        let core = self.core.lock();
        let bs = core.sb.block_size as u64;
        let total = core.sb.blocks_count;
        let free = core.sb.free_blocks_count;
        let avail = free.saturating_sub(core.sb.r_blocks_count);
        KStatFs {
            f_type: EXT4_SUPER_MAGIC,
            f_bsize: bs,
            f_blocks: total,
            f_bfree: free,
            f_bavail: avail,
            f_files: core.sb.inodes_count as u64,
            f_ffree: core.sb.free_inodes_count as u64,
            f_namelen: 255,
            f_frsize: bs,
            f_flags: 0,
        }
    }

    /// Return a snapshot of the parsed superblock.
    pub fn superblock(&self) -> Ext4Superblock {
        self.core.lock().sb.clone()
    }

    /// Verify checksums on superblock, all group descriptors, and block/inode bitmaps.
    pub fn verify_metadata_checksums(&self) -> SysResult<()> {
        let mut core = self.core.lock();
        core.flush_ordered()?;
        if !core.sb.has_metadata_csum() {
            return Ok(());
        }
        // Re-read raw superblock and verify.
        let sb_vec = Ext4Core::raw_read_bytes(core.dev.as_ref(), 1024, 1024)?;
        let mut sb_raw = [0u8; 1024];
        sb_raw.copy_from_slice(&sb_vec);
        let sb = Ext4Superblock::parse(&sb_raw)?;

        let ngroups = sb.group_count() as usize;
        let gdt_raw = Ext4Core::raw_read_bytes(
            core.dev.as_ref(),
            sb.gdt_start_block() * sb.block_size as u64,
            ngroups * sb.desc_size,
        )?;
        let blk_bm_len = ((sb.blocks_per_group as usize) / 8).min(sb.block_size);
        let ino_bm_len = ((sb.inodes_per_group as usize) / 8).min(sb.block_size);

        for g in 0..ngroups {
            let off = g * sb.desc_size;
            let gd = Ext4GroupDesc::parse(&gdt_raw[off..off + sb.desc_size], g as u32, &sb)?;
            if (gd.flags & EXT4_BG_BLOCK_UNINIT) == 0 {
                let bbm = core.read_block(gd.block_bitmap)?;
                let calc = bitmap_checksum(sb.csum_seed, &bbm[..blk_bm_len]);
                let mask = if sb.is_64bit() && sb.desc_size >= 64 {
                    0xFFFF_FFFF
                } else {
                    0x0000_FFFF
                };
                if (calc & mask) != (gd.block_bitmap_csum & mask) {
                    return Err(Errno::EIO);
                }
            }
            if (gd.flags & EXT4_BG_INODE_UNINIT) == 0 {
                let ibm = core.read_block(gd.inode_bitmap)?;
                let calc = bitmap_checksum(sb.csum_seed, &ibm[..ino_bm_len]);
                let mask = if sb.is_64bit() && sb.desc_size >= 64 {
                    0xFFFF_FFFF
                } else {
                    0x0000_FFFF
                };
                if (calc & mask) != (gd.inode_bitmap_csum & mask) {
                    return Err(Errno::EIO);
                }
            }
        }
        Ok(())
    }
}

impl Drop for Ext4Fs {
    fn drop(&mut self) {
        let mut core = self.core.lock();
        let _ = core.flush_mmap_writable();
        let _ = core.flush_ordered();
    }
}

impl MountedFsOps for Ext4Fs {
    fn sync(&self) -> SysResult<()> {
        Ext4Fs::sync(self)
    }

    fn statfs(&self) -> SysResult<KStatFs> {
        Ok(self.statfs_info())
    }
}

/// VFS inode handle for an ext4 inode.
pub struct Ext4Inode {
    fs: Arc<Ext4Fs>,
    ino: u32,
}

impl Ext4Inode {
    fn make_child(&self, ino: u32) -> Arc<dyn InodeOps> {
        Arc::new(Self {
            fs: Arc::clone(&self.fs),
            ino,
        })
    }
}

fn current_uid_gid() -> (u32, u32) {
    KernelServices::sched()
        .map(|s| (s.current_uid(), s.current_gid()))
        .unwrap_or((0, 0))
}

impl InodeOps for Ext4Inode {
    fn ino(&self) -> InodeId {
        self.ino as InodeId
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        let mut core = self.fs.core.lock();
        let dir_inode = core.read_inode(self.ino)?;
        let child_ino = dir_lookup(&mut core, &dir_inode, name)?;
        Ok(self.make_child(child_ino))
    }

    fn create(&self, name: &str, mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(Errno::EINVAL);
        }
        let (uid, gid) = current_uid_gid();
        let mut core = self.fs.core.lock();
        let mut dir_inode = core.read_inode(self.ino)?;
        if !dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        if dir_lookup(&mut core, &dir_inode, name).is_ok() {
            return Err(Errno::EEXIST);
        }

        let pref_group = (self.ino - 1) / core.sb.inodes_per_group;
        let child_ino = core.alloc_inode(pref_group, false)?;
        let ftype = mode.file_type();
        let eff_mode = if ftype == 0 {
            FileMode::reg(mode.permissions())
        } else {
            FileMode::new(ftype | mode.permissions())
        };
        let use_extents = eff_mode.is_reg() && core.sb.has_extents();
        let mut child = Ext4DiskInode::new_empty(
            child_ino,
            eff_mode,
            uid,
            gid,
            1,
            use_extents,
            &core.sb,
        );
        core.write_inode(&mut child)?;
        dir_add_entry(
            &mut core,
            &mut dir_inode,
            name,
            child_ino,
            mode_to_ext4_ft(eff_mode),
        )?;
        core.write_inode(&mut dir_inode)?;
        core.maybe_flush_dirty()?;
        Ok(self.make_child(child_ino))
    }

    fn mkdir(&self, name: &str, mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(Errno::EINVAL);
        }
        let (uid, gid) = current_uid_gid();
        let mut core = self.fs.core.lock();
        let mut dir_inode = core.read_inode(self.ino)?;
        if !dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        if dir_lookup(&mut core, &dir_inode, name).is_ok() {
            return Err(Errno::EEXIST);
        }

        let pref_group = (self.ino - 1) / core.sb.inodes_per_group;
        let child_ino = core.alloc_inode(pref_group, true)?;
        let dir_mode = FileMode::dir(mode.permissions());
        let mut child = Ext4DiskInode::new_empty(
            child_ino,
            dir_mode,
            uid,
            gid,
            2,
            core.sb.has_extents(),
            &core.sb,
        );
        dir_init_empty(&mut core, &mut child, self.ino)?;
        core.write_inode(&mut child)?;
        dir_add_entry(&mut core, &mut dir_inode, name, child_ino, EXT4_FT_DIR)?;
        dir_inode.links_count = dir_inode.links_count.saturating_add(1);
        core.write_inode(&mut dir_inode)?;
        core.maybe_flush_dirty()?;
        Ok(self.make_child(child_ino))
    }

    fn unlink(&self, name: &str) -> SysResult<()> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(Errno::EINVAL);
        }
        let mut core = self.fs.core.lock();
        let mut dir_inode = core.read_inode(self.ino)?;
        if !dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let target_ino = dir_lookup(&mut core, &dir_inode, name)?;
        let mut target = core.read_inode(target_ino)?;
        if target.is_dir() {
            return Err(Errno::EISDIR);
        }
        dir_remove_entry(&mut core, &mut dir_inode, name)?;
        core.write_inode(&mut dir_inode)?;
        target.links_count = target.links_count.saturating_sub(1);
        core.destroy_inode_if_unlinked(target)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn rmdir(&self, name: &str) -> SysResult<()> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(Errno::EINVAL);
        }
        let mut core = self.fs.core.lock();
        let mut dir_inode = core.read_inode(self.ino)?;
        if !dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let target_ino = dir_lookup(&mut core, &dir_inode, name)?;
        let mut target = core.read_inode(target_ino)?;
        if !target.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        if !dir_is_empty(&mut core, &target)? {
            return Err(Errno::ENOTEMPTY);
        }
        dir_remove_entry(&mut core, &mut dir_inode, name)?;
        dir_inode.links_count = dir_inode.links_count.saturating_sub(1);
        core.write_inode(&mut dir_inode)?;
        target.links_count = 0;
        core.destroy_inode_if_unlinked(target)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn rename(
        &self,
        old_name: &str,
        new_dir: &Arc<dyn InodeOps>,
        new_name: &str,
    ) -> SysResult<()> {
        if old_name.is_empty()
            || new_name.is_empty()
            || old_name == "."
            || old_name == ".."
            || new_name == "."
            || new_name == ".."
            || old_name.contains('/')
            || new_name.contains('/')
        {
            return Err(Errno::EINVAL);
        }
        let new_stat = new_dir.stat()?;
        if new_stat.st_dev != self.fs.dev_id {
            return Err(Errno::EXDEV);
        }
        let new_dir_ino = new_stat.st_ino as u32;

        let mut core = self.fs.core.lock();
        let mut old_dir_inode = core.read_inode(self.ino)?;
        if !old_dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let src_ino = dir_lookup(&mut core, &old_dir_inode, old_name)?;
        if self.ino == new_dir_ino && old_name == new_name {
            return Ok(());
        }
        let src_inode = core.read_inode(src_ino)?;
        let src_is_dir = src_inode.is_dir();
        let src_ft = mode_to_ext4_ft(src_inode.file_mode());

        let mut new_dir_inode = if new_dir_ino == self.ino {
            old_dir_inode.clone()
        } else {
            core.read_inode(new_dir_ino)?
        };
        if !new_dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }

        // Prevent moving a directory into itself or its own descendant.
        if src_is_dir && new_dir_ino != self.ino {
            let mut cur = new_dir_ino;
            let mut hops = 0usize;
            while hops < 1024 {
                if cur == src_ino {
                    return Err(Errno::EINVAL);
                }
                if cur == EXT4_ROOT_INO {
                    break;
                }
                let cur_inode = core.read_inode(cur)?;
                match dir_lookup(&mut core, &cur_inode, "..") {
                    Ok(parent) if parent != cur => cur = parent,
                    _ => break,
                }
                hops += 1;
            }
        }

        // Check destination collision.
        let replaced = match dir_lookup(&mut core, &new_dir_inode, new_name) {
            Ok(dst_ino) => {
                if dst_ino == src_ino {
                    return Ok(());
                }
                let dst_inode = core.read_inode(dst_ino)?;
                if src_is_dir && !dst_inode.is_dir() {
                    return Err(Errno::ENOTDIR);
                }
                if !src_is_dir && dst_inode.is_dir() {
                    return Err(Errno::EISDIR);
                }
                if dst_inode.is_dir() && !dir_is_empty(&mut core, &dst_inode)? {
                    return Err(Errno::ENOTEMPTY);
                }
                Some(dst_inode)
            }
            Err(Errno::ENOENT) => None,
            Err(e) => return Err(e),
        };

        // Update destination directory first.
        if replaced.is_some() {
            dir_update_entry(&mut core, &mut new_dir_inode, new_name, src_ino, src_ft)?;
        } else {
            dir_add_entry(&mut core, &mut new_dir_inode, new_name, src_ino, src_ft)?;
        }

        // Remove source entry.
        if new_dir_ino == self.ino {
            dir_remove_entry(&mut core, &mut new_dir_inode, old_name)?;
            if let Some(mut rep) = replaced {
                if rep.is_dir() {
                    new_dir_inode.links_count = new_dir_inode.links_count.saturating_sub(1);
                    rep.links_count = 0;
                } else {
                    rep.links_count = rep.links_count.saturating_sub(1);
                }
                core.destroy_inode_if_unlinked(rep)?;
            }
            core.write_inode(&mut new_dir_inode)?;
        } else {
            dir_remove_entry(&mut core, &mut old_dir_inode, old_name)?;
            if src_is_dir {
                old_dir_inode.links_count = old_dir_inode.links_count.saturating_sub(1);
                if replaced.is_none() {
                    new_dir_inode.links_count = new_dir_inode.links_count.saturating_add(1);
                }
                // Update ".." inside moved directory to point to `new_dir_ino`.
                let mut moved_dir = core.read_inode(src_ino)?;
                dir_update_entry(&mut core, &mut moved_dir, "..", new_dir_ino, EXT4_FT_DIR)?;
                core.write_inode(&mut moved_dir)?;
            }
            if let Some(mut rep) = replaced {
                rep.links_count = if rep.is_dir() {
                    0
                } else {
                    rep.links_count.saturating_sub(1)
                };
                core.destroy_inode_if_unlinked(rep)?;
            }
            core.write_inode(&mut old_dir_inode)?;
            core.write_inode(&mut new_dir_inode)?;
        }

        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn symlink(&self, name: &str, target: &str) -> SysResult<Arc<dyn InodeOps>> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(Errno::EINVAL);
        }
        let (uid, gid) = current_uid_gid();
        let mut core = self.fs.core.lock();
        let mut dir_inode = core.read_inode(self.ino)?;
        if !dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        if dir_lookup(&mut core, &dir_inode, name).is_ok() {
            return Err(Errno::EEXIST);
        }

        let pref_group = (self.ino - 1) / core.sb.inodes_per_group;
        let child_ino = core.alloc_inode(pref_group, false)?;
        let target_bytes = target.as_bytes();
        let use_fast = target_bytes.len() <= 60;
        let mut child = Ext4DiskInode::new_empty(
            child_ino,
            FileMode::symlink(),
            uid,
            gid,
            1,
            !use_fast && core.sb.has_extents(),
            &core.sb,
        );
        if use_fast {
            child.flags &= !EXT4_EXTENTS_FL;
            child.block[..target_bytes.len()].copy_from_slice(target_bytes);
            child.size = target_bytes.len() as u64;
            core.write_inode(&mut child)?;
        } else {
            core.write_inode(&mut child)?;
            core.write_file_bytes(child_ino, 0, target_bytes)?;
        }
        dir_add_entry(&mut core, &mut dir_inode, name, child_ino, EXT4_FT_SYMLINK)?;
        core.write_inode(&mut dir_inode)?;
        core.maybe_flush_dirty()?;
        Ok(self.make_child(child_ino))
    }

    fn readlink(&self) -> SysResult<String> {
        let mut core = self.fs.core.lock();
        let inode = core.read_inode(self.ino)?;
        if !inode.is_symlink() {
            return Err(Errno::EINVAL);
        }
        if inode.is_fast_symlink(core.sb.block_size) {
            let len = (inode.size as usize).min(60);
            let s = core::str::from_utf8(&inode.block[..len]).map_err(|_| Errno::EIO)?;
            return Ok(String::from(s));
        }
        let mut buf = vec![0u8; inode.size as usize];
        let n = core.read_file_bytes(self.ino, 0, &mut buf)?;
        let s = core::str::from_utf8(&buf[..n]).map_err(|_| Errno::EIO)?;
        Ok(String::from(s))
    }

    fn link(&self, name: &str, target: &Arc<dyn InodeOps>) -> SysResult<()> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(Errno::EINVAL);
        }
        let tstat = target.stat()?;
        if tstat.st_dev != self.fs.dev_id {
            return Err(Errno::EXDEV);
        }
        if FileMode::new(tstat.st_mode).is_dir() {
            return Err(Errno::EPERM);
        }
        let target_ino = tstat.st_ino as u32;
        let mut core = self.fs.core.lock();
        let mut dir_inode = core.read_inode(self.ino)?;
        if !dir_inode.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        if dir_lookup(&mut core, &dir_inode, name).is_ok() {
            return Err(Errno::EEXIST);
        }
        let mut target_inode = core.read_inode(target_ino)?;
        let ft = mode_to_ext4_ft(target_inode.file_mode());
        dir_add_entry(&mut core, &mut dir_inode, name, target_ino, ft)?;
        target_inode.links_count = target_inode.links_count.saturating_add(1);
        core.write_inode(&mut target_inode)?;
        core.write_inode(&mut dir_inode)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        {
            let mut core = self.fs.core.lock();
            let inode = core.read_inode(self.ino)?;
            if inode.is_dir() && flags.is_writable() {
                return Err(Errno::EISDIR);
            }
            if flags.contains(OpenFlags::O_TRUNC) && flags.is_writable() {
                core.truncate_inode(self.ino, 0)?;
                core.maybe_flush_dirty()?;
            }
            *core.open_counts.entry(self.ino).or_insert(0) += 1;
        }
        Ok(Arc::new(Ext4File {
            fs: Arc::clone(&self.fs),
            ino: self.ino,
            offset: AtomicU64::new(0),
            flags: AtomicU32::new(flags.bits()),
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        let mut core = self.fs.core.lock();
        let inode = core.read_inode(self.ino)?;
        let bs = core.sb.block_size as i64;
        Ok(KStat {
            st_dev: self.fs.dev_id,
            st_ino: self.ino as u64,
            st_mode: inode.mode as u32,
            st_nlink: inode.links_count as u32,
            st_uid: inode.uid,
            st_gid: inode.gid,
            st_rdev: 0,
            st_size: inode.size as i64,
            st_blksize: bs,
            st_blocks: inode.blocks_512 as i64,
            st_atime: Timespec::new(inode.atime as i64, 0),
            st_mtime: Timespec::new(inode.mtime as i64, 0),
            st_ctime: Timespec::new(inode.ctime as i64, 0),
        })
    }

    fn chmod(&self, mode: FileMode) -> SysResult<()> {
        let mut core = self.fs.core.lock();
        let mut inode = core.read_inode(self.ino)?;
        let ftype = (inode.mode as u32) & FileMode::S_IFMT;
        inode.mode = (ftype | mode.permissions()) as u16;
        core.write_inode(&mut inode)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn chown(&self, uid: u32, gid: u32) -> SysResult<()> {
        let mut core = self.fs.core.lock();
        let mut inode = core.read_inode(self.ino)?;
        if uid != u32::MAX {
            inode.uid = uid;
        }
        if gid != u32::MAX {
            inode.gid = gid;
        }
        core.write_inode(&mut inode)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn utimens(&self, atime: Option<Timespec>, mtime: Option<Timespec>) -> SysResult<()> {
        let mut core = self.fs.core.lock();
        let mut inode = core.read_inode(self.ino)?;
        if let Some(at) = atime {
            inode.atime = at.tv_sec.max(0) as u32;
        }
        if let Some(mt) = mtime {
            inode.mtime = mt.tv_sec.max(0) as u32;
        }
        let now = crate::tmpfs::now_timespec().tv_sec.max(0) as u32;
        if now != 0 {
            inode.ctime = now;
        }
        core.write_inode(&mut inode)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        let mut core = self.fs.core.lock();
        core.truncate_inode(self.ino, len)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut core = self.fs.core.lock();
        let dir_inode = core.read_inode(self.ino)?;
        dir_readdir(&mut core, &dir_inode)
    }

    fn read_page(&self, page_index: u64, buf: &mut [u8]) -> SysResult<usize> {
        let offset = page_index
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        self.fs.core.lock().read_file_bytes(self.ino, offset, buf)
    }

    fn write_page(&self, page_index: u64, buf: &[u8]) -> SysResult<usize> {
        let offset = page_index
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        let mut core = self.fs.core.lock();
        let n = core.write_file_bytes(self.ino, offset, buf)?;
        core.maybe_flush_dirty()?;
        Ok(n)
    }
}

/// Open file handle for an ext4 file or directory.
pub struct Ext4File {
    fs: Arc<Ext4Fs>,
    ino: u32,
    offset: AtomicU64,
    flags: AtomicU32,
}

impl Drop for Ext4File {
    fn drop(&mut self) {
        let mut core = self.fs.core.lock();
        let remaining = match core.open_counts.get_mut(&self.ino) {
            Some(c) => {
                *c = c.saturating_sub(1);
                let r = *c;
                if r == 0 {
                    core.open_counts.remove(&self.ino);
                }
                r
            }
            None => 0,
        };
        if remaining == 0 {
            if let Ok(inode) = core.read_inode(self.ino) {
                if inode.links_count == 0 && inode.mode != 0 {
                    let _ = core.destroy_inode_if_unlinked(inode);
                    let _ = core.maybe_flush_dirty();
                }
            }
        }
    }
}

impl FileOps for Ext4File {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_readable() {
            return Err(Errno::EBADF);
        }
        let off = self.offset.load(Ordering::Acquire);
        let n = self.fs.core.lock().read_file_bytes(self.ino, off, buf)?;
        self.offset.store(off + n as u64, Ordering::Release);
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EBADF);
        }
        let mut core = self.fs.core.lock();
        let off = if flags.is_append() {
            core.read_inode(self.ino)?.size
        } else {
            self.offset.load(Ordering::Acquire)
        };
        let n = core.write_file_bytes(self.ino, off, buf)?;
        if flags.contains(OpenFlags::O_DSYNC) || flags.contains(OpenFlags::O_SYNC) {
            core.flush_ordered()?;
        } else {
            core.maybe_flush_dirty()?;
        }
        self.offset.store(off + n as u64, Ordering::Release);
        Ok(n)
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_readable() {
            return Err(Errno::EBADF);
        }
        self.fs.core.lock().read_file_bytes(self.ino, offset, buf)
    }

    fn pwrite(&self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EBADF);
        }
        let mut core = self.fs.core.lock();
        let n = core.write_file_bytes(self.ino, offset, buf)?;
        if flags.contains(OpenFlags::O_DSYNC) || flags.contains(OpenFlags::O_SYNC) {
            core.flush_ordered()?;
        } else {
            core.maybe_flush_dirty()?;
        }
        Ok(n)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        events & (PollEvents::POLLIN | PollEvents::POLLOUT)
    }

    fn subscribe_poll(&self, _wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        true
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        let writable = OpenFlags(self.flags.load(Ordering::Relaxed)).is_writable();
        self.fs
            .core
            .lock()
            .get_or_load_mmap_frame(self.ino, page_offset, writable)
    }

    fn try_cached_mmap_frames(&self, start_page: u64, out: &mut [Option<FrameRef>]) -> usize {
        let writable = OpenFlags(self.flags.load(Ordering::Relaxed)).is_writable();
        self.fs
            .core
            .lock()
            .try_cached_mmap_frames(self.ino, start_page, writable, out)
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let size = self.fs.core.lock().read_inode(self.ino)?.size as i64;
        let next = match pos {
            SeekFrom::Start(v) => v as i64,
            SeekFrom::Current(delta) => cur.checked_add(delta).ok_or(Errno::EOVERFLOW)?,
            SeekFrom::End(delta) => size.checked_add(delta).ok_or(Errno::EOVERFLOW)?,
        };
        if next < 0 {
            return Err(Errno::EINVAL);
        }
        self.offset.store(next as u64, Ordering::Release);
        Ok(next as u64)
    }

    fn stat(&self) -> SysResult<KStat> {
        Ext4Inode {
            fs: Arc::clone(&self.fs),
            ino: self.ino,
        }
        .stat()
    }

    fn sync(&self) -> SysResult<()> {
        let mut core = self.fs.core.lock();
        core.flush_mmap_writable_for_inode(self.ino)?;
        core.flush_ordered()
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EINVAL);
        }
        let mut core = self.fs.core.lock();
        core.truncate_inode(self.ino, len)?;
        core.maybe_flush_dirty()
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut core = self.fs.core.lock();
        let inode = core.read_inode(self.ino)?;
        dir_readdir(&mut core, &inode)
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.flags.load(Ordering::Relaxed))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.flags.store(flags.bits(), Ordering::Release);
        Ok(())
    }

    fn splice_to(&self, dst: &dyn FileOps, len: usize) -> SysResult<usize> {
        crate::pipe::sendfile(dst, self, None, len)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
