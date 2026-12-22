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

mod cache;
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
use r20_core::sync::{LockRank, PollEvents, RwSpinLock};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{
    Dirent, FileMode, FileOps, InodeId, InodeOps, KStat, KStatFs, OpenFlags, SeekFrom,
};

use crate::frame_buf::{
    alloc_page_frame, alloc_page_frame_unzeroed, read_frame_bytes, write_frame_bytes,
    zero_frame_bytes,
};
use crate::mount::{MountedFsOps, EXT4_SUPER_MAGIC};

use self::cache::ClockCache;
use self::checksum::bitmap_checksum;
use self::dir::{
    dir_add_entry, dir_init_empty, dir_is_empty, dir_lookup, dir_lookup_ro, dir_read_dents,
    dir_read_dents_ro, dir_readdir, dir_remove_entry, dir_update_entry, mode_to_ext4_ft,
    stamp_dir_tail_raw, EXT4_FT_DIR, EXT4_FT_SYMLINK,
};
use self::extent::{
    insert_extent_block, insert_extent_run, lookup_block, lookup_extent_run, lookup_extent_run_ro,
    mark_extent_block_initialized, truncate_extents,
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
/// Default dirty flush threshold (~8 MiB on compact RAM / tests; scaled up on multi-GiB guests).
const DIRTY_FLUSH_THRESHOLD_BLOCKS: usize = 2048;
/// Max contiguous blocks read/written in a single VirtIO-Blk request (1 MiB for 4 KiB blocks).
const MAX_IO_RUN_BLOCKS: usize = 256;
/// Sequential cold-read readahead window (256 KiB = 64 x 4 KiB blocks).
const COLD_READAHEAD_BLOCKS: u32 = 64;
/// Initial mmap miss readahead (128 KiB = 32 pages; avoids over-reading sparse `.so`/font loads).
const MMAP_READAHEAD_INIT_PAGES: u32 = 32;
/// Sequential mmap miss readahead (1 MiB = 256 pages once sequential access is detected).
const MMAP_READAHEAD_SEQ_PAGES: u32 = 256;

/// Mutable filesystem state protected by an internal [`RwSpinLock`] (concurrent shared reads for
/// warm cache hits; exclusive writes for mutations and cache fills).
pub struct Ext4Core {
    pub(crate) dev: Arc<dyn BlockDevice>,
    pub(crate) sb: Ext4Superblock,
    pub(crate) groups: Vec<Ext4GroupDesc>,
    data_dirty: BTreeMap<u64, Vec<u8>>,
    meta_dirty: BTreeMap<u64, Vec<u8>>,
    clean_cache: ClockCache<u64, Arc<Vec<u8>>>,
    max_clean_blocks: usize,
    mmap_cache: ClockCache<(u32, u64), FrameRef>,
    mmap_writable: BTreeSet<(u32, u64)>,
    inode_cache: BTreeMap<u32, Ext4DiskInode>,
    open_counts: BTreeMap<u32, usize>,
    unlinked_open: BTreeSet<u32>,
    dirty_dir_tails: BTreeMap<u64, (u32, u32)>,
    sb_dirty: bool,
    dirty_groups: Vec<bool>,
    dirty_bbm_csum: Vec<bool>,
    dirty_ibm_csum: Vec<bool>,
    next_blk_hint: Vec<usize>,
    next_ino_hint: Vec<usize>,
    dirty_flush_threshold: usize,
    last_read_ino: u32,
    last_read_end_blk: u32,
    last_mmap_ino: u32,
    last_mmap_end_page: u64,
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

    #[inline]
    fn clean_cache_get_shared(&mut self, blk: u64) -> Option<Arc<Vec<u8>>> {
        self.clean_cache.get(blk).map(Arc::clone)
    }

    #[inline]
    fn clean_cache_insert_shared(&mut self, blk: u64, data: Arc<Vec<u8>>) {
        self.clean_cache.insert(blk, data);
    }

    #[inline]
    fn clean_cache_insert(&mut self, blk: u64, data: Vec<u8>) {
        self.clean_cache.insert(blk, Arc::new(data));
    }

    #[inline]
    fn clean_cache_remove(&mut self, blk: u64) {
        let _ = self.clean_cache.remove(blk);
    }

    /// Ensure metadata block `blk` is staged in `self.meta_dirty` and return a mutable slice
    /// directly inside the dirty map (zero 4 KiB clones when already dirty).
    pub(crate) fn ensure_meta_dirty_mut(&mut self, blk: u64) -> SysResult<&mut Vec<u8>> {
        if !self.meta_dirty.contains_key(&blk) {
            let loaded = self.read_block(blk)?;
            self.clean_cache_remove(blk);
            self.data_dirty.remove(&blk);
            self.meta_dirty.insert(blk, loaded);
        }
        Ok(self.meta_dirty.get_mut(&blk).unwrap())
    }

    /// Record a modified linear directory block whose tail CRC32C should be stamped on flush.
    #[inline]
    pub(crate) fn mark_dir_tail_dirty(&mut self, phys: u64, dir_ino: u32, dir_gen: u32) {
        if self.sb.has_metadata_csum() {
            self.dirty_dir_tails.insert(phys, (dir_ino, dir_gen));
        }
    }

    /// Read-only zero-clone cache peek for shared `RwSpinLock::read()` fast paths.
    #[inline]
    pub(crate) fn peek_block_slice(&self, blk: u64) -> Option<&[u8]> {
        if blk >= self.sb.blocks_count {
            return None;
        }
        if let Some(b) = self.meta_dirty.get(&blk) {
            return Some(b.as_slice());
        }
        if let Some(b) = self.data_dirty.get(&blk) {
            return Some(b.as_slice());
        }
        self.clean_cache.peek(blk).map(|arc| arc.as_slice())
    }

    /// Shared-read (`&self`) warm file read path: serves 100% cached reads concurrently across
    /// all SMP CPUs with zero lock contention and zero allocations (`None` on any cache miss).
    fn try_read_file_bytes_ro(
        &self,
        ino: u32,
        offset: u64,
        dst: &mut [u8],
    ) -> Option<SysResult<usize>> {
        let inode = self.inode_cache.get(&ino)?;
        if inode.is_dir() {
            return Some(Err(Errno::EISDIR));
        }
        if offset >= inode.size || dst.is_empty() {
            return Some(Ok(0));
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
            match lookup_extent_run_ro(self, inode, lb, blocks_needed)? {
                Ok(Some((phys_start, run_len, false))) => {
                    for idx in 0..(run_len as usize) {
                        if done >= avail {
                            break;
                        }
                        let phys = phys_start + idx as u64;
                        let in_off = if idx == 0 { blk_off } else { 0 };
                        let blk = self.peek_block_slice(phys)?;
                        let chunk = (avail - done).min(bs - in_off);
                        dst[done..done + chunk].copy_from_slice(&blk[in_off..in_off + chunk]);
                        done += chunk;
                    }
                }
                Ok(Some((_, run_len, true))) => {
                    let zero_bytes = (avail - done).min((run_len as usize) * bs - blk_off);
                    dst[done..done + zero_bytes].fill(0);
                    done += zero_bytes;
                }
                Ok(None) => {
                    let chunk = (avail - done).min(bs - blk_off);
                    dst[done..done + chunk].fill(0);
                    done += chunk;
                }
                Err(e) => return Some(Err(e)),
            }
        }
        Some(Ok(done))
    }

    /// Shared-read (`&self`) warm `stat` path from `inode_cache`.
    #[inline]
    fn try_stat_ro(&self, ino: u32, dev_id: u64) -> Option<KStat> {
        let inode = self.inode_cache.get(&ino)?;
        Some(KStat {
            st_dev: dev_id,
            st_ino: ino as u64,
            st_mode: inode.mode as u32,
            st_nlink: inode.links_count as u32,
            st_uid: inode.uid,
            st_gid: inode.gid,
            st_rdev: 0,
            st_size: inode.size as i64,
            st_blksize: self.sb.block_size as i64,
            st_blocks: inode.blocks_512 as i64,
            st_atime: Timespec::new(inode.atime as i64, 0),
            st_mtime: Timespec::new(inode.mtime as i64, 0),
            st_ctime: Timespec::new(inode.ctime as i64, 0),
        })
    }

    /// Shared-read (`&self`) warm read-only `mmap_frame` hit.
    #[inline]
    fn try_mmap_frame_ro(&self, ino: u32, page_offset: u64) -> Option<FrameRef> {
        self.mmap_cache.peek((ino, page_offset)).cloned()
    }

    /// Shared-read (`&self`) batch fault-around lookup for read-only `mmap` mappings.
    fn try_cached_mmap_frames_ro(
        &self,
        ino: u32,
        start_page: u64,
        out: &mut [Option<FrameRef>],
    ) -> usize {
        let mut count = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(frame) = self.mmap_cache.peek((ino, start_page + i as u64)) {
                *slot = Some(frame.clone());
                count += 1;
            } else {
                break;
            }
        }
        count
    }

    /// Write back a single writable cached mmap page if its contents differ from the file.
    fn writeback_mmap_page(&mut self, ino: u32, page_offset: u64) -> SysResult<()> {
        let Some(frame) = self.mmap_cache.peek((ino, page_offset)) else {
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
        if !self.mmap_cache.contains_key(key) {
            if let Some(ev_key @ (ev_ino, ev_page)) = self.mmap_cache.pick_evict_victim() {
                if self.mmap_writable.remove(&ev_key) {
                    let _ = self.writeback_mmap_page(ev_ino, ev_page);
                }
                let _ = self.mmap_cache.remove(ev_key);
            }
        }
        self.mmap_cache.insert(key, frame);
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
        if let Some(frame) = self.mmap_cache.get(key) {
            r20_core::perf::inc(&r20_core::perf::PERF.ext4_mmap_hits);
            let frame_clone = frame.clone();
            if writable {
                self.mmap_writable.insert(key);
            }
            return Ok(frame_clone);
        }

        r20_core::perf::inc(&r20_core::perf::PERF.ext4_mmap_misses);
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
            let is_seq_mmap =
                self.last_mmap_ino == ino && page_offset == self.last_mmap_end_page;
            let ra_pages = if is_seq_mmap {
                MMAP_READAHEAD_SEQ_PAGES
            } else {
                MMAP_READAHEAD_INIT_PAGES
            };
            let pages_to_eof = (((inode.size - byte_off) + PAGE_SIZE as u64 - 1) / PAGE_SIZE as u64)
                .min(ra_pages as u64) as u32;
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
                        if self.mmap_cache.contains_key((ino, page_offset + k as u64)) {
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
                            r20_core::perf::inc(&r20_core::perf::PERF.ext4_blk_hits);
                            let pg = page_offset + idx as u64;
                            let pg_off = pg * PAGE_SIZE as u64;
                            let copy_len =
                                (inode.size.saturating_sub(pg_off)).min(PAGE_SIZE as u64) as usize;
                            let frame = if copy_len == PAGE_SIZE {
                                alloc_page_frame_unzeroed()?
                            } else {
                                alloc_page_frame()?
                            };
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
                                    || self.clean_cache.contains_key(next_phys)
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
                            r20_core::perf::add(&r20_core::perf::PERF.ext4_blk_misses, miss_len as u64);
                            for k in 0..miss_len {
                                let pg = page_offset + (idx + k) as u64;
                                let pg_off = pg * PAGE_SIZE as u64;
                                let copy_len = (inode.size.saturating_sub(pg_off))
                                    .min(PAGE_SIZE as u64)
                                    as usize;
                                let frame = if copy_len == PAGE_SIZE {
                                    alloc_page_frame_unzeroed()?
                                } else {
                                    alloc_page_frame()?
                                };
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
                        self.last_mmap_ino = ino;
                        self.last_mmap_end_page = page_offset + run_len as u64;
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
            if let Some(frame) = self.mmap_cache.get(key) {
                r20_core::perf::inc(&r20_core::perf::PERF.ext4_mmap_hits);
                let frame_clone = frame.clone();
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
        if self.mmap_cache.is_empty() {
            return;
        }
        let keys = self.mmap_cache.collect_keys_where(|(k_ino, _)| k_ino == ino);
        for k in keys {
            let _ = self.mmap_cache.remove(k);
            self.mmap_writable.remove(&k);
        }
    }

    fn invalidate_mmap_cache_from(&mut self, ino: u32, from_page: u64) {
        if self.mmap_cache.is_empty() {
            return;
        }
        let keys = self
            .mmap_cache
            .collect_keys_where(|(k_ino, k_pg)| k_ino == ino && k_pg >= from_page);
        for k in keys {
            let _ = self.mmap_cache.remove(k);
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
            r20_core::perf::inc(&r20_core::perf::PERF.ext4_blk_hits);
            return Ok(b);
        }
        r20_core::perf::inc(&r20_core::perf::PERF.ext4_blk_misses);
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
        self.dirty_dir_tails.remove(&blk);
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
        r20_core::perf::inc(&r20_core::perf::PERF.ext4_inode_reads);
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

    /// Serialize `inode` (updating CRC32C), update `inode_cache`, and mutate its staged inode
    /// table block in-place (zero 4 KiB block clones when already dirty).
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
        let raw_len = inode.serialize(&self.sb).len();
        let blk = self.ensure_meta_dirty_mut(blk_num)?;
        blk[in_blk_off..in_blk_off + raw_len].copy_from_slice(&inode.raw[..raw_len]);
        if self.inode_cache.len() >= MAX_INODE_CACHE_ENTRIES && !self.inode_cache.contains_key(&ino)
        {
            self.inode_cache.clear();
        }
        self.inode_cache.insert(ino, inode.clone());
        Ok(())
    }

    /// Find the first zero bit in `bm[start_bit..limit_bit]` using fast 64-bit word scanning.
    #[inline]
    fn find_first_zero_bit(bm: &[u8], start_bit: usize, limit_bit: usize) -> Option<usize> {
        let mut bit = start_bit;
        while bit < limit_bit && (bit & 63) != 0 {
            if (bm[bit / 8] & (1u8 << (bit & 7))) == 0 {
                return Some(bit);
            }
            bit += 1;
        }
        let limit_words = limit_bit / 64;
        let mut word_idx = bit / 64;
        while word_idx < limit_words {
            let off = word_idx * 8;
            let w = u64::from_le_bytes([
                bm[off],
                bm[off + 1],
                bm[off + 2],
                bm[off + 3],
                bm[off + 4],
                bm[off + 5],
                bm[off + 6],
                bm[off + 7],
            ]);
            if w != u64::MAX {
                let candidate = word_idx * 64 + (!w).trailing_zeros() as usize;
                if candidate < limit_bit {
                    return Some(candidate);
                }
            }
            word_idx += 1;
        }
        bit = word_idx * 64;
        while bit < limit_bit {
            if (bm[bit / 8] & (1u8 << (bit & 7))) == 0 {
                return Some(bit);
            }
            bit += 1;
        }
        None
    }

    /// Allocate a contiguous run of up to `max_count` (`>= 1`) free blocks in a single in-place
    /// bitmap pass using 64-bit word scanning and deferred bitmap CRC32C materialization on flush.
    pub fn alloc_blocks_run(&mut self, pref_group: u32, max_count: u16) -> SysResult<(u64, u16)> {
        if self.sb.free_blocks_count == 0 {
            return Err(Errno::ENOSPC);
        }
        let want = (max_count as usize).max(1);
        let ngroups = self.groups.len();
        let bpg = self.sb.blocks_per_group as u64;

        for offset in 0..ngroups {
            let g = ((pref_group as usize) + offset) % ngroups;
            if self.groups[g].free_blocks_count == 0 {
                continue;
            }
            let bm_blk = self.groups[g].block_bitmap;
            if (self.groups[g].flags & EXT4_BG_BLOCK_UNINIT) != 0 {
                let init_bm = self.init_uninit_block_bitmap(g);
                self.groups[g].flags &= !EXT4_BG_BLOCK_UNINIT;
                self.write_meta_block(bm_blk, init_bm);
            }

            let group_start = self.sb.first_data_block as u64 + (g as u64) * bpg;
            let group_blocks = self
                .sb
                .blocks_count
                .saturating_sub(group_start)
                .min(bpg) as usize;
            let hint = self.next_blk_hint[g].min(group_blocks);

            let bm = self.ensure_meta_dirty_mut(bm_blk)?;
            let found = Self::find_first_zero_bit(bm, hint, group_blocks)
                .or_else(|| Self::find_first_zero_bit(bm, 0, hint));

            if let Some(first_bit) = found {
                let max_end = (first_bit + want).min(group_blocks);
                let mut end_bit = first_bit;
                while end_bit < max_end {
                    let byte_i = end_bit / 8;
                    let mask = 1u8 << (end_bit & 7);
                    if (bm[byte_i] & mask) != 0 {
                        break;
                    }
                    bm[byte_i] |= mask;
                    end_bit += 1;
                }
                let run_len = (end_bit - first_bit) as u16;
                self.next_blk_hint[g] = end_bit % group_blocks.max(1);
                self.groups[g].free_blocks_count =
                    self.groups[g].free_blocks_count.saturating_sub(run_len as u32);
                self.sb.free_blocks_count =
                    self.sb.free_blocks_count.saturating_sub(run_len as u64);
                self.dirty_groups[g] = true;
                self.dirty_bbm_csum[g] = true;
                self.sb_dirty = true;
                return Ok((group_start + first_bit as u64, run_len));
            }
        }
        Err(Errno::ENOSPC)
    }

    /// Allocate one free data/metadata block.
    pub fn alloc_block(&mut self, pref_group: u32) -> SysResult<u64> {
        self.alloc_blocks_run(pref_group, 1).map(|(p, _)| p)
    }

    /// Free physical block `blk`, mutating the block bitmap in-place and deferring CRC32C to flush.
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
        let bm = self.ensure_meta_dirty_mut(bm_blk)?;
        let byte_i = bit / 8;
        let mask = 1u8 << (bit & 7);
        if (bm[byte_i] & mask) == 0 {
            return Ok(());
        }
        bm[byte_i] &= !mask;
        if bit < self.next_blk_hint[g] {
            self.next_blk_hint[g] = bit;
        }
        self.groups[g].free_blocks_count = self.groups[g].free_blocks_count.saturating_add(1);
        self.sb.free_blocks_count = self.sb.free_blocks_count.saturating_add(1);
        self.dirty_groups[g] = true;
        self.dirty_bbm_csum[g] = true;
        self.sb_dirty = true;
        self.dirty_dir_tails.remove(&blk);
        Ok(())
    }

    /// Allocate one free inode number (1-based) using 64-bit word scanning, in-place bitmap
    /// mutation, and deferred bitmap CRC32C recomputation on ordered flush.
    pub fn alloc_inode(&mut self, pref_group: u32, is_dir: bool) -> SysResult<u32> {
        if self.sb.free_inodes_count == 0 {
            return Err(Errno::ENOSPC);
        }
        let ngroups = self.groups.len();
        let ipg = self.sb.inodes_per_group as usize;

        for offset in 0..ngroups {
            let g = ((pref_group as usize) + offset) % ngroups;
            if self.groups[g].free_inodes_count == 0 {
                continue;
            }
            let bm_blk = self.groups[g].inode_bitmap;
            if (self.groups[g].flags & EXT4_BG_INODE_UNINIT) != 0 {
                self.groups[g].flags &= !EXT4_BG_INODE_UNINIT;
                self.groups[g].itable_unused = self.sb.inodes_per_group;
                // In ext4, `BLOCK_UNINIT` cannot remain set once `INODE_UNINIT` is cleared
                // (`e2fsck` rejects a group with initialized inode bitmap + uninit block bitmap).
                if (self.groups[g].flags & EXT4_BG_BLOCK_UNINIT) != 0 {
                    let bbm = self.init_uninit_block_bitmap(g);
                    self.groups[g].flags &= !EXT4_BG_BLOCK_UNINIT;
                    let bbm_blk = self.groups[g].block_bitmap;
                    self.write_meta_block(bbm_blk, bbm);
                    self.dirty_bbm_csum[g] = true;
                }
                let mut init_ibm = vec![0u8; self.sb.block_size];
                for bit in ipg..(self.sb.block_size * 8) {
                    init_ibm[bit / 8] |= 1u8 << (bit % 8);
                }
                self.write_meta_block(bm_blk, init_ibm);
            }

            let start_bit = if g == 0 {
                (self.sb.first_ino as usize).saturating_sub(1)
            } else {
                0
            };
            let hint = self.next_ino_hint[g].max(start_bit).min(ipg);

            let bm = self.ensure_meta_dirty_mut(bm_blk)?;
            let found = Self::find_first_zero_bit(bm, hint, ipg)
                .or_else(|| Self::find_first_zero_bit(bm, start_bit, hint));

            if let Some(bit) = found {
                bm[bit / 8] |= 1u8 << (bit & 7);
                self.next_ino_hint[g] = if bit + 1 < ipg { bit + 1 } else { start_bit };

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
                        let isz = self.sb.inode_size;
                        let bs = self.sb.block_size;
                        for slot in old_used_end..needed_end {
                            let byte_off = (slot as usize) * isz;
                            let blk_num = table_blk + (byte_off / bs) as u64;
                            let in_off = byte_off % bs;
                            let iblk = self.ensure_meta_dirty_mut(blk_num)?;
                            iblk[in_off..in_off + isz].fill(0);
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
                self.dirty_ibm_csum[g] = true;
                self.sb_dirty = true;

                let ino = (g as u32) * self.sb.inodes_per_group + (bit as u32) + 1;
                self.inode_cache.remove(&ino);
                return Ok(ino);
            }
        }
        Err(Errno::ENOSPC)
    }

    /// Free inode `ino` (1-based), mutating the inode bitmap in-place and deferring CRC32C to flush.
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
        let bm = self.ensure_meta_dirty_mut(bm_blk)?;
        let byte_i = bit / 8;
        let mask = 1u8 << (bit & 7);
        if (bm[byte_i] & mask) == 0 {
            return Ok(());
        }
        bm[byte_i] &= !mask;
        if bit < self.next_ino_hint[g] {
            self.next_ino_hint[g] = bit;
        }
        self.groups[g].free_inodes_count = self.groups[g].free_inodes_count.saturating_add(1);
        if is_dir {
            self.groups[g].used_dirs_count = self.groups[g].used_dirs_count.saturating_sub(1);
        }
        self.sb.free_inodes_count = self.sb.free_inodes_count.saturating_add(1);
        self.dirty_groups[g] = true;
        self.dirty_ibm_csum[g] = true;
        self.sb_dirty = true;
        self.inode_cache.remove(&ino);
        Ok(())
    }

    /// Flush dirty buffers automatically only when buffered dirty blocks exceed the watermark,
    /// turning thousands of tiny per-syscall write barriers into coalesced delayed writeback
    /// (explicit `fsync`/`sync`/`umount`/`reboot`/`O_SYNC` still flush immediately).
    #[inline]
    pub fn maybe_flush_dirty(&mut self) -> SysResult<()> {
        if self.data_dirty.len() + self.meta_dirty.len() >= self.dirty_flush_threshold {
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

        // Phase 2: Recompute deferred bitmap CRC32C checksums once per dirty group, then
        // materialize dirty group descriptors into GDT metadata blocks in-place.
        let gdt_start = self.sb.gdt_start_block();
        let desc_sz = self.sb.desc_size;
        let ngroups = self.groups.len();
        let has_csum = self.sb.has_metadata_csum();
        let csum_seed = self.sb.csum_seed;
        let bbm_bytes = ((self.sb.blocks_per_group as usize) / 8).min(bs);
        let ibm_bytes = ((self.sb.inodes_per_group as usize) / 8).min(bs);
        for g in 0..ngroups {
            if !self.dirty_groups[g] && !self.dirty_bbm_csum[g] && !self.dirty_ibm_csum[g] {
                continue;
            }
            if has_csum && self.dirty_bbm_csum[g] {
                let bbm_blk = self.groups[g].block_bitmap;
                let csum = if let Some(b) = self.meta_dirty.get(&bbm_blk) {
                    bitmap_checksum(csum_seed, &b[..bbm_bytes])
                } else {
                    let b = self.read_block_shared(bbm_blk)?;
                    bitmap_checksum(csum_seed, &b[..bbm_bytes])
                };
                self.groups[g].block_bitmap_csum = csum;
                self.dirty_bbm_csum[g] = false;
            } else {
                self.dirty_bbm_csum[g] = false;
            }
            if has_csum && self.dirty_ibm_csum[g] {
                let ibm_blk = self.groups[g].inode_bitmap;
                let csum = if let Some(b) = self.meta_dirty.get(&ibm_blk) {
                    bitmap_checksum(csum_seed, &b[..ibm_bytes])
                } else {
                    let b = self.read_block_shared(ibm_blk)?;
                    bitmap_checksum(csum_seed, &b[..ibm_bytes])
                };
                self.groups[g].inode_bitmap_csum = csum;
                self.dirty_ibm_csum[g] = false;
            } else {
                self.dirty_ibm_csum[g] = false;
            }

            let byte_off = g * desc_sz;
            let gdt_blk = gdt_start + (byte_off / bs) as u64;
            let in_off = byte_off % bs;
            let mut gd = self.groups[g].clone();
            let sb_copy = self.sb.clone();
            let blk = self.ensure_meta_dirty_mut(gdt_blk)?;
            gd.serialize(&mut blk[in_off..in_off + desc_sz], g as u32, &sb_copy);
            self.groups[g] = gd;
            self.dirty_groups[g] = false;
        }

        // Phase 2b: Stamp deferred linear directory block tail CRC32Cs once per dirty block.
        if has_csum && !self.dirty_dir_tails.is_empty() {
            let pending_tails = core::mem::take(&mut self.dirty_dir_tails);
            for (phys, (dir_ino, dir_gen)) in pending_tails {
                if let Some(blk) = self.meta_dirty.get_mut(&phys) {
                    stamp_dir_tail_raw(csum_seed, dir_ino, dir_gen, blk);
                }
            }
        }

        // Materialize dirty superblock (with updated CRC32C).
        if self.sb_dirty {
            let sb_bytes = self.sb.serialize();
            if bs == 1024 {
                self.write_meta_block(1, sb_bytes.to_vec());
            } else {
                let blk0 = self.ensure_meta_dirty_mut(0)?;
                blk0[1024..2048].copy_from_slice(&sb_bytes);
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
        let t0 = r20_core::perf::ticks_if_enabled();
        r20_core::perf::inc(&r20_core::perf::PERF.ext4_read_calls);
        let res = self.read_file_bytes_inner(ino, offset, dst);
        r20_core::perf::add_ticks(&r20_core::perf::PERF.ext4_read_ticks, t0);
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
        let start_lb = (offset / bs_u64) as u32;
        let is_seq = avail >= 16 * 1024
            || (self.last_read_ino == ino && self.last_read_end_blk == start_lb);
        let ra_cap = (self.max_clean_blocks / 4).min(COLD_READAHEAD_BLOCKS as usize) as u32;
        let mut done = 0usize;

        while done < avail {
            let cur = offset + done as u64;
            let lb = (cur / bs_u64) as u32;
            let blk_off = (cur % bs_u64) as usize;
            let remain = avail - done;
            let blocks_needed = ((remain + blk_off + bs - 1) / bs).min(MAX_IO_RUN_BLOCKS) as u32;
            let blocks_to_eof =
                (((inode.size - (lb as u64) * bs_u64) + bs_u64 - 1) / bs_u64).min(MAX_IO_RUN_BLOCKS as u64) as u32;
            let want_blocks = if is_seq && ra_cap > blocks_needed {
                blocks_needed.max(ra_cap).min(blocks_to_eof)
            } else {
                blocks_needed
            };

            match lookup_extent_run(self, &inode, lb, want_blocks)? {
                Some((phys_start, run_len, false)) => {
                    let run_len = run_len as usize;
                    let mut idx = 0usize;
                    while idx < run_len && done < avail {
                        let phys = phys_start + idx as u64;
                        let in_off = if idx == 0 { blk_off } else { 0 };
                        // Zero-clone hot hit path: copy directly from dirty map or O(1) CLOCK cache.
                        if let Some(b) = self.meta_dirty.get(&phys) {
                            let chunk = (avail - done).min(bs - in_off);
                            dst[done..done + chunk].copy_from_slice(&b[in_off..in_off + chunk]);
                            done += chunk;
                            idx += 1;
                            continue;
                        }
                        if let Some(b) = self.data_dirty.get(&phys) {
                            let chunk = (avail - done).min(bs - in_off);
                            dst[done..done + chunk].copy_from_slice(&b[in_off..in_off + chunk]);
                            done += chunk;
                            idx += 1;
                            continue;
                        }
                        if let Some(blk) = self.clean_cache.get(phys) {
                            r20_core::perf::inc(&r20_core::perf::PERF.ext4_blk_hits);
                            let chunk = (avail - done).min(bs - in_off);
                            dst[done..done + chunk].copy_from_slice(&blk[in_off..in_off + chunk]);
                            done += chunk;
                            idx += 1;
                            continue;
                        }

                        // Batch all consecutive uncached blocks (including sequential readahead)
                        // in this extent into ONE single VirtIO-Blk request!
                        let max_by_bytes = (MAX_IO_RUN_BLOCKS * PAGE_SIZE / bs).max(1);
                        let mut miss_len = 1usize;
                        while idx + miss_len < run_len && miss_len < max_by_bytes {
                            let next_phys = phys_start + (idx + miss_len) as u64;
                            if self.meta_dirty.contains_key(&next_phys)
                                || self.data_dirty.contains_key(&next_phys)
                                || self.clean_cache.contains_key(next_phys)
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
                        r20_core::perf::add(&r20_core::perf::PERF.ext4_blk_misses, miss_len as u64);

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
        self.last_read_ino = ino;
        self.last_read_end_blk = ((offset + done as u64 + bs_u64 - 1) / bs_u64) as u32;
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
        let bs_usize = self.sb.block_size;
        let bs = bs_usize as u64;
        let pref_group = (ino - 1) / self.sb.inodes_per_group;
        let orig_end_blk = (inode.size + bs - 1) / bs;
        let mut inode_dirty = false;
        let mut done = 0usize;

        while done < src.len() {
            let cur = offset + done as u64;
            let lb = (cur / bs) as u32;
            let blk_off = (cur % bs) as usize;
            let rem = src.len() - done;

            // Fast multi-block contiguous append path: allocate up to 256 contiguous blocks in
            // ONE bitmap scan + ONE extent-tree insertion instead of N per-block allocations.
            if blk_off == 0 && (lb as u64) >= orig_end_blk && rem >= bs_usize {
                let want_blocks = (rem / bs_usize).min(MAX_IO_RUN_BLOCKS) as u16;
                if lookup_block(self, &inode, lb)?.is_none() {
                    let (phys_start, run_len) = self.alloc_blocks_run(pref_group, want_blocks)?;
                    insert_extent_run(self, &mut inode, lb, phys_start, run_len)?;
                    inode_dirty = true;
                    for k in 0..(run_len as usize) {
                        let s = done + k * bs_usize;
                        self.write_data_block(
                            phys_start + k as u64,
                            src[s..s + bs_usize].to_vec(),
                        );
                    }
                    done += (run_len as usize) * bs_usize;
                    continue;
                }
            }

            let chunk = rem.min(bs_usize - blk_off);

            match lookup_block(self, &inode, lb)? {
                Some((p, false)) => {
                    // Fast zero-alloc in-place overwrite when `p` is already in `data_dirty`.
                    if let Some(existing) = self.data_dirty.get_mut(&p) {
                        existing[blk_off..blk_off + chunk]
                            .copy_from_slice(&src[done..done + chunk]);
                    } else if blk_off == 0 && chunk == bs_usize {
                        self.write_data_block(p, src[done..done + bs_usize].to_vec());
                    } else {
                        let mut b = self.read_block(p)?;
                        b[blk_off..blk_off + chunk].copy_from_slice(&src[done..done + chunk]);
                        self.write_data_block(p, b);
                    }
                }
                Some((p, true)) => {
                    mark_extent_block_initialized(self, &mut inode, lb)?;
                    inode_dirty = true;
                    let blk = if blk_off == 0 && chunk == bs_usize {
                        src[done..done + bs_usize].to_vec()
                    } else {
                        let mut b = vec![0u8; bs_usize];
                        b[blk_off..blk_off + chunk].copy_from_slice(&src[done..done + chunk]);
                        b
                    };
                    self.write_data_block(p, blk);
                }
                None => {
                    let p = self.alloc_block(pref_group)?;
                    insert_extent_block(self, &mut inode, lb, p)?;
                    inode_dirty = true;
                    let blk = if blk_off == 0 && chunk == bs_usize {
                        src[done..done + bs_usize].to_vec()
                    } else {
                        let mut b = vec![0u8; bs_usize];
                        b[blk_off..blk_off + chunk].copy_from_slice(&src[done..done + chunk]);
                        b
                    };
                    self.write_data_block(p, blk);
                }
            }
            done += chunk;
        }

        if end > inode.size {
            inode.size = end;
            inode_dirty = true;
        }
        if inode_dirty {
            self.write_inode(&mut inode)?;
        }

        // Keep shared mmap page cache coherent with explicit `write()`/`pwrite()`.
        if update_mmap && !self.mmap_cache.is_empty() {
            let start_page = offset / PAGE_SIZE as u64;
            let end_page = (end - 1) / PAGE_SIZE as u64;
            for p in start_page..=end_page {
                if let Some(frame) = self.mmap_cache.peek((ino, p)) {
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
                if let Some(frame) = self.mmap_cache.peek((ino, last_page)) {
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
            if inode.links_count == 0 && open_cnt > 0 {
                self.unlinked_open.insert(inode.ino);
            }
            self.write_inode(&mut inode)?;
            return Ok(());
        }
        self.unlinked_open.remove(&inode.ino);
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
    core: RwSpinLock<Ext4Core>,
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
        let (max_clean_blocks, max_mmap_pages, dirty_flush_threshold) = if total_frames >= 524_288 {
            // >= 2 GiB RAM: 192 MiB block cache + 256 MiB mmap cache (65,536 * 56 B = 3.5 MiB < 4 MiB
            // Buddy MAX_ORDER contiguous allocation ceiling) + 64 MiB dirty writeback window.
            (49_152, 65_536, 16_384)
        } else if total_frames >= 262_144 {
            // >= 1 GiB RAM: 96 MiB block cache + 192 MiB mmap cache + 32 MiB dirty window.
            (24_576, 49_152, 8_192)
        } else if total_frames >= 65_536 {
            // >= 256 MiB RAM: 32 MiB block cache + 32 MiB mmap page cache + 8 MiB dirty window
            (8_192, 8_192, DIRTY_FLUSH_THRESHOLD_BLOCKS)
        } else {
            (
                DEFAULT_CLEAN_CACHE_BLOCKS,
                DEFAULT_MMAP_CACHE_PAGES,
                DIRTY_FLUSH_THRESHOLD_BLOCKS,
            )
        };

        let dev_id = NEXT_EXT4_DEV.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Self {
            dev_id,
            core: RwSpinLock::with_rank(
                Ext4Core {
                    dev,
                    sb,
                    groups,
                    data_dirty: BTreeMap::new(),
                    meta_dirty: BTreeMap::new(),
                    clean_cache: ClockCache::new(max_clean_blocks),
                    max_clean_blocks,
                    mmap_cache: ClockCache::new(max_mmap_pages),
                    mmap_writable: BTreeSet::new(),
                    inode_cache: BTreeMap::new(),
                    open_counts: BTreeMap::new(),
                    unlinked_open: BTreeSet::new(),
                    dirty_dir_tails: BTreeMap::new(),
                    sb_dirty: false,
                    dirty_groups: vec![false; ngroups],
                    dirty_bbm_csum: vec![false; ngroups],
                    dirty_ibm_csum: vec![false; ngroups],
                    next_blk_hint: vec![0; ngroups],
                    next_ino_hint: vec![0; ngroups],
                    dirty_flush_threshold,
                    last_read_ino: 0,
                    last_read_end_blk: 0,
                    last_mmap_ino: 0,
                    last_mmap_end_page: 0,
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
        let mut core = self.core.write();
        core.flush_mmap_writable()?;
        core.flush_ordered()?;
        core.dev.flush()
    }

    /// Return real ext4 filesystem statistics (`statfs`).
    pub fn statfs_info(&self) -> KStatFs {
        let core = self.core.read();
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
        self.core.read().sb.clone()
    }

    /// Verify checksums on superblock, all group descriptors, and block/inode bitmaps.
    pub fn verify_metadata_checksums(&self) -> SysResult<()> {
        let mut core = self.core.write();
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
        let mut core = self.core.write();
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
        {
            let core = self.fs.core.read();
            if let Some(dir_inode) = core.inode_cache.get(&self.ino) {
                if let Some(res) = dir_lookup_ro(&core, dir_inode, name) {
                    return res.map(|child_ino| self.make_child(child_ino));
                }
            }
        }
        let mut core = self.fs.core.write();
        let dir_inode = core.read_inode(self.ino)?;
        let child_ino = dir_lookup(&mut core, &dir_inode, name)?;
        Ok(self.make_child(child_ino))
    }

    fn create(&self, name: &str, mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(Errno::EINVAL);
        }
        let (uid, gid) = current_uid_gid();
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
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

        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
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
        {
            let core = self.fs.core.read();
            if let Some(inode) = core.inode_cache.get(&self.ino) {
                if !inode.is_symlink() {
                    return Err(Errno::EINVAL);
                }
                if inode.is_fast_symlink(core.sb.block_size) {
                    let len = (inode.size as usize).min(60);
                    let s = core::str::from_utf8(&inode.block[..len]).map_err(|_| Errno::EIO)?;
                    return Ok(String::from(s));
                }
            }
        }
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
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
            let mut core = self.fs.core.write();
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
        let cached = self.fs.core.read().try_stat_ro(self.ino, self.fs.dev_id);
        if let Some(st) = cached {
            return Ok(st);
        }
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
        let mut inode = core.read_inode(self.ino)?;
        let ftype = (inode.mode as u32) & FileMode::S_IFMT;
        inode.mode = (ftype | mode.permissions()) as u16;
        core.write_inode(&mut inode)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn chown(&self, uid: u32, gid: u32) -> SysResult<()> {
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
        core.truncate_inode(self.ino, len)?;
        core.maybe_flush_dirty()?;
        Ok(())
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut core = self.fs.core.write();
        let dir_inode = core.read_inode(self.ino)?;
        dir_readdir(&mut core, &dir_inode)
    }

    fn read_page(&self, page_index: u64, buf: &mut [u8]) -> SysResult<usize> {
        let offset = page_index
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        let cached = self.fs.core.read().try_read_file_bytes_ro(self.ino, offset, buf);
        if let Some(res) = cached {
            return res;
        }
        self.fs.core.write().read_file_bytes(self.ino, offset, buf)
    }

    fn write_page(&self, page_index: u64, buf: &[u8]) -> SysResult<usize> {
        let offset = page_index
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        let mut core = self.fs.core.write();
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
        let mut core = self.fs.core.write();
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
        if remaining == 0 && core.unlinked_open.remove(&self.ino) {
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
        let cached = self.fs.core.read().try_read_file_bytes_ro(self.ino, off, buf);
        let n = match cached {
            Some(res) => res?,
            None => self.fs.core.write().read_file_bytes(self.ino, off, buf)?,
        };
        self.offset.store(off + n as u64, Ordering::Release);
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EBADF);
        }
        let mut core = self.fs.core.write();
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
        let cached = self.fs.core.read().try_read_file_bytes_ro(self.ino, offset, buf);
        if let Some(res) = cached {
            return res;
        }
        self.fs.core.write().read_file_bytes(self.ino, offset, buf)
    }

    fn pwrite(&self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EBADF);
        }
        let mut core = self.fs.core.write();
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
        if !writable {
            let cached = self.fs.core.read().try_mmap_frame_ro(self.ino, page_offset);
            if let Some(frame) = cached {
                r20_core::perf::inc(&r20_core::perf::PERF.ext4_mmap_hits);
                return Ok(frame);
            }
        }
        self.fs
            .core
            .write()
            .get_or_load_mmap_frame(self.ino, page_offset, writable)
    }

    fn try_cached_mmap_frames(&self, start_page: u64, out: &mut [Option<FrameRef>]) -> usize {
        let writable = OpenFlags(self.flags.load(Ordering::Relaxed)).is_writable();
        if !writable {
            return self
                .fs
                .core
                .read()
                .try_cached_mmap_frames_ro(self.ino, start_page, out);
        }
        self.fs
            .core
            .write()
            .try_cached_mmap_frames(self.ino, start_page, writable, out)
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let size = {
            let ro = self.fs.core.read();
            ro.inode_cache.get(&self.ino).map(|i| i.size as i64)
        };
        let size = match size {
            Some(s) => s,
            None => self.fs.core.write().read_inode(self.ino)?.size as i64,
        };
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
        let mut core = self.fs.core.write();
        core.flush_mmap_writable_for_inode(self.ino)?;
        core.flush_ordered()
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EINVAL);
        }
        let mut core = self.fs.core.write();
        core.truncate_inode(self.ino, len)?;
        core.maybe_flush_dirty()
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut core = self.fs.core.write();
        let inode = core.read_inode(self.ino)?;
        dir_readdir(&mut core, &inode)
    }

    fn read_dents(&self, offset: &mut u64, out: &mut [u8]) -> SysResult<usize> {
        {
            let core = self.fs.core.read();
            if let Some(inode) = core.inode_cache.get(&self.ino) {
                if let Some(res) = dir_read_dents_ro(&core, inode, offset, out) {
                    return res;
                }
            }
        }
        let mut core = self.fs.core.write();
        let inode = core.read_inode(self.ino)?;
        dir_read_dents(&mut core, &inode, offset, out)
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
