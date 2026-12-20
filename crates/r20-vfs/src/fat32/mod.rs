//! Pure-Rust read-write FAT32 filesystem driver over `Arc<dyn BlockDevice>`.
//!
//! Features:
//! - BPB & FSInfo parsing and maintenance
//! - Multi-FAT 28-bit cluster chain management (read/write/alloc/free)
//! - Full 8.3 short name and VFAT UTF-16LE Long File Name (LFN) read/write codec
//! - Case-insensitive lookup, full file & directory read/write/create/truncate/mkdir/unlink/rmdir/rename

pub mod bpb;
pub mod dir;
pub mod fat;
pub mod lfn;

use alloc::collections::BTreeMap;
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
use r20_core::sync::{LockRank, PollEvents, SpinLock};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{
    Dirent, FileMode, FileOps, InodeId, InodeOps, KStat, KStatFs, OpenFlags, SeekFrom, DT_DIR,
    DT_REG,
};

use crate::frame_buf::{alloc_page_frame, write_frame_bytes};
use crate::mount::{MountedFsOps, MSDOS_SUPER_MAGIC};

use self::bpb::{Fat32Bpb, Fat32FsInfo};
use self::dir::{
    create_entry, delete_entry_slots, find_entry, init_subdir_cluster, scan_dir, update_short_slot,
    FatDirEntry,
};
use self::fat::{alloc_cluster, cluster_chain, free_chain, write_fat, FAT32_EOC_MARK};
use self::lfn::{ATTR_ARCHIVE, ATTR_DIRECTORY};

static NEXT_FAT32_DEV: AtomicU64 = AtomicU64::new(2000);
const FAT32_ROOT_INO: InodeId = 1;
const MAX_CLEAN_SECTORS: usize = 512;

/// In-memory handle metadata mapping a stable `InodeId` to its FAT32 directory slot.
#[derive(Clone, Debug)]
struct FatNodeMeta {
    parent_cluster: u32,
    lfn_start_slot: usize,
    short_slot: usize,
    first_cluster: u32,
    size: u32,
    attr: u8,
    is_root: bool,
}

impl FatNodeMeta {
    #[inline]
    fn is_dir(&self) -> bool {
        self.is_root || (self.attr & ATTR_DIRECTORY) != 0
    }
}

/// Mutable FAT32 state protected by an internal [`SpinLock`].
pub struct Fat32Core {
    pub(crate) dev: Arc<dyn BlockDevice>,
    pub(crate) bpb: Fat32Bpb,
    pub(crate) fsinfo: Fat32FsInfo,
    pub(crate) fsinfo_dirty: bool,
    dirty_sectors: BTreeMap<u64, Vec<u8>>,
    clean_sectors: BTreeMap<u64, Vec<u8>>,
    next_ino: u64,
    nodes: BTreeMap<InodeId, FatNodeMeta>,
    /// Lookup index `(parent_cluster, short_slot) -> InodeId`.
    slot_to_ino: BTreeMap<(u32, usize), InodeId>,
}

impl Fat32Core {
    fn raw_read_sector(dev: &dyn BlockDevice, sector: u64, bps: usize) -> SysResult<Vec<u8>> {
        let dev_bs = dev.block_size();
        if dev_bs == 0 || bps % dev_bs != 0 {
            return Err(Errno::EIO);
        }
        let lba = sector.checked_mul((bps / dev_bs) as u64).ok_or(Errno::EIO)?;
        let mut buf = vec![0u8; bps];
        let n = dev.read_blocks(lba, &mut buf)?;
        if n != bps {
            return Err(Errno::EIO);
        }
        Ok(buf)
    }

    fn raw_write_sector(dev: &dyn BlockDevice, sector: u64, bps: usize, data: &[u8]) -> SysResult<()> {
        let dev_bs = dev.block_size();
        if dev_bs == 0 || bps % dev_bs != 0 || data.len() != bps {
            return Err(Errno::EIO);
        }
        let lba = sector.checked_mul((bps / dev_bs) as u64).ok_or(Errno::EIO)?;
        let n = dev.write_blocks(lba, data)?;
        if n != bps {
            return Err(Errno::EIO);
        }
        Ok(())
    }

    pub fn read_sector(&mut self, sector: u64) -> SysResult<Vec<u8>> {
        if sector >= self.bpb.total_sectors as u64 {
            return Err(Errno::EIO);
        }
        if let Some(s) = self.dirty_sectors.get(&sector) {
            return Ok(s.clone());
        }
        if let Some(s) = self.clean_sectors.get(&sector) {
            return Ok(s.clone());
        }
        let data = Self::raw_read_sector(self.dev.as_ref(), sector, self.bpb.bytes_per_sector as usize)?;
        if self.clean_sectors.len() >= MAX_CLEAN_SECTORS {
            if let Some(&first) = self.clean_sectors.keys().next() {
                self.clean_sectors.remove(&first);
            }
        }
        self.clean_sectors.insert(sector, data.clone());
        Ok(data)
    }

    pub fn write_sector(&mut self, sector: u64, data: Vec<u8>) {
        self.clean_sectors.remove(&sector);
        self.dirty_sectors.insert(sector, data);
    }

    pub fn read_cluster(&mut self, cluster: u32) -> SysResult<Vec<u8>> {
        let byte_off = self.bpb.cluster_byte_offset(cluster)?;
        let bps = self.bpb.bytes_per_sector as u64;
        let first_sec = byte_off / bps;
        let spc = self.bpb.sectors_per_cluster as u64;
        let mut out = Vec::with_capacity(self.bpb.cluster_size);
        for i in 0..spc {
            let sec = self.read_sector(first_sec + i)?;
            out.extend_from_slice(&sec);
        }
        Ok(out)
    }

    pub fn write_cluster(&mut self, cluster: u32, data: &[u8]) -> SysResult<()> {
        if data.len() != self.bpb.cluster_size {
            return Err(Errno::EINVAL);
        }
        let byte_off = self.bpb.cluster_byte_offset(cluster)?;
        let bps = self.bpb.bytes_per_sector as usize;
        let first_sec = byte_off / bps as u64;
        for i in 0..(self.bpb.sectors_per_cluster as usize) {
            let sec_data = data[i * bps..(i + 1) * bps].to_vec();
            self.write_sector(first_sec + i as u64, sec_data);
        }
        Ok(())
    }

    /// Flush all dirty sectors and updated FSInfo to the underlying block device.
    pub fn flush(&mut self) -> SysResult<()> {
        if self.fsinfo_dirty && self.fsinfo.valid && self.bpb.fsinfo_sector > 0 {
            let sec_idx = self.bpb.fsinfo_sector as u64;
            let mut sec = self.read_sector(sec_idx)?;
            self.fsinfo.update_sector(&mut sec);
            self.write_sector(sec_idx, sec);
            self.fsinfo_dirty = false;
        }
        if !self.dirty_sectors.is_empty() {
            let bps = self.bpb.bytes_per_sector as usize;
            let pending = core::mem::take(&mut self.dirty_sectors);
            for (sec, data) in pending {
                Self::raw_write_sector(self.dev.as_ref(), sec, bps, &data)?;
                if self.clean_sectors.len() < MAX_CLEAN_SECTORS {
                    self.clean_sectors.insert(sec, data);
                }
            }
            self.dev.flush()?;
        }
        Ok(())
    }

    fn register_or_update_node(&mut self, parent_cluster: u32, entry: &FatDirEntry) -> InodeId {
        if let Some(&ino) = self.slot_to_ino.get(&(parent_cluster, entry.short_slot)) {
            if let Some(meta) = self.nodes.get_mut(&ino) {
                meta.lfn_start_slot = entry.lfn_start_slot;
                meta.first_cluster = entry.first_cluster;
                meta.size = entry.size;
                meta.attr = entry.attr;
            }
            return ino;
        }
        let ino = self.next_ino;
        self.next_ino += 1;
        self.slot_to_ino.insert((parent_cluster, entry.short_slot), ino);
        self.nodes.insert(
            ino,
            FatNodeMeta {
                parent_cluster,
                lfn_start_slot: entry.lfn_start_slot,
                short_slot: entry.short_slot,
                first_cluster: entry.first_cluster,
                size: entry.size,
                attr: entry.attr,
                is_root: false,
            },
        );
        ino
    }

    fn get_node(&self, ino: InodeId) -> SysResult<FatNodeMeta> {
        self.nodes.get(&ino).cloned().ok_or(Errno::ENOENT)
    }

    fn read_file_bytes(&mut self, ino: InodeId, offset: u64, dst: &mut [u8]) -> SysResult<usize> {
        let meta = self.get_node(ino)?;
        if meta.is_dir() {
            return Err(Errno::EISDIR);
        }
        let size = meta.size as u64;
        if offset >= size || dst.is_empty() || meta.first_cluster < 2 {
            return Ok(0);
        }
        let avail = (size - offset).min(dst.len() as u64) as usize;
        let chain = cluster_chain(self, meta.first_cluster)?;
        let cs = self.bpb.cluster_size;
        let mut done = 0usize;

        while done < avail {
            let cur = (offset + done as u64) as usize;
            let ci = cur / cs;
            let off = cur % cs;
            let chunk = (avail - done).min(cs - off);
            let clus = *chain.get(ci).ok_or(Errno::EIO)?;
            let data = self.read_cluster(clus)?;
            dst[done..done + chunk].copy_from_slice(&data[off..off + chunk]);
            done += chunk;
        }
        Ok(done)
    }

    fn write_file_bytes(&mut self, ino: InodeId, offset: u64, src: &[u8]) -> SysResult<usize> {
        if src.is_empty() {
            return Ok(0);
        }
        let mut meta = self.get_node(ino)?;
        if meta.is_dir() {
            return Err(Errno::EISDIR);
        }
        let end = offset.checked_add(src.len() as u64).ok_or(Errno::EFBIG)?;
        if end > u32::MAX as u64 {
            return Err(Errno::EFBIG);
        }
        let cs = self.bpb.cluster_size;
        let needed_clusters = ((end as usize) + cs - 1) / cs;

        let mut chain = if meta.first_cluster >= 2 {
            cluster_chain(self, meta.first_cluster)?
        } else {
            Vec::new()
        };

        while chain.len() < needed_clusters {
            let prev = chain.last().copied();
            let new_c = alloc_cluster(self, prev, true)?;
            if chain.is_empty() {
                meta.first_cluster = new_c;
            }
            chain.push(new_c);
        }

        let mut done = 0usize;
        while done < src.len() {
            let cur = (offset + done as u64) as usize;
            let ci = cur / cs;
            let off = cur % cs;
            let chunk = (src.len() - done).min(cs - off);
            let clus = chain[ci];
            let mut data = if off == 0 && chunk == cs {
                vec![0u8; cs]
            } else {
                self.read_cluster(clus)?
            };
            data[off..off + chunk].copy_from_slice(&src[done..done + chunk]);
            self.write_cluster(clus, &data)?;
            done += chunk;
        }

        if end as u32 > meta.size {
            meta.size = end as u32;
        }
        update_short_slot(
            self,
            meta.parent_cluster,
            meta.short_slot,
            meta.first_cluster,
            meta.size,
            meta.attr,
        )?;
        self.nodes.insert(ino, meta);
        self.flush()?;
        Ok(done)
    }

    fn truncate_file(&mut self, ino: InodeId, new_len: u64) -> SysResult<()> {
        let mut meta = self.get_node(ino)?;
        if meta.is_dir() {
            return Err(Errno::EISDIR);
        }
        if new_len > u32::MAX as u64 {
            return Err(Errno::EFBIG);
        }
        let cs = self.bpb.cluster_size;
        let target = new_len as usize;
        let keep_clusters = if target == 0 { 0 } else { (target + cs - 1) / cs };

        let mut chain = if meta.first_cluster >= 2 {
            cluster_chain(self, meta.first_cluster)?
        } else {
            Vec::new()
        };

        let old_size = meta.size as u64;
        if keep_clusters < chain.len() {
            if keep_clusters == 0 {
                free_chain(self, meta.first_cluster)?;
                meta.first_cluster = 0;
            } else {
                let tail_start = chain[keep_clusters];
                let new_last = chain[keep_clusters - 1];
                write_fat(self, new_last, FAT32_EOC_MARK)?;
                free_chain(self, tail_start)?;
            }
        } else if keep_clusters > chain.len() {
            while chain.len() < keep_clusters {
                let prev = chain.last().copied();
                let new_c = alloc_cluster(self, prev, true)?;
                if chain.is_empty() {
                    meta.first_cluster = new_c;
                }
                chain.push(new_c);
            }
        }

        // Zero trailing bytes inside the last retained cluster whenever shrinking, including
        // same-cluster shrinks (`keep_clusters == chain.len()`), so future extension reads zeroes.
        if new_len < old_size && keep_clusters > 0 {
            let rem = target % cs;
            if rem != 0 {
                let last_c = chain[keep_clusters - 1];
                let mut buf = self.read_cluster(last_c)?;
                buf[rem..].fill(0);
                self.write_cluster(last_c, &buf)?;
            }
        }

        meta.size = new_len as u32;
        update_short_slot(
            self,
            meta.parent_cluster,
            meta.short_slot,
            meta.first_cluster,
            meta.size,
            meta.attr,
        )?;
        self.nodes.insert(ino, meta);
        self.flush()?;
        Ok(())
    }
}

/// Mounted pure-Rust FAT32 filesystem instance.
pub struct Fat32Fs {
    dev_id: u64,
    core: SpinLock<Fat32Core>,
}

impl Fat32Fs {
    /// Mount a FAT32 volume from `dev`.
    pub fn mount(dev: Arc<dyn BlockDevice>) -> SysResult<Arc<Self>> {
        let sector0 = Fat32Core::raw_read_sector(dev.as_ref(), 0, 512)?;
        let bpb = Fat32Bpb::parse(&sector0)?;

        let fsinfo = if bpb.fsinfo_sector > 0 && bpb.fsinfo_sector < bpb.reserved_sectors {
            let fi_sec = Fat32Core::raw_read_sector(
                dev.as_ref(),
                bpb.fsinfo_sector as u64,
                bpb.bytes_per_sector as usize,
            )?;
            Fat32FsInfo::parse(&fi_sec)
        } else {
            Fat32FsInfo {
                valid: false,
                free_count: 0xFFFF_FFFF,
                next_free: 2,
            }
        };

        let mut nodes = BTreeMap::new();
        nodes.insert(
            FAT32_ROOT_INO,
            FatNodeMeta {
                parent_cluster: bpb.root_cluster,
                lfn_start_slot: 0,
                short_slot: 0,
                first_cluster: bpb.root_cluster,
                size: 0,
                attr: ATTR_DIRECTORY,
                is_root: true,
            },
        );

        let dev_id = NEXT_FAT32_DEV.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Self {
            dev_id,
            core: SpinLock::with_rank(
                Fat32Core {
                    dev,
                    bpb,
                    fsinfo,
                    fsinfo_dirty: false,
                    dirty_sectors: BTreeMap::new(),
                    clean_sectors: BTreeMap::new(),
                    next_ino: FAT32_ROOT_INO + 1,
                    nodes,
                    slot_to_ino: BTreeMap::new(),
                },
                LockRank::Inode,
            ),
        }))
    }

    pub fn root(self: &Arc<Self>) -> Arc<dyn InodeOps> {
        Arc::new(Fat32Inode {
            fs: Arc::clone(self),
            ino: FAT32_ROOT_INO,
        })
    }

    pub fn sync(&self) -> SysResult<()> {
        self.core.lock().flush()
    }

    pub fn bpb(&self) -> Fat32Bpb {
        self.core.lock().bpb.clone()
    }

    /// Return FAT32 filesystem statistics (`statfs`).
    pub fn statfs_info(&self) -> KStatFs {
        let core = self.core.lock();
        let cs = core.bpb.cluster_size as u64;
        let total = core.bpb.total_clusters as u64;
        let free = if core.fsinfo.valid && core.fsinfo.free_count != 0xFFFF_FFFF {
            (core.fsinfo.free_count as u64).min(total)
        } else {
            total / 2
        };
        KStatFs {
            f_type: MSDOS_SUPER_MAGIC,
            f_bsize: cs,
            f_blocks: total,
            f_bfree: free,
            f_bavail: free,
            f_files: 0,
            f_ffree: 0,
            f_namelen: 255,
            f_frsize: cs,
            f_flags: 0,
        }
    }
}

impl MountedFsOps for Fat32Fs {
    fn sync(&self) -> SysResult<()> {
        Fat32Fs::sync(self)
    }

    fn statfs(&self) -> SysResult<KStatFs> {
        Ok(self.statfs_info())
    }
}

/// VFS inode handle for a FAT32 file or directory.
pub struct Fat32Inode {
    fs: Arc<Fat32Fs>,
    ino: InodeId,
}

impl Fat32Inode {
    fn child(&self, ino: InodeId) -> Arc<dyn InodeOps> {
        Arc::new(Self {
            fs: Arc::clone(&self.fs),
            ino,
        })
    }
}

impl InodeOps for Fat32Inode {
    fn ino(&self) -> InodeId {
        self.ino
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        let mut core = self.fs.core.lock();
        let dir_meta = core.get_node(self.ino)?;
        if !dir_meta.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        if name == "." {
            return Ok(self.child(self.ino));
        }
        if name == ".." {
            if dir_meta.is_root {
                return Ok(self.child(FAT32_ROOT_INO));
            }
            if dir_meta.parent_cluster == core.bpb.root_cluster {
                return Ok(self.child(FAT32_ROOT_INO));
            }
            // Look up parent inode by its cluster if tracked.
            if let Some((&p_ino, _)) = core
                .nodes
                .iter()
                .find(|(_, m)| m.is_dir() && m.first_cluster == dir_meta.parent_cluster)
            {
                return Ok(self.child(p_ino));
            }
            return Ok(self.child(FAT32_ROOT_INO));
        }

        let entry = find_entry(&mut core, dir_meta.first_cluster, name)?;
        let child_ino = core.register_or_update_node(dir_meta.first_cluster, &entry);
        Ok(self.child(child_ino))
    }

    fn create(&self, name: &str, _mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        let mut core = self.fs.core.lock();
        let dir_meta = core.get_node(self.ino)?;
        if !dir_meta.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let entry = create_entry(&mut core, dir_meta.first_cluster, name, ATTR_ARCHIVE, 0, 0)?;
        let child_ino = core.register_or_update_node(dir_meta.first_cluster, &entry);
        core.flush()?;
        Ok(self.child(child_ino))
    }

    fn mkdir(&self, name: &str, _mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        let mut core = self.fs.core.lock();
        let dir_meta = core.get_node(self.ino)?;
        if !dir_meta.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        if find_entry(&mut core, dir_meta.first_cluster, name).is_ok() {
            return Err(Errno::EEXIST);
        }
        let new_clus = alloc_cluster(&mut core, None, true)?;
        init_subdir_cluster(&mut core, new_clus, dir_meta.first_cluster)?;
        let entry = create_entry(
            &mut core,
            dir_meta.first_cluster,
            name,
            ATTR_DIRECTORY,
            new_clus,
            0,
        )?;
        let child_ino = core.register_or_update_node(dir_meta.first_cluster, &entry);
        core.flush()?;
        Ok(self.child(child_ino))
    }

    fn unlink(&self, name: &str) -> SysResult<()> {
        let mut core = self.fs.core.lock();
        let dir_meta = core.get_node(self.ino)?;
        if !dir_meta.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let entry = find_entry(&mut core, dir_meta.first_cluster, name)?;
        if entry.is_dir() {
            return Err(Errno::EISDIR);
        }
        delete_entry_slots(
            &mut core,
            dir_meta.first_cluster,
            entry.lfn_start_slot,
            entry.short_slot,
        )?;
        if entry.first_cluster >= 2 {
            free_chain(&mut core, entry.first_cluster)?;
        }
        if let Some(old_ino) = core
            .slot_to_ino
            .remove(&(dir_meta.first_cluster, entry.short_slot))
        {
            core.nodes.remove(&old_ino);
        }
        core.flush()?;
        Ok(())
    }

    fn rmdir(&self, name: &str) -> SysResult<()> {
        if name == "." || name == ".." {
            return Err(Errno::EINVAL);
        }
        let mut core = self.fs.core.lock();
        let dir_meta = core.get_node(self.ino)?;
        if !dir_meta.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let entry = find_entry(&mut core, dir_meta.first_cluster, name)?;
        if !entry.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let children = scan_dir(&mut core, entry.first_cluster)?;
        if children.iter().any(|c| c.name != "." && c.name != "..") {
            return Err(Errno::ENOTEMPTY);
        }
        delete_entry_slots(
            &mut core,
            dir_meta.first_cluster,
            entry.lfn_start_slot,
            entry.short_slot,
        )?;
        if entry.first_cluster >= 2 {
            free_chain(&mut core, entry.first_cluster)?;
        }
        if let Some(old_ino) = core
            .slot_to_ino
            .remove(&(dir_meta.first_cluster, entry.short_slot))
        {
            core.nodes.remove(&old_ino);
        }
        core.flush()?;
        Ok(())
    }

    fn rename(
        &self,
        old_name: &str,
        new_dir: &Arc<dyn InodeOps>,
        new_name: &str,
    ) -> SysResult<()> {
        let new_stat = new_dir.stat()?;
        if new_stat.st_dev != self.fs.dev_id {
            return Err(Errno::EXDEV);
        }
        let mut core = self.fs.core.lock();
        let src_dir = core.get_node(self.ino)?;
        let dst_dir = core.get_node(new_stat.st_ino)?;
        if !src_dir.is_dir() || !dst_dir.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let src_entry = find_entry(&mut core, src_dir.first_cluster, old_name)?;
        if src_dir.first_cluster == dst_dir.first_cluster
            && lfn::fat_name_eq(&src_entry.name, new_name)
        {
            return Ok(());
        }

        // Prevent moving a directory into itself or one of its own descendants.
        if src_entry.is_dir() && src_entry.first_cluster >= 2 {
            let mut cur_c = dst_dir.first_cluster;
            let mut hops = 0usize;
            while cur_c != core.bpb.root_cluster && cur_c >= 2 && hops < 1024 {
                if cur_c == src_entry.first_cluster {
                    return Err(Errno::EINVAL);
                }
                match find_entry(&mut core, cur_c, "..") {
                    Ok(dd) => {
                        cur_c = if dd.first_cluster == 0 {
                            core.bpb.root_cluster
                        } else {
                            dd.first_cluster
                        };
                    }
                    Err(_) => break,
                }
                hops += 1;
            }
        }

        // Remove existing destination if present (following POSIX replace semantics).
        if let Ok(dst_existing) = find_entry(&mut core, dst_dir.first_cluster, new_name) {
            if src_entry.is_dir() && !dst_existing.is_dir() {
                return Err(Errno::ENOTDIR);
            }
            if !src_entry.is_dir() && dst_existing.is_dir() {
                return Err(Errno::EISDIR);
            }
            if dst_existing.is_dir() {
                let kids = scan_dir(&mut core, dst_existing.first_cluster)?;
                if kids.iter().any(|c| c.name != "." && c.name != "..") {
                    return Err(Errno::ENOTEMPTY);
                }
            }
            delete_entry_slots(
                &mut core,
                dst_dir.first_cluster,
                dst_existing.lfn_start_slot,
                dst_existing.short_slot,
            )?;
            if dst_existing.first_cluster >= 2 {
                free_chain(&mut core, dst_existing.first_cluster)?;
            }
            if let Some(old_dst_ino) = core
                .slot_to_ino
                .remove(&(dst_dir.first_cluster, dst_existing.short_slot))
            {
                core.nodes.remove(&old_dst_ino);
            }
        }

        // Create new directory entry referencing the same cluster chain & size.
        let created = create_entry(
            &mut core,
            dst_dir.first_cluster,
            new_name,
            src_entry.attr,
            src_entry.first_cluster,
            src_entry.size,
        )?;
        // Delete old directory entry slots.
        delete_entry_slots(
            &mut core,
            src_dir.first_cluster,
            src_entry.lfn_start_slot,
            src_entry.short_slot,
        )?;

        // Update ".." inside moved directory if moved across directories.
        if src_entry.is_dir() && src_dir.first_cluster != dst_dir.first_cluster {
            if let Ok(dotdot) = find_entry(&mut core, src_entry.first_cluster, "..") {
                let parent_val = if dst_dir.first_cluster == core.bpb.root_cluster {
                    0
                } else {
                    dst_dir.first_cluster
                };
                update_short_slot(
                    &mut core,
                    src_entry.first_cluster,
                    dotdot.short_slot,
                    parent_val,
                    0,
                    ATTR_DIRECTORY,
                )?;
            }
        }

        // Preserve stable InodeId mapping if already tracked.
        if let Some(tracked_ino) = core
            .slot_to_ino
            .remove(&(src_dir.first_cluster, src_entry.short_slot))
        {
            core.slot_to_ino
                .insert((dst_dir.first_cluster, created.short_slot), tracked_ino);
            if let Some(meta) = core.nodes.get_mut(&tracked_ino) {
                meta.parent_cluster = dst_dir.first_cluster;
                meta.lfn_start_slot = created.lfn_start_slot;
                meta.short_slot = created.short_slot;
            }
        }

        core.flush()?;
        Ok(())
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        {
            let mut core = self.fs.core.lock();
            let meta = core.get_node(self.ino)?;
            if meta.is_dir() && flags.is_writable() {
                return Err(Errno::EISDIR);
            }
            if flags.contains(OpenFlags::O_TRUNC) && flags.is_writable() {
                core.truncate_file(self.ino, 0)?;
            }
        }
        Ok(Arc::new(Fat32File {
            fs: Arc::clone(&self.fs),
            ino: self.ino,
            offset: AtomicU64::new(0),
            flags: AtomicU32::new(flags.bits()),
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        let core = self.fs.core.lock();
        let meta = core.get_node(self.ino)?;
        let mode = if meta.is_dir() {
            FileMode::dir(0o755)
        } else {
            FileMode::reg(0o644)
        };
        let cs = core.bpb.cluster_size as i64;
        let blocks = ((meta.size as i64) + 511) / 512;
        Ok(KStat {
            st_dev: self.fs.dev_id,
            st_ino: self.ino,
            st_mode: mode.bits(),
            st_nlink: if meta.is_dir() { 2 } else { 1 },
            st_uid: 0,
            st_gid: 0,
            st_rdev: 0,
            st_size: meta.size as i64,
            st_blksize: cs,
            st_blocks: blocks,
            st_atime: Timespec::ZERO,
            st_mtime: Timespec::ZERO,
            st_ctime: Timespec::ZERO,
        })
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        self.fs.core.lock().truncate_file(self.ino, len)
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut core = self.fs.core.lock();
        let dir_meta = core.get_node(self.ino)?;
        if !dir_meta.is_dir() {
            return Err(Errno::ENOTDIR);
        }
        let entries = scan_dir(&mut core, dir_meta.first_cluster)?;
        let mut out = Vec::with_capacity(entries.len() + 2);
        let mut has_dot = false;
        let mut has_dotdot = false;
        for e in &entries {
            if e.name == "." {
                has_dot = true;
            } else if e.name == ".." {
                has_dotdot = true;
            }
            let ino = if e.name == "." {
                self.ino
            } else if e.name == ".." {
                FAT32_ROOT_INO
            } else {
                core.register_or_update_node(dir_meta.first_cluster, e)
            };
            out.push(Dirent {
                ino,
                file_type: if e.is_dir() { DT_DIR } else { DT_REG },
                name: e.name.clone(),
            });
        }
        if !has_dot {
            out.insert(
                0,
                Dirent {
                    ino: self.ino,
                    file_type: DT_DIR,
                    name: String::from("."),
                },
            );
        }
        if !has_dotdot {
            out.insert(
                1,
                Dirent {
                    ino: FAT32_ROOT_INO,
                    file_type: DT_DIR,
                    name: String::from(".."),
                },
            );
        }
        Ok(out)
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
        self.fs.core.lock().write_file_bytes(self.ino, offset, buf)
    }
}

/// Open file handle for a FAT32 file or directory.
pub struct Fat32File {
    fs: Arc<Fat32Fs>,
    ino: InodeId,
    offset: AtomicU64,
    flags: AtomicU32,
}

impl FileOps for Fat32File {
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
            core.get_node(self.ino)?.size as u64
        } else {
            self.offset.load(Ordering::Acquire)
        };
        let n = core.write_file_bytes(self.ino, off, buf)?;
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
        self.fs.core.lock().write_file_bytes(self.ino, offset, buf)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        events & (PollEvents::POLLIN | PollEvents::POLLOUT)
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        let byte_off = page_offset
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        let mut tmp = vec![0u8; PAGE_SIZE];
        let n = self
            .fs
            .core
            .lock()
            .read_file_bytes(self.ino, byte_off, &mut tmp)?;
        let frame = alloc_page_frame()?;
        if n > 0 {
            write_frame_bytes(&frame, 0, &tmp[..n])?;
        }
        Ok(frame)
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let size = self.fs.core.lock().get_node(self.ino)?.size as i64;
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
        Fat32Inode {
            fs: Arc::clone(&self.fs),
            ino: self.ino,
        }
        .stat()
    }

    fn sync(&self) -> SysResult<()> {
        self.fs.sync()
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EINVAL);
        }
        self.fs.core.lock().truncate_file(self.ino, len)
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        Fat32Inode {
            fs: Arc::clone(&self.fs),
            ino: self.ino,
        }
        .readdir()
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
