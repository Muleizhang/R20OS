//! Full read-write in-memory filesystem (`tmpfs`) backed by refcounted 4 KiB [`FrameRef`] pages.
//!
//! Supports regular files (sparse, truncatable, `mmap_frame`-capable), directories, symlinks,
//! hardlinks, device nodes, permissions, ownership, and deadlock-free cross-directory renames.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use r20_core::addr::PAGE_SIZE;
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::FrameRef;
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, RwSpinLock};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{
    Dirent, FileMode, FileOps, InodeId, InodeOps, KStat, KStatFs, OpenFlags, SeekFrom, DT_DIR,
};

use crate::frame_buf::{alloc_page_frame, read_frame_bytes, write_frame_bytes, zero_frame_bytes};
use crate::mount::{MountedFsOps, TMPFS_MAGIC};

/// Linux `setxattr` flags (`XATTR_CREATE`, `XATTR_REPLACE`).
pub const XATTR_CREATE: u32 = 1;
pub const XATTR_REPLACE: u32 = 2;
const XATTR_NAME_MAX: usize = 255;
const XATTR_SIZE_MAX: usize = 65536;

static NEXT_TMPFS_DEV: AtomicU64 = AtomicU64::new(100);

/// Read current realtime/monotonic timestamp if HAL timekeeping is active.
pub(crate) fn now_timespec() -> Timespec {
    if let Some(hal) = KernelServices::hal() {
        let vdso = KernelServices::vdso_data().read();
        let ticks = hal.ticks();
        let rt = vdso.read_realtime(ticks);
        if rt.tv_sec != 0 || rt.tv_nsec != 0 {
            return rt;
        }
        return vdso.read_monotonic(ticks);
    }
    Timespec::ZERO
}

/// Internal shared state of a `tmpfs` mount (holds only `Weak` inode references to avoid cycles).
struct TmpfsInner {
    dev_id: u64,
    next_ino: AtomicU64,
    inodes: RwSpinLock<BTreeMap<InodeId, Weak<TmpfsInode>>>,
}

impl TmpfsInner {
    fn alloc_ino(&self) -> InodeId {
        self.next_ino.fetch_add(1, Ordering::Relaxed)
    }

    fn register_inode(&self, inode: &Arc<TmpfsInode>) {
        self.inodes
            .write()
            .insert(inode.ino, Arc::downgrade(inode));
    }

    fn get_inode(&self, ino: InodeId) -> Option<Arc<TmpfsInode>> {
        self.inodes.read().get(&ino).and_then(|w| w.upgrade())
    }
}

/// A mounted `tmpfs` filesystem instance.
pub struct Tmpfs {
    inner: Arc<TmpfsInner>,
    root: Arc<TmpfsInode>,
}

impl Tmpfs {
    /// Create a new `tmpfs` filesystem with an empty root directory (`mode = 0o755`).
    pub fn new() -> Arc<Self> {
        Self::with_mode(0o755)
    }

    /// Create a new `tmpfs` filesystem with custom root directory permission bits.
    pub fn with_mode(perm: u32) -> Arc<Self> {
        let dev_id = NEXT_TMPFS_DEV.fetch_add(1, Ordering::Relaxed);
        let inner = Arc::new(TmpfsInner {
            dev_id,
            next_ino: AtomicU64::new(2),
            inodes: RwSpinLock::with_rank(BTreeMap::new(), LockRank::File),
        });
        let root = TmpfsInode::new_dir(Arc::clone(&inner), 1, FileMode::dir(perm), None);
        *root.parent.write() = Arc::downgrade(&root);
        inner.register_inode(&root);
        Arc::new(Self { inner, root })
    }

    /// Return the root directory inode as `Arc<TmpfsInode>`.
    pub fn root_inode(&self) -> Arc<TmpfsInode> {
        Arc::clone(&self.root)
    }

    /// Return the root directory inode as `Arc<dyn InodeOps>`.
    pub fn root(&self) -> Arc<dyn InodeOps> {
        self.root_inode()
    }

    #[inline]
    pub fn dev_id(&self) -> u64 {
        self.inner.dev_id
    }
}

impl MountedFsOps for Tmpfs {
    fn statfs(&self) -> SysResult<KStatFs> {
        let (total_blocks, free_blocks) = if let Some(fa) = KernelServices::frame_alloc() {
            let st = fa.stats();
            let total = (st.total_4k as u64 / 2).max(16384);
            let free = (st.free_4k as u64).min(total);
            (total, free)
        } else {
            (65536, 65536)
        };
        let used_inodes = self
            .inner
            .inodes
            .read()
            .values()
            .filter(|w| w.strong_count() > 0)
            .count() as u64;
        let total_inodes = 65536u64.max(used_inodes + 1024);
        Ok(KStatFs {
            f_type: TMPFS_MAGIC,
            f_bsize: PAGE_SIZE as u64,
            f_blocks: total_blocks,
            f_bfree: free_blocks,
            f_bavail: free_blocks,
            f_files: total_inodes,
            f_ffree: total_inodes.saturating_sub(used_inodes),
            f_namelen: 255,
            f_frsize: PAGE_SIZE as u64,
            f_flags: 0,
        })
    }
}

struct TmpfsMeta {
    mode: FileMode,
    uid: u32,
    gid: u32,
    nlink: u32,
    rdev: u64,
    atime: Timespec,
    mtime: Timespec,
    ctime: Timespec,
    xattrs: BTreeMap<String, Vec<u8>>,
}

struct TmpfsFileData {
    size: u64,
    pages: BTreeMap<u64, FrameRef>,
}

impl TmpfsFileData {
    const fn new() -> Self {
        Self {
            size: 0,
            pages: BTreeMap::new(),
        }
    }

    fn get_or_alloc_page(&mut self, page_idx: u64) -> SysResult<FrameRef> {
        if let Some(f) = self.pages.get(&page_idx) {
            return Ok(f.clone());
        }
        let frame = alloc_page_frame()?;
        self.pages.insert(page_idx, frame.clone());
        Ok(frame)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        if offset >= self.size || buf.is_empty() {
            return Ok(0);
        }
        let avail = (self.size - offset).min(buf.len() as u64) as usize;
        let mut done = 0usize;
        while done < avail {
            let cur = offset + done as u64;
            let page_idx = cur / PAGE_SIZE as u64;
            let page_off = (cur % PAGE_SIZE as u64) as usize;
            let chunk = (avail - done).min(PAGE_SIZE - page_off);
            if let Some(frame) = self.pages.get(&page_idx) {
                read_frame_bytes(frame, page_off, &mut buf[done..done + chunk])?;
            } else {
                // Sparse hole reads as zeroes.
                buf[done..done + chunk].fill(0);
            }
            done += chunk;
        }
        Ok(done)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let end = offset.checked_add(buf.len() as u64).ok_or(Errno::EFBIG)?;
        let mut done = 0usize;
        while done < buf.len() {
            let cur = offset + done as u64;
            let page_idx = cur / PAGE_SIZE as u64;
            let page_off = (cur % PAGE_SIZE as u64) as usize;
            let chunk = (buf.len() - done).min(PAGE_SIZE - page_off);
            let frame = self.get_or_alloc_page(page_idx)?;
            write_frame_bytes(&frame, page_off, &buf[done..done + chunk])?;
            done += chunk;
        }
        if end > self.size {
            self.size = end;
        }
        Ok(done)
    }

    fn truncate(&mut self, new_len: u64) -> SysResult<()> {
        if new_len < self.size {
            let first_drop_page = (new_len + PAGE_SIZE as u64 - 1) / PAGE_SIZE as u64;
            self.pages.split_off(&first_drop_page);
            let tail_off = (new_len % PAGE_SIZE as u64) as usize;
            if tail_off != 0 {
                let last_page = new_len / PAGE_SIZE as u64;
                if let Some(frame) = self.pages.get(&last_page) {
                    zero_frame_bytes(frame, tail_off, PAGE_SIZE - tail_off)?;
                }
            }
        }
        self.size = new_len;
        Ok(())
    }
}

enum TmpfsKind {
    File(RwSpinLock<TmpfsFileData>),
    Dir(RwSpinLock<BTreeMap<String, Arc<TmpfsInode>>>),
    Symlink(String),
    Special,
}

/// An inode belonging to a [`Tmpfs`] instance.
pub struct TmpfsInode {
    fs: Arc<TmpfsInner>,
    ino: InodeId,
    meta: RwSpinLock<TmpfsMeta>,
    parent: RwSpinLock<Weak<TmpfsInode>>,
    kind: TmpfsKind,
}

impl TmpfsInode {
    fn new_meta(mode: FileMode, nlink: u32, rdev: u64) -> TmpfsMeta {
        let now = now_timespec();
        let (uid, gid) = KernelServices::sched()
            .map(|s| (s.current_uid(), s.current_gid()))
            .unwrap_or((0, 0));
        TmpfsMeta {
            mode,
            uid,
            gid,
            nlink,
            rdev,
            atime: now,
            mtime: now,
            ctime: now,
            xattrs: BTreeMap::new(),
        }
    }

    fn new_dir(
        fs: Arc<TmpfsInner>,
        ino: InodeId,
        mode: FileMode,
        parent: Option<&Arc<TmpfsInode>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            fs,
            ino,
            meta: RwSpinLock::with_rank(Self::new_meta(mode, 2, 0), LockRank::Inode),
            parent: RwSpinLock::with_rank(
                parent.map(Arc::downgrade).unwrap_or_default(),
                LockRank::Inode,
            ),
            kind: TmpfsKind::Dir(RwSpinLock::with_rank(BTreeMap::new(), LockRank::Inode)),
        })
    }

    fn new_file(fs: Arc<TmpfsInner>, ino: InodeId, mode: FileMode) -> Arc<Self> {
        Arc::new(Self {
            fs,
            ino,
            meta: RwSpinLock::with_rank(Self::new_meta(mode, 1, 0), LockRank::Inode),
            parent: RwSpinLock::with_rank(Weak::new(), LockRank::Inode),
            kind: TmpfsKind::File(RwSpinLock::with_rank(TmpfsFileData::new(), LockRank::Inode)),
        })
    }

    fn new_symlink(fs: Arc<TmpfsInner>, ino: InodeId, target: &str) -> Arc<Self> {
        Arc::new(Self {
            fs,
            ino,
            meta: RwSpinLock::with_rank(
                Self::new_meta(FileMode::symlink(), 1, 0),
                LockRank::Inode,
            ),
            parent: RwSpinLock::with_rank(Weak::new(), LockRank::Inode),
            kind: TmpfsKind::Symlink(target.to_string()),
        })
    }

    fn new_special(fs: Arc<TmpfsInner>, ino: InodeId, mode: FileMode, rdev: u64) -> Arc<Self> {
        Arc::new(Self {
            fs,
            ino,
            meta: RwSpinLock::with_rank(Self::new_meta(mode, 1, rdev), LockRank::Inode),
            parent: RwSpinLock::with_rank(Weak::new(), LockRank::Inode),
            kind: TmpfsKind::Special,
        })
    }

    /// Create a device node or FIFO inside this directory (used by `mknod` and `initramfs`).
    pub fn mknod(&self, name: &str, mode: FileMode, rdev: u64) -> SysResult<Arc<TmpfsInode>> {
        validate_name(name)?;
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let mut map = entries.write();
        if map.contains_key(name) {
            return Err(Errno::EEXIST);
        }
        let ino = self.fs.alloc_ino();
        let node = Self::new_special(Arc::clone(&self.fs), ino, mode, rdev);
        self.fs.register_inode(&node);
        map.insert(name.to_string(), Arc::clone(&node));
        drop(map);
        self.touch_mtime();
        Ok(node)
    }

    /// Write raw bytes directly to a regular file inode at `offset` (convenience for `initramfs`).
    pub fn write_bytes(&self, offset: u64, data: &[u8]) -> SysResult<usize> {
        match &self.kind {
            TmpfsKind::File(f) => {
                let n = f.write().write_at(offset, data)?;
                self.touch_mtime();
                Ok(n)
            }
            TmpfsKind::Dir(_) => Err(Errno::EISDIR),
            _ => Err(Errno::EINVAL),
        }
    }

    /// Read raw bytes directly from a regular file inode at `offset`.
    pub fn read_bytes(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        match &self.kind {
            TmpfsKind::File(f) => f.read().read_at(offset, buf),
            TmpfsKind::Dir(_) => Err(Errno::EISDIR),
            _ => Err(Errno::EINVAL),
        }
    }

    fn read_dents_inner(&self, offset: &mut u64, out: &mut [u8]) -> SysResult<usize> {
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let parent_ino = self
            .parent
            .read()
            .upgrade()
            .map(|p| p.ino)
            .unwrap_or(self.ino);
        let map = entries.read();
        let mut idx = *offset as usize;
        let mut written = 0usize;

        let write_ent = |out: &mut [u8],
                         pos: &mut usize,
                         ino: u64,
                         next_idx: usize,
                         d_type: u8,
                         name: &[u8]|
         -> bool {
            let raw_len = 19usize.saturating_add(name.len()).saturating_add(1);
            let reclen = (raw_len + 7) & !7;
            if reclen > u16::MAX as usize || *pos + reclen > out.len() {
                return false;
            }
            let p = *pos;
            out[p..p + 8].copy_from_slice(&ino.to_le_bytes());
            out[p + 8..p + 16].copy_from_slice(&(next_idx as i64).to_le_bytes());
            out[p + 16..p + 18].copy_from_slice(&(reclen as u16).to_le_bytes());
            out[p + 18] = d_type;
            out[p + 19..p + 19 + name.len()].copy_from_slice(name);
            out[p + 19 + name.len()..p + reclen].fill(0);
            *pos = p + reclen;
            true
        };

        if idx == 0 {
            if !write_ent(out, &mut written, self.ino, 1, DT_DIR, b".") {
                return Err(Errno::EINVAL);
            }
            idx = 1;
        }
        if idx == 1 {
            if !write_ent(out, &mut written, parent_ino, 2, DT_DIR, b"..") {
                *offset = idx as u64;
                return if written == 0 { Err(Errno::EINVAL) } else { Ok(written) };
            }
            idx = 2;
        }
        let skip_n = idx.saturating_sub(2);
        for (name, child) in map.iter().skip(skip_n) {
            let d_type = child.meta.read().mode.to_d_type();
            if !write_ent(
                out,
                &mut written,
                child.ino,
                idx + 1,
                d_type,
                name.as_bytes(),
            ) {
                if written == 0 {
                    return Err(Errno::EINVAL);
                }
                break;
            }
            idx += 1;
        }
        *offset = idx as u64;
        Ok(written)
    }

    fn try_cached_mmap_frames_inner(
        &self,
        start_page: u64,
        out: &mut [Option<FrameRef>],
    ) -> usize {
        let TmpfsKind::File(ref f) = self.kind else {
            return 0;
        };
        let guard = f.read();
        let mut count = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(frame) = guard.pages.get(&(start_page + i as u64)) {
                *slot = Some(frame.clone());
                count += 1;
            } else {
                break;
            }
        }
        count
    }

    fn mmap_frame_inner(&self, page_offset: u64) -> SysResult<FrameRef> {
        match &self.kind {
            TmpfsKind::File(f) => f.write().get_or_alloc_page(page_offset),
            _ => Err(Errno::ENODEV),
        }
    }

    fn file_size(&self) -> u64 {
        match &self.kind {
            TmpfsKind::File(f) => f.read().size,
            TmpfsKind::Symlink(s) => s.len() as u64,
            TmpfsKind::Dir(d) => (d.read().len() as u64 + 2) * 32,
            TmpfsKind::Special => 0,
        }
    }

    fn touch_mtime(&self) {
        let now = now_timespec();
        let mut m = self.meta.write();
        m.mtime = now;
        m.ctime = now;
    }

    fn is_ancestor_of(&self, candidate: &Arc<TmpfsInode>) -> bool {
        let mut cur = Some(Arc::clone(candidate));
        let mut hops = 0usize;
        while let Some(node) = cur {
            if node.ino == self.ino {
                return true;
            }
            let parent = node.parent.read().upgrade();
            match parent {
                Some(p) if p.ino != node.ino && hops < 1024 => {
                    cur = Some(p);
                    hops += 1;
                }
                _ => break,
            }
        }
        false
    }

    fn self_arc(&self) -> SysResult<Arc<TmpfsInode>> {
        self.fs.get_inode(self.ino).ok_or(Errno::ESTALE)
    }
}

fn validate_name(name: &str) -> SysResult<()> {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') {
        return Err(Errno::EINVAL);
    }
    if name.len() > 255 {
        return Err(Errno::ENAMETOOLONG);
    }
    Ok(())
}

impl InodeOps for TmpfsInode {
    fn ino(&self) -> InodeId {
        self.ino
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        if name == "." {
            return Ok(self.self_arc()?);
        }
        if name == ".." {
            if let Some(p) = self.parent.read().upgrade() {
                return Ok(p);
            }
            return Ok(self.self_arc()?);
        }
        let map = entries.read();
        map.get(name)
            .map(|n| Arc::clone(n) as Arc<dyn InodeOps>)
            .ok_or(Errno::ENOENT)
    }

    fn create(&self, name: &str, mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        validate_name(name)?;
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let mut map = entries.write();
        if map.contains_key(name) {
            return Err(Errno::EEXIST);
        }
        let ftype = mode.file_type();
        let effective_mode = if ftype == 0 {
            FileMode::reg(mode.permissions())
        } else {
            FileMode::new(ftype | mode.permissions())
        };
        let ino = self.fs.alloc_ino();
        let node = match effective_mode.file_type() {
            FileMode::S_IFREG => Self::new_file(Arc::clone(&self.fs), ino, effective_mode),
            FileMode::S_IFSOCK | FileMode::S_IFIFO | FileMode::S_IFCHR | FileMode::S_IFBLK => {
                Self::new_special(Arc::clone(&self.fs), ino, effective_mode, 0)
            }
            _ => Self::new_file(Arc::clone(&self.fs), ino, FileMode::reg(mode.permissions())),
        };
        self.fs.register_inode(&node);
        map.insert(name.to_string(), Arc::clone(&node));
        drop(map);
        self.touch_mtime();
        Ok(node)
    }

    fn mkdir(&self, name: &str, mode: FileMode) -> SysResult<Arc<dyn InodeOps>> {
        validate_name(name)?;
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let parent_arc = self.self_arc()?;
        let mut map = entries.write();
        if map.contains_key(name) {
            return Err(Errno::EEXIST);
        }
        let dir_mode = FileMode::dir(mode.permissions());
        let ino = self.fs.alloc_ino();
        let node = Self::new_dir(Arc::clone(&self.fs), ino, dir_mode, Some(&parent_arc));
        self.fs.register_inode(&node);
        map.insert(name.to_string(), Arc::clone(&node));
        drop(map);
        {
            let mut m = self.meta.write();
            m.nlink = m.nlink.saturating_add(1);
            let now = now_timespec();
            m.mtime = now;
            m.ctime = now;
        }
        Ok(node)
    }

    fn unlink(&self, name: &str) -> SysResult<()> {
        validate_name(name)?;
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let mut map = entries.write();
        let child = map.get(name).ok_or(Errno::ENOENT)?;
        if matches!(child.kind, TmpfsKind::Dir(_)) {
            return Err(Errno::EISDIR);
        }
        let removed = map.remove(name).ok_or(Errno::ENOENT)?;
        drop(map);
        {
            let mut m = removed.meta.write();
            m.nlink = m.nlink.saturating_sub(1);
            m.ctime = now_timespec();
        }
        self.touch_mtime();
        Ok(())
    }

    fn rmdir(&self, name: &str) -> SysResult<()> {
        validate_name(name)?;
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let mut map = entries.write();
        let child = map.get(name).ok_or(Errno::ENOENT)?;
        match &child.kind {
            TmpfsKind::Dir(child_dir) => {
                if !child_dir.read().is_empty() {
                    return Err(Errno::ENOTEMPTY);
                }
            }
            _ => return Err(Errno::ENOTDIR),
        }
        let removed = map.remove(name).ok_or(Errno::ENOENT)?;
        drop(map);
        {
            let mut cm = removed.meta.write();
            cm.nlink = 0;
            cm.ctime = now_timespec();
        }
        {
            let mut m = self.meta.write();
            m.nlink = m.nlink.saturating_sub(1);
            let now = now_timespec();
            m.mtime = now;
            m.ctime = now;
        }
        Ok(())
    }

    fn rename(
        &self,
        old_name: &str,
        new_dir: &Arc<dyn InodeOps>,
        new_name: &str,
    ) -> SysResult<()> {
        validate_name(old_name)?;
        validate_name(new_name)?;

        let new_stat = new_dir.stat()?;
        if new_stat.st_dev != self.fs.dev_id {
            return Err(Errno::EXDEV);
        }
        let dst_dir = self.fs.get_inode(new_stat.st_ino).ok_or(Errno::EXDEV)?;

        let src_entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let dst_entries = match &dst_dir.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };

        // Same directory rename.
        if self.ino == dst_dir.ino {
            if old_name == new_name {
                let map = src_entries.read();
                return if map.contains_key(old_name) {
                    Ok(())
                } else {
                    Err(Errno::ENOENT)
                };
            }
            let mut map = src_entries.write();
            let src_node = map.get(old_name).cloned().ok_or(Errno::ENOENT)?;
            if let Some(existing) = map.get(new_name) {
                if existing.ino == src_node.ino {
                    return Ok(());
                }
                match (&src_node.kind, &existing.kind) {
                    (TmpfsKind::Dir(_), TmpfsKind::Dir(ed)) => {
                        if !ed.read().is_empty() {
                            return Err(Errno::ENOTEMPTY);
                        }
                    }
                    (TmpfsKind::Dir(_), _) => return Err(Errno::ENOTDIR),
                    (_, TmpfsKind::Dir(_)) => return Err(Errno::EISDIR),
                    _ => {}
                }
            }
            let moved = map.remove(old_name).ok_or(Errno::ENOENT)?;
            let replaced = map.insert(new_name.to_string(), moved);
            drop(map);
            if let Some(rep) = replaced {
                let is_dir = matches!(rep.kind, TmpfsKind::Dir(_));
                let mut rm = rep.meta.write();
                rm.nlink = if is_dir { 0 } else { rm.nlink.saturating_sub(1) };
                if is_dir {
                    let mut sm = self.meta.write();
                    sm.nlink = sm.nlink.saturating_sub(1);
                }
            }
            self.touch_mtime();
            return Ok(());
        }

        // Cross-directory rename: acquire locks in ascending inode order to prevent deadlock.
        let src_first = self.ino < dst_dir.ino;
        let (mut src_map, mut dst_map) = if src_first {
            let s = src_entries.write();
            let d = dst_entries.write();
            (s, d)
        } else {
            let d = dst_entries.write();
            let s = src_entries.write();
            (s, d)
        };

        let src_node = src_map.get(old_name).cloned().ok_or(Errno::ENOENT)?;
        let moving_dir = matches!(src_node.kind, TmpfsKind::Dir(_));

        if moving_dir && src_node.is_ancestor_of(&dst_dir) {
            return Err(Errno::EINVAL);
        }

        if let Some(existing) = dst_map.get(new_name) {
            if existing.ino == src_node.ino {
                return Ok(());
            }
            match (&src_node.kind, &existing.kind) {
                (TmpfsKind::Dir(_), TmpfsKind::Dir(ed)) => {
                    if !ed.read().is_empty() {
                        return Err(Errno::ENOTEMPTY);
                    }
                }
                (TmpfsKind::Dir(_), _) => return Err(Errno::ENOTDIR),
                (_, TmpfsKind::Dir(_)) => return Err(Errno::EISDIR),
                _ => {}
            }
        }

        let moved = src_map.remove(old_name).ok_or(Errno::ENOENT)?;
        let replaced = dst_map.insert(new_name.to_string(), Arc::clone(&moved));
        drop(dst_map);
        drop(src_map);

        if moving_dir {
            *moved.parent.write() = Arc::downgrade(&dst_dir);
            {
                let mut sm = self.meta.write();
                sm.nlink = sm.nlink.saturating_sub(1);
            }
            if replaced.is_none() {
                let mut dm = dst_dir.meta.write();
                dm.nlink = dm.nlink.saturating_add(1);
            }
        }
        if let Some(rep) = replaced {
            let rep_is_dir = matches!(rep.kind, TmpfsKind::Dir(_));
            let mut rm = rep.meta.write();
            rm.nlink = if rep_is_dir {
                0
            } else {
                rm.nlink.saturating_sub(1)
            };
        }
        self.touch_mtime();
        dst_dir.touch_mtime();
        Ok(())
    }

    fn symlink(&self, name: &str, target: &str) -> SysResult<Arc<dyn InodeOps>> {
        validate_name(name)?;
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let mut map = entries.write();
        if map.contains_key(name) {
            return Err(Errno::EEXIST);
        }
        let ino = self.fs.alloc_ino();
        let node = Self::new_symlink(Arc::clone(&self.fs), ino, target);
        self.fs.register_inode(&node);
        map.insert(name.to_string(), Arc::clone(&node));
        drop(map);
        self.touch_mtime();
        Ok(node)
    }

    fn readlink(&self) -> SysResult<String> {
        match &self.kind {
            TmpfsKind::Symlink(target) => Ok(target.clone()),
            _ => Err(Errno::EINVAL),
        }
    }

    fn link(&self, name: &str, target: &Arc<dyn InodeOps>) -> SysResult<()> {
        validate_name(name)?;
        let tstat = target.stat()?;
        if tstat.st_dev != self.fs.dev_id {
            return Err(Errno::EXDEV);
        }
        if FileMode::new(tstat.st_mode).is_dir() {
            return Err(Errno::EPERM);
        }
        let target_node = self.fs.get_inode(tstat.st_ino).ok_or(Errno::ENOENT)?;
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let mut map = entries.write();
        if map.contains_key(name) {
            return Err(Errno::EEXIST);
        }
        map.insert(name.to_string(), Arc::clone(&target_node));
        drop(map);
        {
            let mut tm = target_node.meta.write();
            tm.nlink = tm.nlink.saturating_add(1);
            tm.ctime = now_timespec();
        }
        self.touch_mtime();
        Ok(())
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        let inode = self.self_arc()?;
        if matches!(self.kind, TmpfsKind::Dir(_)) && flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        if flags.contains(OpenFlags::O_TRUNC) && flags.is_writable() {
            self.truncate(0)?;
        }
        Ok(Arc::new(TmpfsFile::new(inode, flags)))
    }

    fn stat(&self) -> SysResult<KStat> {
        let m = self.meta.read();
        let size = self.file_size();
        let blocks = match &self.kind {
            TmpfsKind::File(f) => (f.read().pages.len() as i64) * (PAGE_SIZE as i64 / 512),
            _ => 0,
        };
        Ok(KStat {
            st_dev: self.fs.dev_id,
            st_ino: self.ino,
            st_mode: m.mode.bits(),
            st_nlink: m.nlink,
            st_uid: m.uid,
            st_gid: m.gid,
            st_rdev: m.rdev,
            st_size: size as i64,
            st_blksize: PAGE_SIZE as i64,
            st_blocks: blocks,
            st_atime: m.atime,
            st_mtime: m.mtime,
            st_ctime: m.ctime,
        })
    }

    fn chmod(&self, mode: FileMode) -> SysResult<()> {
        let mut m = self.meta.write();
        let ftype = m.mode.file_type();
        m.mode = FileMode::new(ftype | mode.permissions());
        m.ctime = now_timespec();
        Ok(())
    }

    fn chown(&self, uid: u32, gid: u32) -> SysResult<()> {
        let mut m = self.meta.write();
        if uid != u32::MAX {
            m.uid = uid;
        }
        if gid != u32::MAX {
            m.gid = gid;
        }
        m.ctime = now_timespec();
        Ok(())
    }

    fn utimens(&self, atime: Option<Timespec>, mtime: Option<Timespec>) -> SysResult<()> {
        let mut m = self.meta.write();
        if let Some(at) = atime {
            m.atime = at;
        }
        if let Some(mt) = mtime {
            m.mtime = mt;
        }
        m.ctime = now_timespec();
        Ok(())
    }

    fn getxattr(&self, name: &str, buf: &mut [u8]) -> SysResult<usize> {
        if name.is_empty() || name.len() > XATTR_NAME_MAX {
            return Err(Errno::ERANGE);
        }
        let m = self.meta.read();
        let val = m.xattrs.get(name).ok_or(Errno::ENODATA)?;
        if buf.is_empty() {
            return Ok(val.len());
        }
        if buf.len() < val.len() {
            return Err(Errno::ERANGE);
        }
        buf[..val.len()].copy_from_slice(val);
        Ok(val.len())
    }

    fn setxattr(&self, name: &str, val: &[u8], flags: u32) -> SysResult<()> {
        if (flags & !(XATTR_CREATE | XATTR_REPLACE)) != 0 {
            return Err(Errno::EINVAL);
        }
        if name.is_empty() || name.len() > XATTR_NAME_MAX {
            return Err(Errno::ERANGE);
        }
        if val.len() > XATTR_SIZE_MAX {
            return Err(Errno::E2BIG);
        }
        let mut m = self.meta.write();
        let exists = m.xattrs.contains_key(name);
        if (flags & XATTR_CREATE) != 0 && exists {
            return Err(Errno::EEXIST);
        }
        if (flags & XATTR_REPLACE) != 0 && !exists {
            return Err(Errno::ENODATA);
        }
        m.xattrs.insert(name.to_string(), val.to_vec());
        m.ctime = now_timespec();
        Ok(())
    }

    fn listxattr(&self, buf: &mut [u8]) -> SysResult<usize> {
        let m = self.meta.read();
        let total: usize = m.xattrs.keys().map(|k| k.len() + 1).sum();
        if buf.is_empty() {
            return Ok(total);
        }
        if buf.len() < total {
            return Err(Errno::ERANGE);
        }
        let mut off = 0usize;
        for k in m.xattrs.keys() {
            let kb = k.as_bytes();
            buf[off..off + kb.len()].copy_from_slice(kb);
            off += kb.len();
            buf[off] = 0;
            off += 1;
        }
        Ok(total)
    }

    fn removexattr(&self, name: &str) -> SysResult<()> {
        if name.is_empty() || name.len() > XATTR_NAME_MAX {
            return Err(Errno::ERANGE);
        }
        let mut m = self.meta.write();
        if m.xattrs.remove(name).is_none() {
            return Err(Errno::ENODATA);
        }
        m.ctime = now_timespec();
        Ok(())
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        match &self.kind {
            TmpfsKind::File(f) => {
                f.write().truncate(len)?;
                self.touch_mtime();
                Ok(())
            }
            TmpfsKind::Dir(_) => Err(Errno::EISDIR),
            _ => Err(Errno::EINVAL),
        }
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let entries = match &self.kind {
            TmpfsKind::Dir(d) => d,
            _ => return Err(Errno::ENOTDIR),
        };
        let parent_ino = self
            .parent
            .read()
            .upgrade()
            .map(|p| p.ino)
            .unwrap_or(self.ino);
        let map = entries.read();
        let mut out = Vec::with_capacity(map.len() + 2);
        out.push(Dirent {
            ino: self.ino,
            file_type: DT_DIR,
            name: String::from("."),
        });
        out.push(Dirent {
            ino: parent_ino,
            file_type: DT_DIR,
            name: String::from(".."),
        });
        for (name, child) in map.iter() {
            let mode = child.meta.read().mode;
            out.push(Dirent {
                ino: child.ino,
                file_type: mode.to_d_type(),
                name: name.clone(),
            });
        }
        Ok(out)
    }

    fn read_page(&self, page_index: u64, buf: &mut [u8]) -> SysResult<usize> {
        let offset = page_index
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        self.read_bytes(offset, buf)
    }

    fn write_page(&self, page_index: u64, buf: &[u8]) -> SysResult<usize> {
        let offset = page_index
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        self.write_bytes(offset, buf)
    }
}

/// Open file handle for a [`TmpfsInode`].
pub struct TmpfsFile {
    inode: Arc<TmpfsInode>,
    offset: AtomicU64,
    flags: AtomicU32,
}

impl TmpfsFile {
    pub fn new(inode: Arc<TmpfsInode>, flags: OpenFlags) -> Self {
        Self {
            inode,
            offset: AtomicU64::new(0),
            flags: AtomicU32::new(flags.bits()),
        }
    }

    pub fn inode(&self) -> &Arc<TmpfsInode> {
        &self.inode
    }
}

impl FileOps for TmpfsFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_readable() && !flags.contains(OpenFlags::O_PATH) {
            return Err(Errno::EBADF);
        }
        let off = self.offset.load(Ordering::Acquire);
        let n = self.inode.read_bytes(off, buf)?;
        self.offset.store(off + n as u64, Ordering::Release);
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EBADF);
        }
        let off = if flags.is_append() {
            self.inode.file_size()
        } else {
            self.offset.load(Ordering::Acquire)
        };
        let n = self.inode.write_bytes(off, buf)?;
        self.offset.store(off + n as u64, Ordering::Release);
        Ok(n)
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_readable() {
            return Err(Errno::EBADF);
        }
        self.inode.read_bytes(offset, buf)
    }

    fn pwrite(&self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EBADF);
        }
        self.inode.write_bytes(offset, buf)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        events & (PollEvents::POLLIN | PollEvents::POLLOUT)
    }

    fn subscribe_poll(&self, _wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        true
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.inode.mmap_frame_inner(page_offset)
    }

    fn try_cached_mmap_frames(&self, start_page: u64, out: &mut [Option<FrameRef>]) -> usize {
        self.inode.try_cached_mmap_frames_inner(start_page, out)
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let size = self.inode.file_size() as i64;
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
        self.inode.stat()
    }

    fn truncate(&self, len: u64) -> SysResult<()> {
        let flags = OpenFlags(self.flags.load(Ordering::Relaxed));
        if !flags.is_writable() {
            return Err(Errno::EINVAL);
        }
        self.inode.truncate(len)
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        self.inode.readdir()
    }

    fn read_dents(&self, offset: &mut u64, out: &mut [u8]) -> SysResult<usize> {
        self.inode.read_dents_inner(offset, out)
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
