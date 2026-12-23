//! Global Virtual File System (`Vfs`) implementing [`VfsOps`]:
//! - `SeqLock`-versioned [`MountTable`] + 64-shard lock-striped [`Dcache`]
//! - Full POSIX path resolution: symlinks with loop limit (`MAX_SYMLINK_DEPTH = 40`), `..` across
//!   mount points, `*at` relative resolution, and POSIX `uid`/`gid` permission checks.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use r20_core::dev_iface::BlockDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, RwSpinLock};
use r20_core::time::ClockId;
use r20_core::vfs_iface::{FileMode, FileOps, InodeOps, KStat, KStatFs, OpenFlags, VfsOps};

use crate::dcache::{Dcache, DcacheKind};
use crate::epoll::{EpollFile, EventFd, TimerFd};
use crate::ext4::Ext4Fs;
use crate::fat32::Fat32Fs;
use crate::initramfs::unpack_cpio_into_tmpfs;
use crate::mount::{default_statfs_for_fstype, MountTable, MountedFsOps};
use crate::pipe::create_pipe;
use crate::pseudo::procfs::ProcFdTargetInode;
use crate::pseudo::{DevFs, DevPtsFs, ProcFs, SysFs};
use crate::tmpfs::Tmpfs;

/// Maximum number of symlink expansions per path lookup before returning `ELOOP`.
pub const MAX_SYMLINK_DEPTH: usize = 40;

/// Maximum POSIX path length (`PATH_MAX`).
pub const PATH_MAX: usize = 4096;

/// POSIX `access()` mode bits (`R_OK`, `W_OK`, `X_OK`, `F_OK`).
pub const F_OK: u32 = 0;
pub const X_OK: u32 = 1;
pub const W_OK: u32 = 2;
pub const R_OK: u32 = 4;

// Linux inotify event mask bits emitted via `KernelServices::emit_fs_notify`.
const IN_MOVED_FROM: u32 = 0x0000_0040;
const IN_MOVED_TO: u32 = 0x0000_0080;
const IN_CREATE: u32 = 0x0000_0100;
const IN_DELETE: u32 = 0x0000_0200;
const IN_ISDIR: u32 = 0x4000_0000;

/// Result of resolving a path through mounts and symlinks.
#[derive(Clone)]
pub struct ResolvedPath {
    pub inode: Arc<dyn InodeOps>,
    pub canonical_path: String,
    pub mount_id: u64,
}

/// File description for `O_PATH` opens (symlinks, directories, or files).
/// Supports `fstat`, `readlinkat(fd, "")`, `openat(fd, ...)`, `fcntl(F_GETFL)`, and `close`,
/// while rejecting data I/O (`read`/`write`/`readdir`) with `EBADF` per Linux `open(2)`.
pub(crate) struct OPathFile {
    pub(crate) inode: Arc<dyn InodeOps>,
    pub(crate) flags: OpenFlags,
}

impl FileOps for OPathFile {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }
    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }
    fn pread(&self, _offset: u64, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }
    fn pwrite(&self, _offset: u64, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EBADF)
    }
    fn readdir(&self) -> SysResult<Vec<r20_core::vfs_iface::Dirent>> {
        Err(Errno::EBADF)
    }
    fn readlink(&self) -> SysResult<String> {
        self.inode.readlink()
    }
    fn stat(&self) -> SysResult<KStat> {
        self.inode.stat()
    }
    fn flags(&self) -> OpenFlags {
        self.flags
    }
    fn set_flags(&self, _flags: OpenFlags) -> SysResult<()> {
        Ok(())
    }
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

/// Core VFS instance coordinating mount tree, dcache, root tmpfs, pseudo filesystems, and
/// on-disk ext4/FAT32 mounts.
pub struct Vfs {
    mounts: Arc<MountTable>,
    dcache: Dcache,
    root_tmpfs: Arc<Tmpfs>,
    devfs: Arc<DevFs>,
    devpts: Arc<DevPtsFs>,
    procfs: Arc<ProcFs>,
    sysfs: Arc<SysFs>,
    local_blocks: RwSpinLock<BTreeMap<String, Arc<dyn BlockDevice>>>,
}

impl Vfs {
    /// Construct a fresh VFS with root `tmpfs` mounted at `"/"`, plus `/dev`, `/proc`, `/sys`,
    /// `/dev/pts`, `/tmp`, and `/run` ready to mount.
    pub fn new() -> Self {
        let mounts = Arc::new(MountTable::new());
        let root_tmpfs = Tmpfs::with_mode(0o755);
        let devfs = DevFs::new();
        let devpts = DevPtsFs::new(Arc::clone(&devfs));
        let procfs = ProcFs::new(&mounts);
        let sysfs = SysFs::new();

        let _ = mounts.mount_with_ops(
            "rootfs",
            "/",
            "tmpfs",
            0,
            root_tmpfs.root(),
            Some(Arc::clone(&root_tmpfs) as Arc<dyn MountedFsOps>),
        );

        Self {
            mounts,
            dcache: Dcache::new(),
            root_tmpfs,
            devfs,
            devpts,
            procfs,
            sysfs,
            local_blocks: RwSpinLock::with_rank(BTreeMap::new(), LockRank::Vfs),
        }
    }

    /// Ensure standard mountpoint directories exist on the active `/` root inode (whether `tmpfs`
    /// or a block rootfs like `ext4`) and mount `/dev`, `/dev/pts`, `/dev/shm`, `/proc`, `/sys`,
    /// `/tmp`, and `/run`.
    pub fn mount_standard_pseudo_fs(&self) -> SysResult<()> {
        let root = self
            .mounts
            .root_inode()
            .unwrap_or_else(|| self.root_tmpfs.root());
        for &(dir, mode) in &[
            ("dev", 0o755),
            ("proc", 0o755),
            ("sys", 0o755),
            ("tmp", 0o1777),
            ("run", 0o755),
            ("mnt", 0o755),
        ] {
            if root.lookup(dir).is_err() {
                let _ = root.mkdir(dir, FileMode::dir(mode));
            }
        }
        let ensure_mount = |source: &str,
                            target: &str,
                            fstype: &str,
                            root_ino: Arc<dyn InodeOps>,
                            ops: Arc<dyn MountedFsOps>|
         -> SysResult<()> {
            if self.mounts.mount_at(target).is_none() {
                self.mounts
                    .mount_with_ops(source, target, fstype, 0, root_ino, Some(ops))?;
            }
            Ok(())
        };

        ensure_mount(
            "devtmpfs",
            "/dev",
            "devtmpfs",
            self.devfs.root(),
            Arc::clone(&self.devfs) as Arc<dyn MountedFsOps>,
        )?;
        ensure_mount(
            "devpts",
            "/dev/pts",
            "devpts",
            self.devpts.root(),
            Arc::clone(&self.devpts) as Arc<dyn MountedFsOps>,
        )?;
        let shm = Arc::clone(self.devfs.shm_fs());
        ensure_mount(
            "tmpfs",
            "/dev/shm",
            "tmpfs",
            shm.root(),
            shm as Arc<dyn MountedFsOps>,
        )?;
        ensure_mount(
            "proc",
            "/proc",
            "proc",
            self.procfs.root(),
            Arc::clone(&self.procfs) as Arc<dyn MountedFsOps>,
        )?;
        ensure_mount(
            "sysfs",
            "/sys",
            "sysfs",
            self.sysfs.root(),
            Arc::clone(&self.sysfs) as Arc<dyn MountedFsOps>,
        )?;
        let tmp_fs = Tmpfs::with_mode(0o1777);
        ensure_mount(
            "tmpfs",
            "/tmp",
            "tmpfs",
            tmp_fs.root(),
            tmp_fs as Arc<dyn MountedFsOps>,
        )?;
        let run_fs = Tmpfs::with_mode(0o755);
        ensure_mount(
            "tmpfs",
            "/run",
            "tmpfs",
            run_fs.root(),
            run_fs as Arc<dyn MountedFsOps>,
        )?;
        self.dcache.invalidate_all();
        Ok(())
    }

    pub fn mount_table(&self) -> &Arc<MountTable> {
        &self.mounts
    }

    pub fn dcache(&self) -> &Dcache {
        &self.dcache
    }

    pub fn devfs(&self) -> &Arc<DevFs> {
        &self.devfs
    }

    pub fn root_tmpfs(&self) -> &Arc<Tmpfs> {
        &self.root_tmpfs
    }

    /// Register a block device locally on this VFS instance (and in its `devfs`), useful for
    /// mounting ext4/FAT32 images in isolated tests.
    pub fn register_local_block_device(&self, name: &str, dev: Arc<dyn BlockDevice>) {
        self.local_blocks
            .write()
            .insert(name.to_string(), Arc::clone(&dev));
        self.devfs.register_block(name, dev);
    }

    /// Mount an arbitrary filesystem root inode directly at `target`.
    pub fn mount_inode(
        &self,
        source: &str,
        target: &str,
        fstype: &str,
        flags: u64,
        root: Arc<dyn InodeOps>,
    ) -> SysResult<()> {
        self.mount_inode_with_ops(source, target, fstype, flags, root, None)
    }

    /// Mount an arbitrary filesystem root inode at `target` with optional `sync`/`statfs` hooks.
    pub fn mount_inode_with_ops(
        &self,
        source: &str,
        target: &str,
        fstype: &str,
        flags: u64,
        root: Arc<dyn InodeOps>,
        fs_ops: Option<Arc<dyn MountedFsOps>>,
    ) -> SysResult<()> {
        let norm = MountTable::normalize_target(target);
        if norm != "/" {
            let resolved = self.resolve_path("/", &norm, true, 0, 0)?;
            let st = resolved.inode.stat()?;
            if !FileMode::new(st.st_mode).is_dir() {
                return Err(Errno::ENOTDIR);
            }
        }
        self.mounts
            .mount_with_ops(source, &norm, fstype, flags, root, fs_ops)?;
        self.dcache.invalidate_all();
        Ok(())
    }

    /// Check POSIX read/write/execute permission bits on `st` for credentials `(uid, gid)`.
    pub fn check_permission(
        st: &KStat,
        want_r: bool,
        want_w: bool,
        want_x: bool,
        uid: u32,
        gid: u32,
    ) -> SysResult<()> {
        let mode = FileMode::new(st.st_mode);
        let perm = mode.permissions();

        if uid == 0 {
            // Root bypasses R/W and directory traverse, but executing a regular file still requires
            // at least one execute bit set.
            if want_x && !mode.is_dir() && (perm & 0o111) == 0 {
                return Err(Errno::EACCES);
            }
            return Ok(());
        }

        let bits = if uid == st.st_uid {
            (perm >> 6) & 0o7
        } else if gid == st.st_gid {
            (perm >> 3) & 0o7
        } else {
            perm & 0o7
        };

        if (want_r && (bits & 4) == 0)
            || (want_w && (bits & 2) == 0)
            || (want_x && (bits & 1) == 0)
        {
            return Err(Errno::EACCES);
        }
        Ok(())
    }

    fn current_creds() -> (u32, u32) {
        KernelServices::sched()
            .map(|s| (s.current_uid(), s.current_gid()))
            .unwrap_or((0, 0))
    }

    fn format_canonical(parts: &[String]) -> String {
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

    /// Re-walk from the longest mount prefix matching `parts` to obtain `(mount_id, inode)`.
    /// Used after `".."` to cleanly cross out of a mount point back to its parent filesystem.
    fn resolve_canonical_dir(
        &self,
        parts: &[String],
        mount_gen: u64,
    ) -> SysResult<(u64, Arc<dyn InodeOps>)> {
        let abs = Self::format_canonical(parts);
        let (mount_entry, rel) = self.mounts.resolve_mount(&abs).ok_or(Errno::ENOENT)?;
        let mut cur_mount_id = mount_entry.id;
        let mut cur_inode = mount_entry.root;

        if rel.is_empty() {
            return Ok((cur_mount_id, cur_inode));
        }

        let mut cur_path = if mount_entry.target == "/" {
            String::new()
        } else {
            mount_entry.target.clone()
        };

        for comp in rel.split('/') {
            if comp.is_empty() {
                continue;
            }
            cur_path.push('/');
            cur_path.push_str(comp);
            if let Some((mid, mroot)) = self.mounts.mount_at(&cur_path) {
                cur_mount_id = mid;
                cur_inode = mroot;
                continue;
            }
            let parent_ino = cur_inode.ino();
            let cacheable = self.mounts.is_cacheable(cur_mount_id);
            let child = if cacheable {
                if let Some(hit) = self.dcache.get(cur_mount_id, parent_ino, comp, mount_gen) {
                    hit
                } else {
                    let looked = cur_inode.lookup(comp)?;
                    self.dcache.insert(
                        cur_mount_id,
                        parent_ino,
                        comp,
                        mount_gen,
                        Arc::clone(&looked),
                    );
                    looked
                }
            } else {
                cur_inode.lookup(comp)?
            };
            cur_inode = child;
        }
        Ok((cur_mount_id, cur_inode))
    }

    /// Zero-allocation fast path for resolving clean paths (no `.`, `..`, `//`, trailing `/`,
    /// or traversed symlinks). Performs a single `MountTable` lookup and walks components via
    /// `Dcache` without allocating `String`/`Vec`/`VecDeque` or calling `stat()` on intermediate
    /// directories for root (`uid == 0`). Returns `None` to delegate complex paths to `resolve_path`.
    fn resolve_inode_fast(
        &self,
        cwd: &str,
        path: &str,
        follow_final_symlink: bool,
        uid: u32,
        gid: u32,
    ) -> Option<SysResult<(u64, Arc<dyn InodeOps>)>> {
        if path.is_empty() || path.len() > PATH_MAX {
            return None;
        }
        // Build clean absolute path into a stack buffer when relative (zero heap allocs).
        let mut stack_buf = [0u8; 256];
        let abs_path: &str = if path.starts_with('/') {
            path
        } else {
            let base = if cwd.is_empty() { "/" } else { cwd };
            if !base.starts_with('/') {
                return None;
            }
            let need_sep = !base.ends_with('/');
            let total = base.len() + usize::from(need_sep) + path.len();
            if total > stack_buf.len() {
                return None;
            }
            stack_buf[..base.len()].copy_from_slice(base.as_bytes());
            let mut pos = base.len();
            if need_sep {
                stack_buf[pos] = b'/';
                pos += 1;
            }
            stack_buf[pos..pos + path.len()].copy_from_slice(path.as_bytes());
            core::str::from_utf8(&stack_buf[..total]).ok()?
        };

        // Reject trailing slash (except "/"), "//", ".", or ".." so `resolve_path` handles them.
        if abs_path.len() > 1 && abs_path.ends_with('/') {
            return None;
        }
        let bytes = abs_path.as_bytes();
        let mut prev_slash = false;
        for &b in bytes {
            if b == b'/' {
                if prev_slash {
                    return None;
                }
                prev_slash = true;
            } else {
                prev_slash = false;
            }
        }
        for comp in abs_path.split('/').skip(1) {
            if comp.is_empty() || comp == "." || comp == ".." {
                return None;
            }
        }

        let mount_gen = self.mounts.generation();
        let (mount_id, cacheable, mut cur_inode, rel) = self.mounts.resolve_clean_mount(abs_path)?;
        if rel.is_empty() {
            return Some(Ok((mount_id, cur_inode)));
        }

        let mut iter = rel.split('/').peekable();
        let mut cur_known_dir = true; // mount root is always a directory
        while let Some(comp) = iter.next() {
            let is_last = iter.peek().is_none();

            if uid != 0 || !cur_known_dir {
                let cur_st = match cur_inode.stat() {
                    Ok(s) => s,
                    Err(e) => return Some(Err(e)),
                };
                if !FileMode::new(cur_st.st_mode).is_dir() {
                    return Some(Err(Errno::ENOTDIR));
                }
                if let Err(e) = Self::check_permission(&cur_st, false, false, true, uid, gid) {
                    return Some(Err(e));
                }
            }

            let parent_ino = cur_inode.ino();
            let (child, mut kind) = if cacheable {
                if let Some(hit) = self.dcache.get_with_kind(mount_id, parent_ino, comp, mount_gen) {
                    hit
                } else {
                    let looked = match cur_inode.lookup(comp) {
                        Ok(n) => n,
                        Err(e) => return Some(Err(e)),
                    };
                    let st = match looked.stat() {
                        Ok(s) => s,
                        Err(e) => return Some(Err(e)),
                    };
                    let fm = FileMode::new(st.st_mode);
                    let k = DcacheKind {
                        known: true,
                        is_dir: fm.is_dir(),
                        is_symlink: fm.is_symlink(),
                    };
                    self.dcache.insert_with_kind(
                        mount_id,
                        parent_ino,
                        comp,
                        mount_gen,
                        Arc::clone(&looked),
                        k,
                    );
                    (looked, k)
                }
            } else {
                let looked = match cur_inode.lookup(comp) {
                    Ok(n) => n,
                    Err(e) => return Some(Err(e)),
                };
                (looked, DcacheKind::default())
            };

            if !kind.known {
                let st = match child.stat() {
                    Ok(s) => s,
                    Err(e) => return Some(Err(e)),
                };
                let fm = FileMode::new(st.st_mode);
                kind = DcacheKind {
                    known: true,
                    is_dir: fm.is_dir(),
                    is_symlink: fm.is_symlink(),
                };
            }

            if kind.is_symlink && (!is_last || follow_final_symlink) {
                // Delegate symlink expansion & `/proc/<pid>/fd/<n>` magic links to `resolve_path`.
                return None;
            }

            cur_inode = child;
            cur_known_dir = kind.is_dir;
        }

        Some(Ok((mount_id, cur_inode)))
    }

    /// Full path resolution supporting symlinks (loop limit 40), `..` across mounts, trailing
    /// slashes, and POSIX directory-traverse permission checks.
    pub fn resolve_path(
        &self,
        cwd: &str,
        path: &str,
        follow_final_symlink: bool,
        uid: u32,
        gid: u32,
    ) -> SysResult<ResolvedPath> {
        if path.is_empty() {
            return Err(Errno::ENOENT);
        }
        if path.len() > PATH_MAX {
            return Err(Errno::ENAMETOOLONG);
        }

        let trailing_slash = path.ends_with('/');
        let mount_gen = self.mounts.generation();

        // Initialize starting directory from "/" (absolute) or `cwd` (relative).
        let (mut canonical_parts, mut cur_mount_id, mut cur_inode) = if path.starts_with('/') {
            let root = self.mounts.root_inode().ok_or(Errno::ENOENT)?;
            let root_mid = self
                .mounts
                .mount_at("/")
                .map(|(id, _)| id)
                .unwrap_or(1);
            (Vec::new(), root_mid, root)
        } else {
            let norm_cwd = MountTable::normalize_target(if cwd.is_empty() { "/" } else { cwd });
            let parts: Vec<String> = norm_cwd
                .split('/')
                .filter(|c| !c.is_empty())
                .map(String::from)
                .collect();
            let (mid, inode) = self.resolve_canonical_dir(&parts, mount_gen)?;
            (parts, mid, inode)
        };

        let mut pending: VecDeque<String> = path
            .split('/')
            .filter(|c| !c.is_empty())
            .map(String::from)
            .collect();
        let mut symlink_depth = 0usize;

        while let Some(comp) = pending.pop_front() {
            if comp == "." {
                let st = cur_inode.stat()?;
                if !FileMode::new(st.st_mode).is_dir() {
                    return Err(Errno::ENOTDIR);
                }
                continue;
            }

            // Directory check + traverse (`x`) permission check before descending or ascending.
            let cur_st = cur_inode.stat()?;
            if !FileMode::new(cur_st.st_mode).is_dir() {
                return Err(Errno::ENOTDIR);
            }
            Self::check_permission(&cur_st, false, false, true, uid, gid)?;

            if comp == ".." {
                canonical_parts.pop();
                let (mid, parent_inode) =
                    self.resolve_canonical_dir(&canonical_parts, mount_gen)?;
                cur_mount_id = mid;
                cur_inode = parent_inode;
                continue;
            }

            // Build candidate path and check if a mountpoint sits directly on it.
            let mut next_abs = Self::format_canonical(&canonical_parts);
            if !next_abs.ends_with('/') {
                next_abs.push('/');
            }
            next_abs.push_str(&comp);

            let (next_mid, child) = if let Some((mid, mroot)) = self.mounts.mount_at(&next_abs) {
                (mid, mroot)
            } else {
                let parent_ino = cur_inode.ino();
                let cacheable = self.mounts.is_cacheable(cur_mount_id);
                let found = if cacheable {
                    if let Some(hit) = self.dcache.get(cur_mount_id, parent_ino, &comp, mount_gen)
                    {
                        hit
                    } else {
                        let looked = cur_inode.lookup(&comp)?;
                        self.dcache.insert(
                            cur_mount_id,
                            parent_ino,
                            &comp,
                            mount_gen,
                            Arc::clone(&looked),
                        );
                        looked
                    }
                } else {
                    cur_inode.lookup(&comp)?
                };
                (cur_mount_id, found)
            };

            let child_st = child.stat()?;
            let is_symlink = FileMode::new(child_st.st_mode).is_symlink();
            let is_last = pending.is_empty();

            if is_symlink && (!is_last || trailing_slash || follow_final_symlink) {
                // Magic-link resolution for `/proc/<pid>/fd/<n>`: when following the final
                // component (without trailing slash), resolve straight to the live open `FileOps`
                // via `KernelServices::get_proc_fd_file(pid, fd)` so `open("/dev/stdin")`,
                // `open("/dev/fd/N")`, and `stat("/proc/self/fd/N", true)` work even for pipes,
                // sockets, PTYs, memfds, and deleted files.
                if is_last
                    && !trailing_slash
                    && follow_final_symlink
                    && self.mounts.is_proc_mount(cur_mount_id)
                    && canonical_parts.len() >= 2
                    && canonical_parts[canonical_parts.len() - 1] == "fd"
                {
                    if let (Ok(pid), Ok(fd)) = (
                        canonical_parts[canonical_parts.len() - 2].parse::<i32>(),
                        comp.parse::<i32>(),
                    ) {
                        if let Some(file) = KernelServices::get_proc_fd_file(pid, fd) {
                            let target = child.readlink().unwrap_or_default();
                            if target.starts_with('/') {
                                canonical_parts = target
                                    .split('/')
                                    .filter(|c| !c.is_empty())
                                    .map(String::from)
                                    .collect();
                                cur_mount_id = self
                                    .mounts
                                    .resolve_mount(&target)
                                    .map(|(m, _)| m.id)
                                    .unwrap_or(next_mid);
                            } else {
                                canonical_parts.push(comp);
                                cur_mount_id = next_mid;
                            }
                            cur_inode = Arc::new(ProcFdTargetInode {
                                ino: child.ino(),
                                file,
                            });
                            continue;
                        }
                    }
                }
                symlink_depth += 1;
                if symlink_depth > MAX_SYMLINK_DEPTH {
                    return Err(Errno::ELOOP);
                }
                let target = child.readlink()?;
                if target.is_empty() {
                    return Err(Errno::ENOENT);
                }
                if target.starts_with('/') {
                    canonical_parts.clear();
                    let (root_mid, root_inode) =
                        self.resolve_canonical_dir(&canonical_parts, mount_gen)?;
                    cur_mount_id = root_mid;
                    cur_inode = root_inode;
                }
                let target_comps: Vec<String> = target
                    .split('/')
                    .filter(|c| !c.is_empty())
                    .map(String::from)
                    .collect();
                for tc in target_comps.into_iter().rev() {
                    pending.push_front(tc);
                }
                continue;
            }

            canonical_parts.push(comp);
            cur_mount_id = next_mid;
            cur_inode = child;
        }

        if trailing_slash {
            let st = cur_inode.stat()?;
            if !FileMode::new(st.st_mode).is_dir() {
                return Err(Errno::ENOTDIR);
            }
        }

        Ok(ResolvedPath {
            inode: cur_inode,
            canonical_path: Self::format_canonical(&canonical_parts),
            mount_id: cur_mount_id,
        })
    }

    /// `*at` relative path resolution: resolves `path` relative to `base_dir_path` (when `path` is
    /// relative) or `"/"` (when `path` is absolute).
    pub fn resolve_at(
        &self,
        base_dir_path: &str,
        path: &str,
        follow_final_symlink: bool,
        uid: u32,
        gid: u32,
    ) -> SysResult<ResolvedPath> {
        self.resolve_path(base_dir_path, path, follow_final_symlink, uid, gid)
    }

    /// Resolve the parent directory and leaf component name for path creation/deletion/rename.
    fn resolve_parent_and_leaf(
        &self,
        cwd: &str,
        path: &str,
        uid: u32,
        gid: u32,
    ) -> SysResult<(ResolvedPath, String)> {
        if path.is_empty() {
            return Err(Errno::ENOENT);
        }
        let trimmed = path.trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(Errno::EBUSY);
        }
        let (parent_path, leaf) = match trimmed.rfind('/') {
            Some(0) => ("/", &trimmed[1..]),
            Some(pos) => (&trimmed[..pos], &trimmed[pos + 1..]),
            None => (if cwd.is_empty() { "/" } else { cwd }, trimmed),
        };
        if leaf.is_empty() || leaf == "." || leaf == ".." {
            return Err(Errno::EINVAL);
        }
        let parent = if let Some(fast_res) = self.resolve_inode_fast(cwd, parent_path, true, uid, gid)
        {
            let (mount_id, inode) = fast_res?;
            let canonical_path = if parent_path.starts_with('/') {
                String::from(parent_path)
            } else {
                let base = if cwd.is_empty() { "/" } else { cwd };
                if base.ends_with('/') {
                    alloc::format!("{}{}", base, parent_path)
                } else {
                    alloc::format!("{}/{}", base, parent_path)
                }
            };
            ResolvedPath {
                inode,
                canonical_path,
                mount_id,
            }
        } else {
            self.resolve_path(cwd, parent_path, true, uid, gid)?
        };
        let pst = parent.inode.stat()?;
        if !FileMode::new(pst.st_mode).is_dir() {
            return Err(Errno::ENOTDIR);
        }
        Self::check_permission(&pst, false, true, true, uid, gid)?;
        Ok((parent, String::from(leaf)))
    }

    /// POSIX `access(path, mode)` permission check for explicit `(uid, gid)`.
    pub fn access_as(&self, cwd: &str, path: &str, amode: u32, uid: u32, gid: u32) -> SysResult<()> {
        let inode = match self.resolve_inode_fast(cwd, path, true, uid, gid) {
            Some(res) => res?.1,
            None => self.resolve_path(cwd, path, true, uid, gid)?.inode,
        };
        if amode == F_OK {
            return Ok(());
        }
        let st = inode.stat()?;
        Self::check_permission(
            &st,
            (amode & R_OK) != 0,
            (amode & W_OK) != 0,
            (amode & X_OK) != 0,
            uid,
            gid,
        )
    }

    /// Open a path with explicit credentials `(uid, gid)` (used by tests & `VfsOps::open`).
    pub fn open_as(
        &self,
        cwd: &str,
        path: &str,
        flags: OpenFlags,
        mode: FileMode,
        uid: u32,
        gid: u32,
    ) -> SysResult<Arc<dyn FileOps>> {
        Ok(self.open_as_with_path(cwd, path, flags, mode, uid, gid)?.0)
    }

    /// Open a path with explicit credentials `(uid, gid)`, also returning the canonical resolved
    /// path when full path resolution expanded symlinks or `..`.
    pub fn open_as_with_path(
        &self,
        cwd: &str,
        path: &str,
        flags: OpenFlags,
        mode: FileMode,
        uid: u32,
        gid: u32,
    ) -> SysResult<(Arc<dyn FileOps>, Option<String>)> {
        let is_opath = flags.contains(OpenFlags::O_PATH);
        let follow = !flags.contains(OpenFlags::O_NOFOLLOW);
        let want_creat = !is_opath && flags.contains(OpenFlags::O_CREAT);
        let want_excl = !is_opath && flags.contains(OpenFlags::O_EXCL);

        let (resolved_res, canonical_opt): (SysResult<Arc<dyn InodeOps>>, Option<String>) =
            match self.resolve_inode_fast(cwd, path, follow, uid, gid) {
                Some(res) => (res.map(|(_, n)| n), None),
                None => match self.resolve_path(cwd, path, follow, uid, gid) {
                    Ok(r) => (Ok(r.inode), Some(r.canonical_path)),
                    Err(e) => (Err(e), None),
                },
            };
        let (inode, canon_out) = match resolved_res {
            Ok(node) => {
                if want_creat && want_excl {
                    return Err(Errno::EEXIST);
                }
                let st = node.stat()?;
                let fmode = FileMode::new(st.st_mode);
                if flags.contains(OpenFlags::O_NOFOLLOW) && fmode.is_symlink() && !is_opath {
                    return Err(Errno::ELOOP);
                }
                if flags.contains(OpenFlags::O_DIRECTORY) && !fmode.is_dir() {
                    return Err(Errno::ENOTDIR);
                }
                if !is_opath {
                    if fmode.is_dir() && flags.is_writable() {
                        return Err(Errno::EISDIR);
                    }
                    Self::check_permission(
                        &st,
                        flags.is_readable(),
                        flags.is_writable(),
                        false,
                        uid,
                        gid,
                    )?;
                }
                (node, canonical_opt)
            }
            Err(Errno::ENOENT) if want_creat => {
                if path.ends_with('/') {
                    return Err(Errno::EISDIR);
                }
                let (parent, leaf) = self.resolve_parent_and_leaf(cwd, path, uid, gid)?;
                let created = parent.inode.create(&leaf, mode)?;
                self.dcache
                    .invalidate(parent.mount_id, parent.inode.ino(), &leaf);
                KernelServices::emit_fs_notify(&parent.canonical_path, &leaf, IN_CREATE);
                let full = if parent.canonical_path == "/" {
                    alloc::format!("/{}", leaf)
                } else {
                    alloc::format!("{}/{}", parent.canonical_path, leaf)
                };
                (created, Some(full))
            }
            Err(e) => return Err(e),
        };

        if is_opath {
            return Ok((Arc::new(OPathFile { inode, flags }), canon_out));
        }

        Ok((inode.open(flags)?, canon_out))
    }

    fn find_block_device(&self, source: &str) -> SysResult<Arc<dyn BlockDevice>> {
        let dev_name = source.strip_prefix("/dev/").unwrap_or(source);
        if let Some(d) = self.local_blocks.read().get(dev_name) {
            return Ok(Arc::clone(d));
        }
        KernelServices::block_device_by_name(dev_name).ok_or(Errno::ENODEV)
    }
}

impl Default for Vfs {
    fn default() -> Self {
        Self::new()
    }
}

impl VfsOps for Vfs {
    fn open(
        &self,
        cwd: &str,
        path: &str,
        flags: OpenFlags,
        mode: FileMode,
    ) -> SysResult<Arc<dyn FileOps>> {
        let (uid, gid) = Self::current_creds();
        self.open_as(cwd, path, flags, mode, uid, gid)
    }

    fn open_with_path(
        &self,
        cwd: &str,
        path: &str,
        flags: OpenFlags,
        mode: FileMode,
    ) -> SysResult<(Arc<dyn FileOps>, Option<String>)> {
        let (uid, gid) = Self::current_creds();
        self.open_as_with_path(cwd, path, flags, mode, uid, gid)
    }

    fn lookup(&self, cwd: &str, path: &str, follow_symlinks: bool) -> SysResult<Arc<dyn InodeOps>> {
        let (uid, gid) = Self::current_creds();
        Ok(self
            .resolve_path(cwd, path, follow_symlinks, uid, gid)?
            .inode)
    }

    fn stat(&self, cwd: &str, path: &str, follow_symlinks: bool) -> SysResult<KStat> {
        let (uid, gid) = Self::current_creds();
        let inode = match self.resolve_inode_fast(cwd, path, follow_symlinks, uid, gid) {
            Some(res) => res?.1,
            None => self.resolve_path(cwd, path, follow_symlinks, uid, gid)?.inode,
        };
        inode.stat()
    }

    fn mkdir(&self, cwd: &str, path: &str, mode: FileMode) -> SysResult<()> {
        let (uid, gid) = Self::current_creds();
        let (parent, leaf) = match self.resolve_parent_and_leaf(cwd, path, uid, gid) {
            Ok(pl) => pl,
            Err(Errno::EBUSY) => return Err(Errno::EEXIST),
            Err(Errno::EINVAL) if self.resolve_path(cwd, path, false, uid, gid).is_ok() => {
                return Err(Errno::EEXIST);
            }
            Err(e) => return Err(e),
        };
        let _ = parent.inode.mkdir(&leaf, mode)?;
        self.dcache
            .invalidate(parent.mount_id, parent.inode.ino(), &leaf);
        KernelServices::emit_fs_notify(&parent.canonical_path, &leaf, IN_CREATE | IN_ISDIR);
        Ok(())
    }

    fn unlink(&self, cwd: &str, path: &str) -> SysResult<()> {
        let (uid, gid) = Self::current_creds();
        if path.ends_with('/') {
            let target = self.resolve_path(cwd, path.trim_end_matches('/'), false, uid, gid)?;
            let st = target.inode.stat()?;
            return Err(if FileMode::new(st.st_mode).is_dir() {
                Errno::EISDIR
            } else {
                Errno::ENOTDIR
            });
        }
        let (parent, leaf) = self.resolve_parent_and_leaf(cwd, path, uid, gid)?;
        parent.inode.unlink(&leaf)?;
        self.dcache
            .invalidate(parent.mount_id, parent.inode.ino(), &leaf);
        KernelServices::emit_fs_notify(&parent.canonical_path, &leaf, IN_DELETE);
        Ok(())
    }

    fn rmdir(&self, cwd: &str, path: &str) -> SysResult<()> {
        let (uid, gid) = Self::current_creds();
        let (parent, leaf) = self.resolve_parent_and_leaf(cwd, path, uid, gid)?;
        // Refuse to remove an active mountpoint.
        let target_abs = if parent.canonical_path == "/" {
            alloc::format!("/{}", leaf)
        } else {
            alloc::format!("{}/{}", parent.canonical_path, leaf)
        };
        if self.mounts.mount_at(&target_abs).is_some() {
            return Err(Errno::EBUSY);
        }
        parent.inode.rmdir(&leaf)?;
        self.dcache
            .invalidate(parent.mount_id, parent.inode.ino(), &leaf);
        KernelServices::emit_fs_notify(&parent.canonical_path, &leaf, IN_DELETE | IN_ISDIR);
        Ok(())
    }

    fn rename(&self, cwd: &str, old_path: &str, new_path: &str) -> SysResult<()> {
        let (uid, gid) = Self::current_creds();
        let (old_parent, old_leaf) = self.resolve_parent_and_leaf(cwd, old_path, uid, gid)?;
        let (new_parent, new_leaf) = self.resolve_parent_and_leaf(cwd, new_path, uid, gid)?;
        if old_parent.mount_id != new_parent.mount_id {
            return Err(Errno::EXDEV);
        }
        let is_dir = old_parent
            .inode
            .lookup(&old_leaf)
            .and_then(|n| n.stat())
            .map(|st| FileMode::new(st.st_mode).is_dir())
            .unwrap_or(false);
        old_parent
            .inode
            .rename(&old_leaf, &new_parent.inode, &new_leaf)?;
        self.dcache.invalidate_all();
        let dir_bit = if is_dir { IN_ISDIR } else { 0 };
        KernelServices::emit_fs_notify(&old_parent.canonical_path, &old_leaf, IN_MOVED_FROM | dir_bit);
        KernelServices::emit_fs_notify(&new_parent.canonical_path, &new_leaf, IN_MOVED_TO | dir_bit);
        Ok(())
    }

    fn symlink(&self, cwd: &str, target: &str, linkpath: &str) -> SysResult<()> {
        let (uid, gid) = Self::current_creds();
        let (parent, leaf) = self.resolve_parent_and_leaf(cwd, linkpath, uid, gid)?;
        let _ = parent.inode.symlink(&leaf, target)?;
        self.dcache
            .invalidate(parent.mount_id, parent.inode.ino(), &leaf);
        KernelServices::emit_fs_notify(&parent.canonical_path, &leaf, IN_CREATE);
        Ok(())
    }

    fn readlink(&self, cwd: &str, path: &str) -> SysResult<String> {
        let (uid, gid) = Self::current_creds();
        let resolved = self.resolve_path(cwd, path, false, uid, gid)?;
        resolved.inode.readlink()
    }

    fn link(&self, cwd: &str, old_path: &str, new_path: &str) -> SysResult<()> {
        let (uid, gid) = Self::current_creds();
        let target = self.resolve_path(cwd, old_path, false, uid, gid)?;
        let (new_parent, new_leaf) = self.resolve_parent_and_leaf(cwd, new_path, uid, gid)?;
        if target.mount_id != new_parent.mount_id {
            return Err(Errno::EXDEV);
        }
        new_parent.inode.link(&new_leaf, &target.inode)?;
        self.dcache
            .invalidate(new_parent.mount_id, new_parent.inode.ino(), &new_leaf);
        KernelServices::emit_fs_notify(&new_parent.canonical_path, &new_leaf, IN_CREATE);
        Ok(())
    }

    fn mount(&self, source: &str, target: &str, fstype: &str, flags: u64) -> SysResult<()> {
        let (root_inode, fs_ops): (Arc<dyn InodeOps>, Option<Arc<dyn MountedFsOps>>) = match fstype {
            "tmpfs" => {
                let fs = Tmpfs::with_mode(0o1777);
                (fs.root(), Some(fs as Arc<dyn MountedFsOps>))
            }
            "devtmpfs" | "devfs" => (
                self.devfs.root(),
                Some(Arc::clone(&self.devfs) as Arc<dyn MountedFsOps>),
            ),
            "devpts" => (
                self.devpts.root(),
                Some(Arc::clone(&self.devpts) as Arc<dyn MountedFsOps>),
            ),
            "proc" | "procfs" => (
                self.procfs.root(),
                Some(Arc::clone(&self.procfs) as Arc<dyn MountedFsOps>),
            ),
            "sysfs" => (
                self.sysfs.root(),
                Some(Arc::clone(&self.sysfs) as Arc<dyn MountedFsOps>),
            ),
            "ext4" => {
                let dev = self.find_block_device(source)?;
                let fs = Ext4Fs::mount(dev)?;
                (fs.root(), Some(fs as Arc<dyn MountedFsOps>))
            }
            "fat32" | "vfat" | "msdos" => {
                let dev = self.find_block_device(source)?;
                let fs = Fat32Fs::mount(dev)?;
                (fs.root(), Some(fs as Arc<dyn MountedFsOps>))
            }
            _ => return Err(Errno::ENODEV),
        };
        self.mount_inode_with_ops(source, target, fstype, flags, root_inode, fs_ops)
    }

    fn umount(&self, target: &str, _flags: u64) -> SysResult<()> {
        let norm = MountTable::normalize_target(target);
        if let Some(entry) = self.mounts.mount_entry_at(&norm) {
            if let Some(ops) = entry.fs_ops {
                ops.sync()?;
            }
        }
        self.mounts.umount(target)?;
        self.dcache.invalidate_all();
        Ok(())
    }

    fn sync_all(&self) -> SysResult<()> {
        for ops in self.mounts.all_fs_ops() {
            ops.sync()?;
        }
        for dev in KernelServices::block_devices() {
            let _ = dev.flush();
        }
        for dev in self.local_blocks.read().values() {
            let _ = dev.flush();
        }
        Ok(())
    }

    fn statfs(&self, path: &str) -> SysResult<KStatFs> {
        let (uid, gid) = Self::current_creds();
        let resolved = self.resolve_path("/", path, true, uid, gid)?;
        let entry = self
            .mounts
            .entry_by_id(resolved.mount_id)
            .ok_or(Errno::ENOENT)?;
        if let Some(ops) = entry.fs_ops {
            return ops.statfs();
        }
        Ok(default_statfs_for_fstype(&entry.fstype))
    }

    fn create_pipe(&self, flags: OpenFlags) -> SysResult<(Arc<dyn FileOps>, Arc<dyn FileOps>)> {
        create_pipe(flags)
    }

    fn create_eventfd(&self, initval: u64, flags: u32) -> SysResult<Arc<dyn FileOps>> {
        Ok(EventFd::new(initval, flags)?)
    }

    fn create_timerfd(&self, clockid: ClockId, flags: u32) -> SysResult<Arc<dyn FileOps>> {
        Ok(TimerFd::new(clockid, flags)?)
    }

    fn create_epoll(&self, flags: u32) -> SysResult<Arc<dyn FileOps>> {
        Ok(EpollFile::new(flags)?)
    }

    fn mount_initramfs(&self, cpio_data: &[u8]) -> SysResult<usize> {
        let root = self.root_tmpfs.root_inode();
        let n = unpack_cpio_into_tmpfs(&root, cpio_data)?;
        self.dcache.invalidate_all();
        Ok(n)
    }
}
