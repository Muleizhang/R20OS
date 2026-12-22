//! `SeqLock`-versioned global MountTable supporting mount stacking, longest-prefix resolution,
//! cross-mount `..` traversal, and `/proc/mounts` enumeration.

use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{LockRank, RwSpinLock, SeqLock};
use r20_core::vfs_iface::{InodeOps, KStatFs};

/// Linux `statfs` filesystem magic numbers (`f_type`).
pub const EXT4_SUPER_MAGIC: u64 = 0xEF53;
pub const TMPFS_MAGIC: u64 = 0x0102_1994;
pub const DEVPTS_SUPER_MAGIC: u64 = 0x1CD1;
pub const PROC_SUPER_MAGIC: u64 = 0x9FA0;
pub const SYSFS_MAGIC: u64 = 0x6265_6572;
pub const MSDOS_SUPER_MAGIC: u64 = 0x4D44;

/// Filesystem-level control hooks (`sync`, `statfs`) attached to a [`MountEntry`].
pub trait MountedFsOps: Send + Sync {
    fn sync(&self) -> SysResult<()> {
        Ok(())
    }

    fn statfs(&self) -> SysResult<KStatFs>;
}

/// Fallback `KStatFs` when a raw inode mount was attached without explicit [`MountedFsOps`].
pub fn default_statfs_for_fstype(fstype: &str) -> KStatFs {
    let f_type = match fstype {
        "ext4" | "ext3" | "ext2" => EXT4_SUPER_MAGIC,
        "tmpfs" | "devtmpfs" | "devfs" => TMPFS_MAGIC,
        "devpts" => DEVPTS_SUPER_MAGIC,
        "proc" | "procfs" => PROC_SUPER_MAGIC,
        "sysfs" => SYSFS_MAGIC,
        "fat32" | "vfat" | "msdos" => MSDOS_SUPER_MAGIC,
        _ => TMPFS_MAGIC,
    };
    let is_pseudo = matches!(
        fstype,
        "proc" | "procfs" | "sysfs" | "devpts"
    );
    KStatFs {
        f_type,
        f_bsize: 4096,
        f_blocks: if is_pseudo { 0 } else { 65536 },
        f_bfree: if is_pseudo { 0 } else { 65536 },
        f_bavail: if is_pseudo { 0 } else { 65536 },
        f_files: if is_pseudo { 0 } else { 65536 },
        f_ffree: if is_pseudo { 0 } else { 65536 },
        f_namelen: 255,
        f_frsize: 4096,
        f_flags: 0,
    }
}

/// Snapshot metadata stored inside a [`SeqLock`] for fast lock-free mount generation checks.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct MountVersion {
    pub generation: u64,
    pub mount_count: usize,
}

/// A single active mount point entry.
#[derive(Clone)]
pub struct MountEntry {
    pub id: u64,
    pub source: String,
    pub target: String,
    pub fstype: String,
    pub flags: u64,
    pub cacheable: bool,
    pub root: Arc<dyn InodeOps>,
    pub fs_ops: Option<Arc<dyn MountedFsOps>>,
}

/// Public summary of a mount point (for `/proc/mounts` and diagnostics).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MountInfo {
    pub id: u64,
    pub source: String,
    pub target: String,
    pub fstype: String,
    pub flags: u64,
}

/// Mount table guarded by a [`SeqLock<MountVersion>`] for lock-free generation validation and a
/// [`RwSpinLock`] (`LockRank::Mount`) for concurrent mount lookups.
pub struct MountTable {
    version: SeqLock<MountVersion>,
    mounts: RwSpinLock<Vec<MountEntry>>,
}

impl MountTable {
    pub const fn new() -> Self {
        Self {
            version: SeqLock::new(MountVersion {
                generation: 1,
                mount_count: 0,
            }),
            mounts: RwSpinLock::with_rank(Vec::new(), LockRank::Mount),
        }
    }

    /// Lock-free read of the current mount version snapshot via [`SeqLock`].
    #[inline]
    pub fn version(&self) -> MountVersion {
        self.version.read()
    }

    /// Monotonic generation number incremented on every mount or unmount.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.version.read().generation
    }

    /// Normalize a mount target path (canonical absolute path, no trailing slash except `"/"`).
    pub fn normalize_target(path: &str) -> String {
        let mut parts: Vec<&str> = Vec::new();
        for comp in path.split('/') {
            match comp {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                name => parts.push(name),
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

    /// Register or stack a mount at `target`.
    pub fn mount(
        &self,
        source: &str,
        target: &str,
        fstype: &str,
        flags: u64,
        root: Arc<dyn InodeOps>,
    ) -> SysResult<u64> {
        self.mount_with_ops(source, target, fstype, flags, root, None)
    }

    /// Register or stack a mount at `target` with optional filesystem control hooks (`sync`/`statfs`).
    pub fn mount_with_ops(
        &self,
        source: &str,
        target: &str,
        fstype: &str,
        flags: u64,
        root: Arc<dyn InodeOps>,
        fs_ops: Option<Arc<dyn MountedFsOps>>,
    ) -> SysResult<u64> {
        let norm_target = Self::normalize_target(target);
        let mut mounts = self.mounts.write();
        let next_gen = self.version.read().generation.wrapping_add(1).max(1);
        let cacheable = !matches!(
            fstype,
            "proc" | "procfs" | "devtmpfs" | "devfs" | "devpts" | "sysfs"
        );
        let entry = MountEntry {
            id: next_gen,
            source: source.to_string(),
            target: norm_target,
            fstype: fstype.to_string(),
            flags,
            cacheable,
            root,
            fs_ops,
        };
        mounts.push(entry);
        let count = mounts.len();
        self.version.write(MountVersion {
            generation: next_gen,
            mount_count: count,
        });
        Ok(next_gen)
    }

    /// Unmount the most recently stacked mount at `target`. Refuses to unmount `"/"`.
    pub fn umount(&self, target: &str) -> SysResult<MountEntry> {
        let norm_target = Self::normalize_target(target);
        if norm_target == "/" {
            return Err(Errno::EBUSY);
        }
        let mut mounts = self.mounts.write();
        // Refuse if any active child mount sits underneath this target.
        let prefix = alloc::format!("{}/", norm_target);
        if mounts.iter().any(|m| m.target.starts_with(&prefix)) {
            return Err(Errno::EBUSY);
        }
        let pos = mounts
            .iter()
            .rposition(|m| m.target == norm_target)
            .ok_or(Errno::EINVAL)?;
        let removed = mounts.remove(pos);
        let next_gen = self.version.read().generation.wrapping_add(1).max(1);
        let count = mounts.len();
        self.version.write(MountVersion {
            generation: next_gen,
            mount_count: count,
        });
        Ok(removed)
    }

    /// Return the root inode mounted at `"/"`, if any.
    pub fn root_inode(&self) -> Option<Arc<dyn InodeOps>> {
        let mounts = self.mounts.read();
        mounts
            .iter()
            .rev()
            .find(|m| m.target == "/")
            .map(|m| m.root.clone())
    }

    /// Check whether an exact mount exists at `abs_path`, returning the mounted root inode and
    /// mount id if present.
    pub fn mount_at(&self, abs_path: &str) -> Option<(u64, Arc<dyn InodeOps>)> {
        let mounts = self.mounts.read();
        mounts
            .iter()
            .rev()
            .find(|m| m.target == abs_path)
            .map(|m| (m.id, m.root.clone()))
    }

    /// Zero-allocation longest-prefix mount lookup for a clean canonical absolute path
    /// (no `.`, `..`, or `//`). Returns `(mount_id, cacheable, root_inode, relative_subpath)`
    /// in a single read-lock acquisition without cloning any `MountEntry` strings.
    pub fn resolve_clean_mount<'a>(
        &self,
        abs_path: &'a str,
    ) -> Option<(u64, bool, Arc<dyn InodeOps>, &'a str)> {
        let mounts = self.mounts.read();
        let mut best_idx: Option<usize> = None;
        let mut best_len: usize = 0;

        for (i, m) in mounts.iter().enumerate() {
            if m.target == "/" {
                if best_idx.is_none() || best_len <= 1 {
                    best_idx = Some(i);
                    best_len = 1;
                }
            } else if abs_path == m.target {
                if m.target.len() >= best_len {
                    best_idx = Some(i);
                    best_len = m.target.len();
                }
            } else if abs_path.starts_with(&m.target)
                && abs_path.as_bytes().get(m.target.len()) == Some(&b'/')
            {
                if m.target.len() >= best_len {
                    best_idx = Some(i);
                    best_len = m.target.len();
                }
            }
        }

        let m = &mounts[best_idx?];
        let rel = if m.target == "/" {
            abs_path.trim_start_matches('/')
        } else if abs_path.len() == m.target.len() {
            ""
        } else {
            &abs_path[m.target.len() + 1..]
        };
        Some((m.id, m.cacheable, Arc::clone(&m.root), rel))
    }

    /// Find the longest mount prefix matching canonical `abs_path`.
    /// Returns `(mount_entry, relative_subpath)` where `relative_subpath` has no leading `'/'`.
    pub fn resolve_mount<'a>(&self, abs_path: &'a str) -> Option<(MountEntry, &'a str)> {
        let mounts = self.mounts.read();
        let mut best_idx: Option<usize> = None;
        let mut best_len: usize = 0;

        for (i, m) in mounts.iter().enumerate() {
            if m.target == "/" {
                if best_idx.is_none() || best_len <= 1 {
                    best_idx = Some(i);
                    best_len = 1;
                }
            } else if abs_path == m.target {
                if m.target.len() >= best_len {
                    best_idx = Some(i);
                    best_len = m.target.len();
                }
            } else if abs_path.starts_with(&m.target)
                && abs_path.as_bytes().get(m.target.len()) == Some(&b'/')
            {
                if m.target.len() >= best_len {
                    best_idx = Some(i);
                    best_len = m.target.len();
                }
            }
        }

        let idx = best_idx?;
        let entry = mounts[idx].clone();
        let rel = if entry.target == "/" {
            abs_path.trim_start_matches('/')
        } else if abs_path.len() == entry.target.len() {
            ""
        } else {
            &abs_path[entry.target.len() + 1..]
        };
        Some((entry, rel))
    }

    /// Return the full [`MountEntry`] for an exact mount at `abs_path`, if present.
    pub fn mount_entry_at(&self, abs_path: &str) -> Option<MountEntry> {
        let mounts = self.mounts.read();
        mounts.iter().rev().find(|m| m.target == abs_path).cloned()
    }

    /// Return the full [`MountEntry`] matching `mount_id`, if active.
    pub fn entry_by_id(&self, mount_id: u64) -> Option<MountEntry> {
        let mounts = self.mounts.read();
        mounts.iter().rev().find(|m| m.id == mount_id).cloned()
    }

    /// Return whether `mount_id` belongs to a `proc` filesystem mount.
    pub fn is_proc_mount(&self, mount_id: u64) -> bool {
        let mounts = self.mounts.read();
        mounts
            .iter()
            .rev()
            .find(|m| m.id == mount_id)
            .map(|m| matches!(m.fstype.as_str(), "proc" | "procfs"))
            .unwrap_or(false)
    }

    /// Collect all attached [`MountedFsOps`] handles across active mounts (for `sync_all`).
    pub fn all_fs_ops(&self) -> Vec<Arc<dyn MountedFsOps>> {
        let mounts = self.mounts.read();
        mounts
            .iter()
            .filter_map(|m| m.fs_ops.as_ref().map(Arc::clone))
            .collect()
    }

    /// Return whether dentries belonging to `mount_id` may be cached in `Dcache`.
    /// Dynamic pseudo-filesystems (`proc`, `devtmpfs`, `devpts`, `sysfs`) return `false`.
    pub fn is_cacheable(&self, mount_id: u64) -> bool {
        let mounts = self.mounts.read();
        mounts
            .iter()
            .rev()
            .find(|m| m.id == mount_id)
            .map(|m| m.cacheable)
            .unwrap_or(false)
    }

    /// Snapshot all active mounts (for `/proc/mounts`).
    pub fn list(&self) -> Vec<MountInfo> {
        let mounts = self.mounts.read();
        mounts
            .iter()
            .map(|m| MountInfo {
                id: m.id,
                source: m.source.clone(),
                target: m.target.clone(),
                fstype: m.fstype.clone(),
                flags: m.flags,
            })
            .collect()
    }
}

impl Default for MountTable {
    fn default() -> Self {
        Self::new()
    }
}
