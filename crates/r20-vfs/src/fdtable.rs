//! Per-process File Descriptor Table (`FdTable`) supporting `O_CLOEXEC`, `dup`/`dup2`/`dup3`,
//! `fcntl`, `close_range`, `execve` close-on-exec cleanup, and `fork` table cloning.

use alloc::sync::Arc;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{LockRank, RwSpinLock};
use r20_core::vfs_iface::{FileOps, OpenFlags};

/// Default per-process soft FD limit (`RLIMIT_NOFILE`).
pub const DEFAULT_MAX_FDS: usize = 1024;
/// Hard ceiling for open file descriptors per process.
pub const HARD_MAX_FDS: usize = 65536;

/// Linux `fcntl` command constants.
pub mod fcntl_cmd {
    pub const F_DUPFD: i32 = 0;
    pub const F_GETFD: i32 = 1;
    pub const F_SETFD: i32 = 2;
    pub const F_GETFL: i32 = 3;
    pub const F_SETFL: i32 = 4;
    pub const F_DUPFD_CLOEXEC: i32 = 1030;
    pub const F_SETPIPE_SZ: i32 = 1031;
    pub const F_GETPIPE_SZ: i32 = 1032;

    pub const FD_CLOEXEC: usize = 1;

    /// `close_range` flags.
    pub const CLOSE_RANGE_UNSHARE: u32 = 1 << 1;
    pub const CLOSE_RANGE_CLOEXEC: u32 = 1 << 2;
}

/// A single slot in a process's file descriptor table.
#[derive(Clone)]
pub struct FdEntry {
    pub file: Arc<dyn FileOps>,
    pub cloexec: bool,
}

struct FdTableInner {
    slots: Vec<Option<FdEntry>>,
    max_fds: usize,
}

/// Thread-safe per-process file descriptor table (shared across `CLONE_FILES` threads via `Arc`).
pub struct FdTable {
    inner: RwSpinLock<FdTableInner>,
}

impl FdTable {
    pub fn new() -> Self {
        Self::with_limit(DEFAULT_MAX_FDS)
    }

    pub fn with_limit(max_fds: usize) -> Self {
        Self {
            inner: RwSpinLock::with_rank(
                FdTableInner {
                    slots: Vec::with_capacity(16),
                    max_fds: max_fds.clamp(1, HARD_MAX_FDS),
                },
                LockRank::Process,
            ),
        }
    }

    /// Return current FD limit (`RLIMIT_NOFILE`).
    pub fn max_fds(&self) -> usize {
        self.inner.read().max_fds
    }

    /// Update FD limit (`RLIMIT_NOFILE`).
    pub fn set_max_fds(&self, limit: usize) -> SysResult<()> {
        if limit == 0 || limit > HARD_MAX_FDS {
            return Err(Errno::EINVAL);
        }
        self.inner.write().max_fds = limit;
        Ok(())
    }

    /// Allocate the lowest available FD `>= 0`.
    pub fn alloc_fd(&self, file: Arc<dyn FileOps>, cloexec: bool) -> SysResult<i32> {
        self.alloc_fd_min(0, file, cloexec)
    }

    /// Allocate the lowest available FD `>= min_fd` (used by `open`, `F_DUPFD`, `F_DUPFD_CLOEXEC`).
    pub fn alloc_fd_min(
        &self,
        min_fd: i32,
        file: Arc<dyn FileOps>,
        cloexec: bool,
    ) -> SysResult<i32> {
        if min_fd < 0 {
            return Err(Errno::EINVAL);
        }
        let start = min_fd as usize;
        let mut inner = self.inner.write();
        if start >= inner.max_fds {
            return Err(Errno::EMFILE);
        }
        for fd in start..inner.slots.len().min(inner.max_fds) {
            if inner.slots[fd].is_none() {
                inner.slots[fd] = Some(FdEntry { file, cloexec });
                return Ok(fd as i32);
            }
        }
        let target = inner.slots.len().max(start);
        if target >= inner.max_fds {
            return Err(Errno::EMFILE);
        }
        if target >= inner.slots.len() {
            inner.slots.resize_with(target + 1, || None);
        }
        inner.slots[target] = Some(FdEntry { file, cloexec });
        Ok(target as i32)
    }

    /// Install a file directly at a specific FD slot (e.g. setting up stdin/stdout/stderr 0/1/2).
    pub fn insert_at(&self, fd: i32, file: Arc<dyn FileOps>, cloexec: bool) -> SysResult<()> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let idx = fd as usize;
        let mut inner = self.inner.write();
        if idx >= inner.max_fds {
            return Err(Errno::EBADF);
        }
        if idx >= inner.slots.len() {
            inner.slots.resize_with(idx + 1, || None);
        }
        inner.slots[idx] = Some(FdEntry { file, cloexec });
        Ok(())
    }

    /// Retrieve the open file description for `fd`.
    pub fn get(&self, fd: i32) -> SysResult<Arc<dyn FileOps>> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let inner = self.inner.read();
        inner
            .slots
            .get(fd as usize)
            .and_then(|s| s.as_ref())
            .map(|e| e.file.clone())
            .ok_or(Errno::EBADF)
    }

    /// Retrieve both the file and its `FD_CLOEXEC` flag.
    pub fn get_entry(&self, fd: i32) -> SysResult<FdEntry> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let inner = self.inner.read();
        inner
            .slots
            .get(fd as usize)
            .and_then(|s| s.as_ref())
            .cloned()
            .ok_or(Errno::EBADF)
    }

    /// Close `fd`, dropping its `Arc<dyn FileOps>` outside the table lock.
    pub fn close(&self, fd: i32) -> SysResult<()> {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        let removed = {
            let mut inner = self.inner.write();
            let slot = inner.slots.get_mut(fd as usize).ok_or(Errno::EBADF)?;
            slot.take().ok_or(Errno::EBADF)?
        };
        drop(removed);
        Ok(())
    }

    /// Linux `close_range(first, last, flags)`.
    pub fn close_range(&self, first: u32, last: u32, flags: u32) -> SysResult<()> {
        if first > last {
            return Err(Errno::EINVAL);
        }
        let valid_flags = fcntl_cmd::CLOSE_RANGE_UNSHARE | fcntl_cmd::CLOSE_RANGE_CLOEXEC;
        if (flags & !valid_flags) != 0 {
            return Err(Errno::EINVAL);
        }
        let mut dropped = Vec::new();
        {
            let mut inner = self.inner.write();
            let end = (last as usize).min(inner.slots.len().saturating_sub(1));
            if (first as usize) < inner.slots.len() {
                for idx in (first as usize)..=end {
                    if (flags & fcntl_cmd::CLOSE_RANGE_CLOEXEC) != 0 {
                        if let Some(entry) = inner.slots[idx].as_mut() {
                            entry.cloexec = true;
                        }
                    } else if let Some(entry) = inner.slots[idx].take() {
                        dropped.push(entry);
                    }
                }
            }
        }
        drop(dropped);
        Ok(())
    }

    /// POSIX `dup(oldfd)` — duplicates `oldfd` to lowest available FD with `cloexec = false`.
    pub fn dup(&self, oldfd: i32) -> SysResult<i32> {
        let file = self.get(oldfd)?;
        self.alloc_fd(file, false)
    }

    /// POSIX `dup2(oldfd, newfd)`.
    pub fn dup2(&self, oldfd: i32, newfd: i32) -> SysResult<i32> {
        if oldfd < 0 || newfd < 0 {
            return Err(Errno::EBADF);
        }
        let old_idx = oldfd as usize;
        let new_idx = newfd as usize;
        let replaced = {
            let mut inner = self.inner.write();
            if new_idx >= inner.max_fds {
                return Err(Errno::EBADF);
            }
            let file = inner
                .slots
                .get(old_idx)
                .and_then(|s| s.as_ref())
                .map(|e| e.file.clone())
                .ok_or(Errno::EBADF)?;
            if old_idx == new_idx {
                return Ok(newfd);
            }
            if new_idx >= inner.slots.len() {
                inner.slots.resize_with(new_idx + 1, || None);
            }
            inner.slots[new_idx].replace(FdEntry {
                file,
                cloexec: false,
            })
        };
        drop(replaced);
        Ok(newfd)
    }

    /// Linux `dup3(oldfd, newfd, flags)`.
    pub fn dup3(&self, oldfd: i32, newfd: i32, flags: OpenFlags) -> SysResult<i32> {
        if oldfd == newfd {
            return Err(Errno::EINVAL);
        }
        if (flags.bits() & !OpenFlags::O_CLOEXEC.bits()) != 0 {
            return Err(Errno::EINVAL);
        }
        if oldfd < 0 || newfd < 0 {
            return Err(Errno::EBADF);
        }
        let cloexec = flags.is_cloexec();
        let old_idx = oldfd as usize;
        let new_idx = newfd as usize;
        let replaced = {
            let mut inner = self.inner.write();
            if new_idx >= inner.max_fds {
                return Err(Errno::EBADF);
            }
            let file = inner
                .slots
                .get(old_idx)
                .and_then(|s| s.as_ref())
                .map(|e| e.file.clone())
                .ok_or(Errno::EBADF)?;
            if new_idx >= inner.slots.len() {
                inner.slots.resize_with(new_idx + 1, || None);
            }
            inner.slots[new_idx].replace(FdEntry { file, cloexec })
        };
        drop(replaced);
        Ok(newfd)
    }

    /// Linux `fcntl(fd, cmd, arg)`.
    pub fn fcntl(&self, fd: i32, cmd: i32, arg: usize) -> SysResult<usize> {
        use fcntl_cmd::*;
        match cmd {
            F_DUPFD => {
                let min_fd = i32::try_from(arg).map_err(|_| Errno::EINVAL)?;
                let file = self.get(fd)?;
                Ok(self.alloc_fd_min(min_fd, file, false)? as usize)
            }
            F_DUPFD_CLOEXEC => {
                let min_fd = i32::try_from(arg).map_err(|_| Errno::EINVAL)?;
                let file = self.get(fd)?;
                Ok(self.alloc_fd_min(min_fd, file, true)? as usize)
            }
            F_GETFD => {
                let entry = self.get_entry(fd)?;
                Ok(if entry.cloexec { FD_CLOEXEC } else { 0 })
            }
            F_SETFD => {
                if fd < 0 {
                    return Err(Errno::EBADF);
                }
                let mut inner = self.inner.write();
                let entry = inner
                    .slots
                    .get_mut(fd as usize)
                    .and_then(|s| s.as_mut())
                    .ok_or(Errno::EBADF)?;
                entry.cloexec = (arg & FD_CLOEXEC) != 0;
                Ok(0)
            }
            F_GETFL => {
                let file = self.get(fd)?;
                Ok(file.flags().bits() as usize)
            }
            F_SETFL => {
                let file = self.get(fd)?;
                // POSIX/Linux: F_SETFL can only modify O_APPEND, O_NONBLOCK, O_DIRECT, O_DSYNC;
                // access mode and creation flags are preserved.
                let mutable_mask = OpenFlags::O_APPEND.bits()
                    | OpenFlags::O_NONBLOCK.bits()
                    | OpenFlags::O_DIRECT.bits()
                    | OpenFlags::O_DSYNC.bits();
                let cur = file.flags().bits();
                let updated = (cur & !mutable_mask) | ((arg as u32) & mutable_mask);
                file.set_flags(OpenFlags(updated))?;
                Ok(0)
            }
            F_GETPIPE_SZ => {
                let file = self.get(fd)?;
                crate::pipe::pipe_get_size(file.as_ref())
            }
            F_SETPIPE_SZ => {
                let file = self.get(fd)?;
                crate::pipe::pipe_set_size(file.as_ref(), arg)
            }
            _ => Err(Errno::EINVAL),
        }
    }

    /// Close all descriptors marked `FD_CLOEXEC` (invoked on `execve`).
    pub fn close_on_exec(&self) {
        let mut dropped = Vec::new();
        {
            let mut inner = self.inner.write();
            for slot in &mut inner.slots {
                if let Some(entry) = slot {
                    if entry.cloexec {
                        if let Some(old) = slot.take() {
                            dropped.push(old);
                        }
                    }
                }
            }
        }
        drop(dropped);
    }

    /// Deep-clone the FD table for `fork()` (child shares open file descriptions `Arc<dyn FileOps>`
    /// but owns an independent descriptor slot array).
    pub fn fork_clone(&self) -> Self {
        let inner = self.inner.read();
        Self {
            inner: RwSpinLock::with_rank(
                FdTableInner {
                    slots: inner.slots.clone(),
                    max_fds: inner.max_fds,
                },
                LockRank::Process,
            ),
        }
    }

    /// Return all currently open `(fd, FdEntry)` pairs (for `/proc/<pid>/fd`).
    pub fn list_open(&self) -> Vec<(i32, FdEntry)> {
        let inner = self.inner.read();
        inner
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_ref().map(|e| (i as i32, e.clone())))
            .collect()
    }

    /// Count of currently open descriptors.
    pub fn open_count(&self) -> usize {
        self.inner
            .read()
            .slots
            .iter()
            .filter(|s| s.is_some())
            .count()
    }
}

impl Default for FdTable {
    fn default() -> Self {
        Self::new()
    }
}
