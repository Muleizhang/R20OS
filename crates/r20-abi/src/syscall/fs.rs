//! File, VFS, FD table, pipe/splice/sendfile/tee/copy_file_range, stat/statx,
//! mount, memfd, eventfd, timerfd, epoll, poll, and pselect6 syscall handlers.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::Ordering;

use r20_core::addr::{align_up, VirtAddr};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::ArchKind;
use r20_core::sched_iface::SignalSet;
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock, WaitQueue, WaitToken};
use r20_core::time::{ClockId, Timespec, Timeval};
use r20_core::vfs_iface::{FileMode, FileOps, KStat, KStatFs, OpenFlags, SeekFrom};

use crate::process::{
    current_clock_timespec, current_process, drive_io_poll_flags, fcntl_record_lock,
    is_clean_abs_path, monotonic_now_ns, normalize_path, release_posix_locks_on_close, AbiEpoll,
    FdEntry, SocketFdAdapter, DEFAULT_PIPE_CAPACITY,
};
#[cfg(test)]
use crate::process::{
    create_abi_pipe, AbiEventFd, AbiMemFd, AbiPipeRead, AbiPipeWrite, AbiTimerFd,
};
use crate::syscall::net::maybe_deliver_sigpipe;
use crate::types::{
    open_flags_from_user, open_flags_to_user, pod_as_bytes, EpollEvent, EpollEventGeneric,
    EpollEventX86_64, ITimerSpec, IfConf, IfReq, IoVec, LinuxFlock, OpenHow, PollFd, PselectSigArg,
    SockAddrIn, StatFs, StatGeneric64, StatX86_64, Statx, UtimBuf, AF_INET, ARPHRD_ETHER,
    ARPHRD_LOOPBACK, AT_EMPTY_PATH, AT_REMOVEDIR, AT_SYMLINK_NOFOLLOW, CLOSE_RANGE_CLOEXEC,
    CLOSE_RANGE_UNSHARE, EFD_CLOEXEC, EPOLL_CLOEXEC, EPOLL_CTL_DEL, FD_CLOEXEC, FIOCLEX, FIONBIO,
    FIONCLEX, FIONREAD, F_ADD_SEALS, F_DUPFD, F_DUPFD_CLOEXEC, F_GETFD, F_GETFL, F_GETLK,
    F_GETOWN, F_GETPIPE_SZ, F_GET_SEALS, F_OFD_GETLK, F_OFD_SETLK, F_OFD_SETLKW, F_SETFD, F_SETFL,
    F_SETLK, F_SETLKW, F_SETOWN, F_SETPIPE_SZ, MFD_CLOEXEC, RENAME_NOREPLACE, RWF_SUPPORTED,
    SEEK_CUR, SEEK_END, SEEK_SET, SIG_SETMASK, SIOCGIFADDR, SIOCGIFBRDADDR, SIOCGIFCONF,
    SIOCGIFFLAGS, SIOCGIFHWADDR, SIOCGIFINDEX, SIOCGIFMTU, SIOCGIFNAME, SIOCGIFNETMASK,
    SIOCGIFTXQLEN, TFD_CLOEXEC, UTIME_NOW, UTIME_OMIT,
};
use crate::usercopy::{
    copy_from_user, copy_to_user, read_user_cstr, read_user_val, validate_user_range,
    with_user_cstr, write_user_val, MAX_USER_RW_LEN, PATH_MAX, UIO_MAXIOV,
};

/// Stack buffer threshold for zero-heap-allocation hot-path I/O syscalls.
const STACK_IO_BUF: usize = 4096;
/// Pooled reusable bounce buffer size (64 KiB) for large `read`/`write`/`pread`/`pwrite`.
const POOL_IO_BUF: usize = 65536;
const POOL_IO_MAX_BUFS: usize = 16;

/// Lock-light pool of reusable 64 KiB I/O bounce buffers (never held across blocking I/O).
/// Eliminates buddy page allocation + 64 KiB zero-fill + free on every 64 KiB read/write!
static IO_SCRATCH_POOL: SpinLock<Vec<Vec<u8>>> =
    SpinLock::with_rank(Vec::new(), LockRank::File);

struct PooledIoBuf(Vec<u8>);

impl PooledIoBuf {
    #[inline]
    fn acquire(len: usize) -> Self {
        if len <= POOL_IO_BUF {
            if let Some(buf) = IO_SCRATCH_POOL.lock().pop() {
                return Self(buf);
            }
            return Self(vec![0u8; POOL_IO_BUF]);
        }
        Self(vec![0u8; len])
    }
}

impl Drop for PooledIoBuf {
    #[inline]
    fn drop(&mut self) {
        if self.0.len() == POOL_IO_BUF {
            let mut pool = IO_SCRATCH_POOL.lock();
            if pool.len() < POOL_IO_MAX_BUFS {
                pool.push(core::mem::take(&mut self.0));
            }
        }
    }
}

/// Invoke `f` with a zeroed stack slice of exact length `len` (`<= STACK_IO_BUF`), avoiding
/// zeroing unused tail bytes on small `read`/`write`/`pread`/`pwrite` syscalls.
#[inline(always)]
fn with_stack_io_buf<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    let mut raw = [core::mem::MaybeUninit::<u8>::uninit(); STACK_IO_BUF];
    let ptr = raw.as_mut_ptr() as *mut u8;
    // SAFETY: `len <= STACK_IO_BUF`; we initialize `[0..len)` before constructing `&mut [u8]`.
    let slice = unsafe {
        core::ptr::write_bytes(ptr, 0, len);
        core::slice::from_raw_parts_mut(ptr, len)
    };
    f(slice)
}

#[inline]
fn get_fd_file(fd: i32) -> SysResult<Arc<dyn FileOps>> {
    let proc = current_process();
    let res = proc.fd_table.lock().get_file(fd);
    res
}

#[inline]
fn get_two_fd_files(fd1: i32, fd2: i32) -> SysResult<(Arc<dyn FileOps>, Arc<dyn FileOps>)> {
    let proc = current_process();
    let res = proc.fd_table.lock().get_two_files(fd1, fd2);
    res
}

fn write_arch_stat(arch: ArchKind, statbuf: usize, ks: &KStat) -> SysResult<()> {
    let va = VirtAddr::new(statbuf as u64);
    match arch {
        ArchKind::X86_64 => {
            let st = StatX86_64::from_kstat(ks);
            write_user_val(va, &st)
        }
        ArchKind::Aarch64 | ArchKind::Riscv64 | ArchKind::Loongarch64 => {
            let st = StatGeneric64::from_kstat(ks);
            write_user_val(va, &st)
        }
    }
}

fn read_iovecs(iov_ptr: usize, iovcnt: usize) -> SysResult<Vec<IoVec>> {
    if iovcnt > UIO_MAXIOV {
        return Err(Errno::EINVAL);
    }
    let mut out = Vec::with_capacity(iovcnt);
    let base = VirtAddr::new(iov_ptr as u64);
    for i in 0..iovcnt {
        let va = base
            .checked_add((i * size_of::<IoVec>()) as u64)
            .ok_or(Errno::EFAULT)?;
        let iv: IoVec = read_user_val(va)?;
        out.push(iv);
    }
    Ok(out)
}

// =============================================================================
// Basic I/O: read, write, pread64, pwrite64, readv, writev, preadv, pwritev
// =============================================================================

pub fn sys_read(fd: i32, buf_ptr: usize, count: usize) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    if count == 0 {
        return Ok(0);
    }
    let len = count.min(MAX_USER_RW_LEN);
    let va = VirtAddr::new(buf_ptr as u64);
    validate_user_range(va, len)?;
    if len <= STACK_IO_BUF {
        return with_stack_io_buf(len, |buf| {
            let n = file.read(buf)?;
            if n > 0 {
                copy_to_user(va, &buf[..n])?;
            }
            Ok(n)
        });
    }
    let mut kbuf = PooledIoBuf::acquire(len);
    let n = file.read(&mut kbuf.0[..len])?;
    if n > 0 {
        copy_to_user(va, &kbuf.0[..n])?;
    }
    Ok(n)
}

pub fn sys_write(fd: i32, buf_ptr: usize, count: usize) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    if count == 0 {
        return Ok(0);
    }
    let len = count.min(MAX_USER_RW_LEN);
    let va = VirtAddr::new(buf_ptr as u64);
    let res = if len <= STACK_IO_BUF {
        with_stack_io_buf(len, |buf| {
            copy_from_user(buf, va)?;
            file.write(buf)
        })
    } else {
        let mut kbuf = PooledIoBuf::acquire(len);
        copy_from_user(&mut kbuf.0[..len], va)?;
        file.write(&kbuf.0[..len])
    };
    maybe_deliver_sigpipe(res, 0)
}

pub fn sys_pread64(fd: i32, buf_ptr: usize, count: usize, offset: i64) -> SysResult<usize> {
    if offset < 0 {
        return Err(Errno::EINVAL);
    }
    let file = get_fd_file(fd)?;
    if count == 0 {
        return Ok(0);
    }
    let len = count.min(MAX_USER_RW_LEN);
    let va = VirtAddr::new(buf_ptr as u64);
    validate_user_range(va, len)?;
    if len <= STACK_IO_BUF {
        return with_stack_io_buf(len, |buf| {
            let n = file.pread(offset as u64, buf)?;
            if n > 0 {
                copy_to_user(va, &buf[..n])?;
            }
            Ok(n)
        });
    }
    let mut kbuf = PooledIoBuf::acquire(len);
    let n = file.pread(offset as u64, &mut kbuf.0[..len])?;
    if n > 0 {
        copy_to_user(va, &kbuf.0[..n])?;
    }
    Ok(n)
}

pub fn sys_pwrite64(fd: i32, buf_ptr: usize, count: usize, offset: i64) -> SysResult<usize> {
    if offset < 0 {
        return Err(Errno::EINVAL);
    }
    let file = get_fd_file(fd)?;
    if count == 0 {
        return Ok(0);
    }
    let len = count.min(MAX_USER_RW_LEN);
    let va = VirtAddr::new(buf_ptr as u64);
    if len <= STACK_IO_BUF {
        return with_stack_io_buf(len, |buf| {
            copy_from_user(buf, va)?;
            file.pwrite(offset as u64, buf)
        });
    }
    let mut kbuf = PooledIoBuf::acquire(len);
    copy_from_user(&mut kbuf.0[..len], va)?;
    file.pwrite(offset as u64, &kbuf.0[..len])
}

pub fn sys_readv(fd: i32, iov_ptr: usize, iovcnt: usize) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    let iovecs = read_iovecs(iov_ptr, iovcnt)?;
    let mut total = 0usize;
    for iv in iovecs {
        if iv.iov_len == 0 {
            continue;
        }
        let len = (iv.iov_len as usize).min(MAX_USER_RW_LEN.saturating_sub(total));
        if len == 0 {
            break;
        }
        let va = VirtAddr::new(iv.iov_base);
        validate_user_range(va, len)?;
        let mut kbuf = vec![0u8; len];
        match file.read(&mut kbuf) {
            Ok(0) => break,
            Ok(n) => {
                copy_to_user(va, &kbuf[..n])?;
                total += n;
                if n < len {
                    break;
                }
            }
            Err(e) if total > 0 => {
                let _ = e;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

pub fn sys_writev(fd: i32, iov_ptr: usize, iovcnt: usize) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    let iovecs = read_iovecs(iov_ptr, iovcnt)?;
    let mut total = 0usize;
    for iv in iovecs {
        if iv.iov_len == 0 {
            continue;
        }
        let len = (iv.iov_len as usize).min(MAX_USER_RW_LEN.saturating_sub(total));
        if len == 0 {
            break;
        }
        let va = VirtAddr::new(iv.iov_base);
        let mut kbuf = vec![0u8; len];
        copy_from_user(&mut kbuf, va)?;
        match file.write(&kbuf) {
            Ok(n) => {
                total += n;
                if n < len {
                    break;
                }
            }
            Err(e) if total > 0 => {
                let _ = e;
                break;
            }
            Err(e) => return maybe_deliver_sigpipe(Err(e), 0),
        }
    }
    Ok(total)
}

pub fn sys_preadv(fd: i32, iov_ptr: usize, iovcnt: usize, offset: i64) -> SysResult<usize> {
    if offset < 0 {
        return Err(Errno::EINVAL);
    }
    let file = get_fd_file(fd)?;
    let iovecs = read_iovecs(iov_ptr, iovcnt)?;
    let mut cur_off = offset as u64;
    let mut total = 0usize;
    for iv in iovecs {
        if iv.iov_len == 0 {
            continue;
        }
        let len = (iv.iov_len as usize).min(MAX_USER_RW_LEN.saturating_sub(total));
        if len == 0 {
            break;
        }
        let va = VirtAddr::new(iv.iov_base);
        validate_user_range(va, len)?;
        let mut kbuf = vec![0u8; len];
        match file.pread(cur_off, &mut kbuf) {
            Ok(0) => break,
            Ok(n) => {
                copy_to_user(va, &kbuf[..n])?;
                total += n;
                cur_off = cur_off.saturating_add(n as u64);
                if n < len {
                    break;
                }
            }
            Err(e) if total > 0 => {
                let _ = e;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

pub fn sys_pwritev(fd: i32, iov_ptr: usize, iovcnt: usize, offset: i64) -> SysResult<usize> {
    if offset < 0 {
        return Err(Errno::EINVAL);
    }
    let file = get_fd_file(fd)?;
    let iovecs = read_iovecs(iov_ptr, iovcnt)?;
    let mut cur_off = offset as u64;
    let mut total = 0usize;
    for iv in iovecs {
        if iv.iov_len == 0 {
            continue;
        }
        let len = (iv.iov_len as usize).min(MAX_USER_RW_LEN.saturating_sub(total));
        if len == 0 {
            break;
        }
        let va = VirtAddr::new(iv.iov_base);
        let mut kbuf = vec![0u8; len];
        copy_from_user(&mut kbuf, va)?;
        match file.pwrite(cur_off, &kbuf) {
            Ok(n) => {
                total += n;
                cur_off = cur_off.saturating_add(n as u64);
                if n < len {
                    break;
                }
            }
            Err(e) if total > 0 => {
                let _ = e;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

pub fn sys_preadv2(
    fd: i32,
    iov_ptr: usize,
    iovcnt: usize,
    offset: i64,
    flags: u32,
) -> SysResult<usize> {
    if (flags & !RWF_SUPPORTED) != 0 {
        return Err(Errno::EOPNOTSUPP);
    }
    if offset == -1 {
        sys_readv(fd, iov_ptr, iovcnt)
    } else {
        sys_preadv(fd, iov_ptr, iovcnt, offset)
    }
}

pub fn sys_pwritev2(
    fd: i32,
    iov_ptr: usize,
    iovcnt: usize,
    offset: i64,
    flags: u32,
) -> SysResult<usize> {
    if (flags & !RWF_SUPPORTED) != 0 {
        return Err(Errno::EOPNOTSUPP);
    }
    if offset == -1 {
        sys_writev(fd, iov_ptr, iovcnt)
    } else {
        sys_pwritev(fd, iov_ptr, iovcnt, offset)
    }
}

// =============================================================================
// Open / Close / Seek / Stat / Directory / Metadata
// =============================================================================

pub fn sys_openat(
    arch: ArchKind,
    dirfd: i32,
    pathname: usize,
    raw_flags: u32,
    mode: u32,
) -> SysResult<usize> {
    let flags = open_flags_from_user(arch, raw_flags);
    let proc = current_process();
    let umask = proc.umask.load(Ordering::Relaxed);
    let eff_mode = FileMode::reg(mode & !umask & 0o7777);
    let vfs = KernelServices::vfs().ok_or(Errno::ENOENT)?;

    with_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX, |path| {
        proc.with_at_base(dirfd, path, |base| {
            let (file, canonical_opt) = vfs.open_with_path(base, path, flags, eff_mode)?;
            let full_path: Arc<str> = if let Some(canon) = canonical_opt {
                Arc::from(canon)
            } else if is_clean_abs_path(path) {
                Arc::from(path)
            } else {
                Arc::from(normalize_path(base, path))
            };
            let fd = proc
                .fd_table
                .lock()
                .alloc(file, flags.is_cloexec(), Some(full_path))?;
            Ok(fd as usize)
        })
    })
}

pub fn sys_openat2(
    arch: ArchKind,
    dirfd: i32,
    pathname: usize,
    how_ptr: usize,
    size: usize,
) -> SysResult<usize> {
    if size < size_of::<OpenHow>() {
        return Err(Errno::EINVAL);
    }
    let how: OpenHow = read_user_val(VirtAddr::new(how_ptr as u64))?;
    sys_openat(arch, dirfd, pathname, how.flags as u32, how.mode as u32)
}

pub fn sys_close(fd: i32) -> SysResult<usize> {
    let proc = current_process();
    let entry = proc.fd_table.lock().remove(fd)?;
    crate::process::prune_flocks_for_file(&entry.file);
    release_posix_locks_on_close(proc.pid, &entry.file);
    Ok(0)
}

pub fn sys_close_range(first: u32, last: u32, flags: u32) -> SysResult<usize> {
    if first > last {
        return Err(Errno::EINVAL);
    }
    let known = CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC;
    if (flags & !known) != 0 {
        return Err(Errno::EINVAL);
    }
    let proc = current_process();
    proc.fd_table
        .lock()
        .close_range(first, last, (flags & CLOSE_RANGE_CLOEXEC) != 0);
    Ok(0)
}

pub fn sys_lseek(fd: i32, offset: i64, whence: i32) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    let seek_from = match whence {
        SEEK_SET => {
            if offset < 0 {
                return Err(Errno::EINVAL);
            }
            SeekFrom::Start(offset as u64)
        }
        SEEK_CUR => SeekFrom::Current(offset),
        SEEK_END => SeekFrom::End(offset),
        _ => return Err(Errno::EINVAL),
    };
    let pos = file.seek(seek_from)?;
    if offset == 0 && whence == SEEK_SET {
        let _ = current_process().fd_table.lock().set_dir_offset(fd, 0);
    }
    Ok(pos as usize)
}

pub fn sys_fstat(arch: ArchKind, fd: i32, statbuf: usize) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    let ks = file.stat()?;
    write_arch_stat(arch, statbuf, &ks)?;
    Ok(0)
}

pub fn sys_newfstatat(
    arch: ArchKind,
    dirfd: i32,
    pathname: usize,
    statbuf: usize,
    flags: u32,
) -> SysResult<usize> {
    let ks = with_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX, |path| {
        if path.is_empty() && (flags & AT_EMPTY_PATH) != 0 {
            get_fd_file(dirfd)?.stat()
        } else {
            let vfs = KernelServices::vfs().ok_or(Errno::ENOENT)?;
            let follow = (flags & AT_SYMLINK_NOFOLLOW) == 0;
            if path.starts_with('/') {
                vfs.stat("/", path, follow)
            } else {
                current_process().with_at_base(dirfd, path, |base| vfs.stat(base, path, follow))
            }
        }
    })?;
    write_arch_stat(arch, statbuf, &ks)?;
    Ok(0)
}

pub fn sys_statx(
    dirfd: i32,
    pathname: usize,
    flags: u32,
    _mask: u32,
    statxbuf: usize,
) -> SysResult<usize> {
    let ks = with_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX, |path| {
        if path.is_empty() && (flags & AT_EMPTY_PATH) != 0 {
            get_fd_file(dirfd)?.stat()
        } else {
            let vfs = KernelServices::vfs().ok_or(Errno::ENOENT)?;
            let follow = (flags & AT_SYMLINK_NOFOLLOW) == 0;
            if path.starts_with('/') {
                vfs.stat("/", path, follow)
            } else {
                current_process().with_at_base(dirfd, path, |base| vfs.stat(base, path, follow))
            }
        }
    })?;
    let sx = Statx::from_kstat(&ks);
    write_user_val(VirtAddr::new(statxbuf as u64), &sx)?;
    Ok(0)
}

pub fn sys_faccessat(dirfd: i32, pathname: usize, _mode: u32, flags: u32) -> SysResult<usize> {
    let vfs = KernelServices::vfs().ok_or(Errno::ENOENT)?;
    let follow = (flags & AT_SYMLINK_NOFOLLOW) == 0;
    with_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX, |path| {
        if path.starts_with('/') {
            let _ = vfs.stat("/", path, follow)?;
            Ok(0)
        } else {
            current_process().with_at_base(dirfd, path, |base| {
                let _ = vfs.stat(base, path, follow)?;
                Ok(0)
            })
        }
    })
}

pub fn sys_getdents64(fd: i32, dirp: usize, count: usize) -> SysResult<usize> {
    if count < 24 {
        return Err(Errno::EINVAL);
    }
    let proc = current_process();
    let (file, start_idx) = {
        let tbl = proc.fd_table.lock();
        let entry = tbl.get(fd).ok_or(Errno::EBADF)?;
        (entry.file, entry.dir_offset)
    };
    let cap = count.min(MAX_USER_RW_LEN);

    // Zero-allocation streaming fast path (ext4 / tmpfs): writes `linux_dirent64` directly
    // into a stack or pooled kernel scratch buffer without allocating `Vec<Dirent>` + `String`s.
    let mut stream_off = start_idx as u64;
    let stream_res = if cap <= STACK_IO_BUF {
        let mut stack_buf = [0u8; STACK_IO_BUF];
        match file.read_dents(&mut stream_off, &mut stack_buf[..cap]) {
            Ok(0) => Some(Ok(0)),
            Ok(n) => {
                copy_to_user(VirtAddr::new(dirp as u64), &stack_buf[..n])?;
                let _ = proc.fd_table.lock().set_dir_offset(fd, stream_off as usize);
                Some(Ok(n))
            }
            Err(Errno::ENOSYS) => None,
            Err(e) => Some(Err(e)),
        }
    } else {
        let mut pooled = PooledIoBuf::acquire(cap);
        match file.read_dents(&mut stream_off, &mut pooled.0[..cap]) {
            Ok(0) => Some(Ok(0)),
            Ok(n) => {
                copy_to_user(VirtAddr::new(dirp as u64), &pooled.0[..n])?;
                let _ = proc.fd_table.lock().set_dir_offset(fd, stream_off as usize);
                Some(Ok(n))
            }
            Err(Errno::ENOSYS) => None,
            Err(e) => Some(Err(e)),
        }
    };
    if let Some(res) = stream_res {
        return res;
    }

    let entries = file.readdir()?;
    if start_idx >= entries.len() {
        return Ok(0);
    }
    let mut out = Vec::with_capacity(cap.min(4096));
    let mut next_idx = start_idx;

    for (idx, ent) in entries.iter().enumerate().skip(start_idx) {
        let name_bytes = ent.name.as_bytes();
        let raw_len = 19usize.saturating_add(name_bytes.len()).saturating_add(1);
        let reclen = align_up(raw_len, 8);
        if reclen > u16::MAX as usize {
            continue;
        }
        if out.len() + reclen > cap {
            if out.is_empty() {
                return Err(Errno::EINVAL);
            }
            break;
        }
        let d_off = (idx + 1) as i64;
        out.extend_from_slice(&ent.ino.to_le_bytes());
        out.extend_from_slice(&d_off.to_le_bytes());
        out.extend_from_slice(&(reclen as u16).to_le_bytes());
        out.push(ent.file_type);
        out.extend_from_slice(name_bytes);
        out.push(0);
        while out.len() % 8 != 0 {
            out.push(0);
        }
        next_idx = idx + 1;
    }

    if !out.is_empty() {
        copy_to_user(VirtAddr::new(dirp as u64), &out)?;
        let _ = proc.fd_table.lock().set_dir_offset(fd, next_idx);
    }
    Ok(out.len())
}

pub fn sys_mkdirat(dirfd: i32, pathname: usize, mode: u32) -> SysResult<usize> {
    let proc = current_process();
    let umask = proc.umask.load(Ordering::Relaxed);
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    with_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX, |path| {
        proc.with_at_base(dirfd, path, |base| {
            vfs.mkdir(base, path, FileMode::dir(mode & !umask & 0o7777))?;
            Ok(0)
        })
    })
}

pub fn sys_unlinkat(dirfd: i32, pathname: usize, flags: u32) -> SysResult<usize> {
    let proc = current_process();
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    with_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX, |path| {
        proc.with_at_base(dirfd, path, |base| {
            if (flags & AT_REMOVEDIR) != 0 {
                vfs.rmdir(base, path)?;
            } else {
                vfs.unlink(base, path)?;
            }
            Ok(0)
        })
    })
}

pub fn sys_renameat2(
    olddirfd: i32,
    oldpath: usize,
    newdirfd: i32,
    newpath: usize,
    flags: u32,
) -> SysResult<usize> {
    let old_s = read_user_cstr(VirtAddr::new(oldpath as u64), PATH_MAX)?;
    let new_s = read_user_cstr(VirtAddr::new(newpath as u64), PATH_MAX)?;
    let proc = current_process();
    let old_base = proc.resolve_at_base(olddirfd, &old_s)?;
    let new_base = proc.resolve_at_base(newdirfd, &new_s)?;
    let old_abs = normalize_path(&old_base, &old_s);
    let new_abs = normalize_path(&new_base, &new_s);
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    if (flags & RENAME_NOREPLACE) != 0 && vfs.stat("/", &new_abs, false).is_ok() {
        return Err(Errno::EEXIST);
    }
    vfs.rename("/", &old_abs, &new_abs)?;
    Ok(0)
}

pub fn sys_symlinkat(target: usize, newdirfd: i32, linkpath: usize) -> SysResult<usize> {
    let tgt = read_user_cstr(VirtAddr::new(target as u64), PATH_MAX)?;
    let lp = read_user_cstr(VirtAddr::new(linkpath as u64), PATH_MAX)?;
    let proc = current_process();
    let base = proc.resolve_at_base(newdirfd, &lp)?;
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    vfs.symlink(&base, &tgt, &lp)?;
    Ok(0)
}

pub fn sys_readlinkat(
    dirfd: i32,
    pathname: usize,
    buf_ptr: usize,
    bufsiz: usize,
) -> SysResult<usize> {
    if bufsiz == 0 {
        return Err(Errno::EINVAL);
    }
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    let proc = current_process();
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    let target = if path.is_empty() && dirfd != crate::types::AT_FDCWD {
        let entry = proc.fd_table.lock().get(dirfd).ok_or(Errno::EBADF)?;
        match entry.file.readlink() {
            Ok(t) => t,
            Err(e) => {
                if let Some(ref p) = entry.path {
                    vfs.readlink("/", p)?
                } else {
                    return Err(e);
                }
            }
        }
    } else {
        let base = proc.resolve_at_base(dirfd, &path)?;
        vfs.readlink(&base, &path)?
    };
    let bytes = target.as_bytes();
    let n = bytes.len().min(bufsiz);
    copy_to_user(VirtAddr::new(buf_ptr as u64), &bytes[..n])?;
    Ok(n)
}

pub fn sys_linkat(
    olddirfd: i32,
    oldpath: usize,
    newdirfd: i32,
    newpath: usize,
    _flags: u32,
) -> SysResult<usize> {
    let old_s = read_user_cstr(VirtAddr::new(oldpath as u64), PATH_MAX)?;
    let new_s = read_user_cstr(VirtAddr::new(newpath as u64), PATH_MAX)?;
    let proc = current_process();
    let old_base = proc.resolve_at_base(olddirfd, &old_s)?;
    let new_base = proc.resolve_at_base(newdirfd, &new_s)?;
    let old_abs = normalize_path(&old_base, &old_s);
    let new_abs = normalize_path(&new_base, &new_s);
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    vfs.link("/", &old_abs, &new_abs)?;
    Ok(0)
}

pub fn sys_fchmod(fd: i32, mode: u32) -> SysResult<usize> {
    let proc = current_process();
    let entry = proc.fd_table.lock().get(fd).ok_or(Errno::EBADF)?;
    if let (Some(vfs), Some(path)) = (KernelServices::vfs(), entry.path) {
        if let Ok(inode) = vfs.lookup("/", &path, true) {
            let _ = inode.chmod(FileMode::new(mode));
        }
    }
    Ok(0)
}

pub fn sys_fchmodat(dirfd: i32, pathname: usize, mode: u32, flags: u32) -> SysResult<usize> {
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    let proc = current_process();
    let base = proc.resolve_at_base(dirfd, &path)?;
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    let follow = (flags & AT_SYMLINK_NOFOLLOW) == 0;
    let inode = vfs.lookup(&base, &path, follow)?;
    let st = inode.stat()?;
    let new_mode = FileMode::new((st.st_mode & FileMode::S_IFMT) | (mode & 0o7777));
    match inode.chmod(new_mode) {
        Ok(()) | Err(Errno::EROFS) | Err(Errno::ENOSYS) | Err(Errno::EOPNOTSUPP) => Ok(0),
        Err(e) => Err(e),
    }
}

pub fn sys_fchown(fd: i32, uid: u32, gid: u32) -> SysResult<usize> {
    let proc = current_process();
    let entry = proc.fd_table.lock().get(fd).ok_or(Errno::EBADF)?;
    if let (Some(vfs), Some(path)) = (KernelServices::vfs(), entry.path) {
        if let Ok(inode) = vfs.lookup("/", &path, true) {
            let _ = inode.chown(uid, gid);
        }
    }
    Ok(0)
}

pub fn sys_fchownat(
    dirfd: i32,
    pathname: usize,
    uid: u32,
    gid: u32,
    flags: u32,
) -> SysResult<usize> {
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    if path.is_empty() && (flags & AT_EMPTY_PATH) != 0 {
        return sys_fchown(dirfd, uid, gid);
    }
    let proc = current_process();
    let base = proc.resolve_at_base(dirfd, &path)?;
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    let follow = (flags & AT_SYMLINK_NOFOLLOW) == 0;
    let inode = vfs.lookup(&base, &path, follow)?;
    match inode.chown(uid, gid) {
        Ok(()) | Err(Errno::EROFS) | Err(Errno::ENOSYS) | Err(Errno::EOPNOTSUPP) => Ok(0),
        Err(e) => Err(e),
    }
}

pub fn sys_truncate(pathname: usize, length: i64) -> SysResult<usize> {
    if length < 0 {
        return Err(Errno::EINVAL);
    }
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    let proc = current_process();
    let cwd = proc.cwd.lock().clone();
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    let inode = vfs.lookup(&cwd, &path, true)?;
    inode.truncate(length as u64)?;
    Ok(0)
}

pub fn sys_ftruncate(fd: i32, length: i64) -> SysResult<usize> {
    if length < 0 {
        return Err(Errno::EINVAL);
    }
    let file = get_fd_file(fd)?;
    file.truncate(length as u64)?;
    Ok(0)
}

pub fn sys_fallocate(fd: i32, _mode: i32, offset: i64, len: i64) -> SysResult<usize> {
    if offset < 0 || len <= 0 {
        return Err(Errno::EINVAL);
    }
    let file = get_fd_file(fd)?;
    let end = (offset as u64)
        .checked_add(len as u64)
        .ok_or(Errno::EFBIG)?;
    let st = file.stat()?;
    if (st.st_size.max(0) as u64) < end {
        file.truncate(end)?;
    }
    Ok(0)
}

pub fn sys_flock(fd: i32, op: i32) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    crate::process::flock_file(&file, op)?;
    Ok(0)
}

pub fn sys_fsync(fd: i32) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    file.sync()?;
    Ok(0)
}

pub fn sys_sync() -> SysResult<usize> {
    if let Some(vfs) = KernelServices::vfs() {
        let _ = vfs.sync_all();
    }
    for dev in KernelServices::block_devices() {
        let _ = dev.flush();
    }
    Ok(0)
}

pub fn sys_syncfs(fd: i32) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    let _ = file.sync();
    sys_sync()
}

pub fn sys_mknodat(dirfd: i32, pathname: usize, mode: u32, _dev: u64) -> SysResult<usize> {
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    let proc = current_process();
    let base = proc.resolve_at_base(dirfd, &path)?;
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    let _ = vfs.open(&base, &path, OpenFlags::O_CREAT | OpenFlags::O_RDWR, FileMode::new(mode))?;
    Ok(0)
}

// =============================================================================
// dup / dup2 / dup3 / fcntl / ioctl
// =============================================================================

pub fn sys_dup(oldfd: i32) -> SysResult<usize> {
    let proc = current_process();
    let mut tbl = proc.fd_table.lock();
    let entry = tbl.get(oldfd).ok_or(Errno::EBADF)?;
    let newfd = tbl.alloc(entry.file, false, entry.path)?;
    Ok(newfd as usize)
}

pub fn sys_dup2(oldfd: i32, newfd: i32) -> SysResult<usize> {
    if newfd < 0 {
        return Err(Errno::EBADF);
    }
    let proc = current_process();
    let mut tbl = proc.fd_table.lock();
    let entry = tbl.get(oldfd).ok_or(Errno::EBADF)?;
    if oldfd == newfd {
        return Ok(newfd as usize);
    }
    tbl.insert_at(
        newfd,
        FdEntry {
            file: entry.file,
            cloexec: false,
            path: entry.path,
            dir_offset: 0,
        },
    )?;
    Ok(newfd as usize)
}

pub fn sys_dup3(oldfd: i32, newfd: i32, flags: u32) -> SysResult<usize> {
    if oldfd == newfd {
        return Err(Errno::EINVAL);
    }
    let cloexec_bit = OpenFlags::O_CLOEXEC.bits();
    if (flags & !cloexec_bit) != 0 {
        return Err(Errno::EINVAL);
    }
    let proc = current_process();
    let mut tbl = proc.fd_table.lock();
    let entry = tbl.get(oldfd).ok_or(Errno::EBADF)?;
    tbl.insert_at(
        newfd,
        FdEntry {
            file: entry.file,
            cloexec: (flags & cloexec_bit) != 0,
            path: entry.path,
            dir_offset: 0,
        },
    )?;
    Ok(newfd as usize)
}

pub fn sys_fcntl(arch: ArchKind, fd: i32, cmd: u32, arg: usize) -> SysResult<usize> {
    let proc = current_process();
    match cmd {
        F_DUPFD | F_DUPFD_CLOEXEC => {
            let mut tbl = proc.fd_table.lock();
            let entry = tbl.get(fd).ok_or(Errno::EBADF)?;
            let newfd = tbl.alloc_from(
                arg as i32,
                entry.file,
                cmd == F_DUPFD_CLOEXEC,
                entry.path,
            )?;
            Ok(newfd as usize)
        }
        F_GETFD => {
            let entry = proc.fd_table.lock().get(fd).ok_or(Errno::EBADF)?;
            Ok(if entry.cloexec { FD_CLOEXEC as usize } else { 0 })
        }
        F_SETFD => {
            proc.fd_table
                .lock()
                .set_cloexec(fd, (arg as u32 & FD_CLOEXEC) != 0)?;
            Ok(0)
        }
        F_GETFL => {
            let file = get_fd_file(fd)?;
            Ok(open_flags_to_user(arch, file.flags()) as usize)
        }
        F_SETFL => {
            let file = get_fd_file(fd)?;
            let cur = file.flags();
            let new_user = open_flags_from_user(arch, arg as u32);
            let mutable = OpenFlags::O_APPEND | OpenFlags::O_NONBLOCK | OpenFlags::O_DIRECT;
            let combined = OpenFlags((cur.bits() & !mutable.bits()) | (new_user.bits() & mutable.bits()));
            file.set_flags(combined)?;
            Ok(0)
        }
        F_GETLK | F_SETLK | F_SETLKW | F_OFD_GETLK | F_OFD_SETLK | F_OFD_SETLKW => {
            let file = get_fd_file(fd)?;
            let fl_va = VirtAddr::new(arg as u64);
            let mut fl: LinuxFlock = read_user_val(fl_va)?;
            fcntl_record_lock(&file, proc.pid, cmd, &mut fl)?;
            if cmd == F_GETLK || cmd == F_OFD_GETLK {
                write_user_val(fl_va, &fl)?;
            }
            Ok(0)
        }
        F_SETOWN | F_GETOWN => {
            let _ = get_fd_file(fd)?;
            Ok(0)
        }
        F_GETPIPE_SZ => {
            let file = get_fd_file(fd)?;
            #[cfg(test)]
            if let Some(p) = file.as_any().downcast_ref::<AbiPipeRead>() {
                return Ok(p.capacity());
            }
            let _ = file;
            Ok(DEFAULT_PIPE_CAPACITY)
        }
        F_SETPIPE_SZ => {
            let _ = get_fd_file(fd)?;
            Ok(arg.max(4096))
        }
        F_ADD_SEALS => {
            let file = get_fd_file(fd)?;
            let seals = arg as u32;
            match file.memfd_add_seals(seals) {
                Ok(()) => Ok(0),
                Err(Errno::EINVAL) => {
                    // Fallback seal map if external memfd does not implement `memfd_add_seals`.
                    let ino = file.stat().map(|s| s.st_ino).unwrap_or(0);
                    if ino == 0 {
                        return Err(Errno::EINVAL);
                    }
                    let mut map = proc.external_seals.lock();
                    let entry = map.entry(ino).or_insert(0);
                    if (*entry & crate::types::F_SEAL_SEAL) != 0 {
                        return Err(Errno::EPERM);
                    }
                    *entry |= seals;
                    Ok(0)
                }
                Err(e) => Err(e),
            }
        }
        F_GET_SEALS => {
            let file = get_fd_file(fd)?;
            match file.memfd_get_seals() {
                Ok(seals) => Ok(seals as usize),
                Err(Errno::EINVAL) => {
                    let ino = file.stat().map(|s| s.st_ino).unwrap_or(0);
                    let seals = proc.external_seals.lock().get(&ino).copied().unwrap_or(0);
                    Ok(seals as usize)
                }
                Err(e) => Err(e),
            }
        }
        _ => Err(Errno::EINVAL),
    }
}

pub fn sys_ioctl(fd: i32, cmd: usize, arg: usize) -> SysResult<usize> {
    // Linux `SYSCALL_DEFINE3(ioctl, unsigned int, fd, unsigned int, cmd, unsigned long, arg)`
    // truncates `cmd` to `u32`. Musl's `int ioctl(int fd, int req, ...)` sign-extends `int req`
    // when bit 31 is set (e.g. `_IOR`/`_IOWR` like `DRM_IOCTL_MODE_GETRESOURCES` `0xc04064a0`
    // arrives as `0xffffffff_c04064a0`). Truncate to `u32` before any dispatch!
    let cmd = (cmd as u32) as usize;
    let proc = current_process();
    match cmd {
        FIOCLEX => {
            proc.fd_table.lock().set_cloexec(fd, true)?;
            return Ok(0);
        }
        FIONCLEX => {
            proc.fd_table.lock().set_cloexec(fd, false)?;
            return Ok(0);
        }
        FIONBIO => {
            let file = get_fd_file(fd)?;
            let val: i32 = read_user_val(VirtAddr::new(arg as u64))?;
            let mut flags = file.flags();
            if val != 0 {
                flags |= OpenFlags::O_NONBLOCK;
            } else {
                flags = OpenFlags(flags.bits() & !OpenFlags::O_NONBLOCK.bits());
            }
            file.set_flags(flags)?;
            return Ok(0);
        }
        FIONREAD => {
            let file = get_fd_file(fd)?;
            if let Some(sock) = file.as_socket() {
                let n = sock.readable_bytes().min(i32::MAX as usize) as i32;
                write_user_val(VirtAddr::new(arg as u64), &n)?;
                return Ok(0);
            }
            if let Some(sock) = SocketFdAdapter::extract(&file) {
                let n = sock.readable_bytes().min(i32::MAX as usize) as i32;
                write_user_val(VirtAddr::new(arg as u64), &n)?;
                return Ok(0);
            }
            #[cfg(test)]
            if let Some(pipe) = file.as_any().downcast_ref::<AbiPipeRead>() {
                let n = pipe.available().min(i32::MAX as usize) as i32;
                write_user_val(VirtAddr::new(arg as u64), &n)?;
                return Ok(0);
            }
            return file.ioctl(cmd, arg);
        }
        SIOCGIFNAME
        | SIOCGIFCONF
        | SIOCGIFFLAGS
        | SIOCGIFADDR
        | SIOCGIFBRDADDR
        | SIOCGIFNETMASK
        | SIOCGIFMTU
        | SIOCGIFHWADDR
        | SIOCGIFINDEX
        | SIOCGIFTXQLEN => {
            let file = get_fd_file(fd)?;
            if file.as_socket().is_some() || SocketFdAdapter::extract(&file).is_some() {
                return handle_siocgif_ioctl(cmd, arg);
            }
            return file.ioctl(cmd, arg);
        }
        _ => {}
    }
    let file = get_fd_file(fd)?;
    file.ioctl(cmd, arg)
}

fn ifreq_name_str(req: &IfReq) -> &str {
    let len = req
        .ifr_name
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(req.ifr_name.len());
    core::str::from_utf8(&req.ifr_name[..len]).unwrap_or("")
}

fn encode_ipv4_ifru(ip: r20_core::net_iface::Ipv4Addr) -> [u8; 24] {
    let sa = SockAddrIn {
        sin_family: AF_INET,
        sin_port: 0,
        sin_addr: ip.octets(),
        sin_zero: [0; 8],
    };
    let mut out = [0u8; 24];
    let b = pod_as_bytes(&sa);
    out[..b.len()].copy_from_slice(b);
    out
}

fn handle_siocgif_ioctl(cmd: usize, arg: usize) -> SysResult<usize> {
    let ifaces = KernelServices::net()
        .map(|n| n.list_interfaces())
        .unwrap_or_default();

    if cmd == SIOCGIFCONF {
        let conf_va = VirtAddr::new(arg as u64);
        let mut conf: IfConf = read_user_val(conf_va)?;
        let v4_ifaces: Vec<_> = ifaces.iter().filter(|i| i.ipv4.is_some()).collect();
        let elem_sz = size_of::<IfReq>();
        if conf.ifc_buf == 0 {
            conf.ifc_len = (v4_ifaces.len() * elem_sz) as i32;
            write_user_val(conf_va, &conf)?;
            return Ok(0);
        }
        if conf.ifc_len < 0 {
            return Err(Errno::EINVAL);
        }
        let max_elems = (conf.ifc_len as usize) / elem_sz;
        let count = v4_ifaces.len().min(max_elems);
        for (idx, iface) in v4_ifaces.iter().take(count).enumerate() {
            let mut req = IfReq::default();
            req.ifr_name = iface.name;
            if let Some(ip) = iface.ipv4 {
                req.ifr_ifru = encode_ipv4_ifru(ip);
            }
            let dst = VirtAddr::new(
                conf.ifc_buf
                    .checked_add((idx * elem_sz) as u64)
                    .ok_or(Errno::EFAULT)?,
            );
            write_user_val(dst, &req)?;
        }
        conf.ifc_len = (count * elem_sz) as i32;
        write_user_val(conf_va, &conf)?;
        return Ok(0);
    }

    let req_va = VirtAddr::new(arg as u64);
    let mut req: IfReq = read_user_val(req_va)?;

    if cmd == SIOCGIFNAME {
        let idx = i32::from_ne_bytes([
            req.ifr_ifru[0],
            req.ifr_ifru[1],
            req.ifr_ifru[2],
            req.ifr_ifru[3],
        ]);
        let iface = ifaces
            .iter()
            .find(|i| i.index == idx as u32)
            .ok_or(Errno::ENODEV)?;
        req.ifr_name = iface.name;
        write_user_val(req_va, &req)?;
        return Ok(0);
    }

    let name = ifreq_name_str(&req);
    let iface = ifaces
        .iter()
        .find(|i| i.name_str() == name)
        .ok_or(Errno::ENODEV)?;

    match cmd {
        SIOCGIFFLAGS => {
            req.ifr_ifru.fill(0);
            req.ifr_ifru[0..2].copy_from_slice(&(iface.flags as u16).to_ne_bytes());
        }
        SIOCGIFADDR => {
            let ip = iface.ipv4.ok_or(Errno::EADDRNOTAVAIL)?;
            req.ifr_ifru = encode_ipv4_ifru(ip);
        }
        SIOCGIFBRDADDR => {
            let ip = iface.ipv4_broadcast.ok_or(Errno::EADDRNOTAVAIL)?;
            req.ifr_ifru = encode_ipv4_ifru(ip);
        }
        SIOCGIFNETMASK => {
            let ip = iface.ipv4_netmask.ok_or(Errno::EADDRNOTAVAIL)?;
            req.ifr_ifru = encode_ipv4_ifru(ip);
        }
        SIOCGIFMTU => {
            req.ifr_ifru.fill(0);
            req.ifr_ifru[0..4].copy_from_slice(&(iface.mtu as i32).to_ne_bytes());
        }
        SIOCGIFHWADDR => {
            req.ifr_ifru.fill(0);
            let family = if iface.name_str() == "lo" {
                ARPHRD_LOOPBACK
            } else {
                ARPHRD_ETHER
            };
            req.ifr_ifru[0..2].copy_from_slice(&family.to_ne_bytes());
            req.ifr_ifru[2..8].copy_from_slice(&iface.mac);
        }
        SIOCGIFINDEX => {
            req.ifr_ifru.fill(0);
            req.ifr_ifru[0..4].copy_from_slice(&(iface.index as i32).to_ne_bytes());
        }
        SIOCGIFTXQLEN => {
            req.ifr_ifru.fill(0);
            req.ifr_ifru[0..4].copy_from_slice(&1000i32.to_ne_bytes());
        }
        _ => return Err(Errno::ENOTTY),
    }

    write_user_val(req_va, &req)?;
    Ok(0)
}

// =============================================================================
// Pipe, Splice, Sendfile, Tee, Vmsplice, CopyFileRange
// =============================================================================

pub fn sys_pipe2(arch: ArchKind, pipefd_ptr: usize, raw_flags: u32) -> SysResult<usize> {
    let oflags = open_flags_from_user(arch, raw_flags);
    let allowed = OpenFlags::O_CLOEXEC.bits() | OpenFlags::O_NONBLOCK.bits() | OpenFlags::O_DIRECT.bits();
    if (oflags.bits() & !allowed) != 0 {
        return Err(Errno::EINVAL);
    }
    let cloexec = oflags.is_cloexec();

    let (r_file, w_file): (Arc<dyn FileOps>, Arc<dyn FileOps>) = match KernelServices::vfs() {
        Some(vfs) => match vfs.create_pipe(oflags) {
            Ok(pair) => pair,
            #[cfg(test)]
            Err(Errno::ENOSYS) => {
                let (r, w) = create_abi_pipe(oflags);
                (r, w)
            }
            Err(e) => return Err(e),
        },
        #[cfg(test)]
        None => {
            let (r, w) = create_abi_pipe(oflags);
            (r, w)
        }
        #[cfg(not(test))]
        None => return Err(Errno::ENOSYS),
    };

    let proc = current_process();
    let (rfd, wfd) = {
        let mut tbl = proc.fd_table.lock();
        let rfd = tbl.alloc(r_file, cloexec, None)?;
        let wfd = match tbl.alloc(w_file, cloexec, None) {
            Ok(w) => w,
            Err(e) => {
                let _ = tbl.remove(rfd);
                return Err(e);
            }
        };
        (rfd, wfd)
    };

    if let Err(e) = write_user_val(VirtAddr::new(pipefd_ptr as u64), &[rfd, wfd]) {
        let mut tbl = proc.fd_table.lock();
        let _ = tbl.remove(rfd);
        let _ = tbl.remove(wfd);
        return Err(e);
    }
    Ok(0)
}

fn stream_copy(
    in_file: &Arc<dyn FileOps>,
    off_in_ptr: usize,
    out_file: &Arc<dyn FileOps>,
    off_out_ptr: usize,
    len: usize,
) -> SysResult<usize> {
    if len == 0 {
        return Ok(0);
    }
    let mut off_in = if off_in_ptr != 0 {
        let v: i64 = read_user_val(VirtAddr::new(off_in_ptr as u64))?;
        if v < 0 {
            return Err(Errno::EINVAL);
        }
        Some(v as u64)
    } else {
        None
    };
    let mut off_out = if off_out_ptr != 0 {
        let v: i64 = read_user_val(VirtAddr::new(off_out_ptr as u64))?;
        if v < 0 {
            return Err(Errno::EINVAL);
        }
        Some(v as u64)
    } else {
        None
    };

    let mut stack_buf = [0u8; STACK_IO_BUF];
    let mut heap_buf: Vec<u8> = if len > STACK_IO_BUF {
        vec![0u8; len.min(65536)]
    } else {
        Vec::new()
    };
    let buf: &mut [u8] = if heap_buf.is_empty() {
        &mut stack_buf[..len]
    } else {
        &mut heap_buf[..]
    };
    let mut total = 0usize;

    while total < len {
        let want = (len - total).min(buf.len());
        let nread = match off_in {
            Some(off) => in_file.pread(off, &mut buf[..want]),
            None => in_file.read(&mut buf[..want]),
        };
        let n = match nread {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if total > 0 => {
                let _ = e;
                break;
            }
            Err(e) => return Err(e),
        };
        let mut written = 0usize;
        while written < n {
            let wres = match off_out {
                Some(off) => out_file.pwrite(off, &buf[written..n]),
                None => out_file.write(&buf[written..n]),
            };
            match wres {
                Ok(0) => break,
                Ok(w) => {
                    written += w;
                    if let Some(ref mut o) = off_out {
                        *o = o.saturating_add(w as u64);
                    }
                }
                Err(e) if total + written > 0 => {
                    let _ = e;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        if let Some(ref mut o) = off_in {
            *o = o.saturating_add(written as u64);
        }
        total += written;
        if written < n || n < want {
            break;
        }
    }

    if let Some(o) = off_in {
        write_user_val(VirtAddr::new(off_in_ptr as u64), &(o as i64))?;
    }
    if let Some(o) = off_out {
        write_user_val(VirtAddr::new(off_out_ptr as u64), &(o as i64))?;
    }
    Ok(total)
}

pub fn sys_splice(
    fd_in: i32,
    off_in: usize,
    fd_out: i32,
    off_out: usize,
    len: usize,
    _flags: u32,
) -> SysResult<usize> {
    let (in_file, out_file) = get_two_fd_files(fd_in, fd_out)?;
    if len == 0 {
        return Ok(0);
    }
    // Check ESPIPE if an explicit offset is supplied for a FIFO/pipe.
    if off_in != 0 && FileMode::new(in_file.stat()?.st_mode).is_fifo() {
        return Err(Errno::ESPIPE);
    }
    if off_out != 0 && FileMode::new(out_file.stat()?.st_mode).is_fifo() {
        return Err(Errno::ESPIPE);
    }
    // Fast path: zero-copy FrameRef/Arc page splice when no offsets are requested.
    if off_in == 0 && off_out == 0 {
        match in_file.splice_to(out_file.as_ref(), len) {
            Ok(n) => return Ok(n),
            Err(Errno::ENOSYS) => {}
            Err(e) => return Err(e),
        }
    }
    stream_copy(&in_file, off_in, &out_file, off_out, len)
}

pub fn sys_sendfile(out_fd: i32, in_fd: i32, offset_ptr: usize, count: usize) -> SysResult<usize> {
    let (out_file, in_file) = get_two_fd_files(out_fd, in_fd)?;
    if count == 0 {
        return Ok(0);
    }
    if offset_ptr == 0 {
        if let Ok(n) = in_file.splice_to(out_file.as_ref(), count) {
            return Ok(n);
        }
    }
    stream_copy(&in_file, offset_ptr, &out_file, 0, count)
}

pub fn sys_tee(fd_in: i32, fd_out: i32, len: usize, _flags: u32) -> SysResult<usize> {
    if fd_in == fd_out {
        return Err(Errno::EINVAL);
    }
    let (in_file, out_file) = get_two_fd_files(fd_in, fd_out)?;
    if len == 0 {
        return Ok(0);
    }
    #[cfg(test)]
    if let Some(pipe_r) = in_file.as_any().downcast_ref::<AbiPipeRead>() {
        // Fast path: zero-copy Arc page chunk duplication between AbiPipes.
        if let Some(pipe_w) = out_file.as_any().downcast_ref::<AbiPipeWrite>() {
            return pipe_r.tee_to_abi_pipe(pipe_w, len);
        }
        let chunk = len.min(65536);
        if chunk <= STACK_IO_BUF {
            let mut buf = [0u8; STACK_IO_BUF];
            let n = pipe_r.peek(&mut buf[..chunk])?;
            if n == 0 {
                return Ok(0);
            }
            return out_file.write(&buf[..n]);
        }
        let mut buf = vec![0u8; chunk];
        let n = pipe_r.peek(&mut buf)?;
        if n == 0 {
            return Ok(0);
        }
        return out_file.write(&buf[..n]);
    }
    in_file.tee_to(out_file.as_ref(), len)
}

pub fn sys_vmsplice(fd: i32, iov_ptr: usize, nr_segs: usize, _flags: u32) -> SysResult<usize> {
    sys_writev(fd, iov_ptr, nr_segs)
}

pub fn sys_copy_file_range(
    fd_in: i32,
    off_in: usize,
    fd_out: i32,
    off_out: usize,
    len: usize,
    flags: u32,
) -> SysResult<usize> {
    if flags != 0 {
        return Err(Errno::EINVAL);
    }
    let (in_file, out_file) = get_two_fd_files(fd_in, fd_out)?;
    stream_copy(&in_file, off_in, &out_file, off_out, len)
}

// =============================================================================
// Mount, CWD, Umask, Statfs, Utimensat
// =============================================================================

pub fn sys_mount(
    source: usize,
    target: usize,
    fstype: usize,
    flags: u64,
    _data: usize,
) -> SysResult<usize> {
    let src = if source != 0 {
        read_user_cstr(VirtAddr::new(source as u64), PATH_MAX)?
    } else {
        String::new()
    };
    let tgt = read_user_cstr(VirtAddr::new(target as u64), PATH_MAX)?;
    let fs = if fstype != 0 {
        read_user_cstr(VirtAddr::new(fstype as u64), PATH_MAX)?
    } else {
        String::new()
    };
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    vfs.mount(&src, &tgt, &fs, flags)?;
    Ok(0)
}

pub fn sys_umount2(target: usize, flags: u64) -> SysResult<usize> {
    let tgt = read_user_cstr(VirtAddr::new(target as u64), PATH_MAX)?;
    let vfs = KernelServices::vfs().ok_or(Errno::ENOSYS)?;
    vfs.umount(&tgt, flags)?;
    Ok(0)
}

pub fn sys_chdir(pathname: usize) -> SysResult<usize> {
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    let proc = current_process();
    let cur = proc.cwd.lock().clone();
    let new_cwd = normalize_path(&cur, &path);
    if let Some(vfs) = KernelServices::vfs() {
        let st = vfs.stat("/", &new_cwd, true)?;
        if !FileMode::new(st.st_mode).is_dir() {
            return Err(Errno::ENOTDIR);
        }
    }
    *proc.cwd.lock() = new_cwd.clone();
    if let Some(sched) = KernelServices::sched() {
        let _ = sched.set_current_cwd(&new_cwd);
    }
    Ok(0)
}

pub fn sys_fchdir(fd: i32) -> SysResult<usize> {
    let proc = current_process();
    let entry = proc.fd_table.lock().get(fd).ok_or(Errno::EBADF)?;
    let st = entry.file.stat()?;
    if !FileMode::new(st.st_mode).is_dir() {
        return Err(Errno::ENOTDIR);
    }
    let path = entry.path.ok_or(Errno::ENOENT)?;
    *proc.cwd.lock() = String::from(&*path);
    if let Some(sched) = KernelServices::sched() {
        let _ = sched.set_current_cwd(&path);
    }
    Ok(0)
}

pub fn sys_getcwd(buf_ptr: usize, size: usize) -> SysResult<usize> {
    if size == 0 {
        return Err(Errno::EINVAL);
    }
    let proc = current_process();
    let cwd = proc.cwd.lock().clone();
    let bytes = cwd.as_bytes();
    if bytes.len() + 1 > size {
        return Err(Errno::ERANGE);
    }
    let mut out = Vec::with_capacity(bytes.len() + 1);
    out.extend_from_slice(bytes);
    out.push(0);
    copy_to_user(VirtAddr::new(buf_ptr as u64), &out)?;
    // Linux `getcwd` syscall returns length including NUL byte.
    Ok(out.len())
}

pub fn sys_umask(mask: u32) -> SysResult<usize> {
    let proc = current_process();
    let old = proc.umask.swap(mask & 0o777, Ordering::Relaxed);
    if let Some(sched) = KernelServices::sched() {
        let _ = sched.set_current_umask(mask & 0o777);
    }
    Ok(old as usize)
}

fn statfs_from_kstatfs(ks: &KStatFs) -> StatFs {
    StatFs {
        f_type: ks.f_type as i64,
        f_bsize: ks.f_bsize as i64,
        f_blocks: ks.f_blocks,
        f_bfree: ks.f_bfree,
        f_bavail: ks.f_bavail,
        f_files: ks.f_files,
        f_ffree: ks.f_ffree,
        f_fsid: [0, 0],
        f_namelen: ks.f_namelen as i64,
        f_frsize: ks.f_frsize as i64,
        f_flags: ks.f_flags as i64,
        f_spare: [0; 4],
    }
}

fn default_statfs() -> StatFs {
    StatFs {
        f_type: 0x0102_1994, // TMPFS_MAGIC
        f_bsize: 4096,
        f_blocks: 65536,
        f_bfree: 60000,
        f_bavail: 60000,
        f_files: 65536,
        f_ffree: 60000,
        f_fsid: [0, 0],
        f_namelen: 255,
        f_frsize: 4096,
        f_flags: 0,
        f_spare: [0; 4],
    }
}

pub fn sys_statfs(pathname: usize, buf_ptr: usize) -> SysResult<usize> {
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    let sf = if let Some(vfs) = KernelServices::vfs() {
        let cwd = current_process().cwd.lock().clone();
        let abs = normalize_path(&cwd, &path);
        match vfs.statfs(&abs) {
            Ok(ks) => statfs_from_kstatfs(&ks),
            Err(Errno::ENOSYS) => {
                let _ = vfs.stat(&cwd, &path, true)?;
                default_statfs()
            }
            Err(e) => return Err(e),
        }
    } else {
        default_statfs()
    };
    write_user_val(VirtAddr::new(buf_ptr as u64), &sf)?;
    Ok(0)
}

pub fn sys_fstatfs(fd: i32, buf_ptr: usize) -> SysResult<usize> {
    let proc = current_process();
    let entry = proc.fd_table.lock().get(fd).ok_or(Errno::EBADF)?;
    let sf = if let (Some(vfs), Some(ref p)) = (KernelServices::vfs(), entry.path) {
        match vfs.statfs(p) {
            Ok(ks) => statfs_from_kstatfs(&ks),
            Err(Errno::ENOSYS) | Err(Errno::ENOENT) => default_statfs(),
            Err(e) => return Err(e),
        }
    } else {
        default_statfs()
    };
    write_user_val(VirtAddr::new(buf_ptr as u64), &sf)?;
    Ok(0)
}

fn resolve_utimens_pair(
    raw: Option<[Timespec; 2]>,
) -> SysResult<(Option<Timespec>, Option<Timespec>)> {
    let now = current_clock_timespec(ClockId::Realtime);
    let Some([at, mt]) = raw else {
        return Ok((Some(now), Some(now)));
    };
    let resolve_one = |ts: Timespec| -> SysResult<Option<Timespec>> {
        if ts.tv_nsec == UTIME_OMIT {
            Ok(None)
        } else if ts.tv_nsec == UTIME_NOW {
            Ok(Some(now))
        } else if ts.is_valid() {
            Ok(Some(ts))
        } else {
            Err(Errno::EINVAL)
        }
    };
    Ok((resolve_one(at)?, resolve_one(mt)?))
}

fn apply_utimens_path(
    dirfd: i32,
    pathname: usize,
    atime: Option<Timespec>,
    mtime: Option<Timespec>,
    flags: u32,
) -> SysResult<usize> {
    if pathname == 0 {
        let proc = current_process();
        let entry = proc.fd_table.lock().get(dirfd).ok_or(Errno::EBADF)?;
        if let (Some(vfs), Some(ref p)) = (KernelServices::vfs(), entry.path) {
            if let Ok(inode) = vfs.lookup("/", p, true) {
                match inode.utimens(atime, mtime) {
                    Ok(()) | Err(Errno::EROFS) | Err(Errno::ENOSYS) | Err(Errno::EOPNOTSUPP) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        return Ok(0);
    }
    let path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    if let Some(vfs) = KernelServices::vfs() {
        let base = current_process().resolve_at_base(dirfd, &path)?;
        let follow = (flags & AT_SYMLINK_NOFOLLOW) == 0;
        let inode = vfs.lookup(&base, &path, follow)?;
        match inode.utimens(atime, mtime) {
            Ok(()) | Err(Errno::EROFS) | Err(Errno::ENOSYS) | Err(Errno::EOPNOTSUPP) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(0)
}

pub fn sys_utime(pathname: usize, times_ptr: usize) -> SysResult<usize> {
    let raw = if times_ptr != 0 {
        let tb: UtimBuf = read_user_val(VirtAddr::new(times_ptr as u64))?;
        Some([Timespec::new(tb.actime, 0), Timespec::new(tb.modtime, 0)])
    } else {
        None
    };
    let (atime, mtime) = resolve_utimens_pair(raw)?;
    apply_utimens_path(crate::types::AT_FDCWD, pathname, atime, mtime, 0)
}

pub fn sys_futimesat(dirfd: i32, pathname: usize, times_ptr: usize) -> SysResult<usize> {
    let raw = if times_ptr != 0 {
        let base = VirtAddr::new(times_ptr as u64);
        let tv0: Timeval = read_user_val(base)?;
        let tv1: Timeval = read_user_val(
            base.checked_add(size_of::<Timeval>() as u64)
                .ok_or(Errno::EFAULT)?,
        )?;
        if tv0.tv_usec < 0
            || tv0.tv_usec >= 1_000_000
            || tv1.tv_usec < 0
            || tv1.tv_usec >= 1_000_000
        {
            return Err(Errno::EINVAL);
        }
        Some([
            Timespec::new(tv0.tv_sec, tv0.tv_usec * 1000),
            Timespec::new(tv1.tv_sec, tv1.tv_usec * 1000),
        ])
    } else {
        None
    };
    let (atime, mtime) = resolve_utimens_pair(raw)?;
    apply_utimens_path(dirfd, pathname, atime, mtime, 0)
}

pub fn sys_utimensat(
    dirfd: i32,
    pathname: usize,
    times_ptr: usize,
    flags: u32,
) -> SysResult<usize> {
    let raw = if times_ptr != 0 {
        let base = VirtAddr::new(times_ptr as u64);
        let second_va = base
            .checked_add(size_of::<Timespec>() as u64)
            .ok_or(Errno::EFAULT)?;
        Some([read_user_val(base)?, read_user_val(second_va)?])
    } else {
        None
    };
    let (atime, mtime) = resolve_utimens_pair(raw)?;
    apply_utimens_path(dirfd, pathname, atime, mtime, flags)
}

// =============================================================================
// Extended attributes (`setxattr`, `getxattr`, `listxattr`, `removexattr` + l/f)
// =============================================================================

const XATTR_NAME_MAX: usize = 255;
const XATTR_VAL_MAX: usize = 65536;

fn lookup_xattr_inode_by_path(
    path_ptr: usize,
    follow: bool,
) -> SysResult<Arc<dyn r20_core::vfs_iface::InodeOps>> {
    let path = read_user_cstr(VirtAddr::new(path_ptr as u64), PATH_MAX)?;
    let cwd = current_process().cwd.lock().clone();
    let vfs = KernelServices::vfs().ok_or(Errno::ENOENT)?;
    vfs.lookup(&cwd, &path, follow)
}

fn lookup_xattr_inode_by_fd(fd: i32) -> SysResult<Option<Arc<dyn r20_core::vfs_iface::InodeOps>>> {
    let proc = current_process();
    let entry = proc.fd_table.lock().get(fd).ok_or(Errno::EBADF)?;
    if let (Some(vfs), Some(ref p)) = (KernelServices::vfs(), entry.path) {
        return Ok(Some(vfs.lookup("/", p, true)?));
    }
    Ok(None)
}

pub fn sys_setxattr(
    path_ptr: usize,
    name_ptr: usize,
    val_ptr: usize,
    size: usize,
    flags: u32,
    follow: bool,
) -> SysResult<usize> {
    if size > XATTR_VAL_MAX {
        return Err(Errno::E2BIG);
    }
    let name = read_user_cstr(VirtAddr::new(name_ptr as u64), XATTR_NAME_MAX)?;
    if name.is_empty() {
        return Err(Errno::ERANGE);
    }
    let mut val = vec![0u8; size];
    if size > 0 {
        copy_from_user(&mut val, VirtAddr::new(val_ptr as u64))?;
    }
    let inode = lookup_xattr_inode_by_path(path_ptr, follow)?;
    inode.setxattr(&name, &val, flags)?;
    Ok(0)
}

pub fn sys_fsetxattr(
    fd: i32,
    name_ptr: usize,
    val_ptr: usize,
    size: usize,
    flags: u32,
) -> SysResult<usize> {
    if size > XATTR_VAL_MAX {
        return Err(Errno::E2BIG);
    }
    let name = read_user_cstr(VirtAddr::new(name_ptr as u64), XATTR_NAME_MAX)?;
    if name.is_empty() {
        return Err(Errno::ERANGE);
    }
    let mut val = vec![0u8; size];
    if size > 0 {
        copy_from_user(&mut val, VirtAddr::new(val_ptr as u64))?;
    }
    let inode = lookup_xattr_inode_by_fd(fd)?.ok_or(Errno::EOPNOTSUPP)?;
    inode.setxattr(&name, &val, flags)?;
    Ok(0)
}

pub fn sys_getxattr(
    path_ptr: usize,
    name_ptr: usize,
    val_ptr: usize,
    size: usize,
    follow: bool,
) -> SysResult<usize> {
    let name = read_user_cstr(VirtAddr::new(name_ptr as u64), XATTR_NAME_MAX)?;
    if name.is_empty() {
        return Err(Errno::ERANGE);
    }
    let inode = lookup_xattr_inode_by_path(path_ptr, follow)?;
    if size == 0 {
        return inode.getxattr(&name, &mut []);
    }
    let cap = size.min(XATTR_VAL_MAX);
    validate_user_range(VirtAddr::new(val_ptr as u64), cap)?;
    let mut buf = vec![0u8; cap];
    let n = inode.getxattr(&name, &mut buf)?;
    if n > 0 {
        copy_to_user(VirtAddr::new(val_ptr as u64), &buf[..n])?;
    }
    Ok(n)
}

pub fn sys_fgetxattr(fd: i32, name_ptr: usize, val_ptr: usize, size: usize) -> SysResult<usize> {
    let name = read_user_cstr(VirtAddr::new(name_ptr as u64), XATTR_NAME_MAX)?;
    if name.is_empty() {
        return Err(Errno::ERANGE);
    }
    let inode = lookup_xattr_inode_by_fd(fd)?.ok_or(Errno::ENODATA)?;
    if size == 0 {
        return inode.getxattr(&name, &mut []);
    }
    let cap = size.min(XATTR_VAL_MAX);
    validate_user_range(VirtAddr::new(val_ptr as u64), cap)?;
    let mut buf = vec![0u8; cap];
    let n = inode.getxattr(&name, &mut buf)?;
    if n > 0 {
        copy_to_user(VirtAddr::new(val_ptr as u64), &buf[..n])?;
    }
    Ok(n)
}

pub fn sys_listxattr(
    path_ptr: usize,
    list_ptr: usize,
    size: usize,
    follow: bool,
) -> SysResult<usize> {
    let inode = lookup_xattr_inode_by_path(path_ptr, follow)?;
    if size == 0 {
        return inode.listxattr(&mut []);
    }
    let cap = size.min(XATTR_VAL_MAX);
    validate_user_range(VirtAddr::new(list_ptr as u64), cap)?;
    let mut buf = vec![0u8; cap];
    let n = inode.listxattr(&mut buf)?;
    if n > 0 {
        copy_to_user(VirtAddr::new(list_ptr as u64), &buf[..n])?;
    }
    Ok(n)
}

pub fn sys_flistxattr(fd: i32, list_ptr: usize, size: usize) -> SysResult<usize> {
    let Some(inode) = lookup_xattr_inode_by_fd(fd)? else {
        return Ok(0);
    };
    if size == 0 {
        return inode.listxattr(&mut []);
    }
    let cap = size.min(XATTR_VAL_MAX);
    validate_user_range(VirtAddr::new(list_ptr as u64), cap)?;
    let mut buf = vec![0u8; cap];
    let n = inode.listxattr(&mut buf)?;
    if n > 0 {
        copy_to_user(VirtAddr::new(list_ptr as u64), &buf[..n])?;
    }
    Ok(n)
}

pub fn sys_removexattr(path_ptr: usize, name_ptr: usize, follow: bool) -> SysResult<usize> {
    let name = read_user_cstr(VirtAddr::new(name_ptr as u64), XATTR_NAME_MAX)?;
    if name.is_empty() {
        return Err(Errno::ERANGE);
    }
    let inode = lookup_xattr_inode_by_path(path_ptr, follow)?;
    inode.removexattr(&name)?;
    Ok(0)
}

pub fn sys_fremovexattr(fd: i32, name_ptr: usize) -> SysResult<usize> {
    let name = read_user_cstr(VirtAddr::new(name_ptr as u64), XATTR_NAME_MAX)?;
    if name.is_empty() {
        return Err(Errno::ERANGE);
    }
    let inode = lookup_xattr_inode_by_fd(fd)?.ok_or(Errno::ENODATA)?;
    inode.removexattr(&name)?;
    Ok(0)
}

// =============================================================================
// memfd_create, eventfd2, timerfd_*, epoll_*, poll/ppoll/select/pselect6
// =============================================================================

pub fn sys_memfd_create(name_ptr: usize, flags: u32) -> SysResult<usize> {
    let name = read_user_cstr(VirtAddr::new(name_ptr as u64), 249)?;
    let cloexec = (flags & MFD_CLOEXEC) != 0;

    let file: Arc<dyn FileOps> = if let Some(aspace) =
        KernelServices::sched().and_then(|s| s.current_address_space())
    {
        match aspace.memfd_create(&name, flags) {
            Ok(f) => f,
            #[cfg(test)]
            Err(Errno::ENOSYS) => AbiMemFd::new(&name, flags),
            Err(e) => return Err(e),
        }
    } else {
        #[cfg(test)]
        {
            AbiMemFd::new(&name, flags)
        }
        #[cfg(not(test))]
        {
            return Err(Errno::ENOSYS);
        }
    };

    let fd = current_process()
        .fd_table
        .lock()
        .alloc(file, cloexec, None)?;
    Ok(fd as usize)
}

pub fn sys_eventfd2(initval: u64, flags: u32) -> SysResult<usize> {
    let cloexec = (flags & EFD_CLOEXEC) != 0;
    let file: Arc<dyn FileOps> = match KernelServices::vfs() {
        Some(vfs) => match vfs.create_eventfd(initval, flags) {
            Ok(f) => f,
            #[cfg(test)]
            Err(Errno::ENOSYS) => AbiEventFd::new(initval, flags),
            Err(e) => return Err(e),
        },
        #[cfg(test)]
        None => AbiEventFd::new(initval, flags),
        #[cfg(not(test))]
        None => return Err(Errno::ENOSYS),
    };
    let fd = current_process()
        .fd_table
        .lock()
        .alloc(file, cloexec, None)?;
    Ok(fd as usize)
}

pub fn sys_timerfd_create(clockid: i32, flags: u32) -> SysResult<usize> {
    let clock = ClockId::from_i32(clockid).ok_or(Errno::EINVAL)?;
    let cloexec = (flags & TFD_CLOEXEC) != 0;
    let file: Arc<dyn FileOps> = match KernelServices::vfs() {
        Some(vfs) => match vfs.create_timerfd(clock, flags) {
            Ok(f) => f,
            #[cfg(test)]
            Err(Errno::ENOSYS) => AbiTimerFd::new(clock, flags),
            Err(e) => return Err(e),
        },
        #[cfg(test)]
        None => AbiTimerFd::new(clock, flags),
        #[cfg(not(test))]
        None => return Err(Errno::ENOSYS),
    };
    let fd = current_process()
        .fd_table
        .lock()
        .alloc(file, cloexec, None)?;
    Ok(fd as usize)
}

pub fn sys_timerfd_settime(
    fd: i32,
    flags: u32,
    new_val_ptr: usize,
    old_val_ptr: usize,
) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    let new_spec: ITimerSpec = read_user_val(VirtAddr::new(new_val_ptr as u64))?;
    if !new_spec.it_value.is_valid() || !new_spec.it_interval.is_valid() {
        return Err(Errno::EINVAL);
    }
    #[cfg(test)]
    let old_spec_opt = file
        .as_any()
        .downcast_ref::<AbiTimerFd>()
        .map(|tfd| tfd.settime(flags, &new_spec))
        .transpose()?;
    #[cfg(not(test))]
    let old_spec_opt: Option<ITimerSpec> = None;
    let old_spec = match old_spec_opt {
        Some(s) => s,
        None => {
            let (old_int, old_val) = file.timerfd_settime(
                flags as i32,
                new_spec.it_interval.to_nanos(),
                new_spec.it_value.to_nanos(),
            )?;
            ITimerSpec {
                it_interval: Timespec::from_nanos(old_int),
                it_value: Timespec::from_nanos(old_val),
            }
        }
    };
    if old_val_ptr != 0 {
        write_user_val(VirtAddr::new(old_val_ptr as u64), &old_spec)?;
    }
    Ok(0)
}

pub fn sys_timerfd_gettime(fd: i32, cur_val_ptr: usize) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    #[cfg(test)]
    let spec_opt = file
        .as_any()
        .downcast_ref::<AbiTimerFd>()
        .map(|tfd| tfd.gettime());
    #[cfg(not(test))]
    let spec_opt: Option<ITimerSpec> = None;
    let spec = match spec_opt {
        Some(s) => s,
        None => {
            let (int_ns, rem_ns) = file.timerfd_gettime()?;
            ITimerSpec {
                it_interval: Timespec::from_nanos(int_ns),
                it_value: Timespec::from_nanos(rem_ns),
            }
        }
    };
    write_user_val(VirtAddr::new(cur_val_ptr as u64), &spec)?;
    Ok(0)
}

pub fn sys_epoll_create1(flags: u32) -> SysResult<usize> {
    if (flags & !EPOLL_CLOEXEC) != 0 {
        return Err(Errno::EINVAL);
    }
    let cloexec = (flags & EPOLL_CLOEXEC) != 0;
    let file: Arc<dyn FileOps> = AbiEpoll::new();
    let fd = current_process()
        .fd_table
        .lock()
        .alloc(file, cloexec, None)?;
    Ok(fd as usize)
}

fn read_epoll_event(arch: ArchKind, ptr: usize) -> SysResult<EpollEvent> {
    let va = VirtAddr::new(ptr as u64);
    match arch {
        ArchKind::X86_64 => {
            let ev: EpollEventX86_64 = read_user_val(va)?;
            Ok(EpollEvent {
                events: ev.events,
                data: ev.data,
            })
        }
        _ => {
            let ev: EpollEventGeneric = read_user_val(va)?;
            Ok(EpollEvent {
                events: ev.events,
                data: ev.data,
            })
        }
    }
}

fn write_epoll_event(arch: ArchKind, ptr: usize, ev: &EpollEvent) -> SysResult<()> {
    let va = VirtAddr::new(ptr as u64);
    match arch {
        ArchKind::X86_64 => {
            let wire = EpollEventX86_64 {
                events: ev.events,
                data: ev.data,
            };
            write_user_val(va, &wire)
        }
        _ => {
            let wire = EpollEventGeneric {
                events: ev.events,
                _pad: 0,
                data: ev.data,
            };
            write_user_val(va, &wire)
        }
    }
}

pub fn sys_epoll_ctl(
    arch: ArchKind,
    epfd: i32,
    op: i32,
    fd: i32,
    event_ptr: usize,
) -> SysResult<usize> {
    if epfd == fd {
        return Err(Errno::EINVAL);
    }
    let (ep_file, target) = if op == EPOLL_CTL_DEL {
        (get_fd_file(epfd)?, None)
    } else {
        let (ep, tgt) = get_two_fd_files(epfd, fd)?;
        (ep, Some(tgt))
    };
    let ev = if op == EPOLL_CTL_DEL {
        None
    } else {
        if event_ptr == 0 {
            return Err(Errno::EFAULT);
        }
        Some(read_epoll_event(arch, event_ptr)?)
    };
    let (mask, data) = ev
        .map(|e| (PollEvents::from_bits_truncate(e.events), e.data))
        .unwrap_or((PollEvents::EMPTY, 0));
    ep_file.epoll_ctl(op, fd, target, mask, data)?;
    Ok(0)
}

fn do_epoll_wait(
    arch: ArchKind,
    epfd: i32,
    events_ptr: usize,
    maxevents: i32,
    timeout_ms: i32,
    sigmask_ptr: usize,
    sigsetsize: usize,
) -> SysResult<usize> {
    if maxevents <= 0 {
        return Err(Errno::EINVAL);
    }
    if sigmask_ptr != 0 && sigsetsize != size_of::<u64>() {
        return Err(Errno::EINVAL);
    }
    let ep_file = get_fd_file(epfd)?;
    let maxev = (maxevents as usize).min(1024);

    let saved_mask = if sigmask_ptr != 0 {
        let new_mask: u64 = read_user_val(VirtAddr::new(sigmask_ptr as u64))?;
        KernelServices::sched()
            .and_then(|s| s.sigprocmask(SIG_SETMASK, Some(SignalSet(new_mask))).ok())
    } else {
        None
    };

    let mut stack_ready = [(PollEvents::EMPTY, 0u64); 32];
    let mut heap_ready: Vec<(PollEvents, u64)> = if maxev > 32 {
        vec![(PollEvents::EMPTY, 0u64); maxev]
    } else {
        Vec::new()
    };
    let ready_slice: &mut [(PollEvents, u64)] = if heap_ready.is_empty() {
        &mut stack_ready[..maxev]
    } else {
        &mut heap_ready[..]
    };

    let res = ep_file.epoll_wait(ready_slice, timeout_ms);

    if let (Some(old), Some(sched)) = (saved_mask, KernelServices::sched()) {
        let _ = sched.sigprocmask(SIG_SETMASK, Some(old));
    }

    let count = res?;
    let elem_sz = EpollEvent::wire_size(arch);
    for (i, &(ev_mask, data)) in ready_slice.iter().take(count).enumerate() {
        let dst = events_ptr
            .checked_add(i * elem_sz)
            .ok_or(Errno::EFAULT)?;
        write_epoll_event(
            arch,
            dst,
            &EpollEvent {
                events: ev_mask.bits(),
                data,
            },
        )?;
    }
    Ok(count)
}

pub fn sys_epoll_pwait(
    arch: ArchKind,
    epfd: i32,
    events_ptr: usize,
    maxevents: i32,
    timeout_ms: i32,
    sigmask_ptr: usize,
    sigsetsize: usize,
) -> SysResult<usize> {
    do_epoll_wait(
        arch,
        epfd,
        events_ptr,
        maxevents,
        timeout_ms,
        sigmask_ptr,
        sigsetsize,
    )
}

pub fn sys_epoll_pwait2(
    arch: ArchKind,
    epfd: i32,
    events_ptr: usize,
    maxevents: i32,
    timeout_ptr: usize,
    sigmask_ptr: usize,
    sigsetsize: usize,
) -> SysResult<usize> {
    let timeout_ms = if timeout_ptr == 0 {
        -1
    } else {
        let ts: Timespec = read_user_val(VirtAddr::new(timeout_ptr as u64))?;
        if !ts.is_valid() {
            return Err(Errno::EINVAL);
        }
        (ts.to_nanos() / 1_000_000).min(i32::MAX as u64) as i32
    };
    do_epoll_wait(
        arch,
        epfd,
        events_ptr,
        maxevents,
        timeout_ms,
        sigmask_ptr,
        sigsetsize,
    )
}

pub fn sys_poll(fds_ptr: usize, nfds: usize, timeout_ms: i32) -> SysResult<usize> {
    if nfds > 4096 {
        return Err(Errno::EINVAL);
    }
    let mut pfds = Vec::with_capacity(nfds);
    let base = VirtAddr::new(fds_ptr as u64);
    for i in 0..nfds {
        let va = base
            .checked_add((i * size_of::<PollFd>()) as u64)
            .ok_or(Errno::EFAULT)?;
        pfds.push(read_user_val::<PollFd>(va)?);
    }

    let deadline = if timeout_ms < 0 {
        u64::MAX
    } else {
        monotonic_now_ns().saturating_add((timeout_ms as u64).saturating_mul(1_000_000))
    };

    // Resolve all watched FDs once under a single `fd_table` lock acquisition.
    let proc = current_process();
    let mut files: Vec<Option<Arc<dyn FileOps>>> = Vec::with_capacity(nfds);
    {
        let fdt = proc.fd_table.lock();
        for pfd in &pfds {
            if pfd.fd < 0 {
                files.push(None);
            } else {
                files.push(fdt.get(pfd.fd).map(|e| e.file));
            }
        }
    }

    let probe_all = |pfds: &mut [PollFd], files: &[Option<Arc<dyn FileOps>>]| -> usize {
        let mut ready = 0usize;
        for (pfd, file_opt) in pfds.iter_mut().zip(files.iter()) {
            pfd.revents = 0;
            if pfd.fd < 0 {
                continue;
            }
            match file_opt {
                None => {
                    pfd.revents = PollEvents::POLLNVAL.bits() as i16;
                    ready += 1;
                }
                Some(file) => {
                    let req = PollEvents::from_bits_truncate(pfd.events as u16 as u32)
                        | PollEvents::POLLERR
                        | PollEvents::POLLHUP;
                    let got = file.poll(req) & req;
                    if !got.is_empty() {
                        pfd.revents = got.bits() as i16;
                        ready += 1;
                    }
                }
            }
        }
        ready
    };

    // Lazily created per-call private WaitQueue (allocated ONLY when `sys_poll` must block!).
    let mut sub_state: Option<(Arc<WaitQueue>, bool)> = None;
    let wait_start = monotonic_now_ns();
    let mut net_fast_polls: u32 = 0;
    let mut idle_parks: u32 = 0;

    loop {
        r20_core::perf::inc(&r20_core::perf::PERF.poll_loops);
        let mut ready_count = probe_all(&mut pfds, &files);
        let mut hw_flags = 0u8;
        let mut min_timer_deadline: Option<u64> = None;
        if ready_count == 0 {
            for f in files.iter().flatten() {
                hw_flags |= f.hw_poll_flags();
                if let Some(td) = f.next_poll_deadline_ns() {
                    min_timer_deadline = Some(min_timer_deadline.map_or(td, |cur| cur.min(td)));
                }
            }
            if hw_flags != 0 {
                drive_io_poll_flags(hw_flags);
                ready_count = probe_all(&mut pfds, &files);
            }
        }
        let now = monotonic_now_ns();
        if ready_count > 0 || timeout_ms == 0 || now >= deadline {
            for (i, pfd) in pfds.iter().enumerate() {
                let va = base
                    .checked_add((i * size_of::<PollFd>()) as u64)
                    .ok_or(Errno::EFAULT)?;
                write_user_val(va, pfd)?;
            }
            return Ok(ready_count);
        }
        let Some(sched) = KernelServices::sched() else {
            return Ok(0);
        };
        if (hw_flags & r20_core::vfs_iface::POLL_HW_NET) != 0
            && now.saturating_sub(wait_start) < 200_000
            && net_fast_polls < 64
        {
            net_fast_polls += 1;
            if (net_fast_polls & 7) == 0 {
                sched.yield_now();
            } else {
                core::hint::spin_loop();
            }
            continue;
        }
        let (priv_wq, all_subscribed) = sub_state.get_or_insert_with(|| {
            let wq = Arc::new(WaitQueue::new());
            let mut all_sub = true;
            for f in files.iter().flatten() {
                if !f.subscribe_poll(&wq) {
                    all_sub = false;
                }
            }
            (wq, all_sub)
        });
        let wq: &WaitQueue = if *all_subscribed {
            priv_wq
        } else {
            KernelServices::io_event_waitq()
        };
        let task_id = sched.current_task_id();
        let task_wake_seq = sched.current_wake_seq();
        let q_token = wq.prepare_wait(task_id);
        let ready2 = probe_all(&mut pfds, &files);
        if ready2 > 0 {
            wq.finish_wait(q_token);
            for (i, pfd) in pfds.iter().enumerate() {
                let va = base
                    .checked_add((i * size_of::<PollFd>()) as u64)
                    .ok_or(Errno::EFAULT)?;
                write_user_val(va, pfd)?;
            }
            return Ok(ready2);
        }
        if wq.is_token_woken(q_token) {
            wq.finish_wait(q_token);
            continue;
        }
        let eff_deadline = match min_timer_deadline {
            Some(td) => deadline.min(td),
            None => deadline,
        };
        let max_quantum = if (hw_flags & r20_core::vfs_iface::POLL_HW_NET) != 0 {
            idle_parks = idle_parks.saturating_add(1);
            if idle_parks <= 4 { 250_000 } else { 1_000_000 }
        } else if hw_flags != 0 || !*all_subscribed {
            2_000_000
        } else {
            500_000_000
        };
        let rem = eff_deadline
            .saturating_sub(monotonic_now_ns())
            .min(max_quantum);
        if rem == 0 {
            wq.finish_wait(q_token);
            continue;
        }
        let park_token = WaitToken {
            task_id,
            wait_seq: if task_wake_seq != 0 {
                task_wake_seq
            } else {
                q_token.wait_seq
            },
        };
        let res = sched.park_task_timeout(park_token, rem);
        wq.finish_wait(q_token);
        res?;
    }
}

pub fn sys_ppoll(
    fds_ptr: usize,
    nfds: usize,
    tmo_ptr: usize,
    sigmask_ptr: usize,
    sigsetsize: usize,
) -> SysResult<usize> {
    if sigmask_ptr != 0 && sigsetsize != size_of::<u64>() {
        return Err(Errno::EINVAL);
    }
    let timeout_ms = if tmo_ptr == 0 {
        -1
    } else {
        let ts: Timespec = read_user_val(VirtAddr::new(tmo_ptr as u64))?;
        if !ts.is_valid() {
            return Err(Errno::EINVAL);
        }
        (ts.to_nanos() / 1_000_000).min(i32::MAX as u64) as i32
    };
    let saved = if sigmask_ptr != 0 {
        let mask: u64 = read_user_val(VirtAddr::new(sigmask_ptr as u64))?;
        KernelServices::sched()
            .and_then(|s| s.sigprocmask(SIG_SETMASK, Some(SignalSet(mask))).ok())
    } else {
        None
    };
    let res = sys_poll(fds_ptr, nfds, timeout_ms);
    if let (Some(old), Some(sched)) = (saved, KernelServices::sched()) {
        let _ = sched.sigprocmask(SIG_SETMASK, Some(old));
    }
    res
}

fn do_select(
    nfds: i32,
    readfds_ptr: usize,
    writefds_ptr: usize,
    exceptfds_ptr: usize,
    timeout_ns: Option<u64>,
) -> SysResult<usize> {
    if nfds < 0 || nfds > 1024 {
        return Err(Errno::EINVAL);
    }
    let nbytes = ((nfds as usize) + 7) / 8;
    let mut r_in = vec![0u8; nbytes];
    let mut w_in = vec![0u8; nbytes];
    let mut e_in = vec![0u8; nbytes];
    if readfds_ptr != 0 && nbytes > 0 {
        copy_from_user(&mut r_in, VirtAddr::new(readfds_ptr as u64))?;
    }
    if writefds_ptr != 0 && nbytes > 0 {
        copy_from_user(&mut w_in, VirtAddr::new(writefds_ptr as u64))?;
    }
    if exceptfds_ptr != 0 && nbytes > 0 {
        copy_from_user(&mut e_in, VirtAddr::new(exceptfds_ptr as u64))?;
    }

    let deadline = match timeout_ns {
        None => u64::MAX,
        Some(ns) => monotonic_now_ns().saturating_add(ns),
    };

    let mut r_out = vec![0u8; nbytes];
    let mut w_out = vec![0u8; nbytes];
    let mut e_out = vec![0u8; nbytes];

    let proc = current_process();
    let mut watched: Vec<(usize, bool, bool, bool, Arc<dyn FileOps>)> = Vec::new();
    {
        let fdt = proc.fd_table.lock();
        for fd in 0..(nfds as usize) {
            let byte = fd / 8;
            let bit = 1u8 << (fd % 8);
            let want_r = readfds_ptr != 0 && (r_in[byte] & bit) != 0;
            let want_w = writefds_ptr != 0 && (w_in[byte] & bit) != 0;
            let want_e = exceptfds_ptr != 0 && (e_in[byte] & bit) != 0;
            if !want_r && !want_w && !want_e {
                continue;
            }
            let file = fdt.get(fd as i32).map(|e| e.file).ok_or(Errno::EBADF)?;
            watched.push((fd, want_r, want_w, want_e, file));
        }
    }
    let mut sub_state: Option<(Arc<WaitQueue>, bool)> = None;

    loop {
        r20_core::perf::inc(&r20_core::perf::PERF.poll_loops);
        let scan_select = |r_out: &mut [u8], w_out: &mut [u8], e_out: &mut [u8]| -> usize {
            r_out.fill(0);
            w_out.fill(0);
            e_out.fill(0);
            let mut total_ready = 0usize;
            for &(fd, want_r, want_w, want_e, ref file) in &watched {
                let byte = fd / 8;
                let bit = 1u8 << (fd % 8);
                let mut req = PollEvents::POLLERR | PollEvents::POLLHUP;
                if want_r {
                    req |= PollEvents::POLLIN;
                }
                if want_w {
                    req |= PollEvents::POLLOUT;
                }
                if want_e {
                    req |= PollEvents::POLLPRI;
                }
                let got = file.poll(req);
                if want_r
                    && (got.contains(PollEvents::POLLIN)
                        || got.contains(PollEvents::POLLHUP)
                        || got.contains(PollEvents::POLLERR))
                {
                    r_out[byte] |= bit;
                    total_ready += 1;
                }
                if want_w
                    && (got.contains(PollEvents::POLLOUT)
                        || got.contains(PollEvents::POLLERR)
                        || got.contains(PollEvents::POLLHUP))
                {
                    w_out[byte] |= bit;
                    total_ready += 1;
                }
                if want_e && (got.contains(PollEvents::POLLPRI) || got.contains(PollEvents::POLLERR)) {
                    e_out[byte] |= bit;
                    total_ready += 1;
                }
            }
            total_ready
        };

        let mut total_ready = scan_select(&mut r_out, &mut w_out, &mut e_out);
        let mut hw_flags = 0u8;
        let mut min_timer_deadline: Option<u64> = None;
        if total_ready == 0 {
            for (_, _, _, _, file) in &watched {
                hw_flags |= file.hw_poll_flags();
                if let Some(td) = file.next_poll_deadline_ns() {
                    min_timer_deadline = Some(min_timer_deadline.map_or(td, |cur| cur.min(td)));
                }
            }
            if hw_flags != 0 {
                drive_io_poll_flags(hw_flags);
                total_ready = scan_select(&mut r_out, &mut w_out, &mut e_out);
            }
        }

        if total_ready > 0 || timeout_ns == Some(0) || monotonic_now_ns() >= deadline {
            if readfds_ptr != 0 && nbytes > 0 {
                copy_to_user(VirtAddr::new(readfds_ptr as u64), &r_out)?;
            }
            if writefds_ptr != 0 && nbytes > 0 {
                copy_to_user(VirtAddr::new(writefds_ptr as u64), &w_out)?;
            }
            if exceptfds_ptr != 0 && nbytes > 0 {
                copy_to_user(VirtAddr::new(exceptfds_ptr as u64), &e_out)?;
            }
            return Ok(total_ready);
        }

        let Some(sched) = KernelServices::sched() else {
            return Ok(0);
        };
        let (priv_wq, all_subscribed) = sub_state.get_or_insert_with(|| {
            let wq = Arc::new(WaitQueue::new());
            let mut all_sub = true;
            for (_, _, _, _, file) in &watched {
                if !file.subscribe_poll(&wq) {
                    all_sub = false;
                }
            }
            (wq, all_sub)
        });
        let wq: &WaitQueue = if *all_subscribed {
            priv_wq
        } else {
            KernelServices::io_event_waitq()
        };
        let task_id = sched.current_task_id();
        let task_wake_seq = sched.current_wake_seq();
        let q_token = wq.prepare_wait(task_id);
        let ready2 = scan_select(&mut r_out, &mut w_out, &mut e_out);
        if ready2 > 0 || wq.is_token_woken(q_token) {
            wq.finish_wait(q_token);
            continue;
        }
        let eff_deadline = match min_timer_deadline {
            Some(td) => deadline.min(td),
            None => deadline,
        };
        let max_quantum = if hw_flags != 0 || !*all_subscribed {
            2_000_000
        } else {
            500_000_000
        };
        let rem = eff_deadline
            .saturating_sub(monotonic_now_ns())
            .min(max_quantum);
        if rem == 0 {
            wq.finish_wait(q_token);
            continue;
        }
        let park_token = WaitToken {
            task_id,
            wait_seq: if task_wake_seq != 0 {
                task_wake_seq
            } else {
                q_token.wait_seq
            },
        };
        let res = sched.park_task_timeout(park_token, rem);
        wq.finish_wait(q_token);
        res?;
    }
}

pub fn sys_select(
    nfds: i32,
    readfds: usize,
    writefds: usize,
    exceptfds: usize,
    timeout_ptr: usize,
) -> SysResult<usize> {
    let tmo = if timeout_ptr == 0 {
        None
    } else {
        let tv: Timeval = read_user_val(VirtAddr::new(timeout_ptr as u64))?;
        if tv.tv_sec < 0 || tv.tv_usec < 0 {
            return Err(Errno::EINVAL);
        }
        Some(tv.to_nanos())
    };
    do_select(nfds, readfds, writefds, exceptfds, tmo)
}

pub fn sys_pselect6(
    nfds: i32,
    readfds: usize,
    writefds: usize,
    exceptfds: usize,
    timeout_ptr: usize,
    sig_arg_ptr: usize,
) -> SysResult<usize> {
    let tmo = if timeout_ptr == 0 {
        None
    } else {
        let ts: Timespec = read_user_val(VirtAddr::new(timeout_ptr as u64))?;
        if !ts.is_valid() {
            return Err(Errno::EINVAL);
        }
        Some(ts.to_nanos())
    };
    let saved = if sig_arg_ptr != 0 {
        let arg: PselectSigArg = read_user_val(VirtAddr::new(sig_arg_ptr as u64))?;
        if arg.sigmask_ptr != 0 {
            if arg.sigsetsize as usize != size_of::<u64>() {
                return Err(Errno::EINVAL);
            }
            let mask: u64 = read_user_val(VirtAddr::new(arg.sigmask_ptr))?;
            KernelServices::sched()
                .and_then(|s| s.sigprocmask(SIG_SETMASK, Some(SignalSet(mask))).ok())
        } else {
            None
        }
    } else {
        None
    };
    let res = do_select(nfds, readfds, writefds, exceptfds, tmo);
    if let (Some(old), Some(sched)) = (saved, KernelServices::sched()) {
        let _ = sched.sigprocmask(SIG_SETMASK, Some(old));
    }
    res
}

// =============================================================================
// signalfd / signalfd4 / inotify_init / inotify_init1 / inotify_add_watch / rm_watch
// =============================================================================

pub fn sys_signalfd4(fd: i32, mask_ptr: usize, sizemask: usize, flags: u32) -> SysResult<usize> {
    if sizemask != size_of::<u64>() {
        return Err(Errno::EINVAL);
    }
    let mask_bits: u64 = read_user_val(VirtAddr::new(mask_ptr as u64))?;
    let out_fd = crate::signalfd::create_or_update_signalfd(fd, SignalSet(mask_bits), flags)?;
    Ok(out_fd as usize)
}

pub fn sys_inotify_init1(flags: u32) -> SysResult<usize> {
    let fd = crate::inotify::create_inotify_fd(flags)?;
    Ok(fd as usize)
}

pub fn sys_inotify_add_watch(fd: i32, pathname: usize, mask: u32) -> SysResult<usize> {
    let raw_path = read_user_cstr(VirtAddr::new(pathname as u64), PATH_MAX)?;
    let proc = current_process();
    let cwd = proc.cwd.lock().clone();
    let abs_path = normalize_path(&cwd, &raw_path);
    let file = proc.fd_table.lock().get_file(fd)?;
    let ino = crate::inotify::as_inotify(file.as_ref()).ok_or(Errno::EINVAL)?;
    if let Some(vfs) = KernelServices::vfs() {
        let follow = (mask & crate::inotify::IN_DONT_FOLLOW) == 0;
        let st = vfs.stat("/", &abs_path, follow)?;
        if (mask & crate::inotify::IN_ONLYDIR) != 0 && !FileMode::new(st.st_mode).is_dir() {
            return Err(Errno::ENOTDIR);
        }
    }
    let wd = ino.add_watch(&abs_path, mask)?;
    Ok(wd as usize)
}

pub fn sys_inotify_rm_watch(fd: i32, wd: i32) -> SysResult<usize> {
    let file = get_fd_file(fd)?;
    let ino = crate::inotify::as_inotify(file.as_ref()).ok_or(Errno::EINVAL)?;
    ino.rm_watch(wd)?;
    Ok(0)
}
