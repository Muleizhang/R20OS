//! Architecture-aware Linux 64-bit syscall dispatcher covering both `x86_64` and
//! `asm-generic` (`aarch64`, `riscv64`, `loongarch64`) syscall tables.

pub mod fs;
pub mod mm;
pub mod net;
pub mod nr_generic;
pub mod nr_x86_64;
pub mod proc;
pub mod signal;
pub mod sys;

use r20_core::errno::{to_isize, Errno, SysResult};
use r20_core::hal::{ArchKind, TrapFrame};

use crate::usercopy::active_arch;

/// Architecture-neutral Linux 64-bit syscall identifier (175+ syscalls).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SyscallId {
    // --- File / VFS / FD / Multiplexing ---
    Read,
    Write,
    Pread64,
    Pwrite64,
    Readv,
    Writev,
    Preadv,
    Pwritev,
    Preadv2,
    Pwritev2,
    Open,
    Openat,
    Openat2,
    Creat,
    Close,
    CloseRange,
    Lseek,
    Stat,
    Fstat,
    Newfstatat,
    Lstat,
    Statx,
    Access,
    Faccessat,
    Faccessat2,
    Getdents,
    Getdents64,
    Mkdir,
    Mkdirat,
    Rmdir,
    Unlink,
    Unlinkat,
    Rename,
    Renameat,
    Renameat2,
    Symlink,
    Symlinkat,
    Readlink,
    Readlinkat,
    Link,
    Linkat,
    Chmod,
    Fchmod,
    Fchmodat,
    Fchmodat2,
    Chown,
    Lchown,
    Fchown,
    Fchownat,
    Truncate,
    Ftruncate,
    Fallocate,
    Fadvise64,
    Readahead,
    Flock,
    Fsync,
    Fdatasync,
    Sync,
    Syncfs,
    Mknod,
    Mknodat,
    Dup,
    Dup2,
    Dup3,
    Fcntl,
    Ioctl,
    Pipe,
    Pipe2,
    Splice,
    Sendfile,
    Tee,
    Vmsplice,
    CopyFileRange,
    Mount,
    Umount2,
    Chdir,
    Fchdir,
    Chroot,
    Getcwd,
    Umask,
    Statfs,
    Fstatfs,
    Utime,
    Utimes,
    Futimesat,
    Utimensat,
    Setxattr,
    Lsetxattr,
    Fsetxattr,
    Getxattr,
    Lgetxattr,
    Fgetxattr,
    Listxattr,
    Llistxattr,
    Flistxattr,
    Removexattr,
    Lremovexattr,
    Fremovexattr,
    MemfdCreate,
    Eventfd,
    Eventfd2,
    TimerfdCreate,
    TimerfdSettime,
    TimerfdGettime,
    EpollCreate,
    EpollCreate1,
    EpollCtl,
    EpollWait,
    EpollPwait,
    EpollPwait2,
    Poll,
    Ppoll,
    Select,
    Pselect6,
    Signalfd,
    Signalfd4,
    InotifyInit,
    InotifyInit1,
    InotifyAddWatch,
    InotifyRmWatch,

    // --- Memory Management ---
    Brk,
    Mmap,
    Munmap,
    Mprotect,
    Mremap,
    Madvise,
    Msync,
    Mlock,
    Munlock,
    Mlockall,
    Munlockall,
    Mincore,

    // --- Process / Scheduler / Sync ---
    Clone,
    Clone3,
    Fork,
    Vfork,
    Execve,
    Execveat,
    Exit,
    ExitGroup,
    Wait4,
    Waitid,
    Getpid,
    Getppid,
    Gettid,
    SetTidAddress,
    Getuid,
    Geteuid,
    Getgid,
    Getegid,
    Getresuid,
    Getresgid,
    Setuid,
    Setgid,
    Setreuid,
    Setregid,
    Setresuid,
    Setresgid,
    Setfsuid,
    Setfsgid,
    Getgroups,
    Setgroups,
    Getpgid,
    Setpgid,
    Getpgrp,
    Setsid,
    Getsid,
    SchedYield,
    SchedSetaffinity,
    SchedGetaffinity,
    SchedSetscheduler,
    SchedGetscheduler,
    SchedSetparam,
    SchedGetparam,
    SchedGetPriorityMax,
    SchedGetPriorityMin,
    SchedRrGetInterval,
    Prlimit64,
    Getrlimit,
    Setrlimit,
    Getrusage,
    Times,
    Getpriority,
    Setpriority,
    Personality,
    Capget,
    Capset,
    Rseq,
    Prctl,
    ArchPrctl,
    Futex,
    GetRobustList,
    SetRobustList,
    Membarrier,

    // --- Signals ---
    RtSigaction,
    RtSigprocmask,
    RtSigpending,
    RtSigreturn,
    RtSigsuspend,
    RtSigtimedwait,
    RtSigqueueinfo,
    Sigaltstack,
    Kill,
    Tkill,
    Tgkill,
    Pause,
    Alarm,
    RestartSyscall,

    // --- Network ---
    Socket,
    Socketpair,
    Bind,
    Listen,
    Accept,
    Accept4,
    Connect,
    Getsockname,
    Getpeername,
    Sendto,
    Recvfrom,
    Sendmsg,
    Recvmsg,
    Sendmmsg,
    Recvmmsg,
    Shutdown,
    Setsockopt,
    Getsockopt,

    // --- System / Time / io_uring ---
    ClockGettime,
    ClockGetres,
    ClockNanosleep,
    ClockSettime,
    Nanosleep,
    Getitimer,
    Setitimer,
    TimerCreate,
    TimerSettime,
    TimerGettime,
    TimerGetoverrun,
    TimerDelete,
    Gettimeofday,
    Settimeofday,
    Time,
    Uname,
    Sethostname,
    Setdomainname,
    Sysinfo,
    Syslog,
    Getrandom,
    Reboot,
    Getcpu,
    IoUringSetup,
    IoUringEnter,
    IoUringRegister,
}

/// Decode a raw syscall number for the given architecture.
#[inline]
pub const fn decode_nr(arch: ArchKind, nr: usize) -> Option<SyscallId> {
    match arch {
        ArchKind::X86_64 => nr_x86_64::decode(nr),
        ArchKind::Aarch64 | ArchKind::Riscv64 | ArchKind::Loongarch64 => nr_generic::decode(nr),
    }
}

/// Primary syscall trap callback registered with `KernelServices::register_syscall_handler`.
pub fn dispatch_syscall_frame(frame: &mut dyn TrapFrame) {
    let arch = active_arch();
    dispatch_for_arch(arch, frame);
}

#[inline]
const fn syscall_perf_bucket(id: SyscallId) -> r20_core::perf::SyscallBucket {
    use r20_core::perf::SyscallBucket;
    match id {
        SyscallId::Read
        | SyscallId::Write
        | SyscallId::Pread64
        | SyscallId::Pwrite64
        | SyscallId::Readv
        | SyscallId::Writev
        | SyscallId::Preadv
        | SyscallId::Pwritev
        | SyscallId::Preadv2
        | SyscallId::Pwritev2
        | SyscallId::Sendfile
        | SyscallId::CopyFileRange
        | SyscallId::Splice
        | SyscallId::Tee => SyscallBucket::ReadWrite,
        SyscallId::Futex => SyscallBucket::Futex,
        SyscallId::Poll
        | SyscallId::Ppoll
        | SyscallId::Select
        | SyscallId::Pselect6
        | SyscallId::EpollWait
        | SyscallId::EpollPwait
        | SyscallId::EpollPwait2
        | SyscallId::EpollCtl
        | SyscallId::EpollCreate1 => SyscallBucket::EpollPoll,
        SyscallId::Ioctl => SyscallBucket::Ioctl,
        SyscallId::Mmap
        | SyscallId::Munmap
        | SyscallId::Mprotect
        | SyscallId::Mremap
        | SyscallId::Madvise
        | SyscallId::Brk
        | SyscallId::Msync
        | SyscallId::Mlock
        | SyscallId::Munlock
        | SyscallId::MemfdCreate => SyscallBucket::MmOps,
        SyscallId::Socket
        | SyscallId::Socketpair
        | SyscallId::Bind
        | SyscallId::Listen
        | SyscallId::Accept
        | SyscallId::Accept4
        | SyscallId::Connect
        | SyscallId::Getsockname
        | SyscallId::Getpeername
        | SyscallId::Sendto
        | SyscallId::Recvfrom
        | SyscallId::Sendmsg
        | SyscallId::Recvmsg
        | SyscallId::Sendmmsg
        | SyscallId::Recvmmsg
        | SyscallId::Shutdown
        | SyscallId::Setsockopt
        | SyscallId::Getsockopt => SyscallBucket::NetIo,
        SyscallId::Clone
        | SyscallId::Clone3
        | SyscallId::Fork
        | SyscallId::Vfork
        | SyscallId::Execve
        | SyscallId::Execveat
        | SyscallId::Exit
        | SyscallId::ExitGroup
        | SyscallId::Wait4
        | SyscallId::Waitid => SyscallBucket::ProcClone,
        SyscallId::Openat
        | SyscallId::Openat2
        | SyscallId::Close
        | SyscallId::CloseRange
        | SyscallId::Lseek
        | SyscallId::Fstat
        | SyscallId::Newfstatat
        | SyscallId::Statx
        | SyscallId::Faccessat
        | SyscallId::Faccessat2
        | SyscallId::Getdents64
        | SyscallId::Readlinkat
        | SyscallId::Fcntl
        | SyscallId::Fsync
        | SyscallId::Fdatasync
        | SyscallId::Sync => SyscallBucket::FsMeta,
        SyscallId::ClockGettime
        | SyscallId::ClockGetres
        | SyscallId::ClockNanosleep
        | SyscallId::ClockSettime
        | SyscallId::Nanosleep
        | SyscallId::Getitimer
        | SyscallId::Setitimer
        | SyscallId::TimerCreate
        | SyscallId::TimerSettime
        | SyscallId::TimerGettime
        | SyscallId::TimerGetoverrun
        | SyscallId::TimerDelete
        | SyscallId::Gettimeofday
        | SyscallId::Time => SyscallBucket::ClockTime,
        SyscallId::Pipe2
        | SyscallId::Eventfd2
        | SyscallId::TimerfdCreate
        | SyscallId::TimerfdSettime
        | SyscallId::TimerfdGettime
        | SyscallId::Signalfd4
        | SyscallId::RtSigaction
        | SyscallId::RtSigprocmask
        | SyscallId::RtSigreturn
        | SyscallId::Kill
        | SyscallId::Tkill
        | SyscallId::Tgkill => SyscallBucket::IpcPipeSig,
        SyscallId::SchedYield => SyscallBucket::SchedYield,
        _ => SyscallBucket::Other,
    }
}

/// Dispatch a syscall trap frame using an explicit [`ArchKind`] ABI table (supports
/// cross-architecture unit testing on host).
pub fn dispatch_for_arch(arch: ArchKind, frame: &mut dyn TrapFrame) {
    let nr = frame.syscall_nr();
    let args = frame.args();

    let id = match decode_nr(arch, nr) {
        Some(id) => id,
        None => {
            frame.set_ret(Errno::ENOSYS.to_isize() as usize);
            return;
        }
    };

    let perf = r20_core::perf::is_enabled();
    let t0 = if perf { r20_core::perf::ticks_now() } else { 0 };
    // Special syscalls that mutate `frame` directly (execve, rt_sigreturn, arch_prctl, clone/fork).
    let res: SysResult<usize> = match id {
        // --- File / VFS ---
        SyscallId::Read => fs::sys_read(args[0] as i32, args[1], args[2]),
        SyscallId::Write => fs::sys_write(args[0] as i32, args[1], args[2]),
        SyscallId::Pread64 => fs::sys_pread64(args[0] as i32, args[1], args[2], args[3] as i64),
        SyscallId::Pwrite64 => fs::sys_pwrite64(args[0] as i32, args[1], args[2], args[3] as i64),
        SyscallId::Readv => fs::sys_readv(args[0] as i32, args[1], args[2]),
        SyscallId::Writev => fs::sys_writev(args[0] as i32, args[1], args[2]),
        SyscallId::Preadv => fs::sys_preadv(args[0] as i32, args[1], args[2], args[3] as i64),
        SyscallId::Pwritev => fs::sys_pwritev(args[0] as i32, args[1], args[2], args[3] as i64),
        SyscallId::Preadv2 => {
            fs::sys_preadv2(args[0] as i32, args[1], args[2], args[3] as i64, args[5] as u32)
        }
        SyscallId::Pwritev2 => {
            fs::sys_pwritev2(args[0] as i32, args[1], args[2], args[3] as i64, args[5] as u32)
        }
        SyscallId::Open => fs::sys_openat(arch, crate::types::AT_FDCWD, args[0], args[1] as u32, args[2] as u32),
        SyscallId::Openat => fs::sys_openat(arch, args[0] as i32, args[1], args[2] as u32, args[3] as u32),
        SyscallId::Openat2 => fs::sys_openat2(arch, args[0] as i32, args[1], args[2], args[3]),
        SyscallId::Creat => fs::sys_openat(
            arch,
            crate::types::AT_FDCWD,
            args[0],
            (r20_core::vfs_iface::OpenFlags::O_CREAT
                | r20_core::vfs_iface::OpenFlags::O_WRONLY
                | r20_core::vfs_iface::OpenFlags::O_TRUNC)
                .bits(),
            args[1] as u32,
        ),
        SyscallId::Close => fs::sys_close(args[0] as i32),
        SyscallId::CloseRange => fs::sys_close_range(args[0] as u32, args[1] as u32, args[2] as u32),
        SyscallId::Lseek => fs::sys_lseek(args[0] as i32, args[1] as i64, args[2] as i32),
        SyscallId::Stat => fs::sys_newfstatat(arch, crate::types::AT_FDCWD, args[0], args[1], 0),
        SyscallId::Lstat => fs::sys_newfstatat(
            arch,
            crate::types::AT_FDCWD,
            args[0],
            args[1],
            crate::types::AT_SYMLINK_NOFOLLOW,
        ),
        SyscallId::Fstat => fs::sys_fstat(arch, args[0] as i32, args[1]),
        SyscallId::Newfstatat => {
            fs::sys_newfstatat(arch, args[0] as i32, args[1], args[2], args[3] as u32)
        }
        SyscallId::Statx => {
            fs::sys_statx(args[0] as i32, args[1], args[2] as u32, args[3] as u32, args[4])
        }
        SyscallId::Access => fs::sys_faccessat(crate::types::AT_FDCWD, args[0], args[1] as u32, 0),
        SyscallId::Faccessat => fs::sys_faccessat(args[0] as i32, args[1], args[2] as u32, 0),
        SyscallId::Faccessat2 => {
            fs::sys_faccessat(args[0] as i32, args[1], args[2] as u32, args[3] as u32)
        }
        SyscallId::Getdents => fs::sys_getdents64(args[0] as i32, args[1], args[2]),
        SyscallId::Getdents64 => fs::sys_getdents64(args[0] as i32, args[1], args[2]),
        SyscallId::Mkdir => fs::sys_mkdirat(crate::types::AT_FDCWD, args[0], args[1] as u32),
        SyscallId::Mkdirat => fs::sys_mkdirat(args[0] as i32, args[1], args[2] as u32),
        SyscallId::Rmdir => fs::sys_unlinkat(crate::types::AT_FDCWD, args[0], crate::types::AT_REMOVEDIR),
        SyscallId::Unlink => fs::sys_unlinkat(crate::types::AT_FDCWD, args[0], 0),
        SyscallId::Unlinkat => fs::sys_unlinkat(args[0] as i32, args[1], args[2] as u32),
        SyscallId::Rename => {
            fs::sys_renameat2(crate::types::AT_FDCWD, args[0], crate::types::AT_FDCWD, args[1], 0)
        }
        SyscallId::Renameat => {
            fs::sys_renameat2(args[0] as i32, args[1], args[2] as i32, args[3], 0)
        }
        SyscallId::Renameat2 => {
            fs::sys_renameat2(args[0] as i32, args[1], args[2] as i32, args[3], args[4] as u32)
        }
        SyscallId::Symlink => fs::sys_symlinkat(args[0], crate::types::AT_FDCWD, args[1]),
        SyscallId::Symlinkat => fs::sys_symlinkat(args[0], args[1] as i32, args[2]),
        SyscallId::Readlink => fs::sys_readlinkat(crate::types::AT_FDCWD, args[0], args[1], args[2]),
        SyscallId::Readlinkat => fs::sys_readlinkat(args[0] as i32, args[1], args[2], args[3]),
        SyscallId::Link => {
            fs::sys_linkat(crate::types::AT_FDCWD, args[0], crate::types::AT_FDCWD, args[1], 0)
        }
        SyscallId::Linkat => {
            fs::sys_linkat(args[0] as i32, args[1], args[2] as i32, args[3], args[4] as u32)
        }
        SyscallId::Chmod => fs::sys_fchmodat(crate::types::AT_FDCWD, args[0], args[1] as u32, 0),
        SyscallId::Fchmod => fs::sys_fchmod(args[0] as i32, args[1] as u32),
        SyscallId::Fchmodat => fs::sys_fchmodat(args[0] as i32, args[1], args[2] as u32, 0),
        SyscallId::Fchmodat2 => {
            fs::sys_fchmodat(args[0] as i32, args[1], args[2] as u32, args[3] as u32)
        }
        SyscallId::Chown => {
            fs::sys_fchownat(crate::types::AT_FDCWD, args[0], args[1] as u32, args[2] as u32, 0)
        }
        SyscallId::Lchown => fs::sys_fchownat(
            crate::types::AT_FDCWD,
            args[0],
            args[1] as u32,
            args[2] as u32,
            crate::types::AT_SYMLINK_NOFOLLOW,
        ),
        SyscallId::Fchown => fs::sys_fchown(args[0] as i32, args[1] as u32, args[2] as u32),
        SyscallId::Fchownat => fs::sys_fchownat(
            args[0] as i32,
            args[1],
            args[2] as u32,
            args[3] as u32,
            args[4] as u32,
        ),
        SyscallId::Truncate => fs::sys_truncate(args[0], args[1] as i64),
        SyscallId::Ftruncate => fs::sys_ftruncate(args[0] as i32, args[1] as i64),
        SyscallId::Fallocate => {
            fs::sys_fallocate(args[0] as i32, args[1] as i32, args[2] as i64, args[3] as i64)
        }
        SyscallId::Fadvise64 | SyscallId::Readahead => Ok(0),
        SyscallId::Flock => fs::sys_flock(args[0] as i32, args[1] as i32),
        SyscallId::Fsync | SyscallId::Fdatasync => fs::sys_fsync(args[0] as i32),
        SyscallId::Sync => fs::sys_sync(),
        SyscallId::Syncfs => fs::sys_syncfs(args[0] as i32),
        SyscallId::Mknod => {
            fs::sys_mknodat(crate::types::AT_FDCWD, args[0], args[1] as u32, args[2] as u64)
        }
        SyscallId::Mknodat => {
            fs::sys_mknodat(args[0] as i32, args[1], args[2] as u32, args[3] as u64)
        }
        SyscallId::Dup => fs::sys_dup(args[0] as i32),
        SyscallId::Dup2 => fs::sys_dup2(args[0] as i32, args[1] as i32),
        SyscallId::Dup3 => fs::sys_dup3(args[0] as i32, args[1] as i32, args[2] as u32),
        SyscallId::Fcntl => fs::sys_fcntl(arch, args[0] as i32, args[1] as u32, args[2]),
        SyscallId::Ioctl => fs::sys_ioctl(args[0] as i32, args[1], args[2]),
        SyscallId::Pipe => fs::sys_pipe2(arch, args[0], 0),
        SyscallId::Pipe2 => fs::sys_pipe2(arch, args[0], args[1] as u32),
        SyscallId::Splice => fs::sys_splice(
            args[0] as i32,
            args[1],
            args[2] as i32,
            args[3],
            args[4],
            args[5] as u32,
        ),
        SyscallId::Sendfile => fs::sys_sendfile(args[0] as i32, args[1] as i32, args[2], args[3]),
        SyscallId::Tee => fs::sys_tee(args[0] as i32, args[1] as i32, args[2], args[3] as u32),
        SyscallId::Vmsplice => fs::sys_vmsplice(args[0] as i32, args[1], args[2], args[3] as u32),
        SyscallId::CopyFileRange => fs::sys_copy_file_range(
            args[0] as i32,
            args[1],
            args[2] as i32,
            args[3],
            args[4],
            args[5] as u32,
        ),
        SyscallId::Mount => fs::sys_mount(args[0], args[1], args[2], args[3] as u64, args[4]),
        SyscallId::Umount2 => fs::sys_umount2(args[0], args[1] as u64),
        SyscallId::Chdir => fs::sys_chdir(args[0]),
        SyscallId::Fchdir => fs::sys_fchdir(args[0] as i32),
        SyscallId::Chroot => fs::sys_chdir(args[0]),
        SyscallId::Getcwd => fs::sys_getcwd(args[0], args[1]),
        SyscallId::Umask => fs::sys_umask(args[0] as u32),
        SyscallId::Statfs => fs::sys_statfs(args[0], args[1]),
        SyscallId::Fstatfs => fs::sys_fstatfs(args[0] as i32, args[1]),
        SyscallId::Utime => fs::sys_utime(args[0], args[1]),
        SyscallId::Utimes => fs::sys_futimesat(crate::types::AT_FDCWD, args[0], args[1]),
        SyscallId::Futimesat => fs::sys_futimesat(args[0] as i32, args[1], args[2]),
        SyscallId::Utimensat => {
            fs::sys_utimensat(args[0] as i32, args[1], args[2], args[3] as u32)
        }
        SyscallId::Setxattr => fs::sys_setxattr(args[0], args[1], args[2], args[3], args[4] as u32, true),
        SyscallId::Lsetxattr => fs::sys_setxattr(args[0], args[1], args[2], args[3], args[4] as u32, false),
        SyscallId::Fsetxattr => fs::sys_fsetxattr(args[0] as i32, args[1], args[2], args[3], args[4] as u32),
        SyscallId::Getxattr => fs::sys_getxattr(args[0], args[1], args[2], args[3], true),
        SyscallId::Lgetxattr => fs::sys_getxattr(args[0], args[1], args[2], args[3], false),
        SyscallId::Fgetxattr => fs::sys_fgetxattr(args[0] as i32, args[1], args[2], args[3]),
        SyscallId::Listxattr => fs::sys_listxattr(args[0], args[1], args[2], true),
        SyscallId::Llistxattr => fs::sys_listxattr(args[0], args[1], args[2], false),
        SyscallId::Flistxattr => fs::sys_flistxattr(args[0] as i32, args[1], args[2]),
        SyscallId::Removexattr => fs::sys_removexattr(args[0], args[1], true),
        SyscallId::Lremovexattr => fs::sys_removexattr(args[0], args[1], false),
        SyscallId::Fremovexattr => fs::sys_fremovexattr(args[0] as i32, args[1]),
        SyscallId::MemfdCreate => fs::sys_memfd_create(args[0], args[1] as u32),
        SyscallId::Eventfd => fs::sys_eventfd2(args[0] as u64, 0),
        SyscallId::Eventfd2 => fs::sys_eventfd2(args[0] as u64, args[1] as u32),
        SyscallId::TimerfdCreate => fs::sys_timerfd_create(args[0] as i32, args[1] as u32),
        SyscallId::TimerfdSettime => {
            fs::sys_timerfd_settime(args[0] as i32, args[1] as u32, args[2], args[3])
        }
        SyscallId::TimerfdGettime => fs::sys_timerfd_gettime(args[0] as i32, args[1]),
        SyscallId::EpollCreate => {
            if (args[0] as i32) <= 0 {
                Err(Errno::EINVAL)
            } else {
                fs::sys_epoll_create1(0)
            }
        }
        SyscallId::EpollCreate1 => fs::sys_epoll_create1(args[0] as u32),
        SyscallId::EpollCtl => {
            fs::sys_epoll_ctl(arch, args[0] as i32, args[1] as i32, args[2] as i32, args[3])
        }
        SyscallId::EpollWait => {
            fs::sys_epoll_pwait(arch, args[0] as i32, args[1], args[2] as i32, args[3] as i32, 0, 8)
        }
        SyscallId::EpollPwait => fs::sys_epoll_pwait(
            arch,
            args[0] as i32,
            args[1],
            args[2] as i32,
            args[3] as i32,
            args[4],
            args[5],
        ),
        SyscallId::EpollPwait2 => fs::sys_epoll_pwait2(
            arch,
            args[0] as i32,
            args[1],
            args[2] as i32,
            args[3],
            args[4],
            args[5],
        ),
        SyscallId::Poll => fs::sys_poll(args[0], args[1], args[2] as i32),
        SyscallId::Ppoll => fs::sys_ppoll(args[0], args[1], args[2], args[3], args[4]),
        SyscallId::Select => {
            fs::sys_select(args[0] as i32, args[1], args[2], args[3], args[4])
        }
        SyscallId::Pselect6 => {
            fs::sys_pselect6(args[0] as i32, args[1], args[2], args[3], args[4], args[5])
        }
        SyscallId::Signalfd => fs::sys_signalfd4(args[0] as i32, args[1], args[2], 0),
        SyscallId::Signalfd4 => {
            fs::sys_signalfd4(args[0] as i32, args[1], args[2], args[3] as u32)
        }
        SyscallId::InotifyInit => fs::sys_inotify_init1(0),
        SyscallId::InotifyInit1 => fs::sys_inotify_init1(args[0] as u32),
        SyscallId::InotifyAddWatch => {
            fs::sys_inotify_add_watch(args[0] as i32, args[1], args[2] as u32)
        }
        SyscallId::InotifyRmWatch => fs::sys_inotify_rm_watch(args[0] as i32, args[1] as i32),

        // --- Memory ---
        SyscallId::Brk => mm::sys_brk(args[0]),
        SyscallId::Mmap => mm::sys_mmap(
            args[0],
            args[1],
            args[2] as u32,
            args[3] as u32,
            args[4] as i32,
            args[5] as u64,
        ),
        SyscallId::Munmap => mm::sys_munmap(args[0], args[1]),
        SyscallId::Mprotect => mm::sys_mprotect(args[0], args[1], args[2] as u32),
        SyscallId::Mremap => mm::sys_mremap(args[0], args[1], args[2], args[3] as u32, args[4]),
        SyscallId::Madvise => mm::sys_madvise(args[0], args[1], args[2] as i32),
        SyscallId::Msync => mm::sys_msync(args[0], args[1], args[2] as u32),
        SyscallId::Mlock | SyscallId::Munlock | SyscallId::Mlockall | SyscallId::Munlockall => Ok(0),
        SyscallId::Mincore => mm::sys_mincore(args[0], args[1], args[2]),

        // --- Process / Sched / Sync ---
        SyscallId::Clone => proc::sys_clone(arch, frame, args),
        SyscallId::Clone3 => proc::sys_clone3(frame, args[0], args[1]),
        SyscallId::Fork => proc::sys_fork(frame),
        SyscallId::Vfork => proc::sys_vfork(frame),
        SyscallId::Execve => {
            match proc::sys_execve(arch, frame, crate::types::AT_FDCWD, args[0], args[1], args[2], 0) {
                Ok(()) => return, // `frame` now holds new entry ip/sp/ret=0
                Err(e) => Err(e),
            }
        }
        SyscallId::Execveat => {
            match proc::sys_execve(
                arch,
                frame,
                args[0] as i32,
                args[1],
                args[2],
                args[3],
                args[4] as u32,
            ) {
                Ok(()) => return,
                Err(e) => Err(e),
            }
        }
        SyscallId::Exit => proc::sys_exit(args[0] as i32),
        SyscallId::ExitGroup => proc::sys_exit_group(args[0] as i32),
        SyscallId::Wait4 => proc::sys_wait4(args[0] as i32, args[1], args[2] as u32, args[3]),
        SyscallId::Waitid => {
            proc::sys_waitid(args[0] as u32, args[1] as i32, args[2], args[3] as u32, args[4])
        }
        SyscallId::Getpid => proc::sys_getpid(),
        SyscallId::Getppid => proc::sys_getppid(),
        SyscallId::Gettid => proc::sys_gettid(),
        SyscallId::SetTidAddress => proc::sys_set_tid_address(args[0]),
        SyscallId::Getuid => proc::sys_getuid(),
        SyscallId::Geteuid => proc::sys_geteuid(),
        SyscallId::Getgid => proc::sys_getgid(),
        SyscallId::Getegid => proc::sys_getegid(),
        SyscallId::Getresuid => proc::sys_getresuid(args[0], args[1], args[2]),
        SyscallId::Getresgid => proc::sys_getresgid(args[0], args[1], args[2]),
        SyscallId::Setuid => proc::sys_setuid(args[0] as u32),
        SyscallId::Setgid => proc::sys_setgid(args[0] as u32),
        SyscallId::Setreuid => proc::sys_setreuid(args[0] as u32, args[1] as u32),
        SyscallId::Setregid => proc::sys_setregid(args[0] as u32, args[1] as u32),
        SyscallId::Setresuid => {
            proc::sys_setresuid(args[0] as u32, args[1] as u32, args[2] as u32)
        }
        SyscallId::Setresgid => {
            proc::sys_setresgid(args[0] as u32, args[1] as u32, args[2] as u32)
        }
        SyscallId::Setfsuid => proc::sys_getuid(),
        SyscallId::Setfsgid => proc::sys_getgid(),
        SyscallId::Getgroups => proc::sys_getgroups(args[0] as i32, args[1]),
        SyscallId::Setgroups => Ok(0),
        SyscallId::Getpgid => proc::sys_getpgid(args[0] as i32),
        SyscallId::Setpgid => proc::sys_setpgid(args[0] as i32, args[1] as i32),
        SyscallId::Getpgrp => proc::sys_getpgid(0),
        SyscallId::Setsid => proc::sys_setsid(),
        SyscallId::Getsid => proc::sys_getsid(args[0] as i32),
        SyscallId::SchedYield => proc::sys_sched_yield(),
        SyscallId::SchedSetaffinity => {
            proc::sys_sched_setaffinity(args[0] as i32, args[1], args[2])
        }
        SyscallId::SchedGetaffinity => {
            proc::sys_sched_getaffinity(args[0] as i32, args[1], args[2])
        }
        SyscallId::SchedSetscheduler => {
            proc::sys_sched_setscheduler(args[0] as i32, args[1] as u32, args[2])
        }
        SyscallId::SchedGetscheduler => proc::sys_sched_getscheduler(args[0] as i32),
        SyscallId::SchedSetparam => proc::sys_sched_setparam(args[0] as i32, args[1]),
        SyscallId::SchedGetparam => proc::sys_sched_getparam(args[0] as i32, args[1]),
        SyscallId::SchedGetPriorityMax => proc::sys_sched_get_priority_max(args[0] as u32),
        SyscallId::SchedGetPriorityMin => proc::sys_sched_get_priority_min(args[0] as u32),
        SyscallId::SchedRrGetInterval => proc::sys_sched_rr_get_interval(args[0] as i32, args[1]),
        SyscallId::Prlimit64 => proc::sys_prlimit64(args[0] as i32, args[1] as u32, args[2], args[3]),
        SyscallId::Getrlimit => proc::sys_prlimit64(0, args[0] as u32, 0, args[1]),
        SyscallId::Setrlimit => proc::sys_prlimit64(0, args[0] as u32, args[1], 0),
        SyscallId::Getrusage => proc::sys_getrusage(args[0] as i32, args[1]),
        SyscallId::Times => proc::sys_times(args[0]),
        SyscallId::Getpriority => Ok(20), // Linux returns 20 - nice (nice=0 -> 20)
        SyscallId::Setpriority => Ok(0),
        SyscallId::Personality => Ok(0),
        SyscallId::Capget => proc::sys_capget(args[0], args[1]),
        SyscallId::Capset => proc::sys_capset(args[0], args[1]),
        SyscallId::Rseq => Err(Errno::ENOSYS),
        SyscallId::Prctl => proc::sys_prctl(args[0] as i32, args[1], args[2], args[3], args[4]),
        SyscallId::ArchPrctl => proc::sys_arch_prctl(frame, args[0], args[1]),
        SyscallId::Futex => proc::sys_futex(
            args[0],
            args[1] as u32,
            args[2] as u32,
            args[3],
            args[4],
            args[5] as u32,
        ),
        SyscallId::GetRobustList => proc::sys_get_robust_list(args[0] as i32, args[1], args[2]),
        SyscallId::SetRobustList => proc::sys_set_robust_list(args[0], args[1]),
        SyscallId::Membarrier => Ok(0),

        // --- Signals ---
        SyscallId::RtSigaction => {
            signal::sys_rt_sigaction(arch, args[0] as u32, args[1], args[2], args[3])
        }
        SyscallId::RtSigprocmask => {
            signal::sys_rt_sigprocmask(args[0] as i32, args[1], args[2], args[3])
        }
        SyscallId::RtSigpending => signal::sys_rt_sigpending(args[0], args[1]),
        SyscallId::RtSigreturn => {
            match signal::sys_rt_sigreturn(frame) {
                Ok(()) => return, // `frame` restored directly
                Err(e) => Err(e),
            }
        }
        SyscallId::RtSigsuspend => signal::sys_rt_sigsuspend(args[0], args[1]),
        SyscallId::RtSigtimedwait => {
            signal::sys_rt_sigtimedwait(args[0], args[1], args[2], args[3])
        }
        SyscallId::RtSigqueueinfo => {
            signal::sys_kill(args[0] as i32, args[1] as u32)
        }
        SyscallId::Sigaltstack => signal::sys_sigaltstack(args[0], args[1]),
        SyscallId::Kill => signal::sys_kill(args[0] as i32, args[1] as u32),
        SyscallId::Tkill => signal::sys_tkill(args[0] as i32, args[1] as u32),
        SyscallId::Tgkill => signal::sys_tgkill(args[0] as i32, args[1] as i32, args[2] as u32),
        SyscallId::Pause => signal::sys_pause(),
        SyscallId::Alarm => sys::sys_alarm(args[0] as u32),
        SyscallId::RestartSyscall => Ok(0),

        // --- Network ---
        SyscallId::Socket => net::sys_socket(args[0] as i32, args[1] as i32, args[2] as i32),
        SyscallId::Socketpair => {
            net::sys_socketpair(args[0] as i32, args[1] as i32, args[2] as i32, args[3])
        }
        SyscallId::Bind => net::sys_bind(args[0] as i32, args[1], args[2] as u32),
        SyscallId::Listen => net::sys_listen(args[0] as i32, args[1] as i32),
        SyscallId::Accept => net::sys_accept4(args[0] as i32, args[1], args[2], 0),
        SyscallId::Accept4 => net::sys_accept4(args[0] as i32, args[1], args[2], args[3] as u32),
        SyscallId::Connect => net::sys_connect(args[0] as i32, args[1], args[2] as u32),
        SyscallId::Getsockname => net::sys_getsockname(args[0] as i32, args[1], args[2]),
        SyscallId::Getpeername => net::sys_getpeername(args[0] as i32, args[1], args[2]),
        SyscallId::Sendto => net::sys_sendto(
            args[0] as i32,
            args[1],
            args[2],
            args[3] as u32,
            args[4],
            args[5] as u32,
        ),
        SyscallId::Recvfrom => net::sys_recvfrom(
            args[0] as i32,
            args[1],
            args[2],
            args[3] as u32,
            args[4],
            args[5],
        ),
        SyscallId::Sendmsg => net::sys_sendmsg(args[0] as i32, args[1], args[2] as u32),
        SyscallId::Recvmsg => net::sys_recvmsg(args[0] as i32, args[1], args[2] as u32),
        SyscallId::Sendmmsg => {
            net::sys_sendmmsg(args[0] as i32, args[1], args[2] as u32, args[3] as u32)
        }
        SyscallId::Recvmmsg => {
            net::sys_recvmmsg(args[0] as i32, args[1], args[2] as u32, args[3] as u32, args[4])
        }
        SyscallId::Shutdown => net::sys_shutdown(args[0] as i32, args[1] as i32),
        SyscallId::Setsockopt => net::sys_setsockopt(
            args[0] as i32,
            args[1] as i32,
            args[2] as i32,
            args[3],
            args[4] as u32,
        ),
        SyscallId::Getsockopt => net::sys_getsockopt(
            args[0] as i32,
            args[1] as i32,
            args[2] as i32,
            args[3],
            args[4],
        ),

        // --- System / Time / io_uring ---
        SyscallId::ClockGettime => sys::sys_clock_gettime(args[0] as i32, args[1]),
        SyscallId::ClockGetres => sys::sys_clock_getres(args[0] as i32, args[1]),
        SyscallId::ClockNanosleep => {
            sys::sys_clock_nanosleep(args[0] as i32, args[1] as u32, args[2], args[3])
        }
        SyscallId::ClockSettime => sys::sys_clock_settime(args[0] as i32, args[1]),
        SyscallId::Nanosleep => sys::sys_nanosleep(args[0], args[1]),
        SyscallId::Getitimer => sys::sys_getitimer(args[0] as i32, args[1]),
        SyscallId::Setitimer => sys::sys_setitimer(args[0] as i32, args[1], args[2]),
        SyscallId::TimerCreate => sys::sys_timer_create(args[0] as i32, args[1], args[2]),
        SyscallId::TimerSettime => {
            sys::sys_timer_settime(args[0] as i32, args[1] as u32, args[2], args[3])
        }
        SyscallId::TimerGettime => sys::sys_timer_gettime(args[0] as i32, args[1]),
        SyscallId::TimerGetoverrun => sys::sys_timer_getoverrun(args[0] as i32),
        SyscallId::TimerDelete => sys::sys_timer_delete(args[0] as i32),
        SyscallId::Gettimeofday => sys::sys_gettimeofday(args[0], args[1]),
        SyscallId::Settimeofday => Ok(0),
        SyscallId::Time => sys::sys_time(args[0]),
        SyscallId::Uname => sys::sys_uname(arch, args[0]),
        SyscallId::Sethostname => sys::sys_sethostname(args[0], args[1]),
        SyscallId::Setdomainname => sys::sys_setdomainname(args[0], args[1]),
        SyscallId::Sysinfo => sys::sys_sysinfo(args[0]),
        SyscallId::Syslog => Ok(0),
        SyscallId::Getrandom => sys::sys_getrandom(args[0], args[1], args[2] as u32),
        SyscallId::Reboot => {
            sys::sys_reboot(args[0] as u32, args[1] as u32, args[2] as u32, args[3])
        }
        SyscallId::Getcpu => sys::sys_getcpu(args[0], args[1], args[2]),
        SyscallId::IoUringSetup => sys::sys_io_uring_setup(args[0] as u32, args[1]),
        SyscallId::IoUringEnter => sys::sys_io_uring_enter(
            args[0] as i32,
            args[1] as u32,
            args[2] as u32,
            args[3] as u32,
            args[4],
            args[5],
        ),
        SyscallId::IoUringRegister => {
            sys::sys_io_uring_register(args[0] as i32, args[1] as u32, args[2], args[3] as u32)
        }
    };

    if perf {
        let dt = r20_core::perf::ticks_now().wrapping_sub(t0);
        r20_core::perf::record_syscall(syscall_perf_bucket(id), dt);
    }
    frame.set_ret(to_isize(res) as usize);
}
