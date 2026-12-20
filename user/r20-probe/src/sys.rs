//! Portable Linux 64-bit syscall numbers, wrappers, ABI structs, and zero-alloc stdio formatting
//! for `r20-probe` across `x86_64`, `aarch64`, `riscv64`, and `loongarch64`.

#![allow(dead_code)]

use core::fmt::{self, Write};
use core::mem::size_of;

use crate::arch::{syscall0, syscall1, syscall2, syscall3, syscall4, syscall5, syscall6};

// =============================================================================
// Syscall Numbers (x86_64 vs asm-generic aarch64/riscv64/loongarch64)
// =============================================================================

#[cfg(target_arch = "x86_64")]
pub mod nr {
    pub const READ: usize = 0;
    pub const WRITE: usize = 1;
    pub const CLOSE: usize = 3;
    pub const FSTAT: usize = 5;
    pub const POLL: usize = 7;
    pub const LSEEK: usize = 8;
    pub const MMAP: usize = 9;
    pub const MPROTECT: usize = 10;
    pub const MUNMAP: usize = 11;
    pub const RT_SIGACTION: usize = 13;
    pub const RT_SIGPROCMASK: usize = 14;
    pub const IOCTL: usize = 16;
    pub const SCHED_YIELD: usize = 24;
    pub const MADVISE: usize = 28;
    pub const GETPID: usize = 39;
    pub const SENDFILE: usize = 40;
    pub const SOCKET: usize = 41;
    pub const CONNECT: usize = 42;
    pub const ACCEPT: usize = 43;
    pub const SENDTO: usize = 44;
    pub const RECVFROM: usize = 45;
    pub const SENDMSG: usize = 46;
    pub const RECVMSG: usize = 47;
    pub const SHUTDOWN: usize = 48;
    pub const BIND: usize = 49;
    pub const LISTEN: usize = 50;
    pub const GETSOCKNAME: usize = 51;
    pub const SOCKETPAIR: usize = 53;
    pub const SETSOCKOPT: usize = 54;
    pub const GETSOCKOPT: usize = 55;
    pub const CLONE: usize = 56;
    pub const EXIT: usize = 60;
    pub const WAIT4: usize = 61;
    pub const KILL: usize = 62;
    pub const UNAME: usize = 63;
    pub const FCNTL: usize = 72;
    pub const FLOCK: usize = 73;
    pub const FSYNC: usize = 74;
    pub const FTRUNCATE: usize = 77;
    pub const GETCWD: usize = 79;
    pub const SYSINFO: usize = 99;
    pub const GETUID: usize = 102;
    pub const GETEUID: usize = 107;
    pub const GETPPID: usize = 110;
    pub const CAPGET: usize = 125;
    pub const RT_SIGPENDING: usize = 127;
    pub const PRCTL: usize = 157;
    pub const SYNC: usize = 162;
    pub const GETTID: usize = 186;
    pub const FUTEX: usize = 202;
    pub const GETDENTS64: usize = 217;
    pub const CLOCK_GETTIME: usize = 228;
    pub const EXIT_GROUP: usize = 231;
    pub const EPOLL_CTL: usize = 233;
    pub const TGKILL: usize = 234;
    pub const INOTIFY_ADD_WATCH: usize = 254;
    pub const INOTIFY_RM_WATCH: usize = 255;
    pub const OPENAT: usize = 257;
    pub const NEWFSTATAT: usize = 262;
    pub const UNLINKAT: usize = 263;
    pub const READLINKAT: usize = 267;
    pub const SPLICE: usize = 275;
    pub const TEE: usize = 276;
    pub const EPOLL_PWAIT: usize = 281;
    pub const TIMERFD_CREATE: usize = 283;
    pub const TIMERFD_SETTIME: usize = 286;
    pub const TIMERFD_GETTIME: usize = 287;
    pub const SIGNALFD4: usize = 289;
    pub const EVENTFD2: usize = 290;
    pub const EPOLL_CREATE1: usize = 291;
    pub const PIPE2: usize = 293;
    pub const INOTIFY_INIT1: usize = 294;
    pub const GETRANDOM: usize = 318;
    pub const MEMFD_CREATE: usize = 319;
    pub const COPY_FILE_RANGE: usize = 326;
    pub const STATX: usize = 332;
    pub const IO_URING_SETUP: usize = 425;
    pub const IO_URING_ENTER: usize = 426;
    pub const IO_URING_REGISTER: usize = 427;
}

#[cfg(not(target_arch = "x86_64"))]
pub mod nr {
    pub const GETCWD: usize = 17;
    pub const EVENTFD2: usize = 19;
    pub const EPOLL_CREATE1: usize = 20;
    pub const EPOLL_CTL: usize = 21;
    pub const EPOLL_PWAIT: usize = 22;
    pub const FCNTL: usize = 25;
    pub const INOTIFY_INIT1: usize = 26;
    pub const INOTIFY_ADD_WATCH: usize = 27;
    pub const INOTIFY_RM_WATCH: usize = 28;
    pub const IOCTL: usize = 29;
    pub const FLOCK: usize = 32;
    pub const UNLINKAT: usize = 35;
    pub const FTRUNCATE: usize = 46;
    pub const OPENAT: usize = 56;
    pub const CLOSE: usize = 57;
    pub const PIPE2: usize = 59;
    pub const GETDENTS64: usize = 61;
    pub const LSEEK: usize = 62;
    pub const READ: usize = 63;
    pub const WRITE: usize = 64;
    pub const SENDFILE: usize = 71;
    pub const PPOLL: usize = 73;
    pub const SIGNALFD4: usize = 74;
    pub const SPLICE: usize = 76;
    pub const TEE: usize = 77;
    pub const READLINKAT: usize = 78;
    pub const NEWFSTATAT: usize = 79;
    pub const FSTAT: usize = 80;
    pub const SYNC: usize = 81;
    pub const FSYNC: usize = 82;
    pub const TIMERFD_CREATE: usize = 85;
    pub const TIMERFD_SETTIME: usize = 86;
    pub const TIMERFD_GETTIME: usize = 87;
    pub const CAPGET: usize = 90;
    pub const EXIT: usize = 93;
    pub const EXIT_GROUP: usize = 94;
    pub const FUTEX: usize = 98;
    pub const CLOCK_GETTIME: usize = 113;
    pub const SCHED_YIELD: usize = 124;
    pub const KILL: usize = 129;
    pub const TGKILL: usize = 131;
    pub const RT_SIGACTION: usize = 134;
    pub const RT_SIGPROCMASK: usize = 135;
    pub const RT_SIGPENDING: usize = 136;
    pub const UNAME: usize = 160;
    pub const PRCTL: usize = 167;
    pub const GETPID: usize = 172;
    pub const GETPPID: usize = 173;
    pub const GETUID: usize = 174;
    pub const GETEUID: usize = 175;
    pub const GETTID: usize = 178;
    pub const SYSINFO: usize = 179;
    pub const SOCKET: usize = 198;
    pub const SOCKETPAIR: usize = 199;
    pub const BIND: usize = 200;
    pub const LISTEN: usize = 201;
    pub const ACCEPT: usize = 202;
    pub const CONNECT: usize = 203;
    pub const GETSOCKNAME: usize = 204;
    pub const SENDTO: usize = 206;
    pub const RECVFROM: usize = 207;
    pub const SETSOCKOPT: usize = 208;
    pub const GETSOCKOPT: usize = 209;
    pub const SHUTDOWN: usize = 210;
    pub const SENDMSG: usize = 211;
    pub const RECVMSG: usize = 212;
    pub const MUNMAP: usize = 215;
    pub const CLONE: usize = 220;
    pub const MMAP: usize = 222;
    pub const MPROTECT: usize = 226;
    pub const MADVISE: usize = 233;
    pub const WAIT4: usize = 260;
    pub const GETRANDOM: usize = 278;
    pub const MEMFD_CREATE: usize = 279;
    pub const COPY_FILE_RANGE: usize = 285;
    pub const STATX: usize = 291;
    pub const IO_URING_SETUP: usize = 425;
    pub const IO_URING_ENTER: usize = 426;
    pub const IO_URING_REGISTER: usize = 427;
}

// =============================================================================
// Constants & Structs
// =============================================================================

pub const AT_FDCWD: isize = -100;
pub const AT_EMPTY_PATH: usize = 0x1000;
pub const O_RDONLY: usize = 0;
pub const O_WRONLY: usize = 1;
pub const O_RDWR: usize = 2;
pub const O_CREAT: usize = 0o100;
pub const O_TRUNC: usize = 0o1000;
pub const O_NONBLOCK: usize = 0o4000;
pub const O_CLOEXEC: usize = 0o2000000;

pub const PROT_READ: usize = 1;
pub const PROT_WRITE: usize = 2;
pub const MAP_SHARED: usize = 0x01;
pub const MAP_PRIVATE: usize = 0x02;
pub const MAP_ANONYMOUS: usize = 0x20;
pub const MADV_HUGEPAGE: usize = 14;
pub const MADV_NOHUGEPAGE: usize = 15;

pub const CLOCK_MONOTONIC: i32 = 1;
pub const SIGUSR1: u32 = 10;
pub const SIGCHLD: usize = 17;
pub const SA_RESTORER: u64 = 0x0400_0000;
pub const SIG_BLOCK: usize = 0;
pub const SIG_UNBLOCK: usize = 1;

pub const CLONE_VM: usize = 0x0000_0100;
pub const CLONE_FS: usize = 0x0000_0200;
pub const CLONE_FILES: usize = 0x0000_0400;
pub const CLONE_SIGHAND: usize = 0x0000_0800;
pub const CLONE_THREAD: usize = 0x0001_0000;
pub const CLONE_CHILD_CLEARTID: usize = 0x0020_0000;

pub const FUTEX_WAIT: usize = 0;
pub const FUTEX_WAKE: usize = 1;
pub const FUTEX_PRIVATE_FLAG: usize = 128;

pub const MFD_ALLOW_SEALING: usize = 2;
pub const F_ADD_SEALS: usize = 1033;
pub const F_GET_SEALS: usize = 1034;
pub const F_SEAL_SHRINK: usize = 2;

pub const EPOLL_CTL_ADD: usize = 1;
pub const EPOLLIN: u32 = 0x0001;
pub const EPOLLET: u32 = 1 << 31;

pub const AF_UNIX: i32 = 1;
pub const AF_INET: i32 = 2;
pub const AF_INET6: i32 = 10;
pub const AF_NETLINK: i32 = 16;
pub const NETLINK_KOBJECT_UEVENT: i32 = 15;
pub const SOCK_STREAM: i32 = 1;
pub const SOCK_DGRAM: i32 = 2;
pub const SOCK_RAW: i32 = 3;
pub const SOCK_NONBLOCK: i32 = 0o4000;
pub const SO_PEERCRED: i32 = 17;
pub const MSG_CMSG_CLOEXEC: usize = 0x4000_0000;
pub const F_GETFD: usize = 1;
pub const FD_CLOEXEC: isize = 1;
pub const LOCK_SH: usize = 1;
pub const LOCK_EX: usize = 2;
pub const LOCK_NB: usize = 4;
pub const LOCK_UN: usize = 8;
pub const PR_SET_PDEATHSIG: usize = 1;
pub const PR_GET_PDEATHSIG: usize = 2;
pub const SFD_NONBLOCK: usize = 0o4000;
pub const SFD_CLOEXEC: usize = 0o2000000;
pub const IN_NONBLOCK: usize = 0o4000;
pub const IN_CLOEXEC: usize = 0o2000000;
pub const IN_CREATE: u32 = 0x100;
pub const IN_DELETE: u32 = 0x200;
pub const SIGTERM: u32 = 15;
pub const SOL_SOCKET: i32 = 1;
pub const SO_REUSEADDR: i32 = 2;
pub const SCM_RIGHTS: i32 = 1;

pub const IORING_OFF_SQ_RING: u64 = 0;
pub const IORING_OFF_SQES: u64 = 0x1000_0000;
pub const IORING_ENTER_GETEVENTS: u32 = 1;
pub const IORING_OP_NOP: u8 = 0;
pub const IORING_OP_POLL_ADD: u8 = 6;
pub const IORING_OP_CLOSE: u8 = 19;
pub const IORING_OP_READ: u8 = 22;
pub const IORING_OP_WRITE: u8 = 23;

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

impl Timespec {
    pub fn to_ns(self) -> u64 {
        (self.tv_sec.max(0) as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(self.tv_nsec.max(0) as u64)
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct ITimerSpec {
    pub it_interval: Timespec,
    pub it_value: Timespec,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct UtsName {
    pub sysname: [u8; 65],
    pub nodename: [u8; 65],
    pub release: [u8; 65],
    pub version: [u8; 65],
    pub machine: [u8; 65],
    pub domainname: [u8; 65],
}

impl Default for UtsName {
    fn default() -> Self {
        Self {
            sysname: [0; 65],
            nodename: [0; 65],
            release: [0; 65],
            version: [0; 65],
            machine: [0; 65],
            domainname: [0; 65],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct SysInfo {
    pub uptime: i64,
    pub loads: [u64; 3],
    pub totalram: u64,
    pub freeram: u64,
    pub sharedram: u64,
    pub bufferram: u64,
    pub totalswap: u64,
    pub freeswap: u64,
    pub procs: u16,
    pub pad: u16,
    pub _pad2: u32,
    pub totalhigh: u64,
    pub freehigh: u64,
    pub mem_unit: u32,
    pub _pad3: u32,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct KSigAction {
    pub sa_handler: u64,
    pub sa_flags: u64,
    pub sa_restorer: u64,
    pub sa_mask: u64,
}

#[cfg(any(target_arch = "riscv64", target_arch = "loongarch64"))]
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct KSigAction {
    pub sa_handler: u64,
    pub sa_flags: u64,
    pub sa_mask: u64,
}

#[cfg(target_arch = "x86_64")]
#[repr(C, packed)]
#[derive(Copy, Clone, Default)]
pub struct EpollEvent {
    pub events: u32,
    pub data: u64,
}

#[cfg(not(target_arch = "x86_64"))]
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct EpollEvent {
    pub events: u32,
    pub _pad: u32,
    pub data: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IoVec {
    pub iov_base: u64,
    pub iov_len: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct MsgHdr {
    pub msg_name: u64,
    pub msg_namelen: u32,
    pub _pad0: u32,
    pub msg_iov: u64,
    pub msg_iovlen: u64,
    pub msg_control: u64,
    pub msg_controllen: u64,
    pub msg_flags: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct CmsgHdr {
    pub cmsg_len: u64,
    pub cmsg_level: i32,
    pub cmsg_type: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct SockAddrIn {
    pub sin_family: u16,
    pub sin_port: u16,
    pub sin_addr: [u8; 4],
    pub sin_zero: [u8; 8],
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct SockAddrIn6 {
    pub sin6_family: u16,
    pub sin6_port: u16,
    pub sin6_flowinfo: u32,
    pub sin6_addr: [u8; 16],
    pub sin6_scope_id: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IoSqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub flags: u32,
    pub dropped: u32,
    pub array: u32,
    pub resv1: u32,
    pub user_addr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IoCqringOffsets {
    pub head: u32,
    pub tail: u32,
    pub ring_mask: u32,
    pub ring_entries: u32,
    pub overflow: u32,
    pub cqes: u32,
    pub flags: u32,
    pub resv1: u32,
    pub user_addr: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IoUringParams {
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub flags: u32,
    pub sq_thread_cpu: u32,
    pub sq_thread_idle: u32,
    pub features: u32,
    pub wq_fd: u32,
    pub resv: [u32; 3],
    pub sq_off: IoSqringOffsets,
    pub cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IoUringSqe {
    pub opcode: u8,
    pub flags: u8,
    pub ioprio: u16,
    pub fd: i32,
    pub off: u64,
    pub addr: u64,
    pub len: u32,
    pub op_flags: u32,
    pub user_data: u64,
    pub buf_index: u16,
    pub personality: u16,
    pub splice_fd_in: i32,
    pub addr3: u64,
    pub _pad2: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IoUringCqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct Statx {
    pub stx_mask: u32,
    pub stx_blksize: u32,
    pub stx_attributes: u64,
    pub stx_nlink: u32,
    pub stx_uid: u32,
    pub stx_gid: u32,
    pub stx_mode: u16,
    pub __spare0: u16,
    pub stx_ino: u64,
    pub stx_size: u64,
    pub stx_blocks: u64,
    pub stx_attributes_mask: u64,
    pub _rest: [u64; 24],
}

// =============================================================================
// Clean Syscall Wrappers
// =============================================================================

pub fn exit_group(code: i32) -> ! {
    unsafe {
        let _ = syscall1(nr::EXIT_GROUP, code as usize);
        let _ = syscall1(nr::EXIT, code as usize);
    }
    loop {}
}

pub fn write_all(fd: i32, mut data: &[u8]) -> isize {
    let mut total = 0isize;
    while !data.is_empty() {
        let r = unsafe { syscall3(nr::WRITE, fd as usize, data.as_ptr() as usize, data.len()) };
        if r <= 0 {
            return if total > 0 { total } else { r };
        }
        total += r;
        data = &data[r as usize..];
    }
    total
}

pub fn read(fd: i32, buf: &mut [u8]) -> isize {
    unsafe { syscall3(nr::READ, fd as usize, buf.as_mut_ptr() as usize, buf.len()) }
}

pub fn write(fd: i32, buf: &[u8]) -> isize {
    unsafe { syscall3(nr::WRITE, fd as usize, buf.as_ptr() as usize, buf.len()) }
}

pub fn openat(dirfd: isize, path_cstr: &[u8], flags: usize, mode: usize) -> isize {
    unsafe { syscall4(nr::OPENAT, dirfd as usize, path_cstr.as_ptr() as usize, flags, mode) }
}

pub fn close(fd: i32) -> isize {
    unsafe { syscall1(nr::CLOSE, fd as usize) }
}

pub fn unlinkat(dirfd: isize, path_cstr: &[u8], flags: usize) -> isize {
    unsafe { syscall3(nr::UNLINKAT, dirfd as usize, path_cstr.as_ptr() as usize, flags) }
}

pub fn lseek(fd: i32, off: i64, whence: i32) -> isize {
    unsafe { syscall3(nr::LSEEK, fd as usize, off as usize, whence as usize) }
}

pub fn ftruncate(fd: i32, len: i64) -> isize {
    unsafe { syscall2(nr::FTRUNCATE, fd as usize, len as usize) }
}

pub fn fsync(fd: i32) -> isize {
    unsafe { syscall1(nr::FSYNC, fd as usize) }
}

pub fn sync() {
    unsafe {
        let _ = syscall0(nr::SYNC);
    }
}

pub fn ioctl(fd: i32, cmd: usize, arg: usize) -> isize {
    unsafe { syscall3(nr::IOCTL, fd as usize, cmd, arg) }
}

pub fn fcntl(fd: i32, cmd: usize, arg: usize) -> isize {
    unsafe { syscall3(nr::FCNTL, fd as usize, cmd, arg) }
}

pub fn mmap(addr: usize, len: usize, prot: usize, flags: usize, fd: i32, off: u64) -> isize {
    unsafe { syscall6(nr::MMAP, addr, len, prot, flags, fd as usize, off as usize) }
}

pub fn munmap(addr: usize, len: usize) -> isize {
    unsafe { syscall2(nr::MUNMAP, addr, len) }
}

pub fn mprotect(addr: usize, len: usize, prot: usize) -> isize {
    unsafe { syscall3(nr::MPROTECT, addr, len, prot) }
}

pub fn madvise(addr: usize, len: usize, advice: usize) -> isize {
    unsafe { syscall3(nr::MADVISE, addr, len, advice) }
}

pub fn fork_via_clone() -> isize {
    unsafe { syscall5(nr::CLONE, SIGCHLD, 0, 0, 0, 0) }
}

pub fn wait4(pid: i32, status: &mut i32, options: usize) -> isize {
    unsafe { syscall4(nr::WAIT4, pid as usize, status as *mut i32 as usize, options, 0) }
}

pub fn getpid() -> isize {
    unsafe { syscall0(nr::GETPID) }
}

pub fn getppid() -> isize {
    unsafe { syscall0(nr::GETPPID) }
}

pub fn gettid() -> isize {
    unsafe { syscall0(nr::GETTID) }
}

pub fn getuid() -> isize {
    unsafe { syscall0(nr::GETUID) }
}

pub fn uname(buf: &mut UtsName) -> isize {
    unsafe { syscall1(nr::UNAME, buf as *mut UtsName as usize) }
}

pub fn getcwd(buf: &mut [u8]) -> isize {
    unsafe { syscall2(nr::GETCWD, buf.as_mut_ptr() as usize, buf.len()) }
}

pub fn getrandom(buf: &mut [u8]) -> isize {
    unsafe { syscall3(nr::GETRANDOM, buf.as_mut_ptr() as usize, buf.len(), 0) }
}

pub fn sysinfo(info: &mut SysInfo) -> isize {
    unsafe { syscall1(nr::SYSINFO, info as *mut SysInfo as usize) }
}

pub fn clock_gettime(clock_id: i32, ts: &mut Timespec) -> isize {
    unsafe { syscall2(nr::CLOCK_GETTIME, clock_id as usize, ts as *mut Timespec as usize) }
}

pub fn monotonic_ns() -> u64 {
    let mut ts = Timespec::default();
    let _ = clock_gettime(CLOCK_MONOTONIC, &mut ts);
    ts.to_ns()
}

pub fn sched_yield() {
    unsafe {
        let _ = syscall0(nr::SCHED_YIELD);
    }
}

pub fn futex_wait(addr: *const u32, val: u32) -> isize {
    unsafe { syscall4(nr::FUTEX, addr as usize, FUTEX_WAIT | FUTEX_PRIVATE_FLAG, val as usize, 0) }
}

/// Shared (non-private) `FUTEX_WAIT`, required for `CLONE_CHILD_CLEARTID` wakes because
/// Linux `mm_release` (and R20 `force_zombie_thread`) wakes `clear_child_tid` on the shared key.
pub fn futex_wait_shared(addr: *const u32, val: u32) -> isize {
    unsafe { syscall4(nr::FUTEX, addr as usize, FUTEX_WAIT, val as usize, 0) }
}

pub fn futex_wake(addr: *const u32, count: u32) -> isize {
    unsafe { syscall3(nr::FUTEX, addr as usize, FUTEX_WAKE | FUTEX_PRIVATE_FLAG, count as usize) }
}

pub fn pipe2(fds: &mut [i32; 2], flags: usize) -> isize {
    unsafe { syscall2(nr::PIPE2, fds.as_mut_ptr() as usize, flags) }
}

pub fn splice(fd_in: i32, off_in: *mut i64, fd_out: i32, off_out: *mut i64, len: usize) -> isize {
    unsafe {
        syscall6(
            nr::SPLICE,
            fd_in as usize,
            off_in as usize,
            fd_out as usize,
            off_out as usize,
            len,
            0,
        )
    }
}

pub fn tee(fd_in: i32, fd_out: i32, len: usize) -> isize {
    unsafe { syscall4(nr::TEE, fd_in as usize, fd_out as usize, len, 0) }
}

pub fn sendfile(out_fd: i32, in_fd: i32, off: *mut i64, count: usize) -> isize {
    unsafe { syscall4(nr::SENDFILE, out_fd as usize, in_fd as usize, off as usize, count) }
}

pub fn copy_file_range(
    fd_in: i32,
    off_in: *mut i64,
    fd_out: i32,
    off_out: *mut i64,
    len: usize,
) -> isize {
    unsafe {
        syscall6(
            nr::COPY_FILE_RANGE,
            fd_in as usize,
            off_in as usize,
            fd_out as usize,
            off_out as usize,
            len,
            0,
        )
    }
}

pub fn memfd_create(name_cstr: &[u8], flags: usize) -> isize {
    unsafe { syscall2(nr::MEMFD_CREATE, name_cstr.as_ptr() as usize, flags) }
}

pub fn eventfd2(initval: u64, flags: usize) -> isize {
    unsafe { syscall2(nr::EVENTFD2, initval as usize, flags) }
}

pub fn timerfd_create(clockid: i32, flags: usize) -> isize {
    unsafe { syscall2(nr::TIMERFD_CREATE, clockid as usize, flags) }
}

pub fn timerfd_settime(fd: i32, flags: usize, new: &ITimerSpec, old: *mut ITimerSpec) -> isize {
    unsafe {
        syscall4(
            nr::TIMERFD_SETTIME,
            fd as usize,
            flags,
            new as *const ITimerSpec as usize,
            old as usize,
        )
    }
}

pub fn timerfd_gettime(fd: i32, cur: &mut ITimerSpec) -> isize {
    unsafe { syscall2(nr::TIMERFD_GETTIME, fd as usize, cur as *mut ITimerSpec as usize) }
}

pub fn epoll_create1(flags: usize) -> isize {
    unsafe { syscall1(nr::EPOLL_CREATE1, flags) }
}

pub fn epoll_ctl(epfd: i32, op: usize, fd: i32, ev: *const EpollEvent) -> isize {
    unsafe { syscall4(nr::EPOLL_CTL, epfd as usize, op, fd as usize, ev as usize) }
}

pub fn epoll_pwait(epfd: i32, events: &mut [EpollEvent], timeout_ms: isize) -> isize {
    unsafe {
        syscall6(
            nr::EPOLL_PWAIT,
            epfd as usize,
            events.as_mut_ptr() as usize,
            events.len(),
            timeout_ms as usize,
            0,
            8,
        )
    }
}

pub fn poll_one(pfd: &mut PollFd, timeout_ms: i32) -> isize {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        syscall3(nr::POLL, pfd as *mut PollFd as usize, 1, timeout_ms as usize)
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let ts = Timespec {
            tv_sec: (timeout_ms.max(0) / 1000) as i64,
            tv_nsec: ((timeout_ms.max(0) % 1000) * 1_000_000) as i64,
        };
        let tp = if timeout_ms < 0 { 0 } else { &ts as *const Timespec as usize };
        syscall5(nr::PPOLL, pfd as *mut PollFd as usize, 1, tp, 0, 8)
    }
}

pub fn rt_sigaction(signum: u32, act: *const KSigAction, old: *mut KSigAction) -> isize {
    unsafe { syscall4(nr::RT_SIGACTION, signum as usize, act as usize, old as usize, 8) }
}

pub fn rt_sigprocmask(how: usize, set: *const u64, old: *mut u64) -> isize {
    unsafe { syscall4(nr::RT_SIGPROCMASK, how, set as usize, old as usize, 8) }
}

pub fn rt_sigpending(set: &mut u64) -> isize {
    unsafe { syscall2(nr::RT_SIGPENDING, set as *mut u64 as usize, 8) }
}

pub fn tgkill(tgid: i32, tid: i32, sig: u32) -> isize {
    unsafe { syscall3(nr::TGKILL, tgid as usize, tid as usize, sig as usize) }
}

pub fn socket(domain: i32, ty: i32, proto: i32) -> isize {
    unsafe { syscall3(nr::SOCKET, domain as usize, ty as usize, proto as usize) }
}

pub fn socketpair(domain: i32, ty: i32, proto: i32, sv: &mut [i32; 2]) -> isize {
    unsafe { syscall4(nr::SOCKETPAIR, domain as usize, ty as usize, proto as usize, sv.as_mut_ptr() as usize) }
}

pub fn bind(fd: i32, addr: *const u8, len: usize) -> isize {
    unsafe { syscall3(nr::BIND, fd as usize, addr as usize, len) }
}

pub fn listen(fd: i32, backlog: i32) -> isize {
    unsafe { syscall2(nr::LISTEN, fd as usize, backlog as usize) }
}

pub fn accept(fd: i32, addr: *mut u8, len: *mut u32) -> isize {
    unsafe { syscall3(nr::ACCEPT, fd as usize, addr as usize, len as usize) }
}

pub fn connect(fd: i32, addr: *const u8, len: usize) -> isize {
    unsafe { syscall3(nr::CONNECT, fd as usize, addr as usize, len) }
}

pub fn getsockname(fd: i32, addr: *mut u8, len: &mut u32) -> isize {
    unsafe { syscall3(nr::GETSOCKNAME, fd as usize, addr as usize, len as *mut u32 as usize) }
}

pub fn setsockopt(fd: i32, level: i32, opt: i32, val: *const u8, len: usize) -> isize {
    unsafe { syscall5(nr::SETSOCKOPT, fd as usize, level as usize, opt as usize, val as usize, len) }
}

pub fn getsockopt(fd: i32, level: i32, opt: i32, val: *mut u8, len: &mut u32) -> isize {
    unsafe {
        syscall5(
            nr::GETSOCKOPT,
            fd as usize,
            level as usize,
            opt as usize,
            val as usize,
            len as *mut u32 as usize,
        )
    }
}

pub fn flock(fd: i32, op: usize) -> isize {
    unsafe { syscall2(nr::FLOCK, fd as usize, op) }
}

pub fn prctl(opt: usize, a2: usize, a3: usize, a4: usize, a5: usize) -> isize {
    unsafe { syscall5(nr::PRCTL, opt, a2, a3, a4, a5) }
}

pub fn signalfd4(fd: i32, mask: &u64, flags: usize) -> isize {
    unsafe { syscall4(nr::SIGNALFD4, fd as usize, mask as *const u64 as usize, 8, flags) }
}

pub fn inotify_init1(flags: usize) -> isize {
    unsafe { syscall1(nr::INOTIFY_INIT1, flags) }
}

pub fn inotify_add_watch(fd: i32, path_cstr: &[u8], mask: u32) -> isize {
    unsafe { syscall3(nr::INOTIFY_ADD_WATCH, fd as usize, path_cstr.as_ptr() as usize, mask as usize) }
}

pub fn inotify_rm_watch(fd: i32, wd: i32) -> isize {
    unsafe { syscall2(nr::INOTIFY_RM_WATCH, fd as usize, wd as usize) }
}

pub fn readlinkat(dirfd: isize, path_cstr: &[u8], buf: &mut [u8]) -> isize {
    unsafe {
        syscall4(
            nr::READLINKAT,
            dirfd as usize,
            path_cstr.as_ptr() as usize,
            buf.as_mut_ptr() as usize,
            buf.len(),
        )
    }
}

pub fn capget(hdr: &mut CapUserHeader, data: *mut CapUserData) -> isize {
    unsafe { syscall2(nr::CAPGET, hdr as *mut CapUserHeader as usize, data as usize) }
}

pub fn geteuid() -> isize {
    unsafe { syscall0(nr::GETEUID) }
}

pub const MFD_CLOEXEC: usize = 0x0001;
pub const O_NOCTTY: usize = 0o400;
pub const SEEK_SET: i32 = 0;
pub const SEEK_END: i32 = 2;
pub const NETLINK_ROUTE: i32 = 0;
pub const SO_PASSCRED: i32 = 16;
pub const SCM_CREDENTIALS: i32 = 2;
pub const F_GETLK: usize = 5;
pub const F_SETLK: usize = 6;
pub const F_RDLCK: i16 = 0;
pub const F_WRLCK: i16 = 1;
pub const F_UNLCK: i16 = 2;
pub const SIOCGIFNAME: usize = 0x8910;
pub const SIOCGIFCONF: usize = 0x8912;
pub const SIOCGIFFLAGS: usize = 0x8913;
pub const SIOCGIFADDR: usize = 0x8915;
pub const SIOCGIFMTU: usize = 0x8921;
pub const SIOCGIFINDEX: usize = 0x8933;
pub const TIOCGPTN: usize = 0x8004_5430;
pub const TIOCSPTLCK: usize = 0x4004_5431;
pub const DMA_BUF_IOCTL_SYNC: usize = 0x4008_6200;
pub const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct DrmPrimeHandle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct CapUserHeader {
    pub version: u32,
    pub pid: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct CapUserData {
    pub effective: u32,
    pub permitted: u32,
    pub inheritable: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct LinuxFlock {
    pub l_type: i16,
    pub l_whence: i16,
    pub _pad0: i32,
    pub l_start: i64,
    pub l_len: i64,
    pub l_pid: i32,
    pub _pad1: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct IfReq {
    pub ifr_name: [u8; 16],
    pub ifr_ifru: [u8; 24],
}

impl Default for IfReq {
    fn default() -> Self {
        Self {
            ifr_name: [0; 16],
            ifr_ifru: [0; 24],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct IfConf {
    pub ifc_len: i32,
    pub _pad: u32,
    pub ifc_buf: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct SockAddrNl {
    pub nl_family: u16,
    pub nl_pad: u16,
    pub nl_pid: u32,
    pub nl_groups: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct UCred {
    pub pid: i32,
    pub uid: u32,
    pub gid: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SignalfdSiginfo {
    pub ssi_signo: u32,
    pub ssi_errno: i32,
    pub ssi_code: i32,
    pub ssi_pid: u32,
    pub ssi_uid: u32,
    pub ssi_fd: i32,
    pub ssi_tid: u32,
    pub ssi_band: u32,
    pub ssi_overrun: u32,
    pub ssi_trapno: u32,
    pub ssi_status: i32,
    pub ssi_int: i32,
    pub ssi_ptr: u64,
    pub ssi_utime: u64,
    pub ssi_stime: u64,
    pub ssi_addr: u64,
    pub ssi_addr_lsb: u16,
    pub _pad2: u16,
    pub ssi_syscall: i32,
    pub ssi_call_addr: u64,
    pub ssi_arch: u32,
    pub _pad: [u8; 28],
}

const _: () = assert!(size_of::<SignalfdSiginfo>() == 128);

impl Default for SignalfdSiginfo {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct InotifyEventHdr {
    pub wd: i32,
    pub mask: u32,
    pub cookie: u32,
    pub len: u32,
}

#[cfg(target_arch = "x86_64")]
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct ArchStat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_nlink: u64,
    pub st_mode: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub __pad0: u32,
    pub st_rdev: u64,
    pub st_size: i64,
    pub st_blksize: i64,
    pub st_blocks: i64,
    pub st_atime: i64,
    pub st_atime_nsec: u64,
    pub st_mtime: i64,
    pub st_mtime_nsec: u64,
    pub st_ctime: i64,
    pub st_ctime_nsec: u64,
    pub __unused: [i64; 3],
}

#[cfg(not(target_arch = "x86_64"))]
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct ArchStat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_mode: u32,
    pub st_nlink: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    pub st_rdev: u64,
    pub __pad1: u64,
    pub st_size: i64,
    pub st_blksize: i32,
    pub __pad2: i32,
    pub st_blocks: i64,
    pub st_atime: i64,
    pub st_atime_nsec: u64,
    pub st_mtime: i64,
    pub st_mtime_nsec: u64,
    pub st_ctime: i64,
    pub st_ctime_nsec: u64,
    pub __unused4: u32,
    pub __unused5: u32,
}

pub fn stat_rdev(path_cstr: &[u8]) -> Option<(u32, u32)> {
    let mut st = ArchStat::default();
    let rc = unsafe {
        syscall4(
            nr::NEWFSTATAT,
            AT_FDCWD as usize,
            path_cstr.as_ptr() as usize,
            &mut st as *mut ArchStat as usize,
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    let rdev = st.st_rdev;
    let maj = (((rdev >> 8) & 0xfff) | ((rdev >> 32) & !0xfff)) as u32;
    let min = ((rdev & 0xff) | ((rdev >> 12) & !0xff)) as u32;
    Some((maj, min))
}

pub fn sendto(fd: i32, buf: &[u8], flags: usize, addr: *const u8, len: usize) -> isize {
    unsafe {
        syscall6(
            nr::SENDTO,
            fd as usize,
            buf.as_ptr() as usize,
            buf.len(),
            flags,
            addr as usize,
            len,
        )
    }
}

pub fn recvfrom(fd: i32, buf: &mut [u8], flags: usize, addr: *mut u8, len: *mut u32) -> isize {
    unsafe {
        syscall6(
            nr::RECVFROM,
            fd as usize,
            buf.as_mut_ptr() as usize,
            buf.len(),
            flags,
            addr as usize,
            len as usize,
        )
    }
}

pub fn sendmsg(fd: i32, msg: &MsgHdr, flags: usize) -> isize {
    unsafe { syscall3(nr::SENDMSG, fd as usize, msg as *const MsgHdr as usize, flags) }
}

pub fn recvmsg(fd: i32, msg: &mut MsgHdr, flags: usize) -> isize {
    unsafe { syscall3(nr::RECVMSG, fd as usize, msg as *mut MsgHdr as usize, flags) }
}

pub fn statx(dirfd: isize, path: &[u8], flags: usize, mask: usize, out: &mut Statx) -> isize {
    unsafe {
        syscall5(
            nr::STATX,
            dirfd as usize,
            path.as_ptr() as usize,
            flags,
            mask,
            out as *mut Statx as usize,
        )
    }
}

pub fn getdents64(fd: i32, buf: &mut [u8]) -> isize {
    unsafe { syscall3(nr::GETDENTS64, fd as usize, buf.as_mut_ptr() as usize, buf.len()) }
}

pub fn io_uring_setup(entries: u32, params: &mut IoUringParams) -> isize {
    unsafe { syscall2(nr::IO_URING_SETUP, entries as usize, params as *mut IoUringParams as usize) }
}

pub fn io_uring_enter(fd: i32, to_submit: u32, min_complete: u32, flags: u32) -> isize {
    unsafe {
        syscall6(
            nr::IO_URING_ENTER,
            fd as usize,
            to_submit as usize,
            min_complete as usize,
            flags as usize,
            0,
            0,
        )
    }
}

// =============================================================================
// Zero-alloc stdout writer & macros
// =============================================================================

pub struct Stdout;

impl Write for Stdout {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let _ = write_all(1, s.as_bytes());
        Ok(())
    }
}

#[macro_export]
macro_rules! uprint {
    ($($arg:tt)*) => {{
        use core::fmt::Write as _;
        let _ = core::write!($crate::sys::Stdout, $($arg)*);
    }};
}

#[macro_export]
macro_rules! uprintln {
    () => {{
        let _ = $crate::sys::write_all(1, b"\n");
    }};
    ($($arg:tt)*) => {{
        use core::fmt::Write as _;
        let _ = core::writeln!($crate::sys::Stdout, $($arg)*);
    }};
}

pub const fn ioc(dir: usize, typ: u8, nr: usize, sz: usize) -> usize {
    (dir << 30) | (sz << 16) | ((typ as usize) << 8) | nr
}

pub const fn size_of_cmsg_aligned(payload: usize) -> usize {
    (size_of::<CmsgHdr>() + payload + 7) & !7
}
