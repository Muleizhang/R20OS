//! Portable 4-arch Linux 64-bit syscalls, ABI structs, path/env helpers, and zero-alloc stdio.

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
    pub const MMAP: usize = 9;
    pub const MUNMAP: usize = 11;
    pub const RT_SIGPROCMASK: usize = 14;
    pub const IOCTL: usize = 16;
    pub const SCHED_YIELD: usize = 24;
    pub const NANOSLEEP: usize = 35;
    pub const GETPID: usize = 39;
    pub const SOCKET: usize = 41;
    pub const CONNECT: usize = 42;
    pub const ACCEPT: usize = 43;
    pub const RECVFROM: usize = 45;
    pub const SENDMSG: usize = 46;
    pub const RECVMSG: usize = 47;
    pub const BIND: usize = 49;
    pub const LISTEN: usize = 50;
    pub const GETSOCKOPT: usize = 55;
    pub const CLONE: usize = 56;
    pub const EXECVE: usize = 59;
    pub const EXIT: usize = 60;
    pub const WAIT4: usize = 61;
    pub const FCNTL: usize = 72;
    pub const FLOCK: usize = 73;
    pub const FTRUNCATE: usize = 77;
    pub const CLOCK_GETTIME: usize = 228;
    pub const EXIT_GROUP: usize = 231;
    pub const EPOLL_CTL: usize = 233;
    pub const INOTIFY_ADD_WATCH: usize = 254;
    pub const INOTIFY_RM_WATCH: usize = 255;
    pub const OPENAT: usize = 257;
    pub const MKDIRAT: usize = 258;
    pub const UNLINKAT: usize = 263;
    pub const EPOLL_PWAIT: usize = 281;
    pub const ACCEPT4: usize = 288;
    pub const SIGNALFD4: usize = 289;
    pub const EPOLL_CREATE1: usize = 291;
    pub const INOTIFY_INIT1: usize = 294;
    pub const MEMFD_CREATE: usize = 319;
}

#[cfg(not(target_arch = "x86_64"))]
pub mod nr {
    pub const EPOLL_CREATE1: usize = 20;
    pub const EPOLL_CTL: usize = 21;
    pub const EPOLL_PWAIT: usize = 22;
    pub const FCNTL: usize = 25;
    pub const INOTIFY_INIT1: usize = 26;
    pub const INOTIFY_ADD_WATCH: usize = 27;
    pub const INOTIFY_RM_WATCH: usize = 28;
    pub const IOCTL: usize = 29;
    pub const FLOCK: usize = 32;
    pub const MKDIRAT: usize = 34;
    pub const UNLINKAT: usize = 35;
    pub const FTRUNCATE: usize = 46;
    pub const OPENAT: usize = 56;
    pub const CLOSE: usize = 57;
    pub const READ: usize = 63;
    pub const WRITE: usize = 64;
    pub const SIGNALFD4: usize = 74;
    pub const EXIT: usize = 93;
    pub const EXIT_GROUP: usize = 94;
    pub const NANOSLEEP: usize = 101;
    pub const CLOCK_GETTIME: usize = 113;
    pub const SCHED_YIELD: usize = 124;
    pub const RT_SIGPROCMASK: usize = 135;
    pub const GETPID: usize = 172;
    pub const SOCKET: usize = 198;
    pub const BIND: usize = 200;
    pub const LISTEN: usize = 201;
    pub const ACCEPT: usize = 202;
    pub const CONNECT: usize = 203;
    pub const RECVFROM: usize = 207;
    pub const GETSOCKOPT: usize = 209;
    pub const SENDMSG: usize = 211;
    pub const RECVMSG: usize = 212;
    pub const MUNMAP: usize = 215;
    pub const CLONE: usize = 220;
    pub const EXECVE: usize = 221;
    pub const MMAP: usize = 222;
    pub const ACCEPT4: usize = 242;
    pub const WAIT4: usize = 260;
    pub const MEMFD_CREATE: usize = 279;
}

// =============================================================================
// Errno & POSIX / Linux Constants
// =============================================================================

pub const EINTR: isize = 4;
pub const EAGAIN: isize = 11;
pub const EBUSY: isize = 16;
pub const EEXIST: isize = 17;
pub const ENOENT: isize = 2;

pub const AT_FDCWD: isize = -100;
pub const O_RDONLY: usize = 0;
pub const O_WRONLY: usize = 1;
pub const O_RDWR: usize = 2;
pub const O_CREAT: usize = 0o100;
pub const O_TRUNC: usize = 0o1000;
pub const O_NONBLOCK: usize = 0o4000;
pub const O_CLOEXEC: usize = 0o2000000;

pub const F_GETFD: usize = 1;
pub const F_GETFL: usize = 3;
pub const F_SETFL: usize = 4;
pub const FD_CLOEXEC: isize = 1;

pub const LOCK_SH: usize = 1;
pub const LOCK_EX: usize = 2;
pub const LOCK_NB: usize = 4;
pub const LOCK_UN: usize = 8;

pub const PROT_READ: usize = 1;
pub const PROT_WRITE: usize = 2;
pub const MAP_SHARED: usize = 0x01;
pub const MAP_PRIVATE: usize = 0x02;
pub const MAP_ANONYMOUS: usize = 0x20;

pub const CLOCK_MONOTONIC: i32 = 1;

pub const SIGINT: u32 = 2;
pub const SIGTERM: u32 = 15;
pub const SIGCHLD: u32 = 17;
pub const SIG_BLOCK: usize = 0;
pub const SIG_UNBLOCK: usize = 1;
pub const SIG_SETMASK: usize = 2;

pub const SFD_NONBLOCK: usize = O_NONBLOCK;
pub const SFD_CLOEXEC: usize = O_CLOEXEC;

pub const IN_NONBLOCK: usize = O_NONBLOCK;
pub const IN_CLOEXEC: usize = O_CLOEXEC;
pub const IN_MOVED_TO: u32 = 0x0000_0080;
pub const IN_CREATE: u32 = 0x0000_0100;
pub const IN_DELETE: u32 = 0x0000_0200;

pub const EPOLL_CLOEXEC: usize = O_CLOEXEC;
pub const EPOLL_CTL_ADD: usize = 1;
pub const EPOLL_CTL_DEL: usize = 2;
pub const EPOLL_CTL_MOD: usize = 3;
pub const EPOLLIN: u32 = 0x0001;
pub const EPOLLERR: u32 = 0x0008;
pub const EPOLLHUP: u32 = 0x0010;

pub const MFD_CLOEXEC: usize = 1;
pub const MFD_ALLOW_SEALING: usize = 2;

pub const AF_UNIX: u16 = 1;
pub const AF_NETLINK: u16 = 16;
pub const NETLINK_KOBJECT_UEVENT: i32 = 15;

pub const SOCK_STREAM: i32 = 1;
pub const SOCK_DGRAM: i32 = 2;
pub const SOCK_RAW: i32 = 3;
pub const SOCK_NONBLOCK: i32 = 0o4000;
pub const SOCK_CLOEXEC: i32 = 0o2000000;

pub const SOL_SOCKET: i32 = 1;
pub const SO_PEERCRED: i32 = 17;
pub const SCM_RIGHTS: i32 = 1;
pub const MSG_DONTWAIT: usize = 0x40;
pub const MSG_NOSIGNAL: usize = 0x4000;
pub const MSG_CMSG_CLOEXEC: usize = 0x4000_0000;

// =============================================================================
// ABI Structs
// =============================================================================

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

impl Timespec {
    pub fn to_ms(self) -> u32 {
        let secs = self.tv_sec.max(0) as u64;
        let nsecs = self.tv_nsec.max(0) as u64;
        secs.wrapping_mul(1000).wrapping_add(nsecs / 1_000_000) as u32
    }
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
#[derive(Copy, Clone)]
pub struct SockAddrUn {
    pub sun_family: u16,
    pub sun_path: [u8; 108],
}

impl Default for SockAddrUn {
    fn default() -> Self {
        Self {
            sun_family: AF_UNIX,
            sun_path: [0u8; 108],
        }
    }
}

impl SockAddrUn {
    /// Construct a `sockaddr_un` from a NUL-terminated or plain path slice, returning `(addr, len)`.
    pub fn from_path(path: &[u8]) -> Option<(Self, usize)> {
        let clean_len = path.iter().position(|&b| b == 0).unwrap_or(path.len());
        if clean_len == 0 || clean_len >= 108 {
            return None;
        }
        let mut sa = Self::default();
        sa.sun_path[..clean_len].copy_from_slice(&path[..clean_len]);
        sa.sun_path[clean_len] = 0;
        Some((sa, 2 + clean_len + 1))
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct SockAddrNl {
    pub nl_family: u16,
    pub nl_pad: u16,
    pub nl_pid: u32,
    pub nl_groups: u32,
}
const _: () = assert!(size_of::<SockAddrNl>() == 12);

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct UCred {
    pub pid: i32,
    pub uid: u32,
    pub gid: u32,
}
const _: () = assert!(size_of::<UCred>() == 12);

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
const _: () = assert!(size_of::<CmsgHdr>() == 16);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SignalfdSiginfo {
    pub ssi_signo: u32,
    pub ssi_errno: i32,
    pub ssi_code: i32,
    pub ssi_pid: u32,
    pub ssi_uid: u32,
    pub _rest: [u8; 108],
}
const _: () = assert!(size_of::<SignalfdSiginfo>() == 128);

impl Default for SignalfdSiginfo {
    fn default() -> Self {
        Self {
            ssi_signo: 0,
            ssi_errno: 0,
            ssi_code: 0,
            ssi_pid: 0,
            ssi_uid: 0,
            _rest: [0u8; 108],
        }
    }
}

pub const fn cmsg_align(len: usize) -> usize {
    (len + 7) & !7
}

pub const fn cmsg_space(payload: usize) -> usize {
    cmsg_align(size_of::<CmsgHdr>()) + cmsg_align(payload)
}

// =============================================================================
// Syscall Wrappers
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
        if r == -EINTR {
            continue;
        }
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

pub fn openat(dirfd: isize, path_cstr: &[u8], flags: usize, mode: usize) -> isize {
    unsafe { syscall4(nr::OPENAT, dirfd as usize, path_cstr.as_ptr() as usize, flags, mode) }
}

pub fn close(fd: i32) -> isize {
    unsafe { syscall1(nr::CLOSE, fd as usize) }
}

pub fn mkdirat(dirfd: isize, path_cstr: &[u8], mode: usize) -> isize {
    unsafe { syscall3(nr::MKDIRAT, dirfd as usize, path_cstr.as_ptr() as usize, mode) }
}

pub fn unlinkat(dirfd: isize, path_cstr: &[u8], flags: usize) -> isize {
    unsafe { syscall3(nr::UNLINKAT, dirfd as usize, path_cstr.as_ptr() as usize, flags) }
}

pub fn ftruncate(fd: i32, len: i64) -> isize {
    unsafe { syscall2(nr::FTRUNCATE, fd as usize, len as usize) }
}

pub fn ioctl(fd: i32, cmd: usize, arg: usize) -> isize {
    unsafe { syscall3(nr::IOCTL, fd as usize, cmd, arg) }
}

pub fn fcntl(fd: i32, cmd: usize, arg: usize) -> isize {
    unsafe { syscall3(nr::FCNTL, fd as usize, cmd, arg) }
}

pub fn flock(fd: i32, op: usize) -> isize {
    unsafe { syscall2(nr::FLOCK, fd as usize, op) }
}

pub fn mmap(addr: usize, len: usize, prot: usize, flags: usize, fd: i32, off: u64) -> isize {
    unsafe { syscall6(nr::MMAP, addr, len, prot, flags, fd as usize, off as usize) }
}

pub fn munmap(addr: usize, len: usize) -> isize {
    unsafe { syscall2(nr::MUNMAP, addr, len) }
}

pub fn getpid() -> isize {
    unsafe { syscall0(nr::GETPID) }
}

pub fn fork_via_clone() -> isize {
    unsafe { syscall5(nr::CLONE, SIGCHLD as usize, 0, 0, 0, 0) }
}

pub fn execve(path_cstr: *const u8, argv: *const *const u8, envp: *const *const u8) -> isize {
    unsafe { syscall3(nr::EXECVE, path_cstr as usize, argv as usize, envp as usize) }
}

pub fn wait4(pid: i32, status: &mut i32, options: usize) -> isize {
    unsafe { syscall4(nr::WAIT4, pid as usize, status as *mut i32 as usize, options, 0) }
}

pub fn sched_yield() {
    unsafe {
        let _ = syscall0(nr::SCHED_YIELD);
    }
}

pub fn sleep_ms(ms: u64) {
    let req = Timespec {
        tv_sec: (ms / 1000) as i64,
        tv_nsec: ((ms % 1000) * 1_000_000) as i64,
    };
    unsafe {
        let _ = syscall2(nr::NANOSLEEP, &req as *const Timespec as usize, 0);
    }
}

pub fn monotonic_ms() -> u32 {
    let mut ts = Timespec::default();
    unsafe {
        let _ = syscall2(
            nr::CLOCK_GETTIME,
            CLOCK_MONOTONIC as usize,
            &mut ts as *mut Timespec as usize,
        );
    }
    ts.to_ms()
}

pub fn rt_sigprocmask(how: usize, set: *const u64, old: *mut u64) -> isize {
    unsafe { syscall4(nr::RT_SIGPROCMASK, how, set as usize, old as usize, 8) }
}

pub fn signalfd4(fd: i32, mask: &u64, flags: usize) -> isize {
    unsafe {
        syscall4(
            nr::SIGNALFD4,
            fd as usize,
            mask as *const u64 as usize,
            8,
            flags,
        )
    }
}

pub fn inotify_init1(flags: usize) -> isize {
    unsafe { syscall1(nr::INOTIFY_INIT1, flags) }
}

pub fn inotify_add_watch(fd: i32, path_cstr: &[u8], mask: u32) -> isize {
    unsafe {
        syscall3(
            nr::INOTIFY_ADD_WATCH,
            fd as usize,
            path_cstr.as_ptr() as usize,
            mask as usize,
        )
    }
}

pub fn inotify_rm_watch(fd: i32, wd: i32) -> isize {
    unsafe { syscall2(nr::INOTIFY_RM_WATCH, fd as usize, wd as usize) }
}

pub fn memfd_create(name_cstr: &[u8], flags: usize) -> isize {
    unsafe { syscall2(nr::MEMFD_CREATE, name_cstr.as_ptr() as usize, flags) }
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

pub fn socket(domain: u16, ty: i32, proto: i32) -> isize {
    unsafe { syscall3(nr::SOCKET, domain as usize, ty as usize, proto as usize) }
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

// =============================================================================
// Stack-based C-string, envp, and path helpers
// =============================================================================

/// Fixed-capacity NUL-terminated path buffer (zero heap allocation).
pub struct PathBuf {
    buf: [u8; 128],
    len: usize,
}

impl PathBuf {
    pub const fn new() -> Self {
        Self {
            buf: [0u8; 128],
            len: 0,
        }
    }

    pub fn push_bytes(&mut self, s: &[u8]) -> bool {
        if self.len + s.len() + 1 > self.buf.len() {
            return false;
        }
        self.buf[self.len..self.len + s.len()].copy_from_slice(s);
        self.len += s.len();
        self.buf[self.len] = 0;
        true
    }

    pub fn join(dir: &[u8], file: &[u8]) -> Option<Self> {
        let mut p = Self::new();
        let d = strip_trailing_slashes(dir);
        if d.is_empty() {
            if !p.push_bytes(b"/") {
                return None;
            }
        } else {
            if !p.push_bytes(d) {
                return None;
            }
            if !p.push_bytes(b"/") {
                return None;
            }
        }
        if !p.push_bytes(file) {
            return None;
        }
        Some(p)
    }

    pub fn from_bytes(s: &[u8]) -> Option<Self> {
        let mut p = Self::new();
        if !p.push_bytes(s) {
            return None;
        }
        Some(p)
    }

    pub fn as_cstr(&self) -> &[u8] {
        &self.buf[..self.len + 1]
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn strip_trailing_slashes(mut s: &[u8]) -> &[u8] {
    while s.len() > 1 && s[s.len() - 1] == b'/' {
        s = &s[..s.len() - 1];
    }
    s
}

pub unsafe fn cstr_len(ptr: *const u8, max: usize) -> usize {
    if ptr.is_null() {
        return 0;
    }
    let mut i = 0;
    while i < max && *ptr.add(i) != 0 {
        i += 1;
    }
    i
}

pub unsafe fn cstr_bytes<'a>(ptr: *const u8, max: usize) -> &'a [u8] {
    let n = cstr_len(ptr, max);
    core::slice::from_raw_parts(ptr, n)
}

pub unsafe fn cstr_eq(ptr: *const u8, s: &[u8]) -> bool {
    if ptr.is_null() {
        return false;
    }
    for (i, &b) in s.iter().enumerate() {
        if *ptr.add(i) != b {
            return false;
        }
    }
    *ptr.add(s.len()) == 0
}

/// Return `(argc, argv, envp)` from initial Linux ELF64 stack pointer.
pub unsafe fn parse_stack(initial_sp: *const u64) -> (usize, *const *const u8, *const *const u8) {
    let argc = (*initial_sp as usize).min(64);
    let argv = initial_sp.add(1) as *const *const u8;
    let envp = initial_sp.add(1 + argc + 1) as *const *const u8;
    (argc, argv, envp)
}

/// Lookup an environment variable value (e.g. `key_eq = b"XDG_RUNTIME_DIR="`) from `envp`.
pub unsafe fn getenv<'a>(envp: *const *const u8, key_eq: &[u8]) -> Option<&'a [u8]> {
    for i in 0..256 {
        let entry = *envp.add(i);
        if entry.is_null() {
            break;
        }
        let s = cstr_bytes(entry, 512);
        if s.len() > key_eq.len() && &s[..key_eq.len()] == key_eq {
            return Some(&s[key_eq.len()..]);
        }
    }
    None
}

/// Check if `haystack` contains `needle`.
pub fn bytes_contains(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    for i in 0..=(haystack.len() - needle.len()) {
        if &haystack[i..i + needle.len()] == needle {
            return true;
        }
    }
    false
}

/// Set `O_NONBLOCK` on an open file descriptor.
pub fn set_nonblock(fd: i32) {
    let fl = fcntl(fd, F_GETFL, 0);
    if fl >= 0 {
        let _ = fcntl(fd, F_SETFL, (fl as usize) | O_NONBLOCK);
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
