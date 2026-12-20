//! Socket and networking syscalls: `socket`, `socketpair`, `bind`, `listen`, `accept`/`accept4`,
//! `connect`, `getsockname`, `getpeername`, `sendto`, `recvfrom`, `sendmsg`/`recvmsg`
//! (with full `CMSG` / `SCM_RIGHTS` FD array translation), `sendmmsg`/`recvmmsg`,
//! `shutdown`, `setsockopt`, and `getsockopt`.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{
    Ipv4Addr, Ipv6Addr, ScmAncillary, ScmRights, SockDomain, SockType, SocketAddr, SocketOps,
    SOCK_CLOEXEC, SOCK_NONBLOCK,
};
use r20_core::sched_iface::sig;
use r20_core::services::KernelServices;
use r20_core::time::Timespec;
use r20_core::vfs_iface::FileOps;

use crate::process::{
    current_pid, current_process, drive_io_poll_once, monotonic_now_ns, normalize_path,
    SocketFdAdapter,
};
use crate::types::{
    cmsg_align, pod_as_bytes, pod_from_bytes, CmsgHdr, IoVec, MMsgHdr, MsgHdr, SockAddrIn,
    SockAddrIn6, SockAddrNl, SockAddrUn, UCred, AF_INET, AF_INET6, AF_NETLINK, AF_UNIX, AF_UNSPEC,
    MSG_CMSG_CLOEXEC, MSG_CTRUNC, MSG_DONTWAIT, MSG_NOSIGNAL, MSG_TRUNC, SCM_CREDENTIALS,
    SCM_MAX_FD, SCM_RIGHTS, SOL_SOCKET, SO_PEERCRED,
};
use crate::usercopy::{
    copy_from_user, copy_to_user, read_user_val, validate_user_range, write_user_val,
    MAX_USER_RW_LEN, UIO_MAXIOV,
};

fn get_socket_file(fd: i32) -> SysResult<Arc<dyn FileOps>> {
    let file = current_process().fd_table.lock().get_file(fd)?;
    if file.as_socket().is_some() || SocketFdAdapter::extract(&file).is_some() {
        Ok(file)
    } else {
        Err(Errno::ENOTSOCK)
    }
}

fn with_socket<T, F: FnOnce(&dyn SocketOps) -> SysResult<T>>(fd: i32, f: F) -> SysResult<T> {
    let file = get_socket_file(fd)?;
    if let Some(sock) = file.as_socket() {
        return f(sock);
    }
    if let Some(sock) = SocketFdAdapter::extract(&file) {
        return f(sock.as_ref());
    }
    Err(Errno::ENOTSOCK)
}

const STACK_NET_BUF: usize = 4096;
const STACK_MSG_BUF: usize = 1024;
const STACK_CMSG_BUF: usize = 256;

/// Deliver `SIGPIPE` to the calling thread on `Err(Errno::EPIPE)` unless `MSG_NOSIGNAL` is set.
#[inline]
pub(crate) fn maybe_deliver_sigpipe(res: SysResult<usize>, flags: u32) -> SysResult<usize> {
    if matches!(res, Err(Errno::EPIPE)) && (flags & MSG_NOSIGNAL) == 0 {
        if let Some(sched) = KernelServices::sched() {
            let _ = sched.send_signal_tid(sched.current_tid(), sig::SIGPIPE);
        }
    }
    res
}

/// Normalize relative filesystem `AF_UNIX` paths against `current_process().cwd`.
/// Abstract namespace sockets (leading `\0`) and unnamed (`""`) sockets are left untouched.
fn normalize_sockaddr(addr: SocketAddr) -> SocketAddr {
    match addr {
        SocketAddr::Unix(ref p)
            if !p.is_empty() && !p.starts_with('\0') && !p.starts_with('/') =>
        {
            let cwd = current_process().cwd.lock().clone();
            SocketAddr::Unix(normalize_path(&cwd, p))
        }
        other => other,
    }
}

fn link_local_scope_id(ip: &Ipv6Addr) -> u32 {
    let o = ip.octets();
    if o[0] == 0xfe && (o[1] & 0xc0) == 0x80 {
        if let Some(net) = KernelServices::net() {
            for iface in net.list_interfaces() {
                if iface.ipv6_ll == Some(*ip) {
                    return iface.index;
                }
            }
            for iface in net.list_interfaces() {
                if iface.name_str() != "lo" && iface.index > 0 {
                    return iface.index;
                }
            }
        }
        2
    } else {
        0
    }
}

fn encode_sockaddr(addr: &SocketAddr, buf: &mut [u8; 128]) -> usize {
    match addr {
        SocketAddr::V4(ip, port) => {
            let sa = SockAddrIn {
                sin_family: AF_INET,
                sin_port: port.to_be(),
                sin_addr: ip.octets(),
                sin_zero: [0; 8],
            };
            let b = pod_as_bytes(&sa);
            buf[..b.len()].copy_from_slice(b);
            b.len()
        }
        SocketAddr::V6(ip, port) => {
            let sa = SockAddrIn6 {
                sin6_family: AF_INET6,
                sin6_port: port.to_be(),
                sin6_flowinfo: 0,
                sin6_addr: ip.octets(),
                sin6_scope_id: link_local_scope_id(ip),
            };
            let b = pod_as_bytes(&sa);
            buf[..b.len()].copy_from_slice(b);
            b.len()
        }
        SocketAddr::Unix(path) => {
            let mut sa = SockAddrUn::default();
            sa.sun_family = AF_UNIX;
            let bytes = path.as_bytes();
            let is_abstract = bytes.first() == Some(&0);
            let max_n = if is_abstract { 108 } else { 107 };
            let n = bytes.len().min(max_n);
            sa.sun_path[..n].copy_from_slice(&bytes[..n]);
            let wire_len = if bytes.is_empty() {
                2
            } else if is_abstract {
                // Linux abstract AF_UNIX addresses have NO trailing NUL byte.
                2 + n
            } else {
                2 + n + 1
            }
            .min(size_of::<SockAddrUn>());
            let b = &pod_as_bytes(&sa)[..wire_len];
            buf[..wire_len].copy_from_slice(b);
            wire_len
        }
        SocketAddr::Netlink { pid, groups } => {
            let nl = SockAddrNl {
                nl_family: AF_NETLINK,
                nl_pad: 0,
                nl_pid: *pid,
                nl_groups: *groups,
            };
            let b = pod_as_bytes(&nl);
            buf[..b.len()].copy_from_slice(b);
            b.len()
        }
        SocketAddr::Unspecified => {
            let b = AF_UNSPEC.to_ne_bytes();
            buf[..2].copy_from_slice(&b);
            2
        }
    }
}

/// Decode a userspace `struct sockaddr` (`AF_INET`, `AF_INET6`, or `AF_UNIX`) into [`SocketAddr`].
pub fn read_sockaddr(addr_ptr: usize, addrlen: u32) -> SysResult<SocketAddr> {
    if addr_ptr == 0 || addrlen < 2 {
        return Err(Errno::EINVAL);
    }
    let len = (addrlen as usize).min(128);
    let mut stack_raw = [0u8; 128];
    let raw = &mut stack_raw[..len];
    copy_from_user(raw, VirtAddr::new(addr_ptr as u64))?;
    let family = u16::from_ne_bytes([raw[0], raw[1]]);
    match family {
        AF_UNSPEC => Ok(SocketAddr::Unspecified),
        AF_INET => {
            if len < size_of::<SockAddrIn>() {
                return Err(Errno::EINVAL);
            }
            let sa = pod_from_bytes::<SockAddrIn>(&raw).ok_or(Errno::EINVAL)?;
            let port = u16::from_be(sa.sin_port);
            Ok(SocketAddr::V4(Ipv4Addr(sa.sin_addr), port))
        }
        AF_INET6 => {
            if len < size_of::<SockAddrIn6>() {
                return Err(Errno::EINVAL);
            }
            let sa = pod_from_bytes::<SockAddrIn6>(&raw).ok_or(Errno::EINVAL)?;
            let port = u16::from_be(sa.sin6_port);
            Ok(SocketAddr::V6(Ipv6Addr(sa.sin6_addr), port))
        }
        AF_UNIX => {
            let path_bytes = &raw[2..];
            if path_bytes.is_empty() {
                return Ok(SocketAddr::Unix(String::new()));
            }
            if path_bytes[0] == 0 {
                // Abstract namespace socket: preserve leading NUL byte as '@' prefix or raw NUL.
                let end = path_bytes[1..]
                    .iter()
                    .rposition(|&b| b != 0)
                    .map(|p| p + 2)
                    .unwrap_or(1);
                let mut s = String::with_capacity(end);
                s.push('\0');
                for &b in &path_bytes[1..end] {
                    s.push(b as char);
                }
                Ok(SocketAddr::Unix(s))
            } else {
                let end = path_bytes
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(path_bytes.len());
                let s = core::str::from_utf8(&path_bytes[..end]).map_err(|_| Errno::EINVAL)?;
                Ok(SocketAddr::Unix(String::from(s)))
            }
        }
        AF_NETLINK => {
            if len < size_of::<SockAddrNl>() {
                return Err(Errno::EINVAL);
            }
            let nl = pod_from_bytes::<SockAddrNl>(raw).ok_or(Errno::EINVAL)?;
            Ok(SocketAddr::Netlink {
                pid: nl.nl_pid,
                groups: nl.nl_groups,
            })
        }
        _ => Err(Errno::EAFNOSUPPORT),
    }
}

/// Encode [`SocketAddr`] into userspace `struct sockaddr` and update `*addrlen_ptr`.
pub fn write_sockaddr(addr_ptr: usize, addrlen_ptr: usize, addr: &SocketAddr) -> SysResult<()> {
    if addr_ptr == 0 || addrlen_ptr == 0 {
        return Ok(());
    }
    let user_cap: u32 = read_user_val(VirtAddr::new(addrlen_ptr as u64))?;
    let mut enc = [0u8; 128];
    let enc_len = encode_sockaddr(addr, &mut enc);
    let actual_len = enc_len as u32;
    let to_copy = (user_cap as usize).min(enc_len);
    if to_copy > 0 {
        copy_to_user(VirtAddr::new(addr_ptr as u64), &enc[..to_copy])?;
    }
    write_user_val(VirtAddr::new(addrlen_ptr as u64), &actual_len)?;
    Ok(())
}

// =============================================================================
// Core Socket Syscalls
// =============================================================================

pub fn sys_socket(domain: i32, raw_type: i32, protocol: i32) -> SysResult<usize> {
    let dom = SockDomain::from_i32(domain).ok_or(Errno::EAFNOSUPPORT)?;
    let stype = SockType::from_i32(raw_type).ok_or(Errno::ESOCKTNOSUPPORT)?;
    let flags = (raw_type as u32) & (SOCK_NONBLOCK | SOCK_CLOEXEC);
    let cloexec = (flags & SOCK_CLOEXEC) != 0;

    let net = KernelServices::net().ok_or(Errno::ENOSYS)?;
    let sock = net.socket(dom, stype, protocol, flags)?;
    let file: Arc<dyn FileOps> = SocketFdAdapter::new(sock);
    let fd = current_process().fd_table.lock().alloc(file, cloexec, None)?;
    Ok(fd as usize)
}

pub fn sys_socketpair(
    domain: i32,
    raw_type: i32,
    protocol: i32,
    sv_ptr: usize,
) -> SysResult<usize> {
    let dom = SockDomain::from_i32(domain).ok_or(Errno::EAFNOSUPPORT)?;
    let stype = SockType::from_i32(raw_type).ok_or(Errno::ESOCKTNOSUPPORT)?;
    let flags = (raw_type as u32) & (SOCK_NONBLOCK | SOCK_CLOEXEC);
    let cloexec = (flags & SOCK_CLOEXEC) != 0;

    let net = KernelServices::net().ok_or(Errno::ENOSYS)?;
    let (s0, s1) = net.socketpair(dom, stype, protocol, flags)?;
    let f0: Arc<dyn FileOps> = SocketFdAdapter::new(s0);
    let f1: Arc<dyn FileOps> = SocketFdAdapter::new(s1);

    let proc = current_process();
    let (fd0, fd1) = {
        let mut tbl = proc.fd_table.lock();
        let fd0 = tbl.alloc(f0, cloexec, None)?;
        let fd1 = match tbl.alloc(f1, cloexec, None) {
            Ok(fd) => fd,
            Err(e) => {
                let _ = tbl.remove(fd0);
                return Err(e);
            }
        };
        (fd0, fd1)
    };

    if let Err(e) = write_user_val(VirtAddr::new(sv_ptr as u64), &[fd0, fd1]) {
        let mut tbl = proc.fd_table.lock();
        let _ = tbl.remove(fd0);
        let _ = tbl.remove(fd1);
        return Err(e);
    }
    Ok(0)
}

pub fn sys_bind(fd: i32, addr_ptr: usize, addrlen: u32) -> SysResult<usize> {
    let addr = normalize_sockaddr(read_sockaddr(addr_ptr, addrlen)?);
    with_socket(fd, |s| s.bind(&addr))?;
    Ok(0)
}

pub fn sys_listen(fd: i32, backlog: i32) -> SysResult<usize> {
    with_socket(fd, |s| s.listen(backlog))?;
    Ok(0)
}

pub fn sys_accept4(
    fd: i32,
    addr_ptr: usize,
    addrlen_ptr: usize,
    flags: u32,
) -> SysResult<usize> {
    if (flags & !(SOCK_NONBLOCK | SOCK_CLOEXEC)) != 0 {
        return Err(Errno::EINVAL);
    }
    let cloexec = (flags & SOCK_CLOEXEC) != 0;
    let (new_sock, peer) = with_socket(fd, |s| s.accept(flags))?;
    let file: Arc<dyn FileOps> = SocketFdAdapter::new(new_sock);
    let new_fd = current_process().fd_table.lock().alloc(file, cloexec, None)?;
    if addr_ptr != 0 && addrlen_ptr != 0 {
        if let Err(e) = write_sockaddr(addr_ptr, addrlen_ptr, &peer) {
            let _ = current_process().fd_table.lock().remove(new_fd);
            return Err(e);
        }
    }
    Ok(new_fd as usize)
}

pub fn sys_connect(fd: i32, addr_ptr: usize, addrlen: u32) -> SysResult<usize> {
    let addr = normalize_sockaddr(read_sockaddr(addr_ptr, addrlen)?);
    with_socket(fd, |s| s.connect(&addr))?;
    Ok(0)
}

pub fn sys_getsockname(fd: i32, addr_ptr: usize, addrlen_ptr: usize) -> SysResult<usize> {
    let addr = with_socket(fd, |s| s.getsockname())?;
    write_sockaddr(addr_ptr, addrlen_ptr, &addr)?;
    Ok(0)
}

pub fn sys_getpeername(fd: i32, addr_ptr: usize, addrlen_ptr: usize) -> SysResult<usize> {
    let addr = with_socket(fd, |s| s.getpeername())?;
    write_sockaddr(addr_ptr, addrlen_ptr, &addr)?;
    Ok(0)
}

pub fn sys_sendto(
    fd: i32,
    buf_ptr: usize,
    len: usize,
    flags: u32,
    dest_ptr: usize,
    addrlen: u32,
) -> SysResult<usize> {
    let clamped = len.min(MAX_USER_RW_LEN);
    let dest = if dest_ptr != 0 && addrlen > 0 {
        Some(normalize_sockaddr(read_sockaddr(dest_ptr, addrlen)?))
    } else {
        None
    };
    let res = if clamped <= STACK_NET_BUF {
        let mut stack_buf = [0u8; STACK_NET_BUF];
        if clamped > 0 {
            copy_from_user(&mut stack_buf[..clamped], VirtAddr::new(buf_ptr as u64))?;
        }
        with_socket(fd, |s| s.sendto(&stack_buf[..clamped], flags, dest.as_ref()))
    } else {
        let mut kbuf = vec![0u8; clamped];
        copy_from_user(&mut kbuf, VirtAddr::new(buf_ptr as u64))?;
        with_socket(fd, |s| s.sendto(&kbuf, flags, dest.as_ref()))
    };
    maybe_deliver_sigpipe(res, flags)
}

pub fn sys_recvfrom(
    fd: i32,
    buf_ptr: usize,
    len: usize,
    flags: u32,
    src_ptr: usize,
    addrlen_ptr: usize,
) -> SysResult<usize> {
    let clamped = len.min(MAX_USER_RW_LEN);
    let va = VirtAddr::new(buf_ptr as u64);
    if clamped > 0 {
        validate_user_range(va, clamped)?;
    }
    if clamped <= STACK_NET_BUF {
        let mut stack_buf = [0u8; STACK_NET_BUF];
        let (n, peer) = with_socket(fd, |s| s.recvfrom(&mut stack_buf[..clamped], flags))?;
        let copy_n = n.min(clamped);
        if copy_n > 0 {
            copy_to_user(va, &stack_buf[..copy_n])?;
        }
        if src_ptr != 0 && addrlen_ptr != 0 {
            write_sockaddr(src_ptr, addrlen_ptr, &peer)?;
        }
        return Ok(if (flags & MSG_TRUNC) != 0 { n } else { copy_n });
    }
    let mut kbuf = vec![0u8; clamped];
    let (n, peer) = with_socket(fd, |s| s.recvfrom(&mut kbuf, flags))?;
    let copy_n = n.min(clamped);
    if copy_n > 0 {
        copy_to_user(va, &kbuf[..copy_n])?;
    }
    if src_ptr != 0 && addrlen_ptr != 0 {
        write_sockaddr(src_ptr, addrlen_ptr, &peer)?;
    }
    Ok(if (flags & MSG_TRUNC) != 0 { n } else { copy_n })
}

// =============================================================================
// sendmsg / recvmsg with full CMSG / SCM_RIGHTS + SCM_CREDENTIALS translation
// =============================================================================

/// Parse Linux `msg_control` ancillary buffer, extracting both `SCM_RIGHTS` FDs and
/// `SCM_CREDENTIALS` (`struct ucred`).
fn parse_cmsg_ancillary(ctrl_ptr: usize, ctrl_len: usize) -> SysResult<ScmAncillary> {
    let mut ancillary = ScmAncillary::new();
    if ctrl_ptr == 0 || ctrl_len == 0 {
        return Ok(ancillary);
    }
    if ctrl_len > 65536 {
        return Err(Errno::EINVAL);
    }
    let mut stack_buf = [0u8; STACK_CMSG_BUF];
    let mut heap_buf: Vec<u8> = if ctrl_len > STACK_CMSG_BUF {
        vec![0u8; ctrl_len]
    } else {
        Vec::new()
    };
    let buf: &mut [u8] = if heap_buf.is_empty() {
        &mut stack_buf[..ctrl_len]
    } else {
        &mut heap_buf[..]
    };
    copy_from_user(buf, VirtAddr::new(ctrl_ptr as u64))?;

    let proc = current_process();
    let mut off = 0usize;
    let hdr_sz = size_of::<CmsgHdr>();

    while off + hdr_sz <= buf.len() {
        let hdr = pod_from_bytes::<CmsgHdr>(&buf[off..]).ok_or(Errno::EINVAL)?;
        let cmsg_len = hdr.cmsg_len as usize;
        let cmsg_end = off.checked_add(cmsg_len).ok_or(Errno::EINVAL)?;
        if cmsg_len < hdr_sz || cmsg_end > buf.len() {
            return Err(Errno::EINVAL);
        }
        if hdr.cmsg_level == SOL_SOCKET && hdr.cmsg_type == SCM_RIGHTS {
            let data = &buf[off + hdr_sz..cmsg_end];
            let n_fds = data.len() / size_of::<i32>();
            if ancillary.rights.files.len() + n_fds > SCM_MAX_FD {
                return Err(Errno::EINVAL);
            }
            let tbl = proc.fd_table.lock();
            for i in 0..n_fds {
                let raw_fd = i32::from_ne_bytes([
                    data[i * 4],
                    data[i * 4 + 1],
                    data[i * 4 + 2],
                    data[i * 4 + 3],
                ]);
                let file = tbl.get_file(raw_fd)?;
                ancillary.rights.files.push(file);
            }
        } else if hdr.cmsg_level == SOL_SOCKET && hdr.cmsg_type == SCM_CREDENTIALS {
            let data = &buf[off + hdr_sz..cmsg_end];
            let mut cred = pod_from_bytes::<UCred>(data).ok_or(Errno::EINVAL)?;
            if cred.pid == 0 {
                cred.pid = current_pid();
            }
            ancillary.cred = Some(cred);
        }
        let step = cmsg_align(cmsg_len);
        if step == 0 {
            break;
        }
        off = off.saturating_add(step);
    }
    Ok(ancillary)
}

/// Encode received `SCM_CREDENTIALS` and/or `SCM_RIGHTS` into `msg.msg_control` and install
/// received file handles into the current process's `FdTable`.
fn write_cmsg_ancillary(
    msg: &mut MsgHdr,
    ancillary: ScmAncillary,
    flags: u32,
) -> SysResult<()> {
    if ancillary.is_empty() {
        msg.msg_controllen = 0;
        return Ok(());
    }
    let hdr_sz = size_of::<CmsgHdr>();
    let avail = msg.msg_controllen as usize;
    if msg.msg_control == 0 || avail < hdr_sz {
        msg.msg_controllen = 0;
        msg.msg_flags |= MSG_CTRUNC;
        return Ok(());
    }

    let mut out = Vec::with_capacity(avail.min(256));
    let mut installed_fds: Vec<i32> = Vec::new();
    let proc = current_process();

    // 1. Optional `SCM_CREDENTIALS` (`struct ucred`, 12 bytes -> 28B cmsg_len, 32B aligned space).
    if let Some(cred) = ancillary.cred {
        let cred_sz = size_of::<UCred>();
        let cmsg_len = hdr_sz + cred_sz;
        let rem = avail.saturating_sub(out.len());
        if rem < cmsg_len {
            msg.msg_flags |= MSG_CTRUNC;
        } else {
            let hdr = CmsgHdr {
                cmsg_len: cmsg_len as u64,
                cmsg_level: SOL_SOCKET,
                cmsg_type: SCM_CREDENTIALS,
            };
            out.extend_from_slice(pod_as_bytes(&hdr));
            out.extend_from_slice(pod_as_bytes(&cred));
            let target_len = cmsg_align(out.len()).min(avail);
            out.resize(target_len, 0);
        }
    }

    // 2. Optional `SCM_RIGHTS` FD array.
    let rights: ScmRights = ancillary.rights;
    if !rights.is_empty() {
        let rem = avail.saturating_sub(out.len());
        if rem < hdr_sz + size_of::<i32>() {
            msg.msg_flags |= MSG_CTRUNC;
        } else {
            let max_fds = (rem - hdr_sz) / size_of::<i32>();
            let take = rights.files.len().min(max_fds);
            if take < rights.files.len() {
                msg.msg_flags |= MSG_CTRUNC;
            }
            let cloexec = (flags & MSG_CMSG_CLOEXEC) != 0;
            {
                let mut tbl = proc.fd_table.lock();
                for file in rights.files.into_iter().take(take) {
                    match tbl.alloc(file, cloexec, None) {
                        Ok(fd) => installed_fds.push(fd),
                        Err(_) => {
                            msg.msg_flags |= MSG_CTRUNC;
                            break;
                        }
                    }
                }
            }
            if !installed_fds.is_empty() {
                let payload_len = installed_fds.len() * size_of::<i32>();
                let cmsg_len = hdr_sz + payload_len;
                let hdr = CmsgHdr {
                    cmsg_len: cmsg_len as u64,
                    cmsg_level: SOL_SOCKET,
                    cmsg_type: SCM_RIGHTS,
                };
                out.extend_from_slice(pod_as_bytes(&hdr));
                for &fd in &installed_fds {
                    out.extend_from_slice(&fd.to_ne_bytes());
                }
                let target_len = cmsg_align(out.len()).min(avail);
                out.resize(target_len, 0);
            }
        }
    }

    if out.is_empty() {
        msg.msg_controllen = 0;
        return Ok(());
    }

    if let Err(e) = copy_to_user(VirtAddr::new(msg.msg_control), &out) {
        if !installed_fds.is_empty() {
            let mut tbl = proc.fd_table.lock();
            for &fd in &installed_fds {
                let _ = tbl.remove(fd);
            }
        }
        return Err(e);
    }
    msg.msg_controllen = out.len() as u64;
    Ok(())
}

pub fn sys_sendmsg(fd: i32, msg_ptr: usize, flags: u32) -> SysResult<usize> {
    let msg: MsgHdr = read_user_val(VirtAddr::new(msg_ptr as u64))?;
    let iovlen = msg.msg_iovlen as usize;
    if iovlen > UIO_MAXIOV {
        return Err(Errno::EMSGSIZE);
    }
    let dest = if msg.msg_name != 0 && msg.msg_namelen > 0 {
        Some(normalize_sockaddr(read_sockaddr(
            msg.msg_name as usize,
            msg.msg_namelen,
        )?))
    } else {
        None
    };

    let mut stack_data = [0u8; STACK_MSG_BUF];
    let mut stack_used = 0usize;
    let mut heap_data: Vec<u8> = Vec::new();
    let mut spilled = false;

    let iov_base = VirtAddr::new(msg.msg_iov);
    for i in 0..iovlen {
        let va = iov_base
            .checked_add((i * size_of::<IoVec>()) as u64)
            .ok_or(Errno::EFAULT)?;
        let iv: IoVec = read_user_val(va)?;
        if iv.iov_len == 0 {
            continue;
        }
        let cur_len = if spilled { heap_data.len() } else { stack_used };
        let len = (iv.iov_len as usize).min(MAX_USER_RW_LEN.saturating_sub(cur_len));
        if len == 0 {
            break;
        }
        if !spilled && stack_used + len <= STACK_MSG_BUF {
            copy_from_user(
                &mut stack_data[stack_used..stack_used + len],
                VirtAddr::new(iv.iov_base),
            )?;
            stack_used += len;
        } else {
            if !spilled {
                heap_data.reserve(stack_used + len);
                heap_data.extend_from_slice(&stack_data[..stack_used]);
                spilled = true;
            }
            let start = heap_data.len();
            heap_data.resize(start + len, 0);
            copy_from_user(&mut heap_data[start..start + len], VirtAddr::new(iv.iov_base))?;
        }
    }

    let payload: &[u8] = if spilled {
        &heap_data[..]
    } else {
        &stack_data[..stack_used]
    };
    let ancillary = parse_cmsg_ancillary(msg.msg_control as usize, msg.msg_controllen as usize)?;
    let res = with_socket(fd, |s| {
        s.sendmsg_ancillary(payload, dest.as_ref(), ancillary, flags)
    });
    maybe_deliver_sigpipe(res, flags)
}

pub fn sys_recvmsg(fd: i32, msg_ptr: usize, flags: u32) -> SysResult<usize> {
    let msg_va = VirtAddr::new(msg_ptr as u64);
    let mut msg: MsgHdr = read_user_val(msg_va)?;
    let iovlen = msg.msg_iovlen as usize;
    if iovlen > UIO_MAXIOV {
        return Err(Errno::EMSGSIZE);
    }
    let mut stack_iov = [IoVec::default(); 4];
    let mut heap_iov: Vec<IoVec> = if iovlen > 4 {
        Vec::with_capacity(iovlen)
    } else {
        Vec::new()
    };
    let mut total_cap = 0usize;
    let iov_base = VirtAddr::new(msg.msg_iov);
    for i in 0..iovlen {
        let va = iov_base
            .checked_add((i * size_of::<IoVec>()) as u64)
            .ok_or(Errno::EFAULT)?;
        let iv: IoVec = read_user_val(va)?;
        if iv.iov_len > 0 {
            validate_user_range(VirtAddr::new(iv.iov_base), iv.iov_len as usize)?;
        }
        total_cap = total_cap.saturating_add(iv.iov_len as usize).min(MAX_USER_RW_LEN);
        if iovlen <= 4 {
            stack_iov[i] = iv;
        } else {
            heap_iov.push(iv);
        }
    }
    let iovecs: &[IoVec] = if iovlen <= 4 {
        &stack_iov[..iovlen]
    } else {
        &heap_iov[..]
    };

    let mut stack_kbuf = [0u8; STACK_MSG_BUF];
    let mut heap_kbuf: Vec<u8> = if total_cap > STACK_MSG_BUF {
        vec![0u8; total_cap]
    } else {
        Vec::new()
    };
    let kbuf: &mut [u8] = if heap_kbuf.is_empty() {
        &mut stack_kbuf[..total_cap]
    } else {
        &mut heap_kbuf[..]
    };
    let (n, peer, ancillary) = with_socket(fd, |s| s.recvmsg_ancillary(kbuf, flags))?;

    // Scatter up to `min(n, total_cap)` bytes across iovecs (prevents panic on `MSG_TRUNC`).
    let copy_total = n.min(total_cap);
    let mut copied = 0usize;
    for iv in iovecs {
        if copied >= copy_total {
            break;
        }
        let take = (iv.iov_len as usize).min(copy_total - copied);
        if take > 0 {
            copy_to_user(VirtAddr::new(iv.iov_base), &kbuf[copied..copied + take])?;
            copied += take;
        }
    }

    // Write peer address and flags (`MSG_TRUNC` when datagram exceeded buffer capacity).
    msg.msg_flags = 0;
    if n > total_cap {
        msg.msg_flags |= MSG_TRUNC;
    }
    if msg.msg_name != 0 && msg.msg_namelen > 0 {
        if let Some(peer_addr) = peer {
            if !matches!(peer_addr, SocketAddr::Unspecified) {
                let mut enc = [0u8; 128];
                let enc_len = encode_sockaddr(&peer_addr, &mut enc);
                let to_copy = (msg.msg_namelen as usize).min(enc_len);
                copy_to_user(VirtAddr::new(msg.msg_name), &enc[..to_copy])?;
                msg.msg_namelen = enc_len as u32;
            } else {
                msg.msg_namelen = 0;
            }
        } else {
            msg.msg_namelen = 0;
        }
    }

    write_cmsg_ancillary(&mut msg, ancillary, flags)?;
    write_user_val(msg_va, &msg)?;
    Ok(if (flags & MSG_TRUNC) != 0 { n } else { copy_total })
}

pub fn sys_sendmmsg(fd: i32, msgvec_ptr: usize, vlen: u32, flags: u32) -> SysResult<usize> {
    let count = (vlen as usize).min(1024);
    let mut sent = 0usize;
    for i in 0..count {
        let elem_ptr = msgvec_ptr
            .checked_add(i * size_of::<MMsgHdr>())
            .ok_or(Errno::EFAULT)?;
        match sys_sendmsg(fd, elem_ptr, flags) {
            Ok(n) => {
                let len_off = elem_ptr
                    .checked_add(size_of::<MsgHdr>())
                    .ok_or(Errno::EFAULT)?;
                write_user_val(VirtAddr::new(len_off as u64), &(n as u32))?;
                sent += 1;
            }
            Err(e) if sent > 0 => {
                let _ = e;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(sent)
}

pub fn sys_recvmmsg(
    fd: i32,
    msgvec_ptr: usize,
    vlen: u32,
    flags: u32,
    timeout_ptr: usize,
) -> SysResult<usize> {
    let deadline_ns = if timeout_ptr != 0 {
        let ts: Timespec = read_user_val(VirtAddr::new(timeout_ptr as u64))?;
        if !ts.is_valid() {
            return Err(Errno::EINVAL);
        }
        Some(monotonic_now_ns().saturating_add(ts.to_nanos()))
    } else {
        None
    };

    let count = (vlen as usize).min(1024);
    let mut recvd = 0usize;
    for i in 0..count {
        let elem_ptr = msgvec_ptr
            .checked_add(i * size_of::<MMsgHdr>())
            .ok_or(Errno::EFAULT)?;
        // Never block waiting for subsequent messages after the first datagram arrived
        // (supports `MSG_WAITFORONE` and prevents dual A+AAAA DNS from hanging forever).
        let iter_flags = if i > 0 { flags | MSG_DONTWAIT } else { flags };

        let recv_res = if let Some(deadline) = deadline_ns {
            if i > 0 {
                sys_recvmsg(fd, elem_ptr, iter_flags)
            } else {
                loop {
                    drive_io_poll_once();
                    match sys_recvmsg(fd, elem_ptr, iter_flags | MSG_DONTWAIT) {
                        Ok(n) => break Ok(n),
                        Err(Errno::EAGAIN) => {
                            if (flags & MSG_DONTWAIT) != 0 {
                                break Err(Errno::EAGAIN);
                            }
                            let now = monotonic_now_ns();
                            if now >= deadline {
                                break Err(Errno::EAGAIN);
                            }
                            if let Some(sched) = KernelServices::sched() {
                                let rem = deadline.saturating_sub(now).min(1_000_000);
                                if let Err(e) = sched.sleep_ns(rem) {
                                    break Err(e);
                                }
                            } else {
                                break Err(Errno::EAGAIN);
                            }
                        }
                        Err(e) => break Err(e),
                    }
                }
            }
        } else {
            sys_recvmsg(fd, elem_ptr, iter_flags)
        };

        match recv_res {
            Ok(n) => {
                let len_off = elem_ptr
                    .checked_add(size_of::<MsgHdr>())
                    .ok_or(Errno::EFAULT)?;
                write_user_val(VirtAddr::new(len_off as u64), &(n as u32))?;
                recvd += 1;
            }
            Err(e) if recvd > 0 => {
                let _ = e;
                break;
            }
            Err(e) => return Err(e),
        }
    }

    if let Some(deadline) = deadline_ns {
        let rem_ns = deadline.saturating_sub(monotonic_now_ns());
        let _ = write_user_val(
            VirtAddr::new(timeout_ptr as u64),
            &Timespec::from_nanos(rem_ns),
        );
    }
    Ok(recvd)
}

pub fn sys_shutdown(fd: i32, how: i32) -> SysResult<usize> {
    if !(0..=2).contains(&how) {
        return Err(Errno::EINVAL);
    }
    with_socket(fd, |s| s.shutdown(how))?;
    Ok(0)
}

pub fn sys_setsockopt(
    fd: i32,
    level: i32,
    optname: i32,
    optval_ptr: usize,
    optlen: u32,
) -> SysResult<usize> {
    let len = (optlen as usize).min(4096);
    if len <= STACK_CMSG_BUF {
        let mut stack_val = [0u8; STACK_CMSG_BUF];
        if len > 0 {
            copy_from_user(&mut stack_val[..len], VirtAddr::new(optval_ptr as u64))?;
        }
        with_socket(fd, |s| s.setsockopt(level, optname, &stack_val[..len]))?;
        return Ok(0);
    }
    let mut val = vec![0u8; len];
    copy_from_user(&mut val, VirtAddr::new(optval_ptr as u64))?;
    with_socket(fd, |s| s.setsockopt(level, optname, &val))?;
    Ok(0)
}

pub fn sys_getsockopt(
    fd: i32,
    level: i32,
    optname: i32,
    optval_ptr: usize,
    optlen_ptr: usize,
) -> SysResult<usize> {
    let cap: u32 = read_user_val(VirtAddr::new(optlen_ptr as u64))?;
    let len = (cap as usize).min(4096);
    if level == SOL_SOCKET && optname == SO_PEERCRED {
        let mut stack_out = [0u8; 16];
        let cred_sz = size_of::<UCred>();
        let written = with_socket(fd, |s| {
            match s.getsockopt(level, optname, &mut stack_out[..cred_sz]) {
                Ok(n) if n >= cred_sz => Ok(n),
                _ => {
                    let (pid, uid, gid) = s.peer_cred()?;
                    let cred = UCred {
                        pid: pid as i32,
                        uid,
                        gid,
                    };
                    stack_out[..cred_sz].copy_from_slice(pod_as_bytes(&cred));
                    Ok(cred_sz)
                }
            }
        })?;
        let to_copy = written.min(len);
        if to_copy > 0 {
            copy_to_user(VirtAddr::new(optval_ptr as u64), &stack_out[..to_copy])?;
        }
        write_user_val(VirtAddr::new(optlen_ptr as u64), &(written as u32))?;
        return Ok(0);
    }
    if len <= STACK_CMSG_BUF {
        let mut stack_out = [0u8; STACK_CMSG_BUF];
        let written = with_socket(fd, |s| s.getsockopt(level, optname, &mut stack_out[..len]))?;
        let to_copy = written.min(len);
        if to_copy > 0 {
            copy_to_user(VirtAddr::new(optval_ptr as u64), &stack_out[..to_copy])?;
        }
        write_user_val(VirtAddr::new(optlen_ptr as u64), &(written as u32))?;
        return Ok(0);
    }
    let mut out = vec![0u8; len];
    let written = with_socket(fd, |s| s.getsockopt(level, optname, &mut out))?;
    let to_copy = written.min(len);
    if to_copy > 0 {
        copy_to_user(VirtAddr::new(optval_ptr as u64), &out[..to_copy])?;
    }
    write_user_val(VirtAddr::new(optlen_ptr as u64), &(written as u32))?;
    Ok(0)
}
