//! `AF_NETLINK` socket subsystem:
//! - `NETLINK_KOBJECT_UEVENT` (15): Linux NUL-delimited kobject uevent coldplug & live broadcast.
//! - `NETLINK_ROUTE` (0): Full RTNETLINK interface/address/route dumps (`RTM_GETLINK`,
//!   `RTM_GETADDR`, `RTM_GETROUTE`, `NLM_F_DUMP`, `NLMSG_DONE`, `NLMSG_ERROR`) for `musl
//!   getifaddrs()`, `busybox ip`, `curl`, and `apk`.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::fmt::Write;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{
    Ipv4Addr, Ipv6Addr, NetOps, SockType, SocketAddr, UCred, NETLINK_KOBJECT_UEVENT,
};
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents, WaitQueue};

use crate::eth::InterfaceConfig;
use crate::socket::{NetStack, MSG_DONTWAIT, MSG_PEEK, MSG_TRUNC, SHUT_RD, SHUT_RDWR, SHUT_WR};
use crate::NetWaitQueue;

/// Netlink routing protocol (`NETLINK_ROUTE = 0`).
pub const NETLINK_ROUTE: i32 = 0;
/// Kernel kobject uevent multicast group (`groups = 1`).
pub const UEVENT_GROUP_KERNEL: u32 = 1;
/// Default netlink socket receive buffer limit (256 KiB).
pub const NETLINK_DEFAULT_RCVBUF: usize = 256 * 1024;
/// Default netlink socket send buffer limit (256 KiB).
pub const NETLINK_DEFAULT_SNDBUF: usize = 256 * 1024;
/// Maximum queued netlink datagrams per socket.
pub const NETLINK_MAX_QUEUE: usize = 256;

// --- Linux Netlink & RTNETLINK wire constants (`uapi/linux/{netlink,rtnetlink,if_link,if_addr,if}.h`) ---

pub const NLMSG_HDRLEN: usize = 16;
pub const NLMSG_NOOP: u16 = 1;
pub const NLMSG_ERROR: u16 = 2;
pub const NLMSG_DONE: u16 = 3;

pub const NLM_F_REQUEST: u16 = 0x01;
pub const NLM_F_MULTI: u16 = 0x02;
pub const NLM_F_ACK: u16 = 0x04;
pub const NLM_F_ROOT: u16 = 0x100;
pub const NLM_F_MATCH: u16 = 0x200;
pub const NLM_F_DUMP: u16 = NLM_F_ROOT | NLM_F_MATCH;

pub const RTM_NEWLINK: u16 = 16;
pub const RTM_GETLINK: u16 = 18;
pub const RTM_NEWADDR: u16 = 20;
pub const RTM_GETADDR: u16 = 22;
pub const RTM_NEWROUTE: u16 = 24;
pub const RTM_GETROUTE: u16 = 26;

pub const IFLA_ADDRESS: u16 = 1;
pub const IFLA_BROADCAST: u16 = 2;
pub const IFLA_IFNAME: u16 = 3;
pub const IFLA_MTU: u16 = 4;
pub const IFLA_TXQLEN: u16 = 13;
pub const IFLA_OPERSTATE: u16 = 16;

pub const IFA_ADDRESS: u16 = 1;
pub const IFA_LOCAL: u16 = 2;
pub const IFA_LABEL: u16 = 3;
pub const IFA_BROADCAST: u16 = 4;

pub const RTA_DST: u16 = 1;
pub const RTA_OIF: u16 = 4;
pub const RTA_GATEWAY: u16 = 5;
pub const RTA_PREFSRC: u16 = 7;
pub const RTA_TABLE: u16 = 15;

pub const ARPHRD_ETHER: u16 = 1;
pub const ARPHRD_LOOPBACK: u16 = 772;

pub const IFF_UP: u32 = 0x0001;
pub const IFF_BROADCAST: u32 = 0x0002;
pub const IFF_LOOPBACK: u32 = 0x0008;
pub const IFF_RUNNING: u32 = 0x0040;
pub const IFF_MULTICAST: u32 = 0x1000;
pub const IFF_LOWER_UP: u32 = 0x1_0000;

const AF_UNSPEC_U8: u8 = 0;
const AF_INET_U8: u8 = 2;
const AF_INET6_U8: u8 = 10;

const RT_TABLE_MAIN: u8 = 254;
const RTPROT_KERNEL: u8 = 2;
const RTPROT_BOOT: u8 = 3;
const RT_SCOPE_UNIVERSE: u8 = 0;
const RT_SCOPE_LINK: u8 = 253;
const RT_SCOPE_HOST: u8 = 254;
const RTN_UNICAST: u8 = 1;
const RTN_LOCAL: u8 = 2;
const IFA_F_PERMANENT: u8 = 0x80;
const IF_OPER_UP: u8 = 6;

#[inline]
const fn nlmsg_align(n: usize) -> usize {
    (n + 3) & !3
}

fn push_rta(buf: &mut Vec<u8>, rta_type: u16, payload: &[u8]) {
    let rta_len = (4 + payload.len()) as u16;
    buf.extend_from_slice(&rta_len.to_ne_bytes());
    buf.extend_from_slice(&rta_type.to_ne_bytes());
    buf.extend_from_slice(payload);
    let pad = nlmsg_align(4 + payload.len()) - (4 + payload.len());
    for _ in 0..pad {
        buf.push(0);
    }
}

fn build_nlmsg(msg_type: u16, flags: u16, seq: u32, pid: u32, payload: &[u8]) -> Vec<u8> {
    let exact_len = NLMSG_HDRLEN + payload.len();
    let aligned_len = nlmsg_align(exact_len);
    let mut out = Vec::with_capacity(aligned_len);
    out.extend_from_slice(&(exact_len as u32).to_ne_bytes());
    out.extend_from_slice(&msg_type.to_ne_bytes());
    out.extend_from_slice(&flags.to_ne_bytes());
    out.extend_from_slice(&seq.to_ne_bytes());
    out.extend_from_slice(&pid.to_ne_bytes());
    out.extend_from_slice(payload);
    while out.len() < aligned_len {
        out.push(0);
    }
    out
}

fn build_nlmsg_done(seq: u32, pid: u32) -> Vec<u8> {
    build_nlmsg(NLMSG_DONE, NLM_F_MULTI, seq, pid, &0i32.to_ne_bytes())
}

fn build_nlmsg_error(err_code: i32, orig_hdr: &[u8], seq: u32, pid: u32) -> Vec<u8> {
    let mut payload = Vec::with_capacity(20);
    payload.extend_from_slice(&err_code.to_ne_bytes());
    if orig_hdr.len() >= NLMSG_HDRLEN {
        payload.extend_from_slice(&orig_hdr[..NLMSG_HDRLEN]);
    } else {
        payload.extend_from_slice(&[0u8; NLMSG_HDRLEN]);
    }
    build_nlmsg(NLMSG_ERROR, 0, seq, pid, &payload)
}

fn build_newlink_msg(
    ifindex: i32,
    ifi_type: u16,
    ifi_flags: u32,
    name: &str,
    mtu: u32,
    mac: &[u8; 6],
    bcast: &[u8; 6],
    flags: u16,
    seq: u32,
    pid: u32,
) -> Vec<u8> {
    let mut payload = Vec::with_capacity(96);
    // struct ifinfomsg (16 bytes)
    payload.push(AF_UNSPEC_U8);
    payload.push(0);
    payload.extend_from_slice(&ifi_type.to_ne_bytes());
    payload.extend_from_slice(&ifindex.to_ne_bytes());
    payload.extend_from_slice(&ifi_flags.to_ne_bytes());
    payload.extend_from_slice(&0u32.to_ne_bytes()); // ifi_change
    // NUL-terminated IFLA_IFNAME
    let mut name_nul = Vec::with_capacity(name.len() + 1);
    name_nul.extend_from_slice(name.as_bytes());
    name_nul.push(0);
    push_rta(&mut payload, IFLA_IFNAME, &name_nul);
    push_rta(&mut payload, IFLA_MTU, &mtu.to_ne_bytes());
    push_rta(&mut payload, IFLA_TXQLEN, &1000u32.to_ne_bytes());
    push_rta(&mut payload, IFLA_OPERSTATE, &[IF_OPER_UP]);
    push_rta(&mut payload, IFLA_ADDRESS, mac);
    push_rta(&mut payload, IFLA_BROADCAST, bcast);
    build_nlmsg(RTM_NEWLINK, flags, seq, pid, &payload)
}

fn build_newaddr_v4_msg(
    ifindex: u32,
    label: &str,
    addr: Ipv4Addr,
    prefixlen: u8,
    scope: u8,
    broadcast: Option<Ipv4Addr>,
    flags: u16,
    seq: u32,
    pid: u32,
) -> Vec<u8> {
    let mut payload = Vec::with_capacity(64);
    // struct ifaddrmsg (8 bytes)
    payload.push(AF_INET_U8);
    payload.push(prefixlen);
    payload.push(IFA_F_PERMANENT);
    payload.push(scope);
    payload.extend_from_slice(&ifindex.to_ne_bytes());
    push_rta(&mut payload, IFA_ADDRESS, &addr.0);
    push_rta(&mut payload, IFA_LOCAL, &addr.0);
    if let Some(bcast) = broadcast {
        push_rta(&mut payload, IFA_BROADCAST, &bcast.0);
    }
    let mut lbl = Vec::with_capacity(label.len() + 1);
    lbl.extend_from_slice(label.as_bytes());
    lbl.push(0);
    push_rta(&mut payload, IFA_LABEL, &lbl);
    build_nlmsg(RTM_NEWADDR, flags, seq, pid, &payload)
}

fn build_newaddr_v6_msg(
    ifindex: u32,
    addr: Ipv6Addr,
    prefixlen: u8,
    scope: u8,
    flags: u16,
    seq: u32,
    pid: u32,
) -> Vec<u8> {
    let mut payload = Vec::with_capacity(48);
    // struct ifaddrmsg (8 bytes)
    payload.push(AF_INET6_U8);
    payload.push(prefixlen);
    payload.push(IFA_F_PERMANENT);
    payload.push(scope);
    payload.extend_from_slice(&ifindex.to_ne_bytes());
    push_rta(&mut payload, IFA_ADDRESS, &addr.0);
    build_nlmsg(RTM_NEWADDR, flags, seq, pid, &payload)
}

fn build_newroute_v4_msg(
    dst: Ipv4Addr,
    dst_len: u8,
    gateway: Option<Ipv4Addr>,
    prefsrc: Option<Ipv4Addr>,
    oif: u32,
    scope: u8,
    rt_type: u8,
    protocol: u8,
    flags: u16,
    seq: u32,
    pid: u32,
) -> Vec<u8> {
    let mut payload = Vec::with_capacity(64);
    // struct rtmsg (12 bytes)
    payload.push(AF_INET_U8);
    payload.push(dst_len);
    payload.push(0); // rtm_src_len
    payload.push(0); // rtm_tos
    payload.push(RT_TABLE_MAIN);
    payload.push(protocol);
    payload.push(scope);
    payload.push(rt_type);
    payload.extend_from_slice(&0u32.to_ne_bytes()); // rtm_flags
    push_rta(&mut payload, RTA_TABLE, &(RT_TABLE_MAIN as u32).to_ne_bytes());
    if dst_len > 0 {
        push_rta(&mut payload, RTA_DST, &dst.0);
    }
    if let Some(gw) = gateway {
        push_rta(&mut payload, RTA_GATEWAY, &gw.0);
    }
    if let Some(psrc) = prefsrc {
        push_rta(&mut payload, RTA_PREFSRC, &psrc.0);
    }
    push_rta(&mut payload, RTA_OIF, &oif.to_ne_bytes());
    build_nlmsg(RTM_NEWROUTE, flags, seq, pid, &payload)
}

fn build_newroute_v6_msg(
    dst: Ipv6Addr,
    dst_len: u8,
    gateway: Option<Ipv6Addr>,
    oif: u32,
    scope: u8,
    rt_type: u8,
    protocol: u8,
    flags: u16,
    seq: u32,
    pid: u32,
) -> Vec<u8> {
    let mut payload = Vec::with_capacity(72);
    payload.push(AF_INET6_U8);
    payload.push(dst_len);
    payload.push(0);
    payload.push(0);
    payload.push(RT_TABLE_MAIN);
    payload.push(protocol);
    payload.push(scope);
    payload.push(rt_type);
    payload.extend_from_slice(&0u32.to_ne_bytes());
    push_rta(&mut payload, RTA_TABLE, &(RT_TABLE_MAIN as u32).to_ne_bytes());
    if dst_len > 0 {
        push_rta(&mut payload, RTA_DST, &dst.0);
    }
    if let Some(gw) = gateway {
        push_rta(&mut payload, RTA_GATEWAY, &gw.0);
    }
    push_rta(&mut payload, RTA_OIF, &oif.to_ne_bytes());
    build_nlmsg(RTM_NEWROUTE, flags, seq, pid, &payload)
}

/// Global strictly monotonically increasing uevent `SEQNUM=` counter (starts at 1; never 0).
static UEVENT_SEQNUM: AtomicU64 = AtomicU64::new(1);
/// Fallback unique netlink port ID generator when `pid == 0` and no scheduler is active.
static NEXT_NL_PID: AtomicU32 = AtomicU32::new(1000);
/// Global subscriber table for live `NETLINK_KOBJECT_UEVENT` broadcasts (`LockRank::Socket < Heap`).
static NETLINK_UEVENT_SUBSCRIBERS: IrqSpinLock<Vec<Weak<NetlinkSocket>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Socket);

/// Allocate the next globally monotonic kobject uevent sequence number (`>= 1`).
#[inline]
pub fn next_uevent_seqnum() -> u64 {
    UEVENT_SEQNUM.fetch_add(1, Ordering::Relaxed)
}

/// Format an exact Linux NUL-delimited kobject uevent wire payload:
/// `<action>@<devpath>\0ACTION=<action>\0DEVPATH=<devpath>\0SUBSYSTEM=<subsys>\0MAJOR=<maj>\0MINOR=<min>\0DEVNAME=<devname>\0SEQNUM=<seq>\0`
pub fn format_uevent(
    action: &str,
    subsystem: &str,
    devpath: &str,
    devname: &str,
    major: u32,
    minor: u32,
    seqnum: u64,
) -> Vec<u8> {
    let mut s = alloc::string::String::with_capacity(192);
    let _ = write!(
        s,
        "{action}@{devpath}\0ACTION={action}\0DEVPATH={devpath}\0SUBSYSTEM={subsystem}\0MAJOR={major}\0MINOR={minor}\0"
    );
    if !devname.is_empty() {
        let _ = write!(s, "DEVNAME={devname}\0");
    }
    let _ = write!(s, "SEQNUM={seqnum}\0");
    s.into_bytes()
}

/// Broadcast a live kobject uevent to all bound `NETLINK_KOBJECT_UEVENT` subscribers with
/// `groups != 0`, waking any `poll`/`epoll`/blocking readers.
///
/// Registered with `KernelServices::register_uevent_emitter` by `r20_net::init`.
pub fn broadcast_uevent(
    action: &str,
    subsystem: &str,
    devpath: &str,
    devname: &str,
    major: u32,
    minor: u32,
) {
    let seq = next_uevent_seqnum();
    let payload = format_uevent(action, subsystem, devpath, devname, major, minor, seq);

    // Snapshot live subscribers under registry lock and drop it BEFORE locking any socket.
    let targets: Vec<Arc<NetlinkSocket>> = {
        let mut subs = NETLINK_UEVENT_SUBSCRIBERS.lock();
        let mut live = Vec::new();
        subs.retain(|w| match w.upgrade() {
            Some(s) => {
                live.push(s);
                true
            }
            None => false,
        });
        live
    };

    for sock in targets {
        sock.deliver_uevent(&payload);
    }
}

struct NetlinkInner {
    pid: u32,
    groups: u32,
    bound: bool,
    replayed: bool,
    rx_queue: VecDeque<Vec<u8>>,
    rx_bytes: usize,
    rcvbuf: usize,
    sndbuf: usize,
    shut_rd: bool,
    shut_wr: bool,
    passcred: bool,
    so_error: i32,
    rcv_timeout_ns: Option<u64>,
}

/// `AF_NETLINK` socket (supporting `NETLINK_KOBJECT_UEVENT` and `NETLINK_ROUTE`).
pub struct NetlinkSocket {
    protocol: i32,
    stack: Weak<NetStack>,
    inner: IrqSpinLock<NetlinkInner>,
    rx_wait: NetWaitQueue,
}

impl NetlinkSocket {
    pub fn new(sock_type: SockType, protocol: i32) -> SysResult<Arc<Self>> {
        Self::new_inner(sock_type, protocol, Weak::new())
    }

    pub fn new_with_stack(
        sock_type: SockType,
        protocol: i32,
        stack: &Arc<NetStack>,
    ) -> SysResult<Arc<Self>> {
        Self::new_inner(sock_type, protocol, Arc::downgrade(stack))
    }

    fn new_inner(
        sock_type: SockType,
        protocol: i32,
        stack: Weak<NetStack>,
    ) -> SysResult<Arc<Self>> {
        match sock_type {
            SockType::Raw | SockType::Dgram => {}
            _ => return Err(Errno::ESOCKTNOSUPPORT),
        }
        if protocol != NETLINK_KOBJECT_UEVENT && protocol != NETLINK_ROUTE {
            return Err(Errno::EPROTONOSUPPORT);
        }
        Ok(Arc::new(Self {
            protocol,
            stack,
            inner: IrqSpinLock::with_rank(
                NetlinkInner {
                    pid: 0,
                    groups: 0,
                    bound: false,
                    replayed: false,
                    rx_queue: VecDeque::new(),
                    rx_bytes: 0,
                    rcvbuf: NETLINK_DEFAULT_RCVBUF,
                    sndbuf: NETLINK_DEFAULT_SNDBUF,
                    shut_rd: false,
                    shut_wr: false,
                    passcred: false,
                    so_error: 0,
                    rcv_timeout_ns: None,
                },
                LockRank::Socket,
            ),
            rx_wait: NetWaitQueue::new(),
        }))
    }

    /// Number of bytes in the next queued netlink datagram (`FIONREAD`).
    pub fn readable_bytes(&self) -> usize {
        self.inner
            .lock()
            .rx_queue
            .front()
            .map(|m| m.len())
            .unwrap_or(0)
    }

    #[inline]
    pub fn protocol(&self) -> i32 {
        self.protocol
    }

    fn deliver_uevent(&self, payload: &[u8]) {
        let pushed = {
            let mut inner = self.inner.lock();
            if inner.shut_rd || inner.groups == 0 {
                return;
            }
            if inner.rx_queue.len() >= NETLINK_MAX_QUEUE
                || (inner.rx_bytes + payload.len() > inner.rcvbuf && !inner.rx_queue.is_empty())
            {
                return;
            }
            inner.rx_bytes += payload.len();
            inner.rx_queue.push_back(payload.to_vec());
            true
        };
        if pushed {
            self.rx_wait.wake_all();
        }
    }

    /// Replay `ACTION=add` coldplug uevents for all current DRM & input devices into this socket.
    fn replay_coldplug_uevents(&self) {
        let input_count = KernelServices::input_devices().len().max(2);
        let mut events = Vec::with_capacity(2 + input_count);

        events.push(format_uevent(
            "add",
            "drm",
            "/devices/pci0000:00/0000:00:02.0/drm/card0",
            "dri/card0",
            226,
            0,
            next_uevent_seqnum(),
        ));
        events.push(format_uevent(
            "add",
            "drm",
            "/devices/pci0000:00/0000:00:02.0/drm/renderD128",
            "dri/renderD128",
            226,
            128,
            next_uevent_seqnum(),
        ));
        for i in 0..input_count {
            let devpath = format!("/devices/pci0000:00/0000:00:03.0/input/input{i}/event{i}");
            let devname = format!("input/event{i}");
            events.push(format_uevent(
                "add",
                "input",
                &devpath,
                &devname,
                13,
                64 + i as u32,
                next_uevent_seqnum(),
            ));
        }

        {
            let mut inner = self.inner.lock();
            for ev in events {
                if inner.rx_queue.len() >= NETLINK_MAX_QUEUE {
                    break;
                }
                inner.rx_bytes += ev.len();
                inner.rx_queue.push_back(ev);
            }
        }
        self.rx_wait.wake_all();
    }

    pub fn bind(self: &Arc<Self>, addr: &SocketAddr) -> SysResult<()> {
        let (req_pid, groups) = match addr {
            SocketAddr::Netlink { pid, groups } => (*pid, *groups),
            _ => return Err(Errno::EAFNOSUPPORT),
        };

        let assigned_pid = if req_pid != 0 {
            req_pid
        } else if let Some(sched) = KernelServices::sched() {
            let p = sched.current_pid();
            if p > 0 {
                p as u32
            } else {
                NEXT_NL_PID.fetch_add(1, Ordering::Relaxed)
            }
        } else {
            NEXT_NL_PID.fetch_add(1, Ordering::Relaxed)
        };

        let should_replay = {
            let mut inner = self.inner.lock();
            inner.pid = assigned_pid;
            inner.groups = groups;
            inner.bound = true;
            let replay = self.protocol == NETLINK_KOBJECT_UEVENT
                && (groups & UEVENT_GROUP_KERNEL) != 0
                && !inner.replayed;
            if replay {
                inner.replayed = true;
            }
            replay
        };

        if self.protocol == NETLINK_KOBJECT_UEVENT {
            let mut subs = NETLINK_UEVENT_SUBSCRIBERS.lock();
            subs.retain(|w| w.strong_count() > 0);
            let already = subs.iter().any(|w| w.as_ptr() == Arc::as_ptr(self));
            if !already {
                subs.push(Arc::downgrade(self));
            }
        }

        if should_replay {
            self.replay_coldplug_uevents();
        }
        Ok(())
    }

    pub fn sendto(&self, buf: &[u8], _flags: u32, _dest: Option<&SocketAddr>) -> SysResult<usize> {
        let reply_pid = {
            let mut inner = self.inner.lock();
            if inner.shut_wr {
                return Err(Errno::EPIPE);
            }
            // Auto-assign port ID if unbound (matches Linux netlink autobind on sendto).
            if inner.pid == 0 {
                inner.pid = if let Some(sched) = KernelServices::sched() {
                    let p = sched.current_pid();
                    if p > 0 {
                        p as u32
                    } else {
                        NEXT_NL_PID.fetch_add(1, Ordering::Relaxed)
                    }
                } else {
                    NEXT_NL_PID.fetch_add(1, Ordering::Relaxed)
                };
            }
            inner.pid
        };

        if self.protocol == NETLINK_ROUTE {
            self.handle_rtnetlink_request(buf, reply_pid);
        }
        Ok(buf.len())
    }

    fn enqueue_replies(&self, replies: Vec<Vec<u8>>) {
        if replies.is_empty() {
            return;
        }
        {
            let mut inner = self.inner.lock();
            if inner.shut_rd {
                return;
            }
            for msg in replies {
                if inner.rx_queue.len() >= NETLINK_MAX_QUEUE {
                    break;
                }
                inner.rx_bytes += msg.len();
                inner.rx_queue.push_back(msg);
            }
        }
        self.rx_wait.wake_all();
    }

    fn handle_rtnetlink_request(&self, buf: &[u8], default_pid: u32) {
        let mut offset = 0usize;
        let mut replies: Vec<Vec<u8>> = Vec::new();

        // Snapshot current interface/route configuration from NetStack without holding socket lock.
        let (cfg, ifaces) = match self.stack.upgrade() {
            Some(st) => (st.config(), st.list_interfaces()),
            None => (InterfaceConfig::default_slirp(), Vec::new()),
        };

        while offset + NLMSG_HDRLEN <= buf.len() {
            let hdr = &buf[offset..offset + NLMSG_HDRLEN];
            let nlmsg_len = u32::from_ne_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
            let nlmsg_type = u16::from_ne_bytes([hdr[4], hdr[5]]);
            let nlmsg_flags = u16::from_ne_bytes([hdr[6], hdr[7]]);
            let nlmsg_seq = u32::from_ne_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
            let nlmsg_pid = u32::from_ne_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);

            if nlmsg_len < NLMSG_HDRLEN || offset + nlmsg_len > buf.len() {
                break;
            }
            let body = &buf[offset + NLMSG_HDRLEN..offset + nlmsg_len];
            let dst_pid = if nlmsg_pid != 0 { nlmsg_pid } else { default_pid };
            let is_dump = (nlmsg_flags & NLM_F_DUMP) != 0;

            match nlmsg_type {
                NLMSG_NOOP => {}
                RTM_GETLINK => {
                    let req_ifindex = if body.len() >= 8 {
                        i32::from_ne_bytes([body[4], body[5], body[6], body[7]])
                    } else {
                        0
                    };
                    // Parse optional `IFLA_IFNAME` (rtattr type 3) after the 16-byte `ifinfomsg`
                    // so `ip addr show eth0` resolves `eth0` directly instead of dumping `lo`.
                    let mut req_ifname: Option<&str> = None;
                    if !is_dump && req_ifindex == 0 && body.len() > 16 {
                        let mut pos = 16usize;
                        while pos + 4 <= body.len() {
                            let rta_len = u16::from_ne_bytes([body[pos], body[pos + 1]]) as usize;
                            let rta_type = u16::from_ne_bytes([body[pos + 2], body[pos + 3]]) & 0x3fff;
                            if rta_len < 4 || pos + rta_len > body.len() {
                                break;
                            }
                            if rta_type == IFLA_IFNAME {
                                let raw = &body[pos + 4..pos + rta_len];
                                let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                                if let Ok(s) = core::str::from_utf8(&raw[..nul]) {
                                    if !s.is_empty() {
                                        req_ifname = Some(s);
                                    }
                                }
                                break;
                            }
                            pos += (rta_len + 3) & !3;
                        }
                    }
                    let dump_mode = is_dump || (req_ifindex == 0 && req_ifname.is_none());
                    let mflag = if dump_mode { NLM_F_MULTI } else { 0 };
                    let mut matched = 0usize;

                    if !ifaces.is_empty() {
                        for iface in &ifaces {
                            if !dump_mode {
                                if let Some(want_name) = req_ifname {
                                    if iface.name_str() != want_name {
                                        continue;
                                    }
                                } else if iface.index as i32 != req_ifindex {
                                    continue;
                                }
                            }
                            let is_lo = (iface.flags & IFF_LOOPBACK) != 0;
                            let ifi_type = if is_lo { ARPHRD_LOOPBACK } else { ARPHRD_ETHER };
                            let bcast = if is_lo { [0u8; 6] } else { [0xff; 6] };
                            replies.push(build_newlink_msg(
                                iface.index as i32,
                                ifi_type,
                                iface.flags | IFF_LOWER_UP,
                                iface.name_str(),
                                iface.mtu,
                                &iface.mac,
                                &bcast,
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                            matched += 1;
                        }
                    } else {
                        // Fallback when constructed without a NetStack handle.
                        let want_lo = dump_mode
                            || req_ifindex == 1
                            || req_ifname == Some("lo");
                        let want_eth0 = dump_mode
                            || req_ifindex == 2
                            || req_ifname == Some("eth0");
                        if want_lo {
                            replies.push(build_newlink_msg(
                                1,
                                ARPHRD_LOOPBACK,
                                IFF_UP | IFF_LOOPBACK | IFF_RUNNING | IFF_LOWER_UP,
                                "lo",
                                65536,
                                &[0u8; 6],
                                &[0u8; 6],
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                            matched += 1;
                        }
                        if want_eth0 {
                            replies.push(build_newlink_msg(
                                2,
                                ARPHRD_ETHER,
                                IFF_UP | IFF_BROADCAST | IFF_RUNNING | IFF_MULTICAST | IFF_LOWER_UP,
                                "eth0",
                                cfg.mtu as u32,
                                &cfg.mac.octets(),
                                &[0xff; 6],
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                            matched += 1;
                        }
                    }

                    if dump_mode {
                        replies.push(build_nlmsg_done(nlmsg_seq, dst_pid));
                    } else if matched == 0 {
                        replies.push(build_nlmsg_error(
                            -Errno::ENODEV.as_i32(),
                            hdr,
                            nlmsg_seq,
                            dst_pid,
                        ));
                    }
                }
                RTM_GETADDR => {
                    let req_family = body.first().copied().unwrap_or(AF_UNSPEC_U8);
                    let req_ifindex = if body.len() >= 8 {
                        u32::from_ne_bytes([body[4], body[5], body[6], body[7]])
                    } else {
                        0
                    };
                    let want_v4 = req_family == AF_UNSPEC_U8 || req_family == AF_INET_U8;
                    let want_v6 = req_family == AF_UNSPEC_U8 || req_family == AF_INET6_U8;
                    let mflag = NLM_F_MULTI;

                    if want_v4 {
                        if req_ifindex == 0 || req_ifindex == 1 {
                            replies.push(build_newaddr_v4_msg(
                                1,
                                "lo",
                                Ipv4Addr::LOCALHOST,
                                8,
                                RT_SCOPE_HOST,
                                None,
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                        }
                        if req_ifindex == 0 || req_ifindex == 2 {
                            replies.push(build_newaddr_v4_msg(
                                2,
                                "eth0",
                                cfg.ipv4,
                                cfg.ipv4_prefix_len,
                                RT_SCOPE_UNIVERSE,
                                Some(cfg.ipv4_broadcast()),
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                        }
                    }
                    if want_v6 {
                        if req_ifindex == 0 || req_ifindex == 1 {
                            replies.push(build_newaddr_v6_msg(
                                1,
                                Ipv6Addr::LOCALHOST,
                                128,
                                RT_SCOPE_HOST,
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                        }
                        if req_ifindex == 0 || req_ifindex == 2 {
                            replies.push(build_newaddr_v6_msg(
                                2,
                                cfg.ipv6_link_local,
                                64,
                                RT_SCOPE_LINK,
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                            if let Some(g) = cfg.ipv6_global {
                                replies.push(build_newaddr_v6_msg(
                                    2,
                                    g,
                                    cfg.ipv6_prefix_len,
                                    RT_SCOPE_UNIVERSE,
                                    mflag,
                                    nlmsg_seq,
                                    dst_pid,
                                ));
                            }
                        }
                    }
                    replies.push(build_nlmsg_done(nlmsg_seq, dst_pid));
                }
                RTM_GETROUTE => {
                    let req_family = body.first().copied().unwrap_or(AF_UNSPEC_U8);
                    let want_v4 = req_family == AF_UNSPEC_U8 || req_family == AF_INET_U8;
                    let want_v6 = req_family == AF_UNSPEC_U8 || req_family == AF_INET6_U8;
                    let mflag = NLM_F_MULTI;

                    if want_v4 {
                        // Default IPv4 gateway route: 0.0.0.0/0 via 10.0.2.2 dev eth0
                        if !cfg.ipv4_gateway.is_unspecified() {
                            replies.push(build_newroute_v4_msg(
                                Ipv4Addr::UNSPECIFIED,
                                0,
                                Some(cfg.ipv4_gateway),
                                Some(cfg.ipv4),
                                2,
                                RT_SCOPE_UNIVERSE,
                                RTN_UNICAST,
                                RTPROT_BOOT,
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                        }
                        // Connected IPv4 subnet route: 10.0.2.0/24 dev eth0 src 10.0.2.15
                        replies.push(build_newroute_v4_msg(
                            cfg.ipv4_network(),
                            cfg.ipv4_prefix_len,
                            None,
                            Some(cfg.ipv4),
                            2,
                            RT_SCOPE_LINK,
                            RTN_UNICAST,
                            RTPROT_KERNEL,
                            mflag,
                            nlmsg_seq,
                            dst_pid,
                        ));
                        // Loopback IPv4 route: 127.0.0.0/8 dev lo src 127.0.0.1
                        replies.push(build_newroute_v4_msg(
                            Ipv4Addr::new(127, 0, 0, 0),
                            8,
                            None,
                            Some(Ipv4Addr::LOCALHOST),
                            1,
                            RT_SCOPE_HOST,
                            RTN_LOCAL,
                            RTPROT_KERNEL,
                            mflag,
                            nlmsg_seq,
                            dst_pid,
                        ));
                    }
                    if want_v6 {
                        replies.push(build_newroute_v6_msg(
                            Ipv6Addr::LOCALHOST,
                            128,
                            None,
                            1,
                            RT_SCOPE_HOST,
                            RTN_LOCAL,
                            RTPROT_KERNEL,
                            mflag,
                            nlmsg_seq,
                            dst_pid,
                        ));
                        replies.push(build_newroute_v6_msg(
                            Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
                            64,
                            None,
                            2,
                            RT_SCOPE_LINK,
                            RTN_UNICAST,
                            RTPROT_KERNEL,
                            mflag,
                            nlmsg_seq,
                            dst_pid,
                        ));
                        if cfg.ipv6_global.is_some() && !cfg.ipv6_gateway.is_unspecified() {
                            replies.push(build_newroute_v6_msg(
                                Ipv6Addr::UNSPECIFIED,
                                0,
                                Some(cfg.ipv6_gateway),
                                2,
                                RT_SCOPE_UNIVERSE,
                                RTN_UNICAST,
                                RTPROT_BOOT,
                                mflag,
                                nlmsg_seq,
                                dst_pid,
                            ));
                        }
                    }
                    replies.push(build_nlmsg_done(nlmsg_seq, dst_pid));
                }
                _ => {
                    replies.push(build_nlmsg_error(
                        -Errno::EOPNOTSUPP.as_i32(),
                        hdr,
                        nlmsg_seq,
                        dst_pid,
                    ));
                }
            }

            let step = nlmsg_align(nlmsg_len);
            if step == 0 || offset + step > buf.len() {
                break;
            }
            offset += step;
        }

        self.enqueue_replies(replies);
    }

    pub fn recvfrom(
        &self,
        buf: &mut [u8],
        flags: u32,
        nonblock: bool,
    ) -> SysResult<(usize, SocketAddr)> {
        let dontwait = nonblock || (flags & MSG_DONTWAIT) != 0;
        let peek = (flags & MSG_PEEK) != 0;
        let trunc = (flags & MSG_TRUNC) != 0;
        let kernel_src = SocketAddr::Netlink {
            pid: 0,
            groups: if self.protocol == NETLINK_KOBJECT_UEVENT {
                UEVENT_GROUP_KERNEL
            } else {
                0
            },
        };

        loop {
            let timeout_ns = {
                let mut inner = self.inner.lock();
                if peek {
                    if let Some(ev) = inner.rx_queue.front() {
                        let full = ev.len();
                        let copy = full.min(buf.len());
                        buf[..copy].copy_from_slice(&ev[..copy]);
                        return Ok((if trunc { full } else { copy }, kernel_src));
                    }
                } else if let Some(ev) = inner.rx_queue.pop_front() {
                    let full = ev.len();
                    inner.rx_bytes = inner.rx_bytes.saturating_sub(full);
                    let copy = full.min(buf.len());
                    buf[..copy].copy_from_slice(&ev[..copy]);
                    return Ok((if trunc { full } else { copy }, kernel_src));
                }

                if inner.so_error != 0 {
                    let err = inner.so_error;
                    inner.so_error = 0;
                    if let Some(e) = Errno::from_i32(err) {
                        return Err(e);
                    }
                }
                if inner.shut_rd {
                    return Ok((0, kernel_src));
                }
                if dontwait {
                    return Err(Errno::EAGAIN);
                }
                inner.rcv_timeout_ns
            };

            self.rx_wait.wait_until_with(
                || {
                    let inner = self.inner.lock();
                    !inner.rx_queue.is_empty() || inner.shut_rd || inner.so_error != 0
                },
                || {},
                timeout_ns,
                false,
            )?;
        }
    }

    pub fn recvfrom_with_cred(
        &self,
        buf: &mut [u8],
        flags: u32,
        nonblock: bool,
    ) -> SysResult<(usize, SocketAddr, Option<UCred>)> {
        let (n, src) = self.recvfrom(buf, flags, nonblock)?;
        let cred = if self.passcred() {
            Some(UCred {
                pid: 0,
                uid: 0,
                gid: 0,
            })
        } else {
            None
        };
        Ok((n, src, cred))
    }

    pub fn set_passcred(&self, val: bool) {
        self.inner.lock().passcred = val;
    }

    pub fn passcred(&self) -> bool {
        self.inner.lock().passcred
    }

    pub fn shutdown(&self, how: i32) -> SysResult<()> {
        {
            let mut inner = self.inner.lock();
            match how {
                SHUT_RD => inner.shut_rd = true,
                SHUT_WR => inner.shut_wr = true,
                SHUT_RDWR => {
                    inner.shut_rd = true;
                    inner.shut_wr = true;
                }
                _ => return Err(Errno::EINVAL),
            }
        }
        self.rx_wait.wake_all();
        Ok(())
    }

    pub fn getsockname(&self) -> SysResult<SocketAddr> {
        let inner = self.inner.lock();
        Ok(SocketAddr::Netlink {
            pid: inner.pid,
            groups: inner.groups,
        })
    }

    pub fn getpeername(&self) -> SysResult<SocketAddr> {
        Ok(SocketAddr::Netlink { pid: 0, groups: 0 })
    }

    #[inline]
    pub fn poll_event_gen(&self) -> u64 {
        self.rx_wait.current_seq()
    }

    pub fn subscribe_poll(&self, wq: &Arc<WaitQueue>) {
        self.rx_wait.subscribe(wq);
    }

    pub fn poll(&self, events: PollEvents) -> PollEvents {
        let inner = self.inner.lock();
        let mut ready = PollEvents::EMPTY;
        if !inner.rx_queue.is_empty() || inner.shut_rd {
            ready |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
        }
        if !inner.shut_wr {
            ready |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
        }
        if inner.shut_rd && inner.shut_wr {
            ready |= PollEvents::POLLHUP;
        }
        if inner.so_error != 0 {
            ready |= PollEvents::POLLERR;
        }
        let always = PollEvents::POLLERR | PollEvents::POLLHUP | PollEvents::POLLNVAL;
        ready & (events | always)
    }

    pub fn set_rcvbuf(&self, bytes: usize) {
        self.inner.lock().rcvbuf = bytes.clamp(4096, 4 * 1024 * 1024);
    }

    pub fn rcvbuf(&self) -> usize {
        self.inner.lock().rcvbuf
    }

    pub fn set_sndbuf(&self, bytes: usize) {
        self.inner.lock().sndbuf = bytes.clamp(4096, 4 * 1024 * 1024);
    }

    pub fn sndbuf(&self) -> usize {
        self.inner.lock().sndbuf
    }

    pub fn set_rcv_timeout(&self, ns: Option<u64>) {
        self.inner.lock().rcv_timeout_ns = ns;
    }

    pub fn rcv_timeout(&self) -> Option<u64> {
        self.inner.lock().rcv_timeout_ns
    }

    pub fn take_error(&self) -> i32 {
        let mut inner = self.inner.lock();
        let e = inner.so_error;
        inner.so_error = 0;
        e
    }
}

impl Drop for NetlinkSocket {
    fn drop(&mut self) {
        let ptr = self as *const NetlinkSocket;
        let mut subs = NETLINK_UEVENT_SUBSCRIBERS.lock();
        subs.retain(|w| w.strong_count() > 0 && w.as_ptr() != ptr);
    }
}
