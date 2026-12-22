//! Dual-stack IPv4 & IPv6 UDP (RFC 768) codec, sharded port table, and UDP sockets.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;
use core::sync::atomic::{AtomicU16, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{Ipv4Addr, Ipv6Addr, SockDomain, SocketAddr};
use r20_core::sync::{CachePadded, IrqSpinLock, LockRank, PollEvents, WaitQueue};

use crate::ipv4::{
    self, transport_checksum_v4, transport_checksum_v6, IPPROTO_UDP, IPV4_DEFAULT_TTL,
};
use crate::ipv6::{self, IPV6_DEFAULT_HOP_LIMIT};
use crate::socket::{
    NetStack, MSG_DONTWAIT, MSG_PEEK, MSG_TRUNC, SHUT_RD, SHUT_RDWR, SHUT_WR,
};
use crate::{IpAddr, NetWaitQueue};

/// UDP header length in bytes.
pub const UDP_HEADER_LEN: usize = 8;
/// Maximum IPv4 UDP payload size (65535 - 20 IPv4 - 8 UDP).
pub const UDP_MAX_PAYLOAD: usize = 65507;
/// Default per-socket receive buffer limit (256 KiB).
pub const UDP_DEFAULT_RCVBUF: usize = 256 * 1024;
/// Default per-socket send buffer metadata (256 KiB).
pub const UDP_DEFAULT_SNDBUF: usize = 256 * 1024;
/// Maximum queued datagrams per UDP socket.
pub const UDP_MAX_RX_DATAGRAMS: usize = 256;

/// Ephemeral port range (IANA / RFC 6335).
pub const EPHEMERAL_PORT_START: u16 = 49152;
pub const EPHEMERAL_PORT_END: u16 = 65535;
const EPHEMERAL_PORT_SPAN: u16 = EPHEMERAL_PORT_END - EPHEMERAL_PORT_START + 1;

const UDP_SHARDS: usize = 16;

/// Decoded 8-byte UDP header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct UdpHeader {
    pub src_port: u16,
    pub dst_port: u16,
    pub length: u16,
    pub checksum: u16,
}

impl UdpHeader {
    #[inline]
    pub const fn new(src_port: u16, dst_port: u16, payload_len: u16) -> Self {
        Self {
            src_port,
            dst_port,
            length: (UDP_HEADER_LEN as u16).saturating_add(payload_len),
            checksum: 0,
        }
    }

    /// Parse a UDP datagram header and payload slice.
    pub fn parse(buf: &[u8]) -> Option<(Self, &[u8])> {
        if buf.len() < UDP_HEADER_LEN {
            return None;
        }
        let src_port = u16::from_be_bytes([buf[0], buf[1]]);
        let dst_port = u16::from_be_bytes([buf[2], buf[3]]);
        let length = u16::from_be_bytes([buf[4], buf[5]]) as usize;
        let checksum = u16::from_be_bytes([buf[6], buf[7]]);
        if length < UDP_HEADER_LEN || length > buf.len() {
            return None;
        }
        let hdr = Self {
            src_port,
            dst_port,
            length: length as u16,
            checksum,
        };
        Some((hdr, &buf[UDP_HEADER_LEN..length]))
    }

    /// Verify UDP checksum over an IPv4 packet (`checksum == 0` is optional per RFC 768).
    pub fn verify_v4(src: Ipv4Addr, dst: Ipv4Addr, udp_bytes: &[u8]) -> bool {
        if udp_bytes.len() < UDP_HEADER_LEN {
            return false;
        }
        let csum = u16::from_be_bytes([udp_bytes[6], udp_bytes[7]]);
        if csum == 0 {
            return true;
        }
        transport_checksum_v4(src, dst, IPPROTO_UDP, udp_bytes) == 0
    }

    /// Verify UDP checksum over an IPv6 packet (`checksum == 0` is illegal per RFC 8200).
    pub fn verify_v6(src: Ipv6Addr, dst: Ipv6Addr, udp_bytes: &[u8]) -> bool {
        if udp_bytes.len() < UDP_HEADER_LEN {
            return false;
        }
        let csum = u16::from_be_bytes([udp_bytes[6], udp_bytes[7]]);
        if csum == 0 {
            return false;
        }
        transport_checksum_v6(src, dst, IPPROTO_UDP, udp_bytes) == 0
    }

    /// Write a UDP segment (header + payload + checksum) directly into pre-allocated `out` slice.
    #[inline]
    pub fn write_v4_into(
        out: &mut [u8],
        src: Ipv4Addr,
        dst: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
    ) {
        let total = UDP_HEADER_LEN + payload.len();
        out[0..2].copy_from_slice(&src_port.to_be_bytes());
        out[2..4].copy_from_slice(&dst_port.to_be_bytes());
        out[4..6].copy_from_slice(&(total as u16).to_be_bytes());
        out[6..8].copy_from_slice(&0u16.to_be_bytes());
        out[UDP_HEADER_LEN..total].copy_from_slice(payload);
        let mut csum = transport_checksum_v4(src, dst, IPPROTO_UDP, &out[..total]);
        if csum == 0 {
            csum = 0xffff;
        }
        out[6..8].copy_from_slice(&csum.to_be_bytes());
    }

    /// Write an IPv6 UDP segment (header + payload + mandatory checksum) directly into `out`.
    #[inline]
    pub fn write_v6_into(
        out: &mut [u8],
        src: Ipv6Addr,
        dst: Ipv6Addr,
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
    ) {
        let total = UDP_HEADER_LEN + payload.len();
        out[0..2].copy_from_slice(&src_port.to_be_bytes());
        out[2..4].copy_from_slice(&dst_port.to_be_bytes());
        out[4..6].copy_from_slice(&(total as u16).to_be_bytes());
        out[6..8].copy_from_slice(&0u16.to_be_bytes());
        out[UDP_HEADER_LEN..total].copy_from_slice(payload);
        let mut csum = transport_checksum_v6(src, dst, IPPROTO_UDP, &out[..total]);
        if csum == 0 {
            csum = 0xffff;
        }
        out[6..8].copy_from_slice(&csum.to_be_bytes());
    }

    /// Build a UDP segment (header + payload) with valid IPv4 pseudo-header checksum.
    pub fn build_v4(
        src: Ipv4Addr,
        dst: Ipv4Addr,
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
    ) -> Vec<u8> {
        let total = UDP_HEADER_LEN + payload.len();
        let mut buf = vec![0u8; total];
        Self::write_v4_into(&mut buf, src, dst, src_port, dst_port, payload);
        buf
    }

    /// Build a UDP segment (header + payload) with mandatory IPv6 pseudo-header checksum.
    pub fn build_v6(
        src: Ipv6Addr,
        dst: Ipv6Addr,
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
    ) -> Vec<u8> {
        let total = UDP_HEADER_LEN + payload.len();
        let mut buf = vec![0u8; total];
        Self::write_v6_into(&mut buf, src, dst, src_port, dst_port, payload);
        buf
    }
}

struct UdpBinding {
    local_ip: IpAddr,
    local_port: u16,
    peer: Option<(IpAddr, u16)>,
    reuse_addr: bool,
    v6only: bool,
    sock: Weak<UdpSocket>,
}

/// Sharded lock-light UDP port binding table.
pub struct UdpTable {
    shards: [CachePadded<IrqSpinLock<Vec<UdpBinding>>>; UDP_SHARDS],
    next_ephemeral: AtomicU16,
}

impl UdpTable {
    pub fn new() -> Self {
        Self {
            shards: core::array::from_fn(|_| {
                CachePadded::new(IrqSpinLock::with_rank(Vec::new(), LockRank::Socket))
            }),
            next_ephemeral: AtomicU16::new(0),
        }
    }

    #[inline]
    fn shard_idx(port: u16) -> usize {
        (port as usize) % UDP_SHARDS
    }

    fn bind_exact(
        &self,
        local_ip: IpAddr,
        port: u16,
        reuse_addr: bool,
        v6only: bool,
        sock: &Arc<UdpSocket>,
    ) -> SysResult<()> {
        let mut shard = self.shards[Self::shard_idx(port)].lock();
        // Prune dead weak bindings opportunistically.
        shard.retain(|b| b.sock.strong_count() > 0);

        for b in shard.iter() {
            if b.local_port != port {
                continue;
            }
            if Arc::ptr_eq(
                &match b.sock.upgrade() {
                    Some(s) => s,
                    None => continue,
                },
                sock,
            ) {
                continue;
            }
            let conflict = addrs_conflict(b.local_ip, b.v6only, local_ip, v6only);
            if conflict && !(reuse_addr && b.reuse_addr) {
                return Err(Errno::EADDRINUSE);
            }
        }

        shard.push(UdpBinding {
            local_ip,
            local_port: port,
            peer: None,
            reuse_addr,
            v6only,
            sock: Arc::downgrade(sock),
        });
        Ok(())
    }

    fn bind_ephemeral(
        &self,
        local_ip: IpAddr,
        reuse_addr: bool,
        v6only: bool,
        sock: &Arc<UdpSocket>,
    ) -> SysResult<u16> {
        let start = self.next_ephemeral.fetch_add(1, Ordering::Relaxed) % EPHEMERAL_PORT_SPAN;
        for offset in 0..EPHEMERAL_PORT_SPAN {
            let port = EPHEMERAL_PORT_START + ((start.wrapping_add(offset)) % EPHEMERAL_PORT_SPAN);
            match self.bind_exact(local_ip, port, reuse_addr, v6only, sock) {
                Ok(()) => return Ok(port),
                Err(Errno::EADDRINUSE) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(Errno::EADDRNOTAVAIL)
    }

    fn update_peer(
        &self,
        port: u16,
        sock: &Arc<UdpSocket>,
        local_ip: Option<IpAddr>,
        peer: Option<(IpAddr, u16)>,
    ) {
        if port == 0 {
            return;
        }
        let mut shard = self.shards[Self::shard_idx(port)].lock();
        for b in shard.iter_mut() {
            if b.local_port == port {
                if let Some(s) = b.sock.upgrade() {
                    if Arc::ptr_eq(&s, sock) {
                        if let Some(lip) = local_ip {
                            b.local_ip = lip;
                        }
                        b.peer = peer;
                        return;
                    }
                }
            }
        }
    }

    fn update_flags(&self, port: u16, sock: &Arc<UdpSocket>, reuse_addr: bool, v6only: bool) {
        if port == 0 {
            return;
        }
        let mut shard = self.shards[Self::shard_idx(port)].lock();
        for b in shard.iter_mut() {
            if b.local_port == port {
                if let Some(s) = b.sock.upgrade() {
                    if Arc::ptr_eq(&s, sock) {
                        b.reuse_addr = reuse_addr;
                        b.v6only = v6only;
                        return;
                    }
                }
            }
        }
    }

    fn unbind(&self, port: u16, sock_ptr: *const UdpSocket) {
        if port == 0 {
            return;
        }
        let mut shard = self.shards[Self::shard_idx(port)].lock();
        shard.retain(|b| {
            if b.sock.strong_count() == 0 {
                return false;
            }
            if b.local_port == port && b.sock.as_ptr() == sock_ptr {
                return false;
            }
            true
        });
    }

    /// Direct zero-allocation loopback UDP delivery (bypasses L3/L4 header serialize/parse/checksum).
    pub fn deliver_direct(
        &self,
        src_ip: IpAddr,
        src_port: u16,
        dst_ip: IpAddr,
        dst_port: u16,
        payload: &[u8],
    ) -> bool {
        let target: Option<Arc<UdpSocket>> = {
            let mut shard = self.shards[Self::shard_idx(dst_port)].lock();
            shard.retain(|b| b.sock.strong_count() > 0);
            let mut best: Option<(u8, Arc<UdpSocket>)> = None;
            for b in shard.iter() {
                if b.local_port != dst_port {
                    continue;
                }
                let Some(score) = match_score(b, src_ip, src_port, dst_ip) else {
                    continue;
                };
                if let Some(sock) = b.sock.upgrade() {
                    if best.as_ref().map_or(true, |(s, _)| score > *s) {
                        best = Some((score, sock));
                    }
                }
            }
            best.map(|(_, s)| s)
        };

        if let Some(sock) = target {
            sock.enqueue_rx(src_ip, src_port, payload);
            true
        } else {
            false
        }
    }

    /// Propagate an ICMP Destination Unreachable error onto any matching connected UDP socket.
    pub fn deliver_icmp_error(
        &self,
        local_ip: IpAddr,
        local_port: u16,
        remote_ip: IpAddr,
        remote_port: u16,
        err: Errno,
    ) {
        let mut targets: Vec<Arc<UdpSocket>> = Vec::new();
        {
            let mut shard = self.shards[Self::shard_idx(local_port)].lock();
            shard.retain(|b| b.sock.strong_count() > 0);
            for b in shard.iter() {
                if b.local_port != local_port {
                    continue;
                }
                let Some((p_ip, p_port)) = b.peer else {
                    continue;
                };
                if p_port != remote_port {
                    continue;
                }
                let peer_match = match (p_ip, remote_ip) {
                    (IpAddr::V4(a), IpAddr::V4(b)) => a == b,
                    (IpAddr::V6(a), IpAddr::V6(b)) => a == b,
                    (IpAddr::V6(a), IpAddr::V4(b)) => ipv6::to_ipv4_mapped(a) == Some(b),
                    _ => false,
                };
                let local_match = match (b.local_ip, local_ip) {
                    (IpAddr::V4(a), IpAddr::V4(b)) => a.is_unspecified() || a == b,
                    (IpAddr::V6(a), IpAddr::V6(b)) => a.is_unspecified() || a == b,
                    (IpAddr::V6(a), IpAddr::V4(b)) => {
                        !b.is_unspecified() && (a.is_unspecified() || ipv6::to_ipv4_mapped(a) == Some(b))
                    }
                    _ => false,
                };
                if peer_match && local_match {
                    if let Some(s) = b.sock.upgrade() {
                        targets.push(s);
                    }
                }
            }
        }
        for sock in targets {
            sock.set_async_error(err);
        }
    }

    /// Format Linux-compatible `/proc/net/udp` snapshot of bound IPv4 UDP sockets.
    pub fn proc_summary(&self) -> String {
        let mut out = String::from(
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode ref pointer drops\n",
        );
        let mut sl = 0usize;
        for shard_lock in &self.shards {
            let entries: Vec<(Ipv4Addr, u16, Ipv4Addr, u16, u8, Arc<UdpSocket>)> = {
                let shard = shard_lock.lock();
                let mut tmp = Vec::new();
                for b in shard.iter() {
                    let Some(s) = b.sock.upgrade() else {
                        continue;
                    };
                    let lip = match b.local_ip {
                        IpAddr::V4(v4) => v4,
                        IpAddr::V6(v6) => match ipv6::to_ipv4_mapped(v6) {
                            Some(v4) => v4,
                            None => continue,
                        },
                    };
                    let (rip, rport, st) = match b.peer {
                        Some((IpAddr::V4(v4), p)) => (v4, p, 1u8),
                        Some((IpAddr::V6(v6), p)) => match ipv6::to_ipv4_mapped(v6) {
                            Some(v4) => (v4, p, 1u8),
                            None => continue,
                        },
                        None => (Ipv4Addr::UNSPECIFIED, 0, 7u8),
                    };
                    tmp.push((lip, b.local_port, rip, rport, st, s));
                }
                tmp
            };
            for (lip, lport, rip, rport, st, s) in entries {
                let rx_bytes = s.inner.lock().rx_bytes;
                let l_hex = u32::from_le_bytes(lip.0);
                let r_hex = u32::from_le_bytes(rip.0);
                let _ = writeln!(
                    out,
                    "{sl:4}: {l_hex:08X}:{lport:04X} {r_hex:08X}:{rport:04X} {st:02X} 00000000:{rx_bytes:08X} 00:00000000 00000000     0        0 0 2 0000000000000000 0"
                );
                sl += 1;
            }
        }
        out
    }

    /// Deliver an incoming UDP packet (`src_ip`, `dst_ip`, `udp_bytes`) to the best matching socket.
    /// Returns `true` if delivered to a bound socket, `false` if no listener matched.
    pub fn deliver(&self, src_ip: IpAddr, dst_ip: IpAddr, udp_bytes: &[u8]) -> bool {
        let Some((hdr, payload)) = UdpHeader::parse(udp_bytes) else {
            return false;
        };
        let valid = match (src_ip, dst_ip) {
            (IpAddr::V4(s), IpAddr::V4(d)) => UdpHeader::verify_v4(s, d, udp_bytes),
            (IpAddr::V6(s), IpAddr::V6(d)) => UdpHeader::verify_v6(s, d, udp_bytes),
            _ => false,
        };
        if !valid {
            return false;
        }
        self.deliver_direct(src_ip, hdr.src_port, dst_ip, hdr.dst_port, payload)
    }

    /// Fast-path UDP delivery skipping software checksum verification when hardware already validated it.
    pub fn deliver_fast(
        &self,
        src_ip: IpAddr,
        dst_ip: IpAddr,
        udp_bytes: &[u8],
        skip_csum: bool,
    ) -> bool {
        if !skip_csum {
            return self.deliver(src_ip, dst_ip, udp_bytes);
        }
        let Some((hdr, payload)) = UdpHeader::parse(udp_bytes) else {
            return false;
        };
        self.deliver_direct(src_ip, hdr.src_port, dst_ip, hdr.dst_port, payload)
    }
}

impl Default for UdpTable {
    fn default() -> Self {
        Self::new()
    }
}

fn addrs_conflict(a: IpAddr, a_v6only: bool, b: IpAddr, b_v6only: bool) -> bool {
    match (a, b) {
        (IpAddr::V4(x), IpAddr::V4(y)) => x == y || x.is_unspecified() || y.is_unspecified(),
        (IpAddr::V6(x), IpAddr::V6(y)) => x == y || x.is_unspecified() || y.is_unspecified(),
        (IpAddr::V6(v6), IpAddr::V4(_)) => v6.is_unspecified() && !a_v6only,
        (IpAddr::V4(_), IpAddr::V6(v6)) => v6.is_unspecified() && !b_v6only,
    }
}

fn match_score(b: &UdpBinding, src_ip: IpAddr, src_port: u16, dst_ip: IpAddr) -> Option<u8> {
    // Check local address match.
    let ip_score: u8 = match (b.local_ip, dst_ip) {
        (IpAddr::V4(l), IpAddr::V4(d)) => {
            if l == d {
                2
            } else if l.is_unspecified() {
                1
            } else {
                return None;
            }
        }
        (IpAddr::V6(l), IpAddr::V6(d)) => {
            if l == d {
                2
            } else if l.is_unspecified() {
                1
            } else {
                return None;
            }
        }
        (IpAddr::V6(l), IpAddr::V4(d)) => {
            if b.v6only {
                return None;
            }
            if l.is_unspecified() {
                1
            } else if ipv6::to_ipv4_mapped(l) == Some(d) {
                2
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Check connected peer filter if socket is connected.
    let peer_score: u8 = match b.peer {
        None => 0,
        Some((p_ip, p_port)) => {
            let ip_ok = match (p_ip, src_ip) {
                (IpAddr::V4(x), IpAddr::V4(y)) => x == y,
                (IpAddr::V6(x), IpAddr::V6(y)) => x == y,
                (IpAddr::V6(x), IpAddr::V4(y)) => ipv6::to_ipv4_mapped(x) == Some(y),
                _ => false,
            };
            if ip_ok && p_port == src_port {
                4
            } else {
                return None;
            }
        }
    };

    Some(ip_score + peer_score)
}

const UDP_INLINE_CAP: usize = 128;

/// Small-buffer-optimized UDP datagram payload (zero heap alloc for <= 128 B packets).
enum UdpPayload {
    Inline([u8; UDP_INLINE_CAP], u8),
    Heap(Vec<u8>),
}

impl UdpPayload {
    #[inline]
    fn from_slice(data: &[u8]) -> Self {
        if data.len() <= UDP_INLINE_CAP {
            let mut buf = [0u8; UDP_INLINE_CAP];
            buf[..data.len()].copy_from_slice(data);
            Self::Inline(buf, data.len() as u8)
        } else {
            Self::Heap(data.to_vec())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline(buf, len) => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline(_, len) => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }
}

struct UdpDatagram {
    src_ip: IpAddr,
    src_port: u16,
    data: UdpPayload,
}

struct UdpInner {
    local_ip: IpAddr,
    local_port: u16,
    bound: bool,
    peer: Option<(IpAddr, u16)>,
    rx_queue: VecDeque<UdpDatagram>,
    rx_bytes: usize,
    rcvbuf: usize,
    sndbuf: usize,
    reuse_addr: bool,
    broadcast: bool,
    v6only: bool,
    ttl: u8,
    ip_tos: u8,
    shut_rd: bool,
    shut_wr: bool,
    so_error: i32,
    rcv_timeout_ns: Option<u64>,
    last_tx_loopback: bool,
}

/// Dual-stack IPv4/IPv6 UDP socket.
pub struct UdpSocket {
    domain: SockDomain,
    stack: Weak<NetStack>,
    inner: IrqSpinLock<UdpInner>,
    rx_wait: NetWaitQueue,
}

impl UdpSocket {
    pub fn new(domain: SockDomain, stack: &Arc<NetStack>) -> Arc<Self> {
        let local_ip = match domain {
            SockDomain::Inet => IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            _ => IpAddr::V6(Ipv6Addr::UNSPECIFIED),
        };
        Arc::new(Self {
            domain,
            stack: Arc::downgrade(stack),
            inner: IrqSpinLock::with_rank(
                UdpInner {
                    local_ip,
                    local_port: 0,
                    bound: false,
                    peer: None,
                    rx_queue: VecDeque::new(),
                    rx_bytes: 0,
                    rcvbuf: UDP_DEFAULT_RCVBUF,
                    sndbuf: UDP_DEFAULT_SNDBUF,
                    reuse_addr: false,
                    broadcast: false,
                    v6only: false,
                    ttl: match domain {
                        SockDomain::Inet => IPV4_DEFAULT_TTL,
                        _ => IPV6_DEFAULT_HOP_LIMIT,
                    },
                    ip_tos: 0,
                    shut_rd: false,
                    shut_wr: false,
                    so_error: 0,
                    rcv_timeout_ns: None,
                    last_tx_loopback: false,
                },
                LockRank::Socket,
            ),
            rx_wait: NetWaitQueue::new(),
        })
    }

    #[inline]
    pub fn domain(&self) -> SockDomain {
        self.domain
    }

    fn normalize_addr(&self, addr: &SocketAddr) -> SysResult<(IpAddr, u16)> {
        match (self.domain, addr) {
            (SockDomain::Inet, SocketAddr::V4(ip, port)) => Ok((IpAddr::V4(*ip), *port)),
            (SockDomain::Inet6, SocketAddr::V6(ip, port)) => Ok((IpAddr::V6(*ip), *port)),
            (SockDomain::Inet6, SocketAddr::V4(ip, port)) => {
                if self.inner.lock().v6only {
                    return Err(Errno::EAFNOSUPPORT);
                }
                Ok((IpAddr::V6(ipv6::from_ipv4_mapped(*ip)), *port))
            }
            _ => Err(Errno::EAFNOSUPPORT),
        }
    }

    fn format_addr(&self, ip: IpAddr, port: u16) -> SocketAddr {
        match (self.domain, ip) {
            (SockDomain::Inet, IpAddr::V4(v4)) => SocketAddr::V4(v4, port),
            (SockDomain::Inet6, IpAddr::V6(v6)) => SocketAddr::V6(v6, port),
            (SockDomain::Inet6, IpAddr::V4(v4)) => {
                SocketAddr::V6(ipv6::from_ipv4_mapped(v4), port)
            }
            (SockDomain::Inet, IpAddr::V6(v6)) => match ipv6::to_ipv4_mapped(v6) {
                Some(v4) => SocketAddr::V4(v4, port),
                None => SocketAddr::V6(v6, port),
            },
            _ => ip.to_socket_addr(port),
        }
    }

    /// Enqueue a received datagram (called from `UdpTable::deliver` without shard lock held).
    pub(crate) fn enqueue_rx(&self, src_ip: IpAddr, src_port: u16, payload: &[u8]) {
        {
            let mut inner = self.inner.lock();
            if inner.shut_rd {
                return;
            }
            if inner.rx_queue.len() >= UDP_MAX_RX_DATAGRAMS
                || (inner.rx_bytes + payload.len() > inner.rcvbuf && !inner.rx_queue.is_empty())
            {
                return;
            }
            inner.rx_bytes += payload.len();
            inner.rx_queue.push_back(UdpDatagram {
                src_ip,
                src_port,
                data: UdpPayload::from_slice(payload),
            });
        }
        self.rx_wait.wake_all();
    }

    /// Deliver an asynchronous socket error (e.g. ICMP Port Unreachable -> `ECONNREFUSED`).
    pub(crate) fn set_async_error(&self, err: Errno) {
        {
            let mut inner = self.inner.lock();
            inner.so_error = err.as_i32();
        }
        self.rx_wait.wake_all();
    }

    /// Number of bytes in the next queued UDP datagram (Linux `FIONREAD` / `SIOCINQ` semantics).
    pub fn readable_bytes(&self) -> usize {
        self.inner
            .lock()
            .rx_queue
            .front()
            .map(|d| d.data.len())
            .unwrap_or(0)
    }

    pub fn bind(self: &Arc<Self>, addr: &SocketAddr) -> SysResult<()> {
        let (local_ip, req_port) = self.normalize_addr(addr)?;
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;

        let (reuse_addr, v6only) = {
            let inner = self.inner.lock();
            if inner.bound {
                return Err(Errno::EINVAL);
            }
            (inner.reuse_addr, inner.v6only)
        };

        let assigned_port = if req_port == 0 {
            stack
                .udp_table()
                .bind_ephemeral(local_ip, reuse_addr, v6only, self)?
        } else {
            stack
                .udp_table()
                .bind_exact(local_ip, req_port, reuse_addr, v6only, self)?;
            req_port
        };

        let mut inner = self.inner.lock();
        if inner.bound {
            drop(inner);
            stack.udp_table().unbind(assigned_port, Arc::as_ptr(self));
            return Err(Errno::EINVAL);
        }
        inner.local_ip = local_ip;
        inner.local_port = assigned_port;
        inner.bound = true;
        Ok(())
    }

    fn ensure_bound(self: &Arc<Self>, stack: &Arc<NetStack>) -> SysResult<(IpAddr, u16)> {
        {
            let inner = self.inner.lock();
            if inner.bound {
                return Ok((inner.local_ip, inner.local_port));
            }
        }
        let (local_ip, reuse_addr, v6only) = {
            let inner = self.inner.lock();
            (inner.local_ip, inner.reuse_addr, inner.v6only)
        };
        let port = stack
            .udp_table()
            .bind_ephemeral(local_ip, reuse_addr, v6only, self)?;
        let mut inner = self.inner.lock();
        if inner.bound {
            let res = (inner.local_ip, inner.local_port);
            drop(inner);
            stack.udp_table().unbind(port, Arc::as_ptr(self));
            return Ok(res);
        }
        inner.local_port = port;
        inner.bound = true;
        Ok((inner.local_ip, port))
    }

    pub fn connect(self: &Arc<Self>, addr: &SocketAddr) -> SysResult<()> {
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;
        if matches!(addr, SocketAddr::Unspecified) {
            let port = {
                let mut inner = self.inner.lock();
                inner.peer = None;
                inner.local_port
            };
            stack.udp_table().update_peer(port, self, None, None);
            return Ok(());
        }

        let (peer_ip, peer_port) = self.normalize_addr(addr)?;
        let cfg = stack.config();

        // Check global IPv6 reachability upfront so `musl`/`curl` fall back to IPv4 immediately.
        if let IpAddr::V6(v6) = peer_ip {
            if ipv6::to_ipv4_mapped(v6).is_none()
                && matches!(ipv6::route_ipv6(v6, &cfg), ipv6::Ipv6Route::Unreachable)
            {
                return Err(Errno::ENETUNREACH);
            }
        }

        let (_, local_port) = self.ensure_bound(&stack)?;

        // Bind route-selected source IP when local address was unspecified (`0.0.0.0` / `::`),
        // matching Linux `connect(2)` so `getsockname()` reports `10.0.2.15:<port>`.
        let updated_local_ip = {
            let mut inner = self.inner.lock();
            let new_local = if inner.local_ip.is_unspecified() {
                let src = match peer_ip {
                    IpAddr::V4(dst_v4) => IpAddr::V4(cfg.select_src_ipv4(dst_v4)),
                    IpAddr::V6(dst_v6) => {
                        if let Some(dst_v4) = ipv6::to_ipv4_mapped(dst_v6) {
                            IpAddr::V6(ipv6::from_ipv4_mapped(cfg.select_src_ipv4(dst_v4)))
                        } else {
                            IpAddr::V6(cfg.select_src_ipv6(dst_v6))
                        }
                    }
                };
                inner.local_ip = src;
                Some(src)
            } else {
                None
            };
            inner.peer = Some((peer_ip, peer_port));
            new_local
        };
        stack
            .udp_table()
            .update_peer(local_port, self, updated_local_ip, Some((peer_ip, peer_port)));
        Ok(())
    }

    pub fn sendto(
        self: &Arc<Self>,
        buf: &[u8],
        _flags: u32,
        dest: Option<&SocketAddr>,
    ) -> SysResult<usize> {
        if buf.len() > UDP_MAX_PAYLOAD {
            return Err(Errno::EMSGSIZE);
        }
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;

        let (dst_ip, dst_port, ttl, broadcast) = if let Some(a) = dest {
            let (dip, dport) = self.normalize_addr(a)?;
            let mut inner = self.inner.lock();
            if inner.shut_wr {
                return Err(Errno::EPIPE);
            }
            inner.last_tx_loopback = dip.is_loopback();
            (dip, dport, inner.ttl, inner.broadcast)
        } else {
            let mut inner = self.inner.lock();
            if inner.shut_wr {
                return Err(Errno::EPIPE);
            }
            let (dip, dport) = inner.peer.ok_or(Errno::EDESTADDRREQ)?;
            inner.last_tx_loopback = dip.is_loopback();
            (dip, dport, inner.ttl, inner.broadcast)
        };

        self.sendto_resolved(&stack, dst_ip, dst_port, ttl, broadcast, buf)
    }

    fn sendto_resolved(
        self: &Arc<Self>,
        stack: &Arc<NetStack>,
        dst_ip: IpAddr,
        dst_port: u16,
        ttl: u8,
        _broadcast: bool,
        buf: &[u8],
    ) -> SysResult<usize> {
        if dst_port == 0 {
            return Err(Errno::EINVAL);
        }
        let (local_ip, src_port) = self.ensure_bound(stack)?;
        let fast_lo = stack.loopback().fast_path_allowed();

        // Handle IPv4 or IPv4-mapped IPv6 destination vs native IPv6 destination.
        match dst_ip {
            IpAddr::V4(dst_v4) => {
                if dst_v4.is_loopback() && fast_lo {
                    let src_v4 = match local_ip {
                        IpAddr::V4(l) if !l.is_unspecified() => l,
                        _ => Ipv4Addr::LOCALHOST,
                    };
                    stack.udp_table().deliver_direct(
                        IpAddr::V4(src_v4),
                        src_port,
                        IpAddr::V4(dst_v4),
                        dst_port,
                        buf,
                    );
                    return Ok(buf.len());
                }
                let cfg = stack.config();
                let src_v4 = match local_ip {
                    IpAddr::V4(l) if !l.is_unspecified() => l,
                    _ => cfg.select_src_ipv4(dst_v4),
                };
                let pkt = ipv4::build_packet_with(
                    src_v4,
                    dst_v4,
                    IPPROTO_UDP,
                    ttl,
                    UDP_HEADER_LEN + buf.len(),
                    |out| UdpHeader::write_v4_into(out, src_v4, dst_v4, src_port, dst_port, buf),
                );
                stack.send_ipv4_packet(dst_v4, pkt)?;
                Ok(buf.len())
            }
            IpAddr::V6(dst_v6) => {
                if let Some(dst_v4) = ipv6::to_ipv4_mapped(dst_v6) {
                    if dst_v4.is_loopback() && fast_lo {
                        let src_v4 = match local_ip {
                            IpAddr::V6(l) => ipv6::to_ipv4_mapped(l)
                                .filter(|v| !v.is_unspecified())
                                .unwrap_or(Ipv4Addr::LOCALHOST),
                            IpAddr::V4(l) if !l.is_unspecified() => l,
                            _ => Ipv4Addr::LOCALHOST,
                        };
                        stack.udp_table().deliver_direct(
                            IpAddr::V4(src_v4),
                            src_port,
                            IpAddr::V4(dst_v4),
                            dst_port,
                            buf,
                        );
                        return Ok(buf.len());
                    }
                    let cfg = stack.config();
                    let src_v4 = match local_ip {
                        IpAddr::V6(l) => ipv6::to_ipv4_mapped(l)
                            .filter(|v| !v.is_unspecified())
                            .unwrap_or_else(|| cfg.select_src_ipv4(dst_v4)),
                        IpAddr::V4(l) if !l.is_unspecified() => l,
                        _ => cfg.select_src_ipv4(dst_v4),
                    };
                    let pkt = ipv4::build_packet_with(
                        src_v4,
                        dst_v4,
                        IPPROTO_UDP,
                        ttl,
                        UDP_HEADER_LEN + buf.len(),
                        |out| {
                            UdpHeader::write_v4_into(out, src_v4, dst_v4, src_port, dst_port, buf)
                        },
                    );
                    stack.send_ipv4_packet(dst_v4, pkt)?;
                } else {
                    if dst_v6.is_loopback() && fast_lo {
                        let src_v6 = match local_ip {
                            IpAddr::V6(l) if !l.is_unspecified() => l,
                            _ => Ipv6Addr::LOCALHOST,
                        };
                        stack.udp_table().deliver_direct(
                            IpAddr::V6(src_v6),
                            src_port,
                            IpAddr::V6(dst_v6),
                            dst_port,
                            buf,
                        );
                        return Ok(buf.len());
                    }
                    let cfg = stack.config();
                    if matches!(ipv6::route_ipv6(dst_v6, &cfg), ipv6::Ipv6Route::Unreachable) {
                        return Err(Errno::ENETUNREACH);
                    }
                    let src_v6 = match local_ip {
                        IpAddr::V6(l) if !l.is_unspecified() => l,
                        _ => cfg.select_src_ipv6(dst_v6),
                    };
                    let pkt = ipv6::build_packet_with(
                        src_v6,
                        dst_v6,
                        IPPROTO_UDP,
                        ttl,
                        UDP_HEADER_LEN + buf.len(),
                        |out| {
                            UdpHeader::write_v6_into(out, src_v6, dst_v6, src_port, dst_port, buf)
                        },
                    );
                    stack.send_ipv6_packet(dst_v6, pkt)?;
                }
                Ok(buf.len())
            }
        }
    }

    pub fn recvfrom(
        self: &Arc<Self>,
        buf: &mut [u8],
        flags: u32,
        nonblock: bool,
    ) -> SysResult<(usize, SocketAddr)> {
        let stack = self.stack.upgrade();
        if let Some(ref st) = stack {
            st.drain_loopback();
        }
        let dontwait = nonblock || (flags & MSG_DONTWAIT) != 0;
        let peek = (flags & MSG_PEEK) != 0;
        let trunc = (flags & MSG_TRUNC) != 0;

        loop {
            let (timeout_ns, poll_nics) = {
                let mut inner = self.inner.lock();
                if peek {
                    if let Some(dgram) = inner.rx_queue.front() {
                        let full_len = dgram.data.len();
                        let copy_len = full_len.min(buf.len());
                        buf[..copy_len].copy_from_slice(&dgram.data.as_slice()[..copy_len]);
                        let ret_len = if trunc { full_len } else { copy_len };
                        let addr = self.format_addr(dgram.src_ip, dgram.src_port);
                        return Ok((ret_len, addr));
                    }
                } else if let Some(dgram) = inner.rx_queue.pop_front() {
                    let full_len = dgram.data.len();
                    inner.rx_bytes = inner.rx_bytes.saturating_sub(full_len);
                    let copy_len = full_len.min(buf.len());
                    buf[..copy_len].copy_from_slice(&dgram.data.as_slice()[..copy_len]);
                    let ret_len = if trunc { full_len } else { copy_len };
                    let addr = self.format_addr(dgram.src_ip, dgram.src_port);
                    return Ok((ret_len, addr));
                }
                if inner.so_error != 0 {
                    let err = inner.so_error;
                    inner.so_error = 0;
                    if let Some(e) = Errno::from_i32(err) {
                        return Err(e);
                    }
                }
                if inner.shut_rd {
                    return Ok((0, SocketAddr::Unspecified));
                }
                if dontwait {
                    return Err(Errno::EAGAIN);
                }
                let lo_only = inner.local_ip.is_loopback()
                    || inner
                        .peer
                        .map_or(inner.last_tx_loopback, |(ip, _)| ip.is_loopback());
                let need_nic = !lo_only
                    && stack.as_ref().map_or(false, |s| s.has_external_devices());
                (inner.rcv_timeout_ns, need_nic)
            };

            let st_ref = stack.clone();
            self.rx_wait.wait_until_with(
                || {
                    let inner = self.inner.lock();
                    !inner.rx_queue.is_empty() || inner.shut_rd || inner.so_error != 0
                },
                || {
                    if let Some(ref st) = st_ref {
                        if poll_nics {
                            st.poll_devices();
                        } else {
                            st.drain_loopback();
                        }
                    }
                },
                timeout_ns,
                poll_nics,
            )?;
        }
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
        Ok(self.format_addr(inner.local_ip, inner.local_port))
    }

    pub fn getpeername(&self) -> SysResult<SocketAddr> {
        let inner = self.inner.lock();
        let (ip, port) = inner.peer.ok_or(Errno::ENOTCONN)?;
        Ok(self.format_addr(ip, port))
    }

    #[inline]
    pub fn poll_event_gen(&self) -> u64 {
        self.rx_wait.current_seq()
    }

    pub fn subscribe_poll(&self, wq: &Arc<WaitQueue>) {
        self.rx_wait.subscribe(wq);
    }

    pub fn poll(&self, events: PollEvents) -> PollEvents {
        let eval = |inner: &UdpInner| -> PollEvents {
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
        };
        let (initial, lo_only) = {
            let inner = self.inner.lock();
            let lo = inner.local_ip.is_loopback()
                || inner.peer.map_or(false, |(ip, _)| ip.is_loopback());
            (eval(&inner), lo)
        };
        if !initial.is_empty() {
            return initial;
        }
        if let Some(st) = self.stack.upgrade() {
            if !lo_only && st.has_external_devices() {
                st.poll_devices_throttled();
            } else {
                st.drain_loopback();
            }
        }
        let inner = self.inner.lock();
        eval(&inner)
    }

    // --- Socket option helpers ---

    pub fn set_reuse_addr(self: &Arc<Self>, val: bool) {
        let (port, v6only) = {
            let mut inner = self.inner.lock();
            inner.reuse_addr = val;
            (inner.local_port, inner.v6only)
        };
        if let Some(st) = self.stack.upgrade() {
            st.udp_table().update_flags(port, self, val, v6only);
        }
    }

    pub fn reuse_addr(&self) -> bool {
        self.inner.lock().reuse_addr
    }

    pub fn set_broadcast(&self, val: bool) {
        self.inner.lock().broadcast = val;
    }

    pub fn broadcast(&self) -> bool {
        self.inner.lock().broadcast
    }

    pub fn set_v6only(self: &Arc<Self>, val: bool) {
        let (port, reuse) = {
            let mut inner = self.inner.lock();
            inner.v6only = val;
            (inner.local_port, inner.reuse_addr)
        };
        if let Some(st) = self.stack.upgrade() {
            st.udp_table().update_flags(port, self, reuse, val);
        }
    }

    pub fn v6only(&self) -> bool {
        self.inner.lock().v6only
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

    pub fn set_ttl(&self, ttl: u8) {
        self.inner.lock().ttl = ttl.max(1);
    }

    pub fn ttl(&self) -> u8 {
        self.inner.lock().ttl
    }

    pub fn set_ip_tos(&self, tos: u8) {
        self.inner.lock().ip_tos = tos;
    }

    pub fn ip_tos(&self) -> u8 {
        self.inner.lock().ip_tos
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

impl Drop for UdpSocket {
    fn drop(&mut self) {
        let port = self.inner.lock().local_port;
        if port != 0 {
            if let Some(stack) = self.stack.upgrade() {
                stack.udp_table().unbind(port, self as *const UdpSocket);
            }
        }
    }
}
