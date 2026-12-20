//! IPv6 (RFC 8200) 40-byte header codec, address utilities, NDP neighbor cache, and IPv6 routing.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::vec;
use alloc::vec::Vec;

use r20_core::net_iface::{Ipv4Addr, Ipv6Addr};
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::eth::{InterfaceConfig, MacAddr};

/// Fixed IPv6 base header length in bytes.
pub const IPV6_HEADER_LEN: usize = 40;
/// Default IPv6 hop limit.
pub const IPV6_DEFAULT_HOP_LIMIT: u8 = 64;
/// Required hop limit for NDP Neighbor Discovery packets (RFC 4861).
pub const IPV6_NDP_HOP_LIMIT: u8 = 255;

/// IPv6 extension header next-header IDs skipped during basic parsing.
const IPV6_NH_HOP_BY_HOP: u8 = 0;
const IPV6_NH_ROUTING: u8 = 43;
const IPV6_NH_DEST_OPTS: u8 = 60;

/// IPv6 link-local All-Nodes multicast (`ff02::1`).
pub const ALL_NODES_MULTICAST: Ipv6Addr = Ipv6Addr([
    0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
]);
/// IPv6 link-local All-Routers multicast (`ff02::2`).
pub const ALL_ROUTERS_MULTICAST: Ipv6Addr = Ipv6Addr([
    0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
]);

/// NDP neighbor cache entry TTL (60 seconds in nanoseconds).
pub const NDP_ENTRY_TTL_NS: u64 = 60_000_000_000;
/// NDP pending packet timeout (10 seconds).
pub const NDP_PENDING_TTL_NS: u64 = 10_000_000_000;
/// Minimum interval between Neighbor Solicitations for the same target (1 second).
pub const NDP_NS_MIN_INTERVAL_NS: u64 = 1_000_000_000;
/// Maximum queued packets per unresolved IPv6 neighbor.
pub const NDP_MAX_PENDING_PER_IP: usize = 8;
/// Maximum entries in the NDP neighbor cache.
pub const NDP_MAX_ENTRIES: usize = 256;

/// Return `true` if `addr` is in `fe80::/10` (link-local unicast).
#[inline]
pub const fn is_link_local(addr: Ipv6Addr) -> bool {
    addr.0[0] == 0xfe && (addr.0[1] & 0xc0) == 0x80
}

/// Return `true` if `addr` is in `ff00::/8` (multicast).
#[inline]
pub const fn is_multicast(addr: Ipv6Addr) -> bool {
    addr.0[0] == 0xff
}

/// Return `true` if `addr` is an IPv4-mapped IPv6 address (`::ffff:a.b.c.d`).
#[inline]
pub const fn is_ipv4_mapped(addr: Ipv6Addr) -> bool {
    addr.0[0] == 0
        && addr.0[1] == 0
        && addr.0[2] == 0
        && addr.0[3] == 0
        && addr.0[4] == 0
        && addr.0[5] == 0
        && addr.0[6] == 0
        && addr.0[7] == 0
        && addr.0[8] == 0
        && addr.0[9] == 0
        && addr.0[10] == 0xff
        && addr.0[11] == 0xff
}

/// Construct an IPv4-mapped IPv6 address `::ffff:a.b.c.d`.
#[inline]
pub const fn from_ipv4_mapped(v4: Ipv4Addr) -> Ipv6Addr {
    Ipv6Addr([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, v4.0[0], v4.0[1], v4.0[2], v4.0[3],
    ])
}

/// Extract the IPv4 address from an IPv4-mapped IPv6 address (`::ffff:a.b.c.d`).
#[inline]
pub const fn to_ipv4_mapped(v6: Ipv6Addr) -> Option<Ipv4Addr> {
    if is_ipv4_mapped(v6) {
        Some(Ipv4Addr([v6.0[12], v6.0[13], v6.0[14], v6.0[15]]))
    } else {
        None
    }
}

/// Compute the solicited-node multicast address `ff02::1:ffXX:XXXX` for `target` (RFC 4291).
#[inline]
pub const fn solicited_node_multicast(target: Ipv6Addr) -> Ipv6Addr {
    Ipv6Addr([
        0xff,
        0x02,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0x01,
        0xff,
        target.0[13],
        target.0[14],
        target.0[15],
    ])
}

/// Check if `addr` shares the first `prefix_len` bits with `base`.
pub fn matches_prefix(addr: Ipv6Addr, base: Ipv6Addr, prefix_len: u8) -> bool {
    let bits = prefix_len.min(128) as usize;
    let full_bytes = bits / 8;
    if addr.0[..full_bytes] != base.0[..full_bytes] {
        return false;
    }
    let rem = bits % 8;
    if rem > 0 {
        let mask = !0u8 << (8 - rem);
        if (addr.0[full_bytes] & mask) != (base.0[full_bytes] & mask) {
            return false;
        }
    }
    true
}

/// Decoded 40-byte IPv6 base header (with `next_header` advanced past any basic extension headers).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Ipv6Header {
    pub traffic_class: u8,
    pub flow_label: u32,
    pub payload_len: u16,
    pub next_header: u8,
    pub hop_limit: u8,
    pub src: Ipv6Addr,
    pub dst: Ipv6Addr,
}

impl Ipv6Header {
    #[inline]
    pub const fn new(
        src: Ipv6Addr,
        dst: Ipv6Addr,
        next_header: u8,
        hop_limit: u8,
        payload_len: u16,
    ) -> Self {
        Self {
            traffic_class: 0,
            flow_label: 0,
            payload_len,
            next_header,
            hop_limit,
            src,
            dst,
        }
    }

    /// Parse a 40-byte IPv6 header (skipping standard Hop-by-Hop/Routing/DestOpts extension
    /// headers if present), returning `(header, upper_layer_payload)`.
    pub fn parse(buf: &[u8]) -> Option<(Self, &[u8])> {
        if buf.len() < IPV6_HEADER_LEN {
            return None;
        }
        let v_tc_fl = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if (v_tc_fl >> 28) != 6 {
            return None;
        }
        let traffic_class = ((v_tc_fl >> 20) & 0xff) as u8;
        let flow_label = v_tc_fl & 0x000f_ffff;
        let payload_len = u16::from_be_bytes([buf[4], buf[5]]) as usize;
        let mut next_header = buf[6];
        let hop_limit = buf[7];

        if buf.len() < IPV6_HEADER_LEN + payload_len {
            return None;
        }

        let mut src = [0u8; 16];
        let mut dst = [0u8; 16];
        src.copy_from_slice(&buf[8..24]);
        dst.copy_from_slice(&buf[24..40]);

        let mut offset = IPV6_HEADER_LEN;
        let end = IPV6_HEADER_LEN + payload_len;
        // Skip up to 4 basic IPv6 extension headers safely.
        for _ in 0..4 {
            match next_header {
                IPV6_NH_HOP_BY_HOP | IPV6_NH_ROUTING | IPV6_NH_DEST_OPTS => {
                    if offset + 2 > end {
                        return None;
                    }
                    let nh = buf[offset];
                    let ext_len = (buf[offset + 1] as usize + 1) * 8;
                    if offset + ext_len > end {
                        return None;
                    }
                    next_header = nh;
                    offset += ext_len;
                }
                _ => break,
            }
        }

        let hdr = Self {
            traffic_class,
            flow_label,
            payload_len: (end - offset) as u16,
            next_header,
            hop_limit,
            src: Ipv6Addr(src),
            dst: Ipv6Addr(dst),
        };
        Some((hdr, &buf[offset..end]))
    }

    /// Encode this 40-byte IPv6 header into `buf`.
    pub fn encode(&self, buf: &mut [u8]) -> Option<usize> {
        if buf.len() < IPV6_HEADER_LEN {
            return None;
        }
        let v_tc_fl = (6u32 << 28)
            | ((self.traffic_class as u32) << 20)
            | (self.flow_label & 0x000f_ffff);
        buf[0..4].copy_from_slice(&v_tc_fl.to_be_bytes());
        buf[4..6].copy_from_slice(&self.payload_len.to_be_bytes());
        buf[6] = self.next_header;
        buf[7] = self.hop_limit;
        buf[8..24].copy_from_slice(&self.src.0);
        buf[24..40].copy_from_slice(&self.dst.0);
        Some(IPV6_HEADER_LEN)
    }
}

/// Build a complete IPv6 packet (40-byte header + upper-layer payload).
pub fn build_packet(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    hop_limit: u8,
    payload: &[u8],
) -> Vec<u8> {
    build_packet_with(src, dst, next_header, hop_limit, payload.len(), |out| {
        out.copy_from_slice(payload);
    })
}

/// Single-allocation IPv6 packet builder: allocates `40 + payload_len` bytes once, encodes the
/// 40-byte IPv6 header, and lets `write_payload` populate the L4 header + payload directly in-place.
#[inline]
pub fn build_packet_with<F: FnOnce(&mut [u8])>(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    hop_limit: u8,
    payload_len: usize,
    write_payload: F,
) -> Vec<u8> {
    let mut pkt = vec![0u8; IPV6_HEADER_LEN + payload_len];
    let hdr = Ipv6Header::new(src, dst, next_header, hop_limit, payload_len as u16);
    hdr.encode(&mut pkt[..IPV6_HEADER_LEN]);
    write_payload(&mut pkt[IPV6_HEADER_LEN..]);
    pkt
}

/// IPv6 next-hop routing decision.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Ipv6Route {
    /// Deliver locally via zero-copy loopback fast path (`::1` or local IPv6 address).
    Loopback,
    /// Deliver directly to Ethernet multicast MAC (`33:33:...`).
    Multicast(MacAddr),
    /// On-link neighbor (link-local `fe80::/10` or same global prefix) requiring NDP resolution.
    Direct(Ipv6Addr),
    /// Off-link global destination routed via IPv6 default gateway.
    Gateway(Ipv6Addr),
    /// No global IPv6 route configured (e.g. QEMU SLIRP without global IPv6) -> `ENETUNREACH`.
    Unreachable,
}

/// Route an IPv6 destination `dst` according to `cfg`.
pub fn route_ipv6(dst: Ipv6Addr, cfg: &InterfaceConfig) -> Ipv6Route {
    if cfg.is_local_ipv6(dst) {
        return Ipv6Route::Loopback;
    }
    if is_multicast(dst) {
        return Ipv6Route::Multicast(MacAddr::from_ipv6_multicast(dst));
    }
    if is_link_local(dst) {
        return Ipv6Route::Direct(dst);
    }
    if let Some(g) = cfg.ipv6_global {
        if matches_prefix(dst, g, cfg.ipv6_prefix_len) {
            return Ipv6Route::Direct(dst);
        }
        if !cfg.ipv6_gateway.is_unspecified() {
            return Ipv6Route::Gateway(cfg.ipv6_gateway);
        }
    }
    Ipv6Route::Unreachable
}

#[derive(Copy, Clone, Debug)]
struct NdpEntry {
    mac: MacAddr,
    updated_ns: u64,
    permanent: bool,
}

struct PendingNdpQueue {
    created_ns: u64,
    last_ns_sent_ns: u64,
    packets: VecDeque<Vec<u8>>,
}

struct NdpCacheInner {
    entries: BTreeMap<Ipv6Addr, NdpEntry>,
    pending: BTreeMap<Ipv6Addr, PendingNdpQueue>,
}

/// Thread-safe IPv6 Neighbor Discovery (NDP) cache and pending TX queue.
pub struct NdpCache {
    inner: IrqSpinLock<NdpCacheInner>,
}

impl NdpCache {
    pub const fn new() -> Self {
        Self {
            inner: IrqSpinLock::with_rank(
                NdpCacheInner {
                    entries: BTreeMap::new(),
                    pending: BTreeMap::new(),
                },
                LockRank::Socket,
            ),
        }
    }

    /// Look up a cached MAC for IPv6 neighbor `ip`.
    pub fn lookup(&self, ip: Ipv6Addr, now_ns: u64) -> Option<MacAddr> {
        if is_multicast(ip) {
            return Some(MacAddr::from_ipv6_multicast(ip));
        }
        let inner = self.inner.lock();
        let entry = inner.entries.get(&ip)?;
        if entry.permanent || now_ns.saturating_sub(entry.updated_ns) <= NDP_ENTRY_TTL_NS {
            Some(entry.mac)
        } else {
            None
        }
    }

    /// Insert or refresh an NDP neighbor mapping and drain any pending IPv6 packets for `ip`.
    pub fn insert(&self, ip: Ipv6Addr, mac: MacAddr, now_ns: u64) -> Vec<Vec<u8>> {
        self.insert_with_flags(ip, mac, now_ns, false)
    }

    /// Insert a static/permanent NDP neighbor entry.
    pub fn insert_static(&self, ip: Ipv6Addr, mac: MacAddr, now_ns: u64) -> Vec<Vec<u8>> {
        self.insert_with_flags(ip, mac, now_ns, true)
    }

    fn insert_with_flags(
        &self,
        ip: Ipv6Addr,
        mac: MacAddr,
        now_ns: u64,
        permanent: bool,
    ) -> Vec<Vec<u8>> {
        if ip.is_unspecified() || is_multicast(ip) || mac.is_zero() {
            return Vec::new();
        }
        let mut inner = self.inner.lock();
        if inner.entries.len() >= NDP_MAX_ENTRIES && !inner.entries.contains_key(&ip) {
            if let Some((&oldest, _)) = inner
                .entries
                .iter()
                .filter(|(_, e)| !e.permanent)
                .min_by_key(|(_, e)| e.updated_ns)
            {
                inner.entries.remove(&oldest);
            }
        }
        inner.entries.insert(
            ip,
            NdpEntry {
                mac,
                updated_ns: now_ns,
                permanent,
            },
        );
        match inner.pending.remove(&ip) {
            Some(q) => q.packets.into_iter().collect(),
            None => Vec::new(),
        }
    }

    /// Queue an IPv6 packet awaiting NDP resolution for `next_hop`.
    /// Returns `true` if a Neighbor Solicitation should be sent now.
    pub fn enqueue_pending(&self, next_hop: Ipv6Addr, ipv6_pkt: Vec<u8>, now_ns: u64) -> bool {
        let mut inner = self.inner.lock();
        let entry = inner.pending.entry(next_hop).or_insert_with(|| PendingNdpQueue {
            created_ns: now_ns,
            last_ns_sent_ns: 0,
            packets: VecDeque::new(),
        });
        if entry.packets.len() >= NDP_MAX_PENDING_PER_IP {
            entry.packets.pop_front();
        }
        entry.packets.push_back(ipv6_pkt);
        if entry.last_ns_sent_ns == 0
            || now_ns.saturating_sub(entry.last_ns_sent_ns) >= NDP_NS_MIN_INTERVAL_NS
        {
            entry.last_ns_sent_ns = now_ns;
            true
        } else {
            false
        }
    }

    /// Expire stale neighbor cache entries and timed-out pending queues.
    pub fn expire(&self, now_ns: u64) {
        let mut inner = self.inner.lock();
        inner.entries.retain(|_, e| {
            e.permanent || now_ns.saturating_sub(e.updated_ns) <= NDP_ENTRY_TTL_NS
        });
        inner
            .pending
            .retain(|_, q| now_ns.saturating_sub(q.created_ns) <= NDP_PENDING_TTL_NS);
    }

    pub fn len(&self) -> usize {
        self.inner.lock().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for NdpCache {
    fn default() -> Self {
        Self::new()
    }
}
