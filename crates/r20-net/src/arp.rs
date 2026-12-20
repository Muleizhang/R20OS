//! ARP (RFC 826) packet codec, bounded neighbor cache, and pending TX queue.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use r20_core::net_iface::Ipv4Addr;
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::eth::{self, MacAddr, ETH_P_ARP};

/// ARP packet size for Ethernet/IPv4.
pub const ARP_PACKET_LEN: usize = 28;
/// Hardware type: Ethernet (1).
pub const ARP_HTYPE_ETHERNET: u16 = 1;
/// Protocol type: IPv4 (0x0800).
pub const ARP_PTYPE_IPV4: u16 = 0x0800;
/// Ethernet MAC length.
pub const ARP_HLEN_ETHERNET: u8 = 6;
/// IPv4 address length.
pub const ARP_PLEN_IPV4: u8 = 4;
/// ARP operation: Request.
pub const ARP_OP_REQUEST: u16 = 1;
/// ARP operation: Reply.
pub const ARP_OP_REPLY: u16 = 2;

/// Default ARP cache entry lifetime (60 seconds in nanoseconds).
pub const ARP_ENTRY_TTL_NS: u64 = 60_000_000_000;
/// Pending packet timeout before dropping unresolved packets (10 seconds).
pub const ARP_PENDING_TTL_NS: u64 = 10_000_000_000;
/// Minimum interval between repeated ARP requests for the same target IP (250 ms).
pub const ARP_REQUEST_MIN_INTERVAL_NS: u64 = 250_000_000;
/// Maximum queued IPv4 packets per unresolved target IP.
pub const ARP_MAX_PENDING_PER_IP: usize = 64;
/// Maximum number of ARP cache entries.
pub const ARP_MAX_ENTRIES: usize = 256;

/// Decoded Ethernet/IPv4 ARP packet.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ArpPacket {
    pub htype: u16,
    pub ptype: u16,
    pub hlen: u8,
    pub plen: u8,
    pub oper: u16,
    pub sha: MacAddr,
    pub spa: Ipv4Addr,
    pub tha: MacAddr,
    pub tpa: Ipv4Addr,
}

impl ArpPacket {
    /// Construct an ARP Request asking "who has `target_ip`? tell `src_ip`/`src_mac`".
    #[inline]
    pub const fn request(src_mac: MacAddr, src_ip: Ipv4Addr, target_ip: Ipv4Addr) -> Self {
        Self {
            htype: ARP_HTYPE_ETHERNET,
            ptype: ARP_PTYPE_IPV4,
            hlen: ARP_HLEN_ETHERNET,
            plen: ARP_PLEN_IPV4,
            oper: ARP_OP_REQUEST,
            sha: src_mac,
            spa: src_ip,
            tha: MacAddr::ZERO,
            tpa: target_ip,
        }
    }

    /// Construct an ARP Reply telling `dst_ip`/`dst_mac` that `src_ip` is at `src_mac`.
    #[inline]
    pub const fn reply(
        src_mac: MacAddr,
        src_ip: Ipv4Addr,
        dst_mac: MacAddr,
        dst_ip: Ipv4Addr,
    ) -> Self {
        Self {
            htype: ARP_HTYPE_ETHERNET,
            ptype: ARP_PTYPE_IPV4,
            hlen: ARP_HLEN_ETHERNET,
            plen: ARP_PLEN_IPV4,
            oper: ARP_OP_REPLY,
            sha: src_mac,
            spa: src_ip,
            tha: dst_mac,
            tpa: dst_ip,
        }
    }

    /// Parse an Ethernet/IPv4 ARP packet from `buf`.
    pub fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < ARP_PACKET_LEN {
            return None;
        }
        let htype = u16::from_be_bytes([buf[0], buf[1]]);
        let ptype = u16::from_be_bytes([buf[2], buf[3]]);
        let hlen = buf[4];
        let plen = buf[5];
        let oper = u16::from_be_bytes([buf[6], buf[7]]);
        if htype != ARP_HTYPE_ETHERNET
            || ptype != ARP_PTYPE_IPV4
            || hlen != ARP_HLEN_ETHERNET
            || plen != ARP_PLEN_IPV4
        {
            return None;
        }
        let mut sha = [0u8; 6];
        let mut spa = [0u8; 4];
        let mut tha = [0u8; 6];
        let mut tpa = [0u8; 4];
        sha.copy_from_slice(&buf[8..14]);
        spa.copy_from_slice(&buf[14..18]);
        tha.copy_from_slice(&buf[18..24]);
        tpa.copy_from_slice(&buf[24..28]);
        Some(Self {
            htype,
            ptype,
            hlen,
            plen,
            oper,
            sha: MacAddr(sha),
            spa: Ipv4Addr(spa),
            tha: MacAddr(tha),
            tpa: Ipv4Addr(tpa),
        })
    }

    /// Encode this ARP packet into `buf`, returning `ARP_PACKET_LEN`.
    pub fn encode(&self, buf: &mut [u8]) -> Option<usize> {
        if buf.len() < ARP_PACKET_LEN {
            return None;
        }
        buf[0..2].copy_from_slice(&self.htype.to_be_bytes());
        buf[2..4].copy_from_slice(&self.ptype.to_be_bytes());
        buf[4] = self.hlen;
        buf[5] = self.plen;
        buf[6..8].copy_from_slice(&self.oper.to_be_bytes());
        buf[8..14].copy_from_slice(&self.sha.0);
        buf[14..18].copy_from_slice(&self.spa.0);
        buf[18..24].copy_from_slice(&self.tha.0);
        buf[24..28].copy_from_slice(&self.tpa.0);
        Some(ARP_PACKET_LEN)
    }

    /// Encode into a freshly allocated `Vec<u8>`.
    pub fn to_vec(&self) -> Vec<u8> {
        let mut out = vec![0u8; ARP_PACKET_LEN];
        self.encode(&mut out);
        out
    }

    /// Build a complete Ethernet frame wrapping this ARP packet.
    pub fn to_eth_frame(&self) -> Vec<u8> {
        let dst = if self.oper == ARP_OP_REQUEST {
            MacAddr::BROADCAST
        } else {
            self.tha
        };
        let payload = self.to_vec();
        eth::build_frame(dst, self.sha, ETH_P_ARP, &payload)
    }
}

#[derive(Copy, Clone, Debug)]
struct ArpEntry {
    mac: MacAddr,
    updated_ns: u64,
    permanent: bool,
}

struct PendingArpQueue {
    created_ns: u64,
    last_request_ns: u64,
    packets: VecDeque<Vec<u8>>,
}

struct ArpCacheInner {
    entries: BTreeMap<Ipv4Addr, ArpEntry>,
    pending: BTreeMap<Ipv4Addr, PendingArpQueue>,
}

/// Outcome of handling an incoming ARP packet.
pub struct ArpRxAction {
    /// Optional Ethernet frame carrying an ARP Reply to transmit immediately.
    pub reply_frame: Option<Vec<u8>>,
    /// Any previously queued IPv4 packets now resolved to `(dst_mac, ipv4_packet)`.
    pub flushed_packets: Vec<(MacAddr, Vec<u8>)>,
}

/// Thread-safe ARP cache and pending resolution queue.
pub struct ArpCache {
    inner: IrqSpinLock<ArpCacheInner>,
    pending_count: AtomicUsize,
}

impl ArpCache {
    pub const fn new() -> Self {
        Self {
            inner: IrqSpinLock::with_rank(
                ArpCacheInner {
                    entries: BTreeMap::new(),
                    pending: BTreeMap::new(),
                },
                LockRank::Socket,
            ),
            pending_count: AtomicUsize::new(0),
        }
    }

    /// Lock-free check whether any IPv4 packets are awaiting ARP resolution.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) > 0
    }

    /// Look up a cached MAC address for `ip` if still fresh at `now_ns`.
    pub fn lookup(&self, ip: Ipv4Addr, now_ns: u64) -> Option<MacAddr> {
        if ip == Ipv4Addr::BROADCAST {
            return Some(MacAddr::BROADCAST);
        }
        let inner = self.inner.lock();
        let entry = inner.entries.get(&ip)?;
        if entry.permanent || now_ns.saturating_sub(entry.updated_ns) <= ARP_ENTRY_TTL_NS {
            Some(entry.mac)
        } else {
            None
        }
    }

    /// Insert or refresh an ARP entry and drain any packets waiting for `ip`.
    pub fn insert(&self, ip: Ipv4Addr, mac: MacAddr, now_ns: u64) -> Vec<Vec<u8>> {
        self.insert_with_flags(ip, mac, now_ns, false)
    }

    /// Insert a static/permanent ARP entry (never expires).
    pub fn insert_static(&self, ip: Ipv4Addr, mac: MacAddr, now_ns: u64) -> Vec<Vec<u8>> {
        self.insert_with_flags(ip, mac, now_ns, true)
    }

    fn insert_with_flags(
        &self,
        ip: Ipv4Addr,
        mac: MacAddr,
        now_ns: u64,
        permanent: bool,
    ) -> Vec<Vec<u8>> {
        if ip.is_unspecified() || mac.is_zero() {
            return Vec::new();
        }
        let mut inner = self.inner.lock();
        if inner.entries.len() >= ARP_MAX_ENTRIES && !inner.entries.contains_key(&ip) {
            // Evict oldest non-permanent entry.
            if let Some((&oldest_ip, _)) = inner
                .entries
                .iter()
                .filter(|(_, e)| !e.permanent)
                .min_by_key(|(_, e)| e.updated_ns)
            {
                inner.entries.remove(&oldest_ip);
            }
        }
        inner.entries.insert(
            ip,
            ArpEntry {
                mac,
                updated_ns: now_ns,
                permanent,
            },
        );
        let drained = match inner.pending.remove(&ip) {
            Some(q) => q.packets.into_iter().collect(),
            None => Vec::new(),
        };
        self.pending_count.store(inner.pending.len(), Ordering::Release);
        drained
    }

    /// Queue an IPv4 packet waiting for ARP resolution of `next_hop`.
    /// Returns `true` if the caller should send an ARP Request now.
    pub fn enqueue_pending(&self, next_hop: Ipv4Addr, ipv4_pkt: Vec<u8>, now_ns: u64) -> bool {
        let mut inner = self.inner.lock();
        let entry = inner.pending.entry(next_hop).or_insert_with(|| PendingArpQueue {
            created_ns: now_ns,
            last_request_ns: 0,
            packets: VecDeque::new(),
        });
        if entry.packets.len() >= ARP_MAX_PENDING_PER_IP {
            entry.packets.pop_front();
        }
        entry.packets.push_back(ipv4_pkt);
        let need_req = if entry.last_request_ns == 0
            || now_ns.saturating_sub(entry.last_request_ns) >= ARP_REQUEST_MIN_INTERVAL_NS
        {
            entry.last_request_ns = now_ns;
            true
        } else {
            false
        };
        self.pending_count.store(inner.pending.len(), Ordering::Release);
        need_req
    }

    /// Process an incoming ARP packet, updating the cache and producing any reply/flushed packets.
    pub fn handle_packet(
        &self,
        pkt: &ArpPacket,
        local_ip: Ipv4Addr,
        local_mac: MacAddr,
        now_ns: u64,
    ) -> ArpRxAction {
        let mut flushed = Vec::new();
        if !pkt.spa.is_unspecified() && pkt.sha.is_unicast() {
            let drained = self.insert(pkt.spa, pkt.sha, now_ns);
            for ip_pkt in drained {
                flushed.push((pkt.sha, ip_pkt));
            }
        }

        let reply_frame = if pkt.oper == ARP_OP_REQUEST && pkt.tpa == local_ip {
            let rep = ArpPacket::reply(local_mac, local_ip, pkt.sha, pkt.spa);
            Some(rep.to_eth_frame())
        } else {
            None
        };

        ArpRxAction {
            reply_frame,
            flushed_packets: flushed,
        }
    }

    /// Collect unresolved target IPs with pending packets whose ARP request interval has elapsed,
    /// updating `last_request_ns` so `poll_devices()` actively retries ARP resolution every 250 ms.
    pub fn collect_retry_targets(&self, now_ns: u64) -> Vec<Ipv4Addr> {
        let mut inner = self.inner.lock();
        let mut targets = Vec::new();
        for (&ip, q) in inner.pending.iter_mut() {
            if q.packets.is_empty() {
                continue;
            }
            if q.last_request_ns == 0
                || now_ns.saturating_sub(q.last_request_ns) >= ARP_REQUEST_MIN_INTERVAL_NS
            {
                q.last_request_ns = now_ns;
                targets.push(ip);
            }
        }
        targets
    }

    /// Expire stale ARP entries and timed-out pending queues.
    pub fn expire(&self, now_ns: u64) {
        let mut inner = self.inner.lock();
        inner.entries.retain(|_, e| {
            e.permanent || now_ns.saturating_sub(e.updated_ns) <= ARP_ENTRY_TTL_NS
        });
        inner
            .pending
            .retain(|_, q| now_ns.saturating_sub(q.created_ns) <= ARP_PENDING_TTL_NS);
        self.pending_count.store(inner.pending.len(), Ordering::Release);
    }

    /// Return current number of cached entries.
    pub fn len(&self) -> usize {
        self.inner.lock().entries.len()
    }

    /// Return whether cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for ArpCache {
    fn default() -> Self {
        Self::new()
    }
}
