//! IPv4 (RFC 791) header codec, RFC 1071 internet checksums, and IPv4 routing.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU16, Ordering};

use r20_core::net_iface::{Ipv4Addr, Ipv6Addr};
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::eth::InterfaceConfig;

/// Minimum IPv4 header length in bytes (IHL = 5).
pub const IPV4_HEADER_MIN_LEN: usize = 20;
/// Default IPv4 TTL.
pub const IPV4_DEFAULT_TTL: u8 = 64;
/// Don't Fragment flag bit in `flags_frag`.
pub const IPV4_FLAG_DF: u16 = 0x4000;
/// More Fragments flag bit in `flags_frag`.
pub const IPV4_FLAG_MF: u16 = 0x2000;
/// Fragment offset mask (in 8-byte units).
pub const IPV4_FRAG_OFFSET_MASK: u16 = 0x1fff;

/// IP protocol number: ICMPv4.
pub const IPPROTO_ICMP: u8 = 1;
/// IP protocol number: TCP.
pub const IPPROTO_TCP: u8 = 6;
/// IP protocol number: UDP.
pub const IPPROTO_UDP: u8 = 17;
/// IP protocol number: ICMPv6.
pub const IPPROTO_ICMPV6: u8 = 58;

static IPV4_ID_COUNTER: AtomicU16 = AtomicU16::new(1);

/// Allocate the next IPv4 packet identification number.
#[inline]
pub fn next_ipv4_id() -> u16 {
    IPV4_ID_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Accumulate 16-bit big-endian words from `data` into a 32-bit one's-complement sum
/// using native 64-bit word folding (32 bytes/iter, zero `unsafe`).
#[inline]
pub fn checksum_add(sum: u32, data: &[u8]) -> u32 {
    #[cfg(target_endian = "little")]
    {
        // One's-complement summation is invariant under 16-bit lane byte-swapping;
        // accumulate native little-endian 32-bit halves in u64, fold once, then swap to BE.
        let mut le_acc: u64 = 0;
        let mut chunks32 = data.chunks_exact(32);
        for c in &mut chunks32 {
            let w0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            let w1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
            let w2 = u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
            let w3 = u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
            le_acc += (w0 & 0xffff_ffff) + (w0 >> 32);
            le_acc += (w1 & 0xffff_ffff) + (w1 >> 32);
            le_acc += (w2 & 0xffff_ffff) + (w2 >> 32);
            le_acc += (w3 & 0xffff_ffff) + (w3 >> 32);
        }
        let mut chunks8 = chunks32.remainder().chunks_exact(8);
        for c in &mut chunks8 {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            le_acc += (w & 0xffff_ffff) + (w >> 32);
        }
        let mut pairs = chunks8.remainder().chunks_exact(2);
        for pair in &mut pairs {
            le_acc += u16::from_le_bytes([pair[0], pair[1]]) as u64;
        }
        if let Some(&b) = pairs.remainder().first() {
            le_acc += b as u64;
        }
        while (le_acc >> 16) != 0 {
            le_acc = (le_acc & 0xffff) + (le_acc >> 16);
        }
        let mut acc = (sum as u64) + ((le_acc as u16).swap_bytes() as u64);
        while (acc >> 32) != 0 {
            acc = (acc & 0xffff_ffff) + (acc >> 32);
        }
        acc as u32
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut acc = sum as u64;
        let mut pairs = data.chunks_exact(2);
        for pair in &mut pairs {
            acc += u16::from_be_bytes([pair[0], pair[1]]) as u64;
        }
        if let Some(&b) = pairs.remainder().first() {
            acc += (b as u64) << 8;
        }
        while (acc >> 32) != 0 {
            acc = (acc & 0xffff_ffff) + (acc >> 32);
        }
        acc as u32
    }
}

/// Fold a 32-bit one's-complement accumulator into a 16-bit RFC 1071 checksum.
#[inline]
pub fn checksum_finalize(mut sum: u32) -> u16 {
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

/// Compute the standard RFC 1071 16-bit Internet checksum over `data`.
#[inline]
pub fn internet_checksum(data: &[u8]) -> u16 {
    checksum_finalize(checksum_add(0, data))
}

/// Compute the partial one's-complement sum for an IPv4 transport pseudo-header.
#[inline]
pub fn ipv4_pseudo_sum(src: Ipv4Addr, dst: Ipv4Addr, protocol: u8, length: u16) -> u32 {
    let mut sum: u32 = 0;
    sum = sum.wrapping_add(u16::from_be_bytes([src.0[0], src.0[1]]) as u32);
    sum = sum.wrapping_add(u16::from_be_bytes([src.0[2], src.0[3]]) as u32);
    sum = sum.wrapping_add(u16::from_be_bytes([dst.0[0], dst.0[1]]) as u32);
    sum = sum.wrapping_add(u16::from_be_bytes([dst.0[2], dst.0[3]]) as u32);
    sum = sum.wrapping_add(protocol as u32);
    sum = sum.wrapping_add(length as u32);
    sum
}

/// Compute the partial one's-complement sum for an IPv6 upper-layer pseudo-header (RFC 8200).
#[inline]
pub fn ipv6_pseudo_sum(src: Ipv6Addr, dst: Ipv6Addr, next_header: u8, length: u32) -> u32 {
    let mut sum: u32 = 0;
    sum = checksum_add(sum, &src.0);
    sum = checksum_add(sum, &dst.0);
    sum = sum.wrapping_add(length >> 16);
    sum = sum.wrapping_add(length & 0xffff);
    sum = sum.wrapping_add(next_header as u32);
    sum
}

/// Compute the IPv4 upper-layer (TCP/UDP) checksum over `segment` (with checksum field zeroed).
#[inline]
pub fn transport_checksum_v4(src: Ipv4Addr, dst: Ipv4Addr, protocol: u8, segment: &[u8]) -> u16 {
    let sum = ipv4_pseudo_sum(src, dst, protocol, segment.len() as u16);
    checksum_finalize(checksum_add(sum, segment))
}

/// Compute the IPv6 upper-layer (TCP/UDP/ICMPv6) checksum over `segment` (with checksum field zeroed).
#[inline]
pub fn transport_checksum_v6(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    segment: &[u8],
) -> u16 {
    let sum = ipv6_pseudo_sum(src, dst, next_header, segment.len() as u32);
    checksum_finalize(checksum_add(sum, segment))
}

/// Decoded IPv4 packet header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Ipv4Header {
    pub ihl: u8,
    pub dscp_ecn: u8,
    pub total_len: u16,
    pub identification: u16,
    pub flags_frag: u16,
    pub ttl: u8,
    pub protocol: u8,
    pub checksum: u16,
    pub src: Ipv4Addr,
    pub dst: Ipv4Addr,
}

impl Ipv4Header {
    /// Construct a standard 20-byte IPv4 header.
    #[inline]
    pub const fn new(
        src: Ipv4Addr,
        dst: Ipv4Addr,
        protocol: u8,
        ttl: u8,
        identification: u16,
        payload_len: u16,
    ) -> Self {
        Self {
            ihl: 5,
            dscp_ecn: 0,
            total_len: (IPV4_HEADER_MIN_LEN as u16).saturating_add(payload_len),
            identification,
            flags_frag: IPV4_FLAG_DF,
            ttl,
            protocol,
            checksum: 0,
            src,
            dst,
        }
    }

    #[inline]
    pub const fn header_len(&self) -> usize {
        (self.ihl as usize) * 4
    }

    #[inline]
    pub const fn is_fragmented(&self) -> bool {
        (self.flags_frag & (IPV4_FLAG_MF | IPV4_FRAG_OFFSET_MASK)) != 0
    }

    /// Parse and validate an IPv4 packet, returning `(header, payload_slice)`.
    pub fn parse(buf: &[u8]) -> Option<(Self, &[u8])> {
        if buf.len() < IPV4_HEADER_MIN_LEN {
            return None;
        }
        let ver_ihl = buf[0];
        if (ver_ihl >> 4) != 4 {
            return None;
        }
        let ihl = ver_ihl & 0x0f;
        if ihl < 5 {
            return None;
        }
        let hdr_len = (ihl as usize) * 4;
        if buf.len() < hdr_len {
            return None;
        }
        let total_len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
        if total_len < hdr_len || total_len > buf.len() {
            return None;
        }
        // Verify IPv4 header checksum.
        if internet_checksum(&buf[..hdr_len]) != 0 {
            return None;
        }
        let hdr = Self {
            ihl,
            dscp_ecn: buf[1],
            total_len: total_len as u16,
            identification: u16::from_be_bytes([buf[4], buf[5]]),
            flags_frag: u16::from_be_bytes([buf[6], buf[7]]),
            ttl: buf[8],
            protocol: buf[9],
            checksum: u16::from_be_bytes([buf[10], buf[11]]),
            src: Ipv4Addr([buf[12], buf[13], buf[14], buf[15]]),
            dst: Ipv4Addr([buf[16], buf[17], buf[18], buf[19]]),
        };
        Some((hdr, &buf[hdr_len..total_len]))
    }

    /// Encode this 20-byte IPv4 header into `buf`, computing and storing the header checksum.
    pub fn encode(&self, buf: &mut [u8]) -> Option<usize> {
        if buf.len() < IPV4_HEADER_MIN_LEN {
            return None;
        }
        buf[0] = (4u8 << 4) | 5u8;
        buf[1] = self.dscp_ecn;
        buf[2..4].copy_from_slice(&self.total_len.to_be_bytes());
        buf[4..6].copy_from_slice(&self.identification.to_be_bytes());
        buf[6..8].copy_from_slice(&self.flags_frag.to_be_bytes());
        buf[8] = self.ttl;
        buf[9] = self.protocol;
        buf[10] = 0;
        buf[11] = 0;
        buf[12..16].copy_from_slice(&self.src.0);
        buf[16..20].copy_from_slice(&self.dst.0);
        let csum = internet_checksum(&buf[..IPV4_HEADER_MIN_LEN]);
        buf[10..12].copy_from_slice(&csum.to_be_bytes());
        Some(IPV4_HEADER_MIN_LEN)
    }
}

/// Build a complete IPv4 packet (20-byte header + payload).
pub fn build_packet(
    src: Ipv4Addr,
    dst: Ipv4Addr,
    protocol: u8,
    ttl: u8,
    payload: &[u8],
) -> Vec<u8> {
    build_packet_with(src, dst, protocol, ttl, payload.len(), |out| {
        out.copy_from_slice(payload);
    })
}

/// Single-allocation IPv4 packet builder: allocates `20 + payload_len` bytes once, encodes the
/// IPv4 header, and lets `write_payload` write the L4 header + payload directly in-place.
#[inline]
pub fn build_packet_with<F: FnOnce(&mut [u8])>(
    src: Ipv4Addr,
    dst: Ipv4Addr,
    protocol: u8,
    ttl: u8,
    payload_len: usize,
    write_payload: F,
) -> Vec<u8> {
    let total = IPV4_HEADER_MIN_LEN + payload_len;
    let mut pkt = vec![0u8; total];
    let hdr = Ipv4Header::new(src, dst, protocol, ttl, next_ipv4_id(), payload_len as u16);
    hdr.encode(&mut pkt[..IPV4_HEADER_MIN_LEN]);
    write_payload(&mut pkt[IPV4_HEADER_MIN_LEN..]);
    pkt
}

/// IPv4 next-hop routing decision.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Ipv4Route {
    /// Deliver locally via zero-copy loopback fast path.
    Loopback,
    /// Transmit directly on L2 Ethernet to `next_hop` (same subnet or broadcast).
    Direct(Ipv4Addr),
    /// Transmit via default gateway.
    Gateway(Ipv4Addr),
}

/// Route `dst` according to `cfg`.
#[inline]
pub fn route_ipv4(dst: Ipv4Addr, cfg: &InterfaceConfig) -> Ipv4Route {
    if cfg.is_local_ipv4(dst) {
        Ipv4Route::Loopback
    } else if dst == Ipv4Addr::BROADCAST || cfg.is_same_ipv4_subnet(dst) {
        Ipv4Route::Direct(dst)
    } else {
        Ipv4Route::Gateway(cfg.ipv4_gateway)
    }
}

// --- Bounded RFC 791/815 IPv4 Fragment Reassembly Cache ---

/// Maximum concurrent fragmented IPv4 datagrams tracked simultaneously.
pub const IPV4_FRAG_MAX_SLOTS: usize = 16;
/// Maximum fragments accepted per datagram (protects against tiny-fragment floods).
pub const IPV4_FRAG_MAX_FRAGS_PER_PKT: usize = 64;
/// Maximum reassembled IPv4 payload length (65535 - 20-byte base IPv4 header).
pub const IPV4_FRAG_MAX_PAYLOAD: usize = 65_535 - IPV4_HEADER_MIN_LEN;
/// Fragment reassembly timeout (15 seconds in nanoseconds).
pub const IPV4_FRAG_TTL_NS: u64 = 15_000_000_000;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct FragKey {
    src: Ipv4Addr,
    dst: Ipv4Addr,
    id: u16,
    protocol: u8,
}

struct FragSlot {
    first_hdr: Ipv4Header,
    created_ns: u64,
    total_payload_len: Option<usize>,
    frags: BTreeMap<usize, Vec<u8>>,
}

/// Thread-safe, bounded IPv4 fragment reassembly cache (handles >1472B EDNS0/DNSSEC UDP replies).
pub struct Ipv4FragReassembler {
    slots: IrqSpinLock<BTreeMap<FragKey, FragSlot>>,
}

impl Ipv4FragReassembler {
    pub const fn new() -> Self {
        Self {
            slots: IrqSpinLock::with_rank(BTreeMap::new(), LockRank::Socket),
        }
    }

    /// Insert an incoming IPv4 fragment. Returns `Some((reassembled_hdr, full_payload))` once
    /// all bytes from offset `0..total_payload_len` have been received contiguously.
    pub fn insert(
        &self,
        hdr: &Ipv4Header,
        payload: &[u8],
        now_ns: u64,
    ) -> Option<(Ipv4Header, Vec<u8>)> {
        let offset = ((hdr.flags_frag & IPV4_FRAG_OFFSET_MASK) as usize) * 8;
        let more_frags = (hdr.flags_frag & IPV4_FLAG_MF) != 0;
        let end = offset.checked_add(payload.len())?;
        if end > IPV4_FRAG_MAX_PAYLOAD || (more_frags && payload.is_empty()) {
            return None;
        }
        // RFC 791: non-final fragments must be a multiple of 8 bytes.
        if more_frags && (payload.len() % 8) != 0 {
            return None;
        }

        let key = FragKey {
            src: hdr.src,
            dst: hdr.dst,
            id: hdr.identification,
            protocol: hdr.protocol,
        };

        let mut slots = self.slots.lock();

        // Purge expired entry for same key if stale.
        if let Some(existing) = slots.get(&key) {
            if now_ns.saturating_sub(existing.created_ns) > IPV4_FRAG_TTL_NS {
                slots.remove(&key);
            }
        }

        // Evict oldest slot if at capacity.
        if !slots.contains_key(&key) && slots.len() >= IPV4_FRAG_MAX_SLOTS {
            if let Some(&oldest_key) = slots
                .iter()
                .min_by_key(|(_, s)| s.created_ns)
                .map(|(k, _)| k)
            {
                slots.remove(&oldest_key);
            }
        }

        let slot = slots.entry(key).or_insert_with(|| FragSlot {
            first_hdr: *hdr,
            created_ns: now_ns,
            total_payload_len: None,
            frags: BTreeMap::new(),
        });

        if offset == 0 {
            slot.first_hdr = *hdr;
        }
        if !more_frags {
            if let Some(prev_total) = slot.total_payload_len {
                if prev_total != end {
                    slots.remove(&key);
                    return None;
                }
            }
            slot.total_payload_len = Some(end);
        }

        if !slot.frags.contains_key(&offset) {
            if slot.frags.len() >= IPV4_FRAG_MAX_FRAGS_PER_PKT {
                return None;
            }
            slot.frags.insert(offset, payload.to_vec());
        } else if let Some(prev) = slot.frags.get_mut(&offset) {
            if payload.len() > prev.len() {
                *prev = payload.to_vec();
            }
        }

        let total_len = slot.total_payload_len?;

        // Check contiguous coverage from 0..total_len.
        let mut covered = 0usize;
        for (&off, data) in slot.frags.iter() {
            if off > covered {
                return None;
            }
            covered = covered.max(off.saturating_add(data.len()));
            if covered >= total_len {
                break;
            }
        }
        if covered < total_len {
            return None;
        }

        let completed = slots.remove(&key)?;
        drop(slots);

        let mut out = vec![0u8; total_len];
        for (off, data) in completed.frags {
            if off >= total_len {
                continue;
            }
            let copy_len = data.len().min(total_len - off);
            out[off..off + copy_len].copy_from_slice(&data[..copy_len]);
        }

        let mut reassembled_hdr = completed.first_hdr;
        reassembled_hdr.ihl = 5;
        reassembled_hdr.flags_frag = 0;
        reassembled_hdr.total_len = (IPV4_HEADER_MIN_LEN + total_len).min(u16::MAX as usize) as u16;
        Some((reassembled_hdr, out))
    }

    /// Expire timed-out incomplete fragment slots.
    pub fn expire(&self, now_ns: u64) {
        let mut slots = self.slots.lock();
        slots.retain(|_, s| now_ns.saturating_sub(s.created_ns) <= IPV4_FRAG_TTL_NS);
    }

    /// Return current number of in-flight incomplete fragmented datagrams.
    pub fn pending_count(&self) -> usize {
        self.slots.lock().len()
    }
}

impl Default for Ipv4FragReassembler {
    fn default() -> Self {
        Self::new()
    }
}
