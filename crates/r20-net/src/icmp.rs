//! ICMPv4 (RFC 792) Echo/DestUnreach and ICMPv6 (RFC 4443) Echo + NDP (RFC 4861) NS/NA codecs.

use alloc::vec;
use alloc::vec::Vec;

use r20_core::net_iface::{Ipv4Addr, Ipv6Addr};

use crate::eth::{InterfaceConfig, MacAddr};
use crate::ipv4::{
    self, internet_checksum, transport_checksum_v6, Ipv4Header, IPPROTO_ICMP, IPPROTO_ICMPV6,
    IPV4_DEFAULT_TTL,
};
use crate::ipv6::{
    self, Ipv6Header, NdpCache, ALL_NODES_MULTICAST, IPV6_DEFAULT_HOP_LIMIT, IPV6_NDP_HOP_LIMIT,
};

// --- ICMPv4 constants ---

pub const ICMPV4_HEADER_LEN: usize = 8;
pub const ICMPV4_ECHO_REPLY: u8 = 0;
pub const ICMPV4_DEST_UNREACH: u8 = 3;
pub const ICMPV4_ECHO_REQUEST: u8 = 8;
pub const ICMPV4_TIME_EXCEEDED: u8 = 11;
pub const ICMPV4_CODE_PORT_UNREACH: u8 = 3;

// --- ICMPv6 & NDP constants ---

pub const ICMPV6_HEADER_LEN: usize = 4;
pub const ICMPV6_ECHO_HEADER_LEN: usize = 8;
pub const ICMPV6_DEST_UNREACH: u8 = 1;
pub const ICMPV6_PACKET_TOO_BIG: u8 = 2;
pub const ICMPV6_TIME_EXCEEDED: u8 = 3;
pub const ICMPV6_ECHO_REQUEST: u8 = 128;
pub const ICMPV6_ECHO_REPLY: u8 = 129;
pub const ICMPV6_ROUTER_SOLICIT: u8 = 133;
pub const ICMPV6_ROUTER_ADVERT: u8 = 134;
pub const ICMPV6_NEIGHBOR_SOLICIT: u8 = 135;
pub const ICMPV6_NEIGHBOR_ADVERT: u8 = 136;

/// NDP Option: Source Link-Layer Address (1).
pub const NDP_OPT_SRC_LINK_ADDR: u8 = 1;
/// NDP Option: Target Link-Layer Address (2).
pub const NDP_OPT_TGT_LINK_ADDR: u8 = 2;

/// NDP Neighbor Advertisement flags.
pub const NDP_NA_FLAG_ROUTER: u32 = 0x8000_0000;
pub const NDP_NA_FLAG_SOLICITED: u32 = 0x4000_0000;
pub const NDP_NA_FLAG_OVERRIDE: u32 = 0x2000_0000;

/// Decoded ICMPv4 message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Icmpv4Packet {
    pub msg_type: u8,
    pub code: u8,
    pub checksum: u16,
    pub rest: [u8; 4],
    pub payload: Vec<u8>,
}

impl Icmpv4Packet {
    /// Construct an ICMPv4 Echo Request.
    pub fn echo_request(id: u16, seq: u16, data: &[u8]) -> Self {
        let mut rest = [0u8; 4];
        rest[0..2].copy_from_slice(&id.to_be_bytes());
        rest[2..4].copy_from_slice(&seq.to_be_bytes());
        Self {
            msg_type: ICMPV4_ECHO_REQUEST,
            code: 0,
            checksum: 0,
            rest,
            payload: data.to_vec(),
        }
    }

    /// Construct an ICMPv4 Echo Reply.
    pub fn echo_reply(id: u16, seq: u16, data: &[u8]) -> Self {
        let mut rest = [0u8; 4];
        rest[0..2].copy_from_slice(&id.to_be_bytes());
        rest[2..4].copy_from_slice(&seq.to_be_bytes());
        Self {
            msg_type: ICMPV4_ECHO_REPLY,
            code: 0,
            checksum: 0,
            rest,
            payload: data.to_vec(),
        }
    }

    /// Construct an ICMPv4 Destination Unreachable message quoting up to header + 8 bytes.
    pub fn dest_unreach(code: u8, orig_ipv4_pkt: &[u8]) -> Self {
        let quote_len = orig_ipv4_pkt.len().min(64);
        Self {
            msg_type: ICMPV4_DEST_UNREACH,
            code,
            checksum: 0,
            rest: [0; 4],
            payload: orig_ipv4_pkt[..quote_len].to_vec(),
        }
    }

    #[inline]
    pub fn echo_id(&self) -> u16 {
        u16::from_be_bytes([self.rest[0], self.rest[1]])
    }

    #[inline]
    pub fn echo_seq(&self) -> u16 {
        u16::from_be_bytes([self.rest[2], self.rest[3]])
    }

    /// Parse and validate checksum of an ICMPv4 packet.
    pub fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < ICMPV4_HEADER_LEN {
            return None;
        }
        if internet_checksum(buf) != 0 {
            return None;
        }
        let mut rest = [0u8; 4];
        rest.copy_from_slice(&buf[4..8]);
        Some(Self {
            msg_type: buf[0],
            code: buf[1],
            checksum: u16::from_be_bytes([buf[2], buf[3]]),
            rest,
            payload: buf[8..].to_vec(),
        })
    }

    /// Encode this ICMPv4 packet with freshly computed checksum.
    pub fn to_vec(&self) -> Vec<u8> {
        let mut out = vec![0u8; ICMPV4_HEADER_LEN + self.payload.len()];
        out[0] = self.msg_type;
        out[1] = self.code;
        out[2] = 0;
        out[3] = 0;
        out[4..8].copy_from_slice(&self.rest);
        out[8..].copy_from_slice(&self.payload);
        let csum = internet_checksum(&out);
        out[2..4].copy_from_slice(&csum.to_be_bytes());
        out
    }
}

/// Recorded ICMP Echo Reply metadata (useful for ping diagnostics & unit tests).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EchoReplyRecord {
    pub is_v6: bool,
    pub src_v4: Option<Ipv4Addr>,
    pub src_v6: Option<Ipv6Addr>,
    pub id: u16,
    pub seq: u16,
    pub payload: Vec<u8>,
}

/// Outcome of handling an incoming ICMPv4 packet.
pub enum Icmpv4Action {
    None,
    /// Complete IPv4 packet carrying an Echo Reply to transmit back to `dst`.
    SendIpv4 { dst: Ipv4Addr, packet: Vec<u8> },
    /// An Echo Reply was received for our host.
    EchoReply(EchoReplyRecord),
    /// An ICMPv4 Destination Unreachable quoting an original IPv4 + L4 port tuple.
    DestUnreach {
        code: u8,
        inner_proto: u8,
        orig_src: Ipv4Addr,
        orig_dst: Ipv4Addr,
        orig_src_port: u16,
        orig_dst_port: u16,
    },
}

/// Process an incoming ICMPv4 payload carried inside `hdr`.
pub fn handle_icmpv4(
    hdr: &Ipv4Header,
    icmp_data: &[u8],
    cfg: &InterfaceConfig,
) -> Icmpv4Action {
    let Some(pkt) = Icmpv4Packet::parse(icmp_data) else {
        return Icmpv4Action::None;
    };
    match pkt.msg_type {
        ICMPV4_ECHO_REQUEST if pkt.code == 0 => {
            let reply = Icmpv4Packet::echo_reply(pkt.echo_id(), pkt.echo_seq(), &pkt.payload);
            let reply_src = if cfg.is_local_ipv4(hdr.dst) {
                hdr.dst
            } else {
                cfg.select_src_ipv4(hdr.src)
            };
            let ip_pkt = ipv4::build_packet(
                reply_src,
                hdr.src,
                IPPROTO_ICMP,
                IPV4_DEFAULT_TTL,
                &reply.to_vec(),
            );
            Icmpv4Action::SendIpv4 {
                dst: hdr.src,
                packet: ip_pkt,
            }
        }
        ICMPV4_ECHO_REPLY if pkt.code == 0 => Icmpv4Action::EchoReply(EchoReplyRecord {
            is_v6: false,
            src_v4: Some(hdr.src),
            src_v6: None,
            id: pkt.echo_id(),
            seq: pkt.echo_seq(),
            payload: pkt.payload,
        }),
        ICMPV4_DEST_UNREACH => {
            // Quoted inner IPv4 header + at least 4 bytes of L4 header (src_port, dst_port).
            if pkt.payload.len() >= 24 && (pkt.payload[0] >> 4) == 4 {
                let ihl_len = ((pkt.payload[0] & 0x0f) as usize) * 4;
                if ihl_len >= 20 && pkt.payload.len() >= ihl_len + 4 {
                    let inner_proto = pkt.payload[9];
                    let orig_src = Ipv4Addr([
                        pkt.payload[12],
                        pkt.payload[13],
                        pkt.payload[14],
                        pkt.payload[15],
                    ]);
                    let orig_dst = Ipv4Addr([
                        pkt.payload[16],
                        pkt.payload[17],
                        pkt.payload[18],
                        pkt.payload[19],
                    ]);
                    let orig_src_port =
                        u16::from_be_bytes([pkt.payload[ihl_len], pkt.payload[ihl_len + 1]]);
                    let orig_dst_port =
                        u16::from_be_bytes([pkt.payload[ihl_len + 2], pkt.payload[ihl_len + 3]]);
                    return Icmpv4Action::DestUnreach {
                        code: pkt.code,
                        inner_proto,
                        orig_src,
                        orig_dst,
                        orig_src_port,
                        orig_dst_port,
                    };
                }
            }
            Icmpv4Action::None
        }
        _ => Icmpv4Action::None,
    }
}

// --- ICMPv6 & NDP codecs ---

/// Decoded generic ICMPv6 packet (body starts at byte 4).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Icmpv6Packet {
    pub msg_type: u8,
    pub code: u8,
    pub checksum: u16,
    pub body: Vec<u8>,
}

impl Icmpv6Packet {
    /// Parse an ICMPv6 packet and verify its mandatory IPv6 pseudo-header checksum.
    pub fn parse(src: Ipv6Addr, dst: Ipv6Addr, buf: &[u8]) -> Option<Self> {
        if buf.len() < ICMPV6_HEADER_LEN {
            return None;
        }
        if transport_checksum_v6(src, dst, IPPROTO_ICMPV6, buf) != 0 {
            return None;
        }
        Some(Self {
            msg_type: buf[0],
            code: buf[1],
            checksum: u16::from_be_bytes([buf[2], buf[3]]),
            body: buf[4..].to_vec(),
        })
    }

    /// Encode this ICMPv6 packet with the mandatory IPv6 pseudo-header checksum.
    pub fn encode_for(&self, src: Ipv6Addr, dst: Ipv6Addr) -> Vec<u8> {
        let mut out = vec![0u8; ICMPV6_HEADER_LEN + self.body.len()];
        out[0] = self.msg_type;
        out[1] = self.code;
        out[2] = 0;
        out[3] = 0;
        out[4..].copy_from_slice(&self.body);
        let csum = transport_checksum_v6(src, dst, IPPROTO_ICMPV6, &out);
        out[2..4].copy_from_slice(&csum.to_be_bytes());
        out
    }

    /// Construct an ICMPv6 Echo Request (type 128).
    pub fn echo_request(id: u16, seq: u16, data: &[u8]) -> Self {
        let mut body = Vec::with_capacity(4 + data.len());
        body.extend_from_slice(&id.to_be_bytes());
        body.extend_from_slice(&seq.to_be_bytes());
        body.extend_from_slice(data);
        Self {
            msg_type: ICMPV6_ECHO_REQUEST,
            code: 0,
            checksum: 0,
            body,
        }
    }

    /// Construct an ICMPv6 Echo Reply (type 129).
    pub fn echo_reply(id: u16, seq: u16, data: &[u8]) -> Self {
        let mut body = Vec::with_capacity(4 + data.len());
        body.extend_from_slice(&id.to_be_bytes());
        body.extend_from_slice(&seq.to_be_bytes());
        body.extend_from_slice(data);
        Self {
            msg_type: ICMPV6_ECHO_REPLY,
            code: 0,
            checksum: 0,
            body,
        }
    }
}

/// Decoded NDP Neighbor Solicitation (ICMPv6 type 135, RFC 4861 §4.3).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct NdpNeighborSolicitation {
    pub target: Ipv6Addr,
    pub src_link_addr: Option<MacAddr>,
}

impl NdpNeighborSolicitation {
    /// Parse from the ICMPv6 body (starting after type/code/checksum).
    pub fn parse_body(body: &[u8]) -> Option<Self> {
        // 4 bytes reserved + 16 bytes target address = 20 bytes minimum.
        if body.len() < 20 {
            return None;
        }
        let mut target = [0u8; 16];
        target.copy_from_slice(&body[4..20]);
        let src_link_addr = parse_ndp_link_addr_opt(&body[20..], NDP_OPT_SRC_LINK_ADDR);
        Some(Self {
            target: Ipv6Addr(target),
            src_link_addr,
        })
    }

    /// Convert into an [`Icmpv6Packet`].
    pub fn to_icmpv6(&self) -> Icmpv6Packet {
        let opt_len = if self.src_link_addr.is_some() { 8 } else { 0 };
        let mut body = vec![0u8; 20 + opt_len];
        body[4..20].copy_from_slice(&self.target.0);
        if let Some(mac) = self.src_link_addr {
            body[20] = NDP_OPT_SRC_LINK_ADDR;
            body[21] = 1; // 1 unit = 8 bytes
            body[22..28].copy_from_slice(&mac.0);
        }
        Icmpv6Packet {
            msg_type: ICMPV6_NEIGHBOR_SOLICIT,
            code: 0,
            checksum: 0,
            body,
        }
    }

    /// Build a complete IPv6 Neighbor Solicitation packet targeted at `target`'s solicited-node
    /// multicast address (`hop_limit = 255`). Returns `(dst_ipv6, ipv6_packet)`.
    pub fn build_ipv6_packet(
        src_ip: Ipv6Addr,
        src_mac: MacAddr,
        target: Ipv6Addr,
    ) -> (Ipv6Addr, Vec<u8>) {
        let dst = ipv6::solicited_node_multicast(target);
        let ns = Self {
            target,
            src_link_addr: if src_ip.is_unspecified() {
                None
            } else {
                Some(src_mac)
            },
        };
        let icmp = ns.to_icmpv6().encode_for(src_ip, dst);
        let pkt = ipv6::build_packet(src_ip, dst, IPPROTO_ICMPV6, IPV6_NDP_HOP_LIMIT, &icmp);
        (dst, pkt)
    }
}

/// Decoded NDP Neighbor Advertisement (ICMPv6 type 136, RFC 4861 §4.4).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct NdpNeighborAdvertisement {
    pub router: bool,
    pub solicited: bool,
    pub override_flag: bool,
    pub target: Ipv6Addr,
    pub tgt_link_addr: Option<MacAddr>,
}

impl NdpNeighborAdvertisement {
    /// Parse from the ICMPv6 body (starting after type/code/checksum).
    pub fn parse_body(body: &[u8]) -> Option<Self> {
        if body.len() < 20 {
            return None;
        }
        let flags = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
        let mut target = [0u8; 16];
        target.copy_from_slice(&body[4..20]);
        let tgt_link_addr = parse_ndp_link_addr_opt(&body[20..], NDP_OPT_TGT_LINK_ADDR);
        Some(Self {
            router: (flags & NDP_NA_FLAG_ROUTER) != 0,
            solicited: (flags & NDP_NA_FLAG_SOLICITED) != 0,
            override_flag: (flags & NDP_NA_FLAG_OVERRIDE) != 0,
            target: Ipv6Addr(target),
            tgt_link_addr,
        })
    }

    /// Convert into an [`Icmpv6Packet`].
    pub fn to_icmpv6(&self) -> Icmpv6Packet {
        let opt_len = if self.tgt_link_addr.is_some() { 8 } else { 0 };
        let mut body = vec![0u8; 20 + opt_len];
        let mut flags = 0u32;
        if self.router {
            flags |= NDP_NA_FLAG_ROUTER;
        }
        if self.solicited {
            flags |= NDP_NA_FLAG_SOLICITED;
        }
        if self.override_flag {
            flags |= NDP_NA_FLAG_OVERRIDE;
        }
        body[0..4].copy_from_slice(&flags.to_be_bytes());
        body[4..20].copy_from_slice(&self.target.0);
        if let Some(mac) = self.tgt_link_addr {
            body[20] = NDP_OPT_TGT_LINK_ADDR;
            body[21] = 1; // 8 bytes
            body[22..28].copy_from_slice(&mac.0);
        }
        Icmpv6Packet {
            msg_type: ICMPV6_NEIGHBOR_ADVERT,
            code: 0,
            checksum: 0,
            body,
        }
    }

    /// Build a complete IPv6 Neighbor Advertisement packet (`hop_limit = 255`).
    pub fn build_ipv6_packet(&self, src_ip: Ipv6Addr, dst_ip: Ipv6Addr) -> Vec<u8> {
        let icmp = self.to_icmpv6().encode_for(src_ip, dst_ip);
        ipv6::build_packet(src_ip, dst_ip, IPPROTO_ICMPV6, IPV6_NDP_HOP_LIMIT, &icmp)
    }
}

/// Scan NDP options TLV list for a link-layer address option (`opt_type` 1 or 2).
fn parse_ndp_link_addr_opt(opts: &[u8], want_type: u8) -> Option<MacAddr> {
    let mut off = 0;
    while off + 2 <= opts.len() {
        let opt_type = opts[off];
        let opt_units = opts[off + 1] as usize;
        if opt_units == 0 {
            // RFC 4861: length 0 is invalid; abort option walk.
            return None;
        }
        let opt_len = opt_units * 8;
        if off + opt_len > opts.len() {
            return None;
        }
        if opt_type == want_type && opt_len >= 8 {
            let mut mac = [0u8; 6];
            mac.copy_from_slice(&opts[off + 2..off + 8]);
            return Some(MacAddr(mac));
        }
        off += opt_len;
    }
    None
}

/// Outcome of handling an incoming ICMPv6 / NDP packet.
#[derive(Default)]
pub struct Icmpv6Action {
    /// Optional IPv6 packet to send in response `(dst_ipv6, ipv6_packet)`.
    pub reply: Option<(Ipv6Addr, Vec<u8>)>,
    /// Queued IPv6 packets newly flushed by NDP resolution `(dst_mac, ipv6_packet)`.
    pub flushed: Vec<(MacAddr, Vec<u8>)>,
    /// Optional Echo Reply record.
    pub echo_reply: Option<EchoReplyRecord>,
}

/// Handle an incoming ICMPv6 packet (Echo Request/Reply + NDP NS/NA).
pub fn handle_icmpv6(
    hdr: &Ipv6Header,
    icmp_data: &[u8],
    cfg: &InterfaceConfig,
    ndp_cache: &NdpCache,
    now_ns: u64,
) -> Icmpv6Action {
    let mut action = Icmpv6Action::default();
    let Some(pkt) = Icmpv6Packet::parse(hdr.src, hdr.dst, icmp_data) else {
        return action;
    };

    match pkt.msg_type {
        ICMPV6_ECHO_REQUEST if pkt.code == 0 && pkt.body.len() >= 4 => {
            let id = u16::from_be_bytes([pkt.body[0], pkt.body[1]]);
            let seq = u16::from_be_bytes([pkt.body[2], pkt.body[3]]);
            let data = &pkt.body[4..];
            let reply_src = if !ipv6::is_multicast(hdr.dst) && cfg.is_local_ipv6(hdr.dst) {
                hdr.dst
            } else {
                cfg.select_src_ipv6(hdr.src)
            };
            let reply_icmp = Icmpv6Packet::echo_reply(id, seq, data).encode_for(reply_src, hdr.src);
            let reply_pkt = ipv6::build_packet(
                reply_src,
                hdr.src,
                IPPROTO_ICMPV6,
                IPV6_DEFAULT_HOP_LIMIT,
                &reply_icmp,
            );
            action.reply = Some((hdr.src, reply_pkt));
        }
        ICMPV6_ECHO_REPLY if pkt.code == 0 && pkt.body.len() >= 4 => {
            let id = u16::from_be_bytes([pkt.body[0], pkt.body[1]]);
            let seq = u16::from_be_bytes([pkt.body[2], pkt.body[3]]);
            action.echo_reply = Some(EchoReplyRecord {
                is_v6: true,
                src_v4: None,
                src_v6: Some(hdr.src),
                id,
                seq,
                payload: pkt.body[4..].to_vec(),
            });
        }
        ICMPV6_NEIGHBOR_SOLICIT if pkt.code == 0 && hdr.hop_limit == IPV6_NDP_HOP_LIMIT => {
            if let Some(ns) = NdpNeighborSolicitation::parse_body(&pkt.body) {
                if !hdr.src.is_unspecified() {
                    if let Some(src_mac) = ns.src_link_addr {
                        let drained = ndp_cache.insert(hdr.src, src_mac, now_ns);
                        for p in drained {
                            action.flushed.push((src_mac, p));
                        }
                    }
                }
                if cfg.is_local_ipv6(ns.target) && !ns.target.is_loopback() {
                    let solicited = !hdr.src.is_unspecified();
                    let dst = if solicited {
                        hdr.src
                    } else {
                        ALL_NODES_MULTICAST
                    };
                    let na = NdpNeighborAdvertisement {
                        router: false,
                        solicited,
                        override_flag: true,
                        target: ns.target,
                        tgt_link_addr: Some(cfg.mac),
                    };
                    let na_pkt = na.build_ipv6_packet(ns.target, dst);
                    action.reply = Some((dst, na_pkt));
                }
            }
        }
        ICMPV6_NEIGHBOR_ADVERT if pkt.code == 0 && hdr.hop_limit == IPV6_NDP_HOP_LIMIT => {
            if let Some(na) = NdpNeighborAdvertisement::parse_body(&pkt.body) {
                if let Some(mac) = na.tgt_link_addr {
                    let drained = ndp_cache.insert(na.target, mac, now_ns);
                    for p in drained {
                        action.flushed.push((mac, p));
                    }
                }
            }
        }
        _ => {}
    }

    action
}
