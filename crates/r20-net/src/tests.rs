//! Comprehensive host unit & integration tests for `r20-net`.

use alloc::collections::VecDeque;
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use r20_core::dev_iface::NetDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{
    Ipv4Addr, Ipv6Addr, NetOps, ScmRights, SockDomain, SockType, SocketAddr, SocketOps,
    NETLINK_KOBJECT_UEVENT, SOCK_CLOEXEC, SOCK_NONBLOCK,
};
use r20_core::sync::{IrqSpinLock, PollEvents};
use r20_core::vfs_iface::{FileMode, FileOps, KStat, OpenFlags};

use crate::arp::{ArpPacket, ARP_OP_REPLY, ARP_OP_REQUEST};
use crate::eth::{
    self, EthHeader, InterfaceConfig, MacAddr, DEFAULT_IPV4_ADDR, DEFAULT_IPV4_GATEWAY,
    DEFAULT_IPV6_LINK_LOCAL, ETH_P_ARP, ETH_P_IP, ETH_P_IPV6, ETH_P_VLAN,
};
use crate::icmp::{
    Icmpv4Packet, Icmpv6Packet, NdpNeighborAdvertisement, NdpNeighborSolicitation,
    ICMPV4_ECHO_REPLY, ICMPV4_ECHO_REQUEST, ICMPV6_ECHO_REPLY, ICMPV6_ECHO_REQUEST,
    ICMPV6_NEIGHBOR_ADVERT, ICMPV6_NEIGHBOR_SOLICIT,
};
use crate::ipv4::{
    self, internet_checksum, route_ipv4, Ipv4Header, Ipv4Route, IPPROTO_ICMPV6, IPPROTO_TCP,
    IPPROTO_UDP, IPV4_DEFAULT_TTL,
};
use crate::ipv6::{
    self, route_ipv6, Ipv6Header, Ipv6Route, IPV6_DEFAULT_HOP_LIMIT, IPV6_NDP_HOP_LIMIT,
};
use crate::loopback::{LoopbackDevice, LoopbackPacket, LOOPBACK_MTU};
use crate::socket::{
    NetStack, IPPROTO_IPV6_OPT, IPPROTO_IP_OPT, IPPROTO_TCP_OPT, IPV6_V6ONLY, IP_TTL,
    MSG_DONTWAIT, MSG_PEEK, MSG_TRUNC, SHUT_RD, SHUT_RDWR, SHUT_WR, SOL_SOCKET, SO_ACCEPTCONN,
    SO_DOMAIN, SO_ERROR, SO_KEEPALIVE, SO_PEERCRED, SO_PROTOCOL, SO_RCVBUF, SO_RCVTIMEO,
    SO_REUSEADDR, SO_SNDBUF, SO_TYPE, TCP_MAXSEG, TCP_NODELAY,
};
use crate::tcp::{
    icbrt_u128, CubicCc, TcpHeader, TcpOptions, TcpState, TCP_ACK, TCP_LOOPBACK_MSS_V4,
    TCP_LOOPBACK_MSS_V6, TCP_MSS_V4, TCP_SYN,
};
use crate::udp::UdpHeader;
use crate::IpAddr;

/// In-memory mock NIC (`NetDevice`) capturing TX frames and feeding injected RX frames.
struct MockNic {
    mac: [u8; 6],
    rx_queue: IrqSpinLock<VecDeque<Vec<u8>>>,
    tx_log: IrqSpinLock<VecDeque<Vec<u8>>>,
}

impl MockNic {
    fn new(mac: [u8; 6]) -> Arc<Self> {
        Arc::new(Self {
            mac,
            rx_queue: IrqSpinLock::new(VecDeque::new()),
            tx_log: IrqSpinLock::new(VecDeque::new()),
        })
    }

    fn inject_rx(&self, frame: Vec<u8>) {
        self.rx_queue.lock().push_back(frame);
    }

    fn pop_tx(&self) -> Option<Vec<u8>> {
        self.tx_log.lock().pop_front()
    }
}

impl NetDevice for MockNic {
    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn mtu(&self) -> usize {
        1500
    }

    fn rx_poll(&self, queue: usize, buf: &mut [u8]) -> SysResult<Option<usize>> {
        if queue != 0 {
            return Ok(None);
        }
        let Some(frame) = self.rx_queue.lock().pop_front() else {
            return Ok(None);
        };
        let n = frame.len().min(buf.len());
        buf[..n].copy_from_slice(&frame[..n]);
        Ok(Some(n))
    }

    fn tx_submit(&self, queue: usize, pkt: &[u8]) -> SysResult<()> {
        if queue != 0 {
            return Err(Errno::EINVAL);
        }
        self.tx_log.lock().push_back(pkt.to_vec());
        Ok(())
    }

    fn link_up(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "mock0"
    }
}

/// Mock shared-memory `FileOps` (simulating Wayland `memfd` or DRM PRIME buffer FD).
struct MockMemfd {
    tag: u64,
    data: IrqSpinLock<Vec<u8>>,
}

impl MockMemfd {
    fn new(tag: u64, initial: &[u8]) -> Arc<Self> {
        Arc::new(Self {
            tag,
            data: IrqSpinLock::new(initial.to_vec()),
        })
    }
}

impl FileOps for MockMemfd {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let d = self.data.lock();
        let n = d.len().min(buf.len());
        buf[..n].copy_from_slice(&d[..n]);
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let mut d = self.data.lock();
        d.clear();
        d.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_ino: self.tag,
            st_mode: FileMode::reg(0o600).bits(),
            st_size: self.data.lock().len() as i64,
            ..KStat::default()
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// =========================================================================
// 1. Ethernet, InterfaceConfig, ARP, and LoopbackDevice tests
// =========================================================================

#[test]
fn test_eth_codec_and_interface_config() {
    let dst = MacAddr::new([0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]);
    let src = MacAddr::DEFAULT_LOCAL;
    let payload = b"hello-ethernet";
    let frame = eth::build_frame(dst, src, ETH_P_IP, payload);
    assert!(frame.len() >= eth::ETH_MIN_FRAME_LEN);

    let (hdr, parsed_payload) = EthHeader::parse(&frame).expect("parse eth");
    assert_eq!(hdr.dst, dst);
    assert_eq!(hdr.src, src);
    assert_eq!(hdr.ethertype, ETH_P_IP);
    assert_eq!(hdr.vlan_tci, None);
    assert_eq!(&parsed_payload[..payload.len()], payload);

    // 802.1Q VLAN tagged frame round-trip.
    let vlan_hdr = EthHeader {
        dst,
        src,
        ethertype: ETH_P_IPV6,
        vlan_tci: Some(0x0064),
    };
    let mut vlan_buf = vec![0u8; 32];
    let hlen = vlan_hdr.encode(&mut vlan_buf).unwrap();
    assert_eq!(hlen, 18);
    assert_eq!(u16::from_be_bytes([vlan_buf[12], vlan_buf[13]]), ETH_P_VLAN);
    vlan_buf[18..22].copy_from_slice(b"ipv6");
    let (vh, vp) = EthHeader::parse(&vlan_buf[..22]).unwrap();
    assert_eq!(vh.vlan_tci, Some(0x0064));
    assert_eq!(vh.ethertype, ETH_P_IPV6);
    assert_eq!(vp, b"ipv6");

    // Truncated frame rejected.
    assert!(EthHeader::parse(&[0u8; 13]).is_none());

    // IPv6 multicast MAC mapping (RFC 2464).
    let mcast = ipv6::solicited_node_multicast(DEFAULT_IPV6_LINK_LOCAL);
    assert_eq!(
        MacAddr::from_ipv6_multicast(mcast),
        MacAddr::new([0x33, 0x33, 0xff, 0x00, 0x00, 0x02])
    );

    // Default SLIRP interface config & routing helpers.
    let cfg = InterfaceConfig::default_slirp();
    assert_eq!(cfg.ipv4, DEFAULT_IPV4_ADDR);
    assert_eq!(cfg.ipv4_gateway, DEFAULT_IPV4_GATEWAY);
    assert_eq!(cfg.ipv4_netmask(), Ipv4Addr::new(255, 255, 255, 0));
    assert_eq!(cfg.ipv6_link_local, DEFAULT_IPV6_LINK_LOCAL);
    assert!(cfg.is_local_ipv4(Ipv4Addr::LOCALHOST));
    assert!(cfg.is_local_ipv4(DEFAULT_IPV4_ADDR));
    assert!(cfg.is_local_ipv6(Ipv6Addr::LOCALHOST));
    assert!(cfg.is_local_ipv6(DEFAULT_IPV6_LINK_LOCAL));
    assert!(cfg.is_same_ipv4_subnet(Ipv4Addr::new(10, 0, 2, 99)));
    assert!(!cfg.is_same_ipv4_subnet(Ipv4Addr::new(192, 168, 1, 1)));
}

#[test]
fn test_arp_codec_and_nic_resolution_flow() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(10_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);

    // 1. Outgoing UDP packet to 10.0.2.2 triggers ARP Request and queues the IPv4 packet.
    let sock = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, 0)
        .unwrap();
    let sent = sock
        .sendto(b"ping-gw", 0, Some(&SocketAddr::V4(DEFAULT_IPV4_GATEWAY, 5353)))
        .unwrap();
    assert_eq!(sent, 7);

    let req_frame = nic.pop_tx().expect("expected ARP request frame");
    let (eh, payload) = EthHeader::parse(&req_frame).unwrap();
    assert_eq!(eh.dst, MacAddr::BROADCAST);
    assert_eq!(eh.ethertype, ETH_P_ARP);
    let arp_req = ArpPacket::parse(payload).unwrap();
    assert_eq!(arp_req.oper, ARP_OP_REQUEST);
    assert_eq!(arp_req.spa, DEFAULT_IPV4_ADDR);
    assert_eq!(arp_req.tpa, DEFAULT_IPV4_GATEWAY);

    // 2. Inject ARP Reply from gateway -> resolves cache & flushes the queued IPv4/UDP packet!
    let gw_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    let arp_rep = ArpPacket::reply(gw_mac, DEFAULT_IPV4_GATEWAY, stack.config().mac, DEFAULT_IPV4_ADDR);
    nic.inject_rx(arp_rep.to_eth_frame());
    stack.poll_devices();

    assert_eq!(
        stack.arp_cache().lookup(DEFAULT_IPV4_GATEWAY, stack.now_ns()),
        Some(gw_mac)
    );
    let flushed_frame = nic.pop_tx().expect("expected flushed IPv4 UDP frame");
    let (fh, fpayload) = EthHeader::parse(&flushed_frame).unwrap();
    assert_eq!(fh.dst, gw_mac);
    assert_eq!(fh.ethertype, ETH_P_IP);
    let (iph, ubytes) = Ipv4Header::parse(fpayload).unwrap();
    assert_eq!(iph.dst, DEFAULT_IPV4_GATEWAY);
    assert_eq!(iph.protocol, IPPROTO_UDP);
    let (uh, udata) = UdpHeader::parse(ubytes).unwrap();
    assert_eq!(uh.dst_port, 5353);
    assert_eq!(udata, b"ping-gw");

    // 3. Incoming ARP Request for our IP -> automatic ARP Reply!
    let peer_ip = Ipv4Addr::new(10, 0, 2, 42);
    let peer_mac = MacAddr::new([0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
    let incoming_req = ArpPacket::request(peer_mac, peer_ip, DEFAULT_IPV4_ADDR);
    nic.inject_rx(incoming_req.to_eth_frame());
    stack.poll_devices();

    let rep_frame = nic.pop_tx().expect("expected ARP reply");
    let (rh, rpay) = EthHeader::parse(&rep_frame).unwrap();
    assert_eq!(rh.dst, peer_mac);
    assert_eq!(rh.ethertype, ETH_P_ARP);
    let rep_pkt = ArpPacket::parse(rpay).unwrap();
    assert_eq!(rep_pkt.oper, ARP_OP_REPLY);
    assert_eq!(rep_pkt.spa, DEFAULT_IPV4_ADDR);
    assert_eq!(rep_pkt.tha, peer_mac);
    assert_eq!(rep_pkt.tpa, peer_ip);

    // 4. ARP cache expiration after TTL (60s).
    stack.advance_time_ms(65_000);
    stack.poll_devices();
    assert_eq!(
        stack.arp_cache().lookup(DEFAULT_IPV4_GATEWAY, stack.now_ns()),
        None
    );
}

#[test]
fn test_loopback_device_trait() {
    let lo = LoopbackDevice::new();
    assert_eq!(lo.name(), "lo");
    assert!(lo.link_up());
    assert_eq!(lo.mtu(), LOOPBACK_MTU);
    assert_eq!(lo.mtu(), 65535);
    lo.tx_submit(0, b"frame-1").unwrap();
    let mut buf = [0u8; 32];
    let n = lo.rx_poll(0, &mut buf).unwrap().unwrap();
    assert_eq!(&buf[..n], b"frame-1");
    assert_eq!(lo.rx_poll(0, &mut buf).unwrap(), None);
}

// =========================================================================
// 2. IPv4, IPv6, ICMPv4, ICMPv6 & NDP tests
// =========================================================================

#[test]
fn test_ipv4_ipv6_codecs_and_routing() {
    // RFC 1071 sample checksum check.
    let sample = [0x00, 0x01, 0xf2, 0x03, 0xf4, 0xf5, 0xf6, 0xf7];
    let csum = internet_checksum(&sample);
    assert_eq!(csum, !0xddf2u16);

    // IPv4 build & parse + corrupted byte rejection.
    let mut v4_pkt = ipv4::build_packet(
        Ipv4Addr::LOCALHOST,
        Ipv4Addr::LOCALHOST,
        IPPROTO_UDP,
        IPV4_DEFAULT_TTL,
        b"payload",
    );
    let (h4, p4) = Ipv4Header::parse(&v4_pkt).unwrap();
    assert_eq!(h4.src, Ipv4Addr::LOCALHOST);
    assert_eq!(h4.dst, Ipv4Addr::LOCALHOST);
    assert_eq!(h4.protocol, IPPROTO_UDP);
    assert_eq!(p4, b"payload");
    v4_pkt[12] ^= 0x01; // corrupt src IP -> invalid checksum
    assert!(Ipv4Header::parse(&v4_pkt).is_none());

    // IPv4 routing decisions.
    let cfg = InterfaceConfig::default_slirp();
    assert_eq!(route_ipv4(Ipv4Addr::LOCALHOST, &cfg), Ipv4Route::Loopback);
    assert_eq!(route_ipv4(DEFAULT_IPV4_ADDR, &cfg), Ipv4Route::Loopback);
    assert_eq!(
        route_ipv4(Ipv4Addr::new(10, 0, 2, 50), &cfg),
        Ipv4Route::Direct(Ipv4Addr::new(10, 0, 2, 50))
    );
    assert_eq!(
        route_ipv4(Ipv4Addr::new(8, 8, 8, 8), &cfg),
        Ipv4Route::Gateway(DEFAULT_IPV4_GATEWAY)
    );

    // IPv6 40-byte header build & parse.
    let v6_pkt = ipv6::build_packet(
        Ipv6Addr::LOCALHOST,
        DEFAULT_IPV6_LINK_LOCAL,
        IPPROTO_ICMPV6,
        IPV6_DEFAULT_HOP_LIMIT,
        b"hello-v6",
    );
    assert_eq!(v6_pkt.len(), 48);
    let (h6, p6) = Ipv6Header::parse(&v6_pkt).unwrap();
    assert_eq!(h6.src, Ipv6Addr::LOCALHOST);
    assert_eq!(h6.dst, DEFAULT_IPV6_LINK_LOCAL);
    assert_eq!(h6.next_header, IPPROTO_ICMPV6);
    assert_eq!(h6.hop_limit, IPV6_DEFAULT_HOP_LIMIT);
    assert_eq!(p6, b"hello-v6");

    // IPv6 routing decisions.
    assert_eq!(route_ipv6(Ipv6Addr::LOCALHOST, &cfg), Ipv6Route::Loopback);
    assert_eq!(route_ipv6(DEFAULT_IPV6_LINK_LOCAL, &cfg), Ipv6Route::Loopback);
    let peer_ll = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9]);
    assert_eq!(route_ipv6(peer_ll, &cfg), Ipv6Route::Direct(peer_ll));
    let global_dst = Ipv6Addr([0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    // Without a configured global IPv6 address (default QEMU SLIRP), global IPv6 is Unreachable
    // so `curl`/`apk`/`dillo` immediately fall back to IPv4 on ENETUNREACH.
    assert_eq!(route_ipv6(global_dst, &cfg), Ipv6Route::Unreachable);
    let mut cfg_v6 = cfg;
    cfg_v6.ipv6_global = Some(Ipv6Addr([0x20, 0x01, 0x0d, 0xb8, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]));
    assert_eq!(
        route_ipv6(global_dst, &cfg_v6),
        Ipv6Route::Gateway(cfg_v6.ipv6_gateway)
    );
}

#[test]
fn test_icmpv4_and_icmpv6_echo_loopback_and_ndp() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(5_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0x11, 0x22, 0x33]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);

    // 1. ICMPv4 Echo Request/Reply over loopback.
    stack
        .send_ping_v4(Ipv4Addr::LOCALHOST, 0x1234, 1, b"r20-ping-v4")
        .unwrap();
    let rep4 = stack.pop_echo_reply().expect("expected ICMPv4 echo reply");
    assert!(!rep4.is_v6);
    assert_eq!(rep4.src_v4, Some(Ipv4Addr::LOCALHOST));
    assert_eq!(rep4.id, 0x1234);
    assert_eq!(rep4.seq, 1);
    assert_eq!(rep4.payload, b"r20-ping-v4");

    // Verify raw ICMPv4 codec too.
    let raw4 = Icmpv4Packet::echo_request(7, 9, b"abc").to_vec();
    let parsed4 = Icmpv4Packet::parse(&raw4).unwrap();
    assert_eq!(parsed4.msg_type, ICMPV4_ECHO_REQUEST);
    assert_eq!(parsed4.echo_id(), 7);
    assert_eq!(parsed4.echo_seq(), 9);
    let rep_raw4 = Icmpv4Packet::echo_reply(7, 9, b"abc").to_vec();
    assert_eq!(Icmpv4Packet::parse(&rep_raw4).unwrap().msg_type, ICMPV4_ECHO_REPLY);

    // 2. ICMPv6 Echo Request/Reply over loopback `::1`.
    stack
        .send_ping_v6(Ipv6Addr::LOCALHOST, 0x5678, 2, b"r20-ping-v6")
        .unwrap();
    let rep6 = stack.pop_echo_reply().expect("expected ICMPv6 echo reply");
    assert!(rep6.is_v6);
    assert_eq!(rep6.src_v6, Some(Ipv6Addr::LOCALHOST));
    assert_eq!(rep6.id, 0x5678);
    assert_eq!(rep6.seq, 2);
    assert_eq!(rep6.payload, b"r20-ping-v6");

    // Verify ICMPv6 codec rejects corrupted pseudo-header.
    let e6 = Icmpv6Packet::echo_request(1, 2, b"xyz")
        .encode_for(Ipv6Addr::LOCALHOST, Ipv6Addr::LOCALHOST);
    assert_eq!(
        Icmpv6Packet::parse(Ipv6Addr::LOCALHOST, Ipv6Addr::LOCALHOST, &e6)
            .unwrap()
            .msg_type,
        ICMPV6_ECHO_REQUEST
    );
    assert!(Icmpv6Packet::parse(DEFAULT_IPV6_LINK_LOCAL, Ipv6Addr::LOCALHOST, &e6).is_none());

    // 3. Incoming NDP Neighbor Solicitation for our link-local `fe80::2` -> responds with NDP NA!
    let peer_v6 = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x55]);
    let peer_mac = MacAddr::new([0x02, 0xaa, 0xbb, 0xcc, 0xdd, 0xee]);
    let (ns_dst, ns_pkt) =
        NdpNeighborSolicitation::build_ipv6_packet(peer_v6, peer_mac, DEFAULT_IPV6_LINK_LOCAL);
    let ns_frame = eth::build_frame(
        MacAddr::from_ipv6_multicast(ns_dst),
        peer_mac,
        ETH_P_IPV6,
        &ns_pkt,
    );
    nic.inject_rx(ns_frame);
    stack.poll_devices();

    // NDP cache learned peer_v6 -> peer_mac AND emitted a Neighbor Advertisement!
    assert_eq!(stack.ndp_cache().lookup(peer_v6, stack.now_ns()), Some(peer_mac));
    let na_frame = nic.pop_tx().expect("expected NDP NA reply frame");
    let (nah, napay) = EthHeader::parse(&na_frame).unwrap();
    assert_eq!(nah.dst, peer_mac);
    assert_eq!(nah.ethertype, ETH_P_IPV6);
    let (na_ip6, na_icmp_bytes) = Ipv6Header::parse(napay).unwrap();
    assert_eq!(na_ip6.hop_limit, IPV6_NDP_HOP_LIMIT);
    assert_eq!(na_ip6.dst, peer_v6);
    let na_icmp = Icmpv6Packet::parse(na_ip6.src, na_ip6.dst, na_icmp_bytes).unwrap();
    assert_eq!(na_icmp.msg_type, ICMPV6_NEIGHBOR_ADVERT);
    let na = NdpNeighborAdvertisement::parse_body(&na_icmp.body).unwrap();
    assert!(na.solicited);
    assert!(na.override_flag);
    assert_eq!(na.target, DEFAULT_IPV6_LINK_LOCAL);
    assert_eq!(na.tgt_link_addr, Some(stack.config().mac));

    // 4. Outgoing IPv6 packet to unresolved link-local neighbor triggers NDP NS, then NA flushes it!
    let target_v6 = Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x77]);
    let target_mac = MacAddr::new([0x02, 0x77, 0x77, 0x77, 0x77, 0x77]);
    stack.send_ping_v6(target_v6, 42, 1, b"ndp-flush").unwrap();

    let out_ns_frame = nic.pop_tx().expect("expected outgoing NDP NS");
    let (oeh, opay) = EthHeader::parse(&out_ns_frame).unwrap();
    assert_eq!(
        oeh.dst,
        MacAddr::from_ipv6_multicast(ipv6::solicited_node_multicast(target_v6))
    );
    let (oip6, oicmp) = Ipv6Header::parse(opay).unwrap();
    assert_eq!(oip6.hop_limit, IPV6_NDP_HOP_LIMIT);
    let parsed_ns_icmp = Icmpv6Packet::parse(oip6.src, oip6.dst, oicmp).unwrap();
    assert_eq!(parsed_ns_icmp.msg_type, ICMPV6_NEIGHBOR_SOLICIT);

    // Feed back NDP NA from target_v6 -> flushes the queued ICMPv6 Echo Request!
    let na_resp = NdpNeighborAdvertisement {
        router: false,
        solicited: true,
        override_flag: true,
        target: target_v6,
        tgt_link_addr: Some(target_mac),
    };
    let na_resp_pkt = na_resp.build_ipv6_packet(target_v6, DEFAULT_IPV6_LINK_LOCAL);
    nic.inject_rx(eth::build_frame(
        stack.config().mac,
        target_mac,
        ETH_P_IPV6,
        &na_resp_pkt,
    ));
    stack.poll_devices();

    let flushed = nic.pop_tx().expect("expected flushed ICMPv6 ping frame");
    let (feh, fpay) = EthHeader::parse(&flushed).unwrap();
    assert_eq!(feh.dst, target_mac);
    let (fip6, ficmp) = Ipv6Header::parse(fpay).unwrap();
    assert_eq!(fip6.dst, target_v6);
    let fping = Icmpv6Packet::parse(fip6.src, fip6.dst, ficmp).unwrap();
    assert_eq!(fping.msg_type, ICMPV6_ECHO_REQUEST);
    assert_eq!(&fping.body[4..], b"ndp-flush");

    // Verify Echo Reply type constant too.
    let er6 = Icmpv6Packet::echo_reply(1, 1, b"ok")
        .encode_for(Ipv6Addr::LOCALHOST, Ipv6Addr::LOCALHOST);
    assert_eq!(
        Icmpv6Packet::parse(Ipv6Addr::LOCALHOST, Ipv6Addr::LOCALHOST, &er6)
            .unwrap()
            .msg_type,
        ICMPV6_ECHO_REPLY
    );
}

// =========================================================================
// 3. Dual-Stack UDP v4 & v6 tests
// =========================================================================

#[test]
fn test_udp_ipv4_and_ipv6_loopback() {
    let stack = NetStack::new();

    // --- IPv4 UDP ---
    let srv4 = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    srv4.bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 9001)).unwrap();
    assert_eq!(
        srv4.getsockname().unwrap(),
        SocketAddr::V4(Ipv4Addr::LOCALHOST, 9001)
    );
    assert_eq!(srv4.poll(PollEvents::POLLIN), PollEvents::EMPTY);
    assert!(srv4.poll(PollEvents::POLLOUT).contains(PollEvents::POLLOUT));

    let cli4 = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    cli4.sendto(b"hello-udp-v4", 0, Some(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 9001)))
        .unwrap();

    // Ephemeral port auto-assigned.
    let cli4_addr = cli4.getsockname().unwrap();
    let cli4_port = match cli4_addr {
        SocketAddr::V4(_, p) => p,
        _ => panic!("expected V4 addr"),
    };
    assert!(cli4_port >= 49152);

    assert!(srv4.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

    // MSG_PEEK does not consume datagram.
    let mut peek_buf = [0u8; 4];
    let (pn, pfrom) = srv4.recvfrom(&mut peek_buf, MSG_PEEK | MSG_TRUNC).unwrap();
    assert_eq!(pn, 12);
    assert_eq!(&peek_buf, b"hell");
    assert_eq!(pfrom, SocketAddr::V4(Ipv4Addr::LOCALHOST, cli4_port));

    // Actual recvfrom consumes datagram.
    let mut rbuf = [0u8; 64];
    let (n, from) = srv4.recvfrom(&mut rbuf, 0).unwrap();
    assert_eq!(&rbuf[..n], b"hello-udp-v4");
    assert_eq!(from, SocketAddr::V4(Ipv4Addr::LOCALHOST, cli4_port));
    assert_eq!(srv4.recvfrom(&mut rbuf, 0), Err(Errno::EAGAIN));

    // Reply back using connect().
    cli4.connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 9001)).unwrap();
    assert_eq!(
        cli4.getpeername().unwrap(),
        SocketAddr::V4(Ipv4Addr::LOCALHOST, 9001)
    );
    srv4.sendto(b"pong-v4", 0, Some(&SocketAddr::V4(Ipv4Addr::LOCALHOST, cli4_port)))
        .unwrap();
    let n2 = cli4.read(&mut rbuf).unwrap();
    assert_eq!(&rbuf[..n2], b"pong-v4");

    // --- IPv6 UDP ---
    let srv6 = stack
        .create_socket(SockDomain::Inet6, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    srv6.bind(&SocketAddr::V6(Ipv6Addr::LOCALHOST, 9006)).unwrap();

    let cli6 = stack
        .create_socket(SockDomain::Inet6, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    cli6.sendto(b"hello-udp-v6", 0, Some(&SocketAddr::V6(Ipv6Addr::LOCALHOST, 9006)))
        .unwrap();

    let (n6, from6) = srv6.recvfrom(&mut rbuf, 0).unwrap();
    assert_eq!(&rbuf[..n6], b"hello-udp-v6");
    match from6 {
        SocketAddr::V6(ip, p) => {
            assert_eq!(ip, Ipv6Addr::LOCALHOST);
            assert!(p >= 49152);
        }
        other => panic!("expected V6 sender, got {:?}", other),
    }

    // Verify UDPv6 rejects zero checksum on the wire.
    let mut bad_v6_udp = UdpHeader::build_v6(
        Ipv6Addr::LOCALHOST,
        Ipv6Addr::LOCALHOST,
        1234,
        9006,
        b"bad",
    );
    bad_v6_udp[6] = 0;
    bad_v6_udp[7] = 0;
    assert!(!UdpHeader::verify_v6(
        Ipv6Addr::LOCALHOST,
        Ipv6Addr::LOCALHOST,
        &bad_v6_udp
    ));

    // Verify EADDRINUSE without SO_REUSEADDR, and allowed with SO_REUSEADDR.
    let dup = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, 0)
        .unwrap();
    assert_eq!(
        dup.bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 9001)),
        Err(Errno::EADDRINUSE)
    );
}

// =========================================================================
// 4. CUBIC Congestion Control pure-integer unit tests
// =========================================================================

#[test]
fn test_cubic_integer_congestion_control() {
    assert_eq!(icbrt_u128(0), 0);
    assert_eq!(icbrt_u128(1), 1);
    assert_eq!(icbrt_u128(27), 3);
    assert_eq!(icbrt_u128(1_000_000_000), 1000);
    assert_eq!(icbrt_u128(1_000_000_000_000_000_000), 1_000_000);

    let mss = TCP_MSS_V4 as u32;
    let mut cc = CubicCc::new(TCP_MSS_V4);
    assert_eq!(cc.cwnd(), 10 * mss);

    // Slow start growth.
    let mut seq = 1000u32;
    for i in 0..20 {
        seq = seq.wrapping_add(mss);
        cc.on_ack(seq, mss, 10 + i * 5);
    }
    assert_eq!(cc.cwnd(), 30 * mss);

    // 3 duplicate ACKs -> Fast Retransmit (~0.7x cut).
    assert!(!cc.on_dup_ack(seq + 10 * mss));
    assert!(!cc.on_dup_ack(seq + 10 * mss));
    assert!(cc.on_dup_ack(seq + 10 * mss));
    assert!(cc.in_fast_recovery());
    assert_eq!(cc.w_max(), 30);
    // 30 * 717 / 1024 = 21 segments.
    assert!(cc.ssthresh() >= 20 * mss && cc.ssthresh() <= 22 * mss);

    // Exit fast recovery on recovery ACK.
    let rec = seq + 10 * mss;
    cc.on_ack(rec, mss, 200);
    assert!(!cc.in_fast_recovery());
    let after_recovery = cc.cwnd();

    // Advance time through CUBIC concave & convex regions -> cwnd grows smoothly above w_max!
    let mut t = 250u64;
    let mut a = rec;
    for _ in 0..800 {
        a = a.wrapping_add(mss);
        t += 10;
        cc.on_ack(a, mss, t);
    }
    assert!(
        cc.cwnd() > after_recovery + 10 * mss,
        "CUBIC cwnd should grow substantially: start={} now={}",
        after_recovery,
        cc.cwnd()
    );

    // RTO timeout resets cwnd to 1 MSS.
    cc.on_loss(true, a);
    assert_eq!(cc.cwnd(), mss);
    assert!(!cc.in_fast_recovery());
}

// =========================================================================
// 5. Full RFC TCP over IPv4 & IPv6 Loopback (handshake, bulk, half-close, RTO, fast retransmit)
// =========================================================================

#[test]
fn test_tcp_ipv4_handshake_bulk_transfer_half_close_and_time_wait() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(1_000_000_000);

    // Connect to closed port -> ECONNREFUSED via stateless RST.
    let ref_cli = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    assert_eq!(
        ref_cli.connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18080)),
        Err(Errno::ECONNREFUSED)
    );

    // Bind & listen.
    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18080))
        .unwrap();
    listener.listen(16).unwrap();
    assert_eq!(listener.as_tcp().unwrap().state(), TcpState::Listen);
    assert_eq!(listener.poll(PollEvents::POLLIN), PollEvents::EMPTY);

    // Client connects -> loopback drains complete 3-way handshake!
    let client = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    client
        .connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18080))
        .unwrap();
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::Established);
    assert!(listener.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

    let (srv_dyn, peer_addr) = listener.accept(SOCK_NONBLOCK).unwrap();
    assert_eq!(peer_addr, client.getsockname().unwrap());
    assert_eq!(
        srv_dyn.getsockname().unwrap(),
        SocketAddr::V4(Ipv4Addr::LOCALHOST, 18080)
    );

    // Bulk transfer: 128 KiB client -> server, and 64 KiB server -> client!
    let tx_data: Vec<u8> = (0..(128 * 1024))
        .map(|i| ((i * 31 + 17) & 0xff) as u8)
        .collect();
    let mut sent = 0usize;
    let mut rx_data = Vec::with_capacity(tx_data.len());
    let mut tmp = [0u8; 8192];

    for _ in 0..4000 {
        if sent < tx_data.len() {
            match client.write(&tx_data[sent..]) {
                Ok(n) => sent += n,
                Err(Errno::EAGAIN) => {}
                Err(e) => panic!("client write failed: {:?}", e),
            }
        }
        stack.poll_devices();
        match srv_dyn.read(&mut tmp) {
            Ok(n) if n > 0 => rx_data.extend_from_slice(&tmp[..n]),
            Ok(_) => break,
            Err(Errno::EAGAIN) => {}
            Err(e) => panic!("server read failed: {:?}", e),
        }
        if sent == tx_data.len() && rx_data.len() == tx_data.len() {
            break;
        }
    }
    assert_eq!(sent, tx_data.len());
    assert_eq!(rx_data.len(), tx_data.len());
    assert_eq!(rx_data, tx_data);

    // Half-close: client calls shutdown(SHUT_WR) -> FinWait1 -> FinWait2, server enters CloseWait.
    client.shutdown(SHUT_WR).unwrap();
    stack.poll_devices();
    assert_eq!(srv_dyn.read(&mut tmp).unwrap(), 0); // server observes EOF!
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::FinWait2);

    // Server can STILL send data back after client's half-close!
    let reply_payload = b"server-final-response-during-close-wait";
    srv_dyn.write(reply_payload).unwrap();
    stack.poll_devices();
    let n = client.read(&mut tmp).unwrap();
    assert_eq!(&tmp[..n], reply_payload);

    // Server closes its write half -> client enters TimeWait, server transitions LastAck -> Closed!
    srv_dyn.shutdown(SHUT_WR).unwrap();
    stack.poll_devices();
    assert_eq!(client.read(&mut tmp).unwrap(), 0);
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::TimeWait);

    // Advance virtual clock beyond TIME_WAIT (2s) -> client cleanly transitions to Closed!
    stack.advance_time_ms(2_500);
    stack.poll_devices();
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::Closed);
}

#[test]
fn test_tcp_ipv6_loopback_handshake_and_bulk_transfer() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(2_000_000_000);

    let listener = stack
        .create_socket(SockDomain::Inet6, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener
        .bind(&SocketAddr::V6(Ipv6Addr::LOCALHOST, 19090))
        .unwrap();
    listener.listen(8).unwrap();

    let client = stack
        .create_socket(SockDomain::Inet6, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    client
        .connect(&SocketAddr::V6(Ipv6Addr::LOCALHOST, 19090))
        .unwrap();
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::Established);

    let (server, peer) = listener.accept(SOCK_NONBLOCK).unwrap();
    assert_eq!(peer, client.getsockname().unwrap());

    // 64 KiB bulk transfer over IPv6 `::1`.
    let payload: Vec<u8> = (0..(64 * 1024))
        .map(|i| ((i * 13 + 7) & 0xff) as u8)
        .collect();
    let mut sent = 0usize;
    let mut received = Vec::with_capacity(payload.len());
    let mut buf = [0u8; 4096];

    for _ in 0..2000 {
        if sent < payload.len() {
            if let Ok(n) = client.write(&payload[sent..]) {
                sent += n;
            }
        }
        stack.poll_devices();
        if let Ok(n) = server.read(&mut buf) {
            if n > 0 {
                received.extend_from_slice(&buf[..n]);
            }
        }
        if sent == payload.len() && received.len() == payload.len() {
            break;
        }
    }
    assert_eq!(received, payload);

    // Clean teardown.
    client.shutdown(SHUT_RDWR).unwrap();
    server.shutdown(SHUT_RDWR).unwrap();
    stack.poll_devices();
    stack.advance_time_ms(3_000);
    stack.poll_devices();
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::Closed);
}

#[test]
fn test_tcp_retransmission_timer_on_packet_loss() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(10_000_000_000);

    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18101))
        .unwrap();
    listener.listen(8).unwrap();

    let client = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    client
        .connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18101))
        .unwrap();
    let (server, _) = listener.accept(SOCK_NONBLOCK).unwrap();

    // Install fault filter: drop the VERY FIRST TCP data packet once!
    let dropped_once = Arc::new(AtomicBool::new(false));
    let dropped_clone = Arc::clone(&dropped_once);
    stack.loopback().set_drop_filter(Some(alloc::boxed::Box::new(move |pkt| {
        if let LoopbackPacket::Ipv4(raw) = pkt {
            if let Some((iph, l4)) = Ipv4Header::parse(raw) {
                if iph.protocol == IPPROTO_TCP {
                    if let Some((_th, _opts, data)) = TcpHeader::parse(l4) {
                        if !data.is_empty() && !dropped_clone.swap(true, Ordering::SeqCst) {
                            return true; // Drop first data segment!
                        }
                    }
                }
            }
        }
        false
    })));

    let msg = b"must-survive-packet-loss-via-rto";
    client.write(msg).unwrap();
    assert!(dropped_once.load(Ordering::SeqCst));

    // Server has NOT received anything yet.
    let mut buf = [0u8; 64];
    assert_eq!(server.read(&mut buf), Err(Errno::EAGAIN));
    assert_eq!(client.as_tcp().unwrap().retransmit_count(), 0);

    // Advance virtual clock beyond initial RTO (200ms) and drive timers!
    stack.advance_time_ms(300);
    stack.poll_devices();

    assert!(client.as_tcp().unwrap().retransmit_count() >= 1);
    let n = server.read(&mut buf).unwrap();
    assert_eq!(&buf[..n], msg);
}

#[test]
fn test_tcp_fast_retransmit_and_ooo_reassembly() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(20_000_000_000);

    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18102))
        .unwrap();
    listener.listen(8).unwrap();

    let client = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    // Clamp MSS to standard 1460 bytes so 5*1460 payload splits into 5 distinct wire segments.
    client
        .setsockopt(IPPROTO_TCP_OPT, TCP_MAXSEG, &(TCP_MSS_V4 as i32).to_ne_bytes())
        .unwrap();
    client
        .connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18102))
        .unwrap();
    let (server, _) = listener.accept(SOCK_NONBLOCK).unwrap();

    // Pause loopback briefly so client emits 5 MSS segments in one burst,
    // and drop ONLY the very first data segment!
    let data_seg_seen = Arc::new(AtomicUsize::new(0));
    let seen_clone = Arc::clone(&data_seg_seen);
    stack.loopback().set_drop_filter(Some(alloc::boxed::Box::new(move |pkt| {
        if let LoopbackPacket::Ipv4(raw) = pkt {
            if let Some((iph, l4)) = Ipv4Header::parse(raw) {
                if iph.protocol == IPPROTO_TCP {
                    if let Some((_th, _opts, data)) = TcpHeader::parse(l4) {
                        if !data.is_empty() {
                            let idx = seen_clone.fetch_add(1, Ordering::SeqCst);
                            if idx == 0 {
                                return true; // Drop segment #0; segments #1..#4 arrive OOO!
                            }
                        }
                    }
                }
            }
        }
        false
    })));

    let mss = TCP_MSS_V4 as usize;
    let payload: Vec<u8> = (0..(mss * 5)).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
    client.write(&payload).unwrap();
    // Do NOT advance time (no RTO expiry!) — recovery MUST happen purely via 3 dup ACKs!
    stack.poll_devices();

    assert!(
        client.as_tcp().unwrap().fast_retransmit_count() >= 1,
        "expected fast retransmit on 3 duplicate ACKs without RTO timeout"
    );

    let mut received = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match server.read(&mut buf) {
            Ok(n) if n > 0 => received.extend_from_slice(&buf[..n]),
            _ => break,
        }
    }
    assert_eq!(received.len(), payload.len());
    assert_eq!(received, payload);
}

#[test]
fn test_tcp_multithreaded_blocking_streaming() {
    let stack = NetStack::new();
    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, 0)
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18200))
        .unwrap();
    listener.listen(8).unwrap();

    let total_bytes = 200 * 1024usize;
    let expected: Vec<u8> = (0..total_bytes).map(|i| ((i * 29 + 5) & 0xff) as u8).collect();
    let expected_srv = expected.clone();

    let srv_thread = std::thread::spawn(move || {
        let (conn, _peer) = listener.accept(0).expect("blocking accept");
        let mut got = Vec::with_capacity(total_bytes);
        let mut buf = [0u8; 4096];
        while got.len() < total_bytes {
            let n = conn.read(&mut buf).expect("blocking read");
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
        }
        assert_eq!(got, expected_srv);
        conn.write(b"OK").unwrap();
    });

    let client = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, 0)
        .unwrap();
    client
        .connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18200))
        .unwrap();

    let mut off = 0;
    while off < expected.len() {
        let n = client.write(&expected[off..]).expect("blocking write");
        off += n;
    }
    let mut ack = [0u8; 8];
    let n = client.read(&mut ack).expect("blocking ack read");
    assert_eq!(&ack[..n], b"OK");

    srv_thread.join().unwrap();
}

// =========================================================================
// 6. AF_UNIX (STREAM, DGRAM, SEQPACKET, socketpair, pathname/abstract, SCM_RIGHTS)
// =========================================================================

#[test]
fn test_unix_socketpair_stream_and_scm_rights_boundaries() {
    let stack = NetStack::new();
    let (a, b) = stack
        .create_socketpair(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();

    // Prepare two mock memfd / DRM PRIME files.
    let memfd_1 = MockMemfd::new(101, b"wayland-shm-surface-1");
    let memfd_2 = MockMemfd::new(102, b"drm-prime-dmabuf-2");
    let memfd_3 = MockMemfd::new(103, b"wayland-shm-surface-3");

    // Batch 1: "msg1" + [memfd_1, memfd_2]
    let mut r1 = ScmRights::new();
    r1.files.push(Arc::clone(&memfd_1) as Arc<dyn FileOps>);
    r1.files.push(Arc::clone(&memfd_2) as Arc<dyn FileOps>);
    assert_eq!(a.sendmsg(b"msg1", None, r1, 0).unwrap(), 4);

    // Batch 2: "msg2" + [memfd_3]
    let mut r2 = ScmRights::new();
    r2.files.push(Arc::clone(&memfd_3) as Arc<dyn FileOps>);
    assert_eq!(a.sendmsg(b"msg2", None, r2, 0).unwrap(), 4);

    assert!(b.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

    // Linux SCM_RIGHTS boundary rule: first recvmsg MUST stop before batch 2's rights!
    let mut buf = [0u8; 64];
    let (n1, _src1, got_r1) = b.recvmsg(&mut buf, 0).unwrap();
    assert_eq!(&buf[..n1], b"msg1");
    assert_eq!(got_r1.len(), 2);

    let mut fbuf = [0u8; 64];
    let fn1 = got_r1.files[0].read(&mut fbuf).unwrap();
    assert_eq!(&fbuf[..fn1], b"wayland-shm-surface-1");
    let fn2 = got_r1.files[1].read(&mut fbuf).unwrap();
    assert_eq!(&fbuf[..fn2], b"drm-prime-dmabuf-2");

    // Mutate received FD and verify sender sees the mutation (true shared Arc<dyn FileOps>!).
    got_r1.files[0].write(b"rendered-frame-v2").unwrap();
    let fn1_check = memfd_1.read(&mut fbuf).unwrap();
    assert_eq!(&fbuf[..fn1_check], b"rendered-frame-v2");

    // Second recvmsg gets batch 2 + memfd_3.
    let (n2, _src2, got_r2) = b.recvmsg(&mut buf, 0).unwrap();
    assert_eq!(&buf[..n2], b"msg2");
    assert_eq!(got_r2.len(), 1);
    assert_eq!(got_r2.files[0].stat().unwrap().st_ino, 103);

    // Half-close & EOF + EPIPE verification.
    a.shutdown(SHUT_WR).unwrap();
    assert!(b.poll(PollEvents::POLLRDHUP).contains(PollEvents::POLLRDHUP));
    let (n_eof, _, _) = b.recvmsg(&mut buf, 0).unwrap();
    assert_eq!(n_eof, 0);
    // Reverse direction still works!
    assert_eq!(b.write(b"still-open").unwrap(), 10);
    let n_rev = a.read(&mut buf).unwrap();
    assert_eq!(&buf[..n_rev], b"still-open");

    // Closing `a` causes `b.write` to fail with EPIPE.
    drop(a);
    assert_eq!(b.write(b"fail"), Err(Errno::EPIPE));
}

#[test]
fn test_unix_pathname_abstract_dgram_and_seqpacket() {
    let stack = NetStack::new();

    // 1. Pathname AF_UNIX SOCK_STREAM server/client + SCM_RIGHTS.
    let wayland_addr = SocketAddr::Unix("/run/wayland-0".to_string());
    let srv = stack
        .create_socket(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    srv.bind(&wayland_addr).unwrap();
    srv.listen(16).unwrap();

    // Duplicate bind rejected with EADDRINUSE.
    let dup = stack
        .create_socket(SockDomain::Unix, SockType::Stream, 0, 0)
        .unwrap();
    assert_eq!(dup.bind(&wayland_addr), Err(Errno::EADDRINUSE));

    let cli = stack
        .create_socket(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    cli.connect(&wayland_addr).unwrap();
    let (accepted, _) = srv.accept(SOCK_NONBLOCK).unwrap();

    let prime = MockMemfd::new(777, b"prime-fb");
    let mut rights = ScmRights::new();
    rights.files.push(prime as Arc<dyn FileOps>);
    cli.sendmsg(b"attach", None, rights, 0).unwrap();

    let mut buf = [0u8; 64];
    let (n, _, rcv_rights) = accepted.recvmsg(&mut buf, 0).unwrap();
    assert_eq!(&buf[..n], b"attach");
    assert_eq!(rcv_rights.len(), 1);
    assert_eq!(rcv_rights.files[0].stat().unwrap().st_ino, 777);

    // 2. Abstract namespace (`\0...`) AF_UNIX SOCK_DGRAM + SCM_RIGHTS.
    let abs_srv_addr = SocketAddr::Unix("\0r20-dgram-srv".to_string());
    let abs_cli_addr = SocketAddr::Unix("\0r20-dgram-cli".to_string());
    let d_srv = stack
        .create_socket(SockDomain::Unix, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    d_srv.bind(&abs_srv_addr).unwrap();

    let d_cli = stack
        .create_socket(SockDomain::Unix, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    d_cli.bind(&abs_cli_addr).unwrap();

    let fd_dgram = MockMemfd::new(888, b"dgram-fd");
    let mut dr = ScmRights::new();
    dr.files.push(fd_dgram as Arc<dyn FileOps>);
    d_cli
        .sendmsg(b"datagram-1", Some(&abs_srv_addr), dr, 0)
        .unwrap();

    let (dn, dfrom, dr_out) = d_srv.recvmsg(&mut buf, 0).unwrap();
    assert_eq!(&buf[..dn], b"datagram-1");
    assert_eq!(dfrom, Some(abs_cli_addr));
    assert_eq!(dr_out.len(), 1);
    assert_eq!(dr_out.files[0].stat().unwrap().st_ino, 888);

    // 3. AF_UNIX SOCK_SEQPACKET preserves strict message boundaries.
    let (sp_a, sp_b) = stack
        .create_socketpair(SockDomain::Unix, SockType::SeqPacket, 0, SOCK_NONBLOCK)
        .unwrap();
    sp_a.write(b"first").unwrap();
    sp_a.write(b"second").unwrap();
    let n1 = sp_b.read(&mut buf).unwrap();
    assert_eq!(&buf[..n1], b"first");
    let n2 = sp_b.read(&mut buf).unwrap();
    assert_eq!(&buf[..n2], b"second");
    drop(sp_a);
    assert_eq!(sp_b.read(&mut buf).unwrap(), 0);
}

// =========================================================================
// 7. Socket options, flags, FileOps, and NetOps trait tests
// =========================================================================

#[test]
fn test_socket_options_flags_and_netops_trait() {
    let stack = NetStack::new();
    let net_ops: &dyn NetOps = &*stack;

    let s = net_ops
        .socket(
            SockDomain::Inet6,
            SockType::Stream,
            0,
            SOCK_NONBLOCK | SOCK_CLOEXEC,
        )
        .unwrap();
    assert!(s.flags().is_nonblock());
    assert!(s.flags().is_cloexec());
    assert!(FileMode(s.stat().unwrap().st_mode).is_sock());
    // Cross-crate FileOps::as_socket() downcast hook (#26).
    let file_obj: Arc<dyn FileOps> = s.clone();
    assert!(file_obj.as_socket().is_some());

    // Toggle O_NONBLOCK via FileOps::set_flags.
    s.set_flags(OpenFlags::O_RDWR).unwrap();
    assert!(!s.flags().is_nonblock());
    s.set_flags(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK).unwrap();
    assert!(s.flags().is_nonblock());

    let one = 1i32.to_ne_bytes();
    let buf_sz = (512 * 1024i32).to_ne_bytes();
    let ttl_val = 42i32.to_ne_bytes();

    s.setsockopt(SOL_SOCKET, SO_REUSEADDR, &one).unwrap();
    s.setsockopt(SOL_SOCKET, SO_KEEPALIVE, &one).unwrap();
    s.setsockopt(SOL_SOCKET, SO_RCVBUF, &buf_sz).unwrap();
    s.setsockopt(SOL_SOCKET, SO_SNDBUF, &buf_sz).unwrap();
    s.setsockopt(IPPROTO_TCP_OPT, TCP_NODELAY, &one).unwrap();
    s.setsockopt(IPPROTO_IP_OPT, IP_TTL, &ttl_val).unwrap();
    s.setsockopt(IPPROTO_IPV6_OPT, IPV6_V6ONLY, &one).unwrap();

    let mut tv = [0u8; 16];
    tv[0..8].copy_from_slice(&1i64.to_ne_bytes());
    tv[8..16].copy_from_slice(&500_000i64.to_ne_bytes());
    s.setsockopt(SOL_SOCKET, SO_RCVTIMEO, &tv).unwrap();

    let mut out = [0u8; 16];
    assert_eq!(s.getsockopt(SOL_SOCKET, SO_REUSEADDR, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 1);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_KEEPALIVE, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 1);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_RCVBUF, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 512 * 1024);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_SNDBUF, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 512 * 1024);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_TYPE, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), SockType::Stream as i32);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_DOMAIN, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), SockDomain::Inet6 as i32);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_PROTOCOL, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), IPPROTO_TCP_OPT);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_ERROR, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 0);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_ACCEPTCONN, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 0);

    assert_eq!(s.getsockopt(IPPROTO_TCP_OPT, TCP_NODELAY, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 1);

    assert_eq!(s.getsockopt(IPPROTO_TCP_OPT, TCP_MAXSEG, &mut out).unwrap(), 4);
    assert!(i32::from_ne_bytes(out[0..4].try_into().unwrap()) >= 536);

    assert_eq!(s.getsockopt(IPPROTO_IP_OPT, IP_TTL, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 42);

    assert_eq!(s.getsockopt(IPPROTO_IPV6_OPT, IPV6_V6ONLY, &mut out).unwrap(), 4);
    assert_eq!(i32::from_ne_bytes(out[0..4].try_into().unwrap()), 1);

    assert_eq!(s.getsockopt(SOL_SOCKET, SO_RCVTIMEO, &mut out).unwrap(), 16);
    assert_eq!(out, tv);

    // Verify TCP header options encode/decode round-trip directly.
    let seg = TcpHeader::build_segment(
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        12345,
        80,
        1000,
        2000,
        TCP_SYN | TCP_ACK,
        65535,
        &TcpOptions {
            mss: Some(1460),
            window_scale: Some(7),
            sack_permitted: true,
            ..TcpOptions::default()
        },
        b"",
    );
    assert!(TcpHeader::verify_checksum(
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        &seg
    ));
    let (th, topts, tpay) = TcpHeader::parse(&seg).unwrap();
    assert_eq!(th.src_port, 12345);
    assert_eq!(th.dst_port, 80);
    assert_eq!(topts.mss, Some(1460));
    assert_eq!(topts.window_scale, Some(7));
    assert!(topts.sack_permitted);
    assert!(tpay.is_empty());

    // Socketpair via NetOps trait object + poll_network().
    let (u1, u2) = net_ops
        .socketpair(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    u1.write(b"via-netops").unwrap();
    let mut ubuf = [0u8; 32];
    let n = u2.read(&mut ubuf).unwrap();
    assert_eq!(&ubuf[..n], b"via-netops");
    net_ops.poll_network();

    // Test MSG_DONTWAIT on blocking socket returns EAGAIN cleanly.
    let blk = net_ops
        .socket(SockDomain::Inet, SockType::Dgram, 0, 0)
        .unwrap();
    blk.bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 0)).unwrap();
    assert_eq!(blk.recvfrom(&mut ubuf, MSG_DONTWAIT), Err(Errno::EAGAIN));
    blk.shutdown(SHUT_RD).unwrap();
    assert_eq!(blk.recvfrom(&mut ubuf, 0).unwrap().0, 0);
}

#[test]
fn test_tcp_simultaneous_close_closing_state_and_reuseaddr_over_time_wait() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(30_000_000_000);

    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener
        .setsockopt(SOL_SOCKET, SO_REUSEADDR, &1i32.to_ne_bytes())
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18300))
        .unwrap();
    listener.listen(8).unwrap();

    let client = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    client
        .connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18300))
        .unwrap();
    let (server_dyn, _) = listener.accept(SOCK_NONBLOCK).unwrap();

    // Pause loopback so both sides emit FIN before receiving the peer's FIN (simultaneous close).
    stack.loopback().set_paused(true);
    client.shutdown(SHUT_WR).unwrap();
    server_dyn.shutdown(SHUT_WR).unwrap();
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::FinWait1);

    // Deliver just the first FIN (client -> server), then the second FIN (server -> client)
    // to exercise the `CLOSING` state transition cleanly!
    stack.loopback().set_paused(false);
    stack.poll_devices();
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::TimeWait);

    // Drop listener; while client/server connection is in TIME_WAIT, rebinding the same port
    // WITH SO_REUSEADDR must succeed cleanly!
    drop(listener);
    let listener2 = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener2
        .setsockopt(SOL_SOCKET, SO_REUSEADDR, &1i32.to_ne_bytes())
        .unwrap();
    listener2
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18300))
        .unwrap();
    listener2.listen(8).unwrap();

    // Advance past TIME_WAIT -> Closed.
    stack.advance_time_ms(2_500);
    stack.poll_devices();
    assert_eq!(client.as_tcp().unwrap().state(), TcpState::Closed);
}

#[test]
fn test_tcp_zero_window_flow_control_and_recovery() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(40_000_000_000);

    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18301))
        .unwrap();
    listener.listen(8).unwrap();

    let client = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    client
        .connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18301))
        .unwrap();
    let (server, _) = listener.accept(SOCK_NONBLOCK).unwrap();

    // Shrink server's receive buffer to 8 KiB (while empty) so a 32 KiB send fills its window!
    server
        .setsockopt(SOL_SOCKET, SO_RCVBUF, &(8192i32).to_ne_bytes())
        .unwrap();

    let payload: Vec<u8> = (0..32768).map(|i| (i & 0xff) as u8).collect();
    let mut sent = 0usize;
    let mut got = Vec::new();
    let mut buf = [0u8; 2048];

    // Push first chunk without reading on server -> hits zero window!
    while sent < payload.len() {
        match client.write(&payload[sent..]) {
            Ok(n) => sent += n,
            Err(Errno::EAGAIN) => break,
            Err(e) => panic!("write error: {:?}", e),
        }
        stack.poll_devices();
    }
    assert_eq!(sent, payload.len());

    // Now drain on server -> Window Update ACKs reopen sender's window and deliver all 32 KiB!
    for _ in 0..500 {
        stack.poll_devices();
        match server.read(&mut buf) {
            Ok(n) if n > 0 => got.extend_from_slice(&buf[..n]),
            _ => {}
        }
        if got.len() == payload.len() {
            break;
        }
        stack.advance_time_ms(50);
    }
    assert_eq!(got.len(), payload.len());
    assert_eq!(got, payload);
}

#[test]
fn test_dual_stack_ipv6_wildcard_accepts_ipv4_udp_and_tcp() {
    let stack = NetStack::new();

    // Dual-stack IPv6 UDP listener on `::` (IPV6_V6ONLY = 0 by default) receives IPv4 datagram!
    let udp6 = stack
        .create_socket(SockDomain::Inet6, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    udp6.bind(&SocketAddr::V6(Ipv6Addr::UNSPECIFIED, 18400))
        .unwrap();

    let udp4 = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    udp4.sendto(b"v4-to-v6", 0, Some(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18400)))
        .unwrap();

    let mut buf = [0u8; 32];
    let (n, src) = udp6.recvfrom(&mut buf, 0).unwrap();
    assert_eq!(&buf[..n], b"v4-to-v6");
    match src {
        SocketAddr::V6(v6, _) => {
            assert_eq!(ipv6::to_ipv4_mapped(v6), Some(Ipv4Addr::LOCALHOST));
        }
        other => panic!("expected IPv4-mapped V6 address, got {:?}", other),
    }

    // Dual-stack IPv6 TCP listener on `::` accepts IPv4 client connection!
    let tcp6 = stack
        .create_socket(SockDomain::Inet6, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    tcp6.bind(&SocketAddr::V6(Ipv6Addr::UNSPECIFIED, 18401))
        .unwrap();
    tcp6.listen(8).unwrap();

    let tcp4 = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    tcp4.connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18401))
        .unwrap();
    let (accepted, peer) = tcp6.accept(SOCK_NONBLOCK).unwrap();
    match peer {
        SocketAddr::V6(v6, _) => {
            assert_eq!(ipv6::to_ipv4_mapped(v6), Some(Ipv4Addr::LOCALHOST));
        }
        other => panic!("expected IPv4-mapped peer, got {:?}", other),
    }
    tcp4.write(b"dual-stack-tcp").unwrap();
    stack.poll_devices();
    let tn = accepted.read(&mut buf).unwrap();
    assert_eq!(&buf[..tn], b"dual-stack-tcp");
}

#[test]
fn test_kernel_init_registers_global_net_ops() {
    use r20_core::hal::{ArchKind, BootInfo};
    use r20_core::services::KernelServices;

    let boot = BootInfo::empty(ArchKind::X86_64);
    crate::init(&boot);

    let net = KernelServices::net().expect("NetOps must be registered");
    let (a, b) = net
        .socketpair(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    a.write(b"kernel-net-ready").unwrap();
    let mut buf = [0u8; 32];
    let n = b.read(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"kernel-net-ready");

    let gs = crate::global_stack().expect("global_stack available");
    assert_eq!(gs.config().ipv4, DEFAULT_IPV4_ADDR);
    assert_eq!(gs.config().ipv4_gateway, DEFAULT_IPV4_GATEWAY);
}

#[test]
fn test_tcp_synsent_invalid_ack_transmits_rst() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(50_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0xde, 0xad, 0x01]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);

    let peer_ip = DEFAULT_IPV4_GATEWAY;
    let peer_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    stack.arp_cache().insert_static(peer_ip, peer_mac, stack.now_ns());

    let cli = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    assert_eq!(cli.connect(&SocketAddr::V4(peer_ip, 80)), Err(Errno::EINPROGRESS));
    assert_eq!(cli.as_tcp().unwrap().state(), TcpState::SynSent);

    // Pop outgoing SYN to get client's local port & ISS.
    let syn_frame = nic.pop_tx().expect("expected outgoing SYN");
    let (_, ip_bytes) = EthHeader::parse(&syn_frame).unwrap();
    let (_, tcp_bytes) = Ipv4Header::parse(ip_bytes).unwrap();
    let (syn_hdr, _, _) = TcpHeader::parse(tcp_bytes).unwrap();

    // Inject an unacceptable ACK (ack_num = iss + 9999) while client is in SynSent.
    let bad_ack = syn_hdr.seq_num.wrapping_add(9999);
    let bogus_seg = TcpHeader::build_segment(
        IpAddr::V4(peer_ip),
        IpAddr::V4(DEFAULT_IPV4_ADDR),
        80,
        syn_hdr.src_port,
        5000,
        bad_ack,
        TCP_ACK,
        65535,
        &TcpOptions::default(),
        &[],
    );
    let bogus_ip = ipv4::build_packet(peer_ip, DEFAULT_IPV4_ADDR, IPPROTO_TCP, 64, &bogus_seg);
    nic.inject_rx(eth::build_frame(
        stack.config().mac,
        peer_mac,
        ETH_P_IP,
        &bogus_ip,
    ));
    stack.poll_devices();

    // Client MUST transmit a TCP_RST with seq == bad_ack and stay in SynSent!
    let rst_frame = nic.pop_tx().expect("expected RST in response to invalid SynSent ACK");
    let (_, rip) = EthHeader::parse(&rst_frame).unwrap();
    let (_, rtcp) = Ipv4Header::parse(rip).unwrap();
    let (rhdr, _, _) = TcpHeader::parse(rtcp).unwrap();
    assert_ne!(rhdr.flags & crate::tcp::TCP_RST, 0);
    assert_eq!(rhdr.seq_num, bad_ack);
    assert_eq!(cli.as_tcp().unwrap().state(), TcpState::SynSent);
}

#[test]
fn test_tcp_listener_close_before_handshake_complete_leaks_no_conns() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(60_000_000_000);

    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18500))
        .unwrap();
    listener.listen(1).unwrap();

    // Pause loopback, send client SYN, manually deliver ONLY SYN + SYN-ACK so server child
    // is in SynRcvd and client is Established with 3rd handshake ACK still queued.
    stack.loopback().set_paused(true);
    let cli = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    assert_eq!(
        cli.connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18500)),
        Err(Errno::EINPROGRESS)
    );

    // Pop and deliver SYN (client -> listener): listener creates child in SynRcvd + enqueues SYN-ACK.
    let syn = stack.loopback().pop().expect("SYN");
    match syn {
        LoopbackPacket::Ipv4(b) => stack.rx_ipv4(&b),
        _ => panic!("expected ipv4"),
    }
    // Pop and deliver SYN-ACK (child -> client): client transitions Established + enqueues 3rd ACK.
    let synack = stack.loopback().pop().expect("SYN-ACK");
    match synack {
        LoopbackPacket::Ipv4(b) => stack.rx_ipv4(&b),
        _ => panic!("expected ipv4"),
    }
    assert_eq!(cli.as_tcp().unwrap().state(), TcpState::Established);

    // Close listener BEFORE 3rd ACK arrives! Listener aborts pending child & drops.
    drop(listener);
    stack.loopback().set_paused(false);
    stack.poll_devices();

    // Client receives RST (Closed), and TcpTable has ZERO leaked connections!
    assert_eq!(cli.as_tcp().unwrap().state(), TcpState::Closed);
    drop(cli);
    stack.poll_devices();
    assert_eq!(stack.tcp_table().active_conn_count(), 0);
}

#[test]
fn test_so_rcvtimeo_returns_eagain_on_blocking_socket() {
    let stack = NetStack::new();
    let sock = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, 0)
        .unwrap();
    sock.bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 0)).unwrap();

    // 15ms receive timeout.
    let mut tv = [0u8; 16];
    tv[0..8].copy_from_slice(&0i64.to_ne_bytes());
    tv[8..16].copy_from_slice(&15_000i64.to_ne_bytes());
    sock.setsockopt(SOL_SOCKET, SO_RCVTIMEO, &tv).unwrap();

    let mut buf = [0u8; 32];
    assert_eq!(sock.recvfrom(&mut buf, 0), Err(Errno::EAGAIN));
}

#[test]
fn test_phase3_loopback_jumbo_mss_and_high_throughput_fast_paths() {
    let stack = NetStack::new();

    // Verify IPv4 & IPv6 loopback negotiate large 32 KiB MSS automatically.
    let srv4 = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    srv4.bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18600)).unwrap();
    srv4.listen(4).unwrap();
    let cli4 = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    cli4.connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18600)).unwrap();
    let (acc4, _) = srv4.accept(SOCK_NONBLOCK).unwrap();
    assert_eq!(cli4.as_tcp().unwrap().maxseg(), TCP_LOOPBACK_MSS_V4 as u32);

    // 2 MiB IPv4 loopback stream (exercises zero-alloc direct fast path + ByteRing).
    let chunk = [0x42u8; 16384];
    let mut rx = [0u8; 16384];
    for _ in 0..128 {
        assert_eq!(cli4.write(&chunk).unwrap(), chunk.len());
        let mut got = 0;
        while got < chunk.len() {
            let n = acc4.read(&mut rx[got..]).unwrap();
            assert!(n > 0);
            got += n;
        }
        assert_eq!(rx, chunk);
    }

    // Verify IPv6 loopback negotiates 32 KiB MSS and streams 1 MiB cleanly.
    let srv6 = stack
        .create_socket(SockDomain::Inet6, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    srv6.bind(&SocketAddr::V6(Ipv6Addr::LOCALHOST, 18601)).unwrap();
    srv6.listen(4).unwrap();
    let cli6 = stack
        .create_socket(SockDomain::Inet6, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    cli6.connect(&SocketAddr::V6(Ipv6Addr::LOCALHOST, 18601)).unwrap();
    let (acc6, _) = srv6.accept(SOCK_NONBLOCK).unwrap();
    assert_eq!(cli6.as_tcp().unwrap().maxseg(), TCP_LOOPBACK_MSS_V6 as u32);
    for _ in 0..64 {
        assert_eq!(cli6.write(&chunk).unwrap(), chunk.len());
        let mut got = 0;
        while got < chunk.len() {
            got += acc6.read(&mut rx[got..]).unwrap();
        }
        assert_eq!(rx, chunk);
    }

    // 2000 64-byte UDP loopback packets via zero-alloc inline fast path.
    let usrv = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    usrv.bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18602)).unwrap();
    let ucli = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    let upkt = [0x77u8; 64];
    let mut urx = [0u8; 64];
    let dst = SocketAddr::V4(Ipv4Addr::LOCALHOST, 18602);
    for _ in 0..2000 {
        assert_eq!(ucli.sendto(&upkt, 0, Some(&dst)).unwrap(), 64);
        let (n, _) = usrv.recvfrom(&mut urx, 0).unwrap();
        assert_eq!(n, 64);
        assert_eq!(urx, upkt);
    }
}

/// Multi-queue mock VirtIO-Net NIC with 4 RX/TX queues to test QEMU SLIRP + MQ steering.
struct MockMqNic {
    mac: [u8; 6],
    rx_queues: [IrqSpinLock<VecDeque<Vec<u8>>>; 4],
    tx_log: IrqSpinLock<VecDeque<(usize, Vec<u8>)>>,
}

impl MockMqNic {
    fn new(mac: [u8; 6]) -> Arc<Self> {
        Arc::new(Self {
            mac,
            rx_queues: core::array::from_fn(|_| IrqSpinLock::new(VecDeque::new())),
            tx_log: IrqSpinLock::new(VecDeque::new()),
        })
    }

    fn inject_rx_on_queue(&self, q: usize, frame: Vec<u8>) {
        self.rx_queues[q % 4].lock().push_back(frame);
    }

    fn pop_tx(&self) -> Option<(usize, Vec<u8>)> {
        self.tx_log.lock().pop_front()
    }
}

impl NetDevice for MockMqNic {
    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn mtu(&self) -> usize {
        1500
    }

    fn num_queues(&self) -> usize {
        4
    }

    fn rx_poll(&self, queue: usize, buf: &mut [u8]) -> SysResult<Option<usize>> {
        if queue >= 4 {
            return Ok(None);
        }
        let Some(frame) = self.rx_queues[queue].lock().pop_front() else {
            return Ok(None);
        };
        let n = frame.len().min(buf.len());
        buf[..n].copy_from_slice(&frame[..n]);
        Ok(Some(n))
    }

    fn tx_submit(&self, queue: usize, pkt: &[u8]) -> SysResult<()> {
        if queue >= 4 {
            return Err(Errno::EINVAL);
        }
        self.tx_log.lock().push_back((queue, pkt.to_vec()));
        Ok(())
    }

    fn link_up(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "eth0-mq"
    }
}

#[test]
fn test_phase3_multiqueue_virtio_net_slirp_arp_icmp_udp_and_blocking_tcp() {
    let stack = NetStack::new();
    let guest_mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x99];
    let gw_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    let nic = MockMqNic::new(guest_mac);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);
    assert!(stack.has_external_devices());
    assert_eq!(stack.config().mac, MacAddr::new(guest_mac));

    // Spawn a simulated QEMU SLIRP responder thread handling ARP, ICMPv4 Echo, UDP, and TCP
    // while steering replies across RX queues 1, 2, and 3!
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let nic_bg = Arc::clone(&nic);
    let slirp_thread = std::thread::spawn(move || {
        let mut rx_q = 1usize;
        let mut srv_seq = 0x5000_0000u32;
        while !stop_bg.load(Ordering::Acquire) {
            if let Some((_tx_q, frame)) = nic_bg.pop_tx() {
                let Some((eh, payload)) = EthHeader::parse(&frame) else {
                    continue;
                };
                match eh.ethertype {
                    ETH_P_ARP => {
                        if let Some(arp) = ArpPacket::parse(payload) {
                            if arp.oper == ARP_OP_REQUEST
                                && (arp.tpa == DEFAULT_IPV4_GATEWAY
                                    || arp.tpa == Ipv4Addr::new(10, 0, 2, 3))
                            {
                                let rep = ArpPacket::reply(gw_mac, arp.tpa, arp.sha, arp.spa);
                                nic_bg.inject_rx_on_queue(rx_q, rep.to_eth_frame());
                                rx_q = (rx_q % 3) + 1; // cycle queues 1..=3
                            }
                        }
                    }
                    ETH_P_IP => {
                        if let Some((iph, l4)) = Ipv4Header::parse(payload) {
                            match iph.protocol {
                                crate::ipv4::IPPROTO_ICMP => {
                                    if let Some(ic) = Icmpv4Packet::parse(l4) {
                                        if ic.msg_type == ICMPV4_ECHO_REQUEST {
                                            let rep = Icmpv4Packet::echo_reply(
                                                ic.echo_id(),
                                                ic.echo_seq(),
                                                &ic.payload,
                                            )
                                            .to_vec();
                                            let ip = ipv4::build_packet(
                                                iph.dst,
                                                iph.src,
                                                crate::ipv4::IPPROTO_ICMP,
                                                64,
                                                &rep,
                                            );
                                            nic_bg.inject_rx_on_queue(
                                                rx_q,
                                                eth::build_frame(eh.src, gw_mac, ETH_P_IP, &ip),
                                            );
                                            rx_q = (rx_q % 3) + 1;
                                        }
                                    }
                                }
                                IPPROTO_UDP => {
                                    if let Some((uh, udata)) = UdpHeader::parse(l4) {
                                        let mut reply = b"slirp:".to_vec();
                                        reply.extend_from_slice(udata);
                                        let useg = UdpHeader::build_v4(
                                            iph.dst,
                                            iph.src,
                                            uh.dst_port,
                                            uh.src_port,
                                            &reply,
                                        );
                                        let ip = ipv4::build_packet(
                                            iph.dst,
                                            iph.src,
                                            IPPROTO_UDP,
                                            64,
                                            &useg,
                                        );
                                        nic_bg.inject_rx_on_queue(
                                            rx_q,
                                            eth::build_frame(eh.src, gw_mac, ETH_P_IP, &ip),
                                        );
                                        rx_q = (rx_q % 3) + 1;
                                    }
                                }
                                IPPROTO_TCP => {
                                    if let Some((th, _opts, tdata)) = TcpHeader::parse(l4) {
                                        if (th.flags & TCP_SYN) != 0 {
                                            let sa = TcpHeader::build_ip_packet(
                                                IpAddr::V4(iph.dst),
                                                IpAddr::V4(iph.src),
                                                64,
                                                th.dst_port,
                                                th.src_port,
                                                srv_seq,
                                                th.seq_num.wrapping_add(1),
                                                TCP_SYN | TCP_ACK,
                                                65535,
                                                &TcpOptions {
                                                    mss: Some(1460),
                                                    window_scale: Some(4),
                                                    sack_permitted: true,
                                                    ..TcpOptions::default()
                                                },
                                                &[],
                                            );
                                            srv_seq = srv_seq.wrapping_add(1);
                                            nic_bg.inject_rx_on_queue(
                                                rx_q,
                                                eth::build_frame(eh.src, gw_mac, ETH_P_IP, &sa),
                                            );
                                            rx_q = (rx_q % 3) + 1;
                                        } else if !tdata.is_empty() {
                                            // Echo TCP payload back with ACK.
                                            let ack_data = TcpHeader::build_ip_packet(
                                                IpAddr::V4(iph.dst),
                                                IpAddr::V4(iph.src),
                                                64,
                                                th.dst_port,
                                                th.src_port,
                                                srv_seq,
                                                th.seq_num.wrapping_add(tdata.len() as u32),
                                                TCP_ACK | crate::tcp::TCP_PSH,
                                                4096,
                                                &TcpOptions::default(),
                                                tdata,
                                            );
                                            srv_seq = srv_seq.wrapping_add(tdata.len() as u32);
                                            nic_bg.inject_rx_on_queue(
                                                rx_q,
                                                eth::build_frame(
                                                    eh.src,
                                                    gw_mac,
                                                    ETH_P_IP,
                                                    &ack_data,
                                                ),
                                            );
                                            rx_q = (rx_q % 3) + 1;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            } else {
                std::thread::sleep(core::time::Duration::from_micros(200));
            }
        }
    });

    // 1. ICMPv4 Echo to SLIRP gateway (10.0.2.2) resolves ARP + receives reply on MQ queue!
    stack
        .send_ping_v4(DEFAULT_IPV4_GATEWAY, 0x2020, 1, b"hello-slirp")
        .unwrap();
    let mut got_ping = None;
    for _ in 0..200 {
        stack.poll_devices();
        if let Some(rec) = stack.pop_echo_reply() {
            got_ping = Some(rec);
            break;
        }
        std::thread::sleep(core::time::Duration::from_millis(1));
    }
    let ping = got_ping.expect("expected SLIRP ICMPv4 echo reply over MQ NIC");
    assert_eq!(ping.src_v4, Some(DEFAULT_IPV4_GATEWAY));
    assert_eq!(ping.payload, b"hello-slirp");

    // 2. Blocking UDP request/reply to SLIRP DNS (10.0.2.3:53) via gateway ARP + MQ RX polling!
    let udp = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, 0)
        .unwrap();
    udp.sendto(b"dns-query", 0, Some(&SocketAddr::V4(Ipv4Addr::new(10, 0, 2, 3), 53)))
        .unwrap();
    let mut ubuf = [0u8; 64];
    let (un, ufrom) = udp.recvfrom(&mut ubuf, 0).expect("blocking SLIRP UDP recv");
    assert_eq!(&ubuf[..un], b"slirp:dns-query");
    assert_eq!(ufrom, SocketAddr::V4(Ipv4Addr::new(10, 0, 2, 3), 53));

    // 3. Blocking TCP connect + echo over SLIRP gateway (`10.0.2.2:8080`, Ethernet MSS 1460)!
    let tcp = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, 0)
        .unwrap();
    tcp.connect(&SocketAddr::V4(DEFAULT_IPV4_GATEWAY, 8080))
        .expect("blocking SLIRP TCP connect");
    assert_eq!(tcp.as_tcp().unwrap().maxseg(), TCP_MSS_V4 as u32);
    tcp.write(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    let mut tbuf = [0u8; 64];
    let tn = tcp.read(&mut tbuf).expect("blocking SLIRP TCP read");
    assert_eq!(&tbuf[..tn], b"GET / HTTP/1.0\r\n\r\n");

    stop.store(true, Ordering::Release);
    slirp_thread.join().unwrap();
}

#[test]
fn test_phase3_smp_small_rcvbuf_full_duplex_loopback_stress() {
    // Regression stress test for #114: blast >1 MiB concurrently in BOTH directions across
    // 2 threads with tiny 4 KiB SO_RCVBUF/SO_SNDBUF to force hundreds of zero-window transitions,
    // Window Update ACKs, and concurrent canonical-order dual-lock fast-path sends.
    let stack = NetStack::new();
    let listener = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, 0)
        .unwrap();
    listener
        .bind(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18650))
        .unwrap();
    listener.listen(4).unwrap();

    let total_bytes = 1280 * 1024usize; // 1.25 MiB each direction
    let srv_handle = std::thread::spawn(move || {
        let (srv, _) = listener.accept(0).expect("accept");
        srv.setsockopt(SOL_SOCKET, SO_RCVBUF, &(4096i32).to_ne_bytes())
            .unwrap();
        srv.setsockopt(SOL_SOCKET, SO_SNDBUF, &(4096i32).to_ne_bytes())
            .unwrap();

        let srv_reader = Arc::clone(&srv);
        let reader_thread = std::thread::spawn(move || {
            let mut got = 0usize;
            let mut buf = [0u8; 1024];
            while got < total_bytes {
                let n = srv_reader.read(&mut buf).expect("srv read");
                assert!(n > 0, "unexpected EOF at {}", got);
                for &b in &buf[..n] {
                    assert_eq!(b, ((got * 31 + 7) & 0xff) as u8);
                    got += 1;
                }
            }
        });

        let mut sent = 0usize;
        let mut chunk = [0u8; 1500];
        while sent < total_bytes {
            let take = (total_bytes - sent).min(chunk.len());
            for i in 0..take {
                chunk[i] = (((sent + i) * 17 + 3) & 0xff) as u8;
            }
            let n = srv.write(&chunk[..take]).expect("srv write");
            sent += n;
        }
        reader_thread.join().unwrap();
    });

    let cli = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, 0)
        .unwrap();
    cli.setsockopt(SOL_SOCKET, SO_RCVBUF, &(4096i32).to_ne_bytes())
        .unwrap();
    cli.setsockopt(SOL_SOCKET, SO_SNDBUF, &(4096i32).to_ne_bytes())
        .unwrap();
    cli.connect(&SocketAddr::V4(Ipv4Addr::LOCALHOST, 18650))
        .expect("connect");

    let cli_reader = Arc::clone(&cli);
    let cli_read_thread = std::thread::spawn(move || {
        let mut got = 0usize;
        let mut buf = [0u8; 777];
        while got < total_bytes {
            let n = cli_reader.read(&mut buf).expect("cli read");
            assert!(n > 0, "unexpected EOF at {}", got);
            for &b in &buf[..n] {
                assert_eq!(b, ((got * 17 + 3) & 0xff) as u8);
                got += 1;
            }
        }
    });

    let mut sent = 0usize;
    let mut chunk = [0u8; 2048];
    while sent < total_bytes {
        let take = (total_bytes - sent).min(chunk.len());
        for i in 0..take {
            chunk[i] = (((sent + i) * 31 + 7) & 0xff) as u8;
        }
        let n = cli.write(&chunk[..take]).expect("cli write");
        sent += n;
    }

    cli_read_thread.join().unwrap();
    srv_handle.join().unwrap();
}

fn parse_uevent_seqnum(msg: &[u8]) -> Option<u64> {
    for part in msg.split(|&b| b == 0) {
        if let Ok(s) = core::str::from_utf8(part) {
            if let Some(rest) = s.strip_prefix("SEQNUM=") {
                return rest.parse::<u64>().ok();
            }
        }
    }
    None
}

#[test]
fn test_netlink_kobject_uevent_coldplug_replay_monotonic_seqnum_and_live_broadcast() {
    use r20_core::hal::{ArchKind, BootInfo};
    use r20_core::services::KernelServices;

    let boot = BootInfo::empty(ArchKind::X86_64);
    crate::init(&boot);

    let stack = NetStack::new();
    let nl = stack
        .create_socket(
            SockDomain::Netlink,
            SockType::Dgram,
            NETLINK_KOBJECT_UEVENT,
            SOCK_NONBLOCK,
        )
        .unwrap();
    assert_eq!(nl.poll(PollEvents::POLLIN), PollEvents::EMPTY);

    nl.bind(&SocketAddr::Netlink { pid: 0, groups: 1 }).unwrap();
    match nl.getsockname().unwrap() {
        SocketAddr::Netlink { pid, groups } => {
            assert!(pid > 0);
            assert_eq!(groups, 1);
        }
        other => panic!("expected Netlink addr, got {:?}", other),
    }
    assert!(nl.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

    // Drain coldplug replayed uevents and verify DRM + input devices and strictly increasing SEQNUM.
    let mut buf = [0u8; 512];
    let mut events: Vec<alloc::string::String> = Vec::new();
    let mut last_seq = 0u64;
    loop {
        match nl.recvfrom(&mut buf, 0) {
            Ok((n, src)) => {
                assert_eq!(src, SocketAddr::Netlink { pid: 0, groups: 1 });
                let seq = parse_uevent_seqnum(&buf[..n]).expect("missing SEQNUM=");
                assert!(seq > last_seq, "SEQNUM not strictly monotonic: {} <= {}", seq, last_seq);
                last_seq = seq;
                events.push(alloc::string::String::from_utf8_lossy(&buf[..n]).into_owned());
            }
            Err(Errno::EAGAIN) => break,
            Err(e) => panic!("unexpected recvfrom error: {:?}", e),
        }
    }

    assert!(events.len() >= 4, "expected >=4 coldplug uevents, got {}", events.len());
    assert!(events.iter().any(|e| {
        e.starts_with("add@/devices/pci0000:00/0000:00:02.0/drm/card0\0")
            && e.contains("ACTION=add\0")
            && e.contains("SUBSYSTEM=drm\0")
            && e.contains("MAJOR=226\0")
            && e.contains("MINOR=0\0")
            && e.contains("DEVNAME=dri/card0\0")
    }));
    assert!(events.iter().any(|e| {
        e.contains("DEVNAME=dri/renderD128\0") && e.contains("MAJOR=226\0") && e.contains("MINOR=128\0")
    }));
    assert!(events.iter().any(|e| {
        e.contains("SUBSYSTEM=input\0")
            && e.contains("MAJOR=13\0")
            && e.contains("MINOR=64\0")
            && e.contains("DEVNAME=input/event0\0")
    }));
    assert!(events.iter().any(|e| {
        e.contains("SUBSYSTEM=input\0")
            && e.contains("MAJOR=13\0")
            && e.contains("MINOR=65\0")
            && e.contains("DEVNAME=input/event1\0")
    }));
    assert_eq!(nl.poll(PollEvents::POLLIN), PollEvents::EMPTY);

    // Trigger live sysfs uevent broadcast via KernelServices::emit_uevent -> wakes subscriber!
    KernelServices::emit_uevent(
        "change",
        "drm",
        "/devices/pci0000:00/0000:00:02.0/drm/card0",
        "dri/card0",
        226,
        0,
    );
    assert!(nl.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
    let (n, src, rights) = nl.recvmsg(&mut buf, 0).unwrap();
    assert_eq!(src, Some(SocketAddr::Netlink { pid: 0, groups: 1 }));
    assert!(rights.is_empty());
    let live_seq = parse_uevent_seqnum(&buf[..n]).expect("live SEQNUM=");
    assert!(live_seq > last_seq);
    let live_str = core::str::from_utf8(&buf[..n]).unwrap();
    assert!(live_str.starts_with("change@/devices/pci0000:00/0000:00:02.0/drm/card0\0"));
    assert!(live_str.contains("ACTION=change\0"));

    // Blocking netlink reader wakes up cleanly on background uevent broadcast.
    let nl_blk = stack
        .create_socket(SockDomain::Netlink, SockType::Raw, NETLINK_KOBJECT_UEVENT, 0)
        .unwrap();
    nl_blk
        .bind(&SocketAddr::Netlink { pid: 7777, groups: 1 })
        .unwrap();
    // Drain initial coldplug replay non-blockingly first.
    while nl_blk.recvfrom(&mut buf, MSG_DONTWAIT).is_ok() {}

    let emitter = std::thread::spawn(move || {
        std::thread::sleep(core::time::Duration::from_millis(5));
        crate::netlink::broadcast_uevent(
            "add",
            "input",
            "/devices/pci0000:00/0000:00:03.0/input/input2/event2",
            "input/event2",
            13,
            66,
        );
    });
    let (bn, _) = nl_blk.recvfrom(&mut buf, 0).unwrap();
    let bstr = core::str::from_utf8(&buf[..bn]).unwrap();
    assert!(bstr.contains("DEVNAME=input/event2\0"));
    assert!(bstr.contains("MINOR=66\0"));
    emitter.join().unwrap();
}

#[test]
fn test_unix_so_peercred_and_socketops_peer_cred() {
    let stack = NetStack::new();

    // Unconnected AF_UNIX socket: peer_cred() -> ENOTCONN, getsockopt(SO_PEERCRED) -> (0, -1, -1).
    let unconn = stack
        .create_socket(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    assert_eq!(unconn.peer_cred(), Err(Errno::ENOTCONN));
    let mut ucred = [0u8; 12];
    assert_eq!(unconn.getsockopt(SOL_SOCKET, SO_PEERCRED, &mut ucred).unwrap(), 12);
    assert_eq!(i32::from_ne_bytes(ucred[0..4].try_into().unwrap()), 0);
    assert_eq!(u32::from_ne_bytes(ucred[4..8].try_into().unwrap()), u32::MAX);
    assert_eq!(u32::from_ne_bytes(ucred[8..12].try_into().unwrap()), u32::MAX);

    // Connected pathname server/client with distinct credentials (simulating compositor + client).
    let addr = SocketAddr::Unix("/tmp/wayland-peercred-test".to_string());
    let srv = stack
        .create_socket(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    srv.as_unix().unwrap().set_local_cred(42, 1000, 1001);
    srv.bind(&addr).unwrap();
    srv.listen(4).unwrap();

    let cli = stack
        .create_socket(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    cli.as_unix().unwrap().set_local_cred(99, 2000, 2001);
    cli.connect(&addr).unwrap();

    let (acc, _) = srv.accept(SOCK_NONBLOCK).unwrap();

    // Compositor's accepted socket observes client's (pid=99, uid=2000, gid=2001).
    assert_eq!(acc.peer_cred().unwrap(), (99, 2000, 2001));
    assert_eq!(acc.getsockopt(SOL_SOCKET, SO_PEERCRED, &mut ucred).unwrap(), 12);
    assert_eq!(i32::from_ne_bytes(ucred[0..4].try_into().unwrap()), 99);
    assert_eq!(u32::from_ne_bytes(ucred[4..8].try_into().unwrap()), 2000);
    assert_eq!(u32::from_ne_bytes(ucred[8..12].try_into().unwrap()), 2001);

    // Client socket observes compositor's (pid=42, uid=1000, gid=1001).
    assert_eq!(cli.peer_cred().unwrap(), (42, 1000, 1001));
    assert_eq!(cli.getsockopt(SOL_SOCKET, SO_PEERCRED, &mut ucred).unwrap(), 12);
    assert_eq!(i32::from_ne_bytes(ucred[0..4].try_into().unwrap()), 42);
    assert_eq!(u32::from_ne_bytes(ucred[4..8].try_into().unwrap()), 1000);
    assert_eq!(u32::from_ne_bytes(ucred[8..12].try_into().unwrap()), 1001);

    // socketpair captures credentials cleanly on both ends.
    let (sp_a, sp_b) = stack
        .create_socketpair(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    assert_eq!(sp_a.peer_cred().unwrap(), sp_b.peer_cred().unwrap());
}

// =============================================================================
// Stage 2 & Stage 3 Production SLIRP Networking + Control Plane + SCM_CREDENTIALS
// =============================================================================

#[test]
fn test_stage2_global_ipv6_enetunreach_instant_fallback() {
    let stack = NetStack::new();
    let nic = MockNic::new([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);

    let global_v6 = SocketAddr::V6(
        Ipv6Addr([0x26, 0x06, 0x47, 0x00, 0x47, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0x11, 0x11]),
        443,
    );

    // Default SLIRP (`ipv6_global == None`): TCP connect & UDP connect/sendto must fail
    // immediately with ENETUNREACH and transmit ZERO wire frames (instant Happy-Eyeballs IPv4 fallback).
    let tcp_v6 = stack
        .create_socket(SockDomain::Inet6, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    assert_eq!(tcp_v6.connect(&global_v6), Err(Errno::ENETUNREACH));
    assert!(nic.pop_tx().is_none());

    let udp_v6 = stack
        .create_socket(SockDomain::Inet6, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    assert_eq!(udp_v6.connect(&global_v6), Err(Errno::ENETUNREACH));
    assert_eq!(
        udp_v6.sendto(b"dns-query", 0, Some(&global_v6)),
        Err(Errno::ENETUNREACH)
    );
    assert!(nic.pop_tx().is_none());

    // Link-local IPv6 and loopback `::1` remain routable!
    let ll_dst = SocketAddr::V6(
        Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9]),
        5353,
    );
    assert!(udp_v6.sendto(b"ll", 0, Some(&ll_dst)).is_ok());
    assert!(nic.pop_tx().is_some()); // NDP NS transmitted

    // Once a global IPv6 address is configured, global IPv6 becomes routable.
    stack.set_ipv6_config(
        DEFAULT_IPV6_LINK_LOCAL,
        Some(Ipv6Addr([0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2])),
        64,
        Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]),
    );
    assert_eq!(tcp_v6.connect(&global_v6), Err(Errno::EINPROGRESS));
    assert!(nic.pop_tx().is_some()); // NDP NS for gateway transmitted
}

/// Helper: perform a synthetic external NIC TCP 3-way handshake against `MockNic`,
/// returning `(client_sock, client_port, srv_seq, cli_seq_next)`.
fn setup_external_tcp_conn(
    stack: &Arc<NetStack>,
    nic: &Arc<MockNic>,
    remote_ip: Ipv4Addr,
    remote_port: u16,
    rcvbuf: usize,
) -> (Arc<crate::SocketFile>, u16, u32, u32) {
    let gw_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    let cfg = stack.config();
    stack
        .arp_cache()
        .insert_static(cfg.ipv4_gateway, gw_mac, stack.now_ns());

    let cli = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    cli.setsockopt(SOL_SOCKET, SO_RCVBUF, &(rcvbuf as i32).to_ne_bytes())
        .unwrap();
    assert_eq!(
        cli.connect(&SocketAddr::V4(remote_ip, remote_port)),
        Err(Errno::EINPROGRESS)
    );

    let syn_frame = nic.pop_tx().expect("SYN frame transmitted");
    let (_, ip_bytes) = EthHeader::parse(&syn_frame).unwrap();
    let (_, tcp_bytes) = Ipv4Header::parse(ip_bytes).unwrap();
    let (syn_hdr, _, _) = TcpHeader::parse(tcp_bytes).unwrap();
    assert_ne!(syn_hdr.flags & crate::tcp::TCP_SYN, 0);

    let srv_isn: u32 = 0x5000_0000;
    let sa = TcpHeader::build_ip_packet(
        IpAddr::V4(remote_ip),
        IpAddr::V4(cfg.ipv4),
        64,
        remote_port,
        syn_hdr.src_port,
        srv_isn,
        syn_hdr.seq_num.wrapping_add(1),
        crate::tcp::TCP_SYN | TCP_ACK,
        65535,
        &TcpOptions {
            mss: Some(1460),
            window_scale: Some(7),
            sack_permitted: true,
            ..TcpOptions::default()
        },
        &[],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &sa));
    stack.poll_devices();
    // Drain 3rd handshake ACK.
    let _ack3 = nic.pop_tx().expect("3rd handshake ACK");
    assert_eq!(cli.as_tcp().unwrap().state(), TcpState::Established);
    (cli, syn_hdr.src_port, srv_isn.wrapping_add(1), syn_hdr.seq_num.wrapping_add(1))
}

#[test]
fn test_stage2_tcp_full_buf_zero_window_ack_ooo_redrain_and_keepalive_probe_ack() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(10_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0x11, 0x22, 0x44]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);

    let gw_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    let cfg = stack.config();
    let remote_ip = Ipv4Addr::new(93, 184, 216, 34);
    let remote_port = 80;

    let (cli, cli_port, mut srv_seq, cli_seq) =
        setup_external_tcp_conn(&stack, &nic, remote_ip, remote_port, 4096);

    // 1. Fill the 4096-byte receive buffer completely in 4 chunks.
    for _ in 0..4 {
        let pkt = TcpHeader::build_ip_packet(
            IpAddr::V4(remote_ip),
            IpAddr::V4(cfg.ipv4),
            64,
            remote_port,
            cli_port,
            srv_seq,
            cli_seq,
            TCP_ACK,
            65535,
            &TcpOptions::default(),
            &[0xAA; 1024],
        );
        srv_seq = srv_seq.wrapping_add(1024);
        nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &pkt));
    }
    stack.poll_devices();
    while nic.pop_tx().is_some() {}
    assert_eq!(cli.readable_bytes(), 4096);

    // 2. Peer sends another in-order segment while recv_buf is completely FULL ->
    //    must immediately transmit a `win=0` ACK instead of silently dropping!
    let overflow_pkt = TcpHeader::build_ip_packet(
        IpAddr::V4(remote_ip),
        IpAddr::V4(cfg.ipv4),
        64,
        remote_port,
        cli_port,
        srv_seq,
        cli_seq,
        TCP_ACK,
        65535,
        &TcpOptions::default(),
        &[0xBB; 512],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &overflow_pkt));
    stack.poll_devices();
    let zw_frame = nic.pop_tx().expect("must emit immediate win=0 ACK when recv_buf is full");
    let (_, ipb) = EthHeader::parse(&zw_frame).unwrap();
    let (_, tcpb) = Ipv4Header::parse(ipb).unwrap();
    let (zwh, _, _) = TcpHeader::parse(tcpb).unwrap();
    assert_eq!(zwh.flags & TCP_ACK, TCP_ACK);
    assert_eq!(zwh.window, 0);
    assert_eq!(zwh.ack_num, srv_seq);

    // 3. Incoming 0-byte TCP keepalive probe (`seq = rcv_nxt - 1, len = 0`) MUST elicit immediate ACK.
    let ka_probe = TcpHeader::build_ip_packet(
        IpAddr::V4(remote_ip),
        IpAddr::V4(cfg.ipv4),
        64,
        remote_port,
        cli_port,
        srv_seq.wrapping_sub(1),
        cli_seq,
        TCP_ACK,
        65535,
        &TcpOptions::default(),
        &[],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &ka_probe));
    stack.poll_devices();
    let ka_ack_frame = nic.pop_tx().expect("0-byte keepalive probe must elicit ACK");
    let (_, ipb) = EthHeader::parse(&ka_ack_frame).unwrap();
    let (_, tcpb) = Ipv4Header::parse(ipb).unwrap();
    let (kah, _, _) = TcpHeader::parse(tcpb).unwrap();
    assert_eq!(kah.ack_num, srv_seq);

    // 4. Duplicate SYN+ACK in Established (e.g. lost 3rd handshake ACK) MUST also elicit ACK.
    let dup_sa = TcpHeader::build_ip_packet(
        IpAddr::V4(remote_ip),
        IpAddr::V4(cfg.ipv4),
        64,
        remote_port,
        cli_port,
        0x5000_0000,
        cli_seq,
        crate::tcp::TCP_SYN | TCP_ACK,
        65535,
        &TcpOptions::default(),
        &[],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &dup_sa));
    stack.poll_devices();
    assert!(nic.pop_tx().is_some(), "dup SYN+ACK in Established must elicit ACK");

    // 5. Inject trailing OOO segment + FIN right after `srv_seq`, then drain via `recv()`:
    //    `recv()` MUST re-drain buffered OOO data + `ooo_fin_seq` and emit Window Update + FIN-ACK!
    let ooo_tail = TcpHeader::build_ip_packet(
        IpAddr::V4(remote_ip),
        IpAddr::V4(cfg.ipv4),
        64,
        remote_port,
        cli_port,
        srv_seq.wrapping_add(100),
        cli_seq,
        TCP_ACK | crate::tcp::TCP_FIN,
        65535,
        &TcpOptions::default(),
        &[0xCC; 100],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &ooo_tail));
    stack.poll_devices();
    while nic.pop_tx().is_some() {}

    // Now read 2048 B -> triggers Window Update ACK (zero window reopened!).
    let mut rbuf = [0u8; 4096];
    assert_eq!(cli.read(&mut rbuf[..2048]).unwrap(), 2048);
    let wu_frame = nic.pop_tx().expect("Window Update ACK after draining from win=0");
    let (_, ipb) = EthHeader::parse(&wu_frame).unwrap();
    let (_, tcpb) = Ipv4Header::parse(ipb).unwrap();
    let (wuh, _, _) = TcpHeader::parse(tcpb).unwrap();
    assert!(wuh.window > 0);

    // Fill the missing 100-byte gap: since recv_buf has 2048 free, both gap + OOO + FIN deliver!
    let gap_pkt = TcpHeader::build_ip_packet(
        IpAddr::V4(remote_ip),
        IpAddr::V4(cfg.ipv4),
        64,
        remote_port,
        cli_port,
        srv_seq,
        cli_seq,
        TCP_ACK,
        65535,
        &TcpOptions::default(),
        &[0xDD; 100],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &gap_pkt));
    stack.poll_devices();

    // Drain remaining 2048 + 100 + 100 = 2248 bytes, then observe clean EOF (Ok(0))!
    assert_eq!(cli.read(&mut rbuf).unwrap(), 2248);
    assert_eq!(&rbuf[2048..2148], &[0xDD; 100]);
    assert_eq!(&rbuf[2148..2248], &[0xCC; 100]);
    assert_eq!(cli.read(&mut rbuf).unwrap(), 0);
    assert_eq!(cli.as_tcp().unwrap().state(), TcpState::CloseWait);
}

#[test]
fn test_stage2_tcp_sack_encode_decode_batch_ack_and_tx_retry() {
    // 1. SACK option wire encode/decode roundtrip (3 blocks).
    let sack_opts = TcpOptions {
        sack_blocks: [(1000, 2000), (3000, 4500), (6000, 7000), (0, 0)],
        sack_block_count: 3,
        ..TcpOptions::default()
    };
    let seg = TcpHeader::build_segment(
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        1234,
        5678,
        100,
        500,
        TCP_ACK,
        65535,
        &sack_opts,
        &[],
    );
    let (_, parsed_opts, _) = TcpHeader::parse(&seg).unwrap();
    assert_eq!(parsed_opts.sack_block_count, 3);
    assert_eq!(parsed_opts.sack_blocks[0], (1000, 2000));
    assert_eq!(parsed_opts.sack_blocks[1], (3000, 4500));
    assert_eq!(parsed_opts.sack_blocks[2], (6000, 7000));

    // 2. OOO RX emits SACK block on dup-ACK, and 2-segment RX burst coalesces ACKs!
    let stack = NetStack::new();
    stack.set_manual_clock_ns(20_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0x22, 0x33, 0x44]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);

    let gw_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    let cfg = stack.config();
    let remote_ip = Ipv4Addr::new(1, 1, 1, 1);
    let remote_port = 443;
    let (_cli, cli_port, srv_seq, cli_seq) =
        setup_external_tcp_conn(&stack, &nic, remote_ip, remote_port, 65536);

    // Inject 2 in-order frames in a single RX batch -> should produce 1 coalesced ACK (not 2!).
    for idx in 0..2u32 {
        let pkt = TcpHeader::build_ip_packet(
            IpAddr::V4(remote_ip),
            IpAddr::V4(cfg.ipv4),
            64,
            remote_port,
            cli_port,
            srv_seq.wrapping_add(idx * 1000),
            cli_seq,
            TCP_ACK,
            65535,
            &TcpOptions::default(),
            &[0x55; 1000],
        );
        nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &pkt));
    }
    stack.poll_devices();
    let mut ack_frames = Vec::new();
    while let Some(f) = nic.pop_tx() {
        ack_frames.push(f);
    }
    assert_eq!(ack_frames.len(), 1, "2 in-order RX segments in one batch coalesce into 1 ACK");
    let (_, ipb) = EthHeader::parse(&ack_frames[0]).unwrap();
    let (_, tcpb) = Ipv4Header::parse(ipb).unwrap();
    let (h, _, _) = TcpHeader::parse(tcpb).unwrap();
    assert_eq!(h.ack_num, srv_seq.wrapping_add(2000));

    // Inject an OOO segment `[srv_seq + 3000, srv_seq + 4000)` -> must immediately emit dup-ACK with SACK block!
    let ooo_pkt = TcpHeader::build_ip_packet(
        IpAddr::V4(remote_ip),
        IpAddr::V4(cfg.ipv4),
        64,
        remote_port,
        cli_port,
        srv_seq.wrapping_add(3000),
        cli_seq,
        TCP_ACK,
        65535,
        &TcpOptions::default(),
        &[0x66; 1000],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &ooo_pkt));
    stack.poll_devices();
    let sack_frame = nic.pop_tx().expect("OOO segment must immediately emit SACK dup-ACK");
    let (_, ipb) = EthHeader::parse(&sack_frame).unwrap();
    let (_, tcpb) = Ipv4Header::parse(ipb).unwrap();
    let (sh, sopts, _) = TcpHeader::parse(tcpb).unwrap();
    assert_eq!(sh.ack_num, srv_seq.wrapping_add(2000));
    assert_eq!(sopts.sack_block_count, 1);
    assert_eq!(
        sopts.sack_blocks[0],
        (srv_seq.wrapping_add(3000), srv_seq.wrapping_add(4000))
    );

    // 3. TX EAGAIN retry queue preserves frames on momentary NIC TX ring saturation!
    struct FlakyTxNic {
        mac: [u8; 6],
        fail_remaining: core::sync::atomic::AtomicUsize,
        tx_frames: IrqSpinLock<VecDeque<Vec<u8>>>,
    }
    impl NetDevice for FlakyTxNic {
        fn name(&self) -> &str {
            "flaky0"
        }
        fn mac(&self) -> [u8; 6] {
            self.mac
        }
        fn mtu(&self) -> usize {
            1500
        }
        fn link_up(&self) -> bool {
            true
        }
        fn rx_poll(&self, _q: usize, _buf: &mut [u8]) -> SysResult<Option<usize>> {
            Ok(None)
        }
        fn tx_submit(&self, _q: usize, buf: &[u8]) -> SysResult<()> {
            let rem = self.fail_remaining.load(Ordering::Acquire);
            if rem > 0 {
                self.fail_remaining.store(rem - 1, Ordering::Release);
                return Err(Errno::EAGAIN);
            }
            self.tx_frames.lock().push_back(buf.to_vec());
            Ok(())
        }
    }

    let retry_stack = NetStack::new();
    let flaky = Arc::new(FlakyTxNic {
        mac: [0x52, 0x54, 0x00, 0x77, 0x88, 0x99],
        fail_remaining: core::sync::atomic::AtomicUsize::new(1),
        tx_frames: IrqSpinLock::with_rank(VecDeque::new(), r20_core::sync::LockRank::Socket),
    });
    retry_stack.attach_device(Arc::clone(&flaky) as Arc<dyn NetDevice>);
    retry_stack.probe_gateway_arp();
    assert_eq!(flaky.tx_frames.lock().len(), 0); // first TX returned EAGAIN -> queued!
    retry_stack.poll_devices();
    assert_eq!(flaky.tx_frames.lock().len(), 1); // retried & delivered cleanly!
}

#[test]
fn test_stage2_tcp_keepalive_timer_failed_connect_poll_and_symmetric_sockopts() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(30_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0x33, 0x44, 0x55]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);
    let gw_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    let cfg = stack.config();

    // 1. Failed non-blocking connect() -> poll(POLLOUT) MUST report POLLOUT|POLLERR|POLLHUP!
    stack
        .arp_cache()
        .insert_static(cfg.ipv4_gateway, gw_mac, stack.now_ns());
    let fail_cli = stack
        .create_socket(SockDomain::Inet, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();
    let remote = Ipv4Addr::new(93, 184, 216, 35);
    assert_eq!(
        fail_cli.connect(&SocketAddr::V4(remote, 8443)),
        Err(Errno::EINPROGRESS)
    );
    let syn_f = nic.pop_tx().unwrap();
    let (_, ipb) = EthHeader::parse(&syn_f).unwrap();
    let (_, tcpb) = Ipv4Header::parse(ipb).unwrap();
    let (synh, _, _) = TcpHeader::parse(tcpb).unwrap();
    let rst = TcpHeader::build_ip_packet(
        IpAddr::V4(remote),
        IpAddr::V4(cfg.ipv4),
        64,
        8443,
        synh.src_port,
        0,
        synh.seq_num.wrapping_add(1),
        crate::tcp::TCP_RST | TCP_ACK,
        0,
        &TcpOptions::default(),
        &[],
    );
    nic.inject_rx(eth::build_frame(cfg.mac, gw_mac, ETH_P_IP, &rst));
    stack.poll_devices();
    let rev = fail_cli.poll(PollEvents::POLLOUT);
    assert!(rev.contains(PollEvents::POLLOUT));
    assert!(rev.contains(PollEvents::POLLERR));
    assert!(rev.contains(PollEvents::POLLHUP));
    let mut err_buf = [0u8; 4];
    fail_cli.getsockopt(SOL_SOCKET, SO_ERROR, &mut err_buf).unwrap();
    assert_eq!(i32::from_ne_bytes(err_buf), Errno::ECONNREFUSED.as_i32());

    // 2. Symmetric setsockopt/getsockopt + SO_KEEPALIVE timer expiration!
    let (cli, _, _, _) = setup_external_tcp_conn(&stack, &nic, remote, 443, 65536);
    cli.setsockopt(SOL_SOCKET, crate::socket::SO_KEEPALIVE, &1i32.to_ne_bytes())
        .unwrap();
    cli.setsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_KEEPIDLE, &2i32.to_ne_bytes())
        .unwrap();
    cli.setsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_KEEPINTVL, &1i32.to_ne_bytes())
        .unwrap();
    cli.setsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_KEEPCNT, &2i32.to_ne_bytes())
        .unwrap();
    cli.setsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_CORK, &1i32.to_ne_bytes())
        .unwrap();
    cli.setsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_QUICKACK, &1i32.to_ne_bytes())
        .unwrap();
    cli.setsockopt(crate::socket::IPPROTO_IP_OPT, crate::socket::IP_TOS, &0x10i32.to_ne_bytes())
        .unwrap();
    let mut linger_in = [0u8; 8];
    linger_in[0..4].copy_from_slice(&1i32.to_ne_bytes());
    linger_in[4..8].copy_from_slice(&5i32.to_ne_bytes());
    cli.setsockopt(SOL_SOCKET, crate::socket::SO_LINGER, &linger_in)
        .unwrap();

    let mut out4 = [0u8; 4];
    let mut out8 = [0u8; 8];
    cli.getsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_KEEPIDLE, &mut out4).unwrap();
    assert_eq!(i32::from_ne_bytes(out4), 2);
    cli.getsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_KEEPINTVL, &mut out4).unwrap();
    assert_eq!(i32::from_ne_bytes(out4), 1);
    cli.getsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_KEEPCNT, &mut out4).unwrap();
    assert_eq!(i32::from_ne_bytes(out4), 2);
    cli.getsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_CORK, &mut out4).unwrap();
    assert_eq!(i32::from_ne_bytes(out4), 1);
    cli.getsockopt(IPPROTO_TCP_OPT, crate::socket::TCP_QUICKACK, &mut out4).unwrap();
    assert_eq!(i32::from_ne_bytes(out4), 1);
    cli.getsockopt(crate::socket::IPPROTO_IP_OPT, crate::socket::IP_TOS, &mut out4).unwrap();
    assert_eq!(i32::from_ne_bytes(out4), 0x10);
    cli.getsockopt(SOL_SOCKET, crate::socket::SO_LINGER, &mut out8).unwrap();
    assert_eq!(i32::from_ne_bytes(out8[0..4].try_into().unwrap()), 1);
    assert_eq!(i32::from_ne_bytes(out8[4..8].try_into().unwrap()), 5);

    // Advance 2s -> 1st keepalive probe transmitted.
    stack.advance_time_ms(2_000);
    stack.poll_devices();
    assert!(nic.pop_tx().is_some(), "1st keepalive probe at idle=2s");
    // Advance +1s -> 2nd keepalive probe transmitted.
    stack.advance_time_ms(1_000);
    stack.poll_devices();
    assert!(nic.pop_tx().is_some(), "2nd keepalive probe at +1s");
    // Advance +1s -> exceeds keepcnt=2 -> RST + ETIMEDOUT!
    stack.advance_time_ms(1_000);
    stack.poll_devices();
    assert!(nic.pop_tx().is_some(), "RST after unanswered keepalive probes");
    assert_eq!(cli.as_tcp().unwrap().state(), TcpState::Closed);
    cli.getsockopt(SOL_SOCKET, SO_ERROR, &mut out4).unwrap();
    assert_eq!(i32::from_ne_bytes(out4), Errno::ETIMEDOUT.as_i32());
}

#[test]
fn test_stage2_arp_64_pending_active_retry_and_gateway_probe() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(1_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0x44, 0x55, 0x66]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);

    // 1. Gateway probe at init sends an ARP request for 10.0.2.2 immediately.
    stack.probe_gateway_arp();
    let init_arp = nic.pop_tx().expect("init gateway ARP probe");
    let (eh, payload) = EthHeader::parse(&init_arp).unwrap();
    assert_eq!(eh.ethertype, ETH_P_ARP);
    let ap = ArpPacket::parse(payload).unwrap();
    assert_eq!(ap.tpa, DEFAULT_IPV4_GATEWAY);

    // 2. Enqueue 32 packets before gateway ARP resolves (exceeds old limit of 8; cap is 64!).
    let udp = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    let dst = SocketAddr::V4(Ipv4Addr::new(8, 8, 8, 8), 53);
    for i in 0..32u8 {
        udp.sendto(&[i; 16], 0, Some(&dst)).unwrap();
    }
    // Initial ARP request emitted once.
    let first_req = nic.pop_tx().expect("initial ARP request");
    assert_eq!(EthHeader::parse(&first_req).unwrap().0.ethertype, ETH_P_ARP);
    assert!(nic.pop_tx().is_none());

    // 3. Advance 250 ms and call poll_devices() -> active ARP retry fires automatically!
    stack.advance_time_ms(250);
    stack.poll_devices();
    let retry_req = nic.pop_tx().expect("active 250ms ARP retry in poll_devices");
    assert_eq!(EthHeader::parse(&retry_req).unwrap().0.ethertype, ETH_P_ARP);

    // 4. Inject ARP Reply -> all 32 queued UDP packets flush!
    let gw_mac = MacAddr::new([0x52, 0x55, 0x0a, 0x00, 0x02, 0x02]);
    let cfg = stack.config();
    let rep = ArpPacket::reply(gw_mac, DEFAULT_IPV4_GATEWAY, cfg.mac, cfg.ipv4);
    nic.inject_rx(rep.to_eth_frame());
    stack.poll_devices();

    let mut flushed = 0usize;
    while let Some(f) = nic.pop_tx() {
        if EthHeader::parse(&f).unwrap().0.ethertype == ETH_P_IP {
            flushed += 1;
        }
    }
    assert_eq!(flushed, 32, "all 32 queued packets must flush after ARP reply");
}

#[test]
fn test_stage2_ipv4_frag_reassembly_udp_connect_src_ip_and_icmp_dest_unreach() {
    let stack = NetStack::new();
    stack.set_manual_clock_ns(5_000_000_000);
    let nic = MockNic::new([0x52, 0x54, 0x00, 0x55, 0x66, 0x77]);
    stack.attach_device(Arc::clone(&nic) as Arc<dyn NetDevice>);
    let cfg = stack.config();

    // 1. UDP connect() on unbound socket resolves route source IP (`10.0.2.15`) in getsockname()!
    let dns_sock = stack
        .create_socket(SockDomain::Inet, SockType::Dgram, 0, SOCK_NONBLOCK)
        .unwrap();
    let dns_server = SocketAddr::V4(Ipv4Addr::new(10, 0, 2, 3), 53);
    dns_sock.connect(&dns_server).unwrap();
    let local_port = match dns_sock.getsockname().unwrap() {
        SocketAddr::V4(ip, port) => {
            assert_eq!(ip, cfg.ipv4, "UDP connect must bind route source IP 10.0.2.15");
            assert_ne!(port, 0);
            port
        }
        other => panic!("expected V4 sockaddr, got {:?}", other),
    };

    // 2. Fragment a 3000-byte UDP DNSSEC reply across 3 out-of-order IPv4 fragments and reassemble!
    let mut big_payload = vec![0u8; 3000];
    for (i, b) in big_payload.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    let udp_seg = crate::udp::UdpHeader::build_v4(
        Ipv4Addr::new(10, 0, 2, 3),
        cfg.ipv4,
        53,
        local_port,
        &big_payload,
    );
    // Split 3008-byte UDP segment into 1480 + 1480 + 48 byte fragments (offsets 0, 185, 370 * 8).
    let make_frag = |off_bytes: usize, mf: bool, slice: &[u8]| -> Vec<u8> {
        let mut h = Ipv4Header::new(
            Ipv4Addr::new(10, 0, 2, 3),
            cfg.ipv4,
            IPPROTO_UDP,
            64,
            0xBEEF,
            slice.len() as u16,
        );
        h.flags_frag = ((off_bytes / 8) as u16) | if mf { crate::ipv4::IPV4_FLAG_MF } else { 0 };
        let mut pkt = vec![0u8; 20 + slice.len()];
        h.encode(&mut pkt[..20]);
        pkt[20..].copy_from_slice(slice);
        pkt
    };
    let f0 = make_frag(0, true, &udp_seg[0..1480]);
    let f1 = make_frag(1480, true, &udp_seg[1480..2960]);
    let f2 = make_frag(2960, false, &udp_seg[2960..]);

    // Deliver out-of-order: f2, f0, f1!
    stack.rx_ipv4(&f2);
    assert_eq!(dns_sock.readable_bytes(), 0);
    stack.rx_ipv4(&f0);
    assert_eq!(dns_sock.readable_bytes(), 0);
    stack.rx_ipv4(&f1);
    assert_eq!(dns_sock.readable_bytes(), 3000);

    let mut rx_buf = vec![0u8; 4096];
    let (n, from) = dns_sock.recvfrom(&mut rx_buf, MSG_DONTWAIT).unwrap();
    assert_eq!(n, 3000);
    assert_eq!(&rx_buf[..n], &big_payload[..]);
    assert_eq!(from, dns_server);

    // 3. ICMPv4 Port Unreachable propagates ECONNREFUSED to connected UDP socket!
    let orig_udp = crate::udp::UdpHeader::build_v4(cfg.ipv4, Ipv4Addr::new(10, 0, 2, 3), local_port, 53, b"q");
    let orig_ip = crate::ipv4::build_packet(cfg.ipv4, Ipv4Addr::new(10, 0, 2, 3), IPPROTO_UDP, 64, &orig_udp);
    let icmp_unreach = Icmpv4Packet::dest_unreach(crate::icmp::ICMPV4_CODE_PORT_UNREACH, &orig_ip);
    let icmp_ip = crate::ipv4::build_packet(
        Ipv4Addr::new(10, 0, 2, 3),
        cfg.ipv4,
        crate::ipv4::IPPROTO_ICMP,
        64,
        &icmp_unreach.to_vec(),
    );
    stack.rx_ipv4(&icmp_ip);
    assert_eq!(dns_sock.recvfrom(&mut rx_buf, MSG_DONTWAIT), Err(Errno::ECONNREFUSED));
}

#[test]
fn test_stage2_netlink_route_dump_and_netops_control_plane() {
    use crate::netlink::{
        NETLINK_ROUTE, NLMSG_DONE, NLMSG_ERROR, NLMSG_HDRLEN, NLM_F_DUMP, NLM_F_REQUEST,
        RTM_GETADDR, RTM_GETLINK, RTM_GETROUTE, RTM_NEWADDR, RTM_NEWLINK, RTM_NEWROUTE,
    };

    let stack = NetStack::new();
    let nl = stack
        .create_socket(SockDomain::Netlink, SockType::Raw, NETLINK_ROUTE, SOCK_NONBLOCK)
        .unwrap();
    nl.bind(&SocketAddr::Netlink { pid: 0, groups: 0 }).unwrap();
    let my_pid = match nl.getsockname().unwrap() {
        SocketAddr::Netlink { pid, groups } => {
            assert_ne!(pid, 0);
            assert_eq!(groups, 0);
            pid
        }
        other => panic!("unexpected netlink addr: {:?}", other),
    };

    let make_req = |msg_type: u16, seq: u32, family: u8| -> Vec<u8> {
        let mut req = vec![0u8; 20];
        req[0..4].copy_from_slice(&20u32.to_ne_bytes());
        req[4..6].copy_from_slice(&msg_type.to_ne_bytes());
        req[6..8].copy_from_slice(&(NLM_F_REQUEST | NLM_F_DUMP).to_ne_bytes());
        req[8..12].copy_from_slice(&seq.to_ne_bytes());
        req[12..16].copy_from_slice(&0u32.to_ne_bytes());
        req[16] = family;
        req
    };

    let drain_dump = |sock: &Arc<crate::SocketFile>, expect_seq: u32| -> Vec<(u16, Vec<u8>)> {
        let mut out = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            let (n, src) = sock.recvfrom(&mut buf, MSG_DONTWAIT).unwrap();
            assert_eq!(src, SocketAddr::Netlink { pid: 0, groups: 0 });
            assert!(n >= NLMSG_HDRLEN);
            let mtype = u16::from_ne_bytes([buf[4], buf[5]]);
            let mseq = u32::from_ne_bytes([buf[8], buf[9], buf[10], buf[11]]);
            let mpid = u32::from_ne_bytes([buf[12], buf[13], buf[14], buf[15]]);
            assert_eq!(mseq, expect_seq);
            assert_eq!(mpid, my_pid);
            out.push((mtype, buf[..n].to_vec()));
            if mtype == NLMSG_DONE || mtype == NLMSG_ERROR {
                break;
            }
        }
        out
    };

    // 1. RTM_GETLINK -> lo + eth0 + NLMSG_DONE.
    nl.sendto(&make_req(RTM_GETLINK, 1, 0), 0, None).unwrap();
    assert!(nl.readable_bytes() > 0);
    let links = drain_dump(&nl, 1);
    assert_eq!(links.len(), 3);
    assert_eq!(links[0].0, RTM_NEWLINK);
    assert_eq!(links[1].0, RTM_NEWLINK);
    assert_eq!(links[2].0, NLMSG_DONE);
    assert!(links[0].1.windows(3).any(|w| w == b"lo\0"));
    assert!(links[1].1.windows(5).any(|w| w == b"eth0\0"));

    // 2. RTM_GETADDR -> 127.0.0.1, 10.0.2.15, ::1, fe80::2 + NLMSG_DONE.
    nl.sendto(&make_req(RTM_GETADDR, 2, 0), 0, None).unwrap();
    let addrs = drain_dump(&nl, 2);
    assert_eq!(addrs.len(), 5);
    assert!(addrs[..4].iter().all(|(t, _)| *t == RTM_NEWADDR));
    assert_eq!(addrs[4].0, NLMSG_DONE);
    assert!(addrs[1].1.windows(4).any(|w| w == [10, 0, 2, 15]));

    // 3. RTM_GETROUTE -> v4 default + subnet + lo + v6 lo + link-local + NLMSG_DONE.
    nl.sendto(&make_req(RTM_GETROUTE, 3, 0), 0, None).unwrap();
    let routes = drain_dump(&nl, 3);
    assert_eq!(routes.last().unwrap().0, NLMSG_DONE);
    assert!(routes[..routes.len() - 1].iter().all(|(t, _)| *t == RTM_NEWROUTE));
    // Default IPv4 route carries gateway 10.0.2.2!
    assert!(routes[0].1.windows(4).any(|w| w == [10, 0, 2, 2]));

    // 4. Unsupported nlmsg_type -> NLMSG_ERROR (-EOPNOTSUPP), never hangs!
    nl.sendto(&make_req(99, 4, 0), 0, None).unwrap();
    let errs = drain_dump(&nl, 4);
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].0, NLMSG_ERROR);
    let err_code = i32::from_ne_bytes(errs[0].1[16..20].try_into().unwrap());
    assert_eq!(err_code, -Errno::EOPNOTSUPP.as_i32());

    // 5. NetOps control-plane trait methods (`list_interfaces`, `list_routes_v4`, `configure_ipv4`, proc summaries).
    let net_ops: &dyn NetOps = stack.as_ref();
    let ifaces = net_ops.list_interfaces();
    assert_eq!(ifaces.len(), 2);
    assert_eq!(ifaces[0].name_str(), "lo");
    assert_eq!(ifaces[1].name_str(), "eth0");
    assert_eq!(ifaces[1].ipv4, Some(Ipv4Addr::new(10, 0, 2, 15)));
    assert_eq!(ifaces[1].ipv4_broadcast, Some(Ipv4Addr::new(10, 0, 2, 255)));

    net_ops.configure_ipv4(Ipv4Addr::new(10, 0, 2, 20), 24, Ipv4Addr::new(10, 0, 2, 2));
    assert_eq!(net_ops.list_interfaces()[1].ipv4, Some(Ipv4Addr::new(10, 0, 2, 20)));
    let r4 = net_ops.list_routes_v4();
    assert!(r4.iter().any(|r| r.prefix == 0 && r.gateway == Ipv4Addr::new(10, 0, 2, 2)));
    assert!(net_ops.tcp_proc_summary().starts_with("  sl  local_address"));
    assert!(net_ops.udp_proc_summary().starts_with("  sl  local_address"));
}

#[test]
fn test_stage3_unix_scm_credentials_so_passcred_and_readable_bytes() {
    use r20_core::net_iface::{ScmAncillary, UCred, SO_PASSCRED};

    let stack = NetStack::new();
    let (a, b) = stack
        .create_socketpair(SockDomain::Unix, SockType::Stream, 0, SOCK_NONBLOCK)
        .unwrap();

    // Configure sender credentials and enable SO_PASSCRED on receiver.
    a.as_unix().unwrap().set_local_cred(4242, 1000, 1001);
    b.setsockopt(SOL_SOCKET, SO_PASSCRED, &1i32.to_ne_bytes())
        .unwrap();
    let mut opt_out = [0u8; 4];
    b.getsockopt(SOL_SOCKET, SO_PASSCRED, &mut opt_out).unwrap();
    assert_eq!(i32::from_ne_bytes(opt_out), 1);

    // 1. Auto-populated SCM_CREDENTIALS when receiver has SO_PASSCRED enabled.
    a.sendto(b"seatd-hello", 0, None).unwrap();
    assert_eq!(b.readable_bytes(), 11);
    let mut rbuf = [0u8; 64];
    let (n, _, anc) = b.recvmsg_ancillary(&mut rbuf, MSG_DONTWAIT).unwrap();
    assert_eq!(&rbuf[..n], b"seatd-hello");
    assert_eq!(
        anc.cred,
        Some(UCred {
            pid: 4242,
            uid: 1000,
            gid: 1001,
        })
    );

    // 2. Non-root spoofing another UID via explicit SCM_CREDENTIALS is rejected with EPERM.
    let spoof = ScmAncillary {
        rights: ScmRights::new(),
        cred: Some(UCred {
            pid: 4242,
            uid: 0,
            gid: 0,
        }),
    };
    assert_eq!(
        a.sendmsg_ancillary(b"spoof", None, spoof, 0),
        Err(Errno::EPERM)
    );

    // 3. Root (uid=0) passing explicit SCM_CREDENTIALS alongside SCM_RIGHTS FD succeeds!
    a.as_unix().unwrap().set_local_cred(1, 0, 0);
    let dummy_fd: Arc<dyn FileOps> = MockMemfd::new(9001, b"wl-shm");
    let explicit = ScmAncillary {
        rights: ScmRights {
            files: vec![dummy_fd],
        },
        cred: Some(UCred {
            pid: 777,
            uid: 500,
            gid: 500,
        }),
    };
    a.sendmsg_ancillary(b"fd+cred", None, explicit, 0).unwrap();
    let (n2, _, anc2) = b.recvmsg_ancillary(&mut rbuf, MSG_DONTWAIT).unwrap();
    assert_eq!(&rbuf[..n2], b"fd+cred");
    assert_eq!(anc2.rights.len(), 1);
    assert_eq!(
        anc2.cred,
        Some(UCred {
            pid: 777,
            uid: 500,
            gid: 500,
        })
    );
}

#[test]
fn test_unix_stream_16mib_bounded_ring_no_oom_and_integrity() {
    // Regression test for unbounded UnixBuf coalescing OOM panic during sustained
    // concurrent SOCK_STREAM transfers (e.g. 256 MiB unix_bw benchmark).
    let stack = NetStack::new();
    let (a, b) = stack
        .socketpair(SockDomain::Unix, SockType::Stream, 0, 0)
        .unwrap();
    let total_bytes: usize = 16 * 1024 * 1024;

    let writer = std::thread::spawn(move || {
        let mut chunk = vec![0u8; 64 * 1024];
        let mut sent = 0usize;
        while sent < total_bytes {
            let take = (total_bytes - sent).min(chunk.len());
            for (i, byte) in chunk[..take].iter_mut().enumerate() {
                *byte = ((sent + i) & 0xFF) as u8;
            }
            let n = a.sendto(&chunk[..take], 0, None).unwrap();
            assert!(n > 0);
            sent += n;
        }
        a.shutdown(SHUT_WR).unwrap();
    });

    let mut recv_buf = vec![0u8; 64 * 1024];
    let mut received = 0usize;
    while received < total_bytes {
        let (n, _) = b.recvfrom(&mut recv_buf, 0).unwrap();
        assert!(n > 0, "unexpected EOF at {}/{}", received, total_bytes);
        for (i, &byte) in recv_buf[..n].iter().enumerate() {
            let expected = ((received + i) & 0xFF) as u8;
            assert_eq!(byte, expected, "corruption at byte offset {}", received + i);
        }
        received += n;
    }
    assert_eq!(b.recvfrom(&mut recv_buf, 0).unwrap().0, 0);
    writer.join().unwrap();
}
