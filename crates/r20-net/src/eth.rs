//! Ethernet II frame codec, MAC address utilities, and network interface configuration.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use r20_core::net_iface::{Ipv4Addr, Ipv6Addr};

/// Ethernet II header length in bytes (dst MAC + src MAC + EtherType).
pub const ETH_HEADER_LEN: usize = 14;
/// 802.1Q VLAN tag length in bytes.
pub const ETH_VLAN_TAG_LEN: usize = 4;
/// Standard Ethernet payload MTU.
pub const ETH_MTU: usize = 1500;
/// Minimum Ethernet frame size without FCS.
pub const ETH_MIN_FRAME_LEN: usize = 60;
/// Maximum standard Ethernet frame size without FCS (with room for VLAN tag).
pub const ETH_MAX_FRAME_LEN: usize = 1522;
/// Buffer size for NIC RX polling (fits standard frames + virtio/VLAN headroom).
pub const ETH_RX_BUF_LEN: usize = 2048;

/// EtherType: IPv4.
pub const ETH_P_IP: u16 = 0x0800;
/// EtherType: ARP.
pub const ETH_P_ARP: u16 = 0x0806;
/// EtherType: 802.1Q VLAN-tagged frame.
pub const ETH_P_VLAN: u16 = 0x8100;
/// EtherType: IPv6.
pub const ETH_P_IPV6: u16 = 0x86DD;

/// Default QEMU SLIRP guest IPv4 address (`10.0.2.15`).
pub const DEFAULT_IPV4_ADDR: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 15);
/// Default QEMU SLIRP subnet prefix length (`/24`).
pub const DEFAULT_IPV4_PREFIX_LEN: u8 = 24;
/// Default QEMU SLIRP gateway IPv4 address (`10.0.2.2`).
pub const DEFAULT_IPV4_GATEWAY: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 2);
/// Default QEMU SLIRP DNS server IPv4 address (`10.0.2.3`).
pub const DEFAULT_IPV4_DNS: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 3);

/// Default link-local IPv6 address (`fe80::2`).
pub const DEFAULT_IPV6_LINK_LOCAL: Ipv6Addr = Ipv6Addr([
    0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
]);
/// Default link-local IPv6 gateway (`fe80::1`).
pub const DEFAULT_IPV6_GATEWAY: Ipv6Addr = Ipv6Addr([
    0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
]);

/// 6-byte IEEE 802.3 MAC address.
#[repr(transparent)]
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MacAddr(pub [u8; 6]);

impl MacAddr {
    pub const ZERO: Self = Self([0, 0, 0, 0, 0, 0]);
    pub const BROADCAST: Self = Self([0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    pub const DEFAULT_LOCAL: Self = Self([0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);

    #[inline]
    pub const fn new(bytes: [u8; 6]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn octets(self) -> [u8; 6] {
        self.0
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0[0] == 0
            && self.0[1] == 0
            && self.0[2] == 0
            && self.0[3] == 0
            && self.0[4] == 0
            && self.0[5] == 0
    }

    #[inline]
    pub const fn is_broadcast(self) -> bool {
        self.0[0] == 0xff
            && self.0[1] == 0xff
            && self.0[2] == 0xff
            && self.0[3] == 0xff
            && self.0[4] == 0xff
            && self.0[5] == 0xff
    }

    #[inline]
    pub const fn is_multicast(self) -> bool {
        (self.0[0] & 0x01) != 0
    }

    #[inline]
    pub const fn is_unicast(self) -> bool {
        !self.is_multicast() && !self.is_zero()
    }

    /// Map an IPv6 multicast address into its RFC 2464 Ethernet multicast MAC (`33:33:xx:xx:xx:xx`).
    #[inline]
    pub const fn from_ipv6_multicast(addr: Ipv6Addr) -> Self {
        Self([0x33, 0x33, addr.0[12], addr.0[13], addr.0[14], addr.0[15]])
    }
}

impl fmt::Debug for MacAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5]
        )
    }
}

impl fmt::Display for MacAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Decoded Ethernet II header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct EthHeader {
    pub dst: MacAddr,
    pub src: MacAddr,
    pub ethertype: u16,
    pub vlan_tci: Option<u16>,
}

impl EthHeader {
    #[inline]
    pub const fn new(dst: MacAddr, src: MacAddr, ethertype: u16) -> Self {
        Self {
            dst,
            src,
            ethertype,
            vlan_tci: None,
        }
    }

    /// Parse an Ethernet II frame (with optional single 802.1Q VLAN tag), returning
    /// `(header, payload_slice)` with zero copies.
    pub fn parse(frame: &[u8]) -> Option<(Self, &[u8])> {
        if frame.len() < ETH_HEADER_LEN {
            return None;
        }
        let mut dst = [0u8; 6];
        let mut src = [0u8; 6];
        dst.copy_from_slice(&frame[0..6]);
        src.copy_from_slice(&frame[6..12]);
        let ethertype = u16::from_be_bytes([frame[12], frame[13]]);

        if ethertype == ETH_P_VLAN {
            if frame.len() < ETH_HEADER_LEN + ETH_VLAN_TAG_LEN {
                return None;
            }
            let vlan_tci = u16::from_be_bytes([frame[14], frame[15]]);
            let inner_type = u16::from_be_bytes([frame[16], frame[17]]);
            let hdr = Self {
                dst: MacAddr(dst),
                src: MacAddr(src),
                ethertype: inner_type,
                vlan_tci: Some(vlan_tci),
            };
            Some((hdr, &frame[ETH_HEADER_LEN + ETH_VLAN_TAG_LEN..]))
        } else {
            let hdr = Self {
                dst: MacAddr(dst),
                src: MacAddr(src),
                ethertype,
                vlan_tci: None,
            };
            Some((hdr, &frame[ETH_HEADER_LEN..]))
        }
    }

    /// Wire header length in bytes.
    #[inline]
    pub const fn wire_len(&self) -> usize {
        if self.vlan_tci.is_some() {
            ETH_HEADER_LEN + ETH_VLAN_TAG_LEN
        } else {
            ETH_HEADER_LEN
        }
    }

    /// Encode this Ethernet header into `buf`, returning bytes written.
    pub fn encode(&self, buf: &mut [u8]) -> Option<usize> {
        let len = self.wire_len();
        if buf.len() < len {
            return None;
        }
        buf[0..6].copy_from_slice(&self.dst.0);
        buf[6..12].copy_from_slice(&self.src.0);
        if let Some(tci) = self.vlan_tci {
            buf[12..14].copy_from_slice(&ETH_P_VLAN.to_be_bytes());
            buf[14..16].copy_from_slice(&tci.to_be_bytes());
            buf[16..18].copy_from_slice(&self.ethertype.to_be_bytes());
        } else {
            buf[12..14].copy_from_slice(&self.ethertype.to_be_bytes());
        }
        Some(len)
    }
}

/// Encode an Ethernet II frame with `payload` (zero-padded to 60 bytes minimum) into `out`,
/// returning total frame length on success or `None` if `out` is too small.
#[inline]
pub fn encode_frame_into(
    dst: MacAddr,
    src: MacAddr,
    ethertype: u16,
    payload: &[u8],
    out: &mut [u8],
) -> Option<usize> {
    let raw_len = ETH_HEADER_LEN + payload.len();
    let total_len = raw_len.max(ETH_MIN_FRAME_LEN);
    if out.len() < total_len {
        return None;
    }
    EthHeader::new(dst, src, ethertype).encode(&mut out[..ETH_HEADER_LEN])?;
    out[ETH_HEADER_LEN..raw_len].copy_from_slice(payload);
    if total_len > raw_len {
        out[raw_len..total_len].fill(0);
    }
    Some(total_len)
}

/// Build a complete Ethernet II frame with the given payload (padded to 60 bytes minimum).
pub fn build_frame(dst: MacAddr, src: MacAddr, ethertype: u16, payload: &[u8]) -> Vec<u8> {
    let raw_len = ETH_HEADER_LEN + payload.len();
    let total_len = raw_len.max(ETH_MIN_FRAME_LEN);
    let mut frame = vec![0u8; total_len];
    let _ = encode_frame_into(dst, src, ethertype, payload, &mut frame);
    frame
}

/// Runtime network interface configuration (defaults to QEMU SLIRP `10.0.2.15/24`, gw `10.0.2.2`,
/// IPv6 link-local `fe80::2` / loopback `::1`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct InterfaceConfig {
    pub mac: MacAddr,
    pub mtu: usize,
    pub ipv4: Ipv4Addr,
    pub ipv4_prefix_len: u8,
    pub ipv4_gateway: Ipv4Addr,
    pub ipv4_dns: Ipv4Addr,
    pub ipv6_link_local: Ipv6Addr,
    pub ipv6_global: Option<Ipv6Addr>,
    pub ipv6_prefix_len: u8,
    pub ipv6_gateway: Ipv6Addr,
}

impl InterfaceConfig {
    /// Default QEMU user-mode SLIRP configuration.
    pub const fn default_slirp() -> Self {
        Self {
            mac: MacAddr::DEFAULT_LOCAL,
            mtu: ETH_MTU,
            ipv4: DEFAULT_IPV4_ADDR,
            ipv4_prefix_len: DEFAULT_IPV4_PREFIX_LEN,
            ipv4_gateway: DEFAULT_IPV4_GATEWAY,
            ipv4_dns: DEFAULT_IPV4_DNS,
            ipv6_link_local: DEFAULT_IPV6_LINK_LOCAL,
            ipv6_global: None,
            ipv6_prefix_len: 64,
            ipv6_gateway: DEFAULT_IPV6_GATEWAY,
        }
    }

    /// Return the IPv4 subnet mask in host-order `u32` (matching `Ipv4Addr::to_u32_be()`).
    #[inline]
    pub const fn ipv4_mask_u32(&self) -> u32 {
        if self.ipv4_prefix_len == 0 {
            0
        } else if self.ipv4_prefix_len >= 32 {
            u32::MAX
        } else {
            !0u32 << (32 - self.ipv4_prefix_len)
        }
    }

    /// Return the IPv4 subnet mask as an [`Ipv4Addr`].
    #[inline]
    pub const fn ipv4_netmask(&self) -> Ipv4Addr {
        Ipv4Addr::from_u32_be(self.ipv4_mask_u32())
    }

    /// Return the IPv4 subnet broadcast address (e.g. `10.0.2.255` for `10.0.2.15/24`).
    #[inline]
    pub const fn ipv4_broadcast(&self) -> Ipv4Addr {
        let mask = self.ipv4_mask_u32();
        Ipv4Addr::from_u32_be((self.ipv4.to_u32_be() & mask) | !mask)
    }

    /// Return the IPv4 network prefix address (`ipv4 & mask`, e.g. `10.0.2.0`).
    #[inline]
    pub const fn ipv4_network(&self) -> Ipv4Addr {
        let mask = self.ipv4_mask_u32();
        Ipv4Addr::from_u32_be(self.ipv4.to_u32_be() & mask)
    }

    /// Return `true` if `addr` is on the same IPv4 L2 subnet as this interface.
    #[inline]
    pub const fn is_same_ipv4_subnet(&self, addr: Ipv4Addr) -> bool {
        let mask = self.ipv4_mask_u32();
        (addr.to_u32_be() & mask) == (self.ipv4.to_u32_be() & mask)
    }

    /// Return `true` if `addr` is one of this host's local IPv4 addresses.
    #[inline]
    pub const fn is_local_ipv4(&self, addr: Ipv4Addr) -> bool {
        addr.is_loopback() || addr.to_u32_be() == self.ipv4.to_u32_be()
    }

    /// Return `true` if `addr` is one of this host's local IPv6 addresses.
    #[inline]
    pub fn is_local_ipv6(&self, addr: Ipv6Addr) -> bool {
        if addr.is_loopback() || addr == self.ipv6_link_local {
            return true;
        }
        if let Some(g) = self.ipv6_global {
            if addr == g {
                return true;
            }
        }
        false
    }

    /// Select the appropriate source IPv4 address for destination `dst`.
    #[inline]
    pub const fn select_src_ipv4(&self, dst: Ipv4Addr) -> Ipv4Addr {
        if dst.is_loopback() {
            Ipv4Addr::LOCALHOST
        } else {
            self.ipv4
        }
    }

    /// Select the appropriate source IPv6 address for destination `dst`.
    #[inline]
    pub fn select_src_ipv6(&self, dst: Ipv6Addr) -> Ipv6Addr {
        if dst.is_loopback() {
            Ipv6Addr::LOCALHOST
        } else if is_ipv6_link_local(dst) {
            self.ipv6_link_local
        } else if let Some(g) = self.ipv6_global {
            g
        } else {
            self.ipv6_link_local
        }
    }

    /// Return whether `dst` matches our MAC, broadcast, or an IPv6 multicast address we accept.
    #[inline]
    pub const fn accepts_eth_dst(&self, dst: MacAddr) -> bool {
        dst.is_broadcast()
            || dst.is_multicast()
            || (dst.0[0] == self.mac.0[0]
                && dst.0[1] == self.mac.0[1]
                && dst.0[2] == self.mac.0[2]
                && dst.0[3] == self.mac.0[3]
                && dst.0[4] == self.mac.0[4]
                && dst.0[5] == self.mac.0[5])
    }
}

impl Default for InterfaceConfig {
    fn default() -> Self {
        Self::default_slirp()
    }
}

#[inline]
const fn is_ipv6_link_local(addr: Ipv6Addr) -> bool {
    addr.0[0] == 0xfe && (addr.0[1] & 0xc0) == 0x80
}
