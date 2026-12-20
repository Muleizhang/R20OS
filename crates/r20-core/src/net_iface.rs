//! Networking address types, socket constants, SCM_RIGHTS FD passing, and socket traits.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use crate::errno::{Errno, SysResult};
use crate::vfs_iface::FileOps;

/// IPv4 address in network byte order.
#[repr(transparent)]
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Ipv4Addr(pub [u8; 4]);

impl Ipv4Addr {
    pub const UNSPECIFIED: Self = Self([0, 0, 0, 0]);
    pub const LOCALHOST: Self = Self([127, 0, 0, 1]);
    pub const BROADCAST: Self = Self([255, 255, 255, 255]);

    #[inline]
    pub const fn new(a: u8, b: u8, c: u8, d: u8) -> Self {
        Self([a, b, c, d])
    }

    #[inline]
    pub const fn from_u32_be(v: u32) -> Self {
        Self(v.to_be_bytes())
    }

    #[inline]
    pub const fn to_u32_be(self) -> u32 {
        u32::from_be_bytes(self.0)
    }

    #[inline]
    pub const fn octets(self) -> [u8; 4] {
        self.0
    }

    #[inline]
    pub const fn is_loopback(self) -> bool {
        self.0[0] == 127
    }

    #[inline]
    pub const fn is_unspecified(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0
    }
}

impl fmt::Debug for Ipv4Addr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}.{}.{}.{}",
            self.0[0], self.0[1], self.0[2], self.0[3]
        )
    }
}

impl fmt::Display for Ipv4Addr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// IPv6 address in network byte order.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Ipv6Addr(pub [u8; 16]);

impl Ipv6Addr {
    pub const UNSPECIFIED: Self = Self([0; 16]);
    pub const LOCALHOST: Self = Self([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);

    #[inline]
    pub const fn octets(self) -> [u8; 16] {
        self.0
    }

    #[inline]
    pub const fn is_loopback(self) -> bool {
        let mut i = 0;
        while i < 15 {
            if self.0[i] != 0 {
                return false;
            }
            i += 1;
        }
        self.0[15] == 1
    }

    #[inline]
    pub const fn is_unspecified(self) -> bool {
        let mut i = 0;
        while i < 16 {
            if self.0[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }
}

/// Linux `AF_NETLINK` address family and protocol constants (`NETLINK_ROUTE`, `NETLINK_KOBJECT_UEVENT`).
pub const AF_NETLINK: i32 = 16;
pub const NETLINK_ROUTE: i32 = 0;
pub const NETLINK_KOBJECT_UEVENT: i32 = 15;

/// Linux `SOL_SOCKET` ancillary & credential constants (`SCM_RIGHTS`, `SCM_CREDENTIALS`, `SO_PASSCRED`).
pub const SCM_RIGHTS: i32 = 1;
pub const SCM_CREDENTIALS: i32 = 2;
pub const SO_PASSCRED: i32 = 16;

/// Exact 12-byte Linux `struct ucred` (`SO_PEERCRED` / `SCM_CREDENTIALS`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct UCred {
    pub pid: i32,
    pub uid: u32,
    pub gid: u32,
}

const _: () = assert!(core::mem::size_of::<UCred>() == 12);

/// Network interface snapshot returned by [`NetOps::list_interfaces`] for `SIOCGIF*`,
/// `NETLINK_ROUTE`, and `/proc/net/dev`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct NetIfInfo {
    pub name: [u8; 16],
    pub index: u32,
    pub flags: u32,
    pub mtu: u32,
    pub mac: [u8; 6],
    pub ipv4: Option<Ipv4Addr>,
    pub ipv4_prefix: u8,
    pub ipv4_netmask: Option<Ipv4Addr>,
    pub ipv4_broadcast: Option<Ipv4Addr>,
    pub ipv6_ll: Option<Ipv6Addr>,
}

impl NetIfInfo {
    /// Encode an interface name (e.g. `"lo"`, `"eth0"`) into a NUL-padded 16-byte buffer.
    #[inline]
    pub fn name_bytes(s: &str) -> [u8; 16] {
        let mut out = [0u8; 16];
        let b = s.as_bytes();
        let n = b.len().min(15);
        out[..n].copy_from_slice(&b[..n]);
        out
    }

    /// Return the interface name without trailing NUL bytes.
    #[inline]
    pub fn name_str(&self) -> &str {
        let len = self.name.iter().position(|&c| c == 0).unwrap_or(self.name.len());
        core::str::from_utf8(&self.name[..len]).unwrap_or("")
    }
}

/// IPv4 routing table entry returned by [`NetOps::list_routes_v4`] for `NETLINK_ROUTE` and `/proc/net/route`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct NetRouteInfo {
    pub dst: Ipv4Addr,
    pub prefix: u8,
    pub gateway: Ipv4Addr,
    pub oif_index: u32,
}

/// Protocol-agnostic socket address.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum SocketAddr {
    V4(Ipv4Addr, u16),
    V6(Ipv6Addr, u16),
    Unix(String),
    Netlink { pid: u32, groups: u32 },
    Unspecified,
}

/// Linux socket address families (`AF_*`).
#[repr(i32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SockDomain {
    Unix = 1,
    Inet = 2,
    Inet6 = 10,
    Netlink = 16,
}

impl SockDomain {
    #[inline]
    pub const fn from_i32(v: i32) -> Option<Self> {
        Some(match v {
            1 => Self::Unix,
            2 => Self::Inet,
            10 => Self::Inet6,
            16 => Self::Netlink,
            _ => return None,
        })
    }
}

/// Linux socket types (`SOCK_*`, without flags).
#[repr(i32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SockType {
    Stream = 1,
    Dgram = 2,
    Raw = 3,
    SeqPacket = 5,
}

/// Extra flags ORed into `socket(..., type | flags, ...)` / `accept4`.
pub const SOCK_NONBLOCK: u32 = 0o4000;
pub const SOCK_CLOEXEC: u32 = 0o2000000;

impl SockType {
    #[inline]
    pub const fn from_i32(v: i32) -> Option<Self> {
        Some(match v & 0xf {
            1 => Self::Stream,
            2 => Self::Dgram,
            3 => Self::Raw,
            5 => Self::SeqPacket,
            _ => return None,
        })
    }
}

/// Ancillary `SCM_RIGHTS` file descriptor payload passed over `AF_UNIX` sockets.
#[derive(Default)]
pub struct ScmRights {
    pub files: Vec<Arc<dyn FileOps>>,
}

impl ScmRights {
    #[inline]
    pub const fn new() -> Self {
        Self { files: Vec::new() }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.files.len()
    }
}

/// Combined `AF_UNIX` ancillary control payload (`SCM_RIGHTS` + optional `SCM_CREDENTIALS`).
#[derive(Default)]
pub struct ScmAncillary {
    pub rights: ScmRights,
    pub cred: Option<UCred>,
}

impl ScmAncillary {
    #[inline]
    pub const fn new() -> Self {
        Self {
            rights: ScmRights::new(),
            cred: None,
        }
    }

    #[inline]
    pub fn from_rights(rights: ScmRights) -> Self {
        Self { rights, cred: None }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rights.is_empty() && self.cred.is_none()
    }
}

/// Socket operations trait extending [`FileOps`] so sockets live directly in the FD table.
pub trait SocketOps: FileOps {
    fn bind(&self, addr: &SocketAddr) -> SysResult<()>;
    fn listen(&self, backlog: i32) -> SysResult<()>;
    fn accept(&self, flags: u32) -> SysResult<(Arc<dyn SocketOps>, SocketAddr)>;
    fn connect(&self, addr: &SocketAddr) -> SysResult<()>;
    fn sendto(&self, buf: &[u8], flags: u32, dest: Option<&SocketAddr>) -> SysResult<usize>;
    fn recvfrom(&self, buf: &mut [u8], flags: u32) -> SysResult<(usize, SocketAddr)>;
    fn sendmsg(
        &self,
        data: &[u8],
        dest: Option<&SocketAddr>,
        rights: ScmRights,
        flags: u32,
    ) -> SysResult<usize>;
    fn recvmsg(
        &self,
        buf: &mut [u8],
        flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmRights)>;
    /// Extended `sendmsg` supporting both `SCM_RIGHTS` and `SCM_CREDENTIALS` ancillary data.
    fn sendmsg_ancillary(
        &self,
        data: &[u8],
        dest: Option<&SocketAddr>,
        ancillary: ScmAncillary,
        flags: u32,
    ) -> SysResult<usize> {
        self.sendmsg(data, dest, ancillary.rights, flags)
    }
    /// Extended `recvmsg` returning both `SCM_RIGHTS` and optional `SCM_CREDENTIALS` (`SO_PASSCRED`).
    fn recvmsg_ancillary(
        &self,
        buf: &mut [u8],
        flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmAncillary)> {
        let (n, addr, rights) = self.recvmsg(buf, flags)?;
        Ok((n, addr, ScmAncillary::from_rights(rights)))
    }
    fn shutdown(&self, how: i32) -> SysResult<()>;
    fn getsockname(&self) -> SysResult<SocketAddr>;
    fn getpeername(&self) -> SysResult<SocketAddr>;
    fn setsockopt(&self, level: i32, optname: i32, val: &[u8]) -> SysResult<()>;
    fn getsockopt(&self, level: i32, optname: i32, out: &mut [u8]) -> SysResult<usize>;
    /// Optional `SO_PEERCRED` credentials `(pid, uid, gid)` for `AF_UNIX` peer sockets.
    fn peer_cred(&self) -> SysResult<(u32, u32, u32)> {
        Err(Errno::EOPNOTSUPP)
    }
    /// Number of bytes immediately readable without blocking (used by `ioctl(FIONREAD)`).
    fn readable_bytes(&self) -> usize {
        0
    }
}

/// Global network stack service trait implemented by `r20-net`.
pub trait NetOps: Send + Sync {
    fn socket(
        &self,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<Arc<dyn SocketOps>>;
    fn socketpair(
        &self,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<(Arc<dyn SocketOps>, Arc<dyn SocketOps>)>;
    /// Drive RX/TX polling and TCP timers (called from timer ticks / network softirq).
    fn poll_network(&self);
    /// Return current network interfaces (`lo`, `eth0`, ...) for `SIOCGIF*`/`NETLINK_ROUTE`/`/proc/net/dev`.
    fn list_interfaces(&self) -> Vec<NetIfInfo> {
        Vec::new()
    }
    /// Return current IPv4 routing table for `NETLINK_ROUTE` and `/proc/net/route`.
    fn list_routes_v4(&self) -> Vec<NetRouteInfo> {
        Vec::new()
    }
    /// Dynamically configure primary interface IPv4 address, prefix length, and default gateway.
    fn configure_ipv4(&self, _ip: Ipv4Addr, _prefix: u8, _gw: Ipv4Addr) {}
    /// Optional `/proc/net/tcp` formatted table snapshot.
    fn tcp_proc_summary(&self) -> String {
        String::new()
    }
    /// Optional `/proc/net/udp` formatted table snapshot.
    fn udp_proc_summary(&self) -> String {
        String::new()
    }
}
