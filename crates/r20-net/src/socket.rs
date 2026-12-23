//! Unified `NetStack` (implementing `NetOps`), `SocketFile` (implementing `FileOps` + `SocketOps`),
//! Linux socket options, and bounded NAPI-style `poll_devices()` progress driver.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use r20_core::dev_iface::NetDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{
    Ipv4Addr, Ipv6Addr, NetIfInfo, NetOps, NetRouteInfo, ScmAncillary, ScmRights, SockDomain,
    SockType, SocketAddr, SocketOps, SOCK_CLOEXEC, SOCK_NONBLOCK,
};
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents, WaitQueue};
use r20_core::time::Timeval;
use r20_core::vfs_iface::{FileMode, FileOps, KStat, OpenFlags, POLL_HW_NET};

use crate::arp::{ArpCache, ArpPacket};
use crate::eth::{
    self, EthHeader, InterfaceConfig, MacAddr, ETH_P_ARP, ETH_P_IP, ETH_P_IPV6,
};
use crate::icmp::{
    self, EchoReplyRecord, Icmpv4Action, Icmpv4Packet, Icmpv6Packet, NdpNeighborSolicitation,
};
use crate::ipv4::{
    self, Ipv4FragReassembler, Ipv4Header, Ipv4Route, IPPROTO_ICMP, IPPROTO_ICMPV6, IPPROTO_TCP,
    IPPROTO_UDP, IPV4_DEFAULT_TTL,
};
use crate::ipv6::{
    self, Ipv6Header, Ipv6Route, NdpCache, IPV6_DEFAULT_HOP_LIMIT,
};
use crate::loopback::{LoopbackPacket, LoopbackQueue, LOOPBACK_DRAIN_BUDGET};
use crate::netlink::{
    NetlinkSocket, IFF_BROADCAST, IFF_LOOPBACK, IFF_MULTICAST, IFF_RUNNING, IFF_UP,
};
use crate::tcp::{TcpSocket, TcpTable};
use crate::udp::{UdpSocket, UdpTable};
use crate::unix::{UnixRegistry, UnixSocket};
use crate::IpAddr;

// --- Linux socket levels, options, MSG_* and SHUT_* constants (x86_64 & asm-generic identical) ---

pub const SOL_SOCKET: i32 = 1;
pub const IPPROTO_IP_OPT: i32 = 0;
pub const IPPROTO_TCP_OPT: i32 = 6;
pub const IPPROTO_UDP_OPT: i32 = 17;
pub const IPPROTO_IPV6_OPT: i32 = 41;

pub const SO_DEBUG: i32 = 1;
pub const SO_REUSEADDR: i32 = 2;
pub const SO_TYPE: i32 = 3;
pub const SO_ERROR: i32 = 4;
pub const SO_DONTROUTE: i32 = 5;
pub const SO_BROADCAST: i32 = 6;
pub const SO_SNDBUF: i32 = 7;
pub const SO_RCVBUF: i32 = 8;
pub const SO_KEEPALIVE: i32 = 9;
pub const SO_OOBINLINE: i32 = 10;
pub const SO_LINGER: i32 = 13;
pub const SO_REUSEPORT: i32 = 15;
pub const SO_PASSCRED: i32 = 16;
pub const SO_PEERCRED: i32 = 17;
pub const SO_RCVTIMEO: i32 = 20;
pub const SO_SNDTIMEO: i32 = 21;
pub const SO_ATTACH_FILTER: i32 = 26;
pub const SO_DETACH_FILTER: i32 = 27;
pub const SO_ACCEPTCONN: i32 = 30;
pub const SO_SNDBUFFORCE: i32 = 32;
pub const SO_RCVBUFFORCE: i32 = 33;
pub const SO_PROTOCOL: i32 = 38;
pub const SO_DOMAIN: i32 = 39;

pub const TCP_NODELAY: i32 = 1;
pub const TCP_MAXSEG: i32 = 2;
pub const TCP_CORK: i32 = 3;
pub const TCP_KEEPIDLE: i32 = 4;
pub const TCP_KEEPINTVL: i32 = 5;
pub const TCP_KEEPCNT: i32 = 6;
pub const TCP_QUICKACK: i32 = 12;

pub const IP_TOS: i32 = 1;
pub const IP_TTL: i32 = 2;
pub const IP_RECVERR: i32 = 11;
pub const IPV6_UNICAST_HOPS: i32 = 16;
pub const IPV6_RECVERR: i32 = 25;
pub const IPV6_V6ONLY: i32 = 26;
pub const IPV6_TCLASS: i32 = 67;

pub const MSG_PEEK: u32 = 0x02;
pub const MSG_DONTROUTE: u32 = 0x04;
pub const MSG_TRUNC: u32 = 0x20;
pub const MSG_DONTWAIT: u32 = 0x40;
pub const MSG_WAITALL: u32 = 0x100;
pub const MSG_NOSIGNAL: u32 = 0x4000;
pub const MSG_CMSG_CLOEXEC: u32 = 0x4000_0000;

pub const SHUT_RD: i32 = 0;
pub const SHUT_WR: i32 = 1;
pub const SHUT_RDWR: i32 = 2;

/// Bounded NAPI RX polling budget per NIC queue per `poll_devices()` invocation.
pub const NAPI_POLL_BUDGET: usize = 256;
/// Maximum Ethernet frames buffered in TX retry queue during momentary VirtIO-Net TX ring saturation.
const TX_RETRY_MAX_FRAMES: usize = 256;

const MAX_ECHO_REPLIES: usize = 64;
const CACHE_EXPIRE_INTERVAL_NS: u64 = 1_000_000_000;

/// Unified pure-Rust network stack implementing [`NetOps`].
///
/// Can be instantiated independently per test (`NetStack::new()`) or registered globally in
/// `KernelServices` via `r20_net::init()`.
pub struct NetStack {
    self_weak: Weak<NetStack>,
    config: IrqSpinLock<InterfaceConfig>,
    arp: ArpCache,
    ndp: NdpCache,
    ipv4_frags: Ipv4FragReassembler,
    loopback: LoopbackQueue,
    udp: UdpTable,
    tcp: TcpTable,
    unix: UnixRegistry,
    devices: IrqSpinLock<Vec<Arc<dyn NetDevice>>>,
    tx_retry_queue: IrqSpinLock<VecDeque<Vec<u8>>>,
    tx_retry_len: AtomicUsize,
    use_kernel_devices: AtomicBool,
    has_attached_dev: AtomicBool,
    mac_synced: AtomicBool,
    in_rx_batch: AtomicBool,
    echo_replies: IrqSpinLock<VecDeque<EchoReplyRecord>>,
    clock_offset_ns: AtomicU64,
    use_manual_clock: AtomicBool,
    manual_time_ns: AtomicU64,
    fallback_clock_ns: AtomicU64,
    last_expire_ns: AtomicU64,
    last_tcp_timer_ns: AtomicU64,
    last_poll_done_ns: AtomicU64,
    next_sock_ino: AtomicU64,
    loopback_draining: AtomicBool,
    poll_active: AtomicBool,
}

impl NetStack {
    /// Create a fresh, isolated `NetStack` instance (default QEMU SLIRP config, no global
    /// `KernelServices` devices attached). Ideal for parallel host unit tests.
    pub fn new() -> Arc<Self> {
        Self::new_inner(false)
    }

    /// Create a kernel-mode `NetStack` wired to `KernelServices::net_devices()`.
    pub fn new_kernel() -> Arc<Self> {
        Self::new_inner(true)
    }

    fn new_inner(use_kernel_devices: bool) -> Arc<Self> {
        Arc::new_cyclic(|weak| Self {
            self_weak: weak.clone(),
            config: IrqSpinLock::with_rank(InterfaceConfig::default_slirp(), LockRank::Socket),
            arp: ArpCache::new(),
            ndp: NdpCache::new(),
            ipv4_frags: Ipv4FragReassembler::new(),
            loopback: LoopbackQueue::new(),
            udp: UdpTable::new(),
            tcp: TcpTable::new(),
            unix: UnixRegistry::new(),
            devices: IrqSpinLock::with_rank(Vec::new(), LockRank::Socket),
            tx_retry_queue: IrqSpinLock::with_rank(VecDeque::new(), LockRank::Socket),
            tx_retry_len: AtomicUsize::new(0),
            use_kernel_devices: AtomicBool::new(use_kernel_devices),
            has_attached_dev: AtomicBool::new(false),
            mac_synced: AtomicBool::new(false),
            in_rx_batch: AtomicBool::new(false),
            echo_replies: IrqSpinLock::with_rank(VecDeque::new(), LockRank::Socket),
            clock_offset_ns: AtomicU64::new(0),
            use_manual_clock: AtomicBool::new(false),
            manual_time_ns: AtomicU64::new(1_000_000_000),
            fallback_clock_ns: AtomicU64::new(1_000_000_000),
            last_expire_ns: AtomicU64::new(0),
            last_tcp_timer_ns: AtomicU64::new(0),
            last_poll_done_ns: AtomicU64::new(0),
            next_sock_ino: AtomicU64::new(1),
            loopback_draining: AtomicBool::new(false),
            poll_active: AtomicBool::new(false),
        })
    }

    #[inline]
    fn arc_self(&self) -> SysResult<Arc<Self>> {
        self.self_weak.upgrade().ok_or(Errno::ENETDOWN)
    }

    // --- Accessors & runtime configuration ---

    #[inline]
    pub fn config(&self) -> InterfaceConfig {
        *self.config.lock()
    }

    pub fn set_config(&self, cfg: InterfaceConfig) {
        *self.config.lock() = cfg;
    }

    /// Fast check whether this stack has any attached or kernel-registered external NICs.
    #[inline]
    pub fn has_external_devices(&self) -> bool {
        if self.has_attached_dev.load(Ordering::Acquire) {
            return true;
        }
        if self.use_kernel_devices.load(Ordering::Acquire) {
            return KernelServices::net_device(0).is_some();
        }
        false
    }

    pub fn set_ipv4_config(&self, ipv4: Ipv4Addr, prefix_len: u8, gateway: Ipv4Addr) {
        let mut cfg = self.config.lock();
        cfg.ipv4 = ipv4;
        cfg.ipv4_prefix_len = prefix_len.min(32);
        cfg.ipv4_gateway = gateway;
    }

    pub fn set_ipv6_config(
        &self,
        link_local: Ipv6Addr,
        global: Option<Ipv6Addr>,
        prefix_len: u8,
        gateway: Ipv6Addr,
    ) {
        let mut cfg = self.config.lock();
        cfg.ipv6_link_local = link_local;
        cfg.ipv6_global = global;
        cfg.ipv6_prefix_len = prefix_len.min(128);
        cfg.ipv6_gateway = gateway;
    }

    /// Attach a [`NetDevice`] directly to this stack (updates MAC from first NIC with a unicast MAC).
    pub fn attach_device(&self, dev: Arc<dyn NetDevice>) {
        let mac = MacAddr::new(dev.mac());
        let mtu = dev.mtu();
        let was_empty = {
            let mut devs = self.devices.lock();
            let empty = devs.is_empty();
            devs.push(dev);
            empty
        };
        self.has_attached_dev.store(true, Ordering::Release);
        if was_empty && mac.is_unicast() {
            let mut cfg = self.config.lock();
            cfg.mac = mac;
            if mtu >= 576 && mtu <= 65535 {
                cfg.mtu = mtu;
            }
            self.mac_synced.store(true, Ordering::Release);
        }
    }

    /// Synchronize MAC & MTU from the first registered `KernelServices::net_devices()` NIC.
    pub fn sync_from_kernel_devices(&self) {
        if let Some(dev) = KernelServices::net_device(0) {
            let mac = MacAddr::new(dev.mac());
            let mtu = dev.mtu();
            let mut cfg = self.config.lock();
            if mac.is_unicast() {
                cfg.mac = mac;
            }
            if mtu >= 576 && mtu <= 65535 {
                cfg.mtu = mtu;
            }
            self.mac_synced.store(true, Ordering::Release);
        }
    }

    #[inline]
    pub fn arp_cache(&self) -> &ArpCache {
        &self.arp
    }

    #[inline]
    pub fn ndp_cache(&self) -> &NdpCache {
        &self.ndp
    }

    #[inline]
    pub fn loopback(&self) -> &LoopbackQueue {
        &self.loopback
    }

    #[inline]
    pub fn udp_table(&self) -> &UdpTable {
        &self.udp
    }

    #[inline]
    pub fn tcp_table(&self) -> &TcpTable {
        &self.tcp
    }

    #[inline]
    pub fn unix_registry(&self) -> &UnixRegistry {
        &self.unix
    }

    #[inline]
    pub(crate) fn in_rx_batch(&self) -> bool {
        self.in_rx_batch.load(Ordering::Acquire)
    }

    /// Proactively transmit an ARP Request for the configured IPv4 gateway (`10.0.2.2`) so
    /// the gateway MAC is warm before the first userspace SYN/DNS packet.
    pub fn probe_gateway_arp(&self) {
        if !self.has_external_devices() {
            return;
        }
        let cfg = self.config();
        if cfg.ipv4_gateway.is_unspecified() {
            return;
        }
        let now_ns = self.now_ns();
        if self.arp.lookup(cfg.ipv4_gateway, now_ns).is_none() {
            let req = ArpPacket::request(cfg.mac, cfg.ipv4, cfg.ipv4_gateway);
            let _ = self.tx_eth_frame(&req.to_eth_frame());
        }
    }

    // --- Monotonic clock (hardware timer in kernel, controllable virtual clock in tests) ---

    pub fn now_ns(&self) -> u64 {
        if self.use_manual_clock.load(Ordering::Acquire) {
            return self.manual_time_ns.load(Ordering::Acquire);
        }
        let offset = self.clock_offset_ns.load(Ordering::Acquire);
        if let Some(hal) = KernelServices::hal() {
            let freq = hal.ticks_per_sec();
            if freq > 0 {
                let ns = ((hal.ticks() as u128 * 1_000_000_000u128) / freq as u128) as u64;
                return ns.saturating_add(offset);
            }
        }
        // Fallback monotonic counter when no HAL is installed.
        self.fallback_clock_ns
            .fetch_add(1_000, Ordering::Relaxed)
            .saturating_add(offset)
    }

    /// Pin this stack to an explicit manual clock (nanoseconds) for deterministic timer tests.
    pub fn set_manual_clock_ns(&self, ns: u64) {
        self.manual_time_ns.store(ns, Ordering::Release);
        self.use_manual_clock.store(true, Ordering::Release);
    }

    /// Advance this stack's clock by `ms` milliseconds.
    pub fn advance_time_ms(&self, ms: u64) {
        let delta = ms.saturating_mul(1_000_000);
        if self.use_manual_clock.load(Ordering::Acquire) {
            self.manual_time_ns.fetch_add(delta, Ordering::AcqRel);
        } else {
            self.clock_offset_ns.fetch_add(delta, Ordering::AcqRel);
        }
    }

    /// Pop the oldest recorded ICMPv4/ICMPv6 Echo Reply (for diagnostics / ping tests).
    pub fn pop_echo_reply(&self) -> Option<EchoReplyRecord> {
        self.echo_replies.lock().pop_front()
    }

    fn record_echo_reply(&self, rec: EchoReplyRecord) {
        let mut q = self.echo_replies.lock();
        if q.len() >= MAX_ECHO_REPLIES {
            q.pop_front();
        }
        q.push_back(rec);
    }

    // --- Device enumeration & L2 transmit ---

    /// Snapshot active NIC devices into a zero-alloc stack array (up to 4 NICs) with heap fallback.
    fn collect_active_devices(
        &self,
        stack_out: &mut [Option<Arc<dyn NetDevice>>; 4],
        overflow: &mut Vec<Arc<dyn NetDevice>>,
    ) -> usize {
        let mut count = 0usize;
        if self.has_attached_dev.load(Ordering::Acquire) {
            let devs = self.devices.lock();
            for dev in devs.iter() {
                if count < stack_out.len() {
                    stack_out[count] = Some(Arc::clone(dev));
                    count += 1;
                } else {
                    overflow.push(Arc::clone(dev));
                }
            }
        }
        if self.use_kernel_devices.load(Ordering::Acquire) {
            if let Some(dev0) = KernelServices::net_device(0) {
                if !self.mac_synced.load(Ordering::Acquire) {
                    self.sync_from_kernel_devices();
                }
                if count < stack_out.len() {
                    stack_out[count] = Some(dev0);
                    count += 1;
                } else {
                    overflow.push(dev0);
                }
                let mut idx = 1usize;
                while let Some(dev) = KernelServices::net_device(idx) {
                    if count < stack_out.len() {
                        stack_out[count] = Some(dev);
                        count += 1;
                    } else {
                        overflow.push(dev);
                    }
                    idx += 1;
                }
            }
        }
        count
    }

    fn tx_eth_frame_raw(&self, frame: &[u8]) -> SysResult<()> {
        let mut stack_devs: [Option<Arc<dyn NetDevice>>; 4] = [None, None, None, None];
        let mut overflow = Vec::new();
        let stack_len = self.collect_active_devices(&mut stack_devs, &mut overflow);
        let cpu = r20_core::sync::current_cpu_id();
        let mut last_err: Option<Errno> = None;
        for dev in stack_devs[..stack_len]
            .iter()
            .flatten()
            .chain(overflow.iter())
        {
            if dev.link_up() {
                let num_q = dev.num_queues().max(1);
                let q = cpu % num_q;
                match dev.tx_submit(q, frame) {
                    Ok(()) => return Ok(()),
                    Err(_e) if q != 0 => match dev.tx_submit(0, frame) {
                        Ok(()) => return Ok(()),
                        Err(e2) => last_err = Some(e2),
                    },
                    Err(e) => last_err = Some(e),
                }
            }
        }
        if let Some(e) = last_err {
            return Err(e);
        }
        if let Some(Some(dev)) = stack_devs.first() {
            return dev.tx_submit(0, frame);
        }
        // No physical NIC attached (e.g. loopback-only or early boot): drop cleanly without failing loopback.
        Ok(())
    }

    /// Retry transmitting frames that previously encountered `EAGAIN` on a momentarily full NIC TX ring.
    pub fn drain_tx_retry(&self) -> usize {
        if self.tx_retry_len.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let mut sent = 0usize;
        loop {
            let front = {
                let mut q = self.tx_retry_queue.lock();
                let item = q.pop_front();
                self.tx_retry_len.store(q.len(), Ordering::Release);
                item
            };
            let Some(frame) = front else {
                break;
            };
            match self.tx_eth_frame_raw(&frame) {
                Ok(()) => sent += 1,
                Err(Errno::EAGAIN) => {
                    let mut q = self.tx_retry_queue.lock();
                    q.push_front(frame);
                    self.tx_retry_len.store(q.len(), Ordering::Release);
                    break;
                }
                Err(_) => {
                    // Unrecoverable frame error (e.g. EMSGSIZE): discard cleanly.
                }
            }
        }
        sent
    }

    fn tx_eth_frame(&self, frame: &[u8]) -> SysResult<()> {
        if self.tx_retry_len.load(Ordering::Acquire) > 0 {
            let _ = self.drain_tx_retry();
            if self.tx_retry_len.load(Ordering::Acquire) > 0 {
                let mut q = self.tx_retry_queue.lock();
                if !q.is_empty() {
                    if q.len() < TX_RETRY_MAX_FRAMES {
                        q.push_back(frame.to_vec());
                        self.tx_retry_len.store(q.len(), Ordering::Release);
                    }
                    return Ok(());
                }
                self.tx_retry_len.store(0, Ordering::Release);
            }
        }
        match self.tx_eth_frame_raw(frame) {
            Ok(()) => Ok(()),
            Err(Errno::EAGAIN) => {
                let mut q = self.tx_retry_queue.lock();
                if q.len() < TX_RETRY_MAX_FRAMES {
                    q.push_back(frame.to_vec());
                    self.tx_retry_len.store(q.len(), Ordering::Release);
                }
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    // --- L3 IPv4 & IPv6 transmit paths ---

    /// Build an IPv4 packet carrying `payload` and transmit via loopback fast path or L2 NIC + ARP.
    pub fn send_ipv4_payload(
        self: &Arc<Self>,
        src: Ipv4Addr,
        dst: Ipv4Addr,
        protocol: u8,
        ttl: u8,
        payload: &[u8],
    ) -> SysResult<()> {
        let pkt = ipv4::build_packet(src, dst, protocol, ttl, payload);
        self.send_ipv4_packet(dst, pkt)
    }

    /// Route and transmit an already-encoded IPv4 packet.
    pub fn send_ipv4_packet(self: &Arc<Self>, dst: Ipv4Addr, ipv4_pkt: Vec<u8>) -> SysResult<()> {
        let cfg = self.config();
        match ipv4::route_ipv4(dst, &cfg) {
            Ipv4Route::Loopback => {
                self.loopback.enqueue(LoopbackPacket::Ipv4(ipv4_pkt));
                self.drain_loopback();
                Ok(())
            }
            Ipv4Route::Direct(next_hop) | Ipv4Route::Gateway(next_hop) => {
                let now_ns = self.now_ns();
                if let Some(dst_mac) = self.arp.lookup(next_hop, now_ns) {
                    let mut stack_buf = [0u8; 1536];
                    if let Some(len) =
                        eth::encode_frame_into(dst_mac, cfg.mac, ETH_P_IP, &ipv4_pkt, &mut stack_buf)
                    {
                        self.tx_eth_frame(&stack_buf[..len])
                    } else {
                        let frame = eth::build_frame(dst_mac, cfg.mac, ETH_P_IP, &ipv4_pkt);
                        self.tx_eth_frame(&frame)
                    }
                } else {
                    if self.arp.enqueue_pending(next_hop, ipv4_pkt, now_ns) {
                        let req = ArpPacket::request(cfg.mac, cfg.ipv4, next_hop);
                        let _ = self.tx_eth_frame(&req.to_eth_frame());
                    }
                    Ok(())
                }
            }
        }
    }

    /// Build an IPv6 packet carrying `payload` and transmit via loopback fast path or L2 NIC + NDP.
    pub fn send_ipv6_payload(
        self: &Arc<Self>,
        src: Ipv6Addr,
        dst: Ipv6Addr,
        next_header: u8,
        hop_limit: u8,
        payload: &[u8],
    ) -> SysResult<()> {
        let pkt = ipv6::build_packet(src, dst, next_header, hop_limit, payload);
        self.send_ipv6_packet(dst, pkt)
    }

    /// Route and transmit an already-encoded IPv6 packet.
    pub fn send_ipv6_packet(self: &Arc<Self>, dst: Ipv6Addr, ipv6_pkt: Vec<u8>) -> SysResult<()> {
        let cfg = self.config();
        match ipv6::route_ipv6(dst, &cfg) {
            Ipv6Route::Loopback => {
                self.loopback.enqueue(LoopbackPacket::Ipv6(ipv6_pkt));
                self.drain_loopback();
                Ok(())
            }
            Ipv6Route::Multicast(dst_mac) => {
                let frame = eth::build_frame(dst_mac, cfg.mac, ETH_P_IPV6, &ipv6_pkt);
                self.tx_eth_frame(&frame)
            }
            Ipv6Route::Direct(next_hop) | Ipv6Route::Gateway(next_hop) => {
                let now_ns = self.now_ns();
                if let Some(dst_mac) = self.ndp.lookup(next_hop, now_ns) {
                    let frame = eth::build_frame(dst_mac, cfg.mac, ETH_P_IPV6, &ipv6_pkt);
                    self.tx_eth_frame(&frame)
                } else {
                    if self.ndp.enqueue_pending(next_hop, ipv6_pkt, now_ns) {
                        let (ns_dst, ns_pkt) = NdpNeighborSolicitation::build_ipv6_packet(
                            cfg.ipv6_link_local,
                            cfg.mac,
                            next_hop,
                        );
                        let mcast_mac = MacAddr::from_ipv6_multicast(ns_dst);
                        let frame = eth::build_frame(mcast_mac, cfg.mac, ETH_P_IPV6, &ns_pkt);
                        let _ = self.tx_eth_frame(&frame);
                    }
                    Ok(())
                }
            }
            Ipv6Route::Unreachable => Err(Errno::ENETUNREACH),
        }
    }

    /// Convenience helper: send an ICMPv4 Echo Request.
    pub fn send_ping_v4(
        self: &Arc<Self>,
        dst: Ipv4Addr,
        id: u16,
        seq: u16,
        data: &[u8],
    ) -> SysResult<()> {
        let cfg = self.config();
        let src = cfg.select_src_ipv4(dst);
        let req = Icmpv4Packet::echo_request(id, seq, data).to_vec();
        self.send_ipv4_payload(src, dst, IPPROTO_ICMP, IPV4_DEFAULT_TTL, &req)
    }

    /// Convenience helper: send an ICMPv6 Echo Request.
    pub fn send_ping_v6(
        self: &Arc<Self>,
        dst: Ipv6Addr,
        id: u16,
        seq: u16,
        data: &[u8],
    ) -> SysResult<()> {
        let cfg = self.config();
        let src = cfg.select_src_ipv6(dst);
        let req = Icmpv6Packet::echo_request(id, seq, data).encode_for(src, dst);
        self.send_ipv6_payload(src, dst, IPPROTO_ICMPV6, IPV6_DEFAULT_HOP_LIMIT, &req)
    }

    // --- Loopback iterative drain & L2/L3/L4 RX pipeline ---

    /// Drain pending loopback packets iteratively (non-recursive, SMP-safe, bounded budget).
    pub fn drain_loopback(self: &Arc<Self>) -> usize {
        if self.loopback.is_paused() || self.loopback.is_empty() {
            return 0;
        }
        if self
            .loopback_draining
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return 0;
        }

        let mut total = 0usize;
        loop {
            let budget = LOOPBACK_DRAIN_BUDGET.saturating_sub(total);
            if budget == 0 {
                break;
            }
            let n = self.loopback.drain_with(budget, |pkt| match pkt {
                LoopbackPacket::Ipv4(bytes) => self.rx_ipv4(&bytes),
                LoopbackPacket::Ipv6(bytes) => self.rx_ipv6(&bytes),
            });
            total += n;
            if n == 0 || self.loopback.is_paused() {
                break;
            }
        }
        self.loopback_draining.store(false, Ordering::Release);

        // One double-check pass to prevent lost wakeup if another CPU enqueued concurrently.
        if !self.loopback.is_empty()
            && !self.loopback.is_paused()
            && total < LOOPBACK_DRAIN_BUDGET
        {
            if self
                .loopback_draining
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let budget = LOOPBACK_DRAIN_BUDGET.saturating_sub(total);
                let n = self.loopback.drain_with(budget, |pkt| match pkt {
                    LoopbackPacket::Ipv4(bytes) => self.rx_ipv4(&bytes),
                    LoopbackPacket::Ipv6(bytes) => self.rx_ipv6(&bytes),
                });
                total += n;
                self.loopback_draining.store(false, Ordering::Release);
            }
        }
        total
    }

    /// Process a single raw Ethernet II frame received from a NIC.
    pub fn rx_eth_frame(self: &Arc<Self>, frame: &[u8]) {
        let cfg = self.config();
        let now_ns = self.now_ns();
        self.rx_eth_frame_fast(frame, &cfg, now_ns, false);
    }

    fn rx_eth_frame_fast(
        self: &Arc<Self>,
        frame: &[u8],
        cfg: &InterfaceConfig,
        now_ns: u64,
        csum_ok: bool,
    ) {
        let Some((hdr, payload)) = EthHeader::parse(frame) else {
            return;
        };
        if !cfg.accepts_eth_dst(hdr.dst) {
            return;
        }
        match hdr.ethertype {
            ETH_P_ARP => {
                if let Some(arp_pkt) = ArpPacket::parse(payload) {
                    let action = self.arp.handle_packet(&arp_pkt, cfg.ipv4, cfg.mac, now_ns);
                    if let Some(reply_frame) = action.reply_frame {
                        let _ = self.tx_eth_frame(&reply_frame);
                    }
                    for (dst_mac, ip_pkt) in action.flushed_packets {
                        let f = eth::build_frame(dst_mac, cfg.mac, ETH_P_IP, &ip_pkt);
                        let _ = self.tx_eth_frame(&f);
                    }
                }
            }
            ETH_P_IP => self.rx_ipv4_fast(payload, cfg, now_ns, csum_ok),
            ETH_P_IPV6 => self.rx_ipv6_fast(payload, cfg, now_ns, csum_ok),
            _ => {}
        }
    }

    /// Process an IPv4 packet (from Ethernet or Loopback), reassembling fragmented datagrams.
    pub fn rx_ipv4(self: &Arc<Self>, pkt: &[u8]) {
        let cfg = self.config();
        let now_ns = self.now_ns();
        self.rx_ipv4_fast(pkt, &cfg, now_ns, false);
    }

    fn rx_ipv4_fast(
        self: &Arc<Self>,
        pkt: &[u8],
        cfg: &InterfaceConfig,
        now_ns: u64,
        csum_ok: bool,
    ) {
        let Some((hdr, payload)) = Ipv4Header::parse(pkt) else {
            return;
        };
        if !cfg.is_local_ipv4(hdr.dst) && hdr.dst != Ipv4Addr::BROADCAST {
            return;
        }
        if hdr.is_fragmented() {
            if let Some((full_hdr, full_payload)) = self.ipv4_frags.insert(&hdr, payload, now_ns) {
                self.dispatch_ipv4(&full_hdr, &full_payload, cfg, now_ns, false);
            }
            return;
        }
        self.dispatch_ipv4(&hdr, payload, cfg, now_ns, csum_ok);
    }

    fn dispatch_ipv4(
        self: &Arc<Self>,
        hdr: &Ipv4Header,
        payload: &[u8],
        cfg: &InterfaceConfig,
        now_ns: u64,
        csum_ok: bool,
    ) {
        match hdr.protocol {
            IPPROTO_ICMP => match icmp::handle_icmpv4(hdr, payload, cfg) {
                Icmpv4Action::None => {}
                Icmpv4Action::SendIpv4 { dst, packet } => {
                    let _ = self.send_ipv4_packet(dst, packet);
                }
                Icmpv4Action::EchoReply(rec) => self.record_echo_reply(rec),
                Icmpv4Action::DestUnreach {
                    code,
                    inner_proto,
                    orig_src,
                    orig_dst,
                    orig_src_port,
                    orig_dst_port,
                } => {
                    let errno = match code {
                        0 => Errno::ENETUNREACH,
                        1 => Errno::EHOSTUNREACH,
                        2 | 3 => Errno::ECONNREFUSED,
                        4 => Errno::EMSGSIZE,
                        _ => Errno::EHOSTUNREACH,
                    };
                    match inner_proto {
                        IPPROTO_UDP => self.udp.deliver_icmp_error(
                            IpAddr::V4(orig_src),
                            orig_src_port,
                            IpAddr::V4(orig_dst),
                            orig_dst_port,
                            errno,
                        ),
                        IPPROTO_TCP => self.tcp.deliver_icmp_error(
                            self,
                            IpAddr::V4(orig_src),
                            orig_src_port,
                            IpAddr::V4(orig_dst),
                            orig_dst_port,
                            errno,
                        ),
                        _ => {}
                    }
                }
            },
            IPPROTO_UDP => {
                self.udp.deliver_fast(
                    IpAddr::V4(hdr.src),
                    IpAddr::V4(hdr.dst),
                    payload,
                    csum_ok,
                );
            }
            IPPROTO_TCP => {
                self.tcp.deliver_fast(
                    self,
                    IpAddr::V4(hdr.src),
                    IpAddr::V4(hdr.dst),
                    payload,
                    now_ns,
                    csum_ok,
                );
            }
            _ => {}
        }
    }

    /// Process an IPv6 packet (from Ethernet or Loopback).
    pub fn rx_ipv6(self: &Arc<Self>, pkt: &[u8]) {
        let cfg = self.config();
        let now_ns = self.now_ns();
        self.rx_ipv6_fast(pkt, &cfg, now_ns, false);
    }

    fn rx_ipv6_fast(
        self: &Arc<Self>,
        pkt: &[u8],
        cfg: &InterfaceConfig,
        now_ns: u64,
        csum_ok: bool,
    ) {
        let Some((hdr, payload)) = Ipv6Header::parse(pkt) else {
            return;
        };
        if !cfg.is_local_ipv6(hdr.dst) && !ipv6::is_multicast(hdr.dst) {
            return;
        }
        match hdr.next_header {
            IPPROTO_ICMPV6 => {
                let action = icmp::handle_icmpv6(&hdr, payload, cfg, &self.ndp, now_ns);
                if let Some(rec) = action.echo_reply {
                    self.record_echo_reply(rec);
                }
                for (dst_mac, queued_pkt) in action.flushed {
                    let f = eth::build_frame(dst_mac, cfg.mac, ETH_P_IPV6, &queued_pkt);
                    let _ = self.tx_eth_frame(&f);
                }
                if let Some((dst, reply_pkt)) = action.reply {
                    let _ = self.send_ipv6_packet(dst, reply_pkt);
                }
            }
            IPPROTO_UDP => {
                self.udp.deliver_fast(
                    IpAddr::V6(hdr.src),
                    IpAddr::V6(hdr.dst),
                    payload,
                    csum_ok,
                );
            }
            IPPROTO_TCP => {
                self.tcp.deliver_fast(
                    self,
                    IpAddr::V6(hdr.src),
                    IpAddr::V6(hdr.dst),
                    payload,
                    now_ns,
                    csum_ok,
                );
            }
            _ => {}
        }
    }

    /// Lock-free check whether any active external NIC currently reports pending RX frames.
    fn any_nic_rx_ready(&self) -> bool {
        let mut stack_devs: [Option<Arc<dyn NetDevice>>; 4] = [None, None, None, None];
        let mut overflow_devs = Vec::new();
        let stack_len = self.collect_active_devices(&mut stack_devs, &mut overflow_devs);
        stack_devs[..stack_len]
            .iter()
            .flatten()
            .chain(overflow_devs.iter())
            .any(|dev| dev.has_rx_ready())
    }

    /// Throttled wrapper used by per-socket `poll()` so scanning 30 watched sockets in one
    /// `epoll_wait`/`poll` sweep doesn't redundantly hammer NIC rings 30 times within 150 us,
    /// while NEVER throttling when a VirtIO-Net RX ring actually has completed frames waiting.
    pub fn poll_devices_throttled(self: &Arc<Self>) -> usize {
        if !self.use_manual_clock.load(Ordering::Relaxed)
            && self.loopback.is_empty()
            && !self.any_nic_rx_ready()
        {
            let now = self.now_ns();
            let last = self.last_poll_done_ns.load(Ordering::Relaxed);
            if last != 0 && now.saturating_sub(last) < 150_000 {
                return 0;
            }
        }
        self.poll_devices()
    }

    /// Bounded NAPI-style network progress driver:
    /// 1. Drains loopback queue up to budget (only when non-empty)
    /// 2. Polls every attached/registered `NetDevice` RX queue via zero-alloc `rx_poll_batch`
    /// 3. Flushes coalesced TCP ACKs (only when packets arrived & ACKs are pending)
    /// 4. Drives TCP retransmit / persist / TIME_WAIT timers (at most every 10 ms in live mode)
    /// 5. Periodically retries pending ARP requests & expires ARP/NDP caches
    ///
    /// Returns total packets processed in this poll cycle.
    pub fn poll_devices(self: &Arc<Self>) -> usize {
        if self
            .poll_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return 0;
        }
        struct PollActiveGuard<'a>(&'a AtomicBool);
        impl Drop for PollActiveGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _active_guard = PollActiveGuard(&self.poll_active);

        let t0 = r20_core::perf::ticks_if_enabled();
        r20_core::perf::inc(&r20_core::perf::PERF.net_poll_calls);
        let _ = self.drain_tx_retry();
        let mut processed = if !self.loopback.is_empty() {
            self.drain_loopback()
        } else {
            0
        };

        let mut stack_devs: [Option<Arc<dyn NetDevice>>; 4] = [None, None, None, None];
        let mut overflow_devs = Vec::new();
        let stack_len = self.collect_active_devices(&mut stack_devs, &mut overflow_devs);
        let mut now_ns = self.now_ns();
        if stack_len > 0 || !overflow_devs.is_empty() {
            let cfg = self.config();
            for _pass in 0..4 {
                let mut nic_rx = 0usize;
                self.in_rx_batch.store(true, Ordering::Release);
                for dev in stack_devs[..stack_len]
                    .iter()
                    .flatten()
                    .chain(overflow_devs.iter())
                {
                    if !dev.has_rx_ready() {
                        continue;
                    }
                    let num_q = dev.num_queues().max(1);
                    for q in 0..num_q {
                        nic_rx += dev.rx_poll_batch_ex(
                            q,
                            NAPI_POLL_BUDGET,
                            &mut |frame, csum_ok| {
                                self.rx_eth_frame_fast(frame, &cfg, now_ns, csum_ok);
                            },
                        );
                    }
                }
                self.in_rx_batch.store(false, Ordering::Release);
                processed += nic_rx;
                if nic_rx > 0 && self.tcp.has_pending_acks() {
                    self.tcp.flush_pending_acks(self);
                }
                if nic_rx == 0 {
                    break;
                }
                now_ns = self.now_ns();
            }
        }

        if self.tcp.active_conn_count() > 0 {
            let last_t = self.last_tcp_timer_ns.load(Ordering::Relaxed);
            let manual = self.use_manual_clock.load(Ordering::Relaxed);
            if manual || last_t == 0 || now_ns < last_t || now_ns.saturating_sub(last_t) >= 10_000_000 {
                self.last_tcp_timer_ns.store(now_ns, Ordering::Relaxed);
                self.tcp.poll_timers(self, now_ns);
            }
        }

        // Actively retry pending ARP requests every 250 ms without waiting for a new TX packet.
        if self.arp.has_pending() {
            let retry_targets = self.arp.collect_retry_targets(now_ns);
            if !retry_targets.is_empty() {
                let cfg = self.config();
                for target_ip in retry_targets {
                    let req = ArpPacket::request(cfg.mac, cfg.ipv4, target_ip);
                    let _ = self.tx_eth_frame(&req.to_eth_frame());
                }
            }
        }

        let last_exp = self.last_expire_ns.load(Ordering::Relaxed);
        if now_ns.saturating_sub(last_exp) >= CACHE_EXPIRE_INTERVAL_NS {
            if self
                .last_expire_ns
                .compare_exchange(last_exp, now_ns, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                self.arp.expire(now_ns);
                self.ndp.expire(now_ns);
                self.ipv4_frags.expire(now_ns);
            }
        }

        if !self.loopback.is_empty() {
            processed += self.drain_loopback();
        }
        let _ = self.drain_tx_retry();
        self.last_poll_done_ns.store(now_ns, Ordering::Release);
        r20_core::perf::add_ticks(&r20_core::perf::PERF.net_poll_ticks, t0);
        processed
    }

    // --- Typed socket constructors ---

    pub fn create_socket(
        self: &Arc<Self>,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<Arc<SocketFile>> {
        let kind = match (domain, sock_type) {
            (SockDomain::Unix, SockType::Stream | SockType::Dgram | SockType::SeqPacket) => {
                if protocol != 0 {
                    return Err(Errno::EPROTONOSUPPORT);
                }
                SocketKind::Unix(UnixSocket::new(sock_type, self)?)
            }
            (SockDomain::Netlink, SockType::Raw | SockType::Dgram) => {
                SocketKind::Netlink(NetlinkSocket::new_with_stack(sock_type, protocol, self)?)
            }
            (SockDomain::Inet | SockDomain::Inet6, SockType::Stream) => {
                if protocol != 0 && protocol != IPPROTO_TCP_OPT {
                    return Err(Errno::EPROTONOSUPPORT);
                }
                SocketKind::Tcp(TcpSocket::new(domain, self))
            }
            (SockDomain::Inet | SockDomain::Inet6, SockType::Dgram) => {
                if protocol != 0 && protocol != IPPROTO_UDP_OPT {
                    return Err(Errno::EPROTONOSUPPORT);
                }
                SocketKind::Udp(UdpSocket::new(domain, self))
            }
            (SockDomain::Unix | SockDomain::Netlink, _) => return Err(Errno::ESOCKTNOSUPPORT),
            (_, SockType::SeqPacket | SockType::Raw) => return Err(Errno::ESOCKTNOSUPPORT),
        };

        let resolved_proto = match (domain, sock_type) {
            (SockDomain::Unix, _) => 0,
            (SockDomain::Netlink, _) => protocol,
            (_, SockType::Stream) => IPPROTO_TCP_OPT,
            (_, SockType::Dgram) => IPPROTO_UDP_OPT,
            _ => protocol,
        };
        let ino = self.next_sock_ino.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(SocketFile::new(
            ino,
            domain,
            sock_type,
            resolved_proto,
            flags,
            Arc::clone(self),
            kind,
        )))
    }

    pub fn create_socketpair(
        self: &Arc<Self>,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<(Arc<SocketFile>, Arc<SocketFile>)> {
        if domain != SockDomain::Unix {
            return Err(Errno::EOPNOTSUPP);
        }
        if protocol != 0 {
            return Err(Errno::EPROTONOSUPPORT);
        }
        let (a, b) = UnixSocket::new_pair(sock_type, self)?;
        let ino_a = self.next_sock_ino.fetch_add(1, Ordering::Relaxed);
        let ino_b = self.next_sock_ino.fetch_add(1, Ordering::Relaxed);
        let fa = Arc::new(SocketFile::new(
            ino_a,
            domain,
            sock_type,
            0,
            flags,
            Arc::clone(self),
            SocketKind::Unix(a),
        ));
        let fb = Arc::new(SocketFile::new(
            ino_b,
            domain,
            sock_type,
            0,
            flags,
            Arc::clone(self),
            SocketKind::Unix(b),
        ));
        Ok((fa, fb))
    }
}

impl NetOps for NetStack {
    fn socket(
        &self,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<Arc<dyn SocketOps>> {
        let st = self.arc_self()?;
        let file = st.create_socket(domain, sock_type, protocol, flags)?;
        Ok(file)
    }

    fn socketpair(
        &self,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<(Arc<dyn SocketOps>, Arc<dyn SocketOps>)> {
        let st = self.arc_self()?;
        let (a, b) = st.create_socketpair(domain, sock_type, protocol, flags)?;
        Ok((a, b))
    }

    fn poll_network(&self) {
        if let Ok(st) = self.arc_self() {
            let _ = st.poll_devices();
        }
    }

    fn list_interfaces(&self) -> Vec<NetIfInfo> {
        let cfg = self.config();
        let lo = NetIfInfo {
            name: NetIfInfo::name_bytes("lo"),
            index: 1,
            flags: IFF_UP | IFF_LOOPBACK | IFF_RUNNING,
            mtu: 65536,
            mac: [0u8; 6],
            ipv4: Some(Ipv4Addr::LOCALHOST),
            ipv4_prefix: 8,
            ipv4_netmask: Some(Ipv4Addr::new(255, 0, 0, 0)),
            ipv4_broadcast: None,
            ipv6_ll: Some(Ipv6Addr::LOCALHOST),
        };
        let eth0 = NetIfInfo {
            name: NetIfInfo::name_bytes("eth0"),
            index: 2,
            flags: IFF_UP | IFF_BROADCAST | IFF_RUNNING | IFF_MULTICAST,
            mtu: cfg.mtu as u32,
            mac: cfg.mac.octets(),
            ipv4: Some(cfg.ipv4),
            ipv4_prefix: cfg.ipv4_prefix_len,
            ipv4_netmask: Some(cfg.ipv4_netmask()),
            ipv4_broadcast: Some(cfg.ipv4_broadcast()),
            ipv6_ll: Some(cfg.ipv6_link_local),
        };
        vec![lo, eth0]
    }

    fn list_routes_v4(&self) -> Vec<NetRouteInfo> {
        let cfg = self.config();
        let mut routes = Vec::with_capacity(3);
        if !cfg.ipv4_gateway.is_unspecified() {
            routes.push(NetRouteInfo {
                dst: Ipv4Addr::UNSPECIFIED,
                prefix: 0,
                gateway: cfg.ipv4_gateway,
                oif_index: 2,
            });
        }
        routes.push(NetRouteInfo {
            dst: cfg.ipv4_network(),
            prefix: cfg.ipv4_prefix_len,
            gateway: Ipv4Addr::UNSPECIFIED,
            oif_index: 2,
        });
        routes.push(NetRouteInfo {
            dst: Ipv4Addr::new(127, 0, 0, 0),
            prefix: 8,
            gateway: Ipv4Addr::UNSPECIFIED,
            oif_index: 1,
        });
        routes
    }

    fn configure_ipv4(&self, ip: Ipv4Addr, prefix: u8, gw: Ipv4Addr) {
        self.set_ipv4_config(ip, prefix, gw);
        self.probe_gateway_arp();
    }

    fn tcp_proc_summary(&self) -> String {
        self.tcp.proc_summary()
    }

    fn udp_proc_summary(&self) -> String {
        self.udp.proc_summary()
    }
}

/// Internal protocol backend stored inside a [`SocketFile`].
pub enum SocketKind {
    Tcp(Arc<TcpSocket>),
    Udp(Arc<UdpSocket>),
    Unix(Arc<UnixSocket>),
    Netlink(Arc<NetlinkSocket>),
}

/// Open socket file description implementing both [`FileOps`] and [`SocketOps`].
pub struct SocketFile {
    ino: u64,
    domain: SockDomain,
    sock_type: SockType,
    protocol: i32,
    open_flags: AtomicU32,
    stack: Arc<NetStack>,
    kind: SocketKind,
}

impl SocketFile {
    fn new(
        ino: u64,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        sock_flags: u32,
        stack: Arc<NetStack>,
        kind: SocketKind,
    ) -> Self {
        let mut fl = OpenFlags::O_RDWR;
        if (sock_flags & SOCK_NONBLOCK) != 0 {
            fl |= OpenFlags::O_NONBLOCK;
        }
        if (sock_flags & SOCK_CLOEXEC) != 0 {
            fl |= OpenFlags::O_CLOEXEC;
        }
        Self {
            ino,
            domain,
            sock_type,
            protocol,
            open_flags: AtomicU32::new(fl.bits()),
            stack,
            kind,
        }
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        OpenFlags(self.open_flags.load(Ordering::Acquire)).is_nonblock()
    }

    #[inline]
    pub fn as_tcp(&self) -> Option<&Arc<TcpSocket>> {
        match &self.kind {
            SocketKind::Tcp(t) => Some(t),
            _ => None,
        }
    }

    #[inline]
    pub fn as_udp(&self) -> Option<&Arc<UdpSocket>> {
        match &self.kind {
            SocketKind::Udp(u) => Some(u),
            _ => None,
        }
    }

    #[inline]
    pub fn as_unix(&self) -> Option<&Arc<UnixSocket>> {
        match &self.kind {
            SocketKind::Unix(u) => Some(u),
            _ => None,
        }
    }

    #[inline]
    pub fn as_netlink(&self) -> Option<&Arc<NetlinkSocket>> {
        match &self.kind {
            SocketKind::Netlink(nl) => Some(nl),
            _ => None,
        }
    }
}

impl Drop for SocketFile {
    fn drop(&mut self) {
        if let SocketKind::Tcp(ref tcp) = self.kind {
            tcp.close_handle();
        }
    }
}

impl FileOps for SocketFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let (n, _) = SocketOps::recvfrom(self, buf, 0)?;
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        SocketOps::sendto(self, buf, 0, None)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        match &self.kind {
            SocketKind::Tcp(t) => t.poll(events),
            SocketKind::Udp(u) => u.poll(events),
            SocketKind::Unix(u) => u.poll(events),
            SocketKind::Netlink(nl) => nl.poll(events),
        }
    }

    fn poll_event_gen(&self) -> u64 {
        match &self.kind {
            SocketKind::Tcp(t) => t.poll_event_gen(),
            SocketKind::Udp(u) => u.poll_event_gen(),
            SocketKind::Unix(u) => u.poll_event_gen(),
            SocketKind::Netlink(nl) => nl.poll_event_gen(),
        }
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        match &self.kind {
            SocketKind::Tcp(t) => t.subscribe_poll(wq),
            SocketKind::Udp(u) => u.subscribe_poll(wq),
            SocketKind::Unix(u) => u.subscribe_poll(wq),
            SocketKind::Netlink(nl) => nl.subscribe_poll(wq),
        }
        true
    }

    fn hw_poll_flags(&self) -> u8 {
        match &self.kind {
            SocketKind::Tcp(_) | SocketKind::Udp(_) => POLL_HW_NET,
            SocketKind::Unix(_) | SocketKind::Netlink(_) => 0,
        }
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 0,
            st_ino: self.ino,
            st_mode: FileMode::sock(0o777).bits(),
            st_nlink: 1,
            st_uid: 0,
            st_gid: 0,
            st_rdev: 0,
            st_size: 0,
            st_blksize: 4096,
            st_blocks: 0,
            ..KStat::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        OpenFlags(self.open_flags.load(Ordering::Acquire))
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        let preserved = self.open_flags.load(Ordering::Acquire) & OpenFlags::O_CLOEXEC.bits();
        let updated = OpenFlags::O_RDWR.bits()
            | preserved
            | (flags.bits() & (OpenFlags::O_NONBLOCK.bits() | OpenFlags::O_CLOEXEC.bits()));
        self.open_flags.store(updated, Ordering::Release);
        Ok(())
    }

    fn as_socket(&self) -> Option<&dyn SocketOps> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl SocketOps for SocketFile {
    fn bind(&self, addr: &SocketAddr) -> SysResult<()> {
        match &self.kind {
            SocketKind::Tcp(t) => t.bind(addr),
            SocketKind::Udp(u) => u.bind(addr),
            SocketKind::Unix(u) => u.bind(addr),
            SocketKind::Netlink(nl) => nl.bind(addr),
        }
    }

    fn listen(&self, backlog: i32) -> SysResult<()> {
        match &self.kind {
            SocketKind::Tcp(t) => t.listen(backlog),
            SocketKind::Udp(_) | SocketKind::Netlink(_) => Err(Errno::EOPNOTSUPP),
            SocketKind::Unix(u) => u.listen(backlog),
        }
    }

    fn accept(&self, flags: u32) -> SysResult<(Arc<dyn SocketOps>, SocketAddr)> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Tcp(t) => {
                let (child, peer) = t.accept(nb)?;
                let ino = self.stack.next_sock_ino.fetch_add(1, Ordering::Relaxed);
                let file = Arc::new(SocketFile::new(
                    ino,
                    self.domain,
                    self.sock_type,
                    self.protocol,
                    flags,
                    Arc::clone(&self.stack),
                    SocketKind::Tcp(child),
                ));
                Ok((file, peer))
            }
            SocketKind::Unix(u) => {
                let (child, peer) = u.accept(nb)?;
                let ino = self.stack.next_sock_ino.fetch_add(1, Ordering::Relaxed);
                let file = Arc::new(SocketFile::new(
                    ino,
                    self.domain,
                    self.sock_type,
                    self.protocol,
                    flags,
                    Arc::clone(&self.stack),
                    SocketKind::Unix(child),
                ));
                Ok((file, peer))
            }
            SocketKind::Udp(_) | SocketKind::Netlink(_) => Err(Errno::EOPNOTSUPP),
        }
    }

    fn connect(&self, addr: &SocketAddr) -> SysResult<()> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Tcp(t) => t.connect(addr, nb),
            SocketKind::Udp(u) => u.connect(addr),
            SocketKind::Unix(u) => u.connect(addr),
            SocketKind::Netlink(_) => Err(Errno::EOPNOTSUPP),
        }
    }

    fn sendto(&self, buf: &[u8], flags: u32, dest: Option<&SocketAddr>) -> SysResult<usize> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Tcp(t) => t.send(buf, flags, nb),
            SocketKind::Udp(u) => u.sendto(buf, flags, dest),
            SocketKind::Unix(u) => u.sendmsg(buf, dest, ScmRights::new(), flags, nb),
            SocketKind::Netlink(nl) => nl.sendto(buf, flags, dest),
        }
    }

    fn recvfrom(&self, buf: &mut [u8], flags: u32) -> SysResult<(usize, SocketAddr)> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Tcp(t) => {
                let n = t.recv(buf, flags, nb)?;
                let peer = t.getpeername().unwrap_or(SocketAddr::Unspecified);
                Ok((n, peer))
            }
            SocketKind::Udp(u) => u.recvfrom(buf, flags, nb),
            SocketKind::Unix(u) => {
                let (n, sender, _rights) = u.recvmsg(buf, flags, nb)?;
                Ok((n, sender.unwrap_or(SocketAddr::Unspecified)))
            }
            SocketKind::Netlink(nl) => nl.recvfrom(buf, flags, nb),
        }
    }

    fn sendmsg(
        &self,
        data: &[u8],
        dest: Option<&SocketAddr>,
        rights: ScmRights,
        flags: u32,
    ) -> SysResult<usize> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Unix(u) => u.sendmsg(data, dest, rights, flags, nb),
            SocketKind::Tcp(t) => {
                if !rights.is_empty() {
                    return Err(Errno::EOPNOTSUPP);
                }
                t.send(data, flags, nb)
            }
            SocketKind::Udp(u) => {
                if !rights.is_empty() {
                    return Err(Errno::EOPNOTSUPP);
                }
                u.sendto(data, flags, dest)
            }
            SocketKind::Netlink(nl) => {
                if !rights.is_empty() {
                    return Err(Errno::EOPNOTSUPP);
                }
                nl.sendto(data, flags, dest)
            }
        }
    }

    fn recvmsg(
        &self,
        buf: &mut [u8],
        flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmRights)> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Unix(u) => u.recvmsg(buf, flags, nb),
            SocketKind::Tcp(t) => {
                let n = t.recv(buf, flags, nb)?;
                let peer = t.getpeername().ok();
                Ok((n, peer, ScmRights::new()))
            }
            SocketKind::Udp(u) => {
                let (n, src) = u.recvfrom(buf, flags, nb)?;
                Ok((n, Some(src), ScmRights::new()))
            }
            SocketKind::Netlink(nl) => {
                let (n, src) = nl.recvfrom(buf, flags, nb)?;
                Ok((n, Some(src), ScmRights::new()))
            }
        }
    }

    fn sendmsg_ancillary(
        &self,
        data: &[u8],
        dest: Option<&SocketAddr>,
        ancillary: ScmAncillary,
        flags: u32,
    ) -> SysResult<usize> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Unix(u) => u.sendmsg_ancillary(data, dest, ancillary, flags, nb),
            SocketKind::Tcp(t) => {
                if !ancillary.rights.is_empty() {
                    return Err(Errno::EOPNOTSUPP);
                }
                t.send(data, flags, nb)
            }
            SocketKind::Udp(u) => {
                if !ancillary.rights.is_empty() {
                    return Err(Errno::EOPNOTSUPP);
                }
                u.sendto(data, flags, dest)
            }
            SocketKind::Netlink(nl) => {
                if !ancillary.rights.is_empty() {
                    return Err(Errno::EOPNOTSUPP);
                }
                nl.sendto(data, flags, dest)
            }
        }
    }

    fn recvmsg_ancillary(
        &self,
        buf: &mut [u8],
        flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmAncillary)> {
        let nb = self.is_nonblock();
        match &self.kind {
            SocketKind::Unix(u) => u.recvmsg_ancillary(buf, flags, nb),
            SocketKind::Tcp(t) => {
                let n = t.recv(buf, flags, nb)?;
                let peer = t.getpeername().ok();
                Ok((n, peer, ScmAncillary::new()))
            }
            SocketKind::Udp(u) => {
                let (n, src) = u.recvfrom(buf, flags, nb)?;
                Ok((n, Some(src), ScmAncillary::new()))
            }
            SocketKind::Netlink(nl) => {
                let (n, src, cred) = nl.recvfrom_with_cred(buf, flags, nb)?;
                let mut anc = ScmAncillary::new();
                anc.cred = cred;
                Ok((n, Some(src), anc))
            }
        }
    }

    fn readable_bytes(&self) -> usize {
        match &self.kind {
            SocketKind::Tcp(t) => t.readable_bytes(),
            SocketKind::Udp(u) => u.readable_bytes(),
            SocketKind::Unix(u) => u.readable_bytes(),
            SocketKind::Netlink(nl) => nl.readable_bytes(),
        }
    }

    fn shutdown(&self, how: i32) -> SysResult<()> {
        match &self.kind {
            SocketKind::Tcp(t) => t.shutdown(how),
            SocketKind::Udp(u) => u.shutdown(how),
            SocketKind::Unix(u) => u.shutdown(how),
            SocketKind::Netlink(nl) => nl.shutdown(how),
        }
    }

    fn getsockname(&self) -> SysResult<SocketAddr> {
        match &self.kind {
            SocketKind::Tcp(t) => t.getsockname(),
            SocketKind::Udp(u) => u.getsockname(),
            SocketKind::Unix(u) => u.getsockname(),
            SocketKind::Netlink(nl) => nl.getsockname(),
        }
    }

    fn getpeername(&self) -> SysResult<SocketAddr> {
        match &self.kind {
            SocketKind::Tcp(t) => t.getpeername(),
            SocketKind::Udp(u) => u.getpeername(),
            SocketKind::Unix(u) => u.getpeername(),
            SocketKind::Netlink(nl) => nl.getpeername(),
        }
    }

    fn peer_cred(&self) -> SysResult<(u32, u32, u32)> {
        match &self.kind {
            SocketKind::Unix(u) => u.peer_cred(),
            _ => Err(Errno::EOPNOTSUPP),
        }
    }

    fn setsockopt(&self, level: i32, optname: i32, val: &[u8]) -> SysResult<()> {
        match level {
            SOL_SOCKET => match optname {
                SO_REUSEADDR | SO_REUSEPORT => {
                    let v = read_opt_bool(val)?;
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_reuse_addr(v),
                        SocketKind::Udp(u) => u.set_reuse_addr(v),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {}
                    }
                    Ok(())
                }
                SO_RCVBUF | SO_RCVBUFFORCE => {
                    let sz = read_opt_i32(val)?.max(0) as usize;
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_rcvbuf(sz),
                        SocketKind::Udp(u) => u.set_rcvbuf(sz),
                        SocketKind::Unix(u) => u.set_rcvbuf(sz),
                        SocketKind::Netlink(nl) => nl.set_rcvbuf(sz),
                    }
                    Ok(())
                }
                SO_SNDBUF | SO_SNDBUFFORCE => {
                    let sz = read_opt_i32(val)?.max(0) as usize;
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_sndbuf(sz),
                        SocketKind::Udp(u) => u.set_sndbuf(sz),
                        SocketKind::Unix(u) => u.set_sndbuf(sz),
                        SocketKind::Netlink(nl) => nl.set_sndbuf(sz),
                    }
                    Ok(())
                }
                SO_KEEPALIVE => {
                    let v = read_opt_bool(val)?;
                    if let SocketKind::Tcp(t) = &self.kind {
                        t.set_keepalive(v);
                    }
                    Ok(())
                }
                SO_BROADCAST => {
                    let v = read_opt_bool(val)?;
                    if let SocketKind::Udp(u) = &self.kind {
                        u.set_broadcast(v);
                    }
                    Ok(())
                }
                SO_RCVTIMEO => {
                    let ns = read_opt_timeval_ns(val)?;
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_rcv_timeout(ns),
                        SocketKind::Udp(u) => u.set_rcv_timeout(ns),
                        SocketKind::Unix(u) => u.set_rcv_timeout(ns),
                        SocketKind::Netlink(nl) => nl.set_rcv_timeout(ns),
                    }
                    Ok(())
                }
                SO_SNDTIMEO => {
                    let ns = read_opt_timeval_ns(val)?;
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_snd_timeout(ns),
                        SocketKind::Udp(_) | SocketKind::Netlink(_) => {}
                        SocketKind::Unix(u) => u.set_snd_timeout(ns),
                    }
                    Ok(())
                }
                SO_LINGER => {
                    if val.len() < 8 {
                        return Err(Errno::EINVAL);
                    }
                    let on = i32::from_ne_bytes([val[0], val[1], val[2], val[3]]) != 0;
                    let secs = i32::from_ne_bytes([val[4], val[5], val[6], val[7]]);
                    if let SocketKind::Tcp(t) = &self.kind {
                        t.set_linger(on, secs);
                    }
                    Ok(())
                }
                SO_PASSCRED => {
                    let v = read_opt_bool(val)?;
                    match &self.kind {
                        SocketKind::Unix(u) => u.set_passcred(v),
                        SocketKind::Netlink(nl) => nl.set_passcred(v),
                        _ => {}
                    }
                    Ok(())
                }
                SO_ATTACH_FILTER | SO_DETACH_FILTER => Ok(()),
                SO_DEBUG | SO_DONTROUTE | SO_OOBINLINE => Ok(()),
                _ => Err(Errno::ENOPROTOOPT),
            },
            IPPROTO_TCP_OPT => match optname {
                TCP_NODELAY => {
                    let v = read_opt_bool(val)?;
                    match &self.kind {
                        SocketKind::Tcp(t) => {
                            t.set_nodelay(v);
                            Ok(())
                        }
                        _ => Err(Errno::ENOPROTOOPT),
                    }
                }
                TCP_MAXSEG => match &self.kind {
                    SocketKind::Tcp(t) => {
                        let mss = read_opt_i32(val)?;
                        if mss < 64 {
                            return Err(Errno::EINVAL);
                        }
                        t.set_maxseg(mss.min(u16::MAX as i32) as u16);
                        Ok(())
                    }
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_CORK => match &self.kind {
                    SocketKind::Tcp(t) => {
                        t.set_cork(read_opt_bool(val)?);
                        Ok(())
                    }
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_KEEPIDLE => match &self.kind {
                    SocketKind::Tcp(t) => {
                        let v = read_opt_i32(val)?;
                        if v < 1 || v > 32767 {
                            return Err(Errno::EINVAL);
                        }
                        t.set_keepidle(v as u32);
                        Ok(())
                    }
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_KEEPINTVL => match &self.kind {
                    SocketKind::Tcp(t) => {
                        let v = read_opt_i32(val)?;
                        if v < 1 || v > 32767 {
                            return Err(Errno::EINVAL);
                        }
                        t.set_keepintvl(v as u32);
                        Ok(())
                    }
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_KEEPCNT => match &self.kind {
                    SocketKind::Tcp(t) => {
                        let v = read_opt_i32(val)?;
                        if v < 1 || v > 127 {
                            return Err(Errno::EINVAL);
                        }
                        t.set_keepcnt(v as u32);
                        Ok(())
                    }
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_QUICKACK => match &self.kind {
                    SocketKind::Tcp(t) => {
                        t.set_quickack(read_opt_bool(val)?);
                        Ok(())
                    }
                    _ => Err(Errno::ENOPROTOOPT),
                },
                _ => Err(Errno::ENOPROTOOPT),
            },
            IPPROTO_IP_OPT => match optname {
                IP_TOS => {
                    let tos = read_opt_i32(val)?;
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_ip_tos((tos & 0xff) as u8),
                        SocketKind::Udp(u) => u.set_ip_tos((tos & 0xff) as u8),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    }
                    Ok(())
                }
                IP_TTL => {
                    let ttl = read_opt_i32(val)?;
                    if !(1..=255).contains(&ttl) {
                        return Err(Errno::EINVAL);
                    }
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_ttl(ttl as u8),
                        SocketKind::Udp(u) => u.set_ttl(ttl as u8),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    }
                    Ok(())
                }
                IP_RECVERR => {
                    let _ = read_opt_bool(val)?;
                    Ok(())
                }
                _ => Err(Errno::ENOPROTOOPT),
            },
            IPPROTO_IPV6_OPT => match optname {
                IPV6_V6ONLY => {
                    let v = read_opt_bool(val)?;
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_v6only(v),
                        SocketKind::Udp(u) => u.set_v6only(v),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    }
                    Ok(())
                }
                IPV6_RECVERR => {
                    let _ = read_opt_bool(val)?;
                    Ok(())
                }
                IPV6_UNICAST_HOPS => {
                    let hops = read_opt_i32(val)?;
                    if !(1..=255).contains(&hops) {
                        return Err(Errno::EINVAL);
                    }
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_ttl(hops as u8),
                        SocketKind::Udp(u) => u.set_ttl(hops as u8),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    }
                    Ok(())
                }
                IPV6_TCLASS => {
                    let tc = read_opt_i32(val)?;
                    let byte = if tc < 0 { 0 } else { (tc & 0xff) as u8 };
                    match &self.kind {
                        SocketKind::Tcp(t) => t.set_ip_tos(byte),
                        SocketKind::Udp(u) => u.set_ip_tos(byte),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    }
                    Ok(())
                }
                _ => Err(Errno::ENOPROTOOPT),
            },
            _ => Err(Errno::ENOPROTOOPT),
        }
    }

    fn getsockopt(&self, level: i32, optname: i32, out: &mut [u8]) -> SysResult<usize> {
        match level {
            SOL_SOCKET => match optname {
                SO_REUSEADDR | SO_REUSEPORT => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.reuse_addr(),
                        SocketKind::Udp(u) => u.reuse_addr(),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => false,
                    };
                    write_opt_i32(out, if v { 1 } else { 0 })
                }
                SO_TYPE => write_opt_i32(out, self.sock_type as i32),
                SO_DOMAIN => write_opt_i32(out, self.domain as i32),
                SO_PROTOCOL => write_opt_i32(out, self.protocol),
                SO_ERROR => {
                    let err = match &self.kind {
                        SocketKind::Tcp(t) => t.take_error(),
                        SocketKind::Udp(u) => u.take_error(),
                        SocketKind::Unix(u) => u.take_error(),
                        SocketKind::Netlink(nl) => nl.take_error(),
                    };
                    write_opt_i32(out, err)
                }
                SO_RCVBUF => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.rcvbuf(),
                        SocketKind::Udp(u) => u.rcvbuf(),
                        SocketKind::Unix(u) => u.rcvbuf(),
                        SocketKind::Netlink(nl) => nl.rcvbuf(),
                    };
                    write_opt_i32(out, v as i32)
                }
                SO_SNDBUF => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.sndbuf(),
                        SocketKind::Udp(u) => u.sndbuf(),
                        SocketKind::Unix(u) => u.sndbuf(),
                        SocketKind::Netlink(nl) => nl.sndbuf(),
                    };
                    write_opt_i32(out, v as i32)
                }
                SO_KEEPALIVE => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.keepalive(),
                        _ => false,
                    };
                    write_opt_i32(out, if v { 1 } else { 0 })
                }
                SO_BROADCAST => {
                    let v = match &self.kind {
                        SocketKind::Udp(u) => u.broadcast(),
                        _ => false,
                    };
                    write_opt_i32(out, if v { 1 } else { 0 })
                }
                SO_ACCEPTCONN => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.is_listening(),
                        SocketKind::Unix(u) => u.is_listening(),
                        SocketKind::Udp(_) | SocketKind::Netlink(_) => false,
                    };
                    write_opt_i32(out, if v { 1 } else { 0 })
                }
                SO_PEERCRED => {
                    if out.len() < 12 {
                        return Err(Errno::EINVAL);
                    }
                    let (pid, uid, gid) = match &self.kind {
                        SocketKind::Unix(u) => match u.peer_cred() {
                            Ok((p, ui, gi)) => (p as i32, ui, gi),
                            Err(_) => (0i32, u32::MAX, u32::MAX),
                        },
                        _ => return Err(Errno::ENOPROTOOPT),
                    };
                    out[0..4].copy_from_slice(&pid.to_ne_bytes());
                    out[4..8].copy_from_slice(&uid.to_ne_bytes());
                    out[8..12].copy_from_slice(&gid.to_ne_bytes());
                    Ok(12)
                }
                SO_LINGER => {
                    if out.len() < 8 {
                        return Err(Errno::EINVAL);
                    }
                    let (on, secs) = match &self.kind {
                        SocketKind::Tcp(t) => t.linger(),
                        _ => (false, 0),
                    };
                    let on_i32: i32 = if on { 1 } else { 0 };
                    out[0..4].copy_from_slice(&on_i32.to_ne_bytes());
                    out[4..8].copy_from_slice(&secs.to_ne_bytes());
                    Ok(8)
                }
                SO_PASSCRED => {
                    let v = match &self.kind {
                        SocketKind::Unix(u) => u.passcred(),
                        SocketKind::Netlink(nl) => nl.passcred(),
                        _ => false,
                    };
                    write_opt_i32(out, if v { 1 } else { 0 })
                }
                SO_RCVTIMEO => {
                    let ns = match &self.kind {
                        SocketKind::Tcp(t) => t.rcv_timeout(),
                        SocketKind::Udp(u) => u.rcv_timeout(),
                        SocketKind::Unix(u) => u.rcv_timeout(),
                        SocketKind::Netlink(nl) => nl.rcv_timeout(),
                    };
                    write_opt_timeval_ns(out, ns)
                }
                SO_SNDTIMEO => {
                    let ns = match &self.kind {
                        SocketKind::Tcp(t) => t.snd_timeout(),
                        SocketKind::Udp(_) | SocketKind::Netlink(_) => None,
                        SocketKind::Unix(u) => u.snd_timeout(),
                    };
                    write_opt_timeval_ns(out, ns)
                }
                _ => Err(Errno::ENOPROTOOPT),
            },
            IPPROTO_TCP_OPT => match optname {
                TCP_NODELAY => match &self.kind {
                    SocketKind::Tcp(t) => write_opt_i32(out, if t.nodelay() { 1 } else { 0 }),
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_MAXSEG => match &self.kind {
                    SocketKind::Tcp(t) => write_opt_i32(out, t.maxseg() as i32),
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_CORK => match &self.kind {
                    SocketKind::Tcp(t) => write_opt_i32(out, if t.cork() { 1 } else { 0 }),
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_KEEPIDLE => match &self.kind {
                    SocketKind::Tcp(t) => write_opt_i32(out, t.keepidle() as i32),
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_KEEPINTVL => match &self.kind {
                    SocketKind::Tcp(t) => write_opt_i32(out, t.keepintvl() as i32),
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_KEEPCNT => match &self.kind {
                    SocketKind::Tcp(t) => write_opt_i32(out, t.keepcnt() as i32),
                    _ => Err(Errno::ENOPROTOOPT),
                },
                TCP_QUICKACK => match &self.kind {
                    SocketKind::Tcp(t) => write_opt_i32(out, if t.quickack() { 1 } else { 0 }),
                    _ => Err(Errno::ENOPROTOOPT),
                },
                _ => Err(Errno::ENOPROTOOPT),
            },
            IPPROTO_IP_OPT => match optname {
                IP_TOS => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.ip_tos() as i32,
                        SocketKind::Udp(u) => u.ip_tos() as i32,
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    };
                    write_opt_i32(out, v)
                }
                IP_TTL => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.ttl() as i32,
                        SocketKind::Udp(u) => u.ttl() as i32,
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    };
                    write_opt_i32(out, v)
                }
                _ => Err(Errno::ENOPROTOOPT),
            },
            IPPROTO_IPV6_OPT => match optname {
                IPV6_V6ONLY => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.v6only(),
                        SocketKind::Udp(u) => u.v6only(),
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    };
                    write_opt_i32(out, if v { 1 } else { 0 })
                }
                IPV6_UNICAST_HOPS => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.ttl() as i32,
                        SocketKind::Udp(u) => u.ttl() as i32,
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    };
                    write_opt_i32(out, v)
                }
                IPV6_TCLASS => {
                    let v = match &self.kind {
                        SocketKind::Tcp(t) => t.ip_tos() as i32,
                        SocketKind::Udp(u) => u.ip_tos() as i32,
                        SocketKind::Unix(_) | SocketKind::Netlink(_) => {
                            return Err(Errno::ENOPROTOOPT)
                        }
                    };
                    write_opt_i32(out, v)
                }
                _ => Err(Errno::ENOPROTOOPT),
            },
            _ => Err(Errno::ENOPROTOOPT),
        }
    }
}

fn read_opt_i32(val: &[u8]) -> SysResult<i32> {
    if val.len() < 4 {
        return Err(Errno::EINVAL);
    }
    Ok(i32::from_ne_bytes([val[0], val[1], val[2], val[3]]))
}

fn read_opt_bool(val: &[u8]) -> SysResult<bool> {
    if val.len() >= 4 {
        Ok(read_opt_i32(val)? != 0)
    } else if val.len() == 1 {
        Ok(val[0] != 0)
    } else {
        Err(Errno::EINVAL)
    }
}

fn write_opt_i32(out: &mut [u8], v: i32) -> SysResult<usize> {
    if out.len() < 4 {
        return Err(Errno::EINVAL);
    }
    out[0..4].copy_from_slice(&v.to_ne_bytes());
    Ok(4)
}

fn read_opt_timeval_ns(val: &[u8]) -> SysResult<Option<u64>> {
    if val.len() < 16 {
        return Err(Errno::EINVAL);
    }
    let tv_sec = i64::from_ne_bytes(val[0..8].try_into().unwrap());
    let tv_usec = i64::from_ne_bytes(val[8..16].try_into().unwrap());
    if tv_sec < 0 || tv_usec < 0 || tv_usec >= 1_000_000 {
        return Err(Errno::EDOM);
    }
    let ns = Timeval::new(tv_sec, tv_usec).to_nanos();
    if ns == 0 {
        Ok(None)
    } else {
        Ok(Some(ns))
    }
}

fn write_opt_timeval_ns(out: &mut [u8], ns: Option<u64>) -> SysResult<usize> {
    if out.len() < 16 {
        return Err(Errno::EINVAL);
    }
    let tv = Timeval::from_nanos(ns.unwrap_or(0));
    out[0..8].copy_from_slice(&tv.tv_sec.to_ne_bytes());
    out[8..16].copy_from_slice(&tv.tv_usec.to_ne_bytes());
    Ok(16)
}
