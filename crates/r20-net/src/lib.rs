//! R20 unified pure-Rust, zero-dependency network stack:
//! - Layer 2: Ethernet II codec, ARP cache + pending queue, zero-copy Loopback (`127.0.0.1` & `::1`)
//! - Layer 3: IPv4 + IPv6 basic stack, ICMPv4 Echo, ICMPv6 Echo + NDP (NS/NA)
//! - Layer 4: Dual-stack UDP & full RFC TCP (11 states, window scaling, OOO reassembly,
//!   retransmit timer, fast retransmit, integer RFC 8312 CUBIC congestion control, sharded tables)
//! - Local IPC: Full `AF_UNIX` (`SOCK_STREAM`, `SOCK_DGRAM`, `SOCK_SEQPACKET`, `socketpair`,
//!   pathname & abstract namespace) with atomic `SCM_RIGHTS` FD passing.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod arp;
pub mod eth;
pub mod icmp;
pub mod ipv4;
pub mod ipv6;
pub mod loopback;
pub mod netlink;
pub mod ring;
pub mod socket;
pub mod tcp;
pub mod udp;
pub mod unix;

#[cfg(test)]
mod tests;

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};
use r20_core::hal::BootInfo;
use r20_core::net_iface::{
    Ipv4Addr, Ipv6Addr, NetIfInfo, NetOps, NetRouteInfo, SockDomain, SockType, SocketAddr,
    SocketOps,
};
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, WaitQueue, WaitToken};

pub use crate::eth::{InterfaceConfig, MacAddr};
pub use crate::socket::{NetStack, SocketFile};
pub use crate::tcp::{CubicCc, TcpState};

/// Unified IPv4 / IPv6 address enum shared internally across L3/L4 modules.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum IpAddr {
    V4(Ipv4Addr),
    V6(Ipv6Addr),
}

impl IpAddr {
    #[inline]
    pub const fn is_unspecified(self) -> bool {
        match self {
            Self::V4(v) => v.is_unspecified(),
            Self::V6(v) => v.is_unspecified(),
        }
    }

    #[inline]
    pub const fn is_loopback(self) -> bool {
        match self {
            Self::V4(v) => v.is_loopback(),
            Self::V6(v) => v.is_loopback(),
        }
    }

    #[inline]
    pub const fn is_v4(self) -> bool {
        matches!(self, Self::V4(_))
    }

    #[inline]
    pub const fn is_v6(self) -> bool {
        matches!(self, Self::V6(_))
    }

    #[inline]
    pub const fn to_socket_addr(self, port: u16) -> SocketAddr {
        match self {
            Self::V4(v) => SocketAddr::V4(v, port),
            Self::V6(v) => SocketAddr::V6(v, port),
        }
    }
}

/// Read monotonic kernel time in nanoseconds from HAL counter or vDSO if available.
fn kernel_monotonic_ns() -> Option<u64> {
    if let Some(hal) = KernelServices::hal() {
        let freq = hal.ticks_per_sec();
        if freq > 0 {
            return Some(((hal.ticks() as u128 * 1_000_000_000u128) / freq as u128) as u64);
        }
    }
    let vdso = KernelServices::read_vdso();
    let ns = (vdso.mono_sec.max(0) as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(vdso.mono_nsec.max(0) as u64);
    if ns > 0 {
        Some(ns)
    } else {
        None
    }
}

/// Network wait queue wrapping `r20_core::sync::WaitQueue`, with host `Condvar` support under
/// `#[cfg(test)]` so multi-threaded host tests can exercise real blocking socket I/O.
pub struct NetWaitQueue {
    inner: WaitQueue,
    #[cfg(test)]
    host_notify: (std::sync::Mutex<u64>, std::sync::Condvar),
}

impl NetWaitQueue {
    pub fn new() -> Self {
        Self {
            inner: WaitQueue::new(),
            #[cfg(test)]
            host_notify: (std::sync::Mutex::new(0), std::sync::Condvar::new()),
        }
    }

    #[inline]
    pub fn current_seq(&self) -> u64 {
        self.inner.current_seq().wrapping_add(1)
    }

    #[inline]
    pub fn subscribe(&self, downstream: &Arc<WaitQueue>) {
        self.inner.subscribe(downstream);
    }

    pub fn wake_one(&self) {
        let _ = self.inner.wake_one();
        KernelServices::notify_io_event();
        #[cfg(test)]
        {
            let mut gen = self.host_notify.0.lock().unwrap();
            *gen = gen.wrapping_add(1);
            self.host_notify.1.notify_one();
        }
    }

    pub fn wake_all(&self) {
        let _ = self.inner.wake_all();
        KernelServices::notify_io_event();
        #[cfg(test)]
        {
            let mut gen = self.host_notify.0.lock().unwrap();
            *gen = gen.wrapping_add(1);
            self.host_notify.1.notify_all();
        }
    }

    /// Block until `cond()` becomes `true`, calling `poll_step()` before parking.
    ///
    /// When `poll_nics` is `true` (socket waiting on an external NIC such as VirtIO-Net SLIRP),
    /// kernel-mode waits interleave brief yields and 1 ms timed sleeps so `poll_devices()` and
    /// TCP timers always make progress even without an external timer-interrupt network poller.
    pub fn wait_until_with<F, P>(
        &self,
        mut cond: F,
        mut poll_step: P,
        timeout_ns: Option<u64>,
        poll_nics: bool,
    ) -> SysResult<()>
    where
        F: FnMut() -> bool,
        P: FnMut(),
    {
        #[cfg(test)]
        let host_start = std::time::Instant::now();
        let kernel_start_ns = if timeout_ns.is_some() || poll_nics {
            kernel_monotonic_ns()
        } else {
            None
        };
        let mut kernel_slept_ns: u64 = 0;
        let mut fast_polls: u32 = 0;
        let mut idle_sleeps: u32 = 0;

        loop {
            if cond() {
                return Ok(());
            }
            poll_step();
            if cond() {
                return Ok(());
            }

            if let Some(sched) = KernelServices::sched() {
                if poll_nics {
                    let elapsed_ns = match (kernel_start_ns, kernel_monotonic_ns()) {
                        (Some(start), Some(now)) => now.saturating_sub(start).max(kernel_slept_ns),
                        _ => kernel_slept_ns,
                    };
                    if let Some(limit_ns) = timeout_ns {
                        if elapsed_ns >= limit_ns {
                            return Err(Errno::EAGAIN);
                        }
                    }
                    // Adaptive NAPI micro-poll window (~600 us) covers QEMU SLIRP DNS (~90 us)
                    // and active HTTP burst turnaround (~150-400 us) without sleeping, then
                    // backs off smoothly (100 us -> 250 us -> 1 ms) for truly idle sockets.
                    if elapsed_ns < 600_000 {
                        fast_polls = fast_polls.wrapping_add(1);
                        if (fast_polls & 63) == 0 {
                            sched.yield_now();
                        } else {
                            core::hint::spin_loop();
                        }
                        continue;
                    }
                    let step = if idle_sleeps < 4 {
                        100_000
                    } else if idle_sleeps < 8 {
                        250_000
                    } else {
                        1_000_000
                    };
                    idle_sleeps = idle_sleeps.saturating_add(1);
                    let slice = match timeout_ns {
                        Some(limit_ns) => (limit_ns - elapsed_ns).min(step),
                        None => step,
                    };
                    sched.sleep_ns(slice)?;
                    kernel_slept_ns = kernel_slept_ns.saturating_add(slice);
                    continue;
                }

                // Loopback / Unix / Netlink wait: always park directly on `self.inner` so
                // peer `wake_all()` wakes us immediately via `WF_SYNC` even when `SO_RCVTIMEO`
                // (`timeout_ns.is_some()`) is configured!
                if let Some(limit_ns) = timeout_ns {
                    let elapsed_ns = match (kernel_start_ns, kernel_monotonic_ns()) {
                        (Some(start), Some(now)) => now.saturating_sub(start),
                        _ => kernel_slept_ns,
                    };
                    if elapsed_ns >= limit_ns {
                        return Err(Errno::EAGAIN);
                    }
                    let rem = limit_ns - elapsed_ns;
                    let ready = self.inner.wait_once_timeout(rem, &mut cond)?;
                    if ready {
                        return Ok(());
                    }
                    if kernel_start_ns.is_none() {
                        kernel_slept_ns = kernel_slept_ns.saturating_add(rem);
                    }
                    continue;
                }

                let task_id = sched.current_task_id();
                let task_wake_seq = sched.current_wake_seq();
                let q_token = self.inner.prepare_wait(task_id);
                if cond() {
                    self.inner.finish_wait(q_token);
                    return Ok(());
                }
                if self.inner.is_token_woken(q_token) {
                    self.inner.finish_wait(q_token);
                    continue;
                }
                let park_token = WaitToken {
                    task_id,
                    wait_seq: if task_wake_seq != 0 {
                        task_wake_seq
                    } else {
                        q_token.wait_seq
                    },
                };
                let res = sched.park_task(park_token);
                self.inner.finish_wait(q_token);
                res?;
                continue;
            }

            #[cfg(test)]
            {
                let mut gen = self.host_notify.0.lock().unwrap();
                if cond() {
                    return Ok(());
                }
                if let Some(limit_ns) = timeout_ns {
                    let elapsed = host_start.elapsed().as_nanos() as u64;
                    if elapsed >= limit_ns {
                        return Err(Errno::EAGAIN);
                    }
                    let rem = core::time::Duration::from_nanos(limit_ns - elapsed);
                    let wait_dur = if poll_nics {
                        rem.min(core::time::Duration::from_millis(1))
                    } else {
                        rem
                    };
                    let (g, res) = self.host_notify.1.wait_timeout(gen, wait_dur).unwrap();
                    gen = g;
                    if res.timed_out() && !cond() && !poll_nics {
                        return Err(Errno::EAGAIN);
                    }
                } else {
                    let wait_dur = if poll_nics {
                        core::time::Duration::from_millis(1)
                    } else {
                        core::time::Duration::from_millis(5)
                    };
                    let (g, _) = self.host_notify.1.wait_timeout(gen, wait_dur).unwrap();
                    gen = g;
                }
                drop(gen);
                continue;
            }

            #[cfg(not(test))]
            {
                let _ = (
                    timeout_ns,
                    poll_nics,
                    kernel_start_ns,
                    kernel_slept_ns,
                    fast_polls,
                    idle_sleeps,
                );
                return Err(Errno::EAGAIN);
            }
        }
    }
}

impl Default for NetWaitQueue {
    fn default() -> Self {
        Self::new()
    }
}

// --- Global kernel network service ---

static GLOBAL_STACK: IrqSpinLock<Option<Arc<NetStack>>> =
    IrqSpinLock::with_rank(None, LockRank::Socket);

struct GlobalNetService;

impl GlobalNetService {
    #[inline]
    fn stack() -> SysResult<Arc<NetStack>> {
        GLOBAL_STACK.lock().clone().ok_or(Errno::ENETDOWN)
    }
}

impl NetOps for GlobalNetService {
    fn socket(
        &self,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<Arc<dyn SocketOps>> {
        let st = Self::stack()?;
        st.socket(domain, sock_type, protocol, flags)
    }

    fn socketpair(
        &self,
        domain: SockDomain,
        sock_type: SockType,
        protocol: i32,
        flags: u32,
    ) -> SysResult<(Arc<dyn SocketOps>, Arc<dyn SocketOps>)> {
        let st = Self::stack()?;
        st.socketpair(domain, sock_type, protocol, flags)
    }

    fn poll_network(&self) {
        if let Ok(st) = Self::stack() {
            let _ = st.poll_devices();
        }
    }

    fn list_interfaces(&self) -> Vec<NetIfInfo> {
        Self::stack().map(|st| st.list_interfaces()).unwrap_or_default()
    }

    fn list_routes_v4(&self) -> Vec<NetRouteInfo> {
        Self::stack().map(|st| st.list_routes_v4()).unwrap_or_default()
    }

    fn configure_ipv4(&self, ip: Ipv4Addr, prefix: u8, gw: Ipv4Addr) {
        if let Ok(st) = Self::stack() {
            st.configure_ipv4(ip, prefix, gw);
        }
    }

    fn tcp_proc_summary(&self) -> String {
        Self::stack().map(|st| st.tcp_proc_summary()).unwrap_or_default()
    }

    fn udp_proc_summary(&self) -> String {
        Self::stack().map(|st| st.udp_proc_summary()).unwrap_or_default()
    }
}

static GLOBAL_NET_SERVICE: GlobalNetService = GlobalNetService;

/// Return a handle to the global kernel [`NetStack`] if [`init`] has been called.
pub fn global_stack() -> Option<Arc<NetStack>> {
    GLOBAL_STACK.lock().clone()
}

/// Initialize the unified R20 networking stack and register [`NetOps`] into [`KernelServices`].
pub fn init(_boot_info: &BootInfo) {
    let stack = {
        let mut slot = GLOBAL_STACK.lock();
        if let Some(ref existing) = *slot {
            Arc::clone(existing)
        } else {
            let s = NetStack::new_kernel();
            *slot = Some(Arc::clone(&s));
            s
        }
    };

    stack.sync_from_kernel_devices();
    stack.probe_gateway_arp();
    let cfg = stack.config();
    KernelServices::register_net(&GLOBAL_NET_SERVICE);
    KernelServices::register_uevent_emitter(netlink::broadcast_uevent);

    r20_core::kinfo!(
        "net: stack initialized (ip={}/{}, gw={}, mac={}, ipv6=fe80::2 & ::1)",
        cfg.ipv4,
        cfg.ipv4_prefix_len,
        cfg.ipv4_gateway,
        cfg.mac
    );
}
