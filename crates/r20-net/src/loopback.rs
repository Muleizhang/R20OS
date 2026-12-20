//! Zero-copy IPv4 (`127.0.0.1`) & IPv6 (`::1`) loopback fast path and `LoopbackDevice`.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use r20_core::dev_iface::NetDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{IrqSpinLock, LockRank};

/// Default loopback MTU (65535 bytes, matching Linux `lo` jumbo loopback MTU).
pub const LOOPBACK_MTU: usize = 65535;
/// Maximum packets queued in the loopback fast-path ring.
pub const LOOPBACK_MAX_QUEUE: usize = 4096;
/// Maximum loopback packets drained per single synchronous drain call to bound latency.
pub const LOOPBACK_DRAIN_BUDGET: usize = 256;

/// Zero-copy Layer-3 packet carried over the loopback fast path (bypasses Ethernet & ARP/NDP).
#[derive(Clone, Debug)]
pub enum LoopbackPacket {
    Ipv4(Vec<u8>),
    Ipv6(Vec<u8>),
}

impl LoopbackPacket {
    #[inline]
    pub fn payload(&self) -> &[u8] {
        match self {
            Self::Ipv4(v) | Self::Ipv6(v) => v.as_slice(),
        }
    }

    #[inline]
    pub fn is_ipv4(&self) -> bool {
        matches!(self, Self::Ipv4(_))
    }

    #[inline]
    pub fn is_ipv6(&self) -> bool {
        matches!(self, Self::Ipv6(_))
    }
}

/// Optional packet drop/fault-injection callback (`true` = drop packet).
pub type LoopbackDropFilter = Box<dyn FnMut(&LoopbackPacket) -> bool + Send>;

/// Lock-light zero-copy loopback queue for `127.0.0.0/8`, `::1`, and local self-delivery.
///
/// Enqueue moves packet ownership (`Vec<u8>`) directly into the ring without framing or copies.
/// Iterative draining prevents unbounded recursion and eliminates socket-lock deadlocks.
pub struct LoopbackQueue {
    queue: IrqSpinLock<VecDeque<LoopbackPacket>>,
    pending: AtomicUsize,
    paused: AtomicBool,
    has_filter: AtomicBool,
    filter: IrqSpinLock<Option<LoopbackDropFilter>>,
    max_queue: usize,
    dropped_count: AtomicUsize,
}

impl LoopbackQueue {
    pub const fn new() -> Self {
        Self::with_capacity(LOOPBACK_MAX_QUEUE)
    }

    pub const fn with_capacity(max_queue: usize) -> Self {
        Self {
            queue: IrqSpinLock::with_rank(VecDeque::new(), LockRank::Socket),
            pending: AtomicUsize::new(0),
            paused: AtomicBool::new(false),
            has_filter: AtomicBool::new(false),
            filter: IrqSpinLock::with_rank(None, LockRank::Socket),
            max_queue,
            dropped_count: AtomicUsize::new(0),
        }
    }

    /// Fast lock-free check whether any loopback packet is queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pending.load(Ordering::Acquire) == 0
    }

    /// Number of queued loopback packets.
    #[inline]
    pub fn len(&self) -> usize {
        self.pending.load(Ordering::Acquire)
    }

    /// Number of packets dropped due to queue full or fault injection.
    #[inline]
    pub fn dropped_count(&self) -> usize {
        self.dropped_count.load(Ordering::Relaxed)
    }

    /// Pause/resume automatic loopback draining (useful for deterministic protocol testing).
    #[inline]
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
    }

    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Lock-free check whether a fault-injection drop filter is currently installed.
    #[inline]
    pub fn has_filter(&self) -> bool {
        self.has_filter.load(Ordering::Acquire)
    }

    /// Return `true` when loopback fast-path direct delivery is permitted (neither paused nor filtered).
    #[inline]
    pub fn fast_path_allowed(&self) -> bool {
        !self.paused.load(Ordering::Acquire) && !self.has_filter.load(Ordering::Acquire)
    }

    /// Install a packet drop filter (`filter(pkt) == true` drops the packet).
    pub fn set_drop_filter(&self, filter: Option<LoopbackDropFilter>) {
        let mut g = self.filter.lock();
        self.has_filter.store(filter.is_some(), Ordering::Release);
        *g = filter;
    }

    /// Enqueue a Layer-3 packet into the loopback ring. Returns `false` if dropped.
    pub fn enqueue(&self, pkt: LoopbackPacket) -> bool {
        if self.has_filter.load(Ordering::Acquire) {
            let mut fg = self.filter.lock();
            if let Some(ref mut f) = *fg {
                if f(&pkt) {
                    self.dropped_count.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            }
        }
        let mut q = self.queue.lock();
        if q.len() >= self.max_queue {
            self.dropped_count.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        q.push_back(pkt);
        self.pending.store(q.len(), Ordering::Release);
        true
    }

    /// Pop the next loopback packet if available.
    #[inline]
    pub fn pop(&self) -> Option<LoopbackPacket> {
        if self.is_empty() {
            return None;
        }
        let mut q = self.queue.lock();
        let pkt = q.pop_front();
        self.pending.store(q.len(), Ordering::Release);
        pkt
    }

    /// Drain up to `budget` loopback packets, invoking `deliver` with no queue lock held.
    /// Returns the number of packets delivered.
    pub fn drain_with<F: FnMut(LoopbackPacket)>(&self, budget: usize, mut deliver: F) -> usize {
        let mut count = 0;
        while count < budget {
            let Some(pkt) = self.pop() else {
                break;
            };
            deliver(pkt);
            count += 1;
        }
        count
    }
}

impl Default for LoopbackQueue {
    fn default() -> Self {
        Self::new()
    }
}

/// Optional [`NetDevice`] implementation representing the `lo` interface for device registries.
pub struct LoopbackDevice {
    frames: IrqSpinLock<VecDeque<Vec<u8>>>,
    mtu: usize,
}

impl LoopbackDevice {
    pub const fn new() -> Self {
        Self {
            frames: IrqSpinLock::with_rank(VecDeque::new(), LockRank::Socket),
            mtu: LOOPBACK_MTU,
        }
    }
}

impl Default for LoopbackDevice {
    fn default() -> Self {
        Self::new()
    }
}

impl NetDevice for LoopbackDevice {
    fn mac(&self) -> [u8; 6] {
        [0; 6]
    }

    fn mtu(&self) -> usize {
        self.mtu
    }

    fn rx_poll(&self, queue: usize, buf: &mut [u8]) -> SysResult<Option<usize>> {
        if queue != 0 {
            return Ok(None);
        }
        let mut q = self.frames.lock();
        let Some(pkt) = q.pop_front() else {
            return Ok(None);
        };
        let n = pkt.len().min(buf.len());
        buf[..n].copy_from_slice(&pkt[..n]);
        Ok(Some(n))
    }

    fn tx_submit(&self, queue: usize, pkt: &[u8]) -> SysResult<()> {
        if queue != 0 {
            return Err(Errno::EINVAL);
        }
        let mut q = self.frames.lock();
        if q.len() >= LOOPBACK_MAX_QUEUE {
            return Err(Errno::ENOBUFS);
        }
        q.push_back(pkt.to_vec());
        Ok(())
    }

    fn link_up(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "lo"
    }
}
