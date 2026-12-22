//! VirtIO-Net 1.0 driver with `VIRTIO_NET_F_MQ`, `VIRTIO_NET_F_MAC`, `VIRTIO_NET_F_CSUM`,
//! multi RX/TX queue pairs, and control-queue MQ activation (`VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET`),
//! implementing `r20_core::dev_iface::NetDevice`.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};

use r20_core::addr::{PhysAddr, PAGE_SIZE};
use r20_core::dev_iface::NetDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::dma::{alloc_backing_pages, BackingPage, DmaBuffer};
use crate::virtio::queue::{DescBuf, MultiQueueSet, NapiPollResult, VirtQueue};
use crate::virtio::transport::{VirtioTransport, VIRTIO_DEV_NET};

/// VirtIO-Net feature bits (VirtIO 1.0 §5.1.3).
pub const VIRTIO_NET_F_CSUM: u64 = 1 << 0;
pub const VIRTIO_NET_F_GUEST_CSUM: u64 = 1 << 1;
pub const VIRTIO_NET_F_MTU: u64 = 1 << 3;
pub const VIRTIO_NET_F_MAC: u64 = 1 << 5;
pub const VIRTIO_NET_F_STATUS: u64 = 1 << 16;
pub const VIRTIO_NET_F_CTRL_VQ: u64 = 1 << 17;
pub const VIRTIO_NET_F_CTRL_RX: u64 = 1 << 18;
pub const VIRTIO_NET_F_MQ: u64 = 1 << 22;

/// VirtIO-Net status config bits.
pub const VIRTIO_NET_S_LINK_UP: u16 = 1;

/// VirtIO-Net header flags.
pub const VIRTIO_NET_HDR_F_NEEDS_CSUM: u8 = 1;
pub const VIRTIO_NET_HDR_F_DATA_VALID: u8 = 2;
pub const VIRTIO_NET_HDR_GSO_NONE: u8 = 0;

/// VirtIO-Net control queue command classes & status codes (VirtIO 1.0 §5.1.6.5).
pub const VIRTIO_NET_CTRL_MQ: u8 = 4;
pub const VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET: u8 = 0;
pub const VIRTIO_NET_OK: u8 = 0;
pub const VIRTIO_NET_ERR: u8 = 1;

/// Config space offsets.
const CFG_MAC: usize = 0x00;
const CFG_STATUS: usize = 0x06;
const CFG_MAX_VQ_PAIRS: usize = 0x08;
const CFG_MTU: usize = 0x0A;

const MAX_NET_QUEUE_PAIRS: usize = 8;
const DEFAULT_RING_SIZE: u16 = 256;
const RX_NAPI_BATCH: usize = 64;
const SLOT_STRIDE: usize = 2048;
const SLOTS_PER_PAGE: usize = PAGE_SIZE / SLOT_STRIDE;
const NET_HDR_SIZE: usize = size_of::<VirtioNetHdr>();
const MAX_FRAME_LEN: usize = SLOT_STRIDE - NET_HDR_SIZE;

const _: () = assert!(SLOTS_PER_PAGE >= 1 && PAGE_SIZE % SLOT_STRIDE == 0);

/// Page-backed 2048-byte packet slot pool (2 slots per 4 KiB `BackingPage`, avoiding large
/// contiguous buddy allocations while guaranteeing every packet buffer is physically contiguous).
struct PacketSlotPool {
    pages: Vec<BackingPage>,
    num_slots: usize,
}

impl PacketSlotPool {
    fn alloc(num_slots: usize) -> SysResult<Self> {
        let num_pages = (num_slots + SLOTS_PER_PAGE - 1) / SLOTS_PER_PAGE;
        let pages = alloc_backing_pages(num_pages)?;
        Ok(Self { pages, num_slots })
    }

    #[inline]
    fn slot_pa(&self, slot: usize) -> PhysAddr {
        debug_assert!(slot < self.num_slots);
        let page = &self.pages[slot / SLOTS_PER_PAGE];
        let off = (slot % SLOTS_PER_PAGE) * SLOT_STRIDE;
        page.pa().offset(off as u64)
    }

    #[inline]
    fn slot_ptr(&self, slot: usize) -> *const u8 {
        debug_assert!(slot < self.num_slots);
        let page = &self.pages[slot / SLOTS_PER_PAGE];
        let off = (slot % SLOTS_PER_PAGE) * SLOT_STRIDE;
        // SAFETY: `off + SLOT_STRIDE <= PAGE_SIZE`.
        unsafe { page.as_ptr().add(off) }
    }

    #[inline]
    fn slot_mut_ptr(&self, slot: usize) -> *mut u8 {
        debug_assert!(slot < self.num_slots);
        let page = &self.pages[slot / SLOTS_PER_PAGE];
        let off = (slot % SLOTS_PER_PAGE) * SLOT_STRIDE;
        // SAFETY: `off + SLOT_STRIDE <= PAGE_SIZE`.
        unsafe { page.as_mut_ptr().add(off) }
    }
}

/// VirtIO 1.0 network packet header (always 12 bytes in modern VirtIO 1.0).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioNetHdr {
    pub flags: u8,
    pub gso_type: u8,
    pub hdr_len: u16,
    pub gso_size: u16,
    pub csum_start: u16,
    pub csum_offset: u16,
    pub num_buffers: u16,
}

const _: () = assert!(size_of::<VirtioNetHdr>() == 12);

/// VirtIO-Net control virtqueue command header (2 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioNetCtrlHdr {
    pub class: u8,
    pub cmd: u8,
}

const _: () = assert!(size_of::<VirtioNetCtrlHdr>() == 2);

struct RxUsedWatch {
    used_idx_ptr: *const u16,
    last_used: Arc<AtomicU16>,
    staged_len: Arc<AtomicUsize>,
}

// SAFETY: `used_idx_ptr` points into the queue's pinned DMA buffer for the lifetime of `VirtioNet`;
// only volatile reads are performed against `used_idx_ptr`.
unsafe impl Send for RxUsedWatch {}
unsafe impl Sync for RxUsedWatch {}

impl RxUsedWatch {
    #[inline]
    fn has_ready(&self) -> bool {
        if self.staged_len.load(Ordering::Relaxed) != 0 {
            return true;
        }
        let used_idx = unsafe { core::ptr::read_volatile(self.used_idx_ptr) };
        used_idx != self.last_used.load(Ordering::Relaxed)
    }
}

struct NetRxQueue {
    vq: VirtQueue,
    pool: PacketSlotPool,
    num_slots: usize,
    head_to_slot: Vec<u16>,
    staged: VecDeque<Vec<u8>>,
    repost_scratch: Vec<usize>,
    last_used_shadow: Arc<AtomicU16>,
    staged_len_shadow: Arc<AtomicUsize>,
}

impl NetRxQueue {
    fn new(transport: &dyn VirtioTransport, queue_idx: u16) -> SysResult<(Self, RxUsedWatch)> {
        let mut vq = VirtQueue::new(transport, queue_idx, DEFAULT_RING_SIZE)?;
        // RX queues are drained by pure polled NAPI without IRQ handlers: suppress
        // device interrupts once to avoid spurious PCI IRQ injections and MMIO acks.
        vq.disable_interrupts();
        let qsize = vq.size() as usize;
        let num_slots = qsize.min(DEFAULT_RING_SIZE as usize);
        let pool = PacketSlotPool::alloc(num_slots)?;
        let last_used_shadow = Arc::new(AtomicU16::new(vq.last_used_idx()));
        let staged_len_shadow = Arc::new(AtomicUsize::new(0));
        let watch = RxUsedWatch {
            used_idx_ptr: vq.used_idx_ptr_raw(),
            last_used: Arc::clone(&last_used_shadow),
            staged_len: Arc::clone(&staged_len_shadow),
        };
        let mut q = Self {
            vq,
            pool,
            num_slots,
            head_to_slot: vec![0u16; qsize],
            staged: VecDeque::with_capacity(RX_NAPI_BATCH),
            repost_scratch: Vec::with_capacity(RX_NAPI_BATCH),
            last_used_shadow,
            staged_len_shadow,
        };
        q.populate_all()?;
        Ok((q, watch))
    }

    #[inline]
    fn sync_watch(&self) {
        self.last_used_shadow
            .store(self.vq.last_used_idx(), Ordering::Release);
        self.staged_len_shadow
            .store(self.staged.len(), Ordering::Release);
    }

    fn populate_all(&mut self) -> SysResult<()> {
        for slot in 0..self.num_slots {
            self.post_slot(slot)?;
        }
        Ok(())
    }

    fn post_slot(&mut self, slot: usize) -> SysResult<()> {
        let pa = self.pool.slot_pa(slot);
        let head = self
            .vq
            .submit_chain(&[DescBuf::writable(pa, SLOT_STRIDE as u32)])?;
        self.head_to_slot[head as usize] = slot as u16;
        Ok(())
    }

    /// Drain up to `budget` completed RX frames from hardware into `self.staged` using
    /// `VirtQueue::poll_used_napi` (single `ack_interrupt()`, batch descriptor refill, single
    /// `notify_queue()` kick after the batch).
    fn refill_staged_batch(&mut self, transport: &dyn VirtioTransport, budget: usize) -> NapiPollResult {
        if !self.vq.has_used() {
            return NapiPollResult {
                processed: 0,
                more_pending: false,
            };
        }
        self.repost_scratch.clear();
        let pool = &self.pool;
        let head_to_slot = &self.head_to_slot;
        let staged = &mut self.staged;
        let repost = &mut self.repost_scratch;

        let res = self.vq.poll_used_polled(budget, |head, total_len| {
            let slot = head_to_slot[head as usize] as usize;
            let total = (total_len as usize).min(SLOT_STRIDE);
            if total > NET_HDR_SIZE {
                let payload_len = total - NET_HDR_SIZE;
                r20_core::perf::inc(&r20_core::perf::PERF.net_rx_pkts);
                r20_core::perf::add(&r20_core::perf::PERF.net_rx_bytes, payload_len as u64);
                // SAFETY: slot is owned by the driver until reposted right after this batch.
                let payload = unsafe {
                    core::slice::from_raw_parts(pool.slot_ptr(slot).add(NET_HDR_SIZE), payload_len)
                };
                staged.push_back(payload.to_vec());
            }
            repost.push(slot);
        });

        if !self.repost_scratch.is_empty() {
            let count = self.repost_scratch.len();
            for i in 0..count {
                let slot = self.repost_scratch[i];
                let _ = self.post_slot(slot);
            }
            self.repost_scratch.clear();
            transport.notify_queue(self.vq.queue_idx());
        }
        self.sync_watch();
        res
    }

    fn poll_one(&mut self, transport: &dyn VirtioTransport, buf: &mut [u8]) -> SysResult<Option<usize>> {
        if self.staged.is_empty() {
            let _ = self.refill_staged_batch(transport, RX_NAPI_BATCH);
        }
        let Some(frame) = self.staged.pop_front() else {
            self.sync_watch();
            return Ok(None);
        };
        self.sync_watch();
        if frame.len() > buf.len() {
            return Err(Errno::EMSGSIZE);
        }
        buf[..frame.len()].copy_from_slice(&frame);
        Ok(Some(frame.len()))
    }

    fn poll_napi<F>(
        &mut self,
        transport: &dyn VirtioTransport,
        budget: usize,
        mut on_frame: F,
    ) -> NapiPollResult
    where
        F: FnMut(&[u8]),
    {
        self.poll_polled_ex(transport, budget, |frame, _| on_frame(frame))
    }

    fn poll_polled_ex<F>(
        &mut self,
        transport: &dyn VirtioTransport,
        budget: usize,
        mut on_frame: F,
    ) -> NapiPollResult
    where
        F: FnMut(&[u8], bool),
    {
        if budget == 0 {
            return NapiPollResult {
                processed: 0,
                more_pending: !self.staged.is_empty() || self.vq.has_used(),
            };
        }

        let mut processed = 0usize;
        while processed < budget {
            let Some(frame) = self.staged.pop_front() else {
                break;
            };
            on_frame(&frame, false);
            processed += 1;
        }

        let remaining = budget - processed;
        if remaining == 0 {
            return NapiPollResult {
                processed,
                more_pending: !self.staged.is_empty() || self.vq.has_used(),
            };
        }

        self.repost_scratch.clear();
        let pool = &self.pool;
        let head_to_slot = &self.head_to_slot;
        let repost = &mut self.repost_scratch;
        let res = self.vq.poll_used_polled(remaining, |head, total_len| {
            let slot = head_to_slot[head as usize] as usize;
            let total = (total_len as usize).min(SLOT_STRIDE);
            if total > NET_HDR_SIZE {
                let payload_len = total - NET_HDR_SIZE;
                r20_core::perf::inc(&r20_core::perf::PERF.net_rx_pkts);
                r20_core::perf::add(&r20_core::perf::PERF.net_rx_bytes, payload_len as u64);
                // SAFETY: slot is owned by driver until reposted after this callback; byte 0
                // is `VirtioNetHdr::flags`.
                let base = pool.slot_ptr(slot);
                let hdr_flags = unsafe { core::ptr::read(base) };
                let csum_valid = (hdr_flags
                    & (VIRTIO_NET_HDR_F_DATA_VALID | VIRTIO_NET_HDR_F_NEEDS_CSUM))
                    != 0;
                let payload =
                    unsafe { core::slice::from_raw_parts(base.add(NET_HDR_SIZE), payload_len) };
                on_frame(payload, csum_valid);
            }
            repost.push(slot);
        });

        if !self.repost_scratch.is_empty() {
            let count = self.repost_scratch.len();
            for i in 0..count {
                let slot = self.repost_scratch[i];
                let _ = self.post_slot(slot);
            }
            self.repost_scratch.clear();
            transport.notify_queue(self.vq.queue_idx());
        }
        self.sync_watch();

        NapiPollResult {
            processed: processed + res.processed,
            more_pending: res.more_pending || !self.staged.is_empty(),
        }
    }
}

struct NetTxQueue {
    vq: VirtQueue,
    pool: PacketSlotPool,
    num_slots: usize,
    free_slots: Vec<usize>,
    head_to_slot: Vec<u16>,
}

impl NetTxQueue {
    fn new(transport: &dyn VirtioTransport, queue_idx: u16) -> SysResult<Self> {
        let mut vq = VirtQueue::new(transport, queue_idx, DEFAULT_RING_SIZE)?;
        // TX completions are reclaimed lazily in `submit()` without IRQ overhead.
        vq.disable_interrupts();
        let qsize = vq.size() as usize;
        let num_slots = qsize.min(DEFAULT_RING_SIZE as usize);
        let pool = PacketSlotPool::alloc(num_slots)?;
        let mut free_slots = Vec::with_capacity(num_slots);
        for s in (0..num_slots).rev() {
            free_slots.push(s);
        }
        Ok(Self {
            vq,
            pool,
            num_slots,
            free_slots,
            head_to_slot: vec![0u16; qsize],
        })
    }

    fn reclaim_completed(&mut self) -> usize {
        let mut reclaimed = 0usize;
        while let Some((head, _)) = self.vq.pop_used() {
            let slot = self.head_to_slot[head as usize] as usize;
            self.free_slots.push(slot);
            reclaimed += 1;
        }
        reclaimed
    }

    fn submit(
        &mut self,
        transport: &dyn VirtioTransport,
        hdr: VirtioNetHdr,
        pkt: &[u8],
    ) -> SysResult<()> {
        if pkt.is_empty() || pkt.len() > MAX_FRAME_LEN {
            return Err(Errno::EMSGSIZE);
        }
        self.reclaim_completed();

        let slot = match self.free_slots.pop() {
            Some(s) => s,
            None => {
                // Spin briefly once to allow synchronous/fast mock or hypervisor completion.
                let t0 = r20_core::perf::ticks_if_enabled();
                for _ in 0..1024 {
                    if self.reclaim_completed() > 0 {
                        break;
                    }
                    core::hint::spin_loop();
                }
                r20_core::perf::add_ticks(&r20_core::perf::PERF.net_tx_wait_ticks, t0);
                self.free_slots.pop().ok_or(Errno::EAGAIN)?
            }
        };

        let total = NET_HDR_SIZE + pkt.len();
        let dst_ptr = self.pool.slot_mut_ptr(slot);
        unsafe {
            core::ptr::write_volatile(dst_ptr as *mut VirtioNetHdr, hdr);
            core::ptr::copy_nonoverlapping(pkt.as_ptr(), dst_ptr.add(NET_HDR_SIZE), pkt.len());
        }

        let pa = self.pool.slot_pa(slot);
        match self
            .vq
            .submit_and_notify(transport, &[DescBuf::readable(pa, total as u32)])
        {
            Ok(head) => {
                self.head_to_slot[head as usize] = slot as u16;
                r20_core::perf::inc(&r20_core::perf::PERF.net_tx_pkts);
                r20_core::perf::add(&r20_core::perf::PERF.net_tx_bytes, pkt.len() as u64);
                Ok(())
            }
            Err(e) => {
                self.free_slots.push(slot);
                Err(e)
            }
        }
    }
}

struct NetCtrlQueue {
    vq: VirtQueue,
    dma: DmaBuffer,
}

impl NetCtrlQueue {
    fn new(transport: &dyn VirtioTransport, queue_idx: u16) -> SysResult<Self> {
        let vq = VirtQueue::new(transport, queue_idx, 16)?;
        let dma = DmaBuffer::alloc_zeroed(4096)?;
        Ok(Self { vq, dma })
    }

    /// Execute a VirtIO-Net control virtqueue command (`hdr`, optional `data`, 1-byte `ack`).
    fn exec(&mut self, transport: &dyn VirtioTransport, class: u8, cmd: u8, data: &[u8]) -> SysResult<()> {
        const HDR_OFF: usize = 0;
        const DATA_OFF: usize = 64;
        const ACK_OFF: usize = 2048;

        if DATA_OFF + data.len() > ACK_OFF {
            return Err(Errno::EINVAL);
        }

        let hdr = VirtioNetCtrlHdr { class, cmd };
        unsafe {
            core::ptr::write_volatile(
                self.dma.as_mut_ptr().add(HDR_OFF) as *mut VirtioNetCtrlHdr,
                hdr,
            );
            core::ptr::write_volatile(self.dma.as_mut_ptr().add(ACK_OFF), VIRTIO_NET_ERR);
        }
        if !data.is_empty() {
            self.dma.as_mut_slice()[DATA_OFF..DATA_OFF + data.len()].copy_from_slice(data);
        }

        let head = if data.is_empty() {
            self.vq.submit_and_notify(
                transport,
                &[
                    DescBuf::readable(self.dma.pa_at(HDR_OFF), size_of::<VirtioNetCtrlHdr>() as u32),
                    DescBuf::writable(self.dma.pa_at(ACK_OFF), 1),
                ],
            )?
        } else {
            self.vq.submit_and_notify(
                transport,
                &[
                    DescBuf::readable(self.dma.pa_at(HDR_OFF), size_of::<VirtioNetCtrlHdr>() as u32),
                    DescBuf::readable(self.dma.pa_at(DATA_OFF), data.len() as u32),
                    DescBuf::writable(self.dma.pa_at(ACK_OFF), 1),
                ],
            )?
        };

        let _ = self.vq.wait_for_used(transport, head)?;
        let ack = unsafe { core::ptr::read_volatile(self.dma.as_ptr().add(ACK_OFF)) };
        if ack == VIRTIO_NET_OK {
            Ok(())
        } else {
            Err(Errno::EIO)
        }
    }
}

/// VirtIO 1.0 Multi-Queue network interface driver.
pub struct VirtioNet {
    name: String,
    transport: Arc<dyn VirtioTransport>,
    mac: [u8; 6],
    mtu: usize,
    features: u64,
    rx_queues: MultiQueueSet<NetRxQueue>,
    rx_watches: Vec<RxUsedWatch>,
    tx_queues: MultiQueueSet<NetTxQueue>,
    ctrl_queue: Option<IrqSpinLock<NetCtrlQueue>>,
    mq_enabled: bool,
    link_up_cached: AtomicBool,
}

impl VirtioNet {
    /// Initialize a VirtIO-Net device over `transport`, negotiating `MAC`, `STATUS`,
    /// `MTU`, `CSUM`, `CTRL_VQ`, and `MQ`, setting up RX/TX queue pairs, and enabling
    /// multi-queue steering via the control queue when `VIRTIO_NET_F_MQ` is active.
    pub fn new(name: impl Into<String>, transport: Arc<dyn VirtioTransport>) -> SysResult<Self> {
        if transport.device_id() != VIRTIO_DEV_NET {
            return Err(Errno::ENODEV);
        }

        // Note: intentionally do NOT negotiate `VIRTIO_NET_F_GUEST_CSUM` so QEMU SLIRP / TAP
        // always delivers complete, valid L3/L4 checksums on RX frames (while still enabling
        // optional `VIRTIO_NET_F_CSUM` TX checksum offload).
        let desired = VIRTIO_NET_F_CSUM
            | VIRTIO_NET_F_MTU
            | VIRTIO_NET_F_MAC
            | VIRTIO_NET_F_STATUS
            | VIRTIO_NET_F_CTRL_VQ
            | VIRTIO_NET_F_MQ;
        let features = transport.negotiate_features(desired)?;

        let mut mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        if (features & VIRTIO_NET_F_MAC) != 0 {
            transport.read_config_bytes(CFG_MAC, &mut mac);
        }

        let mtu = if (features & VIRTIO_NET_F_MTU) != 0 {
            let m = transport.read_config_u16(CFG_MTU) as usize;
            if (68..=MAX_FRAME_LEN).contains(&m) {
                m
            } else {
                1500
            }
        } else {
            1500
        };

        let has_mq = (features & VIRTIO_NET_F_MQ) != 0 && (features & VIRTIO_NET_F_CTRL_VQ) != 0;
        let max_pairs = if has_mq {
            (transport.read_config_u16(CFG_MAX_VQ_PAIRS) as usize).max(1)
        } else {
            1
        };
        let target_pairs = max_pairs.min(MAX_NET_QUEUE_PAIRS);

        let mut rx_vec = Vec::with_capacity(target_pairs);
        let mut rx_watches = Vec::with_capacity(target_pairs);
        let mut tx_vec = Vec::with_capacity(target_pairs);
        for pair in 0..target_pairs {
            let rx_idx = (pair * 2) as u16;
            let tx_idx = (pair * 2 + 1) as u16;
            match (
                NetRxQueue::new(transport.as_ref(), rx_idx),
                NetTxQueue::new(transport.as_ref(), tx_idx),
            ) {
                (Ok((rx, watch)), Ok(tx)) => {
                    rx_vec.push(rx);
                    rx_watches.push(watch);
                    tx_vec.push(tx);
                }
                (Err(e), _) | (_, Err(e)) if pair == 0 => {
                    transport.fail();
                    return Err(e);
                }
                _ => break,
            }
        }
        if rx_vec.is_empty() {
            transport.fail();
            return Err(Errno::ENODEV);
        }

        // VirtIO 1.0 §5.1.2: controlq index is `2 * max_virtqueue_pairs` when MQ is
        // negotiated, or `2` otherwise.
        let ctrl_queue = if (features & VIRTIO_NET_F_CTRL_VQ) != 0 {
            let ctrl_idx = if has_mq { (2 * max_pairs) as u16 } else { 2 };
            NetCtrlQueue::new(transport.as_ref(), ctrl_idx)
                .ok()
                .map(|cq| IrqSpinLock::with_rank(cq, LockRank::Driver))
        } else {
            None
        };

        transport.driver_ok();

        // Enable multi-queue receive steering over controlq when `rx_vec.len() > 1`.
        // Per VirtIO 1.0 §5.1.6.5.5, the device starts with 1 active queue pair until
        // `VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET` succeeds; if it fails (or no controlq),
        // safely downgrade to 1 pair so TX never submits to inactive hardware queues.
        let mut mq_enabled = false;
        if has_mq && rx_vec.len() > 1 {
            let requested_pairs = rx_vec.len() as u16;
            let activated = if let Some(ref cq_lock) = ctrl_queue {
                let mut cq = cq_lock.lock();
                cq.exec(
                    transport.as_ref(),
                    VIRTIO_NET_CTRL_MQ,
                    VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET,
                    &requested_pairs.to_le_bytes(),
                )
                .is_ok()
            } else {
                false
            };

            if activated {
                mq_enabled = true;
            } else {
                rx_vec.truncate(1);
                rx_watches.truncate(1);
                tx_vec.truncate(1);
            }
        }

        let active_pairs = rx_vec.len();
        // Notify all active RX queues AFTER `MQ_VQ_PAIRS_SET` so QEMU begins servicing
        // pre-posted RX descriptors on every activated queue pair.
        for pair in 0..active_pairs {
            transport.notify_queue((pair * 2) as u16);
        }

        let link_up_initial = if (features & VIRTIO_NET_F_STATUS) != 0 {
            (transport.read_config_u16(CFG_STATUS) & VIRTIO_NET_S_LINK_UP) != 0
        } else {
            true
        };

        Ok(Self {
            name: name.into(),
            transport,
            mac,
            mtu,
            features,
            rx_queues: MultiQueueSet::new(rx_vec),
            rx_watches,
            tx_queues: MultiQueueSet::new(tx_vec),
            ctrl_queue,
            mq_enabled,
            link_up_cached: AtomicBool::new(link_up_initial),
        })
    }

    #[inline]
    pub fn features(&self) -> u64 {
        self.features
    }

    #[inline]
    pub fn supports_tx_csum(&self) -> bool {
        (self.features & VIRTIO_NET_F_CSUM) != 0
    }

    #[inline]
    pub fn is_mq_enabled(&self) -> bool {
        self.mq_enabled
    }

    /// Submit a packet with optional hardware checksum offload (`VIRTIO_NET_F_CSUM`).
    pub fn tx_submit_csum(
        &self,
        queue: usize,
        pkt: &[u8],
        csum_start: u16,
        csum_offset: u16,
    ) -> SysResult<()> {
        let mut hdr = VirtioNetHdr::default();
        if self.supports_tx_csum() && csum_start > 0 {
            hdr.flags = VIRTIO_NET_HDR_F_NEEDS_CSUM;
            hdr.csum_start = csum_start;
            hdr.csum_offset = csum_offset;
        }
        let mut tx = self.tx_queues.lock_queue(queue);
        tx.submit(self.transport.as_ref(), hdr, pkt)
    }

    /// NAPI-style bounded poll of receive queue `queue` processing at most `budget` frames.
    pub fn rx_poll_napi<F>(&self, queue: usize, budget: usize, on_frame: F) -> NapiPollResult
    where
        F: FnMut(&[u8]),
    {
        let mut rx = self.rx_queues.lock_queue(queue);
        rx.poll_napi(self.transport.as_ref(), budget, on_frame)
    }

    /// Poll strictly a single hardware RX queue `queue` without falling through to other queues.
    pub fn rx_poll_queue(&self, queue: usize, buf: &mut [u8]) -> SysResult<Option<usize>> {
        let mut rx = self.rx_queues.lock_queue(queue);
        rx.poll_one(self.transport.as_ref(), buf)
    }

    /// Reclaim completed TX descriptors on queue `queue`.
    pub fn tx_reclaim(&self, queue: usize) -> usize {
        self.tx_queues.lock_queue(queue).reclaim_completed()
    }

    /// Active RX slot capacity on queue `queue` (up to `DEFAULT_RING_SIZE` = 256).
    pub fn rx_ring_slots(&self, queue: usize) -> usize {
        self.rx_queues.lock_queue(queue).num_slots
    }

    /// Active TX slot capacity on queue `queue` (up to `DEFAULT_RING_SIZE` = 256).
    pub fn tx_ring_slots(&self, queue: usize) -> usize {
        self.tx_queues.lock_queue(queue).num_slots
    }

    /// Dynamically adjust active VirtIO-Net MQ pair count via control virtqueue.
    pub fn set_mq_pairs(&self, pairs: u16) -> SysResult<()> {
        if pairs == 0 || (pairs as usize) > self.rx_queues.len() {
            return Err(Errno::EINVAL);
        }
        let Some(ref cq_lock) = self.ctrl_queue else {
            return Err(Errno::EOPNOTSUPP);
        };
        let mut cq = cq_lock.lock();
        cq.exec(
            self.transport.as_ref(),
            VIRTIO_NET_CTRL_MQ,
            VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET,
            &pairs.to_le_bytes(),
        )
    }
}

impl NetDevice for VirtioNet {
    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn mtu(&self) -> usize {
        self.mtu
    }

    fn num_queues(&self) -> usize {
        self.rx_queues.len()
    }

    #[inline]
    fn has_rx_ready(&self) -> bool {
        self.rx_watches.iter().any(RxUsedWatch::has_ready)
    }

    fn rx_poll(&self, queue: usize, buf: &mut [u8]) -> SysResult<Option<usize>> {
        let n = self.rx_queues.len();
        let start = queue % n;
        // Poll requested queue first to preserve per-queue affinity, then check any
        // remaining active RX queues so steered packets are never stranded.
        for offset in 0..n {
            let idx = (start + offset) % n;
            let mut rx = self.rx_queues.lock_queue(idx);
            if let Some(len) = rx.poll_one(self.transport.as_ref(), buf)? {
                return Ok(Some(len));
            }
        }
        Ok(None)
    }

    fn rx_poll_batch(&self, queue: usize, budget: usize, on_frame: &mut dyn FnMut(&[u8])) -> usize {
        let n = self.rx_queues.len();
        let idx = queue % n;
        let mut rx = self.rx_queues.lock_queue(idx);
        rx.poll_napi(self.transport.as_ref(), budget, on_frame)
            .processed
    }

    fn rx_poll_batch_ex(
        &self,
        queue: usize,
        budget: usize,
        on_frame: &mut dyn FnMut(&[u8], bool),
    ) -> usize {
        let n = self.rx_queues.len();
        let idx = queue % n;
        let mut rx = self.rx_queues.lock_queue(idx);
        rx.poll_polled_ex(self.transport.as_ref(), budget, on_frame)
            .processed
    }

    fn tx_submit(&self, queue: usize, pkt: &[u8]) -> SysResult<()> {
        let mut tx = self.tx_queues.lock_queue(queue);
        tx.submit(self.transport.as_ref(), VirtioNetHdr::default(), pkt)
    }

    #[inline]
    fn link_up(&self) -> bool {
        self.link_up_cached.load(Ordering::Relaxed)
    }

    fn name(&self) -> &str {
        &self.name
    }
}
