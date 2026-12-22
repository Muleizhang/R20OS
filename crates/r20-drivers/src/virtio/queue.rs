//! VirtIO 1.0+ Split VirtQueue implementation with Multi-Queue (MQ) per-queue
//! cache-line isolation, descriptor ring management, DMA physical addresses,
//! interrupt control, and NAPI-style bounded polling.

use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{fence, Ordering};

use r20_core::addr::{align_up, PhysAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{current_cpu_id, CachePadded, IrqSpinLock, LockRank};

use crate::dma::DmaBuffer;
use crate::virtio::transport::VirtioTransport;

/// Descriptor flag: buffer continues via `next` descriptor index.
pub const VRING_DESC_F_NEXT: u16 = 1 << 0;
/// Descriptor flag: buffer is device-writable (driver-readable); if clear, device-readable.
pub const VRING_DESC_F_WRITE: u16 = 1 << 1;
/// Descriptor flag: buffer contains a list of indirect descriptors.
pub const VRING_DESC_F_INDIRECT: u16 = 1 << 2;

/// Avail ring flag: suppress device-to-driver interrupts (for NAPI polling).
pub const VRING_AVAIL_F_NO_INTERRUPT: u16 = 1 << 0;
/// Used ring flag: suppress driver-to-device notifications.
pub const VRING_USED_F_NO_NOTIFY: u16 = 1 << 0;

/// VirtIO 1.0 split virtqueue descriptor entry (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtqDesc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

const _: () = assert!(size_of::<VirtqDesc>() == 16);

/// VirtIO 1.0 split virtqueue Used ring element (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtqUsedElem {
    pub id: u32,
    pub len: u32,
}

const _: () = assert!(size_of::<VirtqUsedElem>() == 8);

/// Result of a bounded NAPI-style poll pass over a VirtQueue's Used ring.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct NapiPollResult {
    /// Number of completed descriptor chains processed in this budget window.
    pub processed: usize,
    /// `true` if the budget was exhausted and more used entries remain pending.
    pub more_pending: bool,
}

/// Single descriptor buffer segment for [`VirtQueue::submit_chain`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DescBuf {
    pub pa: PhysAddr,
    pub len: u32,
    pub device_writable: bool,
}

impl DescBuf {
    #[inline]
    pub const fn readable(pa: PhysAddr, len: u32) -> Self {
        Self {
            pa,
            len,
            device_writable: false,
        }
    }

    #[inline]
    pub const fn writable(pa: PhysAddr, len: u32) -> Self {
        Self {
            pa,
            len,
            device_writable: true,
        }
    }
}

/// VirtIO 1.0 Split VirtQueue owning its DMA ring memory and O(1) descriptor free stack.
pub struct VirtQueue {
    queue_idx: u16,
    size: u16,
    dma: DmaBuffer,
    avail_offset: usize,
    used_offset: usize,
    free_stack: Vec<u16>,
    avail_idx: u16,
    last_used_idx: u16,
    interrupts_suppressed: bool,
}

impl VirtQueue {
    /// Allocate DMA ring memory for `queue_idx` of size `requested_size` (clamped to
    /// the device's `queue_max_size` and rounded down to a power of two) and register it
    /// with `transport`.
    pub fn new(
        transport: &dyn VirtioTransport,
        queue_idx: u16,
        requested_size: u16,
    ) -> SysResult<Self> {
        let max_sz = transport.queue_max_size(queue_idx);
        if max_sz == 0 {
            return Err(Errno::ENODEV);
        }
        let clamped = requested_size.min(max_sz).max(2);
        // Round down to nearest power of two (`<= max_sz`).
        let size = if clamped.is_power_of_two() {
            clamped
        } else {
            1u16 << (15 - clamped.leading_zeros())
        };
        if size == 0 {
            return Err(Errno::EINVAL);
        }

        let q = size as usize;
        let desc_bytes = q * size_of::<VirtqDesc>();
        let avail_offset = align_up(desc_bytes, 64);
        let avail_bytes = 6 + 2 * q;
        // Separate Used ring onto its own page to avoid driver/device cache-line bouncing.
        let used_offset = align_up(avail_offset + avail_bytes, PAGE_SIZE);
        let used_bytes = 6 + q * size_of::<VirtqUsedElem>();
        let total_bytes = used_offset + used_bytes;

        let dma = DmaBuffer::alloc_zeroed(total_bytes)?;
        let desc_pa = dma.pa_at(0);
        let avail_pa = dma.pa_at(avail_offset);
        let used_pa = dma.pa_at(used_offset);

        transport.setup_queue(queue_idx, size, desc_pa, avail_pa, used_pa)?;

        let mut free_stack = Vec::with_capacity(q);
        for i in (0..size).rev() {
            free_stack.push(i);
        }

        Ok(Self {
            queue_idx,
            size,
            dma,
            avail_offset,
            used_offset,
            free_stack,
            avail_idx: 0,
            last_used_idx: 0,
            interrupts_suppressed: false,
        })
    }

    #[inline]
    pub fn queue_idx(&self) -> u16 {
        self.queue_idx
    }

    #[inline]
    pub fn size(&self) -> u16 {
        self.size
    }

    #[inline]
    pub fn num_free(&self) -> usize {
        self.free_stack.len()
    }

    #[inline]
    pub fn desc_pa(&self) -> PhysAddr {
        self.dma.pa_at(0)
    }

    #[inline]
    pub fn avail_pa(&self) -> PhysAddr {
        self.dma.pa_at(self.avail_offset)
    }

    #[inline]
    pub fn used_pa(&self) -> PhysAddr {
        self.dma.pa_at(self.used_offset)
    }

    #[inline]
    fn desc_ptr(&self, idx: u16) -> *mut VirtqDesc {
        debug_assert!(idx < self.size);
        unsafe { (self.dma.as_mut_ptr() as *mut VirtqDesc).add(idx as usize) }
    }

    #[inline]
    fn avail_flags_ptr(&self) -> *mut u16 {
        unsafe { self.dma.as_mut_ptr().add(self.avail_offset) as *mut u16 }
    }

    #[inline]
    fn avail_idx_ptr(&self) -> *mut u16 {
        unsafe { self.dma.as_mut_ptr().add(self.avail_offset + 2) as *mut u16 }
    }

    #[inline]
    fn avail_ring_ptr(&self, slot: u16) -> *mut u16 {
        unsafe {
            (self.dma.as_mut_ptr().add(self.avail_offset + 4) as *mut u16).add(slot as usize)
        }
    }

    #[inline]
    fn used_flags_ptr(&self) -> *const u16 {
        unsafe { self.dma.as_ptr().add(self.used_offset) as *const u16 }
    }

    #[inline]
    fn used_idx_ptr(&self) -> *const u16 {
        unsafe { self.dma.as_ptr().add(self.used_offset + 2) as *const u16 }
    }

    #[inline]
    fn used_ring_ptr(&self, slot: u16) -> *const VirtqUsedElem {
        unsafe {
            (self.dma.as_ptr().add(self.used_offset + 4) as *const VirtqUsedElem)
                .add(slot as usize)
        }
    }

    /// Suppress device interrupts on this queue (used during NAPI polling loops).
    pub fn disable_interrupts(&mut self) {
        self.interrupts_suppressed = true;
        unsafe {
            core::ptr::write_volatile(self.avail_flags_ptr(), VRING_AVAIL_F_NO_INTERRUPT);
        }
        fence(Ordering::SeqCst);
    }

    /// Re-enable device interrupts on this queue.
    pub fn enable_interrupts(&mut self) {
        self.interrupts_suppressed = false;
        unsafe {
            core::ptr::write_volatile(self.avail_flags_ptr(), 0);
        }
        fence(Ordering::SeqCst);
    }

    /// Return `true` if the device requests notification suppression via `VRING_USED_F_NO_NOTIFY`.
    #[inline]
    pub fn device_suppresses_notify(&self) -> bool {
        let flags = unsafe { core::ptr::read_volatile(self.used_flags_ptr()) };
        (flags & VRING_USED_F_NO_NOTIFY) != 0
    }

    /// Allocate a descriptor chain for `bufs`, publish its head in the Avail ring, and
    /// return the `head` descriptor index. Does NOT kick the doorbell yet; call
    /// `transport.notify_queue(self.queue_idx())` (or [`Self::submit_and_notify`]).
    pub fn submit_chain(&mut self, bufs: &[DescBuf]) -> SysResult<u16> {
        if bufs.is_empty() {
            return Err(Errno::EINVAL);
        }
        if self.free_stack.len() < bufs.len() {
            return Err(Errno::EAGAIN);
        }

        // Allocate descriptor indices upfront (already guaranteed sufficient capacity).
        let mut indices = [0u16; 16];
        let mut heap_indices: Vec<u16> = Vec::new();
        let chain: &[u16] = if bufs.len() <= indices.len() {
            for slot in indices.iter_mut().take(bufs.len()) {
                *slot = self.free_stack.pop().unwrap();
            }
            &indices[..bufs.len()]
        } else {
            heap_indices.reserve(bufs.len());
            for _ in 0..bufs.len() {
                heap_indices.push(self.free_stack.pop().unwrap());
            }
            &heap_indices
        };

        for (i, (&desc_idx, seg)) in chain.iter().zip(bufs.iter()).enumerate() {
            let mut flags = 0u16;
            if seg.device_writable {
                flags |= VRING_DESC_F_WRITE;
            }
            let next = if i + 1 < chain.len() {
                flags |= VRING_DESC_F_NEXT;
                chain[i + 1]
            } else {
                0
            };
            let entry = VirtqDesc {
                addr: seg.pa.as_u64(),
                len: seg.len,
                flags,
                next,
            };
            unsafe {
                core::ptr::write_volatile(self.desc_ptr(desc_idx), entry);
            }
        }

        let head = chain[0];
        let ring_slot = self.avail_idx % self.size;
        unsafe {
            core::ptr::write_volatile(self.avail_ring_ptr(ring_slot), head);
        }
        // Ensure descriptor table & avail ring entry are visible before advancing avail.idx.
        fence(Ordering::Release);
        self.avail_idx = self.avail_idx.wrapping_add(1);
        unsafe {
            core::ptr::write_volatile(self.avail_idx_ptr(), self.avail_idx);
        }
        fence(Ordering::SeqCst);

        Ok(head)
    }

    /// Submit a descriptor chain and ring the transport doorbell.
    pub fn submit_and_notify(
        &mut self,
        transport: &dyn VirtioTransport,
        bufs: &[DescBuf],
    ) -> SysResult<u16> {
        let head = self.submit_chain(bufs)?;
        transport.notify_queue(self.queue_idx);
        Ok(head)
    }

    /// Return `true` if at least one completed entry is waiting in the Used ring.
    #[inline]
    pub fn has_used(&self) -> bool {
        let used_idx = unsafe { core::ptr::read_volatile(self.used_idx_ptr()) };
        used_idx != self.last_used_idx
    }

    /// Raw pointer to the device-written `used.idx` counter (valid for the lifetime of this queue).
    #[inline]
    pub fn used_idx_ptr_raw(&self) -> *const u16 {
        self.used_idx_ptr()
    }

    /// Current driver-consumed `last_used_idx` cursor.
    #[inline]
    pub fn last_used_idx(&self) -> u16 {
        self.last_used_idx
    }

    /// Free all descriptors belonging to the chain starting at `head`.
    fn free_chain(&mut self, head: u16) {
        let mut cur = head;
        for _ in 0..self.size {
            if cur >= self.size {
                break;
            }
            let desc = unsafe { core::ptr::read_volatile(self.desc_ptr(cur)) };
            self.free_stack.push(cur);
            if (desc.flags & VRING_DESC_F_NEXT) != 0 {
                cur = desc.next;
            } else {
                break;
            }
        }
    }

    /// Pop a single completed entry `(head_desc_id, bytes_written)` from the Used ring
    /// and reclaim its descriptor chain back into the free stack.
    ///
    /// Entries with out-of-range descriptor IDs (`elem.id >= self.size`) are discarded
    /// safely so corrupt/malicious devices cannot trigger out-of-bounds driver indexing.
    pub fn pop_used(&mut self) -> Option<(u16, u32)> {
        loop {
            let used_idx = unsafe { core::ptr::read_volatile(self.used_idx_ptr()) };
            if used_idx == self.last_used_idx {
                return None;
            }
            fence(Ordering::Acquire);
            let slot = self.last_used_idx % self.size;
            let elem = unsafe { core::ptr::read_volatile(self.used_ring_ptr(slot)) };
            self.last_used_idx = self.last_used_idx.wrapping_add(1);

            if elem.id >= self.size as u32 {
                // Skip invalid device-reported descriptor index safely.
                continue;
            }
            let head = elem.id as u16;
            self.free_chain(head);
            return Some((head, elem.len));
        }
    }

    /// NAPI-style bounded poll: process at most `budget` completed entries from the Used ring.
    ///
    /// Automatically suppresses queue interrupts while draining and re-enables them once
    /// the ring is empty (or leaves them suppressed if `more_pending` is true).
    pub fn poll_used_napi<F>(
        &mut self,
        transport: &dyn VirtioTransport,
        budget: usize,
        mut handler: F,
    ) -> NapiPollResult
    where
        F: FnMut(u16, u32),
    {
        if budget == 0 {
            return NapiPollResult {
                processed: 0,
                more_pending: self.has_used(),
            };
        }

        // Fast lock-free RAM check: avoid PCI MMIO `ack_interrupt()` VMEXIT when ring is empty.
        if !self.has_used() {
            if self.interrupts_suppressed {
                self.enable_interrupts();
                if !self.has_used() {
                    return NapiPollResult {
                        processed: 0,
                        more_pending: false,
                    };
                }
            } else {
                return NapiPollResult {
                    processed: 0,
                    more_pending: false,
                };
            }
        }

        if !self.interrupts_suppressed {
            self.disable_interrupts();
        }
        let _ = transport.ack_interrupt();

        let mut processed = 0usize;
        while processed < budget {
            match self.pop_used() {
                Some((head, len)) => {
                    handler(head, len);
                    processed += 1;
                }
                None => break,
            }
        }

        let more_pending = self.has_used();
        if !more_pending {
            self.enable_interrupts();
            // Re-check after re-enabling interrupts to close the race window.
            if self.has_used() {
                return NapiPollResult {
                    processed,
                    more_pending: true,
                };
            }
        }

        NapiPollResult {
            processed,
            more_pending,
        }
    }

    /// Pure polled-mode bounded drain for queues whose interrupts stay suppressed
    /// (`disable_interrupts()` called at setup): skips PCI MMIO `ack_interrupt()` VMEXITs
    /// and never re-enables spurious interrupts.
    pub fn poll_used_polled<F>(&mut self, budget: usize, mut handler: F) -> NapiPollResult
    where
        F: FnMut(u16, u32),
    {
        if budget == 0 || !self.has_used() {
            return NapiPollResult {
                processed: 0,
                more_pending: self.has_used(),
            };
        }
        let mut processed = 0usize;
        while processed < budget {
            match self.pop_used() {
                Some((head, len)) => {
                    handler(head, len);
                    processed += 1;
                }
                None => break,
            }
        }
        NapiPollResult {
            processed,
            more_pending: self.has_used(),
        }
    }

    /// Busy-wait until `expected_head` completes in the Used ring (bounded spin guard).
    /// Returns the `len` field written by the device for `expected_head`.
    pub fn wait_for_used(
        &mut self,
        transport: &dyn VirtioTransport,
        expected_head: u16,
    ) -> SysResult<u32> {
        for _ in 0..50_000_000u32 {
            if let Some((id, len)) = self.pop_used() {
                let _ = transport.ack_interrupt();
                if id == expected_head {
                    return Ok(len);
                }
            }
            if let Some(hal) = r20_core::services::KernelServices::hal() {
                hal.poll_tlb_shootdown();
            }
            core::hint::spin_loop();
        }
        Err(Errno::ETIMEDOUT)
    }
}

/// Multi-Queue container giving each hardware queue its own 64-byte cache-line-isolated
/// [`IrqSpinLock`] so concurrent SMP CPUs experience zero lock contention or false sharing.
pub struct MultiQueueSet<Q> {
    queues: Vec<CachePadded<IrqSpinLock<Q>>>,
}

impl<Q> MultiQueueSet<Q> {
    pub fn new(queues: Vec<Q>) -> Self {
        let padded = queues
            .into_iter()
            .map(|q| CachePadded::new(IrqSpinLock::with_rank(q, LockRank::Driver)))
            .collect();
        Self { queues: padded }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.queues.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.queues.is_empty()
    }

    /// Return the queue index assigned to `cpu_id`.
    #[inline]
    pub fn queue_for_cpu(&self, cpu_id: usize) -> usize {
        cpu_id % self.queues.len()
    }

    /// Return the queue index assigned to the currently executing CPU.
    #[inline]
    pub fn current_queue_index(&self) -> usize {
        self.queue_for_cpu(current_cpu_id())
    }

    /// Lock a specific hardware queue (wrapping modulo `len()`).
    #[inline]
    pub fn lock_queue(&self, idx: usize) -> r20_core::sync::IrqSpinLockGuard<'_, Q> {
        self.queues[idx % self.queues.len()].lock()
    }

    /// Lock the hardware queue corresponding to the current CPU ID.
    #[inline]
    pub fn lock_current_cpu(&self) -> (usize, r20_core::sync::IrqSpinLockGuard<'_, Q>) {
        let idx = self.current_queue_index();
        (idx, self.queues[idx].lock())
    }
}
