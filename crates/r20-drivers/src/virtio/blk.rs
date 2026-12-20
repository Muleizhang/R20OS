//! VirtIO-Blk 1.0 driver with `VIRTIO_BLK_F_MQ` Multi-Queue per-CPU dispatch,
//! implementing `r20_core::dev_iface::BlockDevice`.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{AtomicU64, Ordering};

use r20_core::addr::PAGE_SIZE;
use r20_core::dev_iface::BlockDevice;
use r20_core::errno::{Errno, SysResult};

use crate::dma::DmaBuffer;
use crate::virtio::queue::{DescBuf, MultiQueueSet, VirtQueue};
use crate::virtio::transport::{VirtioTransport, VIRTIO_DEV_BLK};

/// VirtIO-Blk feature bits (VirtIO 1.0 §5.2.3).
pub const VIRTIO_BLK_F_SIZE_MAX: u64 = 1 << 1;
pub const VIRTIO_BLK_F_SEG_MAX: u64 = 1 << 2;
pub const VIRTIO_BLK_F_GEOMETRY: u64 = 1 << 4;
pub const VIRTIO_BLK_F_RO: u64 = 1 << 5;
pub const VIRTIO_BLK_F_BLK_SIZE: u64 = 1 << 6;
pub const VIRTIO_BLK_F_FLUSH: u64 = 1 << 9;
pub const VIRTIO_BLK_F_MQ: u64 = 1 << 12;

/// VirtIO-Blk request types.
pub const VIRTIO_BLK_T_IN: u32 = 0;
pub const VIRTIO_BLK_T_OUT: u32 = 1;
pub const VIRTIO_BLK_T_FLUSH: u32 = 4;

/// VirtIO-Blk completion status codes.
pub const VIRTIO_BLK_S_OK: u8 = 0;
pub const VIRTIO_BLK_S_IOERR: u8 = 1;
pub const VIRTIO_BLK_S_UNSUPP: u8 = 2;

/// VirtIO-Blk config register offsets.
const CFG_CAPACITY: usize = 0x00;
const CFG_BLK_SIZE: usize = 0x14;
const CFG_NUM_QUEUES: usize = 0x22;

const MAX_BLK_QUEUES: usize = 16;
const DEFAULT_QUEUE_SIZE: u16 = 64;
/// Per-queue DMA layout: dedicated 1-page header/status buffer (`HDR_OFFSET=0`, `STATUS_OFFSET=64`)
/// plus a separate power-of-two contiguous data bounce buffer (up to 256 KiB = 64 pages so large
/// sequential reads/writes complete in a single VirtIO VMEXIT instead of 64 x 4 KiB round-trips).
const HDR_OFFSET: usize = 0;
const STATUS_OFFSET: usize = 64;
const PREFERRED_DATA_CHUNK_BYTES: usize = 64 * PAGE_SIZE; // 256 KiB (order 6)
const FALLBACK_DATA_CHUNK_BYTES: usize = 8 * PAGE_SIZE; // 32 KiB (order 3)

/// VirtIO-Blk request header (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VirtioBlkReqHeader {
    pub req_type: u32,
    pub reserved: u32,
    pub sector: u64,
}

const _: () = assert!(size_of::<VirtioBlkReqHeader>() == 16);

struct BlkHwQueue {
    vq: VirtQueue,
    hdr_dma: DmaBuffer,
    data_dma: DmaBuffer,
    data_chunk_bytes: usize,
}

impl BlkHwQueue {
    fn new(transport: &dyn VirtioTransport, queue_idx: u16) -> SysResult<Self> {
        let vq = VirtQueue::new(transport, queue_idx, DEFAULT_QUEUE_SIZE)?;
        let hdr_dma = DmaBuffer::alloc_zeroed(PAGE_SIZE)?;
        let (data_dma, data_chunk_bytes) =
            if let Ok(buf) = DmaBuffer::alloc_zeroed(PREFERRED_DATA_CHUNK_BYTES) {
                (buf, PREFERRED_DATA_CHUNK_BYTES)
            } else {
                (
                    DmaBuffer::alloc_zeroed(FALLBACK_DATA_CHUNK_BYTES)?,
                    FALLBACK_DATA_CHUNK_BYTES,
                )
            };
        Ok(Self {
            vq,
            hdr_dma,
            data_dma,
            data_chunk_bytes,
        })
    }

    fn execute_read(
        &mut self,
        transport: &dyn VirtioTransport,
        sector: u64,
        data: &mut [u8],
    ) -> SysResult<()> {
        let t0 = r20_core::perf::ticks_now();
        debug_assert!(data.len() <= self.data_chunk_bytes);
        let hdr = VirtioBlkReqHeader {
            req_type: VIRTIO_BLK_T_IN,
            reserved: 0,
            sector,
        };
        unsafe {
            core::ptr::write_volatile(
                self.hdr_dma.as_mut_ptr().add(HDR_OFFSET) as *mut VirtioBlkReqHeader,
                hdr,
            );
            core::ptr::write_volatile(self.hdr_dma.as_mut_ptr().add(STATUS_OFFSET), 0xFF);
        }

        let chain = [
            DescBuf::readable(
                self.hdr_dma.pa_at(HDR_OFFSET),
                size_of::<VirtioBlkReqHeader>() as u32,
            ),
            DescBuf::writable(self.data_dma.pa_at(0), data.len() as u32),
            DescBuf::writable(self.hdr_dma.pa_at(STATUS_OFFSET), 1),
        ];

        let head = self.vq.submit_and_notify(transport, &chain)?;
        let _ = self.vq.wait_for_used(transport, head)?;

        let status = unsafe { core::ptr::read_volatile(self.hdr_dma.as_ptr().add(STATUS_OFFSET)) };
        r20_core::perf::PERF
            .blk_read_ops
            .fetch_add(1, Ordering::Relaxed);
        r20_core::perf::PERF
            .blk_read_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        r20_core::perf::PERF
            .blk_read_ticks
            .fetch_add(r20_core::perf::ticks_now().wrapping_sub(t0), Ordering::Relaxed);
        match status {
            VIRTIO_BLK_S_OK => {
                data.copy_from_slice(&self.data_dma.as_slice()[..data.len()]);
                Ok(())
            }
            VIRTIO_BLK_S_UNSUPP => Err(Errno::EOPNOTSUPP),
            _ => Err(Errno::EIO),
        }
    }

    fn execute_write(
        &mut self,
        transport: &dyn VirtioTransport,
        sector: u64,
        data: &[u8],
    ) -> SysResult<()> {
        let t0 = r20_core::perf::ticks_now();
        debug_assert!(data.len() <= self.data_chunk_bytes);
        let hdr = VirtioBlkReqHeader {
            req_type: VIRTIO_BLK_T_OUT,
            reserved: 0,
            sector,
        };
        unsafe {
            core::ptr::write_volatile(
                self.hdr_dma.as_mut_ptr().add(HDR_OFFSET) as *mut VirtioBlkReqHeader,
                hdr,
            );
            core::ptr::write_volatile(self.hdr_dma.as_mut_ptr().add(STATUS_OFFSET), 0xFF);
        }
        self.data_dma.as_mut_slice()[..data.len()].copy_from_slice(data);

        let chain = [
            DescBuf::readable(
                self.hdr_dma.pa_at(HDR_OFFSET),
                size_of::<VirtioBlkReqHeader>() as u32,
            ),
            DescBuf::readable(self.data_dma.pa_at(0), data.len() as u32),
            DescBuf::writable(self.hdr_dma.pa_at(STATUS_OFFSET), 1),
        ];

        let head = self.vq.submit_and_notify(transport, &chain)?;
        let _ = self.vq.wait_for_used(transport, head)?;

        let status = unsafe { core::ptr::read_volatile(self.hdr_dma.as_ptr().add(STATUS_OFFSET)) };
        r20_core::perf::PERF
            .blk_write_ops
            .fetch_add(1, Ordering::Relaxed);
        r20_core::perf::PERF
            .blk_write_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        r20_core::perf::PERF
            .blk_write_ticks
            .fetch_add(r20_core::perf::ticks_now().wrapping_sub(t0), Ordering::Relaxed);
        match status {
            VIRTIO_BLK_S_OK => Ok(()),
            VIRTIO_BLK_S_UNSUPP => Err(Errno::EOPNOTSUPP),
            _ => Err(Errno::EIO),
        }
    }

    fn execute_flush(&mut self, transport: &dyn VirtioTransport) -> SysResult<()> {
        let t0 = r20_core::perf::ticks_now();
        let hdr = VirtioBlkReqHeader {
            req_type: VIRTIO_BLK_T_FLUSH,
            reserved: 0,
            sector: 0,
        };
        unsafe {
            core::ptr::write_volatile(
                self.hdr_dma.as_mut_ptr().add(HDR_OFFSET) as *mut VirtioBlkReqHeader,
                hdr,
            );
            core::ptr::write_volatile(self.hdr_dma.as_mut_ptr().add(STATUS_OFFSET), 0xFF);
        }

        let chain = [
            DescBuf::readable(
                self.hdr_dma.pa_at(HDR_OFFSET),
                size_of::<VirtioBlkReqHeader>() as u32,
            ),
            DescBuf::writable(self.hdr_dma.pa_at(STATUS_OFFSET), 1),
        ];

        let head = self.vq.submit_and_notify(transport, &chain)?;
        let _ = self.vq.wait_for_used(transport, head)?;

        let status = unsafe { core::ptr::read_volatile(self.hdr_dma.as_ptr().add(STATUS_OFFSET)) };
        r20_core::perf::PERF
            .blk_flush_ops
            .fetch_add(1, Ordering::Relaxed);
        r20_core::perf::PERF
            .blk_flush_ticks
            .fetch_add(r20_core::perf::ticks_now().wrapping_sub(t0), Ordering::Relaxed);
        match status {
            VIRTIO_BLK_S_OK => Ok(()),
            VIRTIO_BLK_S_UNSUPP => Err(Errno::EOPNOTSUPP),
            _ => Err(Errno::EIO),
        }
    }
}

/// VirtIO 1.0 Multi-Queue block device driver.
pub struct VirtioBlk {
    name: String,
    transport: Arc<dyn VirtioTransport>,
    queues: MultiQueueSet<BlkHwQueue>,
    block_size: usize,
    sectors_per_block: u64,
    num_blocks: u64,
    read_only: bool,
    has_flush: bool,
    features: u64,
    queue_io_counts: Vec<AtomicU64>,
}

impl VirtioBlk {
    /// Initialize a VirtIO-Blk device over `transport`, negotiating `VIRTIO_BLK_F_MQ`,
    /// `VIRTIO_BLK_F_FLUSH`, `VIRTIO_BLK_F_BLK_SIZE`, and `VIRTIO_BLK_F_RO`.
    pub fn new(name: impl Into<String>, transport: Arc<dyn VirtioTransport>) -> SysResult<Self> {
        if transport.device_id() != VIRTIO_DEV_BLK {
            return Err(Errno::ENODEV);
        }

        let desired = VIRTIO_BLK_F_MQ | VIRTIO_BLK_F_FLUSH | VIRTIO_BLK_F_BLK_SIZE | VIRTIO_BLK_F_RO;
        let features = transport.negotiate_features(desired)?;

        let capacity_sectors = transport.read_config_u64(CFG_CAPACITY);
        let raw_blk_size = if (features & VIRTIO_BLK_F_BLK_SIZE) != 0 {
            transport.read_config_u32(CFG_BLK_SIZE) as usize
        } else {
            512
        };
        let block_size = if raw_blk_size >= 512 && raw_blk_size.is_power_of_two() && raw_blk_size <= PAGE_SIZE {
            raw_blk_size
        } else {
            512
        };
        let sectors_per_block = (block_size / 512) as u64;
        let num_blocks = capacity_sectors / sectors_per_block;
        let read_only = (features & VIRTIO_BLK_F_RO) != 0;
        let has_flush = (features & VIRTIO_BLK_F_FLUSH) != 0;

        let dev_queues = if (features & VIRTIO_BLK_F_MQ) != 0 {
            (transport.read_config_u16(CFG_NUM_QUEUES) as usize).max(1)
        } else {
            1
        };
        let transport_max = (transport.num_queues() as usize).max(1);
        // Activate all device-advertised MQ queues up to MAX_BLK_QUEUES so QEMU `num-queues=4`
        // distributes I/O across all hardware queues via `cpu_id % num_queues` cleanly under SMP.
        let num_queues = dev_queues.min(transport_max).min(MAX_BLK_QUEUES);

        let mut hw_queues = Vec::with_capacity(num_queues);
        for q in 0..num_queues {
            match BlkHwQueue::new(transport.as_ref(), q as u16) {
                Ok(hq) => hw_queues.push(hq),
                Err(e) if q == 0 => {
                    transport.fail();
                    return Err(e);
                }
                Err(_) => break,
            }
        }
        if hw_queues.is_empty() {
            transport.fail();
            return Err(Errno::ENODEV);
        }

        let actual_queues = hw_queues.len();
        let mut queue_io_counts = Vec::with_capacity(actual_queues);
        for _ in 0..actual_queues {
            queue_io_counts.push(AtomicU64::new(0));
        }

        transport.driver_ok();

        Ok(Self {
            name: name.into(),
            transport,
            queues: MultiQueueSet::new(hw_queues),
            block_size,
            sectors_per_block,
            num_blocks,
            read_only,
            has_flush,
            features,
            queue_io_counts,
        })
    }

    #[inline]
    pub fn features(&self) -> u64 {
        self.features
    }

    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Number of I/O operations dispatched on hardware queue `queue_idx`.
    pub fn queue_io_count(&self, queue_idx: usize) -> u64 {
        self.queue_io_counts
            .get(queue_idx)
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    /// Explicitly read blocks on hardware queue `queue_idx`.
    pub fn read_blocks_on_queue(&self, queue_idx: usize, lba: u64, buf: &mut [u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if buf.len() % self.block_size != 0 {
            return Err(Errno::EINVAL);
        }
        let blocks = (buf.len() / self.block_size) as u64;
        if lba.checked_add(blocks).map_or(true, |end| end > self.num_blocks) {
            return Err(Errno::EINVAL);
        }

        let qidx = queue_idx % self.queues.len();
        let mut q = self.queues.lock_queue(qidx);
        let max_chunk = (q.data_chunk_bytes / self.block_size) * self.block_size;
        let mut offset = 0usize;
        let mut cur_lba = lba;

        while offset < buf.len() {
            let chunk_len = (buf.len() - offset).min(max_chunk);
            let sector = cur_lba * self.sectors_per_block;
            q.execute_read(
                self.transport.as_ref(),
                sector,
                &mut buf[offset..offset + chunk_len],
            )?;
            offset += chunk_len;
            cur_lba += (chunk_len / self.block_size) as u64;
        }
        self.queue_io_counts[qidx].fetch_add(1, Ordering::Relaxed);
        Ok(buf.len())
    }

    /// Explicitly write blocks on hardware queue `queue_idx`.
    pub fn write_blocks_on_queue(&self, queue_idx: usize, lba: u64, buf: &[u8]) -> SysResult<usize> {
        if self.read_only {
            return Err(Errno::EROFS);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        if buf.len() % self.block_size != 0 {
            return Err(Errno::EINVAL);
        }
        let blocks = (buf.len() / self.block_size) as u64;
        if lba.checked_add(blocks).map_or(true, |end| end > self.num_blocks) {
            return Err(Errno::EINVAL);
        }

        let qidx = queue_idx % self.queues.len();
        let mut q = self.queues.lock_queue(qidx);
        let max_chunk = (q.data_chunk_bytes / self.block_size) * self.block_size;
        let mut offset = 0usize;
        let mut cur_lba = lba;
        while offset < buf.len() {
            let chunk_len = (buf.len() - offset).min(max_chunk);
            let sector = cur_lba * self.sectors_per_block;
            q.execute_write(
                self.transport.as_ref(),
                sector,
                &buf[offset..offset + chunk_len],
            )?;
            offset += chunk_len;
            cur_lba += (chunk_len / self.block_size) as u64;
        }
        self.queue_io_counts[qidx].fetch_add(1, Ordering::Relaxed);
        Ok(buf.len())
    }
}

impl BlockDevice for VirtioBlk {
    fn read_blocks(&self, lba: u64, buf: &mut [u8]) -> SysResult<usize> {
        let qidx = self.queues.current_queue_index();
        self.read_blocks_on_queue(qidx, lba, buf)
    }

    fn write_blocks(&self, lba: u64, buf: &[u8]) -> SysResult<usize> {
        let qidx = self.queues.current_queue_index();
        self.write_blocks_on_queue(qidx, lba, buf)
    }

    fn flush(&self) -> SysResult<()> {
        if !self.has_flush {
            return Ok(());
        }
        let (_, mut q) = self.queues.lock_current_cpu();
        q.execute_flush(self.transport.as_ref())
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn num_blocks(&self) -> u64 {
        self.num_blocks
    }

    fn num_queues(&self) -> usize {
        self.queues.len()
    }

    fn name(&self) -> &str {
        &self.name
    }
}
