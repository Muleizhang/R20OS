//! Comprehensive host unit tests for `r20-drivers` using realistic in-memory
//! PCIe ECAM, VirtIO-MMIO v2 / VirtIO-PCI Modern register blocks, and split-ring
//! mock VirtIO devices (Blk MQ, Net MQ + ctrlq, GPU 2D, Input), plus DRM/KMS,
//! evdev, and TTY/PTY end-to-end tests.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use r20_core::addr::{PhysAddr, VirtAddr, PAGE_SIZE};
use r20_core::dev_iface::{
    BlockDevice, CharDevice, GpuDevice, InputDevice, InputEvent, NetDevice, EV_ABS, EV_KEY, EV_REL,
    EV_SYN,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::sched_iface::sig;
use r20_core::sync::{IrqSpinLock, PollEvents};
use r20_core::vfs_iface::{FileOps, OpenFlags};

use crate::dma::DmaBuffer;
use crate::drm::*;
use crate::evdev::*;
use crate::pci::*;
use crate::tty::*;
use crate::virtio::blk::*;
use crate::virtio::gpu::*;
use crate::virtio::input::*;
use crate::virtio::net::*;
use crate::virtio::queue::*;
use crate::virtio::transport::*;

// ---------------------------------------------------------------------------
// Realistic Split-Ring Mock VirtIO Transport (walks real DMA desc/avail/used)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct MockQueueRings {
    size: u16,
    desc_pa: u64,
    avail_pa: u64,
    used_pa: u64,
    last_avail_idx: u16,
    used_idx: u16,
}

impl MockQueueRings {
    /// Pop the next newly available descriptor chain head from the driver's Avail ring.
    fn pop_avail(&mut self) -> Option<u16> {
        let avail_idx = unsafe { core::ptr::read_volatile((self.avail_pa + 2) as *const u16) };
        if avail_idx == self.last_avail_idx {
            return None;
        }
        let slot = (self.last_avail_idx % self.size) as u64;
        let head = unsafe { core::ptr::read_volatile((self.avail_pa + 4 + slot * 2) as *const u16) };
        self.last_avail_idx = self.last_avail_idx.wrapping_add(1);
        Some(head)
    }

    /// Walk all descriptors in the chain starting at `head`.
    fn read_chain(&self, head: u16) -> Vec<VirtqDesc> {
        let mut chain = Vec::new();
        let mut cur = head;
        for _ in 0..self.size {
            let d = unsafe {
                core::ptr::read_volatile((self.desc_pa as *const VirtqDesc).add(cur as usize))
            };
            let has_next = (d.flags & VRING_DESC_F_NEXT) != 0;
            let next = d.next;
            chain.push(d);
            if has_next {
                cur = next;
            } else {
                break;
            }
        }
        chain
    }

    /// Push a completion `(head, len)` into the driver's Used ring.
    fn push_used(&mut self, head: u16, len: u32) {
        let slot = (self.used_idx % self.size) as u64;
        let elem = VirtqUsedElem {
            id: head as u32,
            len,
        };
        unsafe {
            core::ptr::write_volatile(
                (self.used_pa + 4 + slot * size_of::<VirtqUsedElem>() as u64) as *mut VirtqUsedElem,
                elem,
            );
        }
        self.used_idx = self.used_idx.wrapping_add(1);
        unsafe {
            core::ptr::write_volatile((self.used_pa + 2) as *mut u16, self.used_idx);
        }
    }

    fn avail_flags(&self) -> u16 {
        unsafe { core::ptr::read_volatile(self.avail_pa as *const u16) }
    }
}

type NotifyCallback = Box<dyn Fn(u16, &mut MockQueueRings, &mut Vec<u8>) + Send + Sync>;
type ConfigWriteCallback = Box<dyn Fn(usize, u8, &mut Vec<u8>) + Send + Sync>;

struct MockVirtioInner {
    status: u8,
    driver_features: u64,
    irq_status: u32,
    config: Vec<u8>,
    queues: BTreeMap<u16, MockQueueRings>,
    on_notify: Option<NotifyCallback>,
    on_cfg_write: Option<ConfigWriteCallback>,
}

struct MockVirtioTransport {
    device_id: u32,
    vendor_id: u32,
    device_features: u64,
    num_queues: u16,
    max_queue_size: u16,
    inner: IrqSpinLock<MockVirtioInner>,
}

impl MockVirtioTransport {
    fn new(
        device_id: u32,
        device_features: u64,
        num_queues: u16,
        max_queue_size: u16,
        config: Vec<u8>,
    ) -> Self {
        Self {
            device_id,
            vendor_id: 0x1AF4,
            device_features: device_features | VIRTIO_F_VERSION_1,
            num_queues,
            max_queue_size,
            inner: IrqSpinLock::new(MockVirtioInner {
                status: 0,
                driver_features: 0,
                irq_status: 0,
                config,
                queues: BTreeMap::new(),
                on_notify: None,
                on_cfg_write: None,
            }),
        }
    }

    fn set_notify_handler(&self, f: NotifyCallback) {
        self.inner.lock().on_notify = Some(f);
    }

    fn set_cfg_write_handler(&self, f: ConfigWriteCallback) {
        self.inner.lock().on_cfg_write = Some(f);
    }

    /// Directly manipulate a queue from test code (e.g. injecting RX packets or input events).
    fn with_queue<R>(&self, queue_idx: u16, f: impl FnOnce(&mut MockQueueRings) -> R) -> R {
        let mut g = self.inner.lock();
        let q = g.queues.get_mut(&queue_idx).expect("queue must be set up");
        let r = f(q);
        g.irq_status |= VIRTIO_IRQ_USED_RING;
        r
    }
}

impl VirtioTransport for MockVirtioTransport {
    fn device_id(&self) -> u32 {
        self.device_id
    }

    fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    fn status(&self) -> u8 {
        self.inner.lock().status
    }

    fn set_status(&self, status: u8) {
        self.inner.lock().status = status;
    }

    fn read_device_features(&self) -> u64 {
        self.device_features
    }

    fn write_driver_features(&self, features: u64) {
        self.inner.lock().driver_features = features;
    }

    fn num_queues(&self) -> u16 {
        self.num_queues
    }

    fn queue_max_size(&self, queue_idx: u16) -> u16 {
        if queue_idx < self.num_queues {
            self.max_queue_size
        } else {
            0
        }
    }

    fn setup_queue(
        &self,
        queue_idx: u16,
        size: u16,
        desc_pa: PhysAddr,
        avail_pa: PhysAddr,
        used_pa: PhysAddr,
    ) -> SysResult<()> {
        if queue_idx >= self.num_queues || size == 0 || size > self.max_queue_size {
            return Err(Errno::EINVAL);
        }
        self.inner.lock().queues.insert(
            queue_idx,
            MockQueueRings {
                size,
                desc_pa: desc_pa.as_u64(),
                avail_pa: avail_pa.as_u64(),
                used_pa: used_pa.as_u64(),
                last_avail_idx: 0,
                used_idx: 0,
            },
        );
        Ok(())
    }

    fn notify_queue(&self, queue_idx: u16) {
        let mut g = self.inner.lock();
        let handler = g.on_notify.take();
        if let Some(ref h) = handler {
            if let Some(mut q) = g.queues.remove(&queue_idx) {
                h(queue_idx, &mut q, &mut g.config);
                g.queues.insert(queue_idx, q);
                g.irq_status |= VIRTIO_IRQ_USED_RING;
            }
        }
        g.on_notify = handler;
    }

    fn ack_interrupt(&self) -> u32 {
        let mut g = self.inner.lock();
        let st = g.irq_status;
        g.irq_status = 0;
        st
    }

    fn read_config_u8(&self, offset: usize) -> u8 {
        self.inner.lock().config.get(offset).copied().unwrap_or(0)
    }

    fn write_config_u8(&self, offset: usize, val: u8) {
        let mut g = self.inner.lock();
        if offset < g.config.len() {
            g.config[offset] = val;
        }
        let handler = g.on_cfg_write.take();
        if let Some(ref h) = handler {
            h(offset, val, &mut g.config);
        }
        g.on_cfg_write = handler;
    }
}

// ---------------------------------------------------------------------------
// 1. PCIe ECAM + BAR sizing/allocation + VirtIO-PCI Modern capability parser
// ---------------------------------------------------------------------------

struct MockPciDeviceCfg {
    regs: [u8; 256],
    /// BAR sizing masks (`None` = unimplemented BAR).
    bar_masks: [Option<u32>; 6],
}

impl MockPciDeviceCfg {
    fn new(vendor: u16, device: u16, subsys_dev: u16, multi_func: bool) -> Self {
        let mut regs = [0u8; 256];
        regs[0..2].copy_from_slice(&vendor.to_le_bytes());
        regs[2..4].copy_from_slice(&device.to_le_bytes());
        regs[6..8].copy_from_slice(&PCI_STATUS_CAP_LIST.to_le_bytes());
        regs[0x0E] = if multi_func { 0x80 } else { 0x00 };
        regs[0x2E..0x30].copy_from_slice(&subsys_dev.to_le_bytes());
        Self {
            regs,
            bar_masks: [None; 6],
        }
    }

    fn set_bar32(&mut self, bar: usize, initial_val: u32, size: u32) {
        let off = 0x10 + bar * 4;
        self.regs[off..off + 4].copy_from_slice(&initial_val.to_le_bytes());
        self.bar_masks[bar] = Some((!(size - 1)) | (initial_val & 0xF));
    }

    fn set_bar64(&mut self, bar: usize, initial_val: u64, size: u64, prefetchable: bool) {
        let flags = (2u32 << 1) | if prefetchable { 1 << 3 } else { 0 };
        let lo = (initial_val as u32 & !0xF) | flags;
        let hi = (initial_val >> 32) as u32;
        let off = 0x10 + bar * 4;
        self.regs[off..off + 4].copy_from_slice(&lo.to_le_bytes());
        self.regs[off + 4..off + 8].copy_from_slice(&hi.to_le_bytes());
        let mask64 = !(size - 1);
        self.bar_masks[bar] = Some((mask64 as u32 & !0xF) | flags);
        self.bar_masks[bar + 1] = Some((mask64 >> 32) as u32);
    }

    fn write_virtio_cap(
        &mut self,
        offset: u8,
        next: u8,
        cfg_type: u8,
        bar: u8,
        bar_offset: u32,
        length: u32,
        notify_mult: Option<u32>,
    ) {
        let o = offset as usize;
        self.regs[o] = PCI_CAP_ID_VNDR;
        self.regs[o + 1] = next;
        self.regs[o + 2] = if notify_mult.is_some() { 20 } else { 16 };
        self.regs[o + 3] = cfg_type;
        self.regs[o + 4] = bar;
        self.regs[o + 8..o + 12].copy_from_slice(&bar_offset.to_le_bytes());
        self.regs[o + 12..o + 16].copy_from_slice(&length.to_le_bytes());
        if let Some(m) = notify_mult {
            self.regs[o + 16..o + 20].copy_from_slice(&m.to_le_bytes());
        }
    }
}

struct MockPciBus {
    devs: IrqSpinLock<BTreeMap<PciBdf, MockPciDeviceCfg>>,
}

impl MockPciBus {
    fn new() -> Self {
        Self {
            devs: IrqSpinLock::new(BTreeMap::new()),
        }
    }

    fn insert(&self, bdf: PciBdf, cfg: MockPciDeviceCfg) {
        self.devs.lock().insert(bdf, cfg);
    }
}

impl PciConfigAccess for MockPciBus {
    fn read_u32(&self, bdf: PciBdf, offset: u16) -> u32 {
        let map = self.devs.lock();
        let Some(dev) = map.get(&bdf) else {
            return 0xFFFF_FFFF;
        };
        let o = (offset & !3) as usize;
        if o + 4 > dev.regs.len() {
            return 0xFFFF_FFFF;
        }
        u32::from_le_bytes([dev.regs[o], dev.regs[o + 1], dev.regs[o + 2], dev.regs[o + 3]])
    }

    fn write_u32(&self, bdf: PciBdf, offset: u16, val: u32) {
        let mut map = self.devs.lock();
        let Some(dev) = map.get_mut(&bdf) else {
            return;
        };
        let o = (offset & !3) as usize;
        if o >= 0x10 && o <= 0x24 {
            let bar = (o - 0x10) / 4;
            if val == 0xFFFF_FFFF {
                let mask = dev.bar_masks[bar].unwrap_or(0);
                dev.regs[o..o + 4].copy_from_slice(&mask.to_le_bytes());
                return;
            }
        }
        if o + 4 <= dev.regs.len() {
            dev.regs[o..o + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
}

#[test]
fn test_pci_ecam_bar_sizing_alloc_and_virtio_modern_caps() {
    let bus = MockPciBus::new();

    // Device 0:1.0 — Transitional VirtIO-Blk (0x1001, subsys=2) with unassigned 32-bit BAR1
    // and unassigned 64-bit BAR4 (64 KiB) carrying all 4 VirtIO Modern capabilities.
    let bdf_blk = PciBdf::new(0, 1, 0);
    let mut blk_cfg = MockPciDeviceCfg::new(VIRTIO_PCI_VENDOR_ID, 0x1001, 2, true);
    blk_cfg.set_bar32(1, 0, 4096);
    blk_cfg.set_bar64(4, 0, 0x1_0000, true);
    blk_cfg.regs[PCI_REG_CAP_PTR as usize] = 0x50;
    blk_cfg.write_virtio_cap(0x50, 0x64, VIRTIO_PCI_CAP_COMMON_CFG, 4, 0x0000, 0x1000, None);
    blk_cfg.write_virtio_cap(
        0x64,
        0x7C,
        VIRTIO_PCI_CAP_NOTIFY_CFG,
        4,
        0x3000,
        0x1000,
        Some(4),
    );
    blk_cfg.write_virtio_cap(0x7C, 0x90, VIRTIO_PCI_CAP_ISR_CFG, 4, 0x1000, 0x1000, None);
    blk_cfg.write_virtio_cap(0x90, 0x00, VIRTIO_PCI_CAP_DEVICE_CFG, 4, 0x2000, 0x1000, None);
    bus.insert(bdf_blk, blk_cfg);

    // Multi-function sibling 0:1.1 — Non-transitional Modern VirtIO-GPU (0x1050).
    let bdf_gpu = PciBdf::new(0, 1, 1);
    let mut gpu_cfg = MockPciDeviceCfg::new(VIRTIO_PCI_VENDOR_ID, 0x1050, 0, false);
    gpu_cfg.set_bar32(0, 0xFE00_0000, 0x4000);
    gpu_cfg.regs[PCI_REG_CAP_PTR as usize] = 0x40;
    gpu_cfg.write_virtio_cap(0x40, 0x50, VIRTIO_PCI_CAP_COMMON_CFG, 0, 0x0000, 0x1000, None);
    gpu_cfg.write_virtio_cap(
        0x50,
        0x68,
        VIRTIO_PCI_CAP_NOTIFY_CFG,
        0,
        0x1000,
        0x1000,
        Some(8),
    );
    gpu_cfg.write_virtio_cap(0x68, 0x78, VIRTIO_PCI_CAP_ISR_CFG, 0, 0x2000, 0x1000, None);
    gpu_cfg.write_virtio_cap(0x78, 0x00, VIRTIO_PCI_CAP_DEVICE_CFG, 0, 0x3000, 0x1000, None);
    bus.insert(bdf_gpu, gpu_cfg);

    let mut bar_alloc = PciBarAllocator::new(0x4000_0000, 0x1000_0000, 0x8_0000_0000, 0x1000_0000);
    let devs = scan_bus_range(&bus, 0, 0, Some(&mut bar_alloc));
    assert_eq!(devs.len(), 2);

    // Validate VirtIO-Blk BAR allocation + Modern caps + bus-master/MEM enable.
    let d0 = &devs[0];
    assert_eq!(d0.bdf, bdf_blk);
    assert_eq!(d0.virtio_device_id(), Some(VIRTIO_DEV_BLK));
    assert_eq!(d0.bars[1].base, 0x4000_0000);
    assert_eq!(d0.bars[1].size, 4096);
    assert_eq!(d0.bars[4].base, 0x8_0000_0000);
    assert_eq!(d0.bars[4].size, 0x1_0000);
    let caps0 = d0.virtio_caps.expect("virtio modern caps");
    assert_eq!(caps0.common.unwrap().phys_addr, PhysAddr::new(0x8_0000_0000));
    assert_eq!(caps0.isr.unwrap().phys_addr, PhysAddr::new(0x8_0000_1000));
    assert_eq!(caps0.device.unwrap().phys_addr, PhysAddr::new(0x8_0000_2000));
    assert_eq!(caps0.notify.unwrap().phys_addr, PhysAddr::new(0x8_0000_3000));
    assert_eq!(caps0.notify_off_multiplier, 4);

    let cmd0 = bus.read_u16(bdf_blk, PCI_REG_COMMAND);
    assert_ne!(cmd0 & PCI_CMD_MEM_SPACE, 0);
    assert_ne!(cmd0 & PCI_CMD_BUS_MASTER, 0);

    // Validate multi-function VirtIO-GPU sibling.
    let d1 = &devs[1];
    assert_eq!(d1.bdf, bdf_gpu);
    assert_eq!(d1.virtio_device_id(), Some(VIRTIO_DEV_GPU));
    let caps1 = d1.virtio_caps.expect("gpu modern caps");
    assert_eq!(caps1.notify_off_multiplier, 8);
    assert_eq!(caps1.device.unwrap().phys_addr, PhysAddr::new(0xFE00_3000));

    // Also validate EcamConfigAccess math directly on an in-memory buffer for BDF 0:0.0.
    let mut ecam_buf = vec![0xFFu8; 4096];
    ecam_buf[0..2].copy_from_slice(&0x1AF4u16.to_le_bytes());
    ecam_buf[2..4].copy_from_slice(&0x1041u16.to_le_bytes());
    let ecam = EcamConfigAccess::from_virt(VirtAddr::from_ptr(ecam_buf.as_ptr()), 0, 0);
    assert_eq!(ecam.read_u16(PciBdf::new(0, 0, 0), 0), 0x1AF4);
    assert_eq!(ecam.read_u16(PciBdf::new(0, 0, 0), 2), 0x1041);
    assert_eq!(PciBdf::new(1, 2, 3).legacy_addr(0x10), 0x8001_1310);
}

// ---------------------------------------------------------------------------
// 2. VirtIO-MMIO v2 and VirtIO-PCI Modern concrete register-level verification
// ---------------------------------------------------------------------------

#[test]
fn test_virtio_mmio_v2_and_pci_modern_transport_registers() {
    // --- VirtIO-MMIO v2 register block ---
    let mut mmio_mem = vec![0u32; 0x100];
    mmio_mem[0x000 / 4] = VIRTIO_MMIO_MAGIC;
    mmio_mem[0x004 / 4] = VIRTIO_MMIO_VERSION_MODERN;
    mmio_mem[0x008 / 4] = VIRTIO_DEV_BLK;
    mmio_mem[0x00C / 4] = 0x554D_4551; // "QEMU"
    mmio_mem[0x010 / 4] = 0x0000_1200; // low features (BLK_F_FLUSH | BLK_F_MQ)
    mmio_mem[0x034 / 4] = 128; // QueueNumMax
    mmio_mem[0x060 / 4] = VIRTIO_IRQ_USED_RING;
    mmio_mem[0x100 / 4] = 0x1234_5678;

    let mmio_va = VirtAddr::from_ptr(mmio_mem.as_ptr() as *const u8);
    let mmio = VirtioMmioTransport::probe_virt(mmio_va).expect("valid MMIO v2");
    assert_eq!(mmio.device_id(), VIRTIO_DEV_BLK);
    assert_eq!(mmio.vendor_id(), 0x554D_4551);
    assert_eq!(mmio.queue_max_size(0), 128);
    assert_eq!(mmio.read_config_u32(0), 0x1234_5678);

    mmio.setup_queue(
        0,
        64,
        PhysAddr::new(0x1_0000_1000),
        PhysAddr::new(0x1_0000_2000),
        PhysAddr::new(0x1_0000_3000),
    )
    .expect("setup_queue");
    assert_eq!(mmio_mem[0x038 / 4], 64);
    assert_eq!(mmio_mem[0x080 / 4], 0x0000_1000);
    assert_eq!(mmio_mem[0x084 / 4], 1);
    assert_eq!(mmio_mem[0x044 / 4], 1); // QueueReady
    mmio.notify_queue(0);
    assert_eq!(mmio_mem[0x050 / 4], 0);
    assert_eq!(mmio.ack_interrupt(), VIRTIO_IRQ_USED_RING);
    assert_eq!(mmio_mem[0x064 / 4], VIRTIO_IRQ_USED_RING);

    // --- VirtIO-PCI Modern MMIO register blocks ---
    let mut common = vec![0u8; 64];
    let notify = vec![0u8; 64];
    let isr = vec![VIRTIO_IRQ_CONFIG_CHANGE as u8; 4];
    let mut devcfg = vec![0u8; 64];
    // num_queues = 4 at +0x12, queue_size = 64 at +0x18, queue_notify_off = 3 at +0x1E
    common[0x12..0x14].copy_from_slice(&4u16.to_le_bytes());
    common[0x18..0x1A].copy_from_slice(&64u16.to_le_bytes());
    common[0x1E..0x20].copy_from_slice(&3u16.to_le_bytes());
    devcfg[0..6].copy_from_slice(&[0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC]);

    let pci_t = VirtioPciTransport::from_virt_addrs(
        VIRTIO_DEV_NET,
        0x1AF4,
        VirtAddr::from_ptr(common.as_ptr()),
        VirtAddr::from_ptr(notify.as_ptr()),
        notify.len() as u32,
        4,
        VirtAddr::from_ptr(isr.as_ptr()),
        Some(VirtAddr::from_ptr(devcfg.as_ptr())),
        devcfg.len() as u32,
    );
    assert_eq!(pci_t.num_queues(), 4);
    pci_t
        .setup_queue(
            2,
            32,
            PhysAddr::new(0x2000),
            PhysAddr::new(0x3000),
            PhysAddr::new(0x4000),
        )
        .expect("pci setup_queue");
    assert_eq!(u16::from_le_bytes([common[0x1C], common[0x1D]]), 1);
    pci_t.notify_queue(2);
    // notify_off(3) * multiplier(4) = byte offset 12 -> should contain queue_idx = 2
    assert_eq!(u16::from_le_bytes([notify[12], notify[13]]), 2);
    assert_eq!(pci_t.ack_interrupt(), VIRTIO_IRQ_CONFIG_CHANGE);
    let mut mac = [0u8; 6];
    pci_t.read_config_bytes(0, &mut mac);
    assert_eq!(mac, [0x52, 0x54, 0x00, 0xAA, 0xBB, 0xCC]);
    let _ = isr[0];
}

// ---------------------------------------------------------------------------
// 3. Split VirtQueue wraparound, Multi-Queue dispatch, and NAPI bounded poll
// ---------------------------------------------------------------------------

#[test]
fn test_split_virtqueue_mq_and_napi_bounded_poll() {
    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_BLK, 0, 4, 16, vec![0; 64]));
    let mut queues = Vec::new();
    for q in 0..4u16 {
        queues.push(VirtQueue::new(transport.as_ref(), q, 16).expect("vq"));
    }
    let mq = MultiQueueSet::new(queues);
    assert_eq!(mq.len(), 4);
    assert_eq!(mq.queue_for_cpu(0), 0);
    assert_eq!(mq.queue_for_cpu(3), 3);
    assert_eq!(mq.queue_for_cpu(5), 1);

    // Stress wraparound on queue 0 (100 3-descriptor chains on a 16-desc ring, zero leaks).
    let dma = DmaBuffer::alloc_zeroed(PAGE_SIZE).unwrap();
    {
        let mut q0 = mq.lock_queue(0);
        for iter in 0..100u32 {
            let head = q0
                .submit_chain(&[
                    DescBuf::readable(dma.pa_at(0), 16),
                    DescBuf::writable(dma.pa_at(64), 128),
                    DescBuf::writable(dma.pa_at(256), 1),
                ])
                .expect("submit");
            assert_eq!(q0.num_free(), 13);

            // Simulate device consuming and returning completion in Used ring.
            transport.with_queue(0, |r| {
                let avail_head = r.pop_avail().expect("avail head");
                assert_eq!(avail_head, head);
                let chain = r.read_chain(avail_head);
                assert_eq!(chain.len(), 3);
                assert_eq!(chain[0].flags & VRING_DESC_F_WRITE, 0);
                assert_ne!(chain[1].flags & VRING_DESC_F_WRITE, 0);
                r.push_used(avail_head, iter + 1);
            });

            let (done_id, done_len) = q0.pop_used().expect("used");
            assert_eq!(done_id, head);
            assert_eq!(done_len, iter + 1);
            assert_eq!(q0.num_free(), 16);
        }
    }

    // NAPI bounded poll test on queue 2: 10 completions drained with budget = 4 -> 4, 4, 2.
    {
        let mut q2 = mq.lock_queue(2);
        for i in 0..10u32 {
            let h = q2
                .submit_chain(&[DescBuf::writable(dma.pa_at(0), 64)])
                .expect("submit");
            transport.with_queue(2, |r| {
                let ah = r.pop_avail().unwrap();
                assert_eq!(ah, h);
                r.push_used(ah, 100 + i);
            });
        }

        let mut seen = Vec::new();
        let r1 = q2.poll_used_napi(transport.as_ref(), 4, |_, len| seen.push(len));
        assert_eq!(r1.processed, 4);
        assert!(r1.more_pending);
        // Interrupts remain suppressed while more_pending is true.
        assert_ne!(
            transport.with_queue(2, |r| r.avail_flags()) & VRING_AVAIL_F_NO_INTERRUPT,
            0
        );

        let r2 = q2.poll_used_napi(transport.as_ref(), 4, |_, len| seen.push(len));
        assert_eq!(r2.processed, 4);
        assert!(r2.more_pending);

        let r3 = q2.poll_used_napi(transport.as_ref(), 4, |_, len| seen.push(len));
        assert_eq!(r3.processed, 2);
        assert!(!r3.more_pending);
        // Interrupts re-enabled once drained.
        assert_eq!(
            transport.with_queue(2, |r| r.avail_flags()) & VRING_AVAIL_F_NO_INTERRUPT,
            0
        );
        assert_eq!(seen, (100..110).collect::<Vec<u32>>());
        assert_eq!(q2.num_free(), 16);
    }
}

// ---------------------------------------------------------------------------
// 4. VirtIO-Blk MQ (read/write/flush/chunking/read-only)
// ---------------------------------------------------------------------------

fn make_mock_blk_transport(
    sectors: u64,
    num_queues: u16,
    read_only: bool,
) -> (Arc<MockVirtioTransport>, Arc<IrqSpinLock<Vec<u8>>>, Arc<AtomicU32>) {
    let mut cfg = vec![0u8; 64];
    cfg[0..8].copy_from_slice(&sectors.to_le_bytes());
    cfg[0x14..0x18].copy_from_slice(&512u32.to_le_bytes());
    cfg[0x22..0x24].copy_from_slice(&num_queues.to_le_bytes());

    let mut feats = VIRTIO_BLK_F_MQ | VIRTIO_BLK_F_FLUSH | VIRTIO_BLK_F_BLK_SIZE;
    if read_only {
        feats |= VIRTIO_BLK_F_RO;
    }

    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_BLK, feats, num_queues, 64, cfg));
    let disk = Arc::new(IrqSpinLock::new(vec![0u8; (sectors as usize) * 512]));
    let flushes = Arc::new(AtomicU32::new(0));

    let disk_cb = disk.clone();
    let flush_cb = flushes.clone();
    transport.set_notify_handler(Box::new(move |_qidx, q, _cfg| {
        while let Some(head) = q.pop_avail() {
            let chain = q.read_chain(head);
            let hdr = unsafe { core::ptr::read_volatile(chain[0].addr as *const VirtioBlkReqHeader) };
            let mut written = 1u32;
            let status_addr = chain.last().unwrap().addr as *mut u8;
            match hdr.req_type {
                VIRTIO_BLK_T_IN => {
                    let data_desc = chain[1];
                    let off = (hdr.sector as usize) * 512;
                    let len = data_desc.len as usize;
                    let d = disk_cb.lock();
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            d.as_ptr().add(off),
                            data_desc.addr as *mut u8,
                            len,
                        );
                        core::ptr::write_volatile(status_addr, VIRTIO_BLK_S_OK);
                    }
                    written = (len + 1) as u32;
                }
                VIRTIO_BLK_T_OUT => {
                    let data_desc = chain[1];
                    let off = (hdr.sector as usize) * 512;
                    let len = data_desc.len as usize;
                    let mut d = disk_cb.lock();
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            data_desc.addr as *const u8,
                            d.as_mut_ptr().add(off),
                            len,
                        );
                        core::ptr::write_volatile(status_addr, VIRTIO_BLK_S_OK);
                    }
                }
                VIRTIO_BLK_T_FLUSH => {
                    flush_cb.fetch_add(1, Ordering::Relaxed);
                    unsafe {
                        core::ptr::write_volatile(status_addr, VIRTIO_BLK_S_OK);
                    }
                }
                _ => unsafe {
                    core::ptr::write_volatile(status_addr, VIRTIO_BLK_S_UNSUPP);
                },
            }
            q.push_used(head, written);
        }
    }));

    (transport, disk, flushes)
}

#[test]
fn test_virtio_blk_multi_queue_rw_flush_and_bounds() {
    let (transport, _disk, flushes) = make_mock_blk_transport(256, 4, false);
    let blk = VirtioBlk::new("vda", transport).expect("virtio-blk init");

    assert_eq!(blk.name(), "vda");
    assert_eq!(blk.block_size(), 512);
    assert_eq!(blk.num_blocks(), 256);
    assert_eq!(blk.num_queues(), 4);

    // Write distinct sector patterns across all 4 hardware queues.
    for q in 0..4usize {
        let lba = (q * 4) as u64;
        let payload = vec![(0xA0 + q) as u8; 1024];
        assert_eq!(blk.write_blocks_on_queue(q, lba, &payload), Ok(1024));
        assert_eq!(blk.queue_io_count(q), 1);

        let mut readback = vec![0u8; 1024];
        assert_eq!(blk.read_blocks_on_queue(q, lba, &mut readback), Ok(1024));
        assert_eq!(readback, payload);
        assert_eq!(blk.queue_io_count(q), 2);
    }

    // Large transfer (> 32 KiB internal chunk size) exercises multi-chunk DMA streaming.
    let big_w: Vec<u8> = (0..48 * 1024).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
    assert_eq!(blk.write_blocks(32, &big_w), Ok(big_w.len()));
    let mut big_r = vec![0u8; big_w.len()];
    assert_eq!(blk.read_blocks(32, &mut big_r), Ok(big_r.len()));
    assert_eq!(big_r, big_w);

    // Flush command.
    assert_eq!(blk.flush(), Ok(()));
    assert_eq!(flushes.load(Ordering::Relaxed), 1);

    // Bounds & alignment checks.
    let mut bad = [0u8; 500];
    assert_eq!(blk.read_blocks(0, &mut bad), Err(Errno::EINVAL));
    let mut oob = [0u8; 1024];
    assert_eq!(blk.read_blocks(255, &mut oob), Err(Errno::EINVAL));

    // Read-only device rejects writes with EROFS.
    let (ro_t, _, _) = make_mock_blk_transport(16, 1, true);
    let ro_blk = VirtioBlk::new("vdb", ro_t).expect("ro blk");
    assert!(ro_blk.is_read_only());
    assert_eq!(ro_blk.write_blocks(0, &[0u8; 512]), Err(Errno::EROFS));
}

// ---------------------------------------------------------------------------
// 5. VirtIO-Net MQ + Control Queue + CSUM + NAPI RX
// ---------------------------------------------------------------------------

#[test]
fn test_virtio_net_multi_queue_ctrlq_csum_tx_rx_napi() {
    let mac = [0x52, 0x54, 0x00, 0x11, 0x22, 0x33];
    let max_pairs = 4u16;
    let mut cfg = vec![0u8; 32];
    cfg[0..6].copy_from_slice(&mac);
    cfg[6..8].copy_from_slice(&VIRTIO_NET_S_LINK_UP.to_le_bytes());
    cfg[8..10].copy_from_slice(&max_pairs.to_le_bytes());
    cfg[10..12].copy_from_slice(&1500u16.to_le_bytes());

    let feats = VIRTIO_NET_F_CSUM
        | VIRTIO_NET_F_MAC
        | VIRTIO_NET_F_STATUS
        | VIRTIO_NET_F_MTU
        | VIRTIO_NET_F_CTRL_VQ
        | VIRTIO_NET_F_MQ;
    // Queues 0..7 are 4 RX/TX pairs, queue 8 is controlq (`2 * max_pairs`).
    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_NET, feats, 9, 64, cfg));

    let tx_log: Arc<IrqSpinLock<Vec<(u16, VirtioNetHdr, Vec<u8>)>>> =
        Arc::new(IrqSpinLock::new(Vec::new()));
    let mq_pairs_set = Arc::new(AtomicU32::new(0));

    let tx_cb = tx_log.clone();
    let mq_cb = mq_pairs_set.clone();
    transport.set_notify_handler(Box::new(move |qidx, q, _cfg| {
        if qidx == 8 {
            // Control virtqueue
            while let Some(head) = q.pop_avail() {
                let chain = q.read_chain(head);
                let hdr = unsafe { core::ptr::read_volatile(chain[0].addr as *const VirtioNetCtrlHdr) };
                let ack_ptr = chain.last().unwrap().addr as *mut u8;
                if hdr.class == VIRTIO_NET_CTRL_MQ && hdr.cmd == VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET {
                    let pairs = unsafe { core::ptr::read_volatile(chain[1].addr as *const u16) };
                    mq_cb.store(pairs as u32, Ordering::SeqCst);
                    unsafe { core::ptr::write_volatile(ack_ptr, VIRTIO_NET_OK) };
                } else {
                    unsafe { core::ptr::write_volatile(ack_ptr, VIRTIO_NET_ERR) };
                }
                q.push_used(head, 1);
            }
        } else if qidx % 2 == 1 {
            // TX queue
            while let Some(head) = q.pop_avail() {
                let chain = q.read_chain(head);
                let d = chain[0];
                let bytes =
                    unsafe { core::slice::from_raw_parts(d.addr as *const u8, d.len as usize) };
                let hdr = unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const VirtioNetHdr) };
                let payload = bytes[size_of::<VirtioNetHdr>()..].to_vec();
                tx_cb.lock().push((qidx, hdr, payload));
                q.push_used(head, 0);
            }
        }
    }));

    let net = VirtioNet::new("eth0", transport.clone()).expect("virtio-net init");
    assert_eq!(net.mac(), mac);
    assert_eq!(net.mtu(), 1500);
    assert_eq!(net.num_queues(), 4);
    assert!(net.link_up());
    assert!(net.supports_tx_csum());
    assert!(net.is_mq_enabled());
    assert_eq!(mq_pairs_set.load(Ordering::SeqCst), 4);

    // Transmit on queue 0 (plain) and queue 3 (with CSUM offload).
    let pkt0 = b"hello-ethernet-frame-q0";
    let pkt3 = b"hello-csum-frame-q3";
    net.tx_submit(0, pkt0).expect("tx q0");
    net.tx_submit_csum(3, pkt3, 14, 16).expect("tx csum q3");

    {
        let logged = tx_log.lock();
        assert_eq!(logged.len(), 2);
        assert_eq!(logged[0].0, 1); // TX queue for pair 0 is vq 1
        assert_eq!(logged[0].1.flags, 0);
        assert_eq!(logged[0].2.as_slice(), pkt0);
        assert_eq!(logged[1].0, 7); // TX queue for pair 3 is vq 7
        assert_eq!(logged[1].1.flags, VIRTIO_NET_HDR_F_NEEDS_CSUM);
        assert_eq!(logged[1].1.csum_start, 14);
        assert_eq!(logged[1].1.csum_offset, 16);
        assert_eq!(logged[1].2.as_slice(), pkt3);
    }

    // Inject incoming frames onto RX queue 2 (pair 1 -> vq 2) and poll via rx_poll & NAPI.
    let inject_rx = |pair: usize, frame: &[u8]| {
        let rx_vq = (pair * 2) as u16;
        transport.with_queue(rx_vq, |r| {
            let head = r.pop_avail().expect("pre-posted rx buf");
            let d = r.read_chain(head)[0];
            let hdr = VirtioNetHdr::default();
            let hdr_sz = size_of::<VirtioNetHdr>();
            unsafe {
                core::ptr::write_unaligned(d.addr as *mut VirtioNetHdr, hdr);
                core::ptr::copy_nonoverlapping(
                    frame.as_ptr(),
                    (d.addr as *mut u8).add(hdr_sz),
                    frame.len(),
                );
            }
            r.push_used(head, (hdr_sz + frame.len()) as u32);
        });
    };

    inject_rx(1, b"rx-frame-alpha");
    let mut rx_buf = [0u8; 1536];
    let n = net.rx_poll(1, &mut rx_buf).expect("rx").expect("some");
    assert_eq!(&rx_buf[..n], b"rx-frame-alpha");
    assert_eq!(net.rx_poll(1, &mut rx_buf), Ok(None));

    // NAPI batch poll on pair 2.
    for i in 0..5u8 {
        inject_rx(2, &[0x55, i, 0xAA]);
    }
    let mut received = Vec::new();
    let res1 = net.rx_poll_napi(2, 3, |f| received.push(f.to_vec()));
    assert_eq!(res1.processed, 3);
    assert!(res1.more_pending);
    let res2 = net.rx_poll_napi(2, 3, |f| received.push(f.to_vec()));
    assert_eq!(res2.processed, 2);
    assert!(!res2.more_pending);
    assert_eq!(received.len(), 5);
    assert_eq!(received[4], vec![0x55, 4, 0xAA]);
}

// ---------------------------------------------------------------------------
// 6. VirtIO-GPU 2D + DRM/KMS dumb-buffer lifecycle, ioctls, PRIME, & sw fallback
// ---------------------------------------------------------------------------

#[derive(Default)]
struct MockGpuState {
    commands: Vec<u32>,
    cursor_commands: Vec<(u32, u32, u32, u32, u32)>, // (kind, res_id, x, y, hot_x)
    resources: BTreeMap<u32, (u32, u32)>,
    attached: BTreeMap<u32, usize>,
    active_scanout: u32,
    set_scanout_calls: usize,
    flushes: usize,
    unrefs: Vec<u32>,
}

fn make_mock_gpu_transport(w: u32, h: u32) -> (Arc<MockVirtioTransport>, Arc<IrqSpinLock<MockGpuState>>) {
    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_GPU, 0, 2, 64, vec![0; 64]));
    let state = Arc::new(IrqSpinLock::new(MockGpuState::default()));
    let st_cb = state.clone();

    transport.set_notify_handler(Box::new(move |qidx, q, _cfg| {
        if qidx == 1 {
            // cursorq: single readable VirtioGpuUpdateCursor descriptor, no response.
            while let Some(head) = q.pop_avail() {
                let chain = q.read_chain(head);
                let req = unsafe {
                    core::ptr::read_volatile(chain[0].addr as *const crate::virtio::gpu::VirtioGpuUpdateCursor)
                };
                st_cb.lock().cursor_commands.push((
                    req.hdr.kind,
                    req.resource_id,
                    req.pos.x,
                    req.pos.y,
                    req.hot_x,
                ));
                q.push_used(head, 0);
            }
            return;
        }
        if qidx != 0 {
            return;
        }
        while let Some(head) = q.pop_avail() {
            let chain = q.read_chain(head);
            let hdr = unsafe { core::ptr::read_volatile(chain[0].addr as *const VirtioGpuCtrlHdr) };
            let resp_desc = *chain.last().unwrap();
            let mut st = st_cb.lock();
            st.commands.push(hdr.kind);

            match hdr.kind {
                VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
                    let mut resp = VirtioGpuRespDisplayInfo::default();
                    resp.hdr.kind = VIRTIO_GPU_RESP_OK_DISPLAY_INFO;
                    resp.pmodes[0] = VirtioGpuDisplayOne {
                        r: VirtioGpuRect {
                            x: 0,
                            y: 0,
                            width: w,
                            height: h,
                        },
                        enabled: 1,
                        flags: 0,
                    };
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuRespDisplayInfo,
                            resp,
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuRespDisplayInfo>() as u32);
                }
                VIRTIO_GPU_CMD_RESOURCE_CREATE_2D => {
                    let req = unsafe {
                        core::ptr::read_volatile(chain[0].addr as *const VirtioGpuResourceCreate2d)
                    };
                    st.resources.insert(req.resource_id, (req.width, req.height));
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuCtrlHdr,
                            VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_NODATA),
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuCtrlHdr>() as u32);
                }
                VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING => {
                    let req = unsafe {
                        core::ptr::read_volatile(
                            chain[0].addr as *const VirtioGpuResourceAttachBacking,
                        )
                    };
                    st.attached.insert(req.resource_id, req.nr_entries as usize);
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuCtrlHdr,
                            VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_NODATA),
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuCtrlHdr>() as u32);
                }
                VIRTIO_GPU_CMD_SET_SCANOUT => {
                    let req = unsafe {
                        core::ptr::read_volatile(chain[0].addr as *const VirtioGpuSetScanout)
                    };
                    st.active_scanout = req.resource_id;
                    st.set_scanout_calls += 1;
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuCtrlHdr,
                            VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_NODATA),
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuCtrlHdr>() as u32);
                }
                VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D => {
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuCtrlHdr,
                            VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_NODATA),
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuCtrlHdr>() as u32);
                }
                VIRTIO_GPU_CMD_RESOURCE_FLUSH => {
                    st.flushes += 1;
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuCtrlHdr,
                            VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_NODATA),
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuCtrlHdr>() as u32);
                }
                VIRTIO_GPU_CMD_RESOURCE_UNREF => {
                    let req = unsafe {
                        core::ptr::read_volatile(chain[0].addr as *const VirtioGpuResourceUnref)
                    };
                    st.resources.remove(&req.resource_id);
                    st.unrefs.push(req.resource_id);
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuCtrlHdr,
                            VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_NODATA),
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuCtrlHdr>() as u32);
                }
                _ => {
                    unsafe {
                        core::ptr::write_volatile(
                            resp_desc.addr as *mut VirtioGpuCtrlHdr,
                            VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_ERR_UNSPEC),
                        );
                    }
                    q.push_used(head, size_of::<VirtioGpuCtrlHdr>() as u32);
                }
            }
        }
    }));

    (transport, state)
}

#[test]
fn test_virtio_gpu_2d_and_drm_kms_dumb_buffer_lifecycle_and_prime() {
    let (gpu_t, gpu_st) = make_mock_gpu_transport(800, 600);
    let gpu = Arc::new(VirtioGpu::new("virtio-gpu0", gpu_t).expect("virtio-gpu init"));
    assert_eq!(gpu.display_info().width, 800);
    assert_eq!(gpu.display_info().height, 600);
    assert!(gpu.fb_ptr().is_some());
    assert_eq!(gpu.flush_rect(0, 0, 100, 100), Ok(()));

    let drm = DrmDevice::new(0, gpu.clone());

    // 1. DRM_IOCTL_VERSION
    let mut name_buf = [0u8; 32];
    let mut date_buf = [0u8; 16];
    let mut desc_buf = [0u8; 64];
    let mut ver = DrmVersion {
        name_len: name_buf.len(),
        name: name_buf.as_mut_ptr() as usize,
        date_len: date_buf.len(),
        date: date_buf.as_mut_ptr() as usize,
        desc_len: desc_buf.len(),
        desc: desc_buf.as_mut_ptr() as usize,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_VERSION, &mut ver as *mut _ as usize).expect("VERSION");
    assert_eq!(ver.version_major, 1);
    assert_eq!(&name_buf[..ver.name_len], b"virtio_gpu");

    // 2. DRM_IOCTL_GET_CAP
    let mut cap = DrmGetCap {
        capability: DRM_CAP_DUMB_BUFFER,
        value: 0,
    };
    drm.ioctl(DRM_IOCTL_GET_CAP, &mut cap as *mut _ as usize).expect("GET_CAP");
    assert_eq!(cap.value, 1);
    cap = DrmGetCap {
        capability: DRM_CAP_PRIME,
        value: 0,
    };
    drm.ioctl(DRM_IOCTL_GET_CAP, &mut cap as *mut _ as usize).expect("GET_CAP PRIME");
    assert_eq!(cap.value, DRM_PRIME_CAP_IMPORT | DRM_PRIME_CAP_EXPORT);

    // 3. MODE_GETRESOURCES -> GETCONNECTOR -> GETENCODER -> GETCRTC
    let mut crtcs = [0u32; 4];
    let mut conns = [0u32; 4];
    let mut encs = [0u32; 4];
    let mut res = DrmModeCardRes {
        crtc_id_ptr: crtcs.as_mut_ptr() as u64,
        connector_id_ptr: conns.as_mut_ptr() as u64,
        encoder_id_ptr: encs.as_mut_ptr() as u64,
        count_crtcs: 4,
        count_connectors: 4,
        count_encoders: 4,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_GETRESOURCES, &mut res as *mut _ as usize).expect("GETRESOURCES");
    assert_eq!(res.count_crtcs, 1);
    assert_eq!(crtcs[0], DRM_CRTC_ID);
    assert_eq!(conns[0], DRM_CONNECTOR_ID);
    assert_eq!(encs[0], DRM_ENCODER_ID);

    let mut modes = [DrmModeModeInfo::default(); 2];
    let mut conn = DrmModeGetConnector {
        connector_id: DRM_CONNECTOR_ID,
        modes_ptr: modes.as_mut_ptr() as u64,
        count_modes: 2,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_GETCONNECTOR, &mut conn as *mut _ as usize).expect("GETCONNECTOR");
    assert_eq!(conn.connection, DRM_MODE_CONNECTED);
    assert_eq!(conn.count_modes, 1);
    assert_eq!(modes[0].hdisplay, 800);
    assert_eq!(modes[0].vdisplay, 600);

    let mut enc = DrmModeGetEncoder {
        encoder_id: DRM_ENCODER_ID,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_GETENCODER, &mut enc as *mut _ as usize).expect("GETENCODER");
    assert_eq!(enc.crtc_id, DRM_CRTC_ID);

    // 4. CREATE_DUMB -> MAP_DUMB -> mmap_frame -> write pixels
    let mut dumb = DrmModeCreateDumb {
        width: 128,
        height: 64,
        bpp: 32,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize).expect("CREATE_DUMB");
    assert_ne!(dumb.handle, 0);
    assert!(dumb.pitch >= 128 * 4);
    assert_eq!(dumb.size as usize % PAGE_SIZE, 0);

    let mut map = DrmModeMapDumb {
        handle: dumb.handle,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_MAP_DUMB, &mut map as *mut _ as usize).expect("MAP_DUMB");
    assert_eq!(map.offset % PAGE_SIZE as u64, 0);

    let page0 = drm.mmap_frame(map.offset / PAGE_SIZE as u64).expect("mmap_frame");
    unsafe {
        core::ptr::write_volatile(page0.pa().as_u64() as *mut u32, 0x00FF_8844);
    }

    // 5. PRIME_HANDLE_TO_FD -> PRIME_FD_TO_HANDLE shares exact backing page
    init_test_fd_hooks();
    let mut exp = DrmPrimeHandle {
        handle: dumb.handle,
        flags: 0,
        fd: -1,
    };
    drm.ioctl(DRM_IOCTL_PRIME_HANDLE_TO_FD, &mut exp as *mut _ as usize)
        .expect("PRIME_HANDLE_TO_FD");
    assert!(exp.fd >= 0);

    let mut imp = DrmPrimeHandle {
        handle: 0,
        flags: 0,
        fd: exp.fd,
    };
    drm.ioctl(DRM_IOCTL_PRIME_FD_TO_HANDLE, &mut imp as *mut _ as usize)
        .expect("PRIME_FD_TO_HANDLE");
    assert_eq!(imp.handle, dumb.handle);

    let prime_file = drm.export_prime_file(dumb.handle, OpenFlags::O_RDWR).expect("export_prime_file");
    let mut pixel = [0u8; 4];
    prime_file.read(&mut pixel).expect("prime read");
    assert_eq!(u32::from_le_bytes(pixel), 0x00FF_8844);

    // 6. ADDFB & ADDFB2 -> SETCRTC -> DIRTYFB -> PAGE_FLIP (+ vblank event read/poll)
    let mut fb1 = DrmModeFbCmd {
        width: 128,
        height: 64,
        pitch: dumb.pitch,
        bpp: 32,
        depth: 24,
        handle: dumb.handle,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_ADDFB, &mut fb1 as *mut _ as usize).expect("ADDFB");
    assert_ne!(fb1.fb_id, 0);

    let mut fb2 = DrmModeFbCmd2 {
        width: 128,
        height: 64,
        pixel_format: DRM_FORMAT_XRGB8888,
        handles: [dumb.handle, 0, 0, 0],
        pitches: [dumb.pitch, 0, 0, 0],
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb2 as *mut _ as usize).expect("ADDFB2");
    assert_ne!(fb2.fb_id, fb1.fb_id);

    let set_crtc = DrmModeCrtc {
        crtc_id: DRM_CRTC_ID,
        fb_id: fb1.fb_id,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_SETCRTC, &set_crtc as *const _ as usize).expect("SETCRTC");

    let mut get_crtc = DrmModeCrtc {
        crtc_id: DRM_CRTC_ID,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_GETCRTC, &mut get_crtc as *mut _ as usize).expect("GETCRTC");
    assert_eq!(get_crtc.fb_id, fb1.fb_id);

    let clips = [DrmClipRect {
        x1: 0,
        y1: 0,
        x2: 64,
        y2: 32,
    }];
    let dirty = DrmModeFbDirtyCmd {
        fb_id: fb1.fb_id,
        num_clips: 1,
        clips_ptr: clips.as_ptr() as u64,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_DIRTYFB, &dirty as *const _ as usize).expect("DIRTYFB");

    let flip = DrmModeCrtcPageFlip {
        crtc_id: DRM_CRTC_ID,
        fb_id: fb2.fb_id,
        flags: DRM_MODE_PAGE_FLIP_EVENT,
        reserved: 0,
        user_data: 0xDEAD_BEEF_CAFE_1234,
    };
    drm.ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip as *const _ as usize).expect("PAGE_FLIP");
    assert!(drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

    let mut ev_raw = [0u8; size_of::<DrmEventVblank>()];
    assert_eq!(drm.read(&mut ev_raw), Ok(size_of::<DrmEventVblank>()));
    let ev = unsafe { core::ptr::read_unaligned(ev_raw.as_ptr() as *const DrmEventVblank) };
    assert_eq!(ev.kind, DRM_EVENT_FLIP_COMPLETE);
    assert_eq!(ev.user_data, 0xDEAD_BEEF_CAFE_1234);
    assert_eq!(ev.crtc_id, DRM_CRTC_ID);

    // 7. RMFB + DESTROY_DUMB + explicit second dumb buffer verify RESOURCE_UNREF on VirtIO-GPU.
    let mut dumb2 = DrmModeCreateDumb {
        width: 32,
        height: 32,
        bpp: 32,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb2 as *mut _ as usize)
        .expect("CREATE_DUMB 2");
    let res2 = drm.get_dumb_buffer(dumb2.handle).unwrap().resource_id;
    let destroy2 = DrmModeDestroyDumb { handle: dumb2.handle };
    drm.ioctl(DRM_IOCTL_MODE_DESTROY_DUMB, &destroy2 as *const _ as usize)
        .expect("DESTROY_DUMB 2");
    assert!(gpu_st.lock().unrefs.contains(&res2));

    drop(prime_file);
    drm.ioctl(DRM_IOCTL_MODE_RMFB, &fb1.fb_id as *const _ as usize).expect("RMFB 1");
    drm.ioctl(DRM_IOCTL_MODE_RMFB, &fb2.fb_id as *const _ as usize).expect("RMFB 2");
    let destroy = DrmModeDestroyDumb { handle: dumb.handle };
    drm.ioctl(DRM_IOCTL_MODE_DESTROY_DUMB, &destroy as *const _ as usize)
        .expect("DESTROY_DUMB");
    // Ensure GPU backend received every VirtIO-GPU 2D command including RESOURCE_UNREF.
    assert!(gpu_st.lock().commands.contains(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO));
    assert!(gpu_st.lock().commands.contains(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D));
    assert!(gpu_st.lock().commands.contains(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING));
    assert!(gpu_st.lock().commands.contains(&VIRTIO_GPU_CMD_SET_SCANOUT));
    assert!(gpu_st.lock().commands.contains(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D));
    assert!(gpu_st.lock().commands.contains(&VIRTIO_GPU_CMD_RESOURCE_FLUSH));
    assert!(gpu_st.lock().commands.contains(&VIRTIO_GPU_CMD_RESOURCE_UNREF));

    // Headless SoftwareDisplayBackend DRM lifecycle (verifying RESOURCE_UNREF on drop!).
    let sw = Arc::new(SoftwareDisplayBackend::new(640, 480).expect("sw display"));
    let sw_drm = DrmDevice::new(1, sw.clone());
    let mut d = DrmModeCreateDumb {
        width: 64,
        height: 64,
        bpp: 32,
        ..Default::default()
    };
    sw_drm
        .ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut d as *mut _ as usize)
        .expect("sw create dumb");
    assert_eq!(sw.resource_count(), 1);
    let dest = DrmModeDestroyDumb { handle: d.handle };
    sw_drm
        .ioctl(DRM_IOCTL_MODE_DESTROY_DUMB, &dest as *const _ as usize)
        .expect("sw destroy dumb");
    assert_eq!(sw.resource_count(), 0);
}

// ---------------------------------------------------------------------------
// 7. VirtIO-Input + evdev 24-byte ring, poll readiness, and EVIOC* ioctls
// ---------------------------------------------------------------------------

#[test]
fn test_virtio_input_and_evdev_ring_and_ioctls() {
    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_INPUT, 0, 2, 64, vec![0; 136]));
    transport.set_cfg_write_handler(Box::new(|offset, _val, cfg| {
        if offset != 1 {
            return;
        }
        let select = cfg[0];
        let subsel = cfg[1];
        cfg[2] = 0;
        cfg[8..].fill(0);
        match select {
            VIRTIO_INPUT_CFG_ID_NAME => {
                let name = b"Mock VirtIO Tablet";
                cfg[2] = name.len() as u8;
                cfg[8..8 + name.len()].copy_from_slice(name);
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS => {
                cfg[2] = 8;
                cfg[8..10].copy_from_slice(&BUS_VIRTIO.to_le_bytes());
                cfg[10..12].copy_from_slice(&0x1AF4u16.to_le_bytes());
                cfg[12..14].copy_from_slice(&0x0018u16.to_le_bytes());
                cfg[14..16].copy_from_slice(&0x0002u16.to_le_bytes());
            }
            VIRTIO_INPUT_CFG_EV_BITS => match subsel as u16 {
                EV_KEY => {
                    cfg[2] = 48;
                    cfg[8 + (KEY_A as usize) / 8] |= 1 << (KEY_A % 8);
                    cfg[8 + (BTN_LEFT as usize) / 8] |= 1 << (BTN_LEFT % 8);
                }
                EV_REL => {
                    cfg[2] = 2;
                    cfg[8] = (1 << REL_X) | (1 << REL_Y);
                }
                EV_ABS => {
                    cfg[2] = 2;
                    cfg[8] = (1 << ABS_X) | (1 << ABS_Y);
                }
                _ => {}
            },
            VIRTIO_INPUT_CFG_ABS_INFO => {
                cfg[2] = 20;
                cfg[8..12].copy_from_slice(&0i32.to_le_bytes()); // min
                cfg[12..16].copy_from_slice(&32767i32.to_le_bytes()); // max
                cfg[16..20].copy_from_slice(&0i32.to_le_bytes()); // fuzz
                cfg[20..24].copy_from_slice(&0i32.to_le_bytes()); // flat
                cfg[24..28].copy_from_slice(&100i32.to_le_bytes()); // res
            }
            _ => {}
        }
    }));

    let vinput = VirtioInput::new(0, transport.clone()).expect("virtio-input init");
    let evdev = vinput.evdev();

    // Check EVIOCGVERSION, EVIOCGID, EVIOCGNAME, EVIOCGBIT, EVIOCGABS.
    let mut ver = 0i32;
    evdev.ioctl(EVIOCGVERSION, &mut ver as *mut _ as usize).expect("EVIOCGVERSION");
    assert_eq!(ver, EV_VERSION);

    let mut id = InputId::default();
    evdev.ioctl(EVIOCGID, &mut id as *mut _ as usize).expect("EVIOCGID");
    assert_eq!(id.vendor, 0x1AF4);
    assert_eq!(id.product, 0x0018);

    let mut name = [0u8; 64];
    let nlen = evdev
        .ioctl(eviocgname(name.len()), name.as_mut_ptr() as usize)
        .expect("EVIOCGNAME");
    assert_eq!(&name[..nlen - 1], b"Mock VirtIO Tablet");

    let mut ev_bits = [0u8; 4];
    evdev
        .ioctl(eviocgbit(0, ev_bits.len()), ev_bits.as_mut_ptr() as usize)
        .expect("EVIOCGBIT(0)");
    assert_ne!(ev_bits[0] & (1 << EV_KEY), 0);
    assert_ne!(ev_bits[0] & (1 << EV_ABS), 0);

    let mut abs_x = InputAbsInfo::default();
    evdev
        .ioctl(eviocgabs(ABS_X as u32), &mut abs_x as *mut _ as usize)
        .expect("EVIOCGABS(ABS_X)");
    assert_eq!(abs_x.minimum, 0);
    assert_eq!(abs_x.maximum, 32767);
    assert_eq!(abs_x.resolution, 100);

    // Initially empty -> poll has no POLLIN, read returns EAGAIN.
    assert!(!evdev.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
    let mut raw_buf = [0u8; 48];
    assert_eq!(evdev.read(&mut raw_buf), Err(Errno::EAGAIN));
    assert_eq!(evdev.read(&mut [0u8; 16]), Err(Errno::EINVAL));

    // Inject 2 VirtIO-Input events (KEY_A press + SYN_REPORT) into eventq.
    let hw_events = [
        VirtioInputEvent {
            kind: EV_KEY,
            code: KEY_A,
            value: 1,
        },
        VirtioInputEvent {
            kind: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        },
    ];
    transport.with_queue(0, |r| {
        for ev in hw_events {
            let head = r.pop_avail().expect("pre-posted input slot");
            let d = r.read_chain(head)[0];
            unsafe {
                core::ptr::write_volatile(d.addr as *mut VirtioInputEvent, ev);
            }
            r.push_used(head, size_of::<VirtioInputEvent>() as u32);
        }
    });

    // Poll automatically drains hardware queue and signals POLLIN!
    assert!(evdev.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
    let n = evdev.read(&mut raw_buf).expect("evdev read");
    assert_eq!(n, 48);
    let e0 = unsafe { core::ptr::read_unaligned(raw_buf.as_ptr() as *const InputEvent) };
    let e1 = unsafe { core::ptr::read_unaligned(raw_buf.as_ptr().add(24) as *const InputEvent) };
    assert_eq!((e0.kind, e0.code, e0.value), (EV_KEY, KEY_A, 1));
    assert_eq!((e1.kind, e1.code, e1.value), (EV_SYN, SYN_REPORT, 0));
    assert!(!vinput.has_events());
}

// ---------------------------------------------------------------------------
// 8. Serial Console TTY line discipline & `/dev/ptmx` + `/dev/pts/N` PTY pair
// ---------------------------------------------------------------------------

#[test]
fn test_tty_line_discipline_serial_console_and_pty_pair() {
    // --- Serial Console TTY ---
    let tty = SerialConsoleTty::new("ttyS0");
    tty.enable_tx_capture();
    assert_eq!(CharDevice::name(&tty), "ttyS0");

    // Verify TCGETS / TIOCGWINSZ / TIOCGPGRP / TIOCSPGRP.
    let mut term = Termios::default();
    FileOps::ioctl(&tty, TCGETS, &mut term as *mut _ as usize).expect("TCGETS");
    assert!(term.is_canonical());
    assert!(term.is_echo());

    let mut ws = Winsize::default();
    FileOps::ioctl(&tty, TIOCGWINSZ, &mut ws as *mut _ as usize).expect("TIOCGWINSZ");
    assert_eq!((ws.ws_row, ws.ws_col), (24, 80));

    let new_pgrp: i32 = 42;
    FileOps::ioctl(&tty, TIOCSPGRP, &new_pgrp as *const _ as usize).expect("TIOCSPGRP");
    let mut got_pgrp: i32 = 0;
    FileOps::ioctl(&tty, TIOCGPGRP, &mut got_pgrp as *mut _ as usize).expect("TIOCGPGRP");
    assert_eq!(got_pgrp, 42);

    // Canonical mode: typing "helx<BS>lo\r" edits to "hello\n" and echoes with "\r\n".
    tty.push_rx_bytes(b"helx\x7flo");
    let mut buf = [0u8; 64];
    // Not readable until newline in canonical mode.
    assert_eq!(FileOps::read(&tty, &mut buf), Err(Errno::EAGAIN));
    tty.push_rx_byte(b'\r'); // ICRNL translates \r -> \n
    assert!(FileOps::poll(&tty, PollEvents::POLLIN).contains(PollEvents::POLLIN));
    let n = FileOps::read(&tty, &mut buf).expect("canonical read");
    assert_eq!(&buf[..n], b"hello\n");
    let echoed = tty.take_tx_capture();
    assert_eq!(echoed, b"helx\x08 \x08lo\r\n");

    // Ctrl-C generates SIGINT and flushes pending edit line.
    tty.push_rx_bytes(b"abort-me");
    tty.push_rx_byte(0x03); // Ctrl-C
    assert_eq!(tty.take_last_signal(), sig::SIGINT);
    assert_eq!(FileOps::read(&tty, &mut buf), Err(Errno::EAGAIN));
    let sig_echo = tty.take_tx_capture();
    assert!(sig_echo.ends_with(b"^C\r\n"));

    // Switch to raw mode via TCSETS: bytes arrive immediately with no echo and literal Ctrl-C.
    term.make_raw();
    FileOps::ioctl(&tty, TCSETS, &term as *const _ as usize).expect("TCSETS raw");
    tty.push_rx_bytes(b"raw\x03");
    assert_eq!(tty.take_last_signal(), 0);
    assert!(tty.take_tx_capture().is_empty());
    let n = FileOps::read(&tty, &mut buf).expect("raw read");
    assert_eq!(&buf[..n], b"raw\x03");

    // --- PTY Pair (/dev/ptmx <-> /dev/pts/N) ---
    let master = PtyRegistry::global()
        .open_ptmx(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK)
        .expect("open_ptmx");
    let mut pty_id: u32 = u32::MAX;
    master
        .ioctl(TIOCGPTN, &mut pty_id as *mut _ as usize)
        .expect("TIOCGPTN");
    assert_eq!(pty_id, master.pty_id());

    // Slave starts locked until TIOCSPTLCK(0).
    assert!(PtyRegistry::global()
        .open_slave(pty_id, OpenFlags::O_RDWR)
        .is_err());
    let unlock: i32 = 0;
    master
        .ioctl(TIOCSPTLCK, &unlock as *const _ as usize)
        .expect("TIOCSPTLCK(0)");
    let slave = PtyRegistry::global()
        .open_slave(pty_id, OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK)
        .expect("open_slave");

    // Master writes canonical line -> slave reads line, master receives echo.
    master.write(b"ping\n").expect("master write");
    assert!(slave.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
    let sn = slave.read(&mut buf).expect("slave read");
    assert_eq!(&buf[..sn], b"ping\n");
    let mn = master.read(&mut buf).expect("master echo read");
    assert_eq!(&buf[..mn], b"ping\r\n");

    // Slave writes output -> master receives ONLCR-translated output.
    slave.write(b"pong\n").expect("slave write");
    let mn2 = master.read(&mut buf).expect("master read");
    assert_eq!(&buf[..mn2], b"pong\r\n");

    // Master Ctrl-C delivers SIGINT on the PTY pair.
    master.write(&[0x03]).expect("master ctrl-c");
    assert_eq!(slave.pair().take_last_signal(), sig::SIGINT);

    // Master TIOCSWINSZ updates winsize visible from slave and delivers SIGWINCH.
    let ws2 = Winsize {
        ws_row: 50,
        ws_col: 132,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    master
        .ioctl(TIOCSWINSZ, &ws2 as *const _ as usize)
        .expect("TIOCSWINSZ");
    assert_eq!(slave.pair().take_last_signal(), sig::SIGWINCH);
    let mut slave_ws = Winsize::default();
    slave
        .ioctl(TIOCGWINSZ, &mut slave_ws as *mut _ as usize)
        .expect("slave TIOCGWINSZ");
    assert_eq!(slave_ws, ws2);

    // Closing master causes EOF + POLLHUP on slave.
    drop(master);
    assert!(slave.poll(PollEvents::POLLIN).contains(PollEvents::POLLHUP));
    assert_eq!(slave.read(&mut buf), Ok(0));
}

#[test]
fn test_driver_smoke_counters_and_registry_accessors() {
    // Verify software DRM card & PTY open helpers work cleanly standalone.
    let card = crate::open_drm_card(0).expect("drm card0");
    let st = card.stat().expect("stat");
    assert_eq!(st.st_rdev >> 8, 226);

    let ptmx = crate::open_ptmx(OpenFlags::O_RDWR).expect("ptmx");
    let mut n = 0u32;
    ptmx.ioctl(TIOCGPTN, &mut n as *mut _ as usize).expect("gptn");
    assert!(crate::list_pts_ids().contains(&n));
    let _ = AtomicUsize::new(0);
}

#[test]
fn test_audit_49_regressions() {
    // 1. EVIOCGRAB takes a direct scalar (`1` / `0`), never dereferencing `arg` as a pointer.
    let evdev = EvdevDevice::new_keyboard(0, "Grab Test Kbd");
    assert_eq!(evdev.ioctl(EVIOCGRAB, 1), Ok(0));
    assert_eq!(evdev.ioctl(EVIOCGRAB, 0), Ok(0));

    // 2. PCI capability at ptr >= 0xEC / 0xF0 must not overflow u8 offset arithmetic.
    let bus = MockPciBus::new();
    let bdf = PciBdf::new(0, 2, 0);
    let mut cfg = MockPciDeviceCfg::new(VIRTIO_PCI_VENDOR_ID, 0x1042, 0, false);
    cfg.set_bar32(0, 0xFE10_0000, 0x4000);
    cfg.regs[PCI_REG_CAP_PTR as usize] = 0xC0;
    cfg.write_virtio_cap(0xC0, 0xD0, VIRTIO_PCI_CAP_COMMON_CFG, 0, 0x0000, 0x1000, None);
    cfg.write_virtio_cap(0xD0, 0xEC, VIRTIO_PCI_CAP_ISR_CFG, 0, 0x1000, 0x1000, None);
    // 20-byte NOTIFY_CFG at 0xEC..0x100 (0xEC + 16 = 0xFC, fits in 256B config space).
    cfg.write_virtio_cap(0xEC, 0x00, VIRTIO_PCI_CAP_NOTIFY_CFG, 0, 0x2000, 0x1000, Some(4));
    bus.insert(bdf, cfg);
    let devs = scan_bus_range(&bus, 0, 0, None);
    assert_eq!(devs.len(), 1);
    let caps = devs[0].virtio_caps.expect("caps at 0xEC must parse cleanly");
    assert_eq!(caps.notify_off_multiplier, 4);

    // Truncated cap at 0xF4 (0xF4 + 16 = 0x104 > 256) must be ignored cleanly without overflow.
    let bus2 = MockPciBus::new();
    let mut cfg2 = MockPciDeviceCfg::new(VIRTIO_PCI_VENDOR_ID, 0x1042, 0, false);
    cfg2.set_bar32(0, 0xFE20_0000, 0x4000);
    cfg2.regs[PCI_REG_CAP_PTR as usize] = 0xF4;
    cfg2.regs[0xF4] = PCI_CAP_ID_VNDR;
    cfg2.regs[0xF5] = 0;
    cfg2.regs[0xF6] = 20;
    cfg2.regs[0xF7] = VIRTIO_PCI_CAP_NOTIFY_CFG;
    bus2.insert(bdf, cfg2);
    let devs2 = scan_bus_range(&bus2, 0, 0, None);
    assert!(devs2[0].virtio_caps.is_none());

    // 3. VirtioPciTransport notify_queue must not overflow when notify_off * mult saturates u32::MAX.
    let mut common = vec![0u8; 64];
    let notify = vec![0u8; 64];
    let isr = vec![0u8; 4];
    common[0x12..0x14].copy_from_slice(&1u16.to_le_bytes());
    common[0x18..0x1A].copy_from_slice(&16u16.to_le_bytes());
    common[0x1E..0x20].copy_from_slice(&0xFFFFu16.to_le_bytes());
    let pci_t = VirtioPciTransport::from_virt_addrs(
        VIRTIO_DEV_BLK,
        0x1AF4,
        VirtAddr::from_ptr(common.as_ptr()),
        VirtAddr::from_ptr(notify.as_ptr()),
        64,
        u32::MAX, // saturating_mul produces u32::MAX
        VirtAddr::from_ptr(isr.as_ptr()),
        None,
        0,
    );
    pci_t
        .setup_queue(0, 16, PhysAddr::new(0x1000), PhysAddr::new(0x2000), PhysAddr::new(0x3000))
        .expect("setup");
    pci_t.notify_queue(0); // must not overflow or write OOB

    // 4. VirtQueue::pop_used safely ignores out-of-range device `used.id` entries.
    let t_vq = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_BLK, 0, 1, 16, vec![0; 64]));
    let mut vq = VirtQueue::new(t_vq.as_ref(), 0, 16).expect("vq");
    let dma = DmaBuffer::alloc_zeroed(PAGE_SIZE).unwrap();
    let head = vq
        .submit_chain(&[DescBuf::writable(dma.pa_at(0), 64)])
        .expect("submit");
    t_vq.with_queue(0, |r| {
        let ah = r.pop_avail().unwrap();
        assert_eq!(ah, head);
        // Inject a corrupt out-of-bounds id before the valid completion.
        r.push_used(999, 123);
        r.push_used(ah, 64);
    });
    assert_eq!(vq.pop_used(), Some((head, 64)));
    assert_eq!(vq.pop_used(), None);
    assert_eq!(vq.num_free(), 16);

    // 5. Large VirtIO-GPU attach_backing (> 256 scatter-gather entries -> > 4 KiB external DMA path).
    let (gpu_t, gpu_st) = make_mock_gpu_transport(256, 256);
    let gpu = VirtioGpu::new("virtio-gpu-sg", gpu_t).expect("gpu");
    let big_res = gpu.alloc_resource_id();
    gpu.create_resource_2d(big_res, VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM, 512, 512)
        .expect("create big 2d");
    let many_entries: Vec<VirtioGpuMemEntry> = (0..300u64)
        .map(|i| VirtioGpuMemEntry {
            addr: 0x1000_0000 + i * PAGE_SIZE as u64,
            length: PAGE_SIZE as u32,
            padding: 0,
        })
        .collect();
    gpu.attach_backing(big_res, &many_entries)
        .expect("large scatter-gather attach_backing");
    assert_eq!(gpu_st.lock().attached.get(&big_res), Some(&300));
    gpu.resource_unref(big_res).expect("unref big");
}

// ---------------------------------------------------------------------------
// Phase 3: 4-CPU SMP VirtIO-Blk MQ, VirtIO-Net MQ/SLIRP, & DRM PRIME E2E
// ---------------------------------------------------------------------------

#[test]
fn test_phase3_virtio_blk_4cpu_smp_stress() {
    let (transport, _disk, flushes) = make_mock_blk_transport(512, 4, false);
    let blk = Arc::new(VirtioBlk::new("vda", transport).expect("4q virtio-blk"));
    assert_eq!(blk.num_queues(), 4);

    // Spawn 4 concurrent threads exercising queues 0..4 on disjoint LBA ranges.
    let mut handles = Vec::new();
    for cpu in 0..4usize {
        let dev = blk.clone();
        handles.push(std::thread::spawn(move || {
            let base_lba = (cpu as u64) * 64;
            let mut read_buf = [0u8; 1024];
            for iter in 0..50u8 {
                let lba = base_lba + ((iter as u64) % 30) * 2;
                let mut write_buf = [0u8; 1024];
                for (i, b) in write_buf.iter_mut().enumerate() {
                    *b = ((cpu as u8) << 6) ^ iter.wrapping_add(i as u8);
                }
                assert_eq!(dev.write_blocks_on_queue(cpu, lba, &write_buf), Ok(1024));
                assert_eq!(dev.read_blocks_on_queue(cpu, lba, &mut read_buf), Ok(1024));
                assert_eq!(read_buf, write_buf);
            }
            assert_eq!(dev.flush(), Ok(()));
        }));
    }

    for h in handles {
        h.join().expect("smp blk thread ok");
    }

    // Every hardware queue handled exactly 100 ops (50 writes + 50 reads).
    for q in 0..4usize {
        assert_eq!(blk.queue_io_count(q), 100);
    }
    assert_eq!(flushes.load(Ordering::Relaxed), 4);
}

#[test]
fn test_phase3_virtio_net_mq_rx_all_queues_slirp_csum_and_fallback() {
    let mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    let max_pairs = 4u16;
    let mut cfg = vec![0u8; 32];
    cfg[0..6].copy_from_slice(&mac);
    cfg[6..8].copy_from_slice(&VIRTIO_NET_S_LINK_UP.to_le_bytes());
    cfg[8..10].copy_from_slice(&max_pairs.to_le_bytes());
    cfg[10..12].copy_from_slice(&1500u16.to_le_bytes());

    // Device offers BOTH CSUM and GUEST_CSUM (as QEMU SLIRP/virtio-net does).
    let feats = VIRTIO_NET_F_CSUM
        | VIRTIO_NET_F_GUEST_CSUM
        | VIRTIO_NET_F_MAC
        | VIRTIO_NET_F_STATUS
        | VIRTIO_NET_F_MTU
        | VIRTIO_NET_F_CTRL_VQ
        | VIRTIO_NET_F_MQ;
    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_NET, feats, 9, 64, cfg.clone()));

    let tx_count = Arc::new(AtomicUsize::new(0));
    let tx_cb = tx_count.clone();
    transport.set_notify_handler(Box::new(move |qidx, q, _cfg| {
        if qidx == 8 {
            while let Some(head) = q.pop_avail() {
                let chain = q.read_chain(head);
                let ack_ptr = chain.last().unwrap().addr as *mut u8;
                unsafe { core::ptr::write_volatile(ack_ptr, VIRTIO_NET_OK) };
                q.push_used(head, 1);
            }
        } else if qidx % 2 == 1 {
            while let Some(head) = q.pop_avail() {
                tx_cb.fetch_add(1, Ordering::Relaxed);
                q.push_used(head, 0);
            }
        }
    }));

    let net = Arc::new(VirtioNet::new("eth0", transport.clone()).expect("4-pair virtio-net"));
    assert_eq!(net.num_queues(), 4);
    assert!(net.is_mq_enabled());
    // SLIRP checksum safety: TX CSUM accepted, RX GUEST_CSUM intentionally NOT accepted!
    assert_ne!(net.features() & VIRTIO_NET_F_CSUM, 0);
    assert_eq!(net.features() & VIRTIO_NET_F_GUEST_CSUM, 0);

    // Inject frames onto RX queues 0, 1, 2, 3 and verify calling `rx_poll(0, ...)` drains ALL of them!
    let inject = |pair: usize, msg: &[u8]| {
        transport.with_queue((pair * 2) as u16, |r| {
            let head = r.pop_avail().expect("pre-posted rx");
            let d = r.read_chain(head)[0];
            let hdr_sz = size_of::<VirtioNetHdr>();
            unsafe {
                core::ptr::write_unaligned(d.addr as *mut VirtioNetHdr, VirtioNetHdr::default());
                core::ptr::copy_nonoverlapping(
                    msg.as_ptr(),
                    (d.addr as *mut u8).add(hdr_sz),
                    msg.len(),
                );
            }
            r.push_used(head, (hdr_sz + msg.len()) as u32);
        });
    };
    inject(1, b"from-rxq1");
    inject(3, b"from-rxq3");
    inject(2, b"from-rxq2");
    inject(0, b"from-rxq0");

    let mut drained = Vec::new();
    let mut rx_buf = [0u8; 256];
    while let Some(n) = net.rx_poll(0, &mut rx_buf).expect("rx_poll") {
        drained.push(rx_buf[..n].to_vec());
    }
    // Queue 0 polled first, then 1, 2, 3!
    assert_eq!(
        drained,
        vec![
            b"from-rxq0".to_vec(),
            b"from-rxq1".to_vec(),
            b"from-rxq2".to_vec(),
            b"from-rxq3".to_vec(),
        ]
    );

    // 4-thread concurrent SMP TX stress across all 4 TX queues.
    let mut handles = Vec::new();
    for q in 0..4usize {
        let dev = net.clone();
        handles.push(std::thread::spawn(move || {
            for i in 0..40u8 {
                dev.tx_submit(q, &[0xDE, 0xAD, q as u8, i]).expect("smp tx");
            }
        }));
    }
    for h in handles {
        h.join().expect("smp net tx ok");
    }
    assert_eq!(tx_count.load(Ordering::Relaxed), 160);

    // Verify safe downgrade to 1 queue pair when controlq rejects `MQ_VQ_PAIRS_SET`.
    let reject_t = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_NET, feats, 9, 64, cfg));
    reject_t.set_notify_handler(Box::new(|qidx, q, _cfg| {
        if qidx == 8 {
            while let Some(head) = q.pop_avail() {
                let chain = q.read_chain(head);
                let ack_ptr = chain.last().unwrap().addr as *mut u8;
                unsafe { core::ptr::write_volatile(ack_ptr, VIRTIO_NET_ERR) };
                q.push_used(head, 1);
            }
        } else if qidx == 1 {
            while let Some(head) = q.pop_avail() {
                q.push_used(head, 0);
            }
        }
    }));
    let downgraded = VirtioNet::new("eth1", reject_t).expect("downgraded net");
    assert_eq!(downgraded.num_queues(), 1);
    assert!(!downgraded.is_mq_enabled());
    downgraded.tx_submit(0, b"fallback-pkt").expect("fallback tx");
}

static TEST_FD_TABLE: IrqSpinLock<BTreeMap<i32, Arc<dyn FileOps>>> =
    IrqSpinLock::new(BTreeMap::new());
static NEXT_TEST_FD: AtomicU32 = AtomicU32::new(3);
static TEST_FD_HOOKS_ONCE: std::sync::Once = std::sync::Once::new();

fn mock_fd_get(fd: i32) -> Option<Arc<dyn FileOps>> {
    TEST_FD_TABLE.lock().get(&fd).cloned()
}
fn mock_fd_insert(file: Arc<dyn FileOps>, _cloexec: bool) -> SysResult<i32> {
    let fd = NEXT_TEST_FD.fetch_add(1, Ordering::Relaxed) as i32;
    TEST_FD_TABLE.lock().insert(fd, file);
    Ok(fd)
}
fn mock_fd_close(fd: i32) -> SysResult<()> {
    TEST_FD_TABLE.lock().remove(&fd).ok_or(Errno::EBADF)?;
    Ok(())
}

fn init_test_fd_hooks() {
    TEST_FD_HOOKS_ONCE.call_once(|| {
        r20_core::services::KernelServices::register_fd_hooks(
            mock_fd_get,
            mock_fd_insert,
            mock_fd_close,
        );
    });
}

#[test]
fn test_phase3_drm_prime_kernel_fd_hooks_map_dumb_page_flip_e2e() {
    init_test_fd_hooks();

    let (gpu_t, gpu_st) = make_mock_gpu_transport(1024, 768);
    let gpu = Arc::new(VirtioGpu::new("virtio-gpu0", gpu_t).expect("gpu"));
    let drm = DrmDevice::new(0, gpu);

    // Odd width 100x50 checks tight 4-byte aligned pitch (400B) matching QEMU VirtIO-GPU 2D.
    let mut dumb = DrmModeCreateDumb {
        width: 100,
        height: 50,
        bpp: 32,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
        .expect("CREATE_DUMB");
    assert_eq!(dumb.pitch, 400);
    let res_id = drm.get_dumb_buffer(dumb.handle).unwrap().resource_id;

    // MAP_DUMB + mmap_frame pixel write.
    let mut map = DrmModeMapDumb {
        handle: dumb.handle,
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_MAP_DUMB, &mut map as *mut _ as usize)
        .expect("MAP_DUMB");
    let frame_via_card = drm
        .mmap_frame(map.offset / PAGE_SIZE as u64)
        .expect("card mmap_frame");
    unsafe {
        core::ptr::write_volatile(frame_via_card.pa().as_u64() as *mut u32, 0xCAFE_BABE);
    }

    // PRIME_HANDLE_TO_FD routes through `KernelServices::fd_insert` (same path as `r20-abi`)!
    let mut exp = DrmPrimeHandle {
        handle: dumb.handle,
        flags: OpenFlags::O_CLOEXEC.bits(),
        fd: -1,
    };
    drm.ioctl(DRM_IOCTL_PRIME_HANDLE_TO_FD, &mut exp as *mut _ as usize)
        .expect("PRIME_HANDLE_TO_FD");
    assert!(exp.fd >= 3 && exp.fd < 1000);

    // Mmap the exported PRIME FD at offset 0 and verify exact same physical page!
    let prime_file = mock_fd_get(exp.fd).expect("fd installed in process table");
    let frame_via_prime = prime_file.mmap_frame(0).expect("prime mmap_frame(0)");
    assert_eq!(frame_via_prime.pa(), frame_via_card.pa());
    let readback = unsafe { core::ptr::read_volatile(frame_via_prime.pa().as_u64() as *const u32) };
    assert_eq!(readback, 0xCAFE_BABE);

    // PRIME_FD_TO_HANDLE resolves back cleanly via `KernelServices::fd_get`.
    let mut imp = DrmPrimeHandle {
        handle: 0,
        flags: 0,
        fd: exp.fd,
    };
    drm.ioctl(DRM_IOCTL_PRIME_FD_TO_HANDLE, &mut imp as *mut _ as usize)
        .expect("PRIME_FD_TO_HANDLE");
    assert_eq!(imp.handle, dumb.handle);

    // ADDFB2 -> SETCRTC -> PAGE_FLIP with event -> poll/read 32B vblank event.
    let mut fb = DrmModeFbCmd2 {
        width: 100,
        height: 50,
        pixel_format: DRM_FORMAT_XRGB8888,
        handles: [dumb.handle, 0, 0, 0],
        pitches: [dumb.pitch, 0, 0, 0],
        ..Default::default()
    };
    drm.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb as *mut _ as usize)
        .expect("ADDFB2");

    let flip = DrmModeCrtcPageFlip {
        crtc_id: DRM_CRTC_ID,
        fb_id: fb.fb_id,
        flags: DRM_MODE_PAGE_FLIP_EVENT,
        reserved: 0,
        user_data: 0x1122_3344_5566_7788,
    };
    drm.ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip as *const _ as usize)
        .expect("PAGE_FLIP");
    assert!(drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
    let mut raw_ev = [0u8; size_of::<DrmEventVblank>()];
    assert_eq!(drm.read(&mut raw_ev), Ok(size_of::<DrmEventVblank>()));
    let ev = unsafe { core::ptr::read_unaligned(raw_ev.as_ptr() as *const DrmEventVblank) };
    assert_eq!(ev.user_data, 0x1122_3344_5566_7788);

    // Tear down RMFB + close PRIME FD + DESTROY_DUMB -> RESOURCE_UNREF sent to VirtIO-GPU!
    drm.ioctl(DRM_IOCTL_MODE_RMFB, &fb.fb_id as *const _ as usize)
        .expect("RMFB");
    drop(prime_file);
    mock_fd_close(exp.fd).expect("close prime fd");
    let destroy = DrmModeDestroyDumb { handle: dumb.handle };
    drm.ioctl(DRM_IOCTL_MODE_DESTROY_DUMB, &destroy as *const _ as usize)
        .expect("DESTROY_DUMB");
    assert!(gpu_st.lock().unrefs.contains(&res_id));
}

// ---------------------------------------------------------------------------
// Wayland Desktop Sprint: Virtual Terminals (vt.rs) & Extended Evdev
// ---------------------------------------------------------------------------

#[test]
fn test_vt_subsystem_ioctls_modes_and_rdev() {
    use crate::vt::*;
    use r20_core::vfs_iface::makedev;

    let tty0 = open_vt(0);
    let tty1 = open_vt(1);
    let tty2 = open_vt(2);
    assert_eq!(tty0.stat().unwrap().st_rdev, makedev(4, 0));
    assert_eq!(tty1.stat().unwrap().st_rdev, makedev(4, 1));
    assert_eq!(tty2.stat().unwrap().st_rdev, makedev(4, 2));

    let vc = VtCharDevice::new(3);
    assert_eq!(vc.name(), "tty3");
    assert_eq!(vc.dev_rdev(), makedev(4, 3));

    // VT_ACTIVATE / VT_WAITACTIVE / VT_GETSTATE / VT_OPENQRY
    tty0.ioctl(VT_ACTIVATE, 1).expect("VT_ACTIVATE 1");
    tty0.ioctl(VT_WAITACTIVE, 1).expect("VT_WAITACTIVE 1");
    assert_eq!(tty0.ioctl(VT_ACTIVATE, 0), Err(Errno::EINVAL));
    assert_eq!(tty0.ioctl(VT_ACTIVATE, 99), Err(Errno::EINVAL));

    let mut vstat = VtStat::default();
    tty0.ioctl(VT_GETSTATE, &mut vstat as *mut _ as usize)
        .expect("VT_GETSTATE");
    assert_eq!(vstat.v_active, 1);
    assert_ne!(vstat.v_state & (1 << 1), 0);

    let mut qry = 0i32;
    tty0.ioctl(VT_OPENQRY, &mut qry as *mut _ as usize)
        .expect("VT_OPENQRY");
    assert!((1..=7).contains(&qry));

    // VT_GETMODE / VT_SETMODE / VT_RELDISP
    let mut vmode = VtMode::default();
    tty1.ioctl(VT_GETMODE, &mut vmode as *mut _ as usize)
        .expect("VT_GETMODE");
    assert_eq!(vmode.mode, VT_AUTO);
    let proc_mode = VtMode {
        mode: VT_PROCESS,
        waitv: 0,
        relsig: 10,
        acqsig: 12,
        frsig: 0,
    };
    tty1.ioctl(VT_SETMODE, &proc_mode as *const _ as usize)
        .expect("VT_SETMODE");
    tty1.ioctl(VT_GETMODE, &mut vmode as *mut _ as usize)
        .expect("VT_GETMODE 2");
    assert_eq!(vmode, proc_mode);
    assert_eq!(tty1.ioctl(VT_RELDISP, VT_ACKACQ), Ok(0));

    // KDGETMODE / KDSETMODE (KD_TEXT <-> KD_GRAPHICS) + tty0 alias tracks active VT!
    let mut kd = -1i32;
    tty1.ioctl(KDGETMODE, &mut kd as *mut _ as usize)
        .expect("KDGETMODE");
    assert_eq!(kd, KD_TEXT);
    tty1.ioctl(KDSETMODE, KD_GRAPHICS as usize)
        .expect("KDSETMODE graphics");
    tty0.ioctl(KDGETMODE, &mut kd as *mut _ as usize)
        .expect("tty0 KDGETMODE");
    assert_eq!(kd, KD_GRAPHICS);
    assert_eq!(tty1.ioctl(KDSETMODE, 99), Err(Errno::EINVAL));
    tty1.ioctl(KDSETMODE, KD_TEXT as usize)
        .expect("KDSETMODE text restore");

    // KDGKBMODE / KDSKBMODE
    let mut kbm = -1i32;
    tty1.ioctl(KDGKBMODE, &mut kbm as *mut _ as usize)
        .expect("KDGKBMODE");
    assert_eq!(kbm, K_XLATE);
    tty1.ioctl(KDSKBMODE, K_OFF as usize)
        .expect("KDSKBMODE K_OFF");
    tty1.ioctl(KDGKBMODE, &mut kbm as *mut _ as usize)
        .expect("KDGKBMODE 2");
    assert_eq!(kbm, K_OFF);
    tty1.ioctl(KDSKBMODE, K_UNICODE as usize)
        .expect("KDSKBMODE K_UNICODE");
    assert_eq!(tty1.ioctl(KDSKBMODE, 99), Err(Errno::EINVAL));

    // POSIX TTY ioctls on VT (`TCGETS`/`TCSETS`/`TIOCGWINSZ`/`TIOCSWINSZ`/`TIOCGPGRP`/`TIOCSPGRP`/`TIOCSCTTY`)
    assert_eq!(tty1.ioctl(TIOCSCTTY, 0), Ok(0));
    let mut term = Termios::default();
    tty1.ioctl(TCGETS, &mut term as *mut _ as usize).expect("TCGETS");
    term.make_raw();
    tty1.ioctl(TCSETS, &term as *const _ as usize).expect("TCSETS");
    let ws = Winsize {
        ws_row: 40,
        ws_col: 120,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    tty1.ioctl(TIOCSWINSZ, &ws as *const _ as usize).expect("TIOCSWINSZ");
    let mut ws_out = Winsize::default();
    tty1.ioctl(TIOCGWINSZ, &mut ws_out as *mut _ as usize)
        .expect("TIOCGWINSZ");
    assert_eq!(ws_out, ws);
    let pgrp: i32 = 77;
    tty1.ioctl(TIOCSPGRP, &pgrp as *const _ as usize).expect("TIOCSPGRP");
    let mut got_pgrp: i32 = 0;
    tty1.ioctl(TIOCGPGRP, &mut got_pgrp as *mut _ as usize)
        .expect("TIOCGPGRP");
    assert_eq!(got_pgrp, 77);

    // Switch active VT to 2 and verify VT_GETSTATE updates.
    tty0.ioctl(VT_ACTIVATE, 2).expect("VT_ACTIVATE 2");
    tty0.ioctl(VT_GETSTATE, &mut vstat as *mut _ as usize)
        .expect("VT_GETSTATE 2");
    assert_eq!(vstat.v_active, 2);
    // Restore active VT to 1.
    tty0.ioctl(VT_ACTIVATE, 1).expect("VT_ACTIVATE 1 restore");
}

#[test]
fn test_evdev_extended_ioctls_bitmaps_and_sysfs_caps() {
    use r20_core::vfs_iface::makedev;

    let kbd = Arc::new(EvdevDevice::new_keyboard(0, "R20 Keyboard"));
    let mouse = Arc::new(EvdevDevice::new_mouse(1, "R20 Mouse"));

    // Exact Linux major:minor (`13:64`, `13:65`).
    assert_eq!(kbd.stat().unwrap().st_rdev, makedev(13, 64));
    assert_eq!(mouse.stat().unwrap().st_rdev, makedev(13, 65));
    let kbd_chr = EvdevCharDevice::new(kbd.clone());
    assert_eq!(kbd_chr.dev_rdev(), makedev(13, 64));
    assert_eq!(kbd_chr.name(), "input/event0");

    // EVIOCGPHYS, EVIOCGUNIQ, EVIOCGPROP
    let mut phys = [0u8; 32];
    let plen = kbd
        .ioctl(eviocgphys(phys.len()), phys.as_mut_ptr() as usize)
        .expect("EVIOCGPHYS");
    assert_eq!(&phys[..plen - 1], b"r20/input0");

    let mut uniq = [0u8; 32];
    let ulen = kbd
        .ioctl(eviocguniq(uniq.len()), uniq.as_mut_ptr() as usize)
        .expect("EVIOCGUNIQ");
    assert_eq!(&uniq[..ulen - 1], b"r20-input-0");

    let mut mprop = [0u8; 4];
    mouse
        .ioctl(eviocgprop(mprop.len()), mprop.as_mut_ptr() as usize)
        .expect("EVIOCGPROP mouse");
    assert_ne!(mprop[0] & (1 << INPUT_PROP_POINTER), 0);

    // EVIOCGBIT complete keyboard capabilities: EV_SYN|EV_KEY|EV_MSC|EV_LED|EV_REP
    let mut ev_bits = [0u8; 4];
    kbd.ioctl(eviocgbit(0, ev_bits.len()), ev_bits.as_mut_ptr() as usize)
        .expect("kbd EVIOCGBIT(0)");
    let ev_mask = u32::from_le_bytes(ev_bits);
    assert_ne!(ev_mask & (1 << EV_SYN), 0);
    assert_ne!(ev_mask & (1 << EV_KEY), 0);
    assert_ne!(ev_mask & (1 << EV_MSC), 0);
    assert_ne!(ev_mask & (1 << EV_LED), 0);
    assert_ne!(ev_mask & (1 << EV_REP), 0);

    // EVIOCGKEY tracks live pressed/released key state.
    kbd.push_raw(EV_KEY, KEY_A, 1);
    let mut key_state = [0u8; 32];
    kbd.ioctl(eviocgkey(key_state.len()), key_state.as_mut_ptr() as usize)
        .expect("EVIOCGKEY down");
    assert_ne!(key_state[(KEY_A as usize) / 8] & (1 << (KEY_A % 8)), 0);
    kbd.push_raw(EV_KEY, KEY_A, 0);
    kbd.ioctl(eviocgkey(key_state.len()), key_state.as_mut_ptr() as usize)
        .expect("EVIOCGKEY up");
    assert_eq!(key_state[(KEY_A as usize) / 8] & (1 << (KEY_A % 8)), 0);

    // EVIOCSCLOCKID accepts CLOCK_MONOTONIC(1) / CLOCK_REALTIME(0) / CLOCK_BOOTTIME(7), rejects invalid.
    let mono: i32 = 1;
    assert_eq!(
        kbd.ioctl(EVIOCSCLOCKID, &mono as *const _ as usize),
        Ok(0)
    );
    let real: i32 = 0;
    assert_eq!(
        kbd.ioctl(EVIOCSCLOCKID, &real as *const _ as usize),
        Ok(0)
    );
    assert_eq!(kbd.clock_id(), 0);
    let bad_clk: i32 = 99;
    assert_eq!(
        kbd.ioctl(EVIOCSCLOCKID, &bad_clk as *const _ as usize),
        Err(Errno::EINVAL)
    );

    // Sysfs hex bitmap formatting for libudev/libinput.
    assert!(!kbd.caps().sysfs_ev_bitmap().is_empty());
    assert_ne!(kbd.caps().sysfs_key_bitmap(), "0");
    assert_eq!(kbd.caps().sysfs_rel_bitmap(), "0");
    assert_ne!(mouse.caps().sysfs_rel_bitmap(), "0");
    assert_ne!(mouse.caps().sysfs_abs_bitmap(), "0");
}

// ---------------------------------------------------------------------------
// Stage 2 & Stage 3 Desktop / Production Networking Driver Tests (#195)
// ---------------------------------------------------------------------------

#[test]
fn test_virtio_net_256_slot_rings_and_batched_rx_poll() {
    let mac = [0x52, 0x54, 0x00, 0xAB, 0xCD, 0xEF];
    let mut cfg = vec![0u8; 32];
    cfg[0..6].copy_from_slice(&mac);
    cfg[6..8].copy_from_slice(&VIRTIO_NET_S_LINK_UP.to_le_bytes());
    cfg[8..10].copy_from_slice(&1u16.to_le_bytes());
    cfg[10..12].copy_from_slice(&1500u16.to_le_bytes());

    let feats = VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS | VIRTIO_NET_F_MTU;
    // Hardware advertises 512 max descriptors; VirtioNet should request & allocate 256 slots.
    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_NET, feats, 2, 512, cfg));

    let rx_notifies = Arc::new(AtomicUsize::new(0));
    let rx_notifies_cb = rx_notifies.clone();
    let tx_seen = Arc::new(AtomicUsize::new(0));
    let tx_seen_cb = tx_seen.clone();

    transport.set_notify_handler(Box::new(move |qidx, q, _cfg| {
        if qidx == 0 {
            rx_notifies_cb.fetch_add(1, Ordering::Relaxed);
        } else if qidx == 1 {
            while let Some(head) = q.pop_avail() {
                tx_seen_cb.fetch_add(1, Ordering::Relaxed);
                q.push_used(head, 0);
            }
        }
    }));

    let net = VirtioNet::new("eth0", transport.clone()).expect("256-slot virtio-net");
    assert_eq!(net.rx_ring_slots(0), 256);
    assert_eq!(net.tx_ring_slots(0), 256);

    // Reset notify counter after init's initial RX kick.
    rx_notifies.store(0, Ordering::SeqCst);

    // Inject a 100-packet RX burst (> old 64-slot limit!).
    let hdr_sz = size_of::<VirtioNetHdr>();
    transport.with_queue(0, |r| {
        for i in 0..100u16 {
            let head = r.pop_avail().expect("256 pre-posted RX slots");
            let d = r.read_chain(head)[0];
            let payload = [0xAA, (i & 0xFF) as u8, (i >> 8) as u8, 0x55];
            unsafe {
                core::ptr::write_unaligned(d.addr as *mut VirtioNetHdr, VirtioNetHdr::default());
                core::ptr::copy_nonoverlapping(
                    payload.as_ptr(),
                    (d.addr as *mut u8).add(hdr_sz),
                    payload.len(),
                );
            }
            r.push_used(head, (hdr_sz + payload.len()) as u32);
        }
    });

    // Drain all 100 frames via `NetDevice::rx_poll` -> must batch into only 2 hardware kicks (64 + 36)!
    let mut rx_buf = [0u8; 256];
    for i in 0..100u16 {
        let n = net.rx_poll(0, &mut rx_buf).expect("rx ok").expect("frame");
        assert_eq!(n, 4);
        assert_eq!(&rx_buf[..4], &[0xAA, (i & 0xFF) as u8, (i >> 8) as u8, 0x55]);
    }
    assert_eq!(net.rx_poll(0, &mut rx_buf), Ok(None));
    assert_eq!(
        rx_notifies.load(Ordering::SeqCst),
        2,
        "100 RX frames must trigger only 2 batched RX doorbell kicks (64 + 36), not 100"
    );

    // Submit a 200-frame TX burst.
    for i in 0..200u16 {
        net.tx_submit(0, &[0x11, 0x22, (i & 0xFF) as u8, (i >> 8) as u8])
            .expect("tx burst");
    }
    assert_eq!(tx_seen.load(Ordering::SeqCst), 200);
}

#[test]
fn test_virtio_input_256_slots_prop_bits_all_abs_axes_and_sysfs_caps() {
    const ABS_WHEEL: u16 = 0x08;
    let transport = Arc::new(MockVirtioTransport::new(VIRTIO_DEV_INPUT, 0, 2, 256, vec![0; 136]));
    transport.set_cfg_write_handler(Box::new(|offset, _val, cfg| {
        if offset != 1 {
            return;
        }
        let select = cfg[0];
        let subsel = cfg[1];
        cfg[2] = 0;
        cfg[8..].fill(0);
        match select {
            VIRTIO_INPUT_CFG_ID_NAME => {
                let name = b"QEMU Virtio Tablet";
                cfg[2] = name.len() as u8;
                cfg[8..8 + name.len()].copy_from_slice(name);
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS => {
                cfg[2] = 8;
                cfg[8..10].copy_from_slice(&BUS_VIRTIO.to_le_bytes());
                cfg[10..12].copy_from_slice(&0x1AF4u16.to_le_bytes());
                cfg[12..14].copy_from_slice(&0x1052u16.to_le_bytes());
                cfg[14..16].copy_from_slice(&0x0001u16.to_le_bytes());
            }
            VIRTIO_INPUT_CFG_PROP_BITS => {
                cfg[2] = 1;
                cfg[8] = (1 << INPUT_PROP_POINTER) | (1 << INPUT_PROP_DIRECT);
            }
            VIRTIO_INPUT_CFG_EV_BITS => match subsel as u16 {
                EV_KEY => {
                    cfg[2] = 48;
                    cfg[8 + (BTN_LEFT as usize) / 8] |= 1 << (BTN_LEFT % 8);
                    cfg[8 + (BTN_RIGHT as usize) / 8] |= 1 << (BTN_RIGHT % 8);
                    cfg[8 + (BTN_MIDDLE as usize) / 8] |= 1 << (BTN_MIDDLE % 8);
                }
                EV_REL => {
                    cfg[2] = 2;
                    cfg[8 + (REL_WHEEL as usize) / 8] |= 1 << (REL_WHEEL % 8);
                }
                EV_ABS => {
                    cfg[2] = 2;
                    cfg[8] = (1 << ABS_X) | (1 << ABS_Y);
                    cfg[8 + (ABS_WHEEL as usize) / 8] |= 1 << (ABS_WHEEL % 8);
                }
                _ => {}
            },
            VIRTIO_INPUT_CFG_ABS_INFO => {
                cfg[2] = 20;
                let max_val = if subsel as u16 == ABS_WHEEL { 1024i32 } else { 32767i32 };
                cfg[8..12].copy_from_slice(&0i32.to_le_bytes());
                cfg[12..16].copy_from_slice(&max_val.to_le_bytes());
                cfg[16..20].copy_from_slice(&0i32.to_le_bytes());
                cfg[20..24].copy_from_slice(&0i32.to_le_bytes());
                cfg[24..28].copy_from_slice(&50i32.to_le_bytes());
            }
            _ => {}
        }
    }));

    let vinput = VirtioInput::new(1, transport.clone()).expect("256-slot virtio-tablet");
    assert_eq!(vinput.event_queue_slots(), 256);

    // Live sysfs capability export via `InputDevice::sysfs_caps()`.
    let scaps = vinput.sysfs_caps().expect("sysfs_caps present");
    assert_eq!(scaps.ev, "f"); // EV_SYN | EV_KEY | EV_REL | EV_ABS
    assert_eq!(scaps.abs, "103"); // ABS_X(0) | ABS_Y(1) | ABS_WHEEL(8)
    assert_eq!(scaps.rel, "100"); // REL_WHEEL(8)
    assert_eq!(scaps.prop, "3"); // INPUT_PROP_POINTER | INPUT_PROP_DIRECT
    assert_eq!((scaps.bustype, scaps.vendor, scaps.product, scaps.version), (BUS_VIRTIO, 0x1AF4, 0x1052, 1));

    // Verify EVIOCGPROP and non-X/Y ABS_WHEEL axis were probed accurately.
    let evdev = vinput.evdev();
    let mut prop = [0u8; 4];
    evdev
        .ioctl(eviocgprop(prop.len()), prop.as_mut_ptr() as usize)
        .expect("EVIOCGPROP");
    assert_eq!(prop[0], (1 << INPUT_PROP_POINTER) | (1 << INPUT_PROP_DIRECT));

    let mut wheel = InputAbsInfo::default();
    evdev
        .ioctl(eviocgabs(ABS_WHEEL as u32), &mut wheel as *mut _ as usize)
        .expect("EVIOCGABS(ABS_WHEEL)");
    assert_eq!((wheel.minimum, wheel.maximum, wheel.resolution), (0, 1024, 50));

    // Push live EV_ABS coordinates and confirm EVIOCGABS tracks live `.value`.
    evdev.push_raw(EV_ABS, ABS_X, 16384);
    evdev.push_raw(EV_ABS, ABS_Y, 8192);
    evdev.push_raw(EV_ABS, ABS_WHEEL, 42);
    let mut abs_x = InputAbsInfo::default();
    evdev
        .ioctl(eviocgabs(ABS_X as u32), &mut abs_x as *mut _ as usize)
        .expect("EVIOCGABS(ABS_X) live");
    assert_eq!((abs_x.value, abs_x.minimum, abs_x.maximum), (16384, 0, 32767));
    evdev
        .ioctl(eviocgabs(ABS_WHEEL as u32), &mut wheel as *mut _ as usize)
        .expect("EVIOCGABS(ABS_WHEEL) live");
    assert_eq!((wheel.value, wheel.maximum), (42, 1024));
}

#[test]
fn test_evdev_per_open_client_fanout_grab_revoke_rep_led_sw_and_syn_dropped() {
    let kbd = Arc::new(EvdevDevice::new_keyboard(0, "Fanout Test Keyboard"));

    // 1. EVIOCGREP / EVIOCSREP / EVIOCGLED / EVIOCGSW.
    let mut rep = [0u32; 2];
    kbd.ioctl(EVIOCGREP, &mut rep as *mut _ as usize).expect("EVIOCGREP default");
    assert_eq!(rep, [DEFAULT_REP_DELAY_MS, DEFAULT_REP_PERIOD_MS]);
    let new_rep = [400u32, 50u32];
    kbd.ioctl(EVIOCSREP, &new_rep as *const _ as usize).expect("EVIOCSREP");
    kbd.ioctl(EVIOCGREP, &mut rep as *mut _ as usize).expect("EVIOCGREP updated");
    assert_eq!(rep, [400, 50]);

    kbd.push_raw(EV_LED, LED_CAPSL, 1);
    let mut leds = [0u8; 8];
    kbd.ioctl(eviocgled(leds.len()), leds.as_mut_ptr() as usize).expect("EVIOCGLED");
    assert_ne!(leds[0] & (1 << LED_CAPSL), 0);

    kbd.push_raw(EV_SW, 2, 1);
    let mut sws = [0u8; 8];
    kbd.ioctl(eviocgsw(sws.len()), sws.as_mut_ptr() as usize).expect("EVIOCGSW");
    assert_ne!(sws[0] & (1 << 2), 0);

    // 2. Per-open EvdevClient fan-out: c1 and c2 both receive all events independently.
    let c1 = kbd.open_client(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK);
    let c2 = kbd.open_client(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK);
    assert_eq!(kbd.client_count(), 2);

    kbd.push_raw(EV_KEY, KEY_A, 1);
    kbd.push_raw(EV_SYN, SYN_REPORT, 0);

    let mut buf1 = [0u8; 48];
    let mut buf2 = [0u8; 48];
    assert_eq!(c1.read(&mut buf1), Ok(48));
    assert_eq!(c2.read(&mut buf2), Ok(48));
    let e1 = unsafe { core::ptr::read_unaligned(buf1.as_ptr() as *const InputEvent) };
    let e2 = unsafe { core::ptr::read_unaligned(buf2.as_ptr() as *const InputEvent) };
    assert_eq!((e1.kind, e1.code, e1.value), (EV_KEY, KEY_A, 1));
    assert_eq!((e2.kind, e2.code, e2.value), (EV_KEY, KEY_A, 1));

    // 3. Exclusive EVIOCGRAB: c1 grabs -> c2 gets EBUSY, events go ONLY to c1 until ungrab.
    assert_eq!(c1.ioctl(EVIOCGRAB, 1), Ok(0));
    assert_eq!(c2.ioctl(EVIOCGRAB, 1), Err(Errno::EBUSY));
    kbd.push_raw(EV_KEY, KEY_ENTER, 1);
    assert_eq!(c1.read(&mut buf1), Ok(24));
    assert_eq!(c2.read(&mut buf2), Err(Errno::EAGAIN));
    assert_eq!(c1.ioctl(EVIOCGRAB, 0), Ok(0));

    // 4. EVIOCREVOKE on c1 revokes ONLY c1 (`ENODEV` + `POLLHUP|POLLERR`); c2 stays healthy.
    assert_eq!(c1.ioctl(EVIOCREVOKE, 0), Ok(0));
    assert!(c1.is_revoked());
    assert_eq!(c1.read(&mut buf1), Err(Errno::ENODEV));
    assert_eq!(c1.ioctl(EVIOCGVERSION, &mut rep as *mut _ as usize), Err(Errno::ENODEV));
    assert!(c1.poll(PollEvents::POLLIN).contains(PollEvents::POLLHUP | PollEvents::POLLERR));

    kbd.push_raw(EV_KEY, KEY_ESC, 1);
    assert_eq!(c2.read(&mut buf2), Ok(24));

    // 5. Ring overflow emits `EV_SYN / SYN_DROPPED` for libevdev state resync.
    for i in 0..300i32 {
        kbd.push_raw(EV_KEY, KEY_A, i & 1);
    }
    let mut seen_dropped = false;
    let mut total_drained = 0usize;
    let mut big = [0u8; 24 * 64];
    while let Ok(n) = c2.read(&mut big) {
        let cnt = n / 24;
        for k in 0..cnt {
            let ev = unsafe { core::ptr::read_unaligned(big.as_ptr().add(k * 24) as *const InputEvent) };
            if ev.kind == EV_SYN && ev.code == SYN_DROPPED {
                seen_dropped = true;
            }
            total_drained += 1;
        }
    }
    assert!(seen_dropped, "ring overflow must emit EV_SYN/SYN_DROPPED");
    assert_eq!(total_drained, 256);

    drop(c1);
    drop(c2);
    assert_eq!(kbd.client_count(), 0);
}

#[test]
fn test_pty_tiocgptpeer_termios2_tcflsh_tiocgsid_32k_backpressure_and_hooks() {
    init_test_fd_hooks();
    r20_core::services::KernelServices::register_pty_hooks(
        crate::open_ptmx,
        crate::open_pts,
        crate::list_pts_ids,
    );
    r20_core::services::KernelServices::register_driver_poller(crate::poll_all_devices);

    // Open PTY master via KernelServices PTY hook (same path as devfs).
    let master = r20_core::services::KernelServices::open_ptmx(
        OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK,
    )
    .expect("pty hook registered")
    .expect("open_ptmx");

    let mut pty_id: u32 = u32::MAX;
    master
        .ioctl(TIOCGPTN, &mut pty_id as *mut _ as usize)
        .expect("TIOCGPTN");
    assert!(
        r20_core::services::KernelServices::list_pts()
            .expect("list_pts hook")
            .contains(&pty_id)
    );

    // TIOCGPTPEER fails with EIO while slave is locked, succeeds after TIOCSPTLCK(0).
    assert_eq!(
        master.ioctl(
            TIOCGPTPEER,
            (OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK | OpenFlags::O_CLOEXEC).bits() as usize
        ),
        Err(Errno::EIO)
    );
    let unlock: i32 = 0;
    master
        .ioctl(TIOCSPTLCK, &unlock as *const _ as usize)
        .expect("TIOCSPTLCK(0)");
    let peer_fd = master
        .ioctl(
            TIOCGPTPEER,
            (OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK | OpenFlags::O_CLOEXEC).bits() as usize,
        )
        .expect("TIOCGPTPEER") as i32;
    let slave = mock_fd_get(peer_fd).expect("TIOCGPTPEER installed slave FD");

    // Verify TCGETS2 / TCSETS2 preserve custom baud speeds, plus TIOCGSID & TIOCSCTTY.
    let mut t2 = Termios2::from_termios(Termios::default(), 0, 0);
    slave.ioctl(TCGETS2, &mut t2 as *mut _ as usize).expect("TCGETS2");
    assert_eq!((t2.c_ispeed, t2.c_ospeed), (38400, 38400));
    t2.c_ispeed = 115200;
    t2.c_ospeed = 115200;
    t2.c_oflag &= !OPOST; // raw output so 32 KiB backpressure test checks exact byte count
    slave.ioctl(TCSETS2, &t2 as *const _ as usize).expect("TCSETS2");
    let mut t2_check = Termios2::from_termios(Termios::default(), 0, 0);
    master
        .ioctl(TCGETS2, &mut t2_check as *mut _ as usize)
        .expect("master TCGETS2");
    assert_eq!((t2_check.c_ispeed, t2_check.c_ospeed), (115200, 115200));

    let mut sid: i32 = -1;
    slave.ioctl(TIOCSCTTY, 0).expect("TIOCSCTTY");
    slave.ioctl(TIOCGSID, &mut sid as *mut _ as usize).expect("TIOCGSID");
    assert!(sid >= 1);

    // TCFLSH clears queued bytes and rejects invalid queue selector.
    slave.write(b"discard-me").expect("slave write");
    assert_eq!(master.ioctl(TCFLSH, TCIFLUSH), Ok(0));
    let mut tmp = [0u8; 64];
    assert_eq!(master.read(&mut tmp), Err(Errno::EAGAIN));
    assert_eq!(master.ioctl(TCFLSH, 99), Err(Errno::EINVAL));

    // 32 KiB PTY buffer & lossless backpressure (write 40 KiB in non-blocking mode).
    let payload: Vec<u8> = (0..40_960usize).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();
    let n1 = slave.write(&payload).expect("first 32 KiB partial write");
    assert_eq!(n1, TTY_BUF_CAP);
    assert_eq!(slave.write(&payload[n1..]), Err(Errno::EAGAIN));
    assert!(!slave.poll(PollEvents::POLLOUT).contains(PollEvents::POLLOUT));

    // Drain from master -> frees space -> remaining 8 KiB write succeeds with zero loss!
    let mut received = Vec::with_capacity(payload.len());
    let mut chunk = [0u8; 4096];
    let r1 = master.read(&mut chunk).expect("drain chunk 1");
    received.extend_from_slice(&chunk[..r1]);
    let r2 = master.read(&mut chunk).expect("drain chunk 2");
    received.extend_from_slice(&chunk[..r2]);
    assert!(slave.poll(PollEvents::POLLOUT).contains(PollEvents::POLLOUT));

    let n2 = slave.write(&payload[n1..]).expect("remaining 8 KiB write");
    assert_eq!(n1 + n2, payload.len());
    while let Ok(r) = master.read(&mut chunk) {
        received.extend_from_slice(&chunk[..r]);
    }
    assert_eq!(received, payload);

    // Cleanup installed peer FD.
    drop(slave);
    mock_fd_close(peer_fd).expect("close peer fd");
}

#[test]
fn test_virtio_gpu_persistent_scanout_zero_churn_and_cursorq() {
    use crate::drm_kms::{
        DrmModeAtomic, DrmModeCreateBlob, DrmModeRect, DRM_CLIENT_CAP_ATOMIC,
        DRM_CLIENT_CAP_CURSOR_PLANE_HOTSPOT, DRM_IOCTL_MODE_ATOMIC,
        DRM_IOCTL_MODE_CREATEPROPBLOB, DRM_MODE_ATOMIC_NONBLOCK, PROP_PLANE_CRTC_H,
        PROP_PLANE_CRTC_ID, PROP_PLANE_CRTC_W, PROP_PLANE_CRTC_X, PROP_PLANE_CRTC_Y,
        PROP_PLANE_FB_DAMAGE_CLIPS, PROP_PLANE_FB_ID, PROP_PLANE_HOTSPOT_X,
        PROP_PLANE_HOTSPOT_Y, PROP_PLANE_SRC_H, PROP_PLANE_SRC_W,
    };
    use crate::virtio::gpu::{VIRTIO_GPU_CMD_MOVE_CURSOR, VIRTIO_GPU_CMD_UPDATE_CURSOR};

    let (gpu_t, gpu_st) = make_mock_gpu_transport(256, 128);
    let gpu = Arc::new(VirtioGpu::new("virtio-gpu-fast", gpu_t).expect("gpu init"));
    let drm = Arc::new(DrmDevice::new(0, gpu.clone()));
    let cli = drm.open_client(OpenFlags::O_RDWR);

    for cap in [DRM_CLIENT_CAP_ATOMIC, DRM_CLIENT_CAP_CURSOR_PLANE_HOTSPOT] {
        let sc = DrmSetClientCap {
            capability: cap,
            value: 1,
        };
        cli.ioctl(DRM_IOCTL_SET_CLIENT_CAP, &sc as *const _ as usize)
            .expect("SET_CLIENT_CAP");
    }

    // Create two full-screen 256x128 XR24 swapchain FBs.
    let make_fb = |fill: u32| -> u32 {
        let mut dumb = DrmModeCreateDumb {
            width: 256,
            height: 128,
            bpp: 32,
            ..Default::default()
        };
        cli.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("CREATE_DUMB");
        let buf = drm.get_dumb_buffer(dumb.handle).unwrap();
        let px = fill.to_le_bytes();
        for off in (0..256 * 128 * 4).step_by(4) {
            buf.write_bytes(off, &px);
        }
        let mut fb2 = DrmModeFbCmd2 {
            width: 256,
            height: 128,
            pixel_format: DRM_FORMAT_XRGB8888,
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        cli.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb2 as *mut _ as usize)
            .expect("ADDFB2");
        fb2.fb_id
    };
    let fb_a = make_fb(0x0011_2233);
    let fb_b = make_fb(0x0044_5566);

    // Damage clip covering just a 32x32 rectangle.
    let clip = [DrmModeRect {
        x1: 16,
        y1: 16,
        x2: 48,
        y2: 48,
    }];
    let mut cblob = DrmModeCreateBlob {
        data: clip.as_ptr() as u64,
        length: size_of::<DrmModeRect>() as u32,
        blob_id: 0,
    };
    cli.ioctl(
        DRM_IOCTL_MODE_CREATEPROPBLOB,
        &mut cblob as *mut _ as usize,
    )
    .expect("CREATEPROPBLOB");

    let init_set_scanouts = gpu_st.lock().set_scanout_calls;
    let commit_primary = |fb_id: u32, dmg_blob: u32| {
        let objs = [DRM_PLANE_ID];
        let counts = [3u32];
        let props = [
            PROP_PLANE_FB_ID,
            PROP_PLANE_CRTC_ID,
            PROP_PLANE_FB_DAMAGE_CLIPS,
        ];
        let vals = [fb_id as u64, DRM_CRTC_ID as u64, dmg_blob as u64];
        let req = DrmModeAtomic {
            flags: DRM_MODE_ATOMIC_NONBLOCK,
            count_objs: 1,
            objs_ptr: objs.as_ptr() as u64,
            count_props_ptr: counts.as_ptr() as u64,
            props_ptr: props.as_ptr() as u64,
            prop_values_ptr: vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0,
        };
        cli.ioctl(DRM_IOCTL_MODE_ATOMIC, &req as *const _ as usize)
            .expect("atomic primary");
    };

    // Flip 6 times alternating FB A <-> FB B: persistent scanout must issue SET_SCANOUT ONLY ONCE!
    for i in 0..6 {
        commit_primary(if i % 2 == 0 { fb_a } else { fb_b }, cblob.blob_id);
    }
    assert_eq!(
        gpu_st.lock().set_scanout_calls - init_set_scanouts,
        1,
        "persistent scanout must not churn SET_SCANOUT on alternating swapchain FBs"
    );
    assert_eq!(gpu_st.lock().active_scanout, 1);

    // Verify exact pixel blit inside primary_fb: (0,0) has fb_a from initial full bind,
    // while (20,20) inside the damage clip has fb_b from the final partial flip!
    let (fb_ptr, _fb_sz) = gpu.fb_ptr().expect("contiguous 256x128 primary_fb");
    let px_0_0 = unsafe { *(fb_ptr as *const u32) };
    let px_20_20 = unsafe { *(fb_ptr.add((20 * 256 + 20) * 4) as *const u32) };
    assert_eq!(px_0_0, 0x0011_2233);
    assert_eq!(px_20_20, 0x0044_5566);

    // Flip with FB_DAMAGE_CLIPS == 0 on an identical buffer: u64 diff-blit must detect 0 changed
    // pixels and skip VirtIO-GPU flush completely!
    let fb_clone = make_fb(0x0011_2233);
    // Sync primary_fb to fb_clone first via a full-screen damage clip, then flip fb_clone with dmg=0.
    let full_clip = [DrmModeRect {
        x1: 0,
        y1: 0,
        x2: 256,
        y2: 128,
    }];
    let mut fblob = DrmModeCreateBlob {
        data: full_clip.as_ptr() as u64,
        length: size_of::<DrmModeRect>() as u32,
        blob_id: 0,
    };
    cli.ioctl(DRM_IOCTL_MODE_CREATEPROPBLOB, &mut fblob as *mut _ as usize)
        .expect("full clip blob");
    commit_primary(fb_clone, fblob.blob_id);
    let flushes_after_sync = gpu_st.lock().flushes;
    commit_primary(fb_clone, 0);
    assert_eq!(
        gpu_st.lock().flushes,
        flushes_after_sync,
        "identical FB with FB_DAMAGE_CLIPS=0 must skip host VirtIO-GPU flush"
    );

    // Modify 1 pixel in fb_clone and flip with dmg=0: u64 diff-blit must detect and flush it!
    let fb_clone_buf = {
        let st_card = drm.state.lock();
        st_card.fbs.get(&fb_clone).unwrap().buffer.clone()
    };
    fb_clone_buf.write_bytes((50 * 256 + 60) * 4, &0x00AA_BBCCu32.to_le_bytes());
    commit_primary(fb_clone, 0);
    assert_eq!(gpu_st.lock().flushes, flushes_after_sync + 1);
    let px_60_50 = unsafe { *(fb_ptr.add((50 * 256 + 60) * 4) as *const u32) };
    assert_eq!(px_60_50, 0x00AA_BBCC);

    // Hardware cursor plane on VirtIO-GPU cursorq: first commit sends UPDATE_CURSOR,
    // second commit with identical pixels sends MOVE_CURSOR with zero ctrlq flushes!
    let mut cdumb = DrmModeCreateDumb {
        width: 64,
        height: 64,
        bpp: 32,
        ..Default::default()
    };
    cli.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut cdumb as *mut _ as usize)
        .expect("cursor dumb");
    drm.get_dumb_buffer(cdumb.handle)
        .unwrap()
        .write_bytes(0, &0xFFFF_FFFFu32.to_le_bytes());
    let mut cfb = DrmModeFbCmd2 {
        width: 64,
        height: 64,
        pixel_format: DRM_FORMAT_ARGB8888,
        handles: [cdumb.handle, 0, 0, 0],
        pitches: [cdumb.pitch, 0, 0, 0],
        ..Default::default()
    };
    cli.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut cfb as *mut _ as usize)
        .expect("cursor fb");

    let flushes_before_cursor = gpu_st.lock().flushes;
    let c_objs = [crate::drm::DRM_CURSOR_PLANE_ID];
    let c_counts = [10u32];
    let c_props = [
        PROP_PLANE_FB_ID,
        PROP_PLANE_CRTC_ID,
        PROP_PLANE_SRC_W,
        PROP_PLANE_SRC_H,
        PROP_PLANE_CRTC_X,
        PROP_PLANE_CRTC_Y,
        PROP_PLANE_CRTC_W,
        PROP_PLANE_CRTC_H,
        PROP_PLANE_HOTSPOT_X,
        PROP_PLANE_HOTSPOT_Y,
    ];
    let c_vals1 = [
        cfb.fb_id as u64,
        DRM_CRTC_ID as u64,
        64u64 << 16,
        64u64 << 16,
        50u64,
        60u64,
        64u64,
        64u64,
        3u64,
        5u64,
    ];
    let req1 = DrmModeAtomic {
        flags: DRM_MODE_ATOMIC_NONBLOCK,
        count_objs: 1,
        objs_ptr: c_objs.as_ptr() as u64,
        count_props_ptr: c_counts.as_ptr() as u64,
        props_ptr: c_props.as_ptr() as u64,
        prop_values_ptr: c_vals1.as_ptr() as u64,
        reserved: 0,
        user_data: 0,
    };
    cli.ioctl(DRM_IOCTL_MODE_ATOMIC, &req1 as *const _ as usize)
        .expect("cursor show");

    let c_vals2 = [
        cfb.fb_id as u64,
        DRM_CRTC_ID as u64,
        64u64 << 16,
        64u64 << 16,
        120u64,
        140u64,
        64u64,
        64u64,
        3u64,
        5u64,
    ];
    let req2 = DrmModeAtomic {
        flags: DRM_MODE_ATOMIC_NONBLOCK,
        count_objs: 1,
        objs_ptr: c_objs.as_ptr() as u64,
        count_props_ptr: c_counts.as_ptr() as u64,
        props_ptr: c_props.as_ptr() as u64,
        prop_values_ptr: c_vals2.as_ptr() as u64,
        reserved: 0,
        user_data: 0,
    };
    cli.ioctl(DRM_IOCTL_MODE_ATOMIC, &req2 as *const _ as usize)
        .expect("cursor move");

    let st = gpu_st.lock();
    assert_eq!(st.flushes, flushes_before_cursor, "cursor moves must not flush scanout");
    assert_eq!(st.cursor_commands.len(), 2);
    assert_eq!(st.cursor_commands[0].0, VIRTIO_GPU_CMD_UPDATE_CURSOR);
    assert_eq!((st.cursor_commands[0].2, st.cursor_commands[0].3, st.cursor_commands[0].4), (50, 60, 3));
    assert_eq!(st.cursor_commands[1].0, VIRTIO_GPU_CMD_MOVE_CURSOR);
    assert_eq!((st.cursor_commands[1].2, st.cursor_commands[1].3, st.cursor_commands[1].4), (120, 140, 3));
}
