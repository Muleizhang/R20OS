//! Unified VirtIO 1.0+ transport abstraction supporting both VirtIO-PCI Modern
//! and VirtIO-MMIO v2 devices (plus mockable trait for host unit tests).

use core::sync::atomic::{fence, AtomicU32, Ordering};

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::dma::mmio_phys_to_virt;
use crate::pci::VirtioPciCaps;

/// VirtIO device IDs (VirtIO 1.0+ §5).
pub const VIRTIO_DEV_NET: u32 = 1;
pub const VIRTIO_DEV_BLK: u32 = 2;
pub const VIRTIO_DEV_CONSOLE: u32 = 3;
pub const VIRTIO_DEV_RNG: u32 = 4;
pub const VIRTIO_DEV_GPU: u32 = 16;
pub const VIRTIO_DEV_INPUT: u32 = 18;

/// VirtIO device status field bits.
pub const VIRTIO_STATUS_ACKNOWLEDGE: u8 = 1;
pub const VIRTIO_STATUS_DRIVER: u8 = 2;
pub const VIRTIO_STATUS_DRIVER_OK: u8 = 4;
pub const VIRTIO_STATUS_FEATURES_OK: u8 = 8;
pub const VIRTIO_STATUS_DEVICE_NEEDS_RESET: u8 = 64;
pub const VIRTIO_STATUS_FAILED: u8 = 128;

/// Common VirtIO 1.0+ transport feature bits.
pub const VIRTIO_F_RING_INDIRECT_DESC: u64 = 1 << 28;
pub const VIRTIO_F_RING_EVENT_IDX: u64 = 1 << 29;
pub const VIRTIO_F_VERSION_1: u64 = 1 << 32;

/// Interrupt status bits (shared semantics between PCI ISR and MMIO InterruptStatus).
pub const VIRTIO_IRQ_USED_RING: u32 = 1 << 0;
pub const VIRTIO_IRQ_CONFIG_CHANGE: u32 = 1 << 1;

/// Maximum queues whose PCI notify offsets are cached for lock-free hot-path kicks.
const MAX_CACHED_NOTIFY_QUEUES: usize = 64;
const NOTIFY_OFFSET_UNSET: u32 = u32::MAX;

/// Unified VirtIO 1.0+ transport interface implemented by PCI Modern, MMIO v2, and test mocks.
pub trait VirtioTransport: Send + Sync {
    /// VirtIO device ID (`1` = net, `2` = blk, `16` = gpu, `18` = input).
    fn device_id(&self) -> u32;
    /// Vendor ID reported by the transport.
    fn vendor_id(&self) -> u32;

    /// Read the 8-bit VirtIO device status register.
    fn status(&self) -> u8;
    /// Write the 8-bit VirtIO device status register.
    fn set_status(&self, status: u8);

    /// Reset the device (writes status = 0 and waits for reset completion).
    fn reset(&self) {
        self.set_status(0);
        for _ in 0..10_000 {
            if self.status() == 0 {
                break;
            }
            core::hint::spin_loop();
        }
    }

    /// Read all 64 device feature bits (`sel = 0` low 32, `sel = 1` high 32).
    fn read_device_features(&self) -> u64;
    /// Write all 64 driver-accepted feature bits (`sel = 0` low 32, `sel = 1` high 32).
    fn write_driver_features(&self, features: u64);

    /// Maximum number of queues advertised by the transport.
    fn num_queues(&self) -> u16;
    /// Maximum descriptor ring size for `queue_idx` (`0` if queue does not exist).
    fn queue_max_size(&self, queue_idx: u16) -> u16;

    /// Program descriptor/avail/used physical addresses, size, and enable `queue_idx`.
    fn setup_queue(
        &self,
        queue_idx: u16,
        size: u16,
        desc_pa: PhysAddr,
        avail_pa: PhysAddr,
        used_pa: PhysAddr,
    ) -> SysResult<()>;

    /// Ring the doorbell for `queue_idx` so the device processes newly available descriptors.
    fn notify_queue(&self, queue_idx: u16);

    /// Acknowledge and return pending interrupt status bits (`VIRTIO_IRQ_*`).
    fn ack_interrupt(&self) -> u32;

    /// Read device-specific configuration space bytes.
    fn read_config_u8(&self, offset: usize) -> u8;
    fn read_config_u16(&self, offset: usize) -> u16 {
        let lo = self.read_config_u8(offset) as u16;
        let hi = self.read_config_u8(offset + 1) as u16;
        lo | (hi << 8)
    }
    fn read_config_u32(&self, offset: usize) -> u32 {
        let lo = self.read_config_u16(offset) as u32;
        let hi = self.read_config_u16(offset + 2) as u32;
        lo | (hi << 16)
    }
    fn read_config_u64(&self, offset: usize) -> u64 {
        let lo = self.read_config_u32(offset) as u64;
        let hi = self.read_config_u32(offset + 4) as u64;
        lo | (hi << 32)
    }
    fn read_config_bytes(&self, offset: usize, dst: &mut [u8]) {
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.read_config_u8(offset + i);
        }
    }

    /// Write device-specific configuration space bytes (needed by VirtIO-Input select/subsel).
    fn write_config_u8(&self, offset: usize, val: u8);
    fn write_config_u16(&self, offset: usize, val: u16) {
        self.write_config_u8(offset, (val & 0xFF) as u8);
        self.write_config_u8(offset + 1, (val >> 8) as u8);
    }
    fn write_config_u32(&self, offset: usize, val: u32) {
        self.write_config_u16(offset, (val & 0xFFFF) as u16);
        self.write_config_u16(offset + 2, (val >> 16) as u16);
    }

    /// Standard VirtIO 1.0 initialization & feature negotiation sequence (VirtIO 1.0 §3.1.1).
    ///
    /// Leaves the device in `ACKNOWLEDGE | DRIVER | FEATURES_OK` state, ready for virtqueue
    /// setup followed by [`Self::driver_ok`].
    fn negotiate_features(&self, desired: u64) -> SysResult<u64> {
        self.reset();
        self.set_status(VIRTIO_STATUS_ACKNOWLEDGE);
        self.set_status(VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER);

        let offered = self.read_device_features();
        if (offered & VIRTIO_F_VERSION_1) == 0 {
            self.set_status(VIRTIO_STATUS_FAILED);
            return Err(Errno::EOPNOTSUPP);
        }

        let accepted = (offered & desired) | VIRTIO_F_VERSION_1;
        self.write_driver_features(accepted);

        self.set_status(
            VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
        );
        let status = self.status();
        if (status & VIRTIO_STATUS_FEATURES_OK) == 0 {
            self.set_status(VIRTIO_STATUS_FAILED);
            return Err(Errno::EIO);
        }

        Ok(accepted)
    }

    /// Finalize VirtIO device initialization by setting `DRIVER_OK`.
    fn driver_ok(&self) {
        let cur = self.status();
        self.set_status(cur | VIRTIO_STATUS_DRIVER_OK);
        fence(Ordering::SeqCst);
    }

    /// Mark the device as failed.
    fn fail(&self) {
        let cur = self.status();
        self.set_status(cur | VIRTIO_STATUS_FAILED);
    }
}

// ---------------------------------------------------------------------------
// VirtIO-PCI Modern Transport (VirtIO 1.0 §4.1.4)
// ---------------------------------------------------------------------------

mod pci_common {
    pub const DEVICE_FEATURE_SELECT: usize = 0x00;
    pub const DEVICE_FEATURE: usize = 0x04;
    pub const DRIVER_FEATURE_SELECT: usize = 0x08;
    pub const DRIVER_FEATURE: usize = 0x0C;
    pub const NUM_QUEUES: usize = 0x12;
    pub const DEVICE_STATUS: usize = 0x14;
    pub const QUEUE_SELECT: usize = 0x16;
    pub const QUEUE_SIZE: usize = 0x18;
    pub const QUEUE_ENABLE: usize = 0x1C;
    pub const QUEUE_NOTIFY_OFF: usize = 0x1E;
    pub const QUEUE_DESC_LO: usize = 0x20;
    pub const QUEUE_DESC_HI: usize = 0x24;
    pub const QUEUE_DRIVER_LO: usize = 0x28;
    pub const QUEUE_DRIVER_HI: usize = 0x2C;
    pub const QUEUE_DEVICE_LO: usize = 0x30;
    pub const QUEUE_DEVICE_HI: usize = 0x34;
}

/// VirtIO 1.0 Modern PCI transport backed by parsed `COMMON`/`NOTIFY`/`ISR`/`DEVICE` MMIO caps.
pub struct VirtioPciTransport {
    device_id: u32,
    vendor_id: u32,
    common_va: VirtAddr,
    notify_va: VirtAddr,
    notify_len: u32,
    notify_off_multiplier: u32,
    isr_va: VirtAddr,
    device_va: Option<VirtAddr>,
    device_len: u32,
    cfg_lock: IrqSpinLock<()>,
    notify_offsets: [AtomicU32; MAX_CACHED_NOTIFY_QUEUES],
}

// SAFETY: MMIO pointers refer to hardware registers synchronized by `cfg_lock` / atomics.
unsafe impl Send for VirtioPciTransport {}
unsafe impl Sync for VirtioPciTransport {}

impl VirtioPciTransport {
    /// Construct a VirtIO-PCI Modern transport from parsed PCI capabilities (physical BAR addrs).
    pub fn from_caps(device_id: u32, vendor_id: u32, caps: &VirtioPciCaps) -> SysResult<Self> {
        let common = caps.common.ok_or(Errno::ENODEV)?;
        let notify = caps.notify.ok_or(Errno::ENODEV)?;
        let isr = caps.isr.ok_or(Errno::ENODEV)?;
        Ok(Self::from_virt_addrs(
            device_id,
            vendor_id,
            mmio_phys_to_virt(common.phys_addr),
            mmio_phys_to_virt(notify.phys_addr),
            notify.length,
            caps.notify_off_multiplier,
            mmio_phys_to_virt(isr.phys_addr),
            caps.device.map(|d| mmio_phys_to_virt(d.phys_addr)),
            caps.device.map(|d| d.length).unwrap_or(0),
        ))
    }

    /// Construct directly from virtual MMIO addresses (useful for identity maps or tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_virt_addrs(
        device_id: u32,
        vendor_id: u32,
        common_va: VirtAddr,
        notify_va: VirtAddr,
        notify_len: u32,
        notify_off_multiplier: u32,
        isr_va: VirtAddr,
        device_va: Option<VirtAddr>,
        device_len: u32,
    ) -> Self {
        Self {
            device_id,
            vendor_id,
            common_va,
            notify_va,
            notify_len,
            notify_off_multiplier,
            isr_va,
            device_va,
            device_len,
            cfg_lock: IrqSpinLock::with_rank((), LockRank::Driver),
            notify_offsets: core::array::from_fn(|_| AtomicU32::new(NOTIFY_OFFSET_UNSET)),
        }
    }

    #[inline]
    unsafe fn common_read_u8(&self, off: usize) -> u8 {
        core::ptr::read_volatile(self.common_va.offset(off as u64).as_ptr::<u8>())
    }
    #[inline]
    unsafe fn common_write_u8(&self, off: usize, val: u8) {
        core::ptr::write_volatile(self.common_va.offset(off as u64).as_mut_ptr::<u8>(), val);
    }
    #[inline]
    unsafe fn common_read_u16(&self, off: usize) -> u16 {
        core::ptr::read_volatile(self.common_va.offset(off as u64).as_ptr::<u16>())
    }
    #[inline]
    unsafe fn common_write_u16(&self, off: usize, val: u16) {
        core::ptr::write_volatile(self.common_va.offset(off as u64).as_mut_ptr::<u16>(), val);
    }
    #[inline]
    unsafe fn common_read_u32(&self, off: usize) -> u32 {
        core::ptr::read_volatile(self.common_va.offset(off as u64).as_ptr::<u32>())
    }
    #[inline]
    unsafe fn common_write_u32(&self, off: usize, val: u32) {
        core::ptr::write_volatile(self.common_va.offset(off as u64).as_mut_ptr::<u32>(), val);
    }
}

impl VirtioTransport for VirtioPciTransport {
    fn device_id(&self) -> u32 {
        self.device_id
    }

    fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    fn status(&self) -> u8 {
        unsafe { self.common_read_u8(pci_common::DEVICE_STATUS) }
    }

    fn set_status(&self, status: u8) {
        fence(Ordering::SeqCst);
        unsafe { self.common_write_u8(pci_common::DEVICE_STATUS, status) };
        fence(Ordering::SeqCst);
    }

    fn read_device_features(&self) -> u64 {
        let _g = self.cfg_lock.lock();
        unsafe {
            self.common_write_u32(pci_common::DEVICE_FEATURE_SELECT, 0);
            let lo = self.common_read_u32(pci_common::DEVICE_FEATURE) as u64;
            self.common_write_u32(pci_common::DEVICE_FEATURE_SELECT, 1);
            let hi = self.common_read_u32(pci_common::DEVICE_FEATURE) as u64;
            lo | (hi << 32)
        }
    }

    fn write_driver_features(&self, features: u64) {
        let _g = self.cfg_lock.lock();
        unsafe {
            self.common_write_u32(pci_common::DRIVER_FEATURE_SELECT, 0);
            self.common_write_u32(pci_common::DRIVER_FEATURE, features as u32);
            self.common_write_u32(pci_common::DRIVER_FEATURE_SELECT, 1);
            self.common_write_u32(pci_common::DRIVER_FEATURE, (features >> 32) as u32);
        }
    }

    fn num_queues(&self) -> u16 {
        unsafe { self.common_read_u16(pci_common::NUM_QUEUES) }
    }

    fn queue_max_size(&self, queue_idx: u16) -> u16 {
        let _g = self.cfg_lock.lock();
        unsafe {
            self.common_write_u16(pci_common::QUEUE_SELECT, queue_idx);
            self.common_read_u16(pci_common::QUEUE_SIZE)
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
        if size == 0 || !size.is_power_of_two() {
            return Err(Errno::EINVAL);
        }
        let _g = self.cfg_lock.lock();
        unsafe {
            self.common_write_u16(pci_common::QUEUE_SELECT, queue_idx);
            let max_sz = self.common_read_u16(pci_common::QUEUE_SIZE);
            if max_sz == 0 || size > max_sz {
                return Err(Errno::EINVAL);
            }
            self.common_write_u16(pci_common::QUEUE_SIZE, size);
            self.common_write_u32(pci_common::QUEUE_DESC_LO, desc_pa.as_u64() as u32);
            self.common_write_u32(pci_common::QUEUE_DESC_HI, (desc_pa.as_u64() >> 32) as u32);
            self.common_write_u32(pci_common::QUEUE_DRIVER_LO, avail_pa.as_u64() as u32);
            self.common_write_u32(pci_common::QUEUE_DRIVER_HI, (avail_pa.as_u64() >> 32) as u32);
            self.common_write_u32(pci_common::QUEUE_DEVICE_LO, used_pa.as_u64() as u32);
            self.common_write_u32(pci_common::QUEUE_DEVICE_HI, (used_pa.as_u64() >> 32) as u32);

            let notify_off = self.common_read_u16(pci_common::QUEUE_NOTIFY_OFF);
            let byte_off = (notify_off as u32).saturating_mul(self.notify_off_multiplier);
            if (queue_idx as usize) < MAX_CACHED_NOTIFY_QUEUES {
                self.notify_offsets[queue_idx as usize].store(byte_off, Ordering::Release);
            }

            fence(Ordering::SeqCst);
            self.common_write_u16(pci_common::QUEUE_ENABLE, 1);
            fence(Ordering::SeqCst);
        }
        Ok(())
    }

    fn notify_queue(&self, queue_idx: u16) {
        let byte_off = if (queue_idx as usize) < MAX_CACHED_NOTIFY_QUEUES {
            let cached = self.notify_offsets[queue_idx as usize].load(Ordering::Acquire);
            if cached != NOTIFY_OFFSET_UNSET {
                cached
            } else {
                let _g = self.cfg_lock.lock();
                let off = unsafe {
                    self.common_write_u16(pci_common::QUEUE_SELECT, queue_idx);
                    self.common_read_u16(pci_common::QUEUE_NOTIFY_OFF)
                };
                let bo = (off as u32).saturating_mul(self.notify_off_multiplier);
                self.notify_offsets[queue_idx as usize].store(bo, Ordering::Release);
                bo
            }
        } else {
            let _g = self.cfg_lock.lock();
            let off = unsafe {
                self.common_write_u16(pci_common::QUEUE_SELECT, queue_idx);
                self.common_read_u16(pci_common::QUEUE_NOTIFY_OFF)
            };
            (off as u32).saturating_mul(self.notify_off_multiplier)
        };

        let in_bounds = match byte_off.checked_add(2) {
            Some(end) => self.notify_len == 0 || end <= self.notify_len,
            None => false,
        };
        if in_bounds {
            fence(Ordering::SeqCst);
            unsafe {
                core::ptr::write_volatile(
                    self.notify_va.offset(byte_off as u64).as_mut_ptr::<u16>(),
                    queue_idx,
                );
            }
        }
    }

    fn ack_interrupt(&self) -> u32 {
        // Reading the ISR register automatically clears pending legacy PCI INTx interrupts.
        let isr = unsafe { core::ptr::read_volatile(self.isr_va.as_ptr::<u8>()) };
        isr as u32
    }

    fn read_config_u8(&self, offset: usize) -> u8 {
        match self.device_va {
            Some(va) if self.device_len == 0 || offset < self.device_len as usize => unsafe {
                core::ptr::read_volatile(va.offset(offset as u64).as_ptr::<u8>())
            },
            _ => 0,
        }
    }

    fn write_config_u8(&self, offset: usize, val: u8) {
        if let Some(va) = self.device_va {
            if self.device_len == 0 || offset < self.device_len as usize {
                unsafe {
                    core::ptr::write_volatile(va.offset(offset as u64).as_mut_ptr::<u8>(), val);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// VirtIO-MMIO v2 Transport (VirtIO 1.0 §4.2)
// ---------------------------------------------------------------------------

pub const VIRTIO_MMIO_MAGIC: u32 = 0x7472_6976; // "virt"
pub const VIRTIO_MMIO_VERSION_MODERN: u32 = 2;

mod mmio_reg {
    pub const MAGIC_VALUE: usize = 0x000;
    pub const VERSION: usize = 0x004;
    pub const DEVICE_ID: usize = 0x008;
    pub const VENDOR_ID: usize = 0x00C;
    pub const DEVICE_FEATURES: usize = 0x010;
    pub const DEVICE_FEATURES_SEL: usize = 0x014;
    pub const DRIVER_FEATURES: usize = 0x020;
    pub const DRIVER_FEATURES_SEL: usize = 0x024;
    pub const QUEUE_SEL: usize = 0x030;
    pub const QUEUE_NUM_MAX: usize = 0x034;
    pub const QUEUE_NUM: usize = 0x038;
    pub const QUEUE_READY: usize = 0x044;
    pub const QUEUE_NOTIFY: usize = 0x050;
    pub const INTERRUPT_STATUS: usize = 0x060;
    pub const INTERRUPT_ACK: usize = 0x064;
    pub const STATUS: usize = 0x070;
    pub const QUEUE_DESC_LOW: usize = 0x080;
    pub const QUEUE_DESC_HIGH: usize = 0x084;
    pub const QUEUE_DRIVER_LOW: usize = 0x090;
    pub const QUEUE_DRIVER_HIGH: usize = 0x094;
    pub const QUEUE_DEVICE_LOW: usize = 0x0A0;
    pub const QUEUE_DEVICE_HIGH: usize = 0x0A4;
    pub const CONFIG_SPACE: usize = 0x100;
}

/// VirtIO-MMIO v2 Modern transport (used on QEMU `aarch64` / `riscv64` `virt`).
pub struct VirtioMmioTransport {
    base_va: VirtAddr,
    device_id: u32,
    vendor_id: u32,
    cfg_lock: IrqSpinLock<()>,
}

unsafe impl Send for VirtioMmioTransport {}
unsafe impl Sync for VirtioMmioTransport {}

impl VirtioMmioTransport {
    /// Probe a physical VirtIO-MMIO slot. Returns `Ok(transport)` only if magic == `"virt"`,
    /// version == 2 (Modern), and `device_id != 0`.
    pub fn probe_phys(base_pa: PhysAddr) -> SysResult<Self> {
        Self::probe_virt(mmio_phys_to_virt(base_pa))
    }

    /// Probe an already-mapped virtual VirtIO-MMIO slot.
    pub fn probe_virt(base_va: VirtAddr) -> SysResult<Self> {
        if base_va.is_null() {
            return Err(Errno::ENODEV);
        }
        let magic = unsafe { core::ptr::read_volatile(base_va.offset(mmio_reg::MAGIC_VALUE as u64).as_ptr::<u32>()) };
        if magic != VIRTIO_MMIO_MAGIC {
            return Err(Errno::ENODEV);
        }
        let version = unsafe { core::ptr::read_volatile(base_va.offset(mmio_reg::VERSION as u64).as_ptr::<u32>()) };
        if version != VIRTIO_MMIO_VERSION_MODERN {
            return Err(Errno::EOPNOTSUPP);
        }
        let device_id = unsafe { core::ptr::read_volatile(base_va.offset(mmio_reg::DEVICE_ID as u64).as_ptr::<u32>()) };
        if device_id == 0 {
            return Err(Errno::ENODEV);
        }
        let vendor_id = unsafe { core::ptr::read_volatile(base_va.offset(mmio_reg::VENDOR_ID as u64).as_ptr::<u32>()) };

        Ok(Self {
            base_va,
            device_id,
            vendor_id,
            cfg_lock: IrqSpinLock::with_rank((), LockRank::Driver),
        })
    }

    #[inline]
    unsafe fn read_u32(&self, off: usize) -> u32 {
        core::ptr::read_volatile(self.base_va.offset(off as u64).as_ptr::<u32>())
    }

    #[inline]
    unsafe fn write_u32(&self, off: usize, val: u32) {
        core::ptr::write_volatile(self.base_va.offset(off as u64).as_mut_ptr::<u32>(), val);
    }
}

impl VirtioTransport for VirtioMmioTransport {
    fn device_id(&self) -> u32 {
        self.device_id
    }

    fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    fn status(&self) -> u8 {
        (unsafe { self.read_u32(mmio_reg::STATUS) } & 0xFF) as u8
    }

    fn set_status(&self, status: u8) {
        fence(Ordering::SeqCst);
        unsafe { self.write_u32(mmio_reg::STATUS, status as u32) };
        fence(Ordering::SeqCst);
    }

    fn read_device_features(&self) -> u64 {
        let _g = self.cfg_lock.lock();
        unsafe {
            self.write_u32(mmio_reg::DEVICE_FEATURES_SEL, 0);
            let lo = self.read_u32(mmio_reg::DEVICE_FEATURES) as u64;
            self.write_u32(mmio_reg::DEVICE_FEATURES_SEL, 1);
            let hi = self.read_u32(mmio_reg::DEVICE_FEATURES) as u64;
            lo | (hi << 32)
        }
    }

    fn write_driver_features(&self, features: u64) {
        let _g = self.cfg_lock.lock();
        unsafe {
            self.write_u32(mmio_reg::DRIVER_FEATURES_SEL, 0);
            self.write_u32(mmio_reg::DRIVER_FEATURES, features as u32);
            self.write_u32(mmio_reg::DRIVER_FEATURES_SEL, 1);
            self.write_u32(mmio_reg::DRIVER_FEATURES, (features >> 32) as u32);
        }
    }

    fn num_queues(&self) -> u16 {
        let _g = self.cfg_lock.lock();
        let mut count = 0u16;
        for q in 0..MAX_CACHED_NOTIFY_QUEUES as u16 {
            unsafe {
                self.write_u32(mmio_reg::QUEUE_SEL, q as u32);
                if self.read_u32(mmio_reg::QUEUE_NUM_MAX) == 0 {
                    break;
                }
            }
            count += 1;
        }
        count
    }

    fn queue_max_size(&self, queue_idx: u16) -> u16 {
        let _g = self.cfg_lock.lock();
        unsafe {
            self.write_u32(mmio_reg::QUEUE_SEL, queue_idx as u32);
            self.read_u32(mmio_reg::QUEUE_NUM_MAX) as u16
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
        if size == 0 || !size.is_power_of_two() {
            return Err(Errno::EINVAL);
        }
        let _g = self.cfg_lock.lock();
        unsafe {
            self.write_u32(mmio_reg::QUEUE_SEL, queue_idx as u32);
            let max_sz = self.read_u32(mmio_reg::QUEUE_NUM_MAX);
            if max_sz == 0 || (size as u32) > max_sz {
                return Err(Errno::EINVAL);
            }
            if self.read_u32(mmio_reg::QUEUE_READY) != 0 {
                self.write_u32(mmio_reg::QUEUE_READY, 0);
            }
            self.write_u32(mmio_reg::QUEUE_NUM, size as u32);
            self.write_u32(mmio_reg::QUEUE_DESC_LOW, desc_pa.as_u64() as u32);
            self.write_u32(mmio_reg::QUEUE_DESC_HIGH, (desc_pa.as_u64() >> 32) as u32);
            self.write_u32(mmio_reg::QUEUE_DRIVER_LOW, avail_pa.as_u64() as u32);
            self.write_u32(mmio_reg::QUEUE_DRIVER_HIGH, (avail_pa.as_u64() >> 32) as u32);
            self.write_u32(mmio_reg::QUEUE_DEVICE_LOW, used_pa.as_u64() as u32);
            self.write_u32(mmio_reg::QUEUE_DEVICE_HIGH, (used_pa.as_u64() >> 32) as u32);
            fence(Ordering::SeqCst);
            self.write_u32(mmio_reg::QUEUE_READY, 1);
            fence(Ordering::SeqCst);
        }
        Ok(())
    }

    fn notify_queue(&self, queue_idx: u16) {
        fence(Ordering::SeqCst);
        unsafe {
            self.write_u32(mmio_reg::QUEUE_NOTIFY, queue_idx as u32);
        }
    }

    fn ack_interrupt(&self) -> u32 {
        unsafe {
            let status = self.read_u32(mmio_reg::INTERRUPT_STATUS);
            if status != 0 {
                self.write_u32(mmio_reg::INTERRUPT_ACK, status);
            }
            status
        }
    }

    fn read_config_u8(&self, offset: usize) -> u8 {
        unsafe {
            core::ptr::read_volatile(
                self.base_va
                    .offset((mmio_reg::CONFIG_SPACE + offset) as u64)
                    .as_ptr::<u8>(),
            )
        }
    }

    fn write_config_u8(&self, offset: usize, val: u8) {
        unsafe {
            core::ptr::write_volatile(
                self.base_va
                    .offset((mmio_reg::CONFIG_SPACE + offset) as u64)
                    .as_mut_ptr::<u8>(),
                val,
            );
        }
    }
}
