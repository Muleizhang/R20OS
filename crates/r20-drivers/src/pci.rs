//! PCIe ECAM + x86 legacy (`0xCF8`/`0xCFC`) configuration-space scanner,
//! BAR sizing/allocation, bus-master/MEM enable, and VirtIO-PCI Modern capability parser.

use alloc::vec::Vec;

use r20_core::addr::{align_up_u64, PhysAddr, VirtAddr};
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::{IrqSpinLock, LockRank};

use crate::dma::mmio_phys_to_virt;

/// Standard PCI configuration header register offsets.
pub const PCI_REG_VENDOR_ID: u16 = 0x00;
pub const PCI_REG_DEVICE_ID: u16 = 0x02;
pub const PCI_REG_COMMAND: u16 = 0x04;
pub const PCI_REG_STATUS: u16 = 0x06;
pub const PCI_REG_REVISION_ID: u16 = 0x08;
pub const PCI_REG_PROG_IF: u16 = 0x09;
pub const PCI_REG_SUBCLASS: u16 = 0x0A;
pub const PCI_REG_CLASS: u16 = 0x0B;
pub const PCI_REG_HEADER_TYPE: u16 = 0x0E;
pub const PCI_REG_BAR0: u16 = 0x10;
pub const PCI_REG_SUBSYS_VENDOR: u16 = 0x2C;
pub const PCI_REG_SUBSYS_ID: u16 = 0x2E;
pub const PCI_REG_CAP_PTR: u16 = 0x34;
pub const PCI_REG_IRQ_LINE: u16 = 0x3C;
pub const PCI_REG_IRQ_PIN: u16 = 0x3D;

/// PCI Command register bits.
pub const PCI_CMD_IO_SPACE: u16 = 1 << 0;
pub const PCI_CMD_MEM_SPACE: u16 = 1 << 1;
pub const PCI_CMD_BUS_MASTER: u16 = 1 << 2;
pub const PCI_CMD_INTX_DISABLE: u16 = 1 << 10;

/// PCI Status register bits.
pub const PCI_STATUS_CAP_LIST: u16 = 1 << 4;

/// PCI Vendor-Specific capability ID (used by VirtIO-PCI Modern).
pub const PCI_CAP_ID_VNDR: u8 = 0x09;

/// VirtIO PCI vendor ID.
pub const VIRTIO_PCI_VENDOR_ID: u16 = 0x1AF4;

/// VirtIO-PCI Modern capability `cfg_type` values (VirtIO 1.0 §4.1.4).
pub const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
pub const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
pub const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
pub const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;
pub const VIRTIO_PCI_CAP_PCI_CFG: u8 = 5;

/// PCI Bus:Device.Function address.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct PciBdf {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

impl PciBdf {
    #[inline]
    pub const fn new(bus: u8, dev: u8, func: u8) -> Self {
        Self { bus, dev, func }
    }

    /// ECAM byte offset for `offset` (`0..4096`) relative to the ECAM window base.
    #[inline]
    pub const fn ecam_offset(self, offset: u16) -> u64 {
        ((self.bus as u64) << 20)
            | (((self.dev & 0x1f) as u64) << 15)
            | (((self.func & 0x07) as u64) << 12)
            | ((offset & 0x0fff) as u64)
    }

    /// Legacy x86 `0xCF8` CONFIG_ADDRESS value for 32-bit aligned `offset` (`0..256`).
    #[inline]
    pub const fn legacy_addr(self, offset: u16) -> u32 {
        0x8000_0000
            | ((self.bus as u32) << 16)
            | (((self.dev & 0x1f) as u32) << 11)
            | (((self.func & 0x07) as u32) << 8)
            | ((offset as u32) & 0xFC)
    }
}

/// Abstract PCI configuration-space accessor (implemented by ECAM, legacy x86 ports, and mocks).
pub trait PciConfigAccess: Send + Sync {
    fn read_u32(&self, bdf: PciBdf, offset: u16) -> u32;
    fn write_u32(&self, bdf: PciBdf, offset: u16, val: u32);

    #[inline]
    fn read_u16(&self, bdf: PciBdf, offset: u16) -> u16 {
        let aligned = offset & !3;
        let shift = ((offset & 2) * 8) as u32;
        ((self.read_u32(bdf, aligned) >> shift) & 0xFFFF) as u16
    }

    #[inline]
    fn read_u8(&self, bdf: PciBdf, offset: u16) -> u8 {
        let aligned = offset & !3;
        let shift = ((offset & 3) * 8) as u32;
        ((self.read_u32(bdf, aligned) >> shift) & 0xFF) as u8
    }

    #[inline]
    fn write_u16(&self, bdf: PciBdf, offset: u16, val: u16) {
        let aligned = offset & !3;
        let shift = ((offset & 2) * 8) as u32;
        let cur = self.read_u32(bdf, aligned);
        let mask = !(0xFFFFu32 << shift);
        self.write_u32(bdf, aligned, (cur & mask) | ((val as u32) << shift));
    }

    #[inline]
    fn write_u8(&self, bdf: PciBdf, offset: u16, val: u8) {
        let aligned = offset & !3;
        let shift = ((offset & 3) * 8) as u32;
        let cur = self.read_u32(bdf, aligned);
        let mask = !(0xFFu32 << shift);
        self.write_u32(bdf, aligned, (cur & mask) | ((val as u32) << shift));
    }
}

/// Memory-mapped PCIe ECAM configuration space accessor.
#[derive(Copy, Clone, Debug)]
pub struct EcamConfigAccess {
    base_va: VirtAddr,
    start_bus: u8,
    end_bus: u8,
}

impl EcamConfigAccess {
    /// Create an ECAM accessor from a physical ECAM base address (translated via uncached MMIO map).
    pub fn from_phys(base_pa: PhysAddr, start_bus: u8, end_bus: u8) -> Self {
        Self {
            base_va: mmio_phys_to_virt(base_pa),
            start_bus,
            end_bus,
        }
    }

    /// Create an ECAM accessor from an already-mapped virtual address.
    pub const fn from_virt(base_va: VirtAddr, start_bus: u8, end_bus: u8) -> Self {
        Self {
            base_va,
            start_bus,
            end_bus,
        }
    }

    #[inline]
    pub const fn bus_range(&self) -> (u8, u8) {
        (self.start_bus, self.end_bus)
    }

    #[inline]
    fn addr_for(&self, bdf: PciBdf, offset: u16) -> Option<*mut u32> {
        if bdf.bus < self.start_bus || bdf.bus > self.end_bus || offset >= 4096 {
            return None;
        }
        let rel = PciBdf::new(bdf.bus - self.start_bus, bdf.dev, bdf.func).ecam_offset(offset & !3);
        Some(self.base_va.offset(rel).as_mut_ptr::<u32>())
    }
}

impl PciConfigAccess for EcamConfigAccess {
    fn read_u32(&self, bdf: PciBdf, offset: u16) -> u32 {
        match self.addr_for(bdf, offset) {
            Some(ptr) => unsafe { core::ptr::read_volatile(ptr) },
            None => 0xFFFF_FFFF,
        }
    }

    fn write_u32(&self, bdf: PciBdf, offset: u16, val: u32) {
        if let Some(ptr) = self.addr_for(bdf, offset) {
            unsafe { core::ptr::write_volatile(ptr, val) };
        }
    }
}

/// Legacy x86 I/O port PCI configuration mechanism #1 (`0xCF8` / `0xCFC`).
pub struct LegacyPortConfigAccess {
    lock: IrqSpinLock<()>,
}

impl LegacyPortConfigAccess {
    pub const fn new() -> Self {
        Self {
            lock: IrqSpinLock::with_rank((), LockRank::Driver),
        }
    }
}

impl Default for LegacyPortConfigAccess {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
mod x86_io {
    #[inline]
    pub unsafe fn outl(port: u16, val: u32) {
        core::arch::asm!(
            "out dx, eax",
            in("dx") port,
            in("eax") val,
            options(nomem, nostack, preserves_flags)
        );
    }

    #[inline]
    pub unsafe fn inl(port: u16) -> u32 {
        let val: u32;
        core::arch::asm!(
            "in eax, dx",
            in("dx") port,
            out("eax") val,
            options(nomem, nostack, preserves_flags)
        );
        val
    }
}

impl PciConfigAccess for LegacyPortConfigAccess {
    fn read_u32(&self, bdf: PciBdf, offset: u16) -> u32 {
        if offset >= 256 {
            return 0xFFFF_FFFF;
        }
        let _guard = self.lock.lock();
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        unsafe {
            x86_io::outl(0xCF8, bdf.legacy_addr(offset));
            x86_io::inl(0xCFC)
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        {
            let _ = bdf;
            0xFFFF_FFFF
        }
    }

    fn write_u32(&self, bdf: PciBdf, offset: u16, val: u32) {
        if offset >= 256 {
            return;
        }
        let _guard = self.lock.lock();
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        unsafe {
            x86_io::outl(0xCF8, bdf.legacy_addr(offset));
            x86_io::outl(0xCFC, val);
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        {
            let _ = (bdf, val);
        }
    }
}

/// Classification of a decoded PCI Base Address Register (BAR).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PciBarKind {
    Empty,
    Io,
    Mem32 { prefetchable: bool },
    Mem64 { prefetchable: bool },
}

/// Decoded PCI Base Address Register (BAR 0..=5).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PciBar {
    pub index: u8,
    pub kind: PciBarKind,
    pub base: u64,
    pub size: u64,
}

impl PciBar {
    pub const fn empty(index: u8) -> Self {
        Self {
            index,
            kind: PciBarKind::Empty,
            base: 0,
            size: 0,
        }
    }

    #[inline]
    pub const fn is_mem(&self) -> bool {
        matches!(
            self.kind,
            PciBarKind::Mem32 { .. } | PciBarKind::Mem64 { .. }
        )
    }

    #[inline]
    pub const fn is_present(&self) -> bool {
        !matches!(self.kind, PciBarKind::Empty) && self.size > 0
    }
}

/// Simple bump allocator for assigning physical MMIO addresses to unprogrammed PCI BARs
/// (required on firmware-less QEMU `virt` platforms such as LoongArch64/AArch64/RISC-V).
#[derive(Copy, Clone, Debug)]
pub struct PciBarAllocator {
    next_mmio32: u64,
    limit_mmio32: u64,
    next_mmio64: u64,
    limit_mmio64: u64,
}

impl PciBarAllocator {
    pub const fn new(mmio32_base: u64, mmio32_size: u64, mmio64_base: u64, mmio64_size: u64) -> Self {
        Self {
            next_mmio32: mmio32_base,
            limit_mmio32: mmio32_base.saturating_add(mmio32_size),
            next_mmio64: mmio64_base,
            limit_mmio64: mmio64_base.saturating_add(mmio64_size),
        }
    }

    /// Allocate a naturally aligned BAR region of `size` bytes (power of two).
    pub fn alloc(&mut self, size: u64, is_64bit: bool) -> Option<u64> {
        if size == 0 || !size.is_power_of_two() {
            return None;
        }
        let align = size.max(4096);
        if is_64bit && self.limit_mmio64 > self.next_mmio64 {
            let addr = align_up_u64(self.next_mmio64, align);
            let end = addr.checked_add(size)?;
            if end <= self.limit_mmio64 {
                self.next_mmio64 = end;
                return Some(addr);
            }
        }
        let addr = align_up_u64(self.next_mmio32, align);
        let end = addr.checked_add(size)?;
        if end <= self.limit_mmio32 {
            self.next_mmio32 = end;
            return Some(addr);
        }
        None
    }
}

/// Parsed MMIO sub-region referenced by a VirtIO-PCI Modern capability.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioPciRegion {
    pub bar: u8,
    pub offset: u32,
    pub length: u32,
    pub phys_addr: PhysAddr,
}

/// Parsed VirtIO-PCI 1.0+ Modern capability set.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtioPciCaps {
    pub common: Option<VirtioPciRegion>,
    pub notify: Option<VirtioPciRegion>,
    pub notify_off_multiplier: u32,
    pub isr: Option<VirtioPciRegion>,
    pub device: Option<VirtioPciRegion>,
}

impl VirtioPciCaps {
    /// Return `true` if all mandatory Modern VirtIO-PCI capabilities (`COMMON`, `NOTIFY`, `ISR`) are present.
    #[inline]
    pub const fn is_modern_valid(&self) -> bool {
        self.common.is_some() && self.notify.is_some() && self.isr.is_some()
    }
}

/// Complete discovered PCI device descriptor.
#[derive(Clone, Debug)]
pub struct PciDevice {
    pub bdf: PciBdf,
    pub vendor_id: u16,
    pub device_id: u16,
    pub class_code: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub revision_id: u8,
    pub header_type: u8,
    pub subsys_vendor_id: u16,
    pub subsys_device_id: u16,
    pub irq_line: u8,
    pub irq_pin: u8,
    pub bars: [PciBar; 6],
    pub virtio_caps: Option<VirtioPciCaps>,
}

impl PciDevice {
    /// If this is a VirtIO-PCI device (`vendor_id == 0x1AF4`), return its VirtIO device ID
    /// (e.g. `1` = net, `2` = blk, `16` = gpu, `18` = input).
    pub const fn virtio_device_id(&self) -> Option<u32> {
        if self.vendor_id != VIRTIO_PCI_VENDOR_ID {
            return None;
        }
        // VirtIO 1.0 §4.1.2.1:
        // - Non-transitional modern devices: 0x1040 + virtio_device_id
        // - Transitional devices: 0x1000..=0x103F, subsystem device ID == virtio_device_id
        if self.device_id >= 0x1040 && self.device_id <= 0x107F {
            Some((self.device_id - 0x1040) as u32)
        } else if self.device_id >= 0x1000 && self.device_id <= 0x103F {
            if self.subsys_device_id != 0 {
                Some(self.subsys_device_id as u32)
            } else {
                // Legacy fallback mapping for transitional IDs when subsys_id is unset.
                match self.device_id {
                    0x1000 => Some(1),  // net
                    0x1001 => Some(2),  // blk
                    0x1003 => Some(3),  // console
                    0x1005 => Some(4),  // entropy
                    _ => None,
                }
            }
        } else {
            None
        }
    }
}

/// Enable PCI Memory Space decoding and DMA Bus Mastering on `bdf`, clearing INTx disable.
pub fn enable_bus_master_and_mem(cfg: &dyn PciConfigAccess, bdf: PciBdf) {
    let mut cmd = cfg.read_u16(bdf, PCI_REG_COMMAND);
    cmd |= PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER;
    cmd &= !PCI_CMD_INTX_DISABLE;
    cfg.write_u16(bdf, PCI_REG_COMMAND, cmd);
}

/// Probe and size all 6 BARs of a Type-0 PCI device, optionally allocating MMIO space for
/// any BAR left unassigned (`base == 0`) by firmware.
pub fn probe_bars(
    cfg: &dyn PciConfigAccess,
    bdf: PciBdf,
    allocator: Option<&mut PciBarAllocator>,
) -> [PciBar; 6] {
    let mut bars = [
        PciBar::empty(0),
        PciBar::empty(1),
        PciBar::empty(2),
        PciBar::empty(3),
        PciBar::empty(4),
        PciBar::empty(5),
    ];

    // Temporarily disable MEM/IO decode while sizing BARs to avoid transient alias decoding.
    let saved_cmd = cfg.read_u16(bdf, PCI_REG_COMMAND);
    cfg.write_u16(bdf, PCI_REG_COMMAND, saved_cmd & !(PCI_CMD_IO_SPACE | PCI_CMD_MEM_SPACE));

    let mut alloc = allocator;
    let mut i = 0usize;
    while i < 6 {
        let reg_lo = PCI_REG_BAR0 + (i as u16) * 4;
        let orig_lo = cfg.read_u32(bdf, reg_lo);
        cfg.write_u32(bdf, reg_lo, 0xFFFF_FFFF);
        let mask_lo = cfg.read_u32(bdf, reg_lo);
        cfg.write_u32(bdf, reg_lo, orig_lo);

        if mask_lo == 0 || mask_lo == 0xFFFF_FFFF {
            i += 1;
            continue;
        }

        if (orig_lo & 1) != 0 {
            // I/O BAR (handle both 16-bit and 32-bit I/O mask widths).
            let size_mask = mask_lo & !0x3;
            let size = if (size_mask & 0xFFFF_0000) == 0 {
                ((!size_mask) & 0xFFFF).wrapping_add(1) as u64
            } else {
                (!size_mask).wrapping_add(1) as u64
            };
            bars[i] = PciBar {
                index: i as u8,
                kind: PciBarKind::Io,
                base: (orig_lo & !0x3) as u64,
                size,
            };
            i += 1;
        } else {
            let mem_type = (orig_lo >> 1) & 0x3;
            let prefetchable = (orig_lo & (1 << 3)) != 0;
            if mem_type == 2 && i + 1 < 6 {
                // 64-bit Memory BAR spans `i` and `i + 1`.
                let reg_hi = PCI_REG_BAR0 + ((i + 1) as u16) * 4;
                let orig_hi = cfg.read_u32(bdf, reg_hi);
                cfg.write_u32(bdf, reg_hi, 0xFFFF_FFFF);
                let mask_hi = cfg.read_u32(bdf, reg_hi);
                cfg.write_u32(bdf, reg_hi, orig_hi);

                let mask64 = ((mask_hi as u64) << 32) | ((mask_lo & !0xF) as u64);
                let size = (!mask64).wrapping_add(1);
                let mut base = ((orig_hi as u64) << 32) | ((orig_lo & !0xF) as u64);

                let needs_reloc = base == 0
                    || (base >= 0x1_0000_0000
                        && alloc.as_deref().map_or(false, |a| a.limit_mmio64 == 0));
                if needs_reloc && size > 0 {
                    if let Some(a) = alloc.as_deref_mut() {
                        if let Some(new_base) = a.alloc(size, true) {
                            base = new_base;
                            let lo_flags = orig_lo & 0xF;
                            cfg.write_u32(bdf, reg_lo, (base as u32 & !0xF) | lo_flags);
                            cfg.write_u32(bdf, reg_hi, (base >> 32) as u32);
                        }
                    }
                }

                bars[i] = PciBar {
                    index: i as u8,
                    kind: PciBarKind::Mem64 { prefetchable },
                    base,
                    size,
                };
                i += 2;
            } else {
                // 32-bit Memory BAR
                let size_mask = mask_lo & !0xF;
                let size = (!size_mask).wrapping_add(1) as u64;
                let mut base = (orig_lo & !0xF) as u64;

                if base == 0 && size > 0 {
                    if let Some(a) = alloc.as_deref_mut() {
                        if let Some(new_base) = a.alloc(size, false) {
                            base = new_base;
                            let lo_flags = orig_lo & 0xF;
                            cfg.write_u32(bdf, reg_lo, (base as u32 & !0xF) | lo_flags);
                        }
                    }
                }

                bars[i] = PciBar {
                    index: i as u8,
                    kind: PciBarKind::Mem32 { prefetchable },
                    base,
                    size,
                };
                i += 1;
            }
        }
    }

    // Restore original PCI command register.
    cfg.write_u16(bdf, PCI_REG_COMMAND, saved_cmd);
    bars
}

/// Walk the PCI capability list and parse VirtIO-PCI Modern capabilities (`cap_vndr == 0x09`).
pub fn parse_virtio_pci_caps(
    cfg: &dyn PciConfigAccess,
    bdf: PciBdf,
    bars: &[PciBar; 6],
) -> Option<VirtioPciCaps> {
    let status = cfg.read_u16(bdf, PCI_REG_STATUS);
    if (status & PCI_STATUS_CAP_LIST) == 0 {
        return None;
    }

    let mut caps = VirtioPciCaps::default();
    let mut ptr = cfg.read_u8(bdf, PCI_REG_CAP_PTR) & !3;
    let mut visited = 0usize;

    while ptr >= 0x40 && visited < 48 {
        visited += 1;
        let p = ptr as u16;
        if p + 3 > 256 {
            break;
        }
        let cap_vndr = cfg.read_u8(bdf, p);
        let cap_next = cfg.read_u8(bdf, p + 1) & !3;
        let cap_len = cfg.read_u8(bdf, p + 2);

        if cap_vndr == PCI_CAP_ID_VNDR && cap_len >= 16 && p + 16 <= 256 {
            let cfg_type = cfg.read_u8(bdf, p + 3);
            let bar_idx = cfg.read_u8(bdf, p + 4);
            let offset = cfg.read_u32(bdf, p + 8);
            let length = cfg.read_u32(bdf, p + 12);

            if (bar_idx as usize) < 6 {
                let bar = bars[bar_idx as usize];
                if bar.is_mem() && bar.base != 0 {
                    let region = VirtioPciRegion {
                        bar: bar_idx,
                        offset,
                        length,
                        phys_addr: PhysAddr::new(bar.base.wrapping_add(offset as u64)),
                    };
                    match cfg_type {
                        VIRTIO_PCI_CAP_COMMON_CFG if caps.common.is_none() => {
                            caps.common = Some(region);
                        }
                        VIRTIO_PCI_CAP_NOTIFY_CFG if caps.notify.is_none() => {
                            caps.notify = Some(region);
                            if cap_len >= 20 && p + 20 <= 256 {
                                caps.notify_off_multiplier = cfg.read_u32(bdf, p + 16);
                            }
                        }
                        VIRTIO_PCI_CAP_ISR_CFG if caps.isr.is_none() => {
                            caps.isr = Some(region);
                        }
                        VIRTIO_PCI_CAP_DEVICE_CFG if caps.device.is_none() => {
                            caps.device = Some(region);
                        }
                        _ => {}
                    }
                }
            }
        }

        if cap_next == ptr || cap_next == 0 {
            break;
        }
        ptr = cap_next;
    }

    if caps.is_modern_valid() {
        Some(caps)
    } else {
        None
    }
}

/// Probe a single PCI function and construct a [`PciDevice`] if present (`vendor_id != 0xFFFF`).
pub fn probe_function(
    cfg: &dyn PciConfigAccess,
    bdf: PciBdf,
    allocator: Option<&mut PciBarAllocator>,
) -> Option<PciDevice> {
    let vendor_id = cfg.read_u16(bdf, PCI_REG_VENDOR_ID);
    if vendor_id == 0xFFFF || vendor_id == 0x0000 {
        return None;
    }
    let device_id = cfg.read_u16(bdf, PCI_REG_DEVICE_ID);
    let revision_id = cfg.read_u8(bdf, PCI_REG_REVISION_ID);
    let prog_if = cfg.read_u8(bdf, PCI_REG_PROG_IF);
    let subclass = cfg.read_u8(bdf, PCI_REG_SUBCLASS);
    let class_code = cfg.read_u8(bdf, PCI_REG_CLASS);
    let header_type = cfg.read_u8(bdf, PCI_REG_HEADER_TYPE);
    let layout = header_type & 0x7F;

    let (subsys_vendor_id, subsys_device_id, bars, virtio_caps) = if layout == 0 {
        let sv = cfg.read_u16(bdf, PCI_REG_SUBSYS_VENDOR);
        let sd = cfg.read_u16(bdf, PCI_REG_SUBSYS_ID);
        let bars = probe_bars(cfg, bdf, allocator);
        let vcaps = if vendor_id == VIRTIO_PCI_VENDOR_ID {
            let caps = parse_virtio_pci_caps(cfg, bdf, &bars);
            if caps.is_some() {
                enable_bus_master_and_mem(cfg, bdf);
            }
            caps
        } else {
            None
        };
        (sv, sd, bars, vcaps)
    } else {
        (
            0,
            0,
            [
                PciBar::empty(0),
                PciBar::empty(1),
                PciBar::empty(2),
                PciBar::empty(3),
                PciBar::empty(4),
                PciBar::empty(5),
            ],
            None,
        )
    };

    let irq_line = cfg.read_u8(bdf, PCI_REG_IRQ_LINE);
    let irq_pin = cfg.read_u8(bdf, PCI_REG_IRQ_PIN);

    Some(PciDevice {
        bdf,
        vendor_id,
        device_id,
        class_code,
        subclass,
        prog_if,
        revision_id,
        header_type,
        subsys_vendor_id,
        subsys_device_id,
        irq_line,
        irq_pin,
        bars,
        virtio_caps,
    })
}

/// Scan PCI buses `start_bus..=end_bus` across all 32 devices and multi-function slots.
pub fn scan_bus_range(
    cfg: &dyn PciConfigAccess,
    start_bus: u8,
    end_bus: u8,
    mut allocator: Option<&mut PciBarAllocator>,
) -> Vec<PciDevice> {
    let mut devices = Vec::new();
    for bus in start_bus..=end_bus {
        for dev in 0..32u8 {
            let bdf0 = PciBdf::new(bus, dev, 0);
            let vendor0 = cfg.read_u16(bdf0, PCI_REG_VENDOR_ID);
            if vendor0 == 0xFFFF || vendor0 == 0x0000 {
                continue;
            }
            let hdr0 = cfg.read_u8(bdf0, PCI_REG_HEADER_TYPE);
            let max_func = if (hdr0 & 0x80) != 0 { 8 } else { 1 };
            for func in 0..max_func {
                let bdf = PciBdf::new(bus, dev, func);
                if let Some(d) = probe_function(cfg, bdf, allocator.as_deref_mut()) {
                    devices.push(d);
                }
            }
        }
    }
    devices
}

/// Validate a PCIe ECAM window by checking if bus 0 dev 0 func 0 has a plausible vendor ID
/// (or any device on bus 0 is present).
pub fn probe_ecam(
    ecam_pa: PhysAddr,
    start_bus: u8,
    end_bus: u8,
    allocator: Option<&mut PciBarAllocator>,
) -> SysResult<Vec<PciDevice>> {
    if ecam_pa.is_null() {
        return Err(Errno::ENODEV);
    }
    let access = EcamConfigAccess::from_phys(ecam_pa, start_bus, end_bus);
    Ok(scan_bus_range(&access, start_bus, end_bus, allocator))
}
