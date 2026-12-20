//! R20 unified pure-Rust device driver stack:
//! - PCIe ECAM + x86 legacy (`0xCF8`/`0xCFC`) config-space scanner, BAR sizing/allocation,
//!   and VirtIO-PCI Modern capability parser (`pci`)
//! - Unified VirtIO 1.0+ transport (PCI Modern & MMIO v2) + Multi-Queue Split VirtQueue (`virtio`)
//! - VirtIO-Blk MQ (`virtio::blk`), VirtIO-Net MQ (`virtio::net`), VirtIO-GPU 2D (`virtio::gpu`),
//!   and VirtIO-Input (`virtio::input`)
//! - Standard Linux DRM/KMS dumb-buffer & PRIME `FileOps` with headless software fallback (`drm`)
//! - Standard Linux `evdev` `FileOps` (`evdev`)
//! - Serial Console + POSIX TTY line discipline + `/dev/ptmx` & `/dev/pts/N` PTYs (`tty`)

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod dma;
pub mod drm;
pub mod drm_kms;
pub mod evdev;
pub mod pci;
pub mod tty;
pub mod usercopy;
pub mod virtio;
pub mod vt;

#[cfg(test)]
mod tests;

pub use drm_kms::{open_drm_render, DrmCardCharDevice, DrmRenderCharDevice};
pub use evdev::EvdevClient;
pub use vt::open_vt;

use alloc::format;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use r20_core::addr::PhysAddr;
use r20_core::dev_iface::{BlockDevice, GpuDevice, NetDevice};
use r20_core::errno::{Errno, SysResult};
use r20_core::fdt::Fdt;
use r20_core::hal::{ArchKind, BootInfo};
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank};
use r20_core::vfs_iface::{FileOps, OpenFlags};

use crate::drm::{DrmDevice, SoftwareDisplayBackend};
use crate::evdev::{EvdevCharDevice, EvdevDevice};
use crate::pci::{
    probe_ecam, scan_bus_range, LegacyPortConfigAccess, PciBarAllocator, PciDevice,
};
use crate::tty::{PtyRegistry, SerialConsoleTty};
use crate::virtio::blk::VirtioBlk;
use crate::virtio::gpu::{GpuDisplayBackend, VirtioGpu};
use crate::virtio::input::VirtioInput;
use crate::virtio::net::VirtioNet;
use crate::virtio::transport::{
    VirtioMmioTransport, VirtioPciTransport, VirtioTransport, VIRTIO_DEV_BLK, VIRTIO_DEV_GPU,
    VIRTIO_DEV_INPUT, VIRTIO_DEV_NET,
};

static INITIALIZED: AtomicBool = AtomicBool::new(false);
static BLK_COUNTER: AtomicUsize = AtomicUsize::new(0);
static NET_COUNTER: AtomicUsize = AtomicUsize::new(0);
static GPU_COUNTER: AtomicUsize = AtomicUsize::new(0);

static CONSOLE_TTY: IrqSpinLock<Option<Arc<SerialConsoleTty>>> =
    IrqSpinLock::with_rank(None, LockRank::Driver);
static DRM_CARDS: IrqSpinLock<Vec<Arc<DrmDevice>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);
static EVDEV_DEVICES: IrqSpinLock<Vec<Arc<EvdevDevice>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);
static VIRTIO_INPUTS: IrqSpinLock<Vec<Arc<VirtioInput>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);

/// Probe buses (DTB VirtIO-MMIO, PCIe ECAM, x86 legacy PCI), initialize VirtIO 1.0
/// devices, set up serial console TTY, DRM/KMS `/dev/dri/card0` (with software fallback),
/// and evdev `/dev/input/event*`, and register all devices into [`KernelServices`].
pub fn init(boot_info: &BootInfo) {
    if INITIALIZED.swap(true, Ordering::AcqRel) {
        return;
    }

    // 1. Register Serial Console TTY (`/dev/console`, `/dev/tty`, `/dev/ttyS0`), VTs (`/dev/tty0..7`),
    //    POSIX PTY hooks (`/dev/ptmx`, `/dev/pts/*`), and periodic deferred driver poller.
    ensure_console_tty();
    vt::register_vt_devices();
    KernelServices::register_pty_hooks(open_ptmx, open_pts, list_pts_ids);
    KernelServices::register_ctty_hook(open_controlling_tty);
    KernelServices::register_driver_poller(poll_all_devices);

    // 2. Discover VirtIO transports from DTB/MMIO and PCIe/PCI.
    let mut transports: Vec<Arc<dyn VirtioTransport>> = Vec::new();
    let mut fdt_ecam: Option<(PhysAddr, u8, u8)> = None;

    if !boot_info.dtb_pa.is_null() {
        let dtb_va = boot_info.phys_to_virt(boot_info.dtb_pa);
        if let Ok(fdt) = unsafe { Fdt::from_ptr(dtb_va.as_ptr()) } {
            probe_fdt_virtio_mmio(&fdt, &mut transports);
            fdt_ecam = find_fdt_pci_ecam(&fdt);
        }
    }

    // Architecture fallback VirtIO-MMIO scan when no DTB VirtIO-MMIO nodes were found.
    if transports.is_empty() {
        match boot_info.arch {
            ArchKind::Riscv64 => {
                // QEMU riscv64 virt: 8 slots at 0x1000_1000..0x1000_8000 (stride 0x1000).
                for i in 0..8u64 {
                    let pa = PhysAddr::new(0x1000_1000 + i * 0x1000);
                    if let Ok(t) = VirtioMmioTransport::probe_phys(pa) {
                        transports.push(Arc::new(t));
                    }
                }
            }
            ArchKind::Aarch64 => {
                // QEMU aarch64 virt: 32 slots at 0x0a00_0000..0x0a00_3e00 (stride 0x200).
                for i in 0..32u64 {
                    let pa = PhysAddr::new(0x0a00_0000 + i * 0x200);
                    if let Ok(t) = VirtioMmioTransport::probe_phys(pa) {
                        transports.push(Arc::new(t));
                    }
                }
            }
            _ => {}
        }
    }

    // PCI / PCIe discovery.
    let pci_devs = discover_pci_devices(boot_info, fdt_ecam);
    for dev in &pci_devs {
        if let (Some(virtio_id), Some(caps)) = (dev.virtio_device_id(), dev.virtio_caps) {
            if let Ok(t) = VirtioPciTransport::from_caps(virtio_id, dev.vendor_id as u32, &caps) {
                transports.push(Arc::new(t));
            }
        }
    }

    // 3. Attach VirtIO drivers for every discovered transport.
    for transport in transports {
        attach_virtio_device(transport);
    }

    // 4. Guarantee `/dev/dri/card0` (`226:0`) and `/dev/dri/renderD128` (`226:128`) exist
    // (headless software display fallback when no VirtIO-GPU hardware is present).
    if DRM_CARDS.lock().is_empty() {
        if let Ok(sw) = SoftwareDisplayBackend::new_default() {
            let sw = Arc::new(sw);
            KernelServices::register_gpu_device(sw.clone());
            register_drm_backend(sw);
        }
    }
    if KernelServices::drm_render_dev().is_none() {
        let render = Arc::new(DrmRenderCharDevice::default_render());
        if KernelServices::char_device_by_name("dri/renderD128").is_none() {
            KernelServices::register_char_device(render.clone());
        }
        KernelServices::register_render_dev(render);
    }

    // 5. Guarantee `/dev/input/event0` (kbd) and `/dev/input/event1` (mouse) exist.
    if EVDEV_DEVICES.lock().is_empty() {
        let kbd = Arc::new(EvdevDevice::new_keyboard(0, "R20 Virtual Keyboard"));
        let mouse = Arc::new(EvdevDevice::new_mouse(1, "R20 Virtual Mouse"));
        KernelServices::register_input_device(kbd.clone());
        KernelServices::register_input_device(mouse.clone());
        KernelServices::register_char_device(Arc::new(EvdevCharDevice::new(kbd.clone())));
        KernelServices::register_char_device(Arc::new(EvdevCharDevice::new(mouse.clone())));
        let mut evs = EVDEV_DEVICES.lock();
        evs.push(kbd);
        evs.push(mouse);
    }

    r20_core::kinfo!(
        "r20-drivers ready: blk={} net={} gpu={} drm={} evdev={}",
        KernelServices::block_devices().len(),
        KernelServices::net_devices().len(),
        KernelServices::gpu_devices().len(),
        DRM_CARDS.lock().len(),
        EVDEV_DEVICES.lock().len()
    );
}

fn ensure_console_tty() -> Arc<SerialConsoleTty> {
    let mut slot = CONSOLE_TTY.lock();
    if let Some(ref tty) = *slot {
        return tty.clone();
    }
    let console = Arc::new(SerialConsoleTty::new("console"));
    KernelServices::register_char_device(console.clone());
    *slot = Some(console.clone());
    console
}

fn probe_fdt_virtio_mmio(fdt: &Fdt<'_>, out: &mut Vec<Arc<dyn VirtioTransport>>) {
    let mut nodes = [None; 32];
    let count = fdt.find_compatible("virtio,mmio", &mut nodes);
    let (ac, sc) = fdt.root_cells();
    for node in nodes.into_iter().take(count).flatten() {
        // QEMU virt uses (2, 2) cells for /soc or root virtio_mmio reg entries.
        let reg = node.reg(ac, sc).next().or_else(|| node.reg(2, 2).next());
        if let Some((base, _size)) = reg {
            if let Ok(t) = VirtioMmioTransport::probe_phys(PhysAddr::new(base)) {
                out.push(Arc::new(t));
            }
        }
    }
}

fn find_fdt_pci_ecam(fdt: &Fdt<'_>) -> Option<(PhysAddr, u8, u8)> {
    let mut nodes = [None; 4];
    let count = fdt.find_compatible("pci-host-ecam-generic", &mut nodes);
    if count == 0 {
        return None;
    }
    let node = nodes[0]?;
    let (ac, sc) = fdt.root_cells();
    let (base, size) = node.reg(ac, sc).next().or_else(|| node.reg(2, 2).next())?;
    let max_bus = ((size / (1 << 20)).saturating_sub(1)).min(15) as u8;
    Some((PhysAddr::new(base), 0, max_bus))
}

fn discover_pci_devices(
    boot_info: &BootInfo,
    fdt_ecam: Option<(PhysAddr, u8, u8)>,
) -> Vec<PciDevice> {
    match boot_info.arch {
        ArchKind::X86_64 => {
            // x86_64 QEMU q35: legacy config I/O (`0xCF8`/`0xCFC`) is always mapped and safe.
            let legacy = LegacyPortConfigAccess::new();
            let mut bar_alloc = PciBarAllocator::new(0xC000_0000, 0x2000_0000, 0, 0);
            scan_bus_range(&legacy, 0, 1, Some(&mut bar_alloc))
        }
        ArchKind::Loongarch64 => {
            // LoongArch64 QEMU virt: PCIe ECAM at 0x2000_0000, MMIO32 window at 0x4000_0000.
            let (ecam_pa, start_bus, end_bus) =
                fdt_ecam.unwrap_or((PhysAddr::new(0x2000_0000), 0, 1));
            let mut bar_alloc = PciBarAllocator::new(0x4000_0000, 0x2000_0000, 0, 0);
            probe_ecam(ecam_pa, start_bus, end_bus.min(1), Some(&mut bar_alloc)).unwrap_or_default()
        }
        ArchKind::Aarch64 | ArchKind::Riscv64 => {
            if let Some((ecam_pa, start_bus, end_bus)) = fdt_ecam {
                let mmio32_base = if boot_info.arch == ArchKind::Aarch64 {
                    0x1000_0000
                } else {
                    0x4000_0000
                };
                let mut bar_alloc = PciBarAllocator::new(mmio32_base, 0x2000_0000, 0, 0);
                probe_ecam(ecam_pa, start_bus, end_bus.min(1), Some(&mut bar_alloc))
                    .unwrap_or_default()
            } else {
                Vec::new()
            }
        }
    }
}

/// Instantiate and register the appropriate VirtIO 1.0 device driver for `transport`.
pub fn attach_virtio_device(transport: Arc<dyn VirtioTransport>) {
    match transport.device_id() {
        VIRTIO_DEV_BLK => {
            let idx = BLK_COUNTER.fetch_add(1, Ordering::Relaxed);
            let letter = (b'a' + (idx.min(25) as u8)) as char;
            let name = format!("vd{}", letter);
            if let Ok(blk) = VirtioBlk::new(name, transport) {
                r20_core::kinfo!(
                    "blk{}: mq={} ({}, {} blocks x {}B)",
                    idx,
                    blk.num_queues(),
                    blk.name(),
                    blk.num_blocks(),
                    blk.block_size()
                );
                KernelServices::register_block_device(Arc::new(blk));
            }
        }
        VIRTIO_DEV_NET => {
            let idx = NET_COUNTER.fetch_add(1, Ordering::Relaxed);
            let name = format!("eth{}", idx);
            if let Ok(net) = VirtioNet::new(name, transport) {
                let m = net.mac();
                r20_core::kinfo!(
                    "net{}: mq={} pairs ({}, mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}, mtu={}, ctrl_mq={})",
                    idx,
                    net.num_queues(),
                    net.name(),
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                    m[4],
                    m[5],
                    net.mtu(),
                    net.is_mq_enabled()
                );
                KernelServices::register_net_device(Arc::new(net));
            }
        }
        VIRTIO_DEV_GPU => {
            let idx = GPU_COUNTER.fetch_add(1, Ordering::Relaxed);
            let name = format!("virtio-gpu{}", idx);
            if let Ok(gpu) = VirtioGpu::new(name, transport) {
                let info = gpu.display_info();
                r20_core::kinfo!("gpu{}: {}x{} ({})", idx, info.width, info.height, gpu.name());
                let gpu = Arc::new(gpu);
                KernelServices::register_gpu_device(gpu.clone());
                register_drm_backend(gpu);
            }
        }
        VIRTIO_DEV_INPUT => {
            let minor = EVDEV_DEVICES.lock().len() as u32;
            if let Ok(input) = VirtioInput::new(minor, transport) {
                let evdev = input.evdev();
                KernelServices::register_input_device(input.clone());
                KernelServices::register_char_device(Arc::new(EvdevCharDevice::new(evdev.clone())));
                VIRTIO_INPUTS.lock().push(input);
                EVDEV_DEVICES.lock().push(evdev);
            }
        }
        _ => {}
    }
}

/// Register a [`GpuDisplayBackend`] as the next `/dev/dri/cardN` DRM/KMS device
/// (and register `dri/cardN` + primary `dri/renderD128` in [`KernelServices`]).
pub fn register_drm_backend(backend: Arc<dyn GpuDisplayBackend>) -> Arc<DrmDevice> {
    let (idx, card) = {
        let mut cards = DRM_CARDS.lock();
        let idx = cards.len() as u32;
        let card = Arc::new(DrmDevice::new(idx, backend));
        cards.push(card.clone());
        (idx, card)
    };

    let card_name = format!("dri/card{}", idx);
    if KernelServices::char_device_by_name(&card_name).is_none() {
        KernelServices::register_char_device(Arc::new(DrmCardCharDevice::new(idx, card.clone())));
    }
    if idx == 0 {
        let render = Arc::new(DrmRenderCharDevice::from_card(card.clone()));
        if KernelServices::char_device_by_name("dri/renderD128").is_none() {
            KernelServices::register_char_device(render.clone());
        }
        KernelServices::register_render_dev(render);
    }
    card
}

// ---------------------------------------------------------------------------
// Public device file accessors for `r20-vfs` (`devfs`) and `r20-kernel`
// ---------------------------------------------------------------------------

/// Open `/dev/dri/card<idx>` as a `FileOps` object.
pub fn open_drm_card(idx: usize) -> SysResult<Arc<dyn FileOps>> {
    // Lazily create headless software DRM card0 if `init` has not yet run.
    if idx == 0 && DRM_CARDS.lock().is_empty() {
        if let Ok(sw) = SoftwareDisplayBackend::new_default() {
            register_drm_backend(Arc::new(sw));
        }
    }
    DRM_CARDS
        .lock()
        .get(idx)
        .map(|c| c.clone() as Arc<dyn FileOps>)
        .ok_or(Errno::ENODEV)
}

/// Return the typed [`DrmDevice`] `Arc` for `/dev/dri/card<idx>` when registered.
pub(crate) fn drm_card_arc(idx: usize) -> Option<Arc<DrmDevice>> {
    DRM_CARDS.lock().get(idx).cloned()
}

/// Number of registered `/dev/dri/cardN` devices.
pub fn drm_card_count() -> usize {
    DRM_CARDS.lock().len()
}

/// Open `/dev/input/event<idx>` as an independent per-open [`EvdevClient`] `FileOps` object.
pub fn open_evdev(idx: usize) -> SysResult<Arc<dyn FileOps>> {
    open_evdev_with_flags(idx, OpenFlags::O_RDWR)
}

/// Open `/dev/input/event<idx>` with explicit [`OpenFlags`] as an independent [`EvdevClient`].
pub fn open_evdev_with_flags(idx: usize, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
    let dev = EVDEV_DEVICES
        .lock()
        .get(idx)
        .cloned()
        .ok_or(Errno::ENODEV)?;
    Ok(dev.open_client(flags))
}

/// Return the typed [`EvdevDevice`] handle for `/dev/input/event<idx>` (for sysfs capabilities).
pub fn evdev_device(idx: usize) -> Option<Arc<EvdevDevice>> {
    EVDEV_DEVICES.lock().get(idx).cloned()
}

/// Number of registered `/dev/input/eventN` devices.
pub fn evdev_count() -> usize {
    EVDEV_DEVICES.lock().len()
}

/// Open the global serial console TTY (`/dev/console`, `/dev/tty`, `/dev/ttyS0`).
pub fn open_console() -> Arc<dyn FileOps> {
    ensure_console_tty()
}

/// Return the underlying [`SerialConsoleTty`] handle (for UART IRQ input injection).
pub fn console_tty() -> Arc<SerialConsoleTty> {
    ensure_console_tty()
}

/// Open `/dev/ptmx`, allocating a fresh PTY master and registering `/dev/pts/N`.
pub fn open_ptmx(flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
    Ok(PtyRegistry::global().open_ptmx(flags)?)
}

/// Open `/dev/pts/<id>` slave terminal.
pub fn open_pts(id: u32, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
    Ok(PtyRegistry::global().open_slave(id, flags)?)
}

/// List currently active `/dev/pts/N` slave indices.
pub fn list_pts_ids() -> Vec<u32> {
    PtyRegistry::global().list_pts()
}

/// Resolve `/dev/tty` to the current session's controlling PTY (or `Ok(None)` for serial console).
pub fn open_controlling_tty(flags: OpenFlags) -> SysResult<Option<Arc<dyn FileOps>>> {
    PtyRegistry::global().open_controlling_tty(flags)
}

/// Bounded NAPI-style poll helper draining pending VirtIO-Input events and console UART RX.
/// Uses a zero-allocation stack snapshot for VirtIO-Input handles and throttles serial UART
/// port polling to avoid unnecessary I/O-port VMEXITs during high-frequency GUI epoll loops.
pub fn poll_all_devices() {
    static LAST_UART_POLL_TICK: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    let poll_uart = if let Some(hal) = KernelServices::hal() {
        let freq = hal.ticks_per_sec();
        if freq >= 1000 {
            let now = hal.ticks();
            let prev = LAST_UART_POLL_TICK.load(Ordering::Relaxed);
            // Poll serial COM1 at most once every ~1 ms during background driver sweeps.
            if now.saturating_sub(prev) >= freq / 1000 {
                LAST_UART_POLL_TICK.store(now, Ordering::Relaxed);
                true
            } else {
                false
            }
        } else {
            true
        }
    } else {
        true
    };
    if poll_uart {
        if let Some(tty) = CONSOLE_TTY.lock().clone() {
            tty.poll_uart_rx();
        }
    }

    let mut stack_inputs: [Option<Arc<VirtioInput>>; 8] =
        [None, None, None, None, None, None, None, None];
    let mut stack_len = 0usize;
    let mut overflow: Vec<Arc<VirtioInput>> = Vec::new();
    {
        let guard = VIRTIO_INPUTS.lock();
        if guard.len() <= stack_inputs.len() {
            for inp in guard.iter() {
                stack_inputs[stack_len] = Some(inp.clone());
                stack_len += 1;
            }
        } else {
            overflow = guard.clone();
        }
    }
    if overflow.is_empty() {
        for inp in stack_inputs.iter().take(stack_len).flatten() {
            let _ = inp.poll_events(64);
        }
    } else {
        for inp in overflow {
            let _ = inp.poll_events(64);
        }
    }
}
