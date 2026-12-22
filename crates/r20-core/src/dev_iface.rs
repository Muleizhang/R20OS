//! Device driver interface traits: block, network, GPU/framebuffer, input, and char devices.

use alloc::string::String;
use alloc::sync::Arc;

use crate::addr::PhysAddr;
use crate::errno::{Errno, SysResult};
use crate::mm_iface::FrameRef;
use crate::sync::{PollEvents, WaitQueue};

/// Block storage device interface (e.g. VirtIO-blk, NVMe, ramdisk).
pub trait BlockDevice: Send + Sync {
    /// Read blocks starting at logical block address `lba` into `buf` (multiple of `block_size`).
    fn read_blocks(&self, lba: u64, buf: &mut [u8]) -> SysResult<usize>;
    /// Write blocks starting at logical block address `lba` from `buf` (multiple of `block_size`).
    fn write_blocks(&self, lba: u64, buf: &[u8]) -> SysResult<usize>;
    /// Flush volatile write caches to persistent storage.
    fn flush(&self) -> SysResult<()>;
    /// Logical sector/block size in bytes (typically 512).
    fn block_size(&self) -> usize;
    /// Total number of logical blocks on this device.
    fn num_blocks(&self) -> u64;
    /// Number of hardware submission/completion queues supported.
    fn num_queues(&self) -> usize {
        1
    }
    /// Short human-readable device name (e.g. `"vda"`, `"vdb"`).
    fn name(&self) -> &str;
}

/// Network interface controller (NIC) trait (e.g. VirtIO-net, loopback).
pub trait NetDevice: Send + Sync {
    fn mac(&self) -> [u8; 6];
    fn mtu(&self) -> usize;
    fn num_queues(&self) -> usize {
        1
    }
    /// Fast lock-free hint returning `true` if any hardware RX queue may have completed frames
    /// ready to drain (allows `poll_devices_throttled` to skip backoff when RX data is waiting).
    fn has_rx_ready(&self) -> bool {
        true
    }
    /// Poll receive queue `queue` for the next Ethernet frame, copying into `buf`.
    /// Returns `Ok(Some(len))` if a frame was received, `Ok(None)` if no frame is pending.
    fn rx_poll(&self, queue: usize, buf: &mut [u8]) -> SysResult<Option<usize>>;
    /// Zero-alloc NAPI batch poll strictly on hardware RX queue `queue`, delivering up to
    /// `budget` frames to `on_frame` and returning the number of frames processed.
    fn rx_poll_batch(&self, queue: usize, budget: usize, on_frame: &mut dyn FnMut(&[u8])) -> usize {
        let mut buf = [0u8; 2048];
        let mut processed = 0usize;
        while processed < budget {
            match self.rx_poll(queue, &mut buf) {
                Ok(Some(len)) if len > 0 && len <= buf.len() => {
                    on_frame(&buf[..len]);
                    processed += 1;
                }
                _ => break,
            }
        }
        processed
    }
    /// Extended zero-allocation batch poll also reporting whether hardware validated L4 checksums
    /// (`csum_valid == true` when e.g. `VIRTIO_NET_HDR_F_DATA_VALID` or `NEEDS_CSUM` is set).
    fn rx_poll_batch_ex(
        &self,
        queue: usize,
        budget: usize,
        on_frame: &mut dyn FnMut(&[u8], bool),
    ) -> usize {
        self.rx_poll_batch(queue, budget, &mut |frame| on_frame(frame, false))
    }
    /// Submit an Ethernet frame `pkt` on transmit queue `queue`.
    fn tx_submit(&self, queue: usize, pkt: &[u8]) -> SysResult<()>;
    fn link_up(&self) -> bool;
    fn name(&self) -> &str;
}

/// Framebuffer / display geometry exposed by a [`GpuDevice`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct GpuDisplayInfo {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub bpp: u32,
    pub fb_pa: PhysAddr,
    pub fb_size: usize,
}

/// GPU / framebuffer display device trait (e.g. VirtIO-GPU, Bochs/simplefb).
pub trait GpuDevice: Send + Sync {
    fn display_info(&self) -> GpuDisplayInfo;
    fn flush_rect(&self, x: u32, y: u32, w: u32, h: u32) -> SysResult<()>;
    fn flush_all(&self) -> SysResult<()> {
        let info = self.display_info();
        self.flush_rect(0, 0, info.width, info.height)
    }
    /// Optional raw kernel pointer + byte length for direct framebuffer writes.
    fn fb_ptr(&self) -> Option<(*mut u8, usize)> {
        None
    }
    fn name(&self) -> &str;
}

/// Linux `evdev` event type constants.
pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_REL: u16 = 0x02;
pub const EV_ABS: u16 = 0x03;

/// Exact 24-byte Linux 64-bit `struct input_event` ABI layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct InputEvent {
    pub tv_sec: i64,
    pub tv_usec: i64,
    pub kind: u16,
    pub code: u16,
    pub value: i32,
}

const _: () = assert!(core::mem::size_of::<InputEvent>() == 24);

/// Live Linux `sysfs` capability bitmaps & `input_id` metadata exported by an [`InputDevice`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct InputSysfsCaps {
    pub ev: String,
    pub key: String,
    pub rel: String,
    pub abs: String,
    pub prop: String,
    pub bustype: u16,
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
}

/// Input device trait (keyboard, mouse, tablet — VirtIO-input / PS2).
pub trait InputDevice: Send + Sync {
    fn poll_event(&self) -> Option<InputEvent>;
    fn has_events(&self) -> bool;
    fn name(&self) -> &str;
    /// Optional live Linux `sysfs` capability bitmaps & `input_id` metadata (for `libudev`/`libinput`).
    fn sysfs_caps(&self) -> Option<InputSysfsCaps> {
        None
    }
}

/// Character device trait (serial console, `/dev/null`, `/dev/zero`, `/dev/urandom`, TTY).
pub trait CharDevice: Send + Sync {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize>;
    fn write(&self, buf: &[u8]) -> SysResult<usize>;
    fn ioctl(&self, _cmd: usize, _arg: usize) -> SysResult<usize> {
        Err(Errno::ENOTTY)
    }
    fn poll(&self, _events: PollEvents) -> PollEvents {
        PollEvents::POLLIN | PollEvents::POLLOUT
    }
    /// Optional targeted poll subscription hook (forwarded by `devfs::CharDeviceFile`).
    fn subscribe_poll(&self, _wq: &Arc<WaitQueue>) -> bool {
        false
    }
    /// Optional hardware poll flags (`POLL_HW_NET` / `POLL_HW_DRIVER`).
    fn hw_poll_flags(&self) -> u8 {
        0
    }
    /// Optional absolute monotonic deadline (ns) for timed readiness (e.g. DRM 60 Hz VBlank).
    fn next_poll_deadline_ns(&self) -> Option<u64> {
        None
    }
    /// Optional mmap backing frame hook (e.g. DRM dumb-buffer mappings via `/dev/dri/card0`).
    fn mmap_frame(&self, _page_offset: u64) -> SysResult<FrameRef> {
        Err(Errno::ENODEV)
    }
    /// Optional Linux `dev_t` (`makedev(major, minor)`) device number exposed via `stat.st_rdev`.
    fn dev_rdev(&self) -> u64 {
        0
    }
    fn name(&self) -> &str;
}
