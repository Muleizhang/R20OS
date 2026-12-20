//! Standard Linux DRM/KMS dumb-buffer character device (`/dev/dri/card0`)
//! implementing `r20_core::vfs_iface::FileOps` with mmap-backed dumb buffers,
//! PRIME handle<->FD sharing, vblank/page-flip events, and headless software fallback.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use core::mem::size_of;
use core::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{align_up, checked_align_up, PAGE_SIZE};
use r20_core::dev_iface::{GpuDevice, GpuDisplayInfo};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::FrameRef;
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents, RingBuf, WaitQueue};
use r20_core::vfs_iface::{makedev, FileMode, FileOps, KStat, OpenFlags, SeekFrom};

use crate::dma::{alloc_backing_pages, BackingPage, DmaBuffer};
use crate::drm_kms::{
    compute_dumb_buffer_checksum, connector_props_snapshot, dispatch_kms_ioctl, ClientCaps,
    CursorState, DrmClientFile, DrmKmsState, ScanoutStats,
};
use crate::usercopy::{
    copy_from_user_bytes, copy_to_user_bytes, read_user_slice, read_user_struct, write_user_slice,
    write_user_struct,
};
use crate::virtio::gpu::{
    GpuDisplayBackend, PersistentPresent, VirtioGpuMemEntry, DEFAULT_HEIGHT, DEFAULT_WIDTH,
    VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM, VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
    VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM,
};

// ---------------------------------------------------------------------------
// Exact 64-bit Linux DRM/KMS ioctl numbers & ABI structs (<drm/drm.h>, <drm/drm_mode.h>)
// ---------------------------------------------------------------------------

pub(crate) const IOC_NONE: u32 = 0;
pub(crate) const IOC_WRITE: u32 = 1;
pub(crate) const IOC_READ: u32 = 2;

pub(crate) const fn drm_ioc(dir: u32, nr: u32, size: usize) -> usize {
    ((dir << 30) | ((size as u32) << 16) | ((b'd' as u32) << 8) | nr) as usize
}

pub const DRM_IOCTL_VERSION: usize = drm_ioc(IOC_READ | IOC_WRITE, 0x00, size_of::<DrmVersion>());
pub const DRM_IOCTL_GEM_CLOSE: usize = drm_ioc(IOC_WRITE, 0x09, size_of::<DrmGemClose>());
pub const DRM_IOCTL_GET_CAP: usize = drm_ioc(IOC_READ | IOC_WRITE, 0x0C, size_of::<DrmGetCap>());
pub const DRM_IOCTL_SET_CLIENT_CAP: usize =
    drm_ioc(IOC_WRITE, 0x0D, size_of::<DrmSetClientCap>());
pub const DRM_IOCTL_SET_MASTER: usize = drm_ioc(IOC_NONE, 0x1E, 0);
pub const DRM_IOCTL_DROP_MASTER: usize = drm_ioc(IOC_NONE, 0x1F, 0);
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0x2D, size_of::<DrmPrimeHandle>());
pub const DRM_IOCTL_PRIME_FD_TO_HANDLE: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0x2E, size_of::<DrmPrimeHandle>());

pub const DRM_IOCTL_MODE_GETRESOURCES: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xA0, size_of::<DrmModeCardRes>());
pub const DRM_IOCTL_MODE_GETCRTC: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xA1, size_of::<DrmModeCrtc>());
pub const DRM_IOCTL_MODE_SETCRTC: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xA2, size_of::<DrmModeCrtc>());
pub const DRM_IOCTL_MODE_GETENCODER: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xA6, size_of::<DrmModeGetEncoder>());
pub const DRM_IOCTL_MODE_GETCONNECTOR: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xA7, size_of::<DrmModeGetConnector>());
pub const DRM_IOCTL_MODE_GETFB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xAD, size_of::<DrmModeFbCmd>());
pub const DRM_IOCTL_MODE_ADDFB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xAE, size_of::<DrmModeFbCmd>());
pub const DRM_IOCTL_MODE_RMFB: usize = drm_ioc(IOC_READ | IOC_WRITE, 0xAF, size_of::<u32>());
pub const DRM_IOCTL_MODE_PAGE_FLIP: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB0, size_of::<DrmModeCrtcPageFlip>());
pub const DRM_IOCTL_MODE_DIRTYFB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB1, size_of::<DrmModeFbDirtyCmd>());
pub const DRM_IOCTL_MODE_CREATE_DUMB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB2, size_of::<DrmModeCreateDumb>());
pub const DRM_IOCTL_MODE_MAP_DUMB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB3, size_of::<DrmModeMapDumb>());
pub const DRM_IOCTL_MODE_DESTROY_DUMB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB4, size_of::<DrmModeDestroyDumb>());
pub const DRM_IOCTL_MODE_ADDFB2: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB8, size_of::<DrmModeFbCmd2>());
pub const DRM_IOCTL_MODE_CLOSEFB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xD0, size_of::<DrmModeCloseFb>());

/// DRM capability IDs (`DRM_CAP_*`).
pub const DRM_CAP_DUMB_BUFFER: u64 = 0x1;
pub const DRM_CAP_VBLANK_HIGH_CRTC: u64 = 0x2;
pub const DRM_CAP_DUMB_PREFERRED_DEPTH: u64 = 0x3;
pub const DRM_CAP_DUMB_PREFER_SHADOW: u64 = 0x4;
pub const DRM_CAP_PRIME: u64 = 0x5;
pub const DRM_CAP_TIMESTAMP_MONOTONIC: u64 = 0x6;
pub const DRM_CAP_ASYNC_PAGE_FLIP: u64 = 0x7;
pub const DRM_CAP_CURSOR_WIDTH: u64 = 0x8;
pub const DRM_CAP_CURSOR_HEIGHT: u64 = 0x9;
pub const DRM_CAP_ADDFB2_MODIFIERS: u64 = 0x10;
pub const DRM_CAP_PAGE_FLIP_TARGET: u64 = 0x11;
pub const DRM_CAP_CRTC_IN_VBLANK_EVENT: u64 = 0x12;
pub const DRM_CAP_SYNCOBJ: u64 = 0x13;
pub const DRM_CAP_SYNCOBJ_TIMELINE: u64 = 0x14;
pub const DRM_CAP_ATOMIC_ASYNC_PAGE_FLIP: u64 = 0x15;

pub const DRM_PRIME_CAP_IMPORT: u64 = 0x1;
pub const DRM_PRIME_CAP_EXPORT: u64 = 0x2;

/// DRM connector/encoder/mode constants.
pub const DRM_MODE_CONNECTED: u32 = 1;
pub const DRM_MODE_CONNECTOR_VIRTUAL: u32 = 15;
pub const DRM_MODE_ENCODER_VIRTUAL: u32 = 5;
pub const DRM_MODE_TYPE_PREFERRED: u32 = 1 << 3;
pub const DRM_MODE_TYPE_DRIVER: u32 = 1 << 6;
pub const DRM_MODE_PAGE_FLIP_EVENT: u32 = 0x01;
pub const DRM_MODE_PAGE_FLIP_ASYNC: u32 = 0x02;
pub const DRM_EVENT_VBLANK: u32 = 0x01;
pub const DRM_EVENT_FLIP_COMPLETE: u32 = 0x02;

/// FourCC pixel format codes (`DRM_FORMAT_*`).
pub const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
pub const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
pub const DRM_FORMAT_XBGR8888: u32 = u32::from_le_bytes(*b"XB24");
pub const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");

/// Map a Linux DRM FourCC pixel format (`XR24`/`AR24`/`XB24`/`AB24`) to its exact
/// VirtIO-GPU 2D format constant (little-endian byte order).
pub const fn drm_format_to_virtio_gpu(pixel_format: u32) -> Option<u32> {
    match pixel_format {
        DRM_FORMAT_XRGB8888 => Some(VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM),
        DRM_FORMAT_ARGB8888 => Some(VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM),
        DRM_FORMAT_XBGR8888 => Some(VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM),
        DRM_FORMAT_ABGR8888 => Some(VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM),
        _ => None,
    }
}

/// Linux `<linux/dma-buf.h>` ioctl numbers & sync flags.
pub const DMA_BUF_IOCTL_SYNC: usize = 0x4008_6200;
pub const DMA_BUF_SET_NAME_A: usize = 0x4004_6201;
pub const DMA_BUF_SET_NAME_B: usize = 0x4008_6201;
pub const DMA_BUF_SET_NAME: usize = DMA_BUF_SET_NAME_B;
pub const DMA_BUF_SET_NAME_LEGACY: usize = 0x4008_6202;

pub const DMA_BUF_SYNC_READ: u64 = 1 << 0;
pub const DMA_BUF_SYNC_WRITE: u64 = 1 << 1;
pub const DMA_BUF_SYNC_RW: u64 = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE;
pub const DMA_BUF_SYNC_START: u64 = 0 << 2;
pub const DMA_BUF_SYNC_END: u64 = 1 << 2;
pub const DMA_BUF_SYNC_VALID_FLAGS_MASK: u64 = DMA_BUF_SYNC_RW | DMA_BUF_SYNC_END;
pub const DMA_BUF_NAME_LEN: usize = 32;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DmaBufSync {
    pub flags: u64,
}
const _: () = assert!(size_of::<DmaBufSync>() == 8);

/// Strictly distinct static KMS object IDs exposed by a single-head R20 DRM card
/// (zero ID collisions for `DRM_MODE_OBJECT_ANY` lookups in wlroots/libdrm).
pub const DRM_CONNECTOR_ID: u32 = 1;
pub const DRM_ENCODER_ID: u32 = 2;
pub const DRM_CRTC_ID: u32 = 3;
pub const DRM_PLANE_ID: u32 = 4;
pub const DRM_CURSOR_PLANE_ID: u32 = 5;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmVersion {
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
    pub _pad: u32,
    pub name_len: usize,
    pub name: usize,
    pub date_len: usize,
    pub date: usize,
    pub desc_len: usize,
    pub desc: usize,
}
const _: () = assert!(size_of::<DrmVersion>() == 64);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmGetCap {
    pub capability: u64,
    pub value: u64,
}
const _: () = assert!(size_of::<DrmGetCap>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmSetClientCap {
    pub capability: u64,
    pub value: u64,
}
const _: () = assert!(size_of::<DrmSetClientCap>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmGemClose {
    pub handle: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<DrmGemClose>() == 8);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmPrimeHandle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}
const _: () = assert!(size_of::<DrmPrimeHandle>() == 12);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeCardRes {
    pub fb_id_ptr: u64,
    pub crtc_id_ptr: u64,
    pub connector_id_ptr: u64,
    pub encoder_id_ptr: u64,
    pub count_fbs: u32,
    pub count_crtcs: u32,
    pub count_connectors: u32,
    pub count_encoders: u32,
    pub min_width: u32,
    pub max_width: u32,
    pub min_height: u32,
    pub max_height: u32,
}
const _: () = assert!(size_of::<DrmModeCardRes>() == 64);

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct DrmModeModeInfo {
    pub clock: u32,
    pub hdisplay: u16,
    pub hsync_start: u16,
    pub hsync_end: u16,
    pub htotal: u16,
    pub hskew: u16,
    pub vdisplay: u16,
    pub vsync_start: u16,
    pub vsync_end: u16,
    pub vtotal: u16,
    pub vscan: u16,
    pub vrefresh: u32,
    pub flags: u32,
    pub kind: u32,
    pub name: [u8; 32],
}
const _: () = assert!(size_of::<DrmModeModeInfo>() == 68);

impl Default for DrmModeModeInfo {
    fn default() -> Self {
        Self {
            clock: 0,
            hdisplay: 0,
            hsync_start: 0,
            hsync_end: 0,
            htotal: 0,
            hskew: 0,
            vdisplay: 0,
            vsync_start: 0,
            vsync_end: 0,
            vtotal: 0,
            vscan: 0,
            vrefresh: 0,
            flags: 0,
            kind: 0,
            name: [0u8; 32],
        }
    }
}

impl DrmModeModeInfo {
    pub fn standard_60hz(width: u32, height: u32) -> Self {
        let h = width as u16;
        let v = height as u16;
        let htotal = h.saturating_add(160);
        let vtotal = v.saturating_add(45);
        let clock = ((htotal as u32) * (vtotal as u32) * 60) / 1000;
        let mut name = [0u8; 32];
        // Format "<width>x<height>" without heap allocation.
        let mut tmp = [0u8; 32];
        let len = fmt_mode_name(width, height, &mut tmp);
        name[..len].copy_from_slice(&tmp[..len]);
        Self {
            clock,
            hdisplay: h,
            hsync_start: h.saturating_add(48),
            hsync_end: h.saturating_add(80),
            htotal,
            hskew: 0,
            vdisplay: v,
            vsync_start: v.saturating_add(3),
            vsync_end: v.saturating_add(9),
            vtotal,
            vscan: 0,
            vrefresh: 60,
            flags: 0,
            kind: DRM_MODE_TYPE_PREFERRED | DRM_MODE_TYPE_DRIVER,
            name,
        }
    }
}

fn fmt_mode_name(w: u32, h: u32, out: &mut [u8; 32]) -> usize {
    fn write_u32(mut v: u32, buf: &mut [u8], pos: &mut usize) {
        let mut digits = [0u8; 10];
        let mut n = 0;
        if v == 0 {
            digits[0] = b'0';
            n = 1;
        } else {
            while v > 0 {
                digits[n] = b'0' + (v % 10) as u8;
                v /= 10;
                n += 1;
            }
        }
        for i in (0..n).rev() {
            if *pos < buf.len() {
                buf[*pos] = digits[i];
                *pos += 1;
            }
        }
    }
    let mut pos = 0;
    write_u32(w, out, &mut pos);
    if pos < out.len() {
        out[pos] = b'x';
        pos += 1;
    }
    write_u32(h, out, &mut pos);
    pos
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeCrtc {
    pub set_connectors_ptr: u64,
    pub count_connectors: u32,
    pub crtc_id: u32,
    pub fb_id: u32,
    pub x: u32,
    pub y: u32,
    pub gamma_size: u32,
    pub mode_valid: u32,
    pub mode: DrmModeModeInfo,
}
const _: () = assert!(size_of::<DrmModeCrtc>() == 104);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeGetEncoder {
    pub encoder_id: u32,
    pub encoder_type: u32,
    pub crtc_id: u32,
    pub possible_crtcs: u32,
    pub possible_clones: u32,
}
const _: () = assert!(size_of::<DrmModeGetEncoder>() == 20);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeGetConnector {
    pub encoders_ptr: u64,
    pub modes_ptr: u64,
    pub props_ptr: u64,
    pub prop_values_ptr: u64,
    pub count_modes: u32,
    pub count_props: u32,
    pub count_encoders: u32,
    pub encoder_id: u32,
    pub connector_id: u32,
    pub connector_type: u32,
    pub connector_type_id: u32,
    pub connection: u32,
    pub mm_width: u32,
    pub mm_height: u32,
    pub subpixel: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<DrmModeGetConnector>() == 80);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeCreateDumb {
    pub height: u32,
    pub width: u32,
    pub bpp: u32,
    pub flags: u32,
    pub handle: u32,
    pub pitch: u32,
    pub size: u64,
}
const _: () = assert!(size_of::<DrmModeCreateDumb>() == 32);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeMapDumb {
    pub handle: u32,
    pub pad: u32,
    pub offset: u64,
}
const _: () = assert!(size_of::<DrmModeMapDumb>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeDestroyDumb {
    pub handle: u32,
}
const _: () = assert!(size_of::<DrmModeDestroyDumb>() == 4);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeFbCmd {
    pub fb_id: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub bpp: u32,
    pub depth: u32,
    pub handle: u32,
}
const _: () = assert!(size_of::<DrmModeFbCmd>() == 28);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeFbCmd2 {
    pub fb_id: u32,
    pub width: u32,
    pub height: u32,
    pub pixel_format: u32,
    pub flags: u32,
    pub handles: [u32; 4],
    pub pitches: [u32; 4],
    pub offsets: [u32; 4],
    pub _pad: u32,
    pub modifier: [u64; 4],
}
const _: () = assert!(size_of::<DrmModeFbCmd2>() == 104);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeCloseFb {
    pub fb_id: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<DrmModeCloseFb>() == 8);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmClipRect {
    pub x1: u16,
    pub y1: u16,
    pub x2: u16,
    pub y2: u16,
}
const _: () = assert!(size_of::<DrmClipRect>() == 8);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeFbDirtyCmd {
    pub fb_id: u32,
    pub flags: u32,
    pub color: u32,
    pub num_clips: u32,
    pub clips_ptr: u64,
}
const _: () = assert!(size_of::<DrmModeFbDirtyCmd>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DrmModeCrtcPageFlip {
    pub crtc_id: u32,
    pub fb_id: u32,
    pub flags: u32,
    pub reserved: u32,
    pub user_data: u64,
}
const _: () = assert!(size_of::<DrmModeCrtcPageFlip>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmEventVblank {
    pub kind: u32,
    pub length: u32,
    pub user_data: u64,
    pub tv_sec: u32,
    pub tv_usec: u32,
    pub sequence: u32,
    pub crtc_id: u32,
}
const _: () = assert!(size_of::<DrmEventVblank>() == 32);

// Compile-time checks verifying exact 64-bit Linux DRM ioctl command values.
const _: () = assert!(DRM_IOCTL_VERSION == 0xC040_6400);
const _: () = assert!(DRM_IOCTL_GET_CAP == 0xC010_640C);
const _: () = assert!(DRM_IOCTL_PRIME_HANDLE_TO_FD == 0xC00C_642D);
const _: () = assert!(DRM_IOCTL_PRIME_FD_TO_HANDLE == 0xC00C_642E);
const _: () = assert!(DRM_IOCTL_MODE_GETRESOURCES == 0xC040_64A0);
const _: () = assert!(DRM_IOCTL_MODE_GETCRTC == 0xC068_64A1);
const _: () = assert!(DRM_IOCTL_MODE_SETCRTC == 0xC068_64A2);
const _: () = assert!(DRM_IOCTL_MODE_GETENCODER == 0xC014_64A6);
const _: () = assert!(DRM_IOCTL_MODE_GETCONNECTOR == 0xC050_64A7);
const _: () = assert!(DRM_IOCTL_MODE_ADDFB == 0xC01C_64AE);
const _: () = assert!(DRM_IOCTL_MODE_RMFB == 0xC004_64AF);
const _: () = assert!(DRM_IOCTL_MODE_PAGE_FLIP == 0xC018_64B0);
const _: () = assert!(DRM_IOCTL_MODE_DIRTYFB == 0xC018_64B1);
const _: () = assert!(DRM_IOCTL_MODE_CREATE_DUMB == 0xC020_64B2);
const _: () = assert!(DRM_IOCTL_MODE_MAP_DUMB == 0xC010_64B3);
const _: () = assert!(DRM_IOCTL_MODE_DESTROY_DUMB == 0xC004_64B4);
const _: () = assert!(DRM_IOCTL_MODE_ADDFB2 == 0xC068_64B8);
const _: () = assert!(DRM_IOCTL_MODE_CLOSEFB == 0xC008_64D0);

// ---------------------------------------------------------------------------
// Software headless fallback display backend
// ---------------------------------------------------------------------------

struct SwResource {
    width: u32,
    height: u32,
    format: u32,
    backing_len: usize,
}

/// Software fallback display backend used when no VirtIO-GPU hardware is attached
/// (e.g. headless QEMU `-nographic`). Implements both [`GpuDevice`] and [`GpuDisplayBackend`].
pub struct SoftwareDisplayBackend {
    width: u32,
    height: u32,
    fb: Option<DmaBuffer>,
    next_res_id: AtomicU32,
    flush_count: AtomicU64,
    active_scanout_res: AtomicU32,
    cursor_updates: AtomicU64,
    cursor_moves: AtomicU64,
    cursor_visible: AtomicBool,
    resources: IrqSpinLock<BTreeMap<u32, SwResource>>,
}

impl SoftwareDisplayBackend {
    pub fn new(width: u32, height: u32) -> SysResult<Self> {
        let w = width.max(64);
        let h = height.max(64);
        let fb_size = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(Errno::ENOMEM)?;
        // Best-effort contiguous fallback framebuffer (still succeeds headless even under tight RAM).
        let fb = DmaBuffer::alloc_zeroed(fb_size).ok();
        Ok(Self {
            width: w,
            height: h,
            fb,
            next_res_id: AtomicU32::new(2),
            flush_count: AtomicU64::new(0),
            active_scanout_res: AtomicU32::new(0),
            cursor_updates: AtomicU64::new(0),
            cursor_moves: AtomicU64::new(0),
            cursor_visible: AtomicBool::new(false),
            resources: IrqSpinLock::with_rank(BTreeMap::new(), LockRank::File),
        })
    }

    pub fn new_default() -> SysResult<Self> {
        Self::new(DEFAULT_WIDTH, DEFAULT_HEIGHT)
    }

    pub fn flush_count(&self) -> u64 {
        self.flush_count.load(Ordering::Relaxed)
    }

    pub fn cursor_update_count(&self) -> u64 {
        self.cursor_updates.load(Ordering::Relaxed)
    }

    pub fn cursor_move_count(&self) -> u64 {
        self.cursor_moves.load(Ordering::Relaxed)
    }

    pub fn cursor_visible(&self) -> bool {
        self.cursor_visible.load(Ordering::Acquire)
    }

    pub fn active_scanout_resource(&self) -> u32 {
        self.active_scanout_res.load(Ordering::Acquire)
    }

    pub fn resource_count(&self) -> usize {
        self.resources.lock().len()
    }

    /// Return the VirtIO-GPU 2D pixel format recorded for `res_id`, if present.
    pub fn resource_format(&self, res_id: u32) -> Option<u32> {
        self.resources.lock().get(&res_id).map(|r| r.format)
    }
}

impl GpuDisplayBackend for SoftwareDisplayBackend {
    fn driver_name(&self) -> &'static str {
        "r20_swdrm"
    }

    fn preferred_mode(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn alloc_resource_id(&self) -> u32 {
        self.next_res_id.fetch_add(1, Ordering::Relaxed)
    }

    fn create_resource_2d(&self, res_id: u32, format: u32, width: u32, height: u32) -> SysResult<()> {
        self.resources.lock().insert(
            res_id,
            SwResource {
                width,
                height,
                format,
                backing_len: 0,
            },
        );
        Ok(())
    }

    fn attach_backing(&self, res_id: u32, entries: &[VirtioGpuMemEntry]) -> SysResult<()> {
        let mut res = self.resources.lock();
        let r = res.get_mut(&res_id).ok_or(Errno::ENOENT)?;
        r.backing_len = entries.iter().map(|e| e.length as usize).sum();
        let _ = (r.width, r.height, r.format);
        Ok(())
    }

    fn set_scanout(&self, _scanout_id: u32, res_id: u32, _width: u32, _height: u32) -> SysResult<()> {
        if res_id != 0 && !self.resources.lock().contains_key(&res_id) {
            return Err(Errno::ENOENT);
        }
        self.active_scanout_res.store(res_id, Ordering::Release);
        Ok(())
    }

    fn transfer_to_host_2d(
        &self,
        res_id: u32,
        _x: u32,
        _y: u32,
        _w: u32,
        _h: u32,
        _offset: u64,
    ) -> SysResult<()> {
        if !self.resources.lock().contains_key(&res_id) {
            return Err(Errno::ENOENT);
        }
        Ok(())
    }

    fn resource_flush(&self, res_id: u32, _x: u32, _y: u32, _w: u32, _h: u32) -> SysResult<()> {
        if !self.resources.lock().contains_key(&res_id) {
            return Err(Errno::ENOENT);
        }
        self.flush_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn resource_unref(&self, res_id: u32) -> SysResult<()> {
        self.resources.lock().remove(&res_id);
        if self.active_scanout_res.load(Ordering::Acquire) == res_id {
            self.active_scanout_res.store(0, Ordering::Release);
        }
        Ok(())
    }

    fn update_cursor_2d(
        &self,
        _scanout_id: u32,
        _x: i32,
        _y: i32,
        _hot_x: i32,
        _hot_y: i32,
        img: Option<(&[BackingPage], u32, u32, u32)>,
    ) -> SysResult<bool> {
        self.cursor_visible.store(img.is_some(), Ordering::Release);
        self.cursor_updates.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    fn move_cursor_2d(
        &self,
        _scanout_id: u32,
        _x: i32,
        _y: i32,
        _hot_x: i32,
        _hot_y: i32,
    ) -> SysResult<bool> {
        if !self.cursor_visible.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.cursor_moves.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }
}

impl GpuDevice for SoftwareDisplayBackend {
    fn display_info(&self) -> GpuDisplayInfo {
        GpuDisplayInfo {
            width: self.width,
            height: self.height,
            stride: self.width * 4,
            bpp: 32,
            fb_pa: self.fb.as_ref().map(|b| b.pa()).unwrap_or(r20_core::addr::PhysAddr::ZERO),
            fb_size: (self.width as usize) * (self.height as usize) * 4,
        }
    }

    fn flush_rect(&self, _x: u32, _y: u32, _w: u32, _h: u32) -> SysResult<()> {
        self.flush_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn fb_ptr(&self) -> Option<(*mut u8, usize)> {
        self.fb
            .as_ref()
            .map(|b| (b.as_mut_ptr(), (self.width as usize) * (self.height as usize) * 4))
    }

    fn name(&self) -> &str {
        "swfb0"
    }
}

// ---------------------------------------------------------------------------
// Dumb buffer + PRIME DMA-BUF file object
// ---------------------------------------------------------------------------

/// Page-backed DRM dumb buffer linked to a backend 2D resource ID.
pub struct DumbBuffer {
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub pitch: u32,
    pub size: usize,
    pub resource_id: u32,
    pub mmap_base_page: u64,
    pub pages: Vec<BackingPage>,
    backend: Arc<dyn GpuDisplayBackend>,
}

impl DumbBuffer {
    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> usize {
        if offset >= self.size || dst.is_empty() {
            return 0;
        }
        let max_len = dst.len().min(self.size - offset);
        let mut done = 0usize;
        while done < max_len {
            let pos = offset + done;
            let page_idx = pos / PAGE_SIZE;
            let page_off = pos % PAGE_SIZE;
            let n = self.pages[page_idx].read_at(page_off, &mut dst[done..max_len]);
            if n == 0 {
                break;
            }
            done += n;
        }
        done
    }

    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> usize {
        if offset >= self.size || src.is_empty() {
            return 0;
        }
        let max_len = src.len().min(self.size - offset);
        let mut done = 0usize;
        while done < max_len {
            let pos = offset + done;
            let page_idx = pos / PAGE_SIZE;
            let page_off = pos % PAGE_SIZE;
            let n = self.pages[page_idx].write_at(page_off, &src[done..max_len]);
            if n == 0 {
                break;
            }
            done += n;
        }
        done
    }

    pub fn mmap_frame(&self, page_index: u64) -> SysResult<FrameRef> {
        let idx = page_index as usize;
        self.pages
            .get(idx)
            .map(|p| p.frame_ref())
            .ok_or(Errno::EINVAL)
    }
}

impl Drop for DumbBuffer {
    fn drop(&mut self) {
        let _ = self.backend.resource_unref(self.resource_id);
    }
}

/// Exported DRM PRIME DMA-BUF file object wrapping a shared [`DumbBuffer`].
/// Can be passed across processes via `AF_UNIX` `SCM_RIGHTS` and `mmap`'d zero-copy.
/// Supports `lseek(SEEK_SET/CUR/END)`, offset-aware `read`/`write`, `DMA_BUF_IOCTL_SYNC`,
/// and `DMA_BUF_SET_NAME` required by upstream `wlroots` / `Mesa` / `Pixman`.
pub struct DrmPrimeFile {
    buffer: Arc<DumbBuffer>,
    offset: AtomicU64,
    flags: IrqSpinLock<OpenFlags>,
    name: IrqSpinLock<Option<String>>,
}

impl DrmPrimeFile {
    pub fn new(buffer: Arc<DumbBuffer>, flags: OpenFlags) -> Self {
        Self {
            buffer,
            offset: AtomicU64::new(0),
            flags: IrqSpinLock::with_rank(flags, LockRank::File),
            name: IrqSpinLock::with_rank(None, LockRank::File),
        }
    }

    #[inline]
    pub fn buffer(&self) -> &Arc<DumbBuffer> {
        &self.buffer
    }

    /// Return the debug name set via `DMA_BUF_SET_NAME`, if any.
    pub fn dma_buf_name(&self) -> Option<String> {
        self.name.lock().clone()
    }
}

impl FileOps for DrmPrimeFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let pos = self.offset.load(Ordering::Acquire) as usize;
        let n = self.buffer.read_bytes(pos, buf);
        self.offset
            .store(pos.saturating_add(n) as u64, Ordering::Release);
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let pos = self.offset.load(Ordering::Acquire) as usize;
        let n = self.buffer.write_bytes(pos, buf);
        self.offset
            .store(pos.saturating_add(n) as u64, Ordering::Release);
        Ok(n)
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        Ok(self.buffer.read_bytes(offset as usize, buf))
    }

    fn pwrite(&self, offset: u64, buf: &[u8]) -> SysResult<usize> {
        Ok(self.buffer.write_bytes(offset as usize, buf))
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let size = self.buffer.size as i64;
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let next = match pos {
            SeekFrom::Start(off) => {
                if off > i64::MAX as u64 {
                    return Err(Errno::EINVAL);
                }
                off as i64
            }
            SeekFrom::Current(delta) => cur.checked_add(delta).ok_or(Errno::EOVERFLOW)?,
            SeekFrom::End(delta) => size.checked_add(delta).ok_or(Errno::EOVERFLOW)?,
        };
        if next < 0 {
            return Err(Errno::EINVAL);
        }
        self.offset.store(next as u64, Ordering::Release);
        Ok(next as u64)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        match cmd {
            DMA_BUF_IOCTL_SYNC => {
                let sync: DmaBufSync = read_user_struct(arg)?;
                if (sync.flags & !DMA_BUF_SYNC_VALID_FLAGS_MASK) != 0
                    || (sync.flags & DMA_BUF_SYNC_RW) == 0
                {
                    return Err(Errno::EINVAL);
                }
                fence(Ordering::SeqCst);
                Ok(0)
            }
            DMA_BUF_SET_NAME_A | DMA_BUF_SET_NAME_B | DMA_BUF_SET_NAME_LEGACY => {
                if arg == 0 {
                    return Err(Errno::EFAULT);
                }
                let mut raw = Vec::new();
                for i in 0..DMA_BUF_NAME_LEN {
                    let mut b = [0u8; 1];
                    copy_from_user_bytes(&mut b, arg + i)?;
                    if b[0] == 0 {
                        break;
                    }
                    raw.push(b[0]);
                }
                let label = String::from_utf8_lossy(&raw).into_owned();
                *self.name.lock() = Some(label);
                Ok(0)
            }
            _ => Err(Errno::ENOTTY),
        }
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.buffer.mmap_frame(page_offset)
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::reg(0o660).bits(),
            st_nlink: 1,
            st_size: self.buffer.size as i64,
            st_blksize: PAGE_SIZE as i64,
            st_blocks: (self.buffer.size / 512) as i64,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        *self.flags.lock()
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        *self.flags.lock() = flags;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// PRIME FD hook (allows `r20-abi` to bridge PRIME ioctls directly into process FdTable,
// while falling back to a local registry when running standalone or in host unit tests)
// ---------------------------------------------------------------------------

pub type PrimeInstallFdFn = fn(Arc<dyn FileOps>, u32) -> SysResult<i32>;
pub type PrimeLookupFdFn = fn(i32) -> SysResult<Arc<dyn FileOps>>;

static PRIME_INSTALL_HOOK: AtomicUsize = AtomicUsize::new(0);
static PRIME_LOOKUP_HOOK: AtomicUsize = AtomicUsize::new(0);
static FALLBACK_PRIME_NEXT_FD: AtomicI32 = AtomicI32::new(1000);
static FALLBACK_PRIME_TABLE: IrqSpinLock<BTreeMap<i32, Arc<DrmPrimeFile>>> =
    IrqSpinLock::with_rank(BTreeMap::new(), LockRank::File);
static FALLBACK_DRM_FD_TABLE: IrqSpinLock<BTreeMap<i32, Arc<dyn FileOps>>> =
    IrqSpinLock::with_rank(BTreeMap::new(), LockRank::File);

/// Register process FD-table hooks used by `DRM_IOCTL_PRIME_HANDLE_TO_FD` / `FD_TO_HANDLE`.
pub fn register_prime_fd_hooks(install: PrimeInstallFdFn, lookup: PrimeLookupFdFn) {
    PRIME_INSTALL_HOOK.store(install as usize, Ordering::Release);
    PRIME_LOOKUP_HOOK.store(lookup as usize, Ordering::Release);
}

/// Install an arbitrary DRM-created `FileOps` (PRIME dma-buf or DRM lease client FD) into
/// the calling process's FD table, falling back to a local registry in standalone host tests.
pub(crate) fn install_drm_fd(file: Arc<dyn FileOps>, flags: u32) -> SysResult<i32> {
    let hook = PRIME_INSTALL_HOOK.load(Ordering::Acquire);
    if hook != 0 {
        let f: PrimeInstallFdFn = unsafe { core::mem::transmute(hook) };
        return f(file, flags);
    }
    let cloexec = (flags & OpenFlags::O_CLOEXEC.bits()) != 0;
    // Prefer the global process FD bridge installed by `r20-abi::init()` (`KernelServices::register_fd_hooks`).
    if let Some(res) = KernelServices::fd_insert(file.clone(), cloexec) {
        return res;
    }
    if let Some(sched) = KernelServices::sched() {
        match sched.current_fd_insert(file.clone(), cloexec) {
            Ok(fd) => return Ok(fd),
            Err(Errno::ENOSYS) => {}
            Err(e) => return Err(e),
        }
    }
    let fd = FALLBACK_PRIME_NEXT_FD.fetch_add(1, Ordering::Relaxed);
    FALLBACK_DRM_FD_TABLE.lock().insert(fd, file);
    Ok(fd)
}

#[cfg(test)]
pub(crate) fn take_fallback_drm_fd(fd: i32) -> Option<Arc<dyn FileOps>> {
    if let Some(f) = FALLBACK_DRM_FD_TABLE.lock().remove(&fd) {
        return Some(f);
    }
    if let Some(Some(f)) = KernelServices::fd_get(fd) {
        let _ = KernelServices::fd_close(fd);
        return Some(f);
    }
    None
}

fn install_prime_fd(prime_file: Arc<DrmPrimeFile>, flags: u32) -> SysResult<i32> {
    let hook = PRIME_INSTALL_HOOK.load(Ordering::Acquire);
    if hook != 0 {
        let f: PrimeInstallFdFn = unsafe { core::mem::transmute(hook) };
        return f(prime_file, flags);
    }
    let cloexec = (flags & OpenFlags::O_CLOEXEC.bits()) != 0;
    if let Some(res) = KernelServices::fd_insert(prime_file.clone(), cloexec) {
        return res;
    }
    if let Some(sched) = KernelServices::sched() {
        match sched.current_fd_insert(prime_file.clone(), cloexec) {
            Ok(fd) => return Ok(fd),
            Err(Errno::ENOSYS) => {}
            Err(e) => return Err(e),
        }
    }
    let fd = FALLBACK_PRIME_NEXT_FD.fetch_add(1, Ordering::Relaxed);
    FALLBACK_PRIME_TABLE.lock().insert(fd, prime_file);
    Ok(fd)
}

fn lookup_prime_fd(fd: i32) -> SysResult<Arc<DumbBuffer>> {
    let hook = PRIME_LOOKUP_HOOK.load(Ordering::Acquire);
    if hook != 0 {
        let f: PrimeLookupFdFn = unsafe { core::mem::transmute(hook) };
        let file = f(fd)?;
        let prime = file
            .as_any()
            .downcast_ref::<DrmPrimeFile>()
            .ok_or(Errno::EINVAL)?;
        return Ok(prime.buffer().clone());
    }
    if let Some(maybe_file) = KernelServices::fd_get(fd) {
        let file = maybe_file.ok_or(Errno::EBADF)?;
        let prime = file
            .as_any()
            .downcast_ref::<DrmPrimeFile>()
            .ok_or(Errno::EINVAL)?;
        return Ok(prime.buffer().clone());
    }
    if let Some(sched) = KernelServices::sched() {
        if let Some(file) = sched.current_fd_get(fd) {
            let prime = file
                .as_any()
                .downcast_ref::<DrmPrimeFile>()
                .ok_or(Errno::EINVAL)?;
            return Ok(prime.buffer().clone());
        }
    }
    FALLBACK_PRIME_TABLE
        .lock()
        .get(&fd)
        .map(|p| p.buffer().clone())
        .ok_or(Errno::EBADF)
}

// ---------------------------------------------------------------------------
// DRM Card (`/dev/dri/card0`) implementing `FileOps`
// ---------------------------------------------------------------------------

/// Optional per-FB VirtIO-GPU 2D resource used when `ADDFB2` requests a pixel format
/// (`AR24`/`XB24`/`AB24`) or geometry distinct from the dumb buffer's default `XR24` resource.
pub(crate) struct OwnedGpuResource {
    pub(crate) resource_id: u32,
    backend: Arc<dyn GpuDisplayBackend>,
}

impl Drop for OwnedGpuResource {
    fn drop(&mut self) {
        let _ = self.backend.resource_unref(self.resource_id);
    }
}

/// Clamped 2D framebuffer damage rectangle `(x, y, w, h)` in pixels.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DamageRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl DamageRect {
    #[inline]
    pub const fn full(w: u32, h: u32) -> Self {
        Self { x: 0, y: 0, w, h }
    }

    #[inline]
    pub fn clamp(self, max_w: u32, max_h: u32) -> Option<Self> {
        let x1 = self.x.min(max_w);
        let y1 = self.y.min(max_h);
        let x2 = self.x.saturating_add(self.w).min(max_w);
        let y2 = self.y.saturating_add(self.h).min(max_h);
        if x2 > x1 && y2 > y1 {
            Some(Self {
                x: x1,
                y: y1,
                w: x2 - x1,
                h: y2 - y1,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        if self.w == 0 || self.h == 0 {
            return other;
        }
        if other.w == 0 || other.h == 0 {
            return self;
        }
        let x1 = self.x.min(other.x);
        let y1 = self.y.min(other.y);
        let x2 = self
            .x
            .saturating_add(self.w)
            .max(other.x.saturating_add(other.w));
        let y2 = self
            .y
            .saturating_add(self.h)
            .max(other.y.saturating_add(other.h));
        Self {
            x: x1,
            y: y1,
            w: x2.saturating_sub(x1),
            h: y2.saturating_sub(y1),
        }
    }

    #[inline]
    pub fn union_opt(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(r1), Some(r2)) => Some(r1.union(r2)),
            (Some(r), None) | (None, Some(r)) => Some(r),
            (None, None) => None,
        }
    }
}

pub(crate) struct DrmFramebuffer {
    pub(crate) fb_id: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: u32,
    pub(crate) bpp: u32,
    pub(crate) depth: u32,
    pub(crate) pixel_format: u32,
    pub(crate) handle: u32,
    pub(crate) buffer: Arc<DumbBuffer>,
    pub(crate) owned_res: Option<Arc<OwnedGpuResource>>,
    /// Accumulated host-upload dirty rectangle for this specific VirtIO-GPU resource across
    /// multi-buffered swapchains (`Some(full)` until first uploaded).
    pub(crate) pending_transfer: Option<DamageRect>,
}

impl DrmFramebuffer {
    #[inline]
    pub(crate) fn effective_resource_id(&self) -> u32 {
        self.owned_res
            .as_ref()
            .map(|r| r.resource_id)
            .unwrap_or(self.buffer.resource_id)
    }
}

/// Target 60 Hz VBlank period in nanoseconds (`1 / 60 s = 16.667 ms`).
pub(crate) const VBLANK_PERIOD_NS: u64 = 16_666_667;

/// Per-client isolated DRM state (`client_caps`, vblank/flip event FIFO, pending-flip gating).
/// Keyed by explicit `DrmClientFile` ID (high bit set) or process PID (for shared `devfs` opens).
pub(crate) struct DrmClientSlot {
    pub(crate) client_caps: ClientCaps,
    pub(crate) events: RingBuf<DrmEventVblank>,
    /// Deferred 60 Hz VBlank page-flip event `(due_mono_ns, user_data)` waiting for next vblank.
    pub(crate) scheduled_flip: Option<(u64, u64)>,
    pub(crate) pending_flip: bool,
    pub(crate) is_master: bool,
    pub(crate) lessee_id: Option<u32>,
}

impl DrmClientSlot {
    fn new() -> Self {
        Self {
            client_caps: ClientCaps::default(),
            events: RingBuf::with_capacity(64),
            scheduled_flip: None,
            pending_flip: false,
            is_master: true,
            lessee_id: None,
        }
    }
}

pub(crate) struct DrmCardState {
    pub(crate) next_handle: u32,
    pub(crate) next_fb_id: u32,
    pub(crate) next_mmap_page: u64,
    pub(crate) next_client_id: u64,
    pub(crate) handles: BTreeMap<u32, Arc<DumbBuffer>>,
    pub(crate) fbs: BTreeMap<u32, DrmFramebuffer>,
    pub(crate) crtc_fb_id: u32,
    pub(crate) crtc_x: u32,
    pub(crate) crtc_y: u32,
    pub(crate) vblank_seq: u32,
    pub(crate) last_flip_due_ns: u64,
    pub(crate) clients: BTreeMap<u64, DrmClientSlot>,
    pub(crate) kms: DrmKmsState,
    pub(crate) scanout_stats: ScanoutStats,
    pub(crate) active_scanout_res: u32,
    pub(crate) active_scanout_dims: (u32, u32),
    /// True once VirtIO-GPU scanout 0 is bound to its persistent contiguous primary resource
    /// (allowing zero-`SET_SCANOUT` dirty-rect blits across double/triple-buffered page flips).
    pub(crate) persistent_scanout_bound: bool,
    pub(crate) last_scanned_buf: Option<(Weak<DumbBuffer>, u32, u32, u32)>,
    pub(crate) stats_checksum_dirty: bool,
}

impl DrmCardState {
    fn new(width: u32, height: u32) -> Self {
        Self {
            next_handle: 1,
            next_fb_id: 100,
            next_mmap_page: 0x1_0000, // Start page-offset window well above 0
            next_client_id: 1,
            handles: BTreeMap::new(),
            fbs: BTreeMap::new(),
            crtc_fb_id: 0,
            crtc_x: 0,
            crtc_y: 0,
            vblank_seq: 0,
            last_flip_due_ns: 0,
            clients: BTreeMap::new(),
            kms: DrmKmsState::new(width, height),
            scanout_stats: ScanoutStats::default(),
            active_scanout_res: 0,
            active_scanout_dims: (0, 0),
            persistent_scanout_bound: false,
            last_scanned_buf: None,
            stats_checksum_dirty: false,
        }
    }

    /// Promote any deferred 60 Hz VBlank page-flip events whose `due_ns <= now_ns` into each
    /// client's readable event FIFO.
    pub(crate) fn advance_scheduled_flips(&mut self, now_ns: u64) -> bool {
        let mut fired = false;
        let tv_sec = (now_ns / 1_000_000_000) as u32;
        let tv_usec = ((now_ns % 1_000_000_000) / 1_000) as u32;
        let mut seq = self.vblank_seq;
        for cli in self.clients.values_mut() {
            if let Some((due_ns, user_data)) = cli.scheduled_flip {
                if now_ns >= due_ns {
                    cli.scheduled_flip = None;
                    seq = seq.wrapping_add(1);
                    let ev = DrmEventVblank {
                        kind: DRM_EVENT_FLIP_COMPLETE,
                        length: size_of::<DrmEventVblank>() as u32,
                        user_data,
                        tv_sec,
                        tv_usec,
                        sequence: seq,
                        crtc_id: DRM_CRTC_ID,
                    };
                    if cli.events.is_full() {
                        let _ = cli.events.pop();
                    }
                    let _ = cli.events.push(ev);
                    fired = true;
                }
            }
        }
        self.vblank_seq = seq;
        fired
    }

    pub(crate) fn client_mut(&mut self, key: u64) -> &mut DrmClientSlot {
        if !self.clients.contains_key(&key) {
            // Bound process-keyed client slots so short-lived processes never leak memory.
            if self.clients.len() >= 64 {
                let stale: Option<u64> = self
                    .clients
                    .iter()
                    .find(|&(&k, slot)| {
                        (k & (1u64 << 63)) == 0 && !slot.pending_flip && slot.events.is_empty()
                    })
                    .map(|(&k, _)| k);
                if let Some(k) = stale {
                    self.clients.remove(&k);
                }
            }
            self.clients.insert(key, DrmClientSlot::new());
        }
        self.clients.get_mut(&key).unwrap()
    }

    pub(crate) fn client_ref(&self, key: u64) -> Option<&DrmClientSlot> {
        self.clients.get(&key)
    }
}

/// Standard Linux DRM/KMS character device (`/dev/dri/card0`).
pub struct DrmDevice {
    pub(crate) card_idx: u32,
    pub(crate) backend: Arc<dyn GpuDisplayBackend>,
    pub(crate) state: IrqSpinLock<DrmCardState>,
    pub(crate) waitq: WaitQueue,
    open_flags: IrqSpinLock<OpenFlags>,
}

impl DrmDevice {
    pub fn new(card_idx: u32, backend: Arc<dyn GpuDisplayBackend>) -> Self {
        let (w, h) = backend.preferred_mode();
        Self {
            card_idx,
            backend,
            state: IrqSpinLock::with_rank(DrmCardState::new(w, h), LockRank::File),
            waitq: WaitQueue::new(),
            open_flags: IrqSpinLock::with_rank(OpenFlags::O_RDWR, LockRank::File),
        }
    }

    /// Open an isolated per-FD [`DrmClientFile`] handle sharing this card's hardware and
    /// buffer/FB pool while isolating `client_caps`, `O_NONBLOCK`, and vblank/flip events.
    pub fn open_client(self: &Arc<Self>, flags: OpenFlags) -> Arc<DrmClientFile> {
        let client_key = {
            let mut st = self.state.lock();
            let id = st.next_client_id;
            st.next_client_id = st.next_client_id.wrapping_add(1).max(1);
            let key = (1u64 << 63) | id;
            st.clients.insert(key, DrmClientSlot::new());
            key
        };
        Arc::new(DrmClientFile::new(self.clone(), client_key, flags))
    }

    #[inline]
    pub(crate) fn current_process_client_key() -> u64 {
        KernelServices::sched()
            .map(|s| s.current_pid() as u64)
            .unwrap_or(0)
    }

    pub fn backend(&self) -> &Arc<dyn GpuDisplayBackend> {
        &self.backend
    }

    /// Return diagnostic scanout/flush statistics and lazily compute the pixel checksum on demand
    /// (avoiding an expensive full-framebuffer software hash on every live VirtIO-GPU frame flip).
    pub fn scanout_stats(&self) -> ScanoutStats {
        let maybe_compute = {
            let st = self.state.lock();
            if st.stats_checksum_dirty {
                st.last_scanned_buf
                    .as_ref()
                    .and_then(|(wbuf, w, h, p)| wbuf.upgrade().map(|b| (b, *w, *h, *p)))
            } else {
                return st.scanout_stats;
            }
        };
        if let Some((buf, w, h, pitch)) = maybe_compute {
            let (non_zero, checksum) = compute_dumb_buffer_checksum(&buf, w, h, pitch);
            let mut st = self.state.lock();
            st.scanout_stats.last_non_zero_pixels = non_zero;
            st.scanout_stats.last_pixel_checksum = checksum;
            st.stats_checksum_dirty = false;
            return st.scanout_stats;
        }
        self.state.lock().scanout_stats
    }

    /// Return currently enabled DRM client capabilities (`SET_CLIENT_CAP`) for the active client.
    pub fn client_caps(&self) -> ClientCaps {
        self.client_caps_for(Self::current_process_client_key())
    }

    pub(crate) fn client_caps_for(&self, client_key: u64) -> ClientCaps {
        self.state
            .lock()
            .client_ref(client_key)
            .map(|c| c.client_caps)
            .unwrap_or_default()
    }

    /// Return current hardware cursor state (`MODE_CURSOR` / `MODE_CURSOR2`).
    pub fn cursor_state(&self) -> CursorState {
        self.state.lock().kms.cursor
    }

    /// Return whether a DRM authentication magic token has been authenticated via `AUTH_MAGIC`.
    pub fn is_magic_authenticated(&self, magic: u32) -> bool {
        self.state
            .lock()
            .kms
            .magic_tokens
            .get(&magic)
            .copied()
            .unwrap_or(false)
    }

    /// Present `damage_rects` via the zero-`SET_SCANOUT` persistent scanout blit path when
    /// supported by the backend (e.g. `VirtioGpu` 2D), falling back seamlessly to per-FB
    /// `present_2d` for non-matching geometry/formats or `SoftwareDisplayBackend`.
    /// Returns `Ok(true)` if primary pixels were actually flushed to the display, or `Ok(false)`
    /// if the frame was byte-identical (`PersistentPresent::Unchanged`) and skipped host flush.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scanout_and_flush_damage_rects(
        &self,
        buf: &Arc<DumbBuffer>,
        res_id: u32,
        fb_id: u32,
        width: u32,
        height: u32,
        pitch: u32,
        bpp: u32,
        pixel_format: u32,
        damage_rects: &[DamageRect],
        fallback_transfer_rect: Option<DamageRect>,
        fallback_flush_rect: Option<DamageRect>,
    ) -> SysResult<bool> {
        let was_persistent = self.state.lock().persistent_scanout_bound;
        let virtio_fmt =
            drm_format_to_virtio_gpu(pixel_format).unwrap_or(VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM);

        let mut rect_tuples: [(u32, u32, u32, u32); 4] = [(0, 0, 0, 0); 4];
        let mut rect_cnt = 0usize;
        for &r in damage_rects.iter().take(4) {
            if let Some(c) = r.clamp(width, height) {
                rect_tuples[rect_cnt] = (c.x, c.y, c.w, c.h);
                rect_cnt += 1;
            }
        }
        let need_full_bind = !was_persistent;
        let t0 = r20_core::perf::ticks_now();
        let outcome = self.backend.present_persistent_2d(
            0,
            width,
            height,
            pitch,
            virtio_fmt,
            &buf.pages,
            &rect_tuples[..rect_cnt],
            need_full_bind,
        )?;

        match outcome {
            PersistentPresent::Unchanged => {
                let mut st = self.state.lock();
                st.scanout_stats.last_fb_id = fb_id;
                st.scanout_stats.last_resource_id = res_id;
                return Ok(false);
            }
            PersistentPresent::Flushed(px) => {
                r20_core::perf::PERF
                    .drm_transfer_pixels
                    .fetch_add(px, Ordering::Relaxed);
                r20_core::perf::PERF
                    .gpu_present_calls
                    .fetch_add(1, Ordering::Relaxed);
                r20_core::perf::PERF
                    .gpu_present_ticks
                    .fetch_add(r20_core::perf::ticks_now().wrapping_sub(t0), Ordering::Relaxed);

                let mut st = self.state.lock();
                st.persistent_scanout_bound = true;
                st.active_scanout_res = 1;
                st.active_scanout_dims = (width, height);
                st.scanout_stats.scanout_count = st.scanout_stats.scanout_count.wrapping_add(1);
                st.scanout_stats.flush_count = st.scanout_stats.flush_count.wrapping_add(1);
                st.scanout_stats.last_fb_id = fb_id;
                st.scanout_stats.last_resource_id = res_id;
                st.scanout_stats.last_width = width;
                st.scanout_stats.last_height = height;
                st.last_scanned_buf = Some((Arc::downgrade(buf), width, height, pitch));
                st.stats_checksum_dirty = true;
                return Ok(true);
            }
            PersistentPresent::Unsupported => {}
        }

        self.scanout_and_flush_damage(
            buf,
            res_id,
            fb_id,
            width,
            height,
            pitch,
            bpp,
            fallback_transfer_rect,
            fallback_flush_rect,
        )?;
        Ok(true)
    }

    /// Set scanout (only when resource/mode changed), transfer `transfer_rect`, and flush
    /// `flush_rect` in a single batched VirtIO-GPU kick, recording stats with lazy checksum.
    pub(crate) fn scanout_and_flush_damage(
        &self,
        buf: &Arc<DumbBuffer>,
        res_id: u32,
        fb_id: u32,
        width: u32,
        height: u32,
        pitch: u32,
        bpp: u32,
        transfer_rect: Option<DamageRect>,
        flush_rect: Option<DamageRect>,
    ) -> SysResult<()> {
        let need_set_scanout = {
            let st = self.state.lock();
            st.persistent_scanout_bound
                || st.active_scanout_res != res_id
                || st.active_scanout_dims != (width, height)
        };
        let bpp_bytes = (bpp / 8).max(1) as u64;
        let t_tuple = transfer_rect.and_then(|r| r.clamp(width, height)).map(|r| {
            let off = (r.y as u64) * (pitch as u64) + (r.x as u64) * bpp_bytes;
            (r.x, r.y, r.w, r.h, off)
        });
        let f_tuple = flush_rect
            .and_then(|r| r.clamp(width, height))
            .map(|r| (r.x, r.y, r.w, r.h));

        if let Some((_, _, tw, th, _)) = t_tuple {
            r20_core::perf::PERF
                .drm_transfer_pixels
                .fetch_add((tw as u64) * (th as u64), Ordering::Relaxed);
        }
        let t0 = r20_core::perf::ticks_now();
        self.backend
            .present_2d(0, res_id, width, height, need_set_scanout, t_tuple, f_tuple)?;
        r20_core::perf::PERF
            .gpu_present_calls
            .fetch_add(1, Ordering::Relaxed);
        r20_core::perf::PERF
            .gpu_present_ticks
            .fetch_add(r20_core::perf::ticks_now().wrapping_sub(t0), Ordering::Relaxed);

        let mut st = self.state.lock();
        st.persistent_scanout_bound = false;
        st.active_scanout_res = res_id;
        st.active_scanout_dims = (width, height);
        st.scanout_stats.scanout_count = st.scanout_stats.scanout_count.wrapping_add(1);
        st.scanout_stats.flush_count = st.scanout_stats.flush_count.wrapping_add(1);
        st.scanout_stats.last_fb_id = fb_id;
        st.scanout_stats.last_resource_id = res_id;
        st.scanout_stats.last_width = width;
        st.scanout_stats.last_height = height;
        st.last_scanned_buf = Some((Arc::downgrade(buf), width, height, pitch));
        st.stats_checksum_dirty = true;
        Ok(())
    }

    /// Full-frame scanout & flush helper (marks all other swapchain FBs dirty for full transfer).
    pub(crate) fn scanout_and_flush_buffer(
        &self,
        buf: &Arc<DumbBuffer>,
        res_id: u32,
        fb_id: u32,
        width: u32,
        height: u32,
        pitch: u32,
    ) -> SysResult<()> {
        let (bpp, pixel_format) = {
            let mut st = self.state.lock();
            let mut bpp = 32u32;
            let mut fmt = DRM_FORMAT_XRGB8888;
            for (&id, fb) in st.fbs.iter_mut() {
                if id == fb_id {
                    fb.pending_transfer = None;
                    bpp = fb.bpp;
                    fmt = fb.pixel_format;
                } else {
                    fb.pending_transfer = Some(DamageRect::full(fb.width, fb.height));
                }
            }
            (bpp, fmt)
        };
        let full = DamageRect::full(width, height);
        let _ = self.scanout_and_flush_damage_rects(
            buf,
            res_id,
            fb_id,
            width,
            height,
            pitch,
            bpp,
            pixel_format,
            &[],
            Some(full),
            Some(full),
        )?;
        Ok(())
    }

    /// Disable active scanout (`set_scanout(0, 0, 0, 0)`) and reset cached scanout tracking.
    pub(crate) fn disable_scanout(&self) -> SysResult<()> {
        self.backend.set_scanout(0, 0, 0, 0)?;
        let mut st = self.state.lock();
        st.persistent_scanout_bound = false;
        st.active_scanout_res = 0;
        st.active_scanout_dims = (0, 0);
        Ok(())
    }

    /// Export a GEM/dumb buffer handle as a shareable `FileOps` object (`DrmPrimeFile`).
    pub fn export_prime_file(&self, handle: u32, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        let buf = self
            .state
            .lock()
            .handles
            .get(&handle)
            .cloned()
            .ok_or(Errno::ENOENT)?;
        Ok(Arc::new(DrmPrimeFile::new(buf, flags)))
    }

    /// Import a `DrmPrimeFile` into this DRM card and return its GEM handle.
    pub fn import_prime_file(&self, file: &Arc<dyn FileOps>) -> SysResult<u32> {
        let prime = file
            .as_any()
            .downcast_ref::<DrmPrimeFile>()
            .ok_or(Errno::EINVAL)?;
        Ok(self.register_existing_buffer(prime.buffer().clone()))
    }

    fn register_existing_buffer(&self, buffer: Arc<DumbBuffer>) -> u32 {
        let mut st = self.state.lock();
        // If this exact backing buffer is already mapped under a handle, reuse it.
        for (&h, existing) in st.handles.iter() {
            if Arc::ptr_eq(existing, &buffer) {
                return h;
            }
        }
        let handle = st.next_handle;
        st.next_handle = st.next_handle.wrapping_add(1).max(1);
        st.handles.insert(handle, buffer);
        handle
    }

    /// Look up a dumb buffer by handle (useful for kernel callers and host tests).
    pub fn get_dumb_buffer(&self, handle: u32) -> Option<Arc<DumbBuffer>> {
        self.state.lock().handles.get(&handle).cloned()
    }

    /// Current kernel monotonic timestamp in nanoseconds when a live HAL clock is registered
    /// (`None` in host unit tests without HAL, which preserves immediate synchronous flip events).
    pub(crate) fn monotonic_now_ns() -> Option<u64> {
        let hal = KernelServices::hal()?;
        let freq = hal.ticks_per_sec();
        if freq == 0 {
            return None;
        }
        let ticks = hal.ticks();
        let vdso = KernelServices::read_vdso();
        let ts = vdso.read_monotonic(ticks);
        if ts.tv_sec > 0 || ts.tv_nsec > 0 {
            return Some(ts.to_nanos());
        }
        Some(((ticks as u128 * 1_000_000_000u128) / freq as u128) as u64)
    }

    /// Emit `DRM_EVENT_FLIP_COMPLETE` immediately (for async flips or host unit tests) or pace
    /// synchronized flips cleanly onto the 60 Hz VBlank grid (`16.667 ms`).
    /// Returns `true` if an event is immediately queued in `cli.events` and waiters should wake.
    pub(crate) fn emit_or_schedule_flip_locked(
        st: &mut DrmCardState,
        client_key: u64,
        user_data: u64,
        is_async: bool,
    ) -> bool {
        if !is_async {
            if let Some(now_ns) = Self::monotonic_now_ns() {
                let grid_next =
                    ((now_ns / VBLANK_PERIOD_NS) + 1).saturating_mul(VBLANK_PERIOD_NS);
                let due_ns = if st.last_flip_due_ns >= grid_next {
                    st.last_flip_due_ns.saturating_add(VBLANK_PERIOD_NS)
                } else {
                    grid_next
                };
                st.last_flip_due_ns = due_ns;
                st.client_mut(client_key).scheduled_flip = Some((due_ns, user_data));
                return false;
            }
        }
        st.vblank_seq = st.vblank_seq.wrapping_add(1);
        let seq = st.vblank_seq;
        let (tv_sec, tv_usec) = Self::now_sec_usec();
        let ev = DrmEventVblank {
            kind: DRM_EVENT_FLIP_COMPLETE,
            length: size_of::<DrmEventVblank>() as u32,
            user_data,
            tv_sec,
            tv_usec,
            sequence: seq,
            crtc_id: DRM_CRTC_ID,
        };
        let cli = st.client_mut(client_key);
        if cli.events.is_full() {
            let _ = cli.events.pop();
        }
        let _ = cli.events.push(ev);
        true
    }

    pub(crate) fn now_sec_usec() -> (u32, u32) {
        if let Some(hal) = KernelServices::hal() {
            let ticks = hal.ticks();
            let vdso = KernelServices::read_vdso();
            let ts = vdso.read_monotonic(ticks);
            if ts.tv_sec > 0 || ts.tv_nsec > 0 {
                return (ts.tv_sec as u32, (ts.tv_nsec / 1000) as u32);
            }
            let freq = hal.ticks_per_sec();
            if freq > 0 && ticks > 0 {
                let secs = ticks / freq;
                let rem = ticks % freq;
                let usecs = ((rem as u128) * 1_000_000u128 / (freq as u128)) as u32;
                return (secs as u32, usecs);
            }
        }
        let vdso = KernelServices::read_vdso();
        (vdso.mono_sec as u32, (vdso.mono_nsec / 1000) as u32)
    }

    fn handle_version(&self, arg: usize) -> SysResult<usize> {
        let mut ver: DrmVersion = read_user_struct(arg)?;
        ver.version_major = 1;
        ver.version_minor = 0;
        ver.version_patchlevel = 0;

        let name = self.backend.driver_name().as_bytes();
        let date = b"20261220";
        let desc = b"R20 VirtIO-GPU DRM/KMS";

        if ver.name != 0 && ver.name_len > 0 {
            let n = ver.name_len.min(name.len());
            copy_to_user_bytes(ver.name, &name[..n])?;
        }
        ver.name_len = name.len();

        if ver.date != 0 && ver.date_len > 0 {
            let n = ver.date_len.min(date.len());
            copy_to_user_bytes(ver.date, &date[..n])?;
        }
        ver.date_len = date.len();

        if ver.desc != 0 && ver.desc_len > 0 {
            let n = ver.desc_len.min(desc.len());
            copy_to_user_bytes(ver.desc, &desc[..n])?;
        }
        ver.desc_len = desc.len();

        write_user_struct(arg, &ver)?;
        Ok(0)
    }

    fn handle_get_cap(&self, arg: usize) -> SysResult<usize> {
        let mut cap: DrmGetCap = read_user_struct(arg)?;
        cap.value = match cap.capability {
            DRM_CAP_DUMB_BUFFER => 1,
            DRM_CAP_VBLANK_HIGH_CRTC => 1,
            DRM_CAP_DUMB_PREFERRED_DEPTH => 24,
            DRM_CAP_DUMB_PREFER_SHADOW => 0,
            DRM_CAP_PRIME => DRM_PRIME_CAP_IMPORT | DRM_PRIME_CAP_EXPORT,
            DRM_CAP_TIMESTAMP_MONOTONIC => 1,
            DRM_CAP_ASYNC_PAGE_FLIP => 1,
            DRM_CAP_CURSOR_WIDTH => 64,
            DRM_CAP_CURSOR_HEIGHT => 64,
            DRM_CAP_ADDFB2_MODIFIERS => 1,
            DRM_CAP_PAGE_FLIP_TARGET => 0,
            DRM_CAP_CRTC_IN_VBLANK_EVENT => 1,
            DRM_CAP_SYNCOBJ => 0,
            DRM_CAP_SYNCOBJ_TIMELINE => 0,
            DRM_CAP_ATOMIC_ASYNC_PAGE_FLIP => 1,
            _ => return Err(Errno::EINVAL),
        };
        write_user_struct(arg, &cap)?;
        Ok(0)
    }

    fn handle_get_resources(&self, arg: usize) -> SysResult<usize> {
        let mut res: DrmModeCardRes = read_user_struct(arg)?;
        let fb_ids: Vec<u32> = self.state.lock().fbs.keys().copied().collect();
        let crtcs = [DRM_CRTC_ID];
        let connectors = [DRM_CONNECTOR_ID];
        let encoders = [DRM_ENCODER_ID];

        if res.fb_id_ptr != 0 && (res.count_fbs as usize) >= fb_ids.len() {
            write_user_slice(res.fb_id_ptr as usize, &fb_ids)?;
        }
        if res.crtc_id_ptr != 0 && (res.count_crtcs as usize) >= crtcs.len() {
            write_user_slice(res.crtc_id_ptr as usize, &crtcs)?;
        }
        if res.connector_id_ptr != 0 && (res.count_connectors as usize) >= connectors.len() {
            write_user_slice(res.connector_id_ptr as usize, &connectors)?;
        }
        if res.encoder_id_ptr != 0 && (res.count_encoders as usize) >= encoders.len() {
            write_user_slice(res.encoder_id_ptr as usize, &encoders)?;
        }

        res.count_fbs = fb_ids.len() as u32;
        res.count_crtcs = crtcs.len() as u32;
        res.count_connectors = connectors.len() as u32;
        res.count_encoders = encoders.len() as u32;
        res.min_width = 1;
        res.max_width = 4096;
        res.min_height = 1;
        res.max_height = 4096;

        write_user_struct(arg, &res)?;
        Ok(0)
    }

    fn handle_get_connector(&self, arg: usize) -> SysResult<usize> {
        let mut conn: DrmModeGetConnector = read_user_struct(arg)?;
        if conn.connector_id != DRM_CONNECTOR_ID {
            return Err(Errno::ENOENT);
        }
        let (w, h) = self.backend.preferred_mode();
        let modes = [DrmModeModeInfo::standard_60hz(w, h)];
        let encoders = [DRM_ENCODER_ID];
        let (prop_ids, prop_vals) = connector_props_snapshot(self);

        if conn.modes_ptr != 0 && (conn.count_modes as usize) >= modes.len() {
            write_user_slice(conn.modes_ptr as usize, &modes)?;
        }
        if conn.encoders_ptr != 0 && (conn.count_encoders as usize) >= encoders.len() {
            write_user_slice(conn.encoders_ptr as usize, &encoders)?;
        }
        if conn.props_ptr != 0 && (conn.count_props as usize) >= prop_ids.len() {
            write_user_slice(conn.props_ptr as usize, &prop_ids)?;
        }
        if conn.prop_values_ptr != 0 && (conn.count_props as usize) >= prop_vals.len() {
            write_user_slice(conn.prop_values_ptr as usize, &prop_vals)?;
        }

        conn.count_modes = modes.len() as u32;
        conn.count_props = prop_ids.len() as u32;
        conn.count_encoders = encoders.len() as u32;
        conn.encoder_id = DRM_ENCODER_ID;
        conn.connector_type = DRM_MODE_CONNECTOR_VIRTUAL;
        conn.connector_type_id = 1;
        conn.connection = DRM_MODE_CONNECTED;
        conn.mm_width = (w * 254) / 960;
        conn.mm_height = (h * 254) / 960;
        conn.subpixel = 1;

        write_user_struct(arg, &conn)?;
        Ok(0)
    }

    fn handle_get_encoder(&self, arg: usize) -> SysResult<usize> {
        let mut enc: DrmModeGetEncoder = read_user_struct(arg)?;
        if enc.encoder_id != DRM_ENCODER_ID {
            return Err(Errno::ENOENT);
        }
        enc.encoder_type = DRM_MODE_ENCODER_VIRTUAL;
        enc.crtc_id = DRM_CRTC_ID;
        enc.possible_crtcs = 1;
        enc.possible_clones = 0;
        write_user_struct(arg, &enc)?;
        Ok(0)
    }

    fn handle_get_crtc(&self, arg: usize) -> SysResult<usize> {
        let mut crtc: DrmModeCrtc = read_user_struct(arg)?;
        if crtc.crtc_id != DRM_CRTC_ID {
            return Err(Errno::ENOENT);
        }
        let st = self.state.lock();
        crtc.fb_id = st.crtc_fb_id;
        crtc.x = st.crtc_x;
        crtc.y = st.crtc_y;
        crtc.gamma_size = 256;
        crtc.mode_valid = if st.kms.crtc.mode_valid { 1 } else { 0 };
        crtc.mode = st.kms.crtc.mode;
        drop(st);
        write_user_struct(arg, &crtc)?;
        Ok(0)
    }

    fn handle_set_crtc(&self, arg: usize) -> SysResult<usize> {
        let crtc: DrmModeCrtc = read_user_struct(arg)?;
        if crtc.crtc_id != DRM_CRTC_ID {
            return Err(Errno::ENOENT);
        }

        let target = {
            let mut st = self.state.lock();
            if crtc.mode_valid != 0 && crtc.mode.hdisplay > 0 && crtc.mode.vdisplay > 0 {
                st.kms.crtc.mode = crtc.mode;
                st.kms.crtc.mode_valid = true;
            }
            if crtc.fb_id == 0 {
                st.crtc_fb_id = 0;
                st.crtc_x = 0;
                st.crtc_y = 0;
                st.kms.plane.fb_id = 0;
                st.kms.plane.crtc_id = 0;
                None
            } else {
                let fb = st.fbs.get(&crtc.fb_id).ok_or(Errno::ENOENT)?;
                let buf = fb.buffer.clone();
                let owned_res = fb.owned_res.clone();
                let res_id = fb.effective_resource_id();
                let fb_id = fb.fb_id;
                let w = fb.width;
                let h = fb.height;
                let pitch = fb.pitch;
                st.crtc_fb_id = crtc.fb_id;
                st.crtc_x = crtc.x;
                st.crtc_y = crtc.y;
                st.kms.plane.fb_id = crtc.fb_id;
                st.kms.plane.crtc_id = DRM_CRTC_ID;
                st.kms.plane.src_w = (w as u64) << 16;
                st.kms.plane.src_h = (h as u64) << 16;
                st.kms.plane.crtc_w = w as u64;
                st.kms.plane.crtc_h = h as u64;
                st.kms.crtc.active = 1;
                Some((buf, owned_res, res_id, fb_id, w, h, pitch))
            }
        };

        match target {
            Some((buf, _owned_res, res_id, fb_id, w, h, pitch)) => {
                // Hold `Arc<DumbBuffer>` and `Option<Arc<OwnedGpuResource>>` across backend calls
                // so concurrent `RMFB`+`DESTROY_DUMB` cannot `RESOURCE_UNREF` during scanout/flush.
                self.scanout_and_flush_buffer(&buf, res_id, fb_id, w, h, pitch)?;
                drop(buf);
            }
            None => {
                self.disable_scanout()?;
            }
        }
        Ok(0)
    }

    fn handle_create_dumb(&self, arg: usize) -> SysResult<usize> {
        let mut req: DrmModeCreateDumb = read_user_struct(arg)?;
        if req.width == 0 || req.height == 0 || req.width > 4096 || req.height > 4096 {
            return Err(Errno::EINVAL);
        }
        let bpp = if req.bpp == 0 { 32 } else { req.bpp };
        if !matches!(bpp, 8 | 16 | 24 | 32) {
            return Err(Errno::EINVAL);
        }
        let bytes_per_pixel = (bpp / 8) as usize;
        // 4-byte aligned pitch matches QEMU VirtIO-GPU 2D tight 32bpp row stride for any width.
        let pitch = align_up((req.width as usize) * bytes_per_pixel, 4);
        let raw_size = pitch.checked_mul(req.height as usize).ok_or(Errno::ENOMEM)?;
        let size = checked_align_up(raw_size, PAGE_SIZE).ok_or(Errno::ENOMEM)?;
        let num_pages = size / PAGE_SIZE;

        let pages = alloc_backing_pages(num_pages)?;
        let res_id = self.backend.alloc_resource_id();
        self.backend.create_resource_2d(
            res_id,
            VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
            req.width,
            req.height,
        )?;

        let entries: Vec<VirtioGpuMemEntry> = pages
            .iter()
            .map(|p| VirtioGpuMemEntry {
                addr: p.pa().as_u64(),
                length: PAGE_SIZE as u32,
                padding: 0,
            })
            .collect();
        if let Err(e) = self.backend.attach_backing(res_id, &entries) {
            let _ = self.backend.resource_unref(res_id);
            return Err(e);
        }

        let handle = {
            let mut st = self.state.lock();
            let handle = st.next_handle;
            st.next_handle = st.next_handle.wrapping_add(1).max(1);
            let mmap_base_page = st.next_mmap_page;
            st.next_mmap_page = st
                .next_mmap_page
                .checked_add((num_pages as u64).max(1) + 1)
                .ok_or(Errno::ENOMEM)?;

            let buf = Arc::new(DumbBuffer {
                width: req.width,
                height: req.height,
                bpp,
                pitch: pitch as u32,
                size,
                resource_id: res_id,
                mmap_base_page,
                pages,
                backend: self.backend.clone(),
            });
            st.handles.insert(handle, buf);
            handle
        };

        req.handle = handle;
        req.pitch = pitch as u32;
        req.size = size as u64;
        write_user_struct(arg, &req)?;
        Ok(0)
    }

    fn handle_map_dumb(&self, arg: usize) -> SysResult<usize> {
        let mut req: DrmModeMapDumb = read_user_struct(arg)?;
        let offset = {
            let st = self.state.lock();
            let buf = st.handles.get(&req.handle).ok_or(Errno::ENOENT)?;
            buf.mmap_base_page
                .checked_mul(PAGE_SIZE as u64)
                .ok_or(Errno::EOVERFLOW)?
        };
        req.offset = offset;
        write_user_struct(arg, &req)?;
        Ok(0)
    }

    fn handle_destroy_dumb(&self, handle: u32) -> SysResult<usize> {
        let removed = self.state.lock().handles.remove(&handle);
        if removed.is_none() {
            return Err(Errno::ENOENT);
        }
        // `DumbBuffer::drop` automatically sends `RESOURCE_UNREF` once no FBs/PRIME refs remain.
        drop(removed);
        Ok(0)
    }

    fn handle_addfb(&self, arg: usize) -> SysResult<usize> {
        let mut req: DrmModeFbCmd = read_user_struct(arg)?;
        let fb_id = {
            let mut st = self.state.lock();
            let buf = st.handles.get(&req.handle).cloned().ok_or(Errno::ENOENT)?;
            let needed = (req.pitch as usize)
                .checked_mul(req.height as usize)
                .ok_or(Errno::EINVAL)?;
            if req.width == 0 || req.height == 0 || needed > buf.size {
                return Err(Errno::EINVAL);
            }
            let fb_id = st.next_fb_id;
            st.next_fb_id = st.next_fb_id.wrapping_add(1).max(1);
            let format = if req.depth == 32 {
                DRM_FORMAT_ARGB8888
            } else {
                DRM_FORMAT_XRGB8888
            };
            st.fbs.insert(
                fb_id,
                DrmFramebuffer {
                    fb_id,
                    width: req.width,
                    height: req.height,
                    pitch: req.pitch,
                    bpp: req.bpp,
                    depth: req.depth,
                    pixel_format: format,
                    handle: req.handle,
                    buffer: buf,
                    owned_res: None,
                    pending_transfer: Some(DamageRect::full(req.width, req.height)),
                },
            );
            fb_id
        };
        req.fb_id = fb_id;
        write_user_struct(arg, &req)?;
        Ok(0)
    }

    fn handle_addfb2(&self, arg: usize) -> SysResult<usize> {
        let mut req: DrmModeFbCmd2 = read_user_struct(arg)?;
        let handle = req.handles[0];
        let pitch = req.pitches[0];
        let offset0 = req.offsets[0] as usize;
        let virtio_fmt = drm_format_to_virtio_gpu(req.pixel_format).ok_or(Errno::EINVAL)?;

        let buf = {
            let st = self.state.lock();
            st.handles.get(&handle).cloned().ok_or(Errno::ENOENT)?
        };
        let needed = (pitch as usize)
            .checked_mul(req.height as usize)
            .and_then(|v| v.checked_add(offset0))
            .ok_or(Errno::EINVAL)?;
        if req.width == 0 || req.height == 0 || needed > buf.size {
            return Err(Errno::EINVAL);
        }

        // Allocate a dedicated VirtIO-GPU 2D resource when the requested pixel format
        // (`AR24`/`XB24`/`AB24`), geometry, or byte offset differs from the default `XR24` resource.
        let owned_res = if virtio_fmt != VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM
            || req.width != buf.width
            || req.height != buf.height
            || offset0 != 0
        {
            let res_id = self.backend.alloc_resource_id();
            self.backend
                .create_resource_2d(res_id, virtio_fmt, req.width, req.height)?;
            let start_page = offset0 / PAGE_SIZE;
            let start_off = offset0 % PAGE_SIZE;
            let mut entries = Vec::with_capacity(buf.pages.len().saturating_sub(start_page));
            for (i, p) in buf.pages.iter().enumerate().skip(start_page) {
                let (addr, len) = if i == start_page && start_off != 0 {
                    (p.pa().as_u64() + start_off as u64, (PAGE_SIZE - start_off) as u32)
                } else {
                    (p.pa().as_u64(), PAGE_SIZE as u32)
                };
                entries.push(VirtioGpuMemEntry {
                    addr,
                    length: len,
                    padding: 0,
                });
            }
            if let Err(e) = self.backend.attach_backing(res_id, &entries) {
                let _ = self.backend.resource_unref(res_id);
                return Err(e);
            }
            Some(Arc::new(OwnedGpuResource {
                resource_id: res_id,
                backend: self.backend.clone(),
            }))
        } else {
            None
        };

        let (bpp, depth) = match req.pixel_format {
            DRM_FORMAT_ARGB8888 | DRM_FORMAT_ABGR8888 => (32, 32),
            _ => (32, 24),
        };
        let fb_id = {
            let mut st = self.state.lock();
            let fb_id = st.next_fb_id;
            st.next_fb_id = st.next_fb_id.wrapping_add(1).max(1);
            st.fbs.insert(
                fb_id,
                DrmFramebuffer {
                    fb_id,
                    width: req.width,
                    height: req.height,
                    pitch,
                    bpp,
                    depth,
                    pixel_format: req.pixel_format,
                    handle,
                    buffer: buf,
                    owned_res,
                    pending_transfer: Some(DamageRect::full(req.width, req.height)),
                },
            );
            fb_id
        };
        req.fb_id = fb_id;
        write_user_struct(arg, &req)?;
        Ok(0)
    }

    fn handle_getfb(&self, arg: usize) -> SysResult<usize> {
        let mut req: DrmModeFbCmd = read_user_struct(arg)?;
        let st = self.state.lock();
        let fb = st.fbs.get(&req.fb_id).ok_or(Errno::ENOENT)?;
        req.width = fb.width;
        req.height = fb.height;
        req.pitch = fb.pitch;
        req.bpp = fb.bpp;
        req.depth = fb.depth;
        req.handle = fb.handle;
        let _ = (fb.fb_id, fb.pixel_format);
        drop(st);
        write_user_struct(arg, &req)?;
        Ok(0)
    }

    fn handle_rmfb(&self, arg: usize) -> SysResult<usize> {
        let fb_id: u32 = read_user_struct(arg)?;
        self.remove_fb_by_id(fb_id)
    }

    fn handle_closefb(&self, arg: usize) -> SysResult<usize> {
        let req: DrmModeCloseFb = read_user_struct(arg)?;
        if req.pad != 0 {
            return Err(Errno::EINVAL);
        }
        self.remove_fb_by_id(req.fb_id)
    }

    fn remove_fb_by_id(&self, fb_id: u32) -> SysResult<usize> {
        let (removed, disable_scanout, hide_cursor) = {
            let mut st = self.state.lock();
            let Some(removed) = st.fbs.remove(&fb_id) else {
                return Err(Errno::ENOENT);
            };
            if st.kms.plane.fb_id == fb_id {
                st.kms.plane.fb_id = 0;
            }
            let hide_cursor = if st.kms.cursor_plane.fb_id == fb_id {
                st.kms.cursor_plane.fb_id = 0;
                st.kms.cursor_plane.crtc_id = 0;
                true
            } else {
                false
            };
            let disable = if st.crtc_fb_id == fb_id {
                st.crtc_fb_id = 0;
                true
            } else {
                false
            };
            (removed, disable, hide_cursor)
        };
        if hide_cursor {
            let _ = self.backend.update_cursor_2d(0, 0, 0, 0, 0, None);
        }
        if disable_scanout {
            let _ = self.disable_scanout();
        }
        // Drop outside `self.state` lock so any `OwnedGpuResource::drop` runs cleanly unnested.
        drop(removed);
        Ok(0)
    }

    fn handle_dirtyfb(&self, arg: usize) -> SysResult<usize> {
        let req: DrmModeFbDirtyCmd = read_user_struct(arg)?;
        let (buf, _owned_res, res_id, width, height, pitch, bpp, pixel_format, use_persistent) = {
            let st = self.state.lock();
            let fb = st.fbs.get(&req.fb_id).ok_or(Errno::ENOENT)?;
            (
                fb.buffer.clone(),
                fb.owned_res.clone(),
                fb.effective_resource_id(),
                fb.width,
                fb.height,
                fb.pitch,
                fb.bpp,
                fb.pixel_format,
                st.persistent_scanout_bound && st.crtc_fb_id == req.fb_id,
            )
        };

        let mut damage_list = Vec::new();
        if req.num_clips > 0 && req.clips_ptr != 0 {
            let count = (req.num_clips as usize).min(256);
            let clips: Vec<DrmClipRect> = read_user_slice(req.clips_ptr as usize, count)?;
            for c in clips {
                let x = (c.x1 as u32).min(width);
                let y = (c.y1 as u32).min(height);
                let x2 = (c.x2 as u32).min(width);
                let y2 = (c.y2 as u32).min(height);
                if x2 > x && y2 > y {
                    damage_list.push(DamageRect {
                        x,
                        y,
                        w: x2 - x,
                        h: y2 - y,
                    });
                }
            }
        } else {
            damage_list.push(DamageRect::full(width, height));
        }

        if !damage_list.is_empty() {
            let merged = damage_list
                .iter()
                .copied()
                .fold(None, |acc, r| DamageRect::union_opt(acc, Some(r)));
            let mut handled = false;
            if use_persistent {
                let virtio_fmt = drm_format_to_virtio_gpu(pixel_format)
                    .unwrap_or(VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM);
                let mut tuples = [(0u32, 0u32, 0u32, 0u32); 4];
                let n = if damage_list.len() <= 4 {
                    for (i, r) in damage_list.iter().enumerate() {
                        tuples[i] = (r.x, r.y, r.w, r.h);
                    }
                    damage_list.len()
                } else if let Some(m) = merged {
                    tuples[0] = (m.x, m.y, m.w, m.h);
                    1
                } else {
                    0
                };
                if n > 0 {
                    handled = !matches!(
                        self.backend.present_persistent_2d(
                            0,
                            width,
                            height,
                            pitch,
                            virtio_fmt,
                            &buf.pages,
                            &tuples[..n],
                            false,
                        )?,
                        PersistentPresent::Unsupported
                    );
                }
            }
            if !handled {
                if let Some(r) = merged {
                    let bpp_bytes = (bpp / 8).max(1) as u64;
                    let off = (r.y as u64) * (pitch as u64) + (r.x as u64) * bpp_bytes;
                    self.backend.present_2d(
                        0,
                        res_id,
                        width,
                        height,
                        false,
                        Some((r.x, r.y, r.w, r.h, off)),
                        Some((r.x, r.y, r.w, r.h)),
                    )?;
                }
            }
        }
        {
            let mut st = self.state.lock();
            st.scanout_stats.flush_count = st.scanout_stats.flush_count.wrapping_add(1);
            st.scanout_stats.last_fb_id = req.fb_id;
            st.scanout_stats.last_resource_id = res_id;
            st.scanout_stats.last_width = width;
            st.scanout_stats.last_height = height;
            st.last_scanned_buf = Some((Arc::downgrade(&buf), width, height, pitch));
            st.stats_checksum_dirty = true;
        }
        drop(buf);
        Ok(0)
    }

    fn handle_page_flip(&self, client_key: u64, arg: usize) -> SysResult<usize> {
        let req: DrmModeCrtcPageFlip = read_user_struct(arg)?;
        if req.crtc_id != DRM_CRTC_ID {
            return Err(Errno::ENOENT);
        }

        let want_event = (req.flags & DRM_MODE_PAGE_FLIP_EVENT) != 0;
        let is_async = (req.flags & DRM_MODE_PAGE_FLIP_ASYNC) != 0;

        let (buf, _owned_res, res_id, width, height, pitch) = {
            let mut st = self.state.lock();
            if let Some(now_ns) = Self::monotonic_now_ns() {
                st.advance_scheduled_flips(now_ns);
            }
            if st.client_mut(client_key).pending_flip {
                return Err(Errno::EBUSY);
            }
            let fb = st.fbs.get(&req.fb_id).ok_or(Errno::ENOENT)?;
            let buf = fb.buffer.clone();
            let owned_res = fb.owned_res.clone();
            let res_id = fb.effective_resource_id();
            let width = fb.width;
            let height = fb.height;
            let pitch = fb.pitch;
            // Reserve pending-flip slot before releasing lock to prevent concurrent double-flip.
            if want_event {
                st.client_mut(client_key).pending_flip = true;
            }
            (buf, owned_res, res_id, width, height, pitch)
        };

        if let Err(e) =
            self.scanout_and_flush_buffer(&buf, res_id, req.fb_id, width, height, pitch)
        {
            if want_event {
                self.state.lock().client_mut(client_key).pending_flip = false;
            }
            return Err(e);
        }
        drop(buf);

        let wake_now = {
            let mut st = self.state.lock();
            st.crtc_fb_id = req.fb_id;
            st.kms.plane.fb_id = req.fb_id;
            st.kms.plane.crtc_id = DRM_CRTC_ID;
            st.kms.crtc.active = 1;
            if want_event {
                Self::emit_or_schedule_flip_locked(&mut st, client_key, req.user_data, is_async)
            } else {
                st.vblank_seq = st.vblank_seq.wrapping_add(1);
                false
            }
        };
        if wake_now {
            self.waitq.wake_all();
            KernelServices::notify_io_event();
        }
        Ok(0)
    }

    fn handle_prime_handle_to_fd(&self, arg: usize) -> SysResult<usize> {
        let mut req: DrmPrimeHandle = read_user_struct(arg)?;
        let buf = self
            .state
            .lock()
            .handles
            .get(&req.handle)
            .cloned()
            .ok_or(Errno::ENOENT)?;
        let prime_file = Arc::new(DrmPrimeFile::new(buf, OpenFlags(req.flags | OpenFlags::O_RDWR.bits())));
        let fd = install_prime_fd(prime_file, req.flags)?;
        req.fd = fd;
        write_user_struct(arg, &req)?;
        Ok(0)
    }

    fn handle_prime_fd_to_handle(&self, arg: usize) -> SysResult<usize> {
        let mut req: DrmPrimeHandle = read_user_struct(arg)?;
        let buf = lookup_prime_fd(req.fd)?;
        req.handle = self.register_existing_buffer(buf);
        write_user_struct(arg, &req)?;
        Ok(0)
    }
    pub(crate) fn read_events_for_client(
        &self,
        client_key: u64,
        nonblock: bool,
        buf: &mut [u8],
    ) -> SysResult<usize> {
        let ev_sz = size_of::<DrmEventVblank>();
        if buf.len() < ev_sz {
            return Err(Errno::EINVAL);
        }

        loop {
            let scheduled_due: Option<u64> = {
                let mut st = self.state.lock();
                if let Some(now_ns) = Self::monotonic_now_ns() {
                    st.advance_scheduled_flips(now_ns);
                }
                if let Some(cli) = st.clients.get_mut(&client_key) {
                    if !cli.events.is_empty() {
                        let mut written = 0usize;
                        while written + ev_sz <= buf.len() {
                            let Some(ev) = cli.events.pop() else {
                                break;
                            };
                            if ev.kind == DRM_EVENT_FLIP_COMPLETE {
                                cli.pending_flip = false;
                            }
                            let bytes = unsafe {
                                core::slice::from_raw_parts(
                                    &ev as *const DrmEventVblank as *const u8,
                                    ev_sz,
                                )
                            };
                            buf[written..written + ev_sz].copy_from_slice(bytes);
                            written += ev_sz;
                        }
                        if cli.events.is_empty() && cli.scheduled_flip.is_none() {
                            cli.pending_flip = false;
                        }
                        return Ok(written);
                    }
                    cli.scheduled_flip.map(|(due_ns, _)| due_ns)
                } else {
                    None
                }
            };
            if nonblock || KernelServices::sched().is_none() {
                return Err(Errno::EAGAIN);
            }
            if let Some(due_ns) = scheduled_due {
                if let Some(now_ns) = Self::monotonic_now_ns() {
                    let rem = due_ns.saturating_sub(now_ns);
                    if rem > 0 {
                        if let Some(sched) = KernelServices::sched() {
                            sched.sleep_ns(rem)?;
                        }
                    }
                    continue;
                }
            }
            self.waitq.wait_until(|| {
                let mut st = self.state.lock();
                if let Some(now_ns) = Self::monotonic_now_ns() {
                    st.advance_scheduled_flips(now_ns);
                }
                st.client_ref(client_key)
                    .map(|c| !c.events.is_empty() || c.scheduled_flip.is_some())
                    .unwrap_or(false)
            })?;
        }
    }

    pub(crate) fn poll_events_for_client(&self, client_key: u64) -> PollEvents {
        let mut st = self.state.lock();
        if let Some(now_ns) = Self::monotonic_now_ns() {
            st.advance_scheduled_flips(now_ns);
        }
        let ready = st
            .client_ref(client_key)
            .map(|c| !c.events.is_empty())
            .unwrap_or(false);
        if ready {
            PollEvents::POLLIN | PollEvents::POLLRDNORM
        } else {
            PollEvents::EMPTY
        }
    }

    pub(crate) fn next_flip_deadline_for_client(&self, client_key: u64) -> Option<u64> {
        let st = self.state.lock();
        let cli = st.client_ref(client_key)?;
        if !cli.events.is_empty() {
            return Some(Self::monotonic_now_ns().unwrap_or(0));
        }
        cli.scheduled_flip.map(|(due_ns, _)| due_ns)
    }

    pub(crate) fn ioctl_for_client(
        &self,
        dev_arc: Option<&Arc<DrmDevice>>,
        client_key: u64,
        cmd: usize,
        arg: usize,
    ) -> SysResult<usize> {
        if let Some(res) = dispatch_kms_ioctl(self, dev_arc, client_key, cmd, arg) {
            return res;
        }
        match cmd {
            DRM_IOCTL_VERSION => self.handle_version(arg),
            DRM_IOCTL_GET_CAP => self.handle_get_cap(arg),
            DRM_IOCTL_SET_MASTER => {
                self.state.lock().client_mut(client_key).is_master = true;
                Ok(0)
            }
            DRM_IOCTL_DROP_MASTER => {
                self.state.lock().client_mut(client_key).is_master = false;
                Ok(0)
            }
            DRM_IOCTL_GEM_CLOSE => {
                let req: DrmGemClose = read_user_struct(arg)?;
                self.handle_destroy_dumb(req.handle)
            }
            DRM_IOCTL_PRIME_HANDLE_TO_FD => self.handle_prime_handle_to_fd(arg),
            DRM_IOCTL_PRIME_FD_TO_HANDLE => self.handle_prime_fd_to_handle(arg),
            DRM_IOCTL_MODE_GETRESOURCES => self.handle_get_resources(arg),
            DRM_IOCTL_MODE_GETCONNECTOR => self.handle_get_connector(arg),
            DRM_IOCTL_MODE_GETENCODER => self.handle_get_encoder(arg),
            DRM_IOCTL_MODE_GETCRTC => self.handle_get_crtc(arg),
            DRM_IOCTL_MODE_SETCRTC => self.handle_set_crtc(arg),
            DRM_IOCTL_MODE_CREATE_DUMB => self.handle_create_dumb(arg),
            DRM_IOCTL_MODE_MAP_DUMB => self.handle_map_dumb(arg),
            DRM_IOCTL_MODE_DESTROY_DUMB => {
                let req: DrmModeDestroyDumb = read_user_struct(arg)?;
                self.handle_destroy_dumb(req.handle)
            }
            DRM_IOCTL_MODE_ADDFB => self.handle_addfb(arg),
            DRM_IOCTL_MODE_ADDFB2 => self.handle_addfb2(arg),
            DRM_IOCTL_MODE_GETFB => self.handle_getfb(arg),
            DRM_IOCTL_MODE_RMFB => self.handle_rmfb(arg),
            DRM_IOCTL_MODE_CLOSEFB => self.handle_closefb(arg),
            DRM_IOCTL_MODE_DIRTYFB => self.handle_dirtyfb(arg),
            DRM_IOCTL_MODE_PAGE_FLIP => self.handle_page_flip(client_key, arg),
            _ => Err(Errno::ENOTTY),
        }
    }
}

impl FileOps for DrmDevice {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.read_events_for_client(
            Self::current_process_client_key(),
            self.flags().is_nonblock(),
            buf,
        )
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        let card = crate::drm_card_arc(self.card_idx as usize);
        self.ioctl_for_client(
            card.as_ref(),
            Self::current_process_client_key(),
            cmd,
            arg,
        )
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        self.poll_events_for_client(Self::current_process_client_key())
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.waitq.subscribe(wq);
        true
    }

    fn next_poll_deadline_ns(&self) -> Option<u64> {
        self.next_flip_deadline_for_client(Self::current_process_client_key())
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        let st = self.state.lock();
        for buf in st.handles.values() {
            let base = buf.mmap_base_page;
            let count = buf.pages.len() as u64;
            if page_offset >= base && page_offset < base + count {
                return buf.mmap_frame(page_offset - base);
            }
        }
        Err(Errno::EINVAL)
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::chr(0o660).bits(),
            st_nlink: 1,
            // Linux DRM major = 226, minor = card_idx
            st_rdev: makedev(226, self.card_idx),
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        *self.open_flags.lock()
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        *self.open_flags.lock() = flags;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
