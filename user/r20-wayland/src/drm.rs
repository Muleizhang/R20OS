//! Exact 64-bit Linux DRM/KMS, VT (`KDSETMODE`), and evdev UAPI structs and ioctl numbers.

#![allow(dead_code)]

use core::mem::size_of;

use crate::sys::ioc;

// =============================================================================
// Linux VT / KD ioctls (<linux/kd.h>, <linux/vt.h>)
// =============================================================================

pub const KDSETMODE: usize = 0x4B3A;
pub const KDGETMODE: usize = 0x4B3B;
pub const KD_TEXT: usize = 0x00;
pub const KD_GRAPHICS: usize = 0x01;

// =============================================================================
// Linux DRM/KMS ioctls (<drm/drm.h>, <drm/drm_mode.h>)
// =============================================================================

const IOC_NONE: usize = 0;
const IOC_WRITE: usize = 1;
const IOC_READ: usize = 2;
const IOC_RW: usize = IOC_READ | IOC_WRITE;

pub const DRM_CLIENT_CAP_UNIVERSAL_PLANES: u64 = 2;
pub const DRM_CLIENT_CAP_ATOMIC: u64 = 3;

pub const DRM_MODE_TYPE_PREFERRED: u32 = 1 << 3;
pub const DRM_MODE_TYPE_DRIVER: u32 = 1 << 6;
pub const DRM_MODE_PAGE_FLIP_EVENT: u32 = 0x01;
pub const DRM_EVENT_VBLANK: u32 = 0x01;
pub const DRM_EVENT_FLIP_COMPLETE: u32 = 0x02;

/// FourCC pixel format codes (`DRM_FORMAT_*`).
pub const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
pub const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct DrmSetClientCap {
    pub capability: u64,
    pub value: u64,
}
const _: () = assert!(size_of::<DrmSetClientCap>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Default)]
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
#[derive(Copy, Clone, Default)]
pub struct DrmModeGetPlaneRes {
    pub plane_id_ptr: u64,
    pub count_planes: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<DrmModeGetPlaneRes>() == 16);

/// Standard 32-byte Linux UAPI `struct drm_mode_get_plane`.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct DrmModeGetPlane {
    pub plane_id: u32,
    pub crtc_id: u32,
    pub fb_id: u32,
    pub possible_crtcs: u32,
    pub gamma_size: u32,
    pub count_format_types: u32,
    pub format_type_ptr: u64,
}
const _: () = assert!(size_of::<DrmModeGetPlane>() == 32);

#[repr(C)]
#[derive(Copy, Clone)]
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
    pub fn mode_640x480() -> Self {
        let mut name = [0u8; 32];
        name[..7].copy_from_slice(b"640x480");
        Self {
            clock: 25175,
            hdisplay: 640,
            hsync_start: 656,
            hsync_end: 752,
            htotal: 800,
            hskew: 0,
            vdisplay: 480,
            vsync_start: 490,
            vsync_end: 492,
            vtotal: 525,
            vscan: 0,
            vrefresh: 60,
            flags: 0,
            kind: DRM_MODE_TYPE_PREFERRED | DRM_MODE_TYPE_DRIVER,
            name,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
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
#[derive(Copy, Clone, Default)]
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
#[derive(Copy, Clone, Default)]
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
#[derive(Copy, Clone, Default)]
pub struct DrmModeMapDumb {
    pub handle: u32,
    pub pad: u32,
    pub offset: u64,
}
const _: () = assert!(size_of::<DrmModeMapDumb>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct DrmModeDestroyDumb {
    pub handle: u32,
}
const _: () = assert!(size_of::<DrmModeDestroyDumb>() == 4);

#[repr(C)]
#[derive(Copy, Clone, Default)]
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
#[derive(Copy, Clone, Default)]
pub struct DrmClipRect {
    pub x1: u16,
    pub y1: u16,
    pub x2: u16,
    pub y2: u16,
}
const _: () = assert!(size_of::<DrmClipRect>() == 8);

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct DrmModeFbDirtyCmd {
    pub fb_id: u32,
    pub flags: u32,
    pub color: u32,
    pub num_clips: u32,
    pub clips_ptr: u64,
}
const _: () = assert!(size_of::<DrmModeFbDirtyCmd>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct DrmModeCrtcPageFlip {
    pub crtc_id: u32,
    pub fb_id: u32,
    pub flags: u32,
    pub reserved: u32,
    pub user_data: u64,
}
const _: () = assert!(size_of::<DrmModeCrtcPageFlip>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Default)]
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

pub const DRM_IOCTL_SET_CLIENT_CAP: usize = ioc(IOC_WRITE, b'd', 0x0D, size_of::<DrmSetClientCap>());
pub const DRM_IOCTL_SET_MASTER: usize = ioc(IOC_NONE, b'd', 0x1E, 0);
pub const DRM_IOCTL_DROP_MASTER: usize = ioc(IOC_NONE, b'd', 0x1F, 0);
pub const DRM_IOCTL_MODE_GETRESOURCES: usize = ioc(IOC_RW, b'd', 0xA0, size_of::<DrmModeCardRes>());
pub const DRM_IOCTL_MODE_SETCRTC: usize = ioc(IOC_RW, b'd', 0xA2, size_of::<DrmModeCrtc>());
pub const DRM_IOCTL_MODE_GETCONNECTOR: usize =
    ioc(IOC_RW, b'd', 0xA7, size_of::<DrmModeGetConnector>());
pub const DRM_IOCTL_MODE_RMFB: usize = ioc(IOC_RW, b'd', 0xAF, size_of::<u32>());
pub const DRM_IOCTL_MODE_PAGE_FLIP: usize =
    ioc(IOC_RW, b'd', 0xB0, size_of::<DrmModeCrtcPageFlip>());
pub const DRM_IOCTL_MODE_DIRTYFB: usize = ioc(IOC_RW, b'd', 0xB1, size_of::<DrmModeFbDirtyCmd>());
pub const DRM_IOCTL_MODE_CREATE_DUMB: usize =
    ioc(IOC_RW, b'd', 0xB2, size_of::<DrmModeCreateDumb>());
pub const DRM_IOCTL_MODE_MAP_DUMB: usize = ioc(IOC_RW, b'd', 0xB3, size_of::<DrmModeMapDumb>());
pub const DRM_IOCTL_MODE_DESTROY_DUMB: usize =
    ioc(IOC_RW, b'd', 0xB4, size_of::<DrmModeDestroyDumb>());
pub const DRM_IOCTL_MODE_GETPLANERESOURCES: usize =
    ioc(IOC_RW, b'd', 0xB5, size_of::<DrmModeGetPlaneRes>());
pub const DRM_IOCTL_MODE_GETPLANE: usize = ioc(IOC_RW, b'd', 0xB6, size_of::<DrmModeGetPlane>());
pub const DRM_IOCTL_MODE_ADDFB2: usize = ioc(IOC_RW, b'd', 0xB8, size_of::<DrmModeFbCmd2>());

const _: () = assert!(DRM_IOCTL_SET_CLIENT_CAP == 0x4010_640D);
const _: () = assert!(DRM_IOCTL_MODE_GETRESOURCES == 0xC040_64A0);
const _: () = assert!(DRM_IOCTL_MODE_SETCRTC == 0xC068_64A2);
const _: () = assert!(DRM_IOCTL_MODE_GETCONNECTOR == 0xC050_64A7);
const _: () = assert!(DRM_IOCTL_MODE_PAGE_FLIP == 0xC018_64B0);
const _: () = assert!(DRM_IOCTL_MODE_DIRTYFB == 0xC018_64B1);
const _: () = assert!(DRM_IOCTL_MODE_CREATE_DUMB == 0xC020_64B2);
const _: () = assert!(DRM_IOCTL_MODE_MAP_DUMB == 0xC010_64B3);
const _: () = assert!(DRM_IOCTL_MODE_DESTROY_DUMB == 0xC004_64B4);
const _: () = assert!(DRM_IOCTL_MODE_GETPLANERESOURCES == 0xC010_64B5);
const _: () = assert!(DRM_IOCTL_MODE_GETPLANE == 0xC020_64B6);
const _: () = assert!(DRM_IOCTL_MODE_ADDFB2 == 0xC068_64B8);

// =============================================================================
// Linux evdev input_event (<linux/input.h>)
// =============================================================================

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct InputEvent {
    pub tv_sec: i64,
    pub tv_usec: i64,
    pub kind: u16,
    pub code: u16,
    pub value: i32,
}
const _: () = assert!(size_of::<InputEvent>() == 24);
