//! Upstream Linux / libdrm / wlroots / weston DRM/KMS protocol layer and
//! `/dev/dri/renderD128` (`226:128`) render node implementation.
//!
//! Provides:
//! - Strictly distinct KMS object IDs: connector=`1`, encoder=`2`, crtc=`3`, primary plane=`4`.
//! - Standard 32-byte `DrmModeGetPlane`, `GETPLANERESOURCES`, and `SETPLANE`.
//! - Full KMS property/blob/atomic UAPI (`SET_CLIENT_CAP`, `OBJ_GETPROPERTIES`,
//!   `GETPROPERTY`, `SETPROPERTY`, `OBJ_SETPROPERTY`, `GETPROPBLOB`, `CREATEPROPBLOB`,
//!   `DESTROYPROPBLOB`, `MODE_ATOMIC`).
//! - Built-in 128-byte EDID 1.3 blob (valid header + checksum == 0), `IN_FORMATS` modifier
//!   blob (`XR24`/`AR24` + linear modifier `0`), and 68-byte `MODE_ID` blob.
//! - DRM magic/master authentication (`GET_MAGIC`, `AUTH_MAGIC`, `SET_MASTER`, `DROP_MASTER`)
//!   and cursor ioctls (`MODE_CURSOR`, `MODE_CURSOR2`).
//! - Fast dumb-buffer pixel scanout checksum & stats tracking.
//! - Unprivileged render node (`/dev/dri/renderD128`, `226:128`) + `CharDevice` wrappers.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::mem::size_of;

use r20_core::addr::PAGE_SIZE;
use r20_core::dev_iface::CharDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::FrameRef;
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents};
use r20_core::vfs_iface::{makedev, FileMode, FileOps, KStat, OpenFlags};

use crate::drm::{
    drm_ioc, install_drm_fd, DamageRect, DrmDevice, DrmEventVblank, DrmModeModeInfo,
    DrmSetClientCap, DumbBuffer, SoftwareDisplayBackend, DRM_CONNECTOR_ID, DRM_CRTC_ID,
    DRM_CURSOR_PLANE_ID, DRM_ENCODER_ID, DRM_EVENT_VBLANK, DRM_FORMAT_ABGR8888,
    DRM_FORMAT_ARGB8888, DRM_FORMAT_XBGR8888, DRM_FORMAT_XRGB8888, DRM_IOCTL_DROP_MASTER,
    DRM_IOCTL_GEM_CLOSE, DRM_IOCTL_GET_CAP, DRM_IOCTL_MODE_ADDFB, DRM_IOCTL_MODE_ADDFB2,
    DRM_IOCTL_MODE_CREATE_DUMB, DRM_IOCTL_MODE_DESTROY_DUMB, DRM_IOCTL_MODE_DIRTYFB,
    DRM_IOCTL_MODE_GETCONNECTOR, DRM_IOCTL_MODE_GETCRTC, DRM_IOCTL_MODE_GETENCODER,
    DRM_IOCTL_MODE_GETFB, DRM_IOCTL_MODE_GETRESOURCES, DRM_IOCTL_MODE_MAP_DUMB,
    DRM_IOCTL_MODE_PAGE_FLIP, DRM_IOCTL_MODE_RMFB, DRM_IOCTL_MODE_CLOSEFB, DRM_IOCTL_MODE_SETCRTC,
    DRM_IOCTL_PRIME_FD_TO_HANDLE, DRM_IOCTL_PRIME_HANDLE_TO_FD, DRM_IOCTL_SET_CLIENT_CAP,
    DRM_IOCTL_SET_MASTER, DRM_IOCTL_VERSION, DRM_MODE_PAGE_FLIP_ASYNC, DRM_MODE_PAGE_FLIP_EVENT,
    DRM_PLANE_ID, IOC_READ, IOC_WRITE,
};
use crate::usercopy::{
    copy_from_user_bytes, copy_to_user_bytes, read_user_slice, read_user_struct, write_user_slice,
    write_user_struct,
};

// ---------------------------------------------------------------------------
// Exact 64-bit Linux DRM/KMS ioctl numbers (<drm/drm.h>, <drm/drm_mode.h>)
// ---------------------------------------------------------------------------

pub const DRM_IOCTL_GET_MAGIC: usize = drm_ioc(IOC_READ, 0x02, size_of::<DrmAuth>());
pub const DRM_IOCTL_AUTH_MAGIC: usize = drm_ioc(IOC_WRITE, 0x11, size_of::<DrmAuth>());
pub const DRM_IOCTL_WAIT_VBLANK: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0x3A, size_of::<DrmWaitVblankRequest>());

pub const DRM_IOCTL_MODE_CURSOR: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xA3, size_of::<DrmModeCursor>());
pub const DRM_IOCTL_MODE_GETPROPERTY: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xAA, size_of::<DrmModeGetProperty>());
pub const DRM_IOCTL_MODE_SETPROPERTY: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xAB,
    size_of::<DrmModeConnectorSetProperty>(),
);
pub const DRM_IOCTL_MODE_GETPROPBLOB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xAC, size_of::<DrmModeGetBlob>());
pub const DRM_IOCTL_MODE_GETPLANERESOURCES: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB5, size_of::<DrmModeGetPlaneRes>());
pub const DRM_IOCTL_MODE_GETPLANE: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB6, size_of::<DrmModeGetPlane>());
pub const DRM_IOCTL_MODE_SETPLANE: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xB7, size_of::<DrmModeSetPlane>());
pub const DRM_IOCTL_MODE_OBJ_GETPROPERTIES: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xB9,
    size_of::<DrmModeObjGetProperties>(),
);
pub const DRM_IOCTL_MODE_OBJ_SETPROPERTY: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xBA,
    size_of::<DrmModeObjSetProperty>(),
);
pub const DRM_IOCTL_MODE_CURSOR2: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xBB, size_of::<DrmModeCursor2>());
pub const DRM_IOCTL_MODE_ATOMIC: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xBC, size_of::<DrmModeAtomic>());
pub const DRM_IOCTL_MODE_CREATEPROPBLOB: usize =
    drm_ioc(IOC_READ | IOC_WRITE, 0xBD, size_of::<DrmModeCreateBlob>());
pub const DRM_IOCTL_MODE_DESTROYPROPBLOB: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xBE,
    size_of::<DrmModeDestroyBlob>(),
);
pub const DRM_IOCTL_MODE_CREATE_LEASE: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xC6,
    size_of::<DrmModeCreateLease>(),
);
pub const DRM_IOCTL_MODE_LIST_LESSEES: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xC7,
    size_of::<DrmModeListLessees>(),
);
pub const DRM_IOCTL_MODE_GET_LEASE: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xC8,
    size_of::<DrmModeGetLease>(),
);
pub const DRM_IOCTL_MODE_REVOKE_LEASE: usize = drm_ioc(
    IOC_READ | IOC_WRITE,
    0xC9,
    size_of::<DrmModeRevokeLease>(),
);

// ---------------------------------------------------------------------------
// DRM Client Caps, Object Types, Property Flags, Atomic Flags, Formats
// ---------------------------------------------------------------------------

pub const DRM_CLIENT_CAP_STEREO_3D: u64 = 1;
pub const DRM_CLIENT_CAP_UNIVERSAL_PLANES: u64 = 2;
pub const DRM_CLIENT_CAP_ATOMIC: u64 = 3;
pub const DRM_CLIENT_CAP_ASPECT_RATIO: u64 = 4;
pub const DRM_CLIENT_CAP_WRITEBACK_CONNECTORS: u64 = 5;
pub const DRM_CLIENT_CAP_CURSOR_PLANE_HOTSPOT: u64 = 6;

pub const DRM_MODE_OBJECT_ANY: u32 = 0;
pub const DRM_MODE_OBJECT_CRTC: u32 = 0xcccc_cccc;
pub const DRM_MODE_OBJECT_CONNECTOR: u32 = 0xc0c0_c0c0;
pub const DRM_MODE_OBJECT_ENCODER: u32 = 0xe0e0_e0e0;
pub const DRM_MODE_OBJECT_MODE: u32 = 0xdede_dede;
pub const DRM_MODE_OBJECT_PROPERTY: u32 = 0xb0b0_b0b0;
pub const DRM_MODE_OBJECT_FB: u32 = 0xfbfb_fbfb;
pub const DRM_MODE_OBJECT_BLOB: u32 = 0xbbbb_bbbb;
pub const DRM_MODE_OBJECT_PLANE: u32 = 0xeeee_eeee;

pub const DRM_MODE_PROP_PENDING: u32 = 1 << 0;
pub const DRM_MODE_PROP_RANGE: u32 = 1 << 1;
pub const DRM_MODE_PROP_IMMUTABLE: u32 = 1 << 2;
pub const DRM_MODE_PROP_ENUM: u32 = 1 << 3;
pub const DRM_MODE_PROP_BLOB: u32 = 1 << 4;
pub const DRM_MODE_PROP_BITMASK: u32 = 1 << 5;
pub const DRM_MODE_PROP_OBJECT: u32 = 1 << 6;
pub const DRM_MODE_PROP_SIGNED_RANGE: u32 = 1 << 7;
pub const DRM_MODE_PROP_ATOMIC: u32 = 0x8000_0000;

pub const DRM_PLANE_TYPE_OVERLAY: u64 = 0;
pub const DRM_PLANE_TYPE_PRIMARY: u64 = 1;
pub const DRM_PLANE_TYPE_CURSOR: u64 = 2;

pub const DRM_MODE_DPMS_ON: u64 = 0;
pub const DRM_MODE_DPMS_STANDBY: u64 = 1;
pub const DRM_MODE_DPMS_SUSPEND: u64 = 2;
pub const DRM_MODE_DPMS_OFF: u64 = 3;

pub const DRM_MODE_ATOMIC_TEST_ONLY: u32 = 0x0100;
pub const DRM_MODE_ATOMIC_NONBLOCK: u32 = 0x0200;
pub const DRM_MODE_ATOMIC_ALLOW_MODESET: u32 = 0x0400;

pub const DRM_MODE_CURSOR_BO: u32 = 0x01;
pub const DRM_MODE_CURSOR_MOVE: u32 = 0x02;

pub const DRM_VBLANK_ABSOLUTE: u32 = 0x0000_0000;
pub const DRM_VBLANK_RELATIVE: u32 = 0x0000_0001;
pub const DRM_VBLANK_TYPES_MASK: u32 = 0x0000_0001;
pub const DRM_VBLANK_HIGH_CRTC_MASK: u32 = 0x0000_003E;
pub const DRM_VBLANK_HIGH_CRTC_SHIFT: u32 = 1;
pub const DRM_VBLANK_EVENT: u32 = 0x0400_0000;
pub const DRM_VBLANK_FLIP: u32 = 0x0800_0000;
pub const DRM_VBLANK_NEXTONMISS: u32 = 0x1000_0000;
pub const DRM_VBLANK_SECONDARY: u32 = 0x2000_0000;
pub const DRM_VBLANK_SIGNAL: u32 = 0x4000_0000;
pub const DRM_VBLANK_FLAGS_MASK: u32 = 0x7400_0000;

pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;
pub const FORMAT_BLOB_CURRENT: u32 = 1;

/// Supported primary plane pixel formats (`XR24`, `AR24`, `XB24`, `AB24`).
pub const PLANE_FORMATS: [u32; 4] = [
    DRM_FORMAT_XRGB8888,
    DRM_FORMAT_ARGB8888,
    DRM_FORMAT_XBGR8888,
    DRM_FORMAT_ABGR8888,
];

/// Supported hardware cursor plane pixel formats (`AR24` = 32bpp premultiplied alpha BGRA).
pub const CURSOR_PLANE_FORMATS: [u32; 1] = [DRM_FORMAT_ARGB8888];

/// Static KMS property IDs (disjoint from KMS object IDs 1..5 and FB IDs 100+).
pub const PROP_PLANE_TYPE: u32 = 10;
pub const PROP_PLANE_FB_ID: u32 = 11;
pub const PROP_PLANE_CRTC_ID: u32 = 12;
pub const PROP_PLANE_SRC_X: u32 = 13;
pub const PROP_PLANE_SRC_Y: u32 = 14;
pub const PROP_PLANE_SRC_W: u32 = 15;
pub const PROP_PLANE_SRC_H: u32 = 16;
pub const PROP_PLANE_CRTC_X: u32 = 17;
pub const PROP_PLANE_CRTC_Y: u32 = 18;
pub const PROP_PLANE_CRTC_W: u32 = 19;
pub const PROP_PLANE_CRTC_H: u32 = 20;
pub const PROP_PLANE_IN_FORMATS: u32 = 21;
pub const PROP_PLANE_IN_FENCE_FD: u32 = 22;
pub const PROP_PLANE_FB_DAMAGE_CLIPS: u32 = 23;
pub const PROP_PLANE_HOTSPOT_X: u32 = 24;
pub const PROP_PLANE_HOTSPOT_Y: u32 = 25;

pub const PROP_CONN_EDID: u32 = 30;
pub const PROP_CONN_DPMS: u32 = 31;
pub const PROP_CONN_CRTC_ID: u32 = 32;

pub const PROP_CRTC_ACTIVE: u32 = 40;
pub const PROP_CRTC_MODE_ID: u32 = 41;
pub const PROP_CRTC_OUT_FENCE_PTR: u32 = 42;

/// Static built-in KMS blob IDs.
pub const BLOB_EDID_ID: u32 = 50;
pub const BLOB_IN_FORMATS_ID: u32 = 51;
pub const BLOB_DEFAULT_MODE_ID: u32 = 52;
pub const BLOB_CURSOR_FORMATS_ID: u32 = 53;

/// Linux DRM major number (`226`) and renderD128 base minor (`128`).
pub const DRM_MAJOR: u32 = 226;
pub const DRM_RENDER_MINOR_BASE: u32 = 128;

// ---------------------------------------------------------------------------
// Exact 64-bit Linux UAPI structs with compile-time size assertions
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmAuth {
    pub magic: u32,
}
const _: () = assert!(size_of::<DrmAuth>() == 4);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeGetPlaneRes {
    pub plane_id_ptr: u64,
    pub count_planes: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<DrmModeGetPlaneRes>() == 16);

/// Exact 32-byte Linux UAPI `struct drm_mode_get_plane`.
/// Plane `type` is exposed via KMS properties (`OBJ_GETPROPERTIES`/`GETPROPERTY`), never inline.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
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
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeSetPlane {
    pub plane_id: u32,
    pub crtc_id: u32,
    pub fb_id: u32,
    pub flags: u32,
    pub crtc_x: i32,
    pub crtc_y: i32,
    pub crtc_w: u32,
    pub crtc_h: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub src_h: u32,
    pub src_w: u32,
}
const _: () = assert!(size_of::<DrmModeSetPlane>() == 48);

#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DrmModePropertyEnum {
    pub value: u64,
    pub name: [u8; 32],
}
const _: () = assert!(size_of::<DrmModePropertyEnum>() == 40);

impl Default for DrmModePropertyEnum {
    fn default() -> Self {
        Self {
            value: 0,
            name: [0u8; 32],
        }
    }
}

impl DrmModePropertyEnum {
    pub fn new(value: u64, label: &str) -> Self {
        let mut name = [0u8; 32];
        let bytes = label.as_bytes();
        let n = bytes.len().min(31);
        name[..n].copy_from_slice(&bytes[..n]);
        Self { value, name }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DrmModeGetProperty {
    pub values_ptr: u64,
    pub enum_blob_ptr: u64,
    pub prop_id: u32,
    pub flags: u32,
    pub name: [u8; 32],
    pub count_values: u32,
    pub count_enum_blobs: u32,
}
const _: () = assert!(size_of::<DrmModeGetProperty>() == 64);

impl Default for DrmModeGetProperty {
    fn default() -> Self {
        Self {
            values_ptr: 0,
            enum_blob_ptr: 0,
            prop_id: 0,
            flags: 0,
            name: [0u8; 32],
            count_values: 0,
            count_enum_blobs: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeConnectorSetProperty {
    pub value: u64,
    pub prop_id: u32,
    pub connector_id: u32,
}
const _: () = assert!(size_of::<DrmModeConnectorSetProperty>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeObjGetProperties {
    pub props_ptr: u64,
    pub prop_values_ptr: u64,
    pub count_props: u32,
    pub obj_id: u32,
    pub obj_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<DrmModeObjGetProperties>() == 32);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeObjSetProperty {
    pub value: u64,
    pub prop_id: u32,
    pub obj_id: u32,
    pub obj_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<DrmModeObjSetProperty>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeGetBlob {
    pub blob_id: u32,
    pub length: u32,
    pub data: u64,
}
const _: () = assert!(size_of::<DrmModeGetBlob>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeCreateBlob {
    pub data: u64,
    pub length: u32,
    pub blob_id: u32,
}
const _: () = assert!(size_of::<DrmModeCreateBlob>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeDestroyBlob {
    pub blob_id: u32,
}
const _: () = assert!(size_of::<DrmModeDestroyBlob>() == 4);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeAtomic {
    pub flags: u32,
    pub count_objs: u32,
    pub objs_ptr: u64,
    pub count_props_ptr: u64,
    pub props_ptr: u64,
    pub prop_values_ptr: u64,
    pub reserved: u64,
    pub user_data: u64,
}
const _: () = assert!(size_of::<DrmModeAtomic>() == 56);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeCursor {
    pub flags: u32,
    pub crtc_id: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub handle: u32,
}
const _: () = assert!(size_of::<DrmModeCursor>() == 28);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeCursor2 {
    pub flags: u32,
    pub crtc_id: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub handle: u32,
    pub hot_x: i32,
    pub hot_y: i32,
}
const _: () = assert!(size_of::<DrmModeCursor2>() == 36);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmFormatModifierBlob {
    pub version: u32,
    pub flags: u32,
    pub count_formats: u32,
    pub formats_offset: u32,
    pub count_modifiers: u32,
    pub modifiers_offset: u32,
}
const _: () = assert!(size_of::<DrmFormatModifierBlob>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmFormatModifier {
    pub formats: u64,
    pub offset: u32,
    pub pad: u32,
    pub modifier: u64,
}
const _: () = assert!(size_of::<DrmFormatModifier>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmWaitVblankRequest {
    pub kind: u32,
    pub sequence: u32,
    pub signal: u64,
    pub _reserved: u64,
}
const _: () = assert!(size_of::<DrmWaitVblankRequest>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmWaitVblankReply {
    pub kind: u32,
    pub sequence: u32,
    pub tval_sec: i64,
    pub tval_usec: i64,
}
const _: () = assert!(size_of::<DrmWaitVblankReply>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeRect {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}
const _: () = assert!(size_of::<DrmModeRect>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeCreateLease {
    pub object_ids: u64,
    pub object_count: u32,
    pub flags: u32,
    pub lessee_id: u32,
    pub fd: u32,
}
const _: () = assert!(size_of::<DrmModeCreateLease>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeListLessees {
    pub count_lessees: u32,
    pub pad: u32,
    pub lessees_ptr: u64,
}
const _: () = assert!(size_of::<DrmModeListLessees>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeGetLease {
    pub count_objects: u32,
    pub pad: u32,
    pub objects_ptr: u64,
}
const _: () = assert!(size_of::<DrmModeGetLease>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DrmModeRevokeLease {
    pub lessee_id: u32,
}
const _: () = assert!(size_of::<DrmModeRevokeLease>() == 4);

// Compile-time assertions matching exact 64-bit Linux `<drm/drm.h>` ioctl numbers.
const _: () = assert!(DRM_IOCTL_GET_MAGIC == 0x8004_6402);
const _: () = assert!(DRM_IOCTL_AUTH_MAGIC == 0x4004_6411);
const _: () = assert!(DRM_IOCTL_WAIT_VBLANK == 0xC018_643A);
const _: () = assert!(DRM_IOCTL_MODE_CURSOR == 0xC01C_64A3);
const _: () = assert!(DRM_IOCTL_MODE_GETPROPERTY == 0xC040_64AA);
const _: () = assert!(DRM_IOCTL_MODE_SETPROPERTY == 0xC010_64AB);
const _: () = assert!(DRM_IOCTL_MODE_GETPROPBLOB == 0xC010_64AC);
const _: () = assert!(DRM_IOCTL_MODE_GETPLANERESOURCES == 0xC010_64B5);
const _: () = assert!(DRM_IOCTL_MODE_GETPLANE == 0xC020_64B6);
const _: () = assert!(DRM_IOCTL_MODE_SETPLANE == 0xC030_64B7);
const _: () = assert!(DRM_IOCTL_MODE_OBJ_GETPROPERTIES == 0xC020_64B9);
const _: () = assert!(DRM_IOCTL_MODE_OBJ_SETPROPERTY == 0xC018_64BA);
const _: () = assert!(DRM_IOCTL_MODE_CURSOR2 == 0xC024_64BB);
const _: () = assert!(DRM_IOCTL_MODE_ATOMIC == 0xC038_64BC);
const _: () = assert!(DRM_IOCTL_MODE_CREATEPROPBLOB == 0xC010_64BD);
const _: () = assert!(DRM_IOCTL_MODE_DESTROYPROPBLOB == 0xC004_64BE);
const _: () = assert!(DRM_IOCTL_MODE_CREATE_LEASE == 0xC018_64C6);
const _: () = assert!(DRM_IOCTL_MODE_LIST_LESSEES == 0xC010_64C7);
const _: () = assert!(DRM_IOCTL_MODE_GET_LEASE == 0xC010_64C8);
const _: () = assert!(DRM_IOCTL_MODE_REVOKE_LEASE == 0xC004_64C9);

// ---------------------------------------------------------------------------
// Built-in KMS Blob Generators (EDID 1.3, IN_FORMATS, MODE_ID)
// ---------------------------------------------------------------------------

/// Build a spec-compliant 128-byte EDID 1.3 block for `(width, height) @ 60Hz`
/// with valid header `00 FF FF FF FF FF FF 00`, preferred DTD, monitor name,
/// and exact mod-256 checksum == 0.
pub fn build_edid_1_3(width: u32, height: u32) -> [u8; 128] {
    let mut edid = [0u8; 128];

    // Fixed EDID header (bytes 0..8).
    edid[0..8].copy_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);

    // Manufacturer ID "RTO" (R=18, T=20, O=15 -> 0x4A8F big-endian).
    edid[8] = 0x4A;
    edid[9] = 0x8F;
    // Product code 0x0020 (LE), serial 1 (LE), week 1, year 2026 (1990 + 36).
    edid[10..12].copy_from_slice(&0x0020u16.to_le_bytes());
    edid[12..16].copy_from_slice(&1u32.to_le_bytes());
    edid[16] = 1;
    edid[17] = 36;
    // EDID version 1.3.
    edid[18] = 1;
    edid[19] = 3;

    // Basic display parameters: digital input, physical dimensions in cm, gamma 2.2.
    let w = width.clamp(64, 4095);
    let h = height.clamp(64, 4095);
    let mm_w = ((w * 254) / 960).clamp(10, 4095);
    let mm_h = ((h * 254) / 960).clamp(10, 4095);
    edid[20] = 0x80;
    edid[21] = (mm_w / 10).clamp(1, 255) as u8;
    edid[22] = (mm_h / 10).clamp(1, 255) as u8;
    edid[23] = 120; // gamma 2.20
    edid[24] = 0x0A; // RGB color + preferred timing in DTD 1

    // Standard sRGB chromaticity coordinates (bytes 25..35).
    edid[25..35].copy_from_slice(&[0xEE, 0x91, 0xA3, 0x54, 0x4C, 0x99, 0x26, 0x0F, 0x50, 0x54]);

    // Established timings: 640x480@60, 800x600@60, 1024x768@60.
    edid[35] = 0x21;
    edid[36] = 0x08;
    edid[37] = 0x00;

    // Unused standard timing slots filled with 0x01, 0x01.
    for i in (38..54).step_by(2) {
        edid[i] = 0x01;
        edid[i + 1] = 0x01;
    }

    // Detailed Timing Descriptor 1 (bytes 54..72) for preferred (w x h @ 60Hz).
    let hactive = w as u16;
    let hblank = 160u16;
    let hsync_off = 48u16;
    let hsync_pw = 32u16;
    let vactive = h as u16;
    let vblank = 45u16;
    let vsync_off = 3u16;
    let vsync_pw = 6u16;
    let pclk_10khz =
        (((hactive as u32 + hblank as u32) * (vactive as u32 + vblank as u32) * 60) / 10_000)
            .clamp(1, 0xFFFF) as u16;
    edid[54..56].copy_from_slice(&pclk_10khz.to_le_bytes());
    edid[56] = (hactive & 0xFF) as u8;
    edid[57] = (hblank & 0xFF) as u8;
    edid[58] = (((hactive >> 8) & 0x0F) << 4 | ((hblank >> 8) & 0x0F)) as u8;
    edid[59] = (vactive & 0xFF) as u8;
    edid[60] = (vblank & 0xFF) as u8;
    edid[61] = (((vactive >> 8) & 0x0F) << 4 | ((vblank >> 8) & 0x0F)) as u8;
    edid[62] = (hsync_off & 0xFF) as u8;
    edid[63] = (hsync_pw & 0xFF) as u8;
    edid[64] = (((vsync_off & 0x0F) << 4) | (vsync_pw & 0x0F)) as u8;
    edid[65] = (((hsync_off >> 8) & 3) << 6
        | ((hsync_pw >> 8) & 3) << 4
        | ((vsync_off >> 4) & 3) << 2
        | ((vsync_pw >> 4) & 3)) as u8;
    edid[66] = (mm_w & 0xFF) as u8;
    edid[67] = (mm_h & 0xFF) as u8;
    edid[68] = (((mm_w >> 8) & 0x0F) << 4 | ((mm_h >> 8) & 0x0F)) as u8;
    edid[69] = 0;
    edid[70] = 0;
    edid[71] = 0x1E; // digital separate sync +H +V

    // Descriptor 2 (bytes 72..90): Display Product Name ("R20 Virtual\n ").
    edid[72..77].copy_from_slice(&[0x00, 0x00, 0x00, 0xFC, 0x00]);
    edid[77..90].copy_from_slice(b"R20 Virtual\n ");

    // Descriptor 3 (bytes 90..108): Monitor Range Limits.
    edid[90..108].copy_from_slice(&[
        0x00, 0x00, 0x00, 0xFD, 0x00, 50, 75, 30, 90, 30, 0x00, 0x0A, 0x20, 0x20, 0x20, 0x20,
        0x20, 0x20,
    ]);

    // Descriptor 4 (bytes 108..126): Dummy descriptor.
    edid[108..113].copy_from_slice(&[0x00, 0x00, 0x00, 0x10, 0x00]);

    // Extension flag = 0, checksum so sum(edid[0..128]) mod 256 == 0.
    edid[126] = 0;
    let sum = edid[0..127].iter().copied().fold(0u8, u8::wrapping_add);
    edid[127] = 0u8.wrapping_sub(sum);
    edid
}

/// Build a valid DRM `IN_FORMATS` (`drm_format_modifier_blob`) advertising
/// `XR24`, `AR24`, `XB24`, and `AB24` with linear modifier `0` (`DRM_FORMAT_MOD_LINEAR`).
pub fn build_in_formats_blob() -> Vec<u8> {
    let formats_bytes = PLANE_FORMATS.len() * size_of::<u32>();
    let hdr = DrmFormatModifierBlob {
        version: FORMAT_BLOB_CURRENT,
        flags: 0,
        count_formats: PLANE_FORMATS.len() as u32,
        formats_offset: size_of::<DrmFormatModifierBlob>() as u32,
        count_modifiers: 1,
        modifiers_offset: (size_of::<DrmFormatModifierBlob>() + formats_bytes) as u32,
    };
    let modifier = DrmFormatModifier {
        formats: (1u64 << PLANE_FORMATS.len()) - 1, // bits 0..3 (XR24, AR24, XB24, AB24)
        offset: 0,
        pad: 0,
        modifier: DRM_FORMAT_MOD_LINEAR,
    };

    let mut out = Vec::with_capacity(
        size_of::<DrmFormatModifierBlob>() + formats_bytes + size_of::<DrmFormatModifier>(),
    );
    // SAFETY: All three structs are `#[repr(C)]` plain integer fields with no uninitialized padding.
    unsafe {
        out.extend_from_slice(core::slice::from_raw_parts(
            &hdr as *const DrmFormatModifierBlob as *const u8,
            size_of::<DrmFormatModifierBlob>(),
        ));
        for fmt in PLANE_FORMATS {
            out.extend_from_slice(&fmt.to_le_bytes());
        }
        out.extend_from_slice(core::slice::from_raw_parts(
            &modifier as *const DrmFormatModifier as *const u8,
            size_of::<DrmFormatModifier>(),
        ));
    }
    out
}

/// Build a valid DRM `IN_FORMATS` blob for the cursor plane (`AR24` + `DRM_FORMAT_MOD_LINEAR`),
/// 8-byte aligning `modifiers_offset` per Linux `create_in_format_blob`.
pub fn build_cursor_in_formats_blob() -> Vec<u8> {
    let raw_fmt_end = size_of::<DrmFormatModifierBlob>() + CURSOR_PLANE_FORMATS.len() * size_of::<u32>();
    let modifiers_offset = (raw_fmt_end + 7) & !7;
    let hdr = DrmFormatModifierBlob {
        version: FORMAT_BLOB_CURRENT,
        flags: 0,
        count_formats: CURSOR_PLANE_FORMATS.len() as u32,
        formats_offset: size_of::<DrmFormatModifierBlob>() as u32,
        count_modifiers: 1,
        modifiers_offset: modifiers_offset as u32,
    };
    let modifier = DrmFormatModifier {
        formats: (1u64 << CURSOR_PLANE_FORMATS.len()) - 1,
        offset: 0,
        pad: 0,
        modifier: DRM_FORMAT_MOD_LINEAR,
    };
    let mut out = Vec::with_capacity(modifiers_offset + size_of::<DrmFormatModifier>());
    unsafe {
        out.extend_from_slice(core::slice::from_raw_parts(
            &hdr as *const DrmFormatModifierBlob as *const u8,
            size_of::<DrmFormatModifierBlob>(),
        ));
        for fmt in CURSOR_PLANE_FORMATS {
            out.extend_from_slice(&fmt.to_le_bytes());
        }
        while out.len() < modifiers_offset {
            out.push(0);
        }
        out.extend_from_slice(core::slice::from_raw_parts(
            &modifier as *const DrmFormatModifier as *const u8,
            size_of::<DrmFormatModifier>(),
        ));
    }
    out
}

/// Build a 68-byte `drm_mode_modeinfo` property blob for `(width, height) @ 60Hz`.
pub fn build_mode_blob(width: u32, height: u32) -> [u8; 68] {
    let mode = DrmModeModeInfo::standard_60hz(width, height);
    let mut out = [0u8; 68];
    // SAFETY: `DrmModeModeInfo` is `#[repr(C)]` and compile-time asserted to be 68 bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(
            &mode as *const DrmModeModeInfo as *const u8,
            out.as_mut_ptr(),
            68,
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Fast Scanout Pixel Checksum & Stats Tracking
// ---------------------------------------------------------------------------

/// Diagnostic statistics recorded on every `SETCRTC` / `DIRTYFB` / `PAGE_FLIP` / `ATOMIC`
/// scanout transfer & flush to the display backend.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ScanoutStats {
    pub scanout_count: u64,
    pub flush_count: u64,
    pub last_fb_id: u32,
    pub last_resource_id: u32,
    pub last_width: u32,
    pub last_height: u32,
    pub last_non_zero_pixels: u64,
    pub last_pixel_checksum: u64,
}

/// Compute exact non-zero 32-bit pixel count and FNV-1a-64 checksum over a [`DumbBuffer`].
pub fn compute_dumb_buffer_checksum(
    buf: &DumbBuffer,
    width: u32,
    height: u32,
    pitch: u32,
) -> (u64, u64) {
    let row_bytes = (pitch as usize).max((width as usize).saturating_mul(4));
    let total_bytes = row_bytes
        .saturating_mul(height as usize)
        .min(buf.size);
    let mut non_zero = 0u64;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut remaining = total_bytes;

    for page in &buf.pages {
        if remaining == 0 {
            break;
        }
        let page_bytes = remaining.min(PAGE_SIZE);
        let words = page_bytes / 4;
        // SAFETY: `BackingPage` is 4 KiB-aligned and valid for `PAGE_SIZE` bytes.
        let slice = unsafe { core::slice::from_raw_parts(page.as_ptr() as *const u32, words) };
        for &px in slice {
            if px != 0 {
                non_zero += 1;
            }
            hash ^= px as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
        remaining -= page_bytes;
    }
    (non_zero, hash)
}

// ---------------------------------------------------------------------------
// Per-Card KMS Object & Property State
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ClientCaps {
    pub stereo_3d: bool,
    pub universal_planes: bool,
    pub atomic: bool,
    pub aspect_ratio: bool,
    pub writeback_connectors: bool,
    pub cursor_plane_hotspot: bool,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct PlaneState {
    pub fb_id: u32,
    pub crtc_id: u32,
    pub src_x: u64,
    pub src_y: u64,
    pub src_w: u64,
    pub src_h: u64,
    pub crtc_x: i64,
    pub crtc_y: i64,
    pub crtc_w: u64,
    pub crtc_h: u64,
    pub fb_damage_clips: u32,
    pub hotspot_x: i32,
    pub hotspot_y: i32,
}

impl PlaneState {
    fn new(width: u32, height: u32) -> Self {
        Self {
            fb_id: 0,
            crtc_id: 0,
            src_x: 0,
            src_y: 0,
            src_w: (width as u64) << 16,
            src_h: (height as u64) << 16,
            crtc_x: 0,
            crtc_y: 0,
            crtc_w: width as u64,
            crtc_h: height as u64,
            fb_damage_clips: 0,
            hotspot_x: 0,
            hotspot_y: 0,
        }
    }

    fn new_cursor() -> Self {
        Self {
            fb_id: 0,
            crtc_id: 0,
            src_x: 0,
            src_y: 0,
            src_w: 0,
            src_h: 0,
            crtc_x: 0,
            crtc_y: 0,
            crtc_w: 0,
            crtc_h: 0,
            fb_damage_clips: 0,
            hotspot_x: 0,
            hotspot_y: 0,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct CrtcPropsState {
    pub active: u64,
    pub mode_id: u32,
    pub mode_valid: bool,
    pub mode: DrmModeModeInfo,
}

impl CrtcPropsState {
    fn new(width: u32, height: u32) -> Self {
        Self {
            active: 1,
            mode_id: BLOB_DEFAULT_MODE_ID,
            mode_valid: true,
            mode: DrmModeModeInfo::standard_60hz(width, height),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct ConnectorPropsState {
    pub dpms: u64,
    pub crtc_id: u32,
}

impl ConnectorPropsState {
    fn new() -> Self {
        Self {
            dpms: DRM_MODE_DPMS_ON,
            crtc_id: DRM_CRTC_ID,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CursorState {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub handle: u32,
    pub hot_x: i32,
    pub hot_y: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct DrmLeaseEntry {
    pub objects: Vec<u32>,
    pub revoked: bool,
}

pub(crate) struct DrmKmsState {
    pub plane: PlaneState,
    pub cursor_plane: PlaneState,
    pub crtc: CrtcPropsState,
    pub connector: ConnectorPropsState,
    pub cursor: CursorState,
    pub next_blob_id: u32,
    pub user_blobs: BTreeMap<u32, Vec<u8>>,
    pub next_magic: u32,
    pub magic_tokens: BTreeMap<u32, bool>,
    pub next_lessee_id: u32,
    pub leases: BTreeMap<u32, DrmLeaseEntry>,
}

impl DrmKmsState {
    pub(crate) fn new(width: u32, height: u32) -> Self {
        Self {
            plane: PlaneState::new(width, height),
            cursor_plane: PlaneState::new_cursor(),
            crtc: CrtcPropsState::new(width, height),
            connector: ConnectorPropsState::new(),
            cursor: CursorState::default(),
            next_blob_id: 60,
            user_blobs: BTreeMap::new(),
            next_magic: 1,
            magic_tokens: BTreeMap::new(),
            next_lessee_id: 1,
            leases: BTreeMap::new(),
        }
    }

    pub(crate) fn lookup_blob_len(&self, blob_id: u32) -> Option<usize> {
        match blob_id {
            BLOB_EDID_ID => Some(128),
            BLOB_IN_FORMATS_ID => Some(
                size_of::<DrmFormatModifierBlob>()
                    + PLANE_FORMATS.len() * size_of::<u32>()
                    + size_of::<DrmFormatModifier>(),
            ),
            BLOB_CURSOR_FORMATS_ID => {
                let raw_fmt_end =
                    size_of::<DrmFormatModifierBlob>() + CURSOR_PLANE_FORMATS.len() * size_of::<u32>();
                let mods_off = (raw_fmt_end + 7) & !7;
                Some(mods_off + size_of::<DrmFormatModifier>())
            }
            BLOB_DEFAULT_MODE_ID => Some(size_of::<DrmModeModeInfo>()),
            id => self.user_blobs.get(&id).map(|b| b.len()),
        }
    }

    pub(crate) fn lookup_blob(&self, blob_id: u32, width: u32, height: u32) -> Option<Vec<u8>> {
        match blob_id {
            BLOB_EDID_ID => Some(build_edid_1_3(width, height).to_vec()),
            BLOB_IN_FORMATS_ID => Some(build_in_formats_blob()),
            BLOB_CURSOR_FORMATS_ID => Some(build_cursor_in_formats_blob()),
            BLOB_DEFAULT_MODE_ID => Some(build_mode_blob(width, height).to_vec()),
            id => self.user_blobs.get(&id).cloned(),
        }
    }

    pub(crate) fn resolve_mode_blob(
        &self,
        blob_id: u32,
        default_w: u32,
        default_h: u32,
    ) -> SysResult<DrmModeModeInfo> {
        if blob_id == BLOB_DEFAULT_MODE_ID {
            return Ok(DrmModeModeInfo::standard_60hz(default_w, default_h));
        }
        let bytes = self.user_blobs.get(&blob_id).ok_or(Errno::ENOENT)?;
        parse_mode_blob_bytes(bytes)
    }
}

fn parse_mode_blob_bytes(bytes: &[u8]) -> SysResult<DrmModeModeInfo> {
    if bytes.len() != size_of::<DrmModeModeInfo>() {
        return Err(Errno::EINVAL);
    }
    // SAFETY: `DrmModeModeInfo` is `#[repr(C)]` plain integer/byte-array fields and `bytes.len() == 68`.
    let mode = unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const DrmModeModeInfo) };
    if mode.hdisplay == 0 || mode.vdisplay == 0 {
        return Err(Errno::EINVAL);
    }
    Ok(mode)
}

// ---------------------------------------------------------------------------
// Property Metadata Definitions & Helpers
// ---------------------------------------------------------------------------

struct PropSpec {
    name: &'static str,
    flags: u32,
    values: &'static [u64],
    enums: &'static [(u64, &'static str)],
}

const PLANE_TYPE_ENUMS: &[(u64, &str)] = &[
    (DRM_PLANE_TYPE_OVERLAY, "Overlay"),
    (DRM_PLANE_TYPE_PRIMARY, "Primary"),
    (DRM_PLANE_TYPE_CURSOR, "Cursor"),
];

const DPMS_ENUMS: &[(u64, &str)] = &[
    (DRM_MODE_DPMS_ON, "On"),
    (DRM_MODE_DPMS_STANDBY, "Standby"),
    (DRM_MODE_DPMS_SUSPEND, "Suspend"),
    (DRM_MODE_DPMS_OFF, "Off"),
];

const OBJ_FB_VALS: &[u64] = &[DRM_MODE_OBJECT_FB as u64];
const OBJ_CRTC_VALS: &[u64] = &[DRM_MODE_OBJECT_CRTC as u64];
const RANGE_U32_VALS: &[u64] = &[0, u32::MAX as u64];
const RANGE_I32_VALS: &[u64] = &[i32::MIN as i64 as u64, i32::MAX as i64 as u64];
const RANGE_CRTC_DIM_VALS: &[u64] = &[0, i32::MAX as u64];
const RANGE_BOOL_VALS: &[u64] = &[0, 1];
const RANGE_FENCE_FD_VALS: &[u64] = &[(-1i64) as u64, i32::MAX as u64];
const RANGE_U64_VALS: &[u64] = &[0, u64::MAX];

fn prop_spec(prop_id: u32) -> Option<PropSpec> {
    match prop_id {
        PROP_PLANE_TYPE => Some(PropSpec {
            name: "type",
            flags: DRM_MODE_PROP_ENUM | DRM_MODE_PROP_IMMUTABLE,
            values: &[],
            enums: PLANE_TYPE_ENUMS,
        }),
        PROP_PLANE_FB_ID => Some(PropSpec {
            name: "FB_ID",
            flags: DRM_MODE_PROP_OBJECT | DRM_MODE_PROP_ATOMIC,
            values: OBJ_FB_VALS,
            enums: &[],
        }),
        PROP_PLANE_CRTC_ID => Some(PropSpec {
            name: "CRTC_ID",
            flags: DRM_MODE_PROP_OBJECT | DRM_MODE_PROP_ATOMIC,
            values: OBJ_CRTC_VALS,
            enums: &[],
        }),
        PROP_PLANE_SRC_X => Some(PropSpec {
            name: "SRC_X",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_U32_VALS,
            enums: &[],
        }),
        PROP_PLANE_SRC_Y => Some(PropSpec {
            name: "SRC_Y",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_U32_VALS,
            enums: &[],
        }),
        PROP_PLANE_SRC_W => Some(PropSpec {
            name: "SRC_W",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_U32_VALS,
            enums: &[],
        }),
        PROP_PLANE_SRC_H => Some(PropSpec {
            name: "SRC_H",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_U32_VALS,
            enums: &[],
        }),
        PROP_PLANE_CRTC_X => Some(PropSpec {
            name: "CRTC_X",
            flags: DRM_MODE_PROP_SIGNED_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_I32_VALS,
            enums: &[],
        }),
        PROP_PLANE_CRTC_Y => Some(PropSpec {
            name: "CRTC_Y",
            flags: DRM_MODE_PROP_SIGNED_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_I32_VALS,
            enums: &[],
        }),
        PROP_PLANE_CRTC_W => Some(PropSpec {
            name: "CRTC_W",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_CRTC_DIM_VALS,
            enums: &[],
        }),
        PROP_PLANE_CRTC_H => Some(PropSpec {
            name: "CRTC_H",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_CRTC_DIM_VALS,
            enums: &[],
        }),
        PROP_PLANE_IN_FORMATS => Some(PropSpec {
            name: "IN_FORMATS",
            flags: DRM_MODE_PROP_BLOB | DRM_MODE_PROP_IMMUTABLE,
            values: &[],
            enums: &[],
        }),
        PROP_PLANE_IN_FENCE_FD => Some(PropSpec {
            name: "IN_FENCE_FD",
            flags: DRM_MODE_PROP_SIGNED_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_FENCE_FD_VALS,
            enums: &[],
        }),
        PROP_PLANE_FB_DAMAGE_CLIPS => Some(PropSpec {
            name: "FB_DAMAGE_CLIPS",
            flags: DRM_MODE_PROP_BLOB | DRM_MODE_PROP_ATOMIC,
            values: &[],
            enums: &[],
        }),
        PROP_PLANE_HOTSPOT_X => Some(PropSpec {
            name: "HOTSPOT_X",
            flags: DRM_MODE_PROP_SIGNED_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_I32_VALS,
            enums: &[],
        }),
        PROP_PLANE_HOTSPOT_Y => Some(PropSpec {
            name: "HOTSPOT_Y",
            flags: DRM_MODE_PROP_SIGNED_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_I32_VALS,
            enums: &[],
        }),
        PROP_CONN_EDID => Some(PropSpec {
            name: "EDID",
            flags: DRM_MODE_PROP_BLOB | DRM_MODE_PROP_IMMUTABLE,
            values: &[],
            enums: &[],
        }),
        PROP_CONN_DPMS => Some(PropSpec {
            name: "DPMS",
            flags: DRM_MODE_PROP_ENUM,
            values: &[],
            enums: DPMS_ENUMS,
        }),
        PROP_CONN_CRTC_ID => Some(PropSpec {
            name: "CRTC_ID",
            flags: DRM_MODE_PROP_OBJECT | DRM_MODE_PROP_ATOMIC,
            values: OBJ_CRTC_VALS,
            enums: &[],
        }),
        PROP_CRTC_ACTIVE => Some(PropSpec {
            name: "ACTIVE",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_BOOL_VALS,
            enums: &[],
        }),
        PROP_CRTC_MODE_ID => Some(PropSpec {
            name: "MODE_ID",
            flags: DRM_MODE_PROP_BLOB | DRM_MODE_PROP_ATOMIC,
            values: &[],
            enums: &[],
        }),
        PROP_CRTC_OUT_FENCE_PTR => Some(PropSpec {
            name: "OUT_FENCE_PTR",
            flags: DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
            values: RANGE_U64_VALS,
            enums: &[],
        }),
        _ => None,
    }
}

/// Snapshot Connector 1's `(prop_ids, prop_values)` for `DRM_IOCTL_MODE_GETCONNECTOR`.
pub(crate) fn connector_props_snapshot(dev: &DrmDevice) -> ([u32; 3], [u64; 3]) {
    let st = dev.state.lock();
    (
        [PROP_CONN_EDID, PROP_CONN_DPMS, PROP_CONN_CRTC_ID],
        [
            BLOB_EDID_ID as u64,
            st.kms.connector.dpms,
            st.kms.connector.crtc_id as u64,
        ],
    )
}

fn object_props_snapshot(
    dev: &DrmDevice,
    obj_id: u32,
    obj_type: u32,
) -> SysResult<(Vec<u32>, Vec<u64>)> {
    let st = dev.state.lock();
    match obj_id {
        DRM_CONNECTOR_ID => {
            if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_CONNECTOR {
                return Err(Errno::ENOENT);
            }
            Ok((
                vec![PROP_CONN_EDID, PROP_CONN_DPMS, PROP_CONN_CRTC_ID],
                vec![
                    BLOB_EDID_ID as u64,
                    st.kms.connector.dpms,
                    st.kms.connector.crtc_id as u64,
                ],
            ))
        }
        DRM_CRTC_ID => {
            if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_CRTC {
                return Err(Errno::ENOENT);
            }
            Ok((
                vec![PROP_CRTC_ACTIVE, PROP_CRTC_MODE_ID, PROP_CRTC_OUT_FENCE_PTR],
                vec![st.kms.crtc.active, st.kms.crtc.mode_id as u64, 0],
            ))
        }
        DRM_PLANE_ID => {
            if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_PLANE {
                return Err(Errno::ENOENT);
            }
            let p = st.kms.plane;
            Ok((
                vec![
                    PROP_PLANE_TYPE,
                    PROP_PLANE_FB_ID,
                    PROP_PLANE_CRTC_ID,
                    PROP_PLANE_SRC_X,
                    PROP_PLANE_SRC_Y,
                    PROP_PLANE_SRC_W,
                    PROP_PLANE_SRC_H,
                    PROP_PLANE_CRTC_X,
                    PROP_PLANE_CRTC_Y,
                    PROP_PLANE_CRTC_W,
                    PROP_PLANE_CRTC_H,
                    PROP_PLANE_IN_FORMATS,
                    PROP_PLANE_IN_FENCE_FD,
                    PROP_PLANE_FB_DAMAGE_CLIPS,
                ],
                vec![
                    DRM_PLANE_TYPE_PRIMARY,
                    p.fb_id as u64,
                    p.crtc_id as u64,
                    p.src_x,
                    p.src_y,
                    p.src_w,
                    p.src_h,
                    p.crtc_x as u64,
                    p.crtc_y as u64,
                    p.crtc_w,
                    p.crtc_h,
                    BLOB_IN_FORMATS_ID as u64,
                    (-1i64) as u64,
                    p.fb_damage_clips as u64,
                ],
            ))
        }
        DRM_CURSOR_PLANE_ID => {
            if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_PLANE {
                return Err(Errno::ENOENT);
            }
            let p = st.kms.cursor_plane;
            Ok((
                vec![
                    PROP_PLANE_TYPE,
                    PROP_PLANE_FB_ID,
                    PROP_PLANE_CRTC_ID,
                    PROP_PLANE_SRC_X,
                    PROP_PLANE_SRC_Y,
                    PROP_PLANE_SRC_W,
                    PROP_PLANE_SRC_H,
                    PROP_PLANE_CRTC_X,
                    PROP_PLANE_CRTC_Y,
                    PROP_PLANE_CRTC_W,
                    PROP_PLANE_CRTC_H,
                    PROP_PLANE_IN_FORMATS,
                    PROP_PLANE_IN_FENCE_FD,
                    PROP_PLANE_HOTSPOT_X,
                    PROP_PLANE_HOTSPOT_Y,
                ],
                vec![
                    DRM_PLANE_TYPE_CURSOR,
                    p.fb_id as u64,
                    p.crtc_id as u64,
                    p.src_x,
                    p.src_y,
                    p.src_w,
                    p.src_h,
                    p.crtc_x as u64,
                    p.crtc_y as u64,
                    p.crtc_w,
                    p.crtc_h,
                    BLOB_CURSOR_FORMATS_ID as u64,
                    (-1i64) as u64,
                    (p.hotspot_x as i64) as u64,
                    (p.hotspot_y as i64) as u64,
                ],
            ))
        }
        _ => Err(Errno::ENOENT),
    }
}

// ---------------------------------------------------------------------------
// KMS Ioctl Handlers (called by `DrmDevice::ioctl`)
// ---------------------------------------------------------------------------

pub(crate) fn dispatch_kms_ioctl(
    dev: &DrmDevice,
    dev_arc: Option<&Arc<DrmDevice>>,
    client_key: u64,
    cmd: usize,
    arg: usize,
) -> Option<SysResult<usize>> {
    match cmd {
        DRM_IOCTL_SET_CLIENT_CAP => Some(handle_set_client_cap(dev, client_key, arg)),
        DRM_IOCTL_GET_MAGIC => Some(handle_get_magic(dev, arg)),
        DRM_IOCTL_AUTH_MAGIC => Some(handle_auth_magic(dev, arg)),
        DRM_IOCTL_WAIT_VBLANK => Some(handle_wait_vblank(dev, client_key, arg)),
        DRM_IOCTL_MODE_CURSOR => Some(handle_cursor(dev, arg)),
        DRM_IOCTL_MODE_CURSOR2 => Some(handle_cursor2(dev, arg)),
        DRM_IOCTL_MODE_GETPLANERESOURCES => {
            Some(handle_get_plane_resources(dev, client_key, arg))
        }
        DRM_IOCTL_MODE_GETPLANE => Some(handle_get_plane(dev, arg)),
        DRM_IOCTL_MODE_SETPLANE => Some(handle_set_plane(dev, arg)),
        DRM_IOCTL_MODE_OBJ_GETPROPERTIES => Some(handle_obj_get_properties(dev, arg)),
        DRM_IOCTL_MODE_OBJ_SETPROPERTY => Some(handle_obj_set_property(dev, arg)),
        DRM_IOCTL_MODE_GETPROPERTY => Some(handle_get_property(arg)),
        DRM_IOCTL_MODE_SETPROPERTY => Some(handle_connector_set_property(dev, arg)),
        DRM_IOCTL_MODE_GETPROPBLOB => Some(handle_get_prop_blob(dev, arg)),
        DRM_IOCTL_MODE_CREATEPROPBLOB => Some(handle_create_prop_blob(dev, arg)),
        DRM_IOCTL_MODE_DESTROYPROPBLOB => Some(handle_destroy_prop_blob(dev, arg)),
        DRM_IOCTL_MODE_ATOMIC => Some(handle_atomic(dev, client_key, arg)),
        DRM_IOCTL_MODE_CREATE_LEASE => Some(handle_create_lease(dev, dev_arc, arg)),
        DRM_IOCTL_MODE_LIST_LESSEES => Some(handle_list_lessees(dev, arg)),
        DRM_IOCTL_MODE_GET_LEASE => Some(handle_get_lease(dev, client_key, arg)),
        DRM_IOCTL_MODE_REVOKE_LEASE => Some(handle_revoke_lease(dev, arg)),
        _ => None,
    }
}

fn handle_set_client_cap(dev: &DrmDevice, client_key: u64, arg: usize) -> SysResult<usize> {
    let req: DrmSetClientCap = read_user_struct(arg)?;
    if req.value > 1 {
        return Err(Errno::EINVAL);
    }
    let enabled = req.value == 1;
    let mut st = dev.state.lock();
    let caps = &mut st.client_mut(client_key).client_caps;
    match req.capability {
        DRM_CLIENT_CAP_STEREO_3D => caps.stereo_3d = enabled,
        DRM_CLIENT_CAP_UNIVERSAL_PLANES => caps.universal_planes = enabled,
        DRM_CLIENT_CAP_ATOMIC => {
            caps.atomic = enabled;
            if enabled {
                // Upstream Linux `drm_setclientcap`: enabling ATOMIC implies UNIVERSAL_PLANES.
                caps.universal_planes = true;
            }
        }
        DRM_CLIENT_CAP_ASPECT_RATIO => caps.aspect_ratio = enabled,
        DRM_CLIENT_CAP_WRITEBACK_CONNECTORS => caps.writeback_connectors = enabled,
        DRM_CLIENT_CAP_CURSOR_PLANE_HOTSPOT => caps.cursor_plane_hotspot = enabled,
        _ => return Err(Errno::EINVAL),
    }
    Ok(0)
}

fn handle_wait_vblank(dev: &DrmDevice, client_key: u64, arg: usize) -> SysResult<usize> {
    let req: DrmWaitVblankRequest = read_user_struct(arg)?;
    let valid_mask = DRM_VBLANK_TYPES_MASK | DRM_VBLANK_HIGH_CRTC_MASK | DRM_VBLANK_FLAGS_MASK;
    if (req.kind & !valid_mask) != 0 {
        return Err(Errno::EINVAL);
    }

    // Extract CRTC index (single-head card exposes only CRTC index 0 -> ID 3).
    let crtc_idx = if (req.kind & DRM_VBLANK_HIGH_CRTC_MASK) != 0 {
        (req.kind & DRM_VBLANK_HIGH_CRTC_MASK) >> DRM_VBLANK_HIGH_CRTC_SHIFT
    } else if (req.kind & DRM_VBLANK_SECONDARY) != 0 {
        1
    } else {
        0
    };
    if crtc_idx != 0 {
        return Err(Errno::EINVAL);
    }

    let is_relative = (req.kind & DRM_VBLANK_TYPES_MASK) == DRM_VBLANK_RELATIVE;
    let want_event = (req.kind & DRM_VBLANK_EVENT) != 0;
    let next_on_miss = (req.kind & DRM_VBLANK_NEXTONMISS) != 0;

    let (tv_sec, tv_usec) = DrmDevice::now_sec_usec();
    let target_seq = {
        let mut st = dev.state.lock();
        let target = if is_relative {
            if req.sequence > 0 {
                st.vblank_seq = st.vblank_seq.wrapping_add(req.sequence);
                st.vblank_seq
            } else if next_on_miss {
                st.vblank_seq = st.vblank_seq.wrapping_add(1);
                st.vblank_seq
            } else {
                st.vblank_seq
            }
        } else {
            // DRM_VBLANK_ABSOLUTE
            if req.sequence > st.vblank_seq {
                st.vblank_seq = req.sequence;
                st.vblank_seq
            } else if next_on_miss {
                st.vblank_seq = st.vblank_seq.wrapping_add(1);
                st.vblank_seq
            } else {
                st.vblank_seq
            }
        };

        if want_event {
            let ev = DrmEventVblank {
                kind: DRM_EVENT_VBLANK,
                length: size_of::<DrmEventVblank>() as u32,
                user_data: req.signal,
                tv_sec,
                tv_usec,
                sequence: target,
                crtc_id: DRM_CRTC_ID,
            };
            let cli = st.client_mut(client_key);
            if cli.events.is_full() {
                let _ = cli.events.pop();
            }
            let _ = cli.events.push(ev);
        }
        target
    };

    if want_event {
        dev.waitq.wake_all();
    }

    let reply = DrmWaitVblankReply {
        kind: req.kind,
        sequence: target_seq,
        tval_sec: tv_sec as i64,
        tval_usec: tv_usec as i64,
    };
    write_user_struct(arg, &reply)?;
    Ok(0)
}

fn handle_get_magic(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let magic = {
        let mut st = dev.state.lock();
        let m = st.kms.next_magic;
        st.kms.next_magic = st.kms.next_magic.wrapping_add(1).max(1);
        st.kms.magic_tokens.insert(m, false);
        m
    };
    let resp = DrmAuth { magic };
    write_user_struct(arg, &resp)?;
    Ok(0)
}

fn handle_auth_magic(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmAuth = read_user_struct(arg)?;
    if req.magic == 0 {
        return Err(Errno::EINVAL);
    }
    let mut st = dev.state.lock();
    if let Some(authed) = st.kms.magic_tokens.get_mut(&req.magic) {
        *authed = true;
        Ok(0)
    } else {
        Err(Errno::EINVAL)
    }
}

fn sync_legacy_cursor_to_backend(
    dev: &DrmDevice,
    bo_changed: bool,
    cur: CursorState,
    buf: Option<Arc<DumbBuffer>>,
) {
    if bo_changed {
        if let Some(b) = buf {
            let w = if cur.width > 0 { cur.width } else { b.width };
            let h = if cur.height > 0 { cur.height } else { b.height };
            let _ = dev.backend.update_cursor_2d(
                0,
                cur.x,
                cur.y,
                cur.hot_x,
                cur.hot_y,
                Some((&b.pages, w, h, b.pitch)),
            );
        } else {
            let _ = dev.backend.update_cursor_2d(0, 0, 0, 0, 0, None);
        }
    } else if cur.handle != 0 {
        let _ = dev
            .backend
            .move_cursor_2d(0, cur.x, cur.y, cur.hot_x, cur.hot_y);
    }
}

fn handle_cursor(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmModeCursor = read_user_struct(arg)?;
    if req.crtc_id != DRM_CRTC_ID {
        return Err(Errno::ENOENT);
    }
    let bo_changed = (req.flags & DRM_MODE_CURSOR_BO) != 0;
    let (cur, buf) = {
        let mut st = dev.state.lock();
        if bo_changed {
            st.kms.cursor.handle = req.handle;
            st.kms.cursor.width = req.width;
            st.kms.cursor.height = req.height;
        }
        if (req.flags & DRM_MODE_CURSOR_MOVE) != 0 {
            st.kms.cursor.x = req.x;
            st.kms.cursor.y = req.y;
        }
        let cur = st.kms.cursor;
        let buf = if cur.handle != 0 {
            st.handles.get(&cur.handle).cloned()
        } else {
            None
        };
        (cur, buf)
    };
    sync_legacy_cursor_to_backend(dev, bo_changed, cur, buf);
    Ok(0)
}

fn handle_cursor2(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmModeCursor2 = read_user_struct(arg)?;
    if req.crtc_id != DRM_CRTC_ID {
        return Err(Errno::ENOENT);
    }
    let bo_changed = (req.flags & DRM_MODE_CURSOR_BO) != 0;
    let (cur, buf) = {
        let mut st = dev.state.lock();
        if bo_changed {
            st.kms.cursor.handle = req.handle;
            st.kms.cursor.width = req.width;
            st.kms.cursor.height = req.height;
            st.kms.cursor.hot_x = req.hot_x;
            st.kms.cursor.hot_y = req.hot_y;
        }
        if (req.flags & DRM_MODE_CURSOR_MOVE) != 0 {
            st.kms.cursor.x = req.x;
            st.kms.cursor.y = req.y;
        }
        let cur = st.kms.cursor;
        let buf = if cur.handle != 0 {
            st.handles.get(&cur.handle).cloned()
        } else {
            None
        };
        (cur, buf)
    };
    sync_legacy_cursor_to_backend(dev, bo_changed, cur, buf);
    Ok(0)
}

fn handle_get_plane_resources(dev: &DrmDevice, client_key: u64, arg: usize) -> SysResult<usize> {
    let mut req: DrmModeGetPlaneRes = read_user_struct(arg)?;
    // Match upstream Linux virtio-gpu KMS: expose the virtualized cursor plane (`DRM_CURSOR_PLANE_ID`)
    // once the client opts into `DRM_CLIENT_CAP_CURSOR_PLANE_HOTSPOT` (as wlroots 0.18+ does).
    let show_cursor = dev
        .state
        .lock()
        .client_ref(client_key)
        .map(|c| c.client_caps.cursor_plane_hotspot)
        .unwrap_or(false);
    let planes_two = [DRM_PLANE_ID, DRM_CURSOR_PLANE_ID];
    let planes: &[u32] = if show_cursor {
        &planes_two
    } else {
        &planes_two[..1]
    };
    if req.plane_id_ptr != 0 && (req.count_planes as usize) >= planes.len() {
        write_user_slice(req.plane_id_ptr as usize, planes)?;
    }
    req.count_planes = planes.len() as u32;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn handle_get_plane(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let mut req: DrmModeGetPlane = read_user_struct(arg)?;
    let (plane_id, formats, crtc_id, fb_id): (u32, &[u32], u32, u32) = match req.plane_id {
        DRM_PLANE_ID => {
            let st = dev.state.lock();
            (
                DRM_PLANE_ID,
                &PLANE_FORMATS,
                st.kms.plane.crtc_id,
                st.kms.plane.fb_id,
            )
        }
        DRM_CURSOR_PLANE_ID => {
            let st = dev.state.lock();
            (
                DRM_CURSOR_PLANE_ID,
                &CURSOR_PLANE_FORMATS,
                st.kms.cursor_plane.crtc_id,
                st.kms.cursor_plane.fb_id,
            )
        }
        _ => return Err(Errno::ENOENT),
    };
    if req.format_type_ptr != 0 && (req.count_format_types as usize) >= formats.len() {
        write_user_slice(req.format_type_ptr as usize, formats)?;
    }
    req.plane_id = plane_id;
    req.crtc_id = crtc_id;
    req.fb_id = fb_id;
    req.possible_crtcs = 1; // bit 0 -> CRTC index 0 (ID 3)
    req.gamma_size = 0;
    req.count_format_types = formats.len() as u32;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn handle_set_plane(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmModeSetPlane = read_user_struct(arg)?;
    if req.plane_id != DRM_PLANE_ID && req.plane_id != DRM_CURSOR_PLANE_ID {
        return Err(Errno::ENOENT);
    }
    if req.crtc_id != 0 && req.crtc_id != DRM_CRTC_ID {
        return Err(Errno::ENOENT);
    }
    if req.plane_id == DRM_CURSOR_PLANE_ID {
        let target = {
            let mut st = dev.state.lock();
            if req.fb_id == 0 {
                st.kms.cursor_plane.fb_id = 0;
                st.kms.cursor_plane.crtc_id = 0;
                None
            } else {
                let fb = st.fbs.get(&req.fb_id).ok_or(Errno::ENOENT)?;
                if fb.width > 64 || fb.height > 64 {
                    return Err(Errno::EINVAL);
                }
                let tup = (fb.buffer.clone(), fb.width, fb.height, fb.pitch);
                st.kms.cursor_plane.fb_id = req.fb_id;
                st.kms.cursor_plane.crtc_id = if req.crtc_id != 0 {
                    req.crtc_id
                } else {
                    DRM_CRTC_ID
                };
                st.kms.cursor_plane.src_x = req.src_x as u64;
                st.kms.cursor_plane.src_y = req.src_y as u64;
                st.kms.cursor_plane.src_w = req.src_w as u64;
                st.kms.cursor_plane.src_h = req.src_h as u64;
                st.kms.cursor_plane.crtc_x = req.crtc_x as i64;
                st.kms.cursor_plane.crtc_y = req.crtc_y as i64;
                st.kms.cursor_plane.crtc_w = req.crtc_w as u64;
                st.kms.cursor_plane.crtc_h = req.crtc_h as u64;
                Some((
                    tup,
                    req.crtc_x,
                    req.crtc_y,
                    st.kms.cursor_plane.hotspot_x,
                    st.kms.cursor_plane.hotspot_y,
                ))
            }
        };
        match target {
            Some(((buf, w, h, pitch), x, y, hx, hy)) => {
                let _ = dev
                    .backend
                    .update_cursor_2d(0, x, y, hx, hy, Some((&buf.pages, w, h, pitch)));
            }
            None => {
                let _ = dev.backend.update_cursor_2d(0, 0, 0, 0, 0, None);
            }
        }
        return Ok(0);
    }
    let target = {
        let mut st = dev.state.lock();
        if req.fb_id == 0 {
            st.kms.plane.fb_id = 0;
            st.kms.plane.crtc_id = 0;
            st.crtc_fb_id = 0;
            None
        } else {
            let fb = st.fbs.get(&req.fb_id).ok_or(Errno::ENOENT)?;
            let tup = (
                fb.buffer.clone(),
                fb.owned_res.clone(),
                fb.effective_resource_id(),
                fb.fb_id,
                fb.width,
                fb.height,
                fb.pitch,
            );
            st.kms.plane.fb_id = req.fb_id;
            st.kms.plane.crtc_id = if req.crtc_id != 0 {
                req.crtc_id
            } else {
                DRM_CRTC_ID
            };
            st.kms.plane.src_x = req.src_x as u64;
            st.kms.plane.src_y = req.src_y as u64;
            st.kms.plane.src_w = req.src_w as u64;
            st.kms.plane.src_h = req.src_h as u64;
            st.kms.plane.crtc_x = req.crtc_x as i64;
            st.kms.plane.crtc_y = req.crtc_y as i64;
            st.kms.plane.crtc_w = req.crtc_w as u64;
            st.kms.plane.crtc_h = req.crtc_h as u64;
            st.crtc_fb_id = req.fb_id;
            Some(tup)
        }
    };

    match target {
        Some((buf, _owned_res, res_id, fb_id, w, h, pitch)) => {
            dev.scanout_and_flush_buffer(&buf, res_id, fb_id, w, h, pitch)?;
        }
        None => {
            dev.disable_scanout()?;
        }
    }
    Ok(0)
}

fn handle_obj_get_properties(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let mut req: DrmModeObjGetProperties = read_user_struct(arg)?;
    let (prop_ids, prop_vals) = object_props_snapshot(dev, req.obj_id, req.obj_type)?;
    if req.props_ptr != 0 && (req.count_props as usize) >= prop_ids.len() {
        write_user_slice(req.props_ptr as usize, &prop_ids)?;
    }
    if req.prop_values_ptr != 0 && (req.count_props as usize) >= prop_vals.len() {
        write_user_slice(req.prop_values_ptr as usize, &prop_vals)?;
    }
    req.count_props = prop_ids.len() as u32;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn handle_get_property(arg: usize) -> SysResult<usize> {
    let mut req: DrmModeGetProperty = read_user_struct(arg)?;
    let spec = prop_spec(req.prop_id).ok_or(Errno::ENOENT)?;

    if req.values_ptr != 0 && !spec.values.is_empty() && (req.count_values as usize) >= spec.values.len()
    {
        write_user_slice(req.values_ptr as usize, spec.values)?;
    }
    if req.enum_blob_ptr != 0
        && !spec.enums.is_empty()
        && (req.count_enum_blobs as usize) >= spec.enums.len()
    {
        let enums: Vec<DrmModePropertyEnum> = spec
            .enums
            .iter()
            .map(|&(v, label)| DrmModePropertyEnum::new(v, label))
            .collect();
        write_user_slice(req.enum_blob_ptr as usize, &enums)?;
    }

    req.flags = spec.flags;
    req.name = [0u8; 32];
    let nb = spec.name.as_bytes();
    let n = nb.len().min(31);
    req.name[..n].copy_from_slice(&nb[..n]);
    req.count_values = spec.values.len() as u32;
    req.count_enum_blobs = spec.enums.len() as u32;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn apply_single_property(
    dev: &DrmDevice,
    obj_id: u32,
    obj_type: u32,
    prop_id: u32,
    value: u64,
) -> SysResult<()> {
    let spec = prop_spec(prop_id).ok_or(Errno::ENOENT)?;
    if (spec.flags & DRM_MODE_PROP_IMMUTABLE) != 0 {
        return Err(Errno::EINVAL);
    }

    let (def_w, def_h) = dev.backend.preferred_mode();
    let mut scanout_target = None;
    let mut disable_scanout = false;
    let mut out_fence_ptr = 0u64;

    {
        let mut st = dev.state.lock();
        match obj_id {
            DRM_CONNECTOR_ID => {
                if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_CONNECTOR {
                    return Err(Errno::ENOENT);
                }
                match prop_id {
                    PROP_CONN_DPMS => {
                        if value > DRM_MODE_DPMS_OFF {
                            return Err(Errno::EINVAL);
                        }
                        st.kms.connector.dpms = value;
                    }
                    PROP_CONN_CRTC_ID => {
                        if value != 0 && value != DRM_CRTC_ID as u64 {
                            return Err(Errno::EINVAL);
                        }
                        st.kms.connector.crtc_id = value as u32;
                    }
                    _ => return Err(Errno::EINVAL),
                }
            }
            DRM_CRTC_ID => {
                if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_CRTC {
                    return Err(Errno::ENOENT);
                }
                match prop_id {
                    PROP_CRTC_ACTIVE => {
                        if value > 1 {
                            return Err(Errno::EINVAL);
                        }
                        st.kms.crtc.active = value;
                        if value == 0 {
                            disable_scanout = true;
                        }
                    }
                    PROP_CRTC_MODE_ID => {
                        if value == 0 {
                            st.kms.crtc.mode_id = 0;
                            st.kms.crtc.mode_valid = false;
                            st.kms.crtc.mode = DrmModeModeInfo::default();
                        } else {
                            let mode = st.kms.resolve_mode_blob(value as u32, def_w, def_h)?;
                            st.kms.crtc.mode_id = value as u32;
                            st.kms.crtc.mode = mode;
                            st.kms.crtc.mode_valid = true;
                        }
                    }
                    PROP_CRTC_OUT_FENCE_PTR => {
                        out_fence_ptr = value;
                    }
                    _ => return Err(Errno::EINVAL),
                }
            }
            DRM_PLANE_ID => {
                if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_PLANE {
                    return Err(Errno::ENOENT);
                }
                match prop_id {
                    PROP_PLANE_FB_ID => {
                        let fb_id = value as u32;
                        if fb_id == 0 {
                            st.kms.plane.fb_id = 0;
                            st.crtc_fb_id = 0;
                            disable_scanout = true;
                        } else {
                            let fb = st.fbs.get(&fb_id).ok_or(Errno::ENOENT)?;
                            scanout_target = Some((
                                fb.buffer.clone(),
                                fb.owned_res.clone(),
                                fb.effective_resource_id(),
                                fb.fb_id,
                                fb.width,
                                fb.height,
                                fb.pitch,
                            ));
                            st.kms.plane.fb_id = fb_id;
                            st.crtc_fb_id = fb_id;
                        }
                    }
                    PROP_PLANE_CRTC_ID => {
                        if value != 0 && value != DRM_CRTC_ID as u64 {
                            return Err(Errno::EINVAL);
                        }
                        st.kms.plane.crtc_id = value as u32;
                    }
                    PROP_PLANE_SRC_X => st.kms.plane.src_x = value,
                    PROP_PLANE_SRC_Y => st.kms.plane.src_y = value,
                    PROP_PLANE_SRC_W => st.kms.plane.src_w = value,
                    PROP_PLANE_SRC_H => st.kms.plane.src_h = value,
                    PROP_PLANE_CRTC_X => st.kms.plane.crtc_x = value as i64,
                    PROP_PLANE_CRTC_Y => st.kms.plane.crtc_y = value as i64,
                    PROP_PLANE_CRTC_W => st.kms.plane.crtc_w = value,
                    PROP_PLANE_CRTC_H => st.kms.plane.crtc_h = value,
                    PROP_PLANE_IN_FENCE_FD => {
                        let fd = value as i32;
                        if fd < -1 {
                            return Err(Errno::EINVAL);
                        }
                    }
                    PROP_PLANE_FB_DAMAGE_CLIPS => {
                        if value != 0 {
                            let blob_len = st
                                .kms
                                .lookup_blob_len(value as u32)
                                .ok_or(Errno::ENOENT)?;
                            if blob_len % size_of::<DrmModeRect>() != 0 {
                                return Err(Errno::EINVAL);
                            }
                        }
                        st.kms.plane.fb_damage_clips = value as u32;
                    }
                    _ => return Err(Errno::EINVAL),
                }
            }
            DRM_CURSOR_PLANE_ID => {
                if obj_type != DRM_MODE_OBJECT_ANY && obj_type != DRM_MODE_OBJECT_PLANE {
                    return Err(Errno::ENOENT);
                }
                match prop_id {
                    PROP_PLANE_FB_ID => {
                        let fb_id = value as u32;
                        if fb_id != 0 {
                            let fb = st.fbs.get(&fb_id).ok_or(Errno::ENOENT)?;
                            if fb.width > 64 || fb.height > 64 {
                                return Err(Errno::EINVAL);
                            }
                        }
                        st.kms.cursor_plane.fb_id = fb_id;
                    }
                    PROP_PLANE_CRTC_ID => {
                        if value != 0 && value != DRM_CRTC_ID as u64 {
                            return Err(Errno::EINVAL);
                        }
                        st.kms.cursor_plane.crtc_id = value as u32;
                    }
                    PROP_PLANE_SRC_X => st.kms.cursor_plane.src_x = value,
                    PROP_PLANE_SRC_Y => st.kms.cursor_plane.src_y = value,
                    PROP_PLANE_SRC_W => st.kms.cursor_plane.src_w = value,
                    PROP_PLANE_SRC_H => st.kms.cursor_plane.src_h = value,
                    PROP_PLANE_CRTC_X => st.kms.cursor_plane.crtc_x = value as i64,
                    PROP_PLANE_CRTC_Y => st.kms.cursor_plane.crtc_y = value as i64,
                    PROP_PLANE_CRTC_W => st.kms.cursor_plane.crtc_w = value,
                    PROP_PLANE_CRTC_H => st.kms.cursor_plane.crtc_h = value,
                    PROP_PLANE_IN_FENCE_FD => {
                        let fd = value as i32;
                        if fd < -1 {
                            return Err(Errno::EINVAL);
                        }
                    }
                    PROP_PLANE_HOTSPOT_X => st.kms.cursor_plane.hotspot_x = value as i32,
                    PROP_PLANE_HOTSPOT_Y => st.kms.cursor_plane.hotspot_y = value as i32,
                    _ => return Err(Errno::EINVAL),
                }
            }
            _ => return Err(Errno::ENOENT),
        }
    }

    if out_fence_ptr != 0 {
        write_user_struct(out_fence_ptr as usize, &-1i32)?;
    }

    if let Some((buf, _owned_res, res_id, fb_id, fw, fh, pitch)) = scanout_target {
        dev.scanout_and_flush_buffer(&buf, res_id, fb_id, fw, fh, pitch)?;
    } else if disable_scanout {
        dev.disable_scanout()?;
    }
    Ok(())
}

fn handle_connector_set_property(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmModeConnectorSetProperty = read_user_struct(arg)?;
    apply_single_property(
        dev,
        req.connector_id,
        DRM_MODE_OBJECT_CONNECTOR,
        req.prop_id,
        req.value,
    )?;
    Ok(0)
}

fn handle_obj_set_property(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmModeObjSetProperty = read_user_struct(arg)?;
    apply_single_property(dev, req.obj_id, req.obj_type, req.prop_id, req.value)?;
    Ok(0)
}

fn handle_get_prop_blob(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let mut req: DrmModeGetBlob = read_user_struct(arg)?;
    let (w, h) = dev.backend.preferred_mode();
    let data = {
        let st = dev.state.lock();
        st.kms
            .lookup_blob(req.blob_id, w, h)
            .ok_or(Errno::ENOENT)?
    };
    if req.data != 0 && (req.length as usize) >= data.len() {
        copy_to_user_bytes(req.data as usize, &data)?;
    }
    req.length = data.len() as u32;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn handle_create_prop_blob(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let mut req: DrmModeCreateBlob = read_user_struct(arg)?;
    if req.length == 0 || req.length > (1024 * 1024) {
        return Err(Errno::EINVAL);
    }
    let mut buf = vec![0u8; req.length as usize];
    copy_from_user_bytes(&mut buf, req.data as usize)?;
    let blob_id = {
        let mut st = dev.state.lock();
        let id = st.kms.next_blob_id;
        st.kms.next_blob_id = st.kms.next_blob_id.wrapping_add(1).max(60);
        st.kms.user_blobs.insert(id, buf);
        id
    };
    req.blob_id = blob_id;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn handle_destroy_prop_blob(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmModeDestroyBlob = read_user_struct(arg)?;
    let mut st = dev.state.lock();
    if st.kms.user_blobs.remove(&req.blob_id).is_none() {
        return Err(Errno::ENOENT);
    }
    if st.kms.crtc.mode_id == req.blob_id {
        st.kms.crtc.mode_id = 0;
    }
    Ok(0)
}

fn handle_atomic(dev: &DrmDevice, client_key: u64, arg: usize) -> SysResult<usize> {
    let req: DrmModeAtomic = read_user_struct(arg)?;
    if req.reserved != 0 {
        return Err(Errno::EINVAL);
    }
    let count_objs = req.count_objs as usize;
    if count_objs > 64 {
        return Err(Errno::EINVAL);
    }

    let objs: Vec<u32> = if count_objs > 0 {
        read_user_slice(req.objs_ptr as usize, count_objs)?
    } else {
        Vec::new()
    };
    let count_props: Vec<u32> = if count_objs > 0 {
        read_user_slice(req.count_props_ptr as usize, count_objs)?
    } else {
        Vec::new()
    };
    let mut total_props = 0usize;
    for &c in &count_props {
        total_props = total_props.checked_add(c as usize).ok_or(Errno::EINVAL)?;
    }
    if total_props > 512 {
        return Err(Errno::EINVAL);
    }

    let props: Vec<u32> = if total_props > 0 {
        read_user_slice(req.props_ptr as usize, total_props)?
    } else {
        Vec::new()
    };
    let prop_values: Vec<u64> = if total_props > 0 {
        read_user_slice(req.prop_values_ptr as usize, total_props)?
    } else {
        Vec::new()
    };

    let test_only = (req.flags & DRM_MODE_ATOMIC_TEST_ONLY) != 0;
    let want_event = !test_only && (req.flags & DRM_MODE_PAGE_FLIP_EVENT) != 0;
    let (def_w, def_h) = dev.backend.preferred_mode();

    enum AtomicPrimaryAction {
        Noop,
        Disable,
        Present {
            buf: Arc<DumbBuffer>,
            _owned_res: Option<Arc<crate::drm::OwnedGpuResource>>,
            res_id: u32,
            fb_id: u32,
            w: u32,
            h: u32,
            pitch: u32,
            bpp: u32,
            pixel_format: u32,
            damage_rects: Vec<DamageRect>,
            transfer_rect: Option<DamageRect>,
            flush_rect: Option<DamageRect>,
        },
    }

    enum AtomicCursorAction {
        Noop,
        Hide,
        Update {
            buf: Arc<DumbBuffer>,
            w: u32,
            h: u32,
            pitch: u32,
            x: i32,
            y: i32,
            hot_x: i32,
            hot_y: i32,
        },
        Move {
            x: i32,
            y: i32,
            hot_x: i32,
            hot_y: i32,
        },
    }

    // Validate all object/property updates atomically against a staged copy before committing.
    let (
        staged_plane,
        staged_cursor_plane,
        staged_crtc,
        staged_conn,
        out_fence_ptr,
        touched_cursor,
        cursor_fb_touched,
        is_cursor_only,
    ) = {
        let mut st = dev.state.lock();
        if want_event && st.client_mut(client_key).pending_flip {
            return Err(Errno::EBUSY);
        }

        let prev_plane = st.kms.plane;
        let mut staged_plane = prev_plane;
        let mut staged_cursor_plane = st.kms.cursor_plane;
        let mut staged_crtc = st.kms.crtc;
        let mut staged_conn = st.kms.connector;
        let prev_crtc_active = st.kms.crtc.active;
        let prev_crtc_mode_id = st.kms.crtc.mode_id;
        let mut out_fence_ptr = 0u64;
        let mut touched_primary = false;
        let mut touched_cursor = false;
        let mut cursor_fb_touched = false;

        let mut cursor = 0usize;
        for i in 0..count_objs {
            let obj_id = objs[i];
            let n = count_props[i] as usize;
            for _ in 0..n {
                let prop_id = props[cursor];
                let val = prop_values[cursor];
                cursor += 1;

                let spec = prop_spec(prop_id).ok_or(Errno::ENOENT)?;
                if (spec.flags & DRM_MODE_PROP_IMMUTABLE) != 0 {
                    return Err(Errno::EINVAL);
                }

                match obj_id {
                    DRM_PLANE_ID => {
                        touched_primary = true;
                        match prop_id {
                            PROP_PLANE_FB_ID => {
                                let fb_id = val as u32;
                                if fb_id != 0 && !st.fbs.contains_key(&fb_id) {
                                    return Err(Errno::ENOENT);
                                }
                                staged_plane.fb_id = fb_id;
                            }
                            PROP_PLANE_CRTC_ID => {
                                if val != 0 && val != DRM_CRTC_ID as u64 {
                                    return Err(Errno::EINVAL);
                                }
                                staged_plane.crtc_id = val as u32;
                            }
                            PROP_PLANE_SRC_X => staged_plane.src_x = val,
                            PROP_PLANE_SRC_Y => staged_plane.src_y = val,
                            PROP_PLANE_SRC_W => staged_plane.src_w = val,
                            PROP_PLANE_SRC_H => staged_plane.src_h = val,
                            PROP_PLANE_CRTC_X => staged_plane.crtc_x = val as i64,
                            PROP_PLANE_CRTC_Y => staged_plane.crtc_y = val as i64,
                            PROP_PLANE_CRTC_W => staged_plane.crtc_w = val,
                            PROP_PLANE_CRTC_H => staged_plane.crtc_h = val,
                            PROP_PLANE_IN_FENCE_FD => {
                                let fd = val as i32;
                                if fd < -1 {
                                    return Err(Errno::EINVAL);
                                }
                            }
                            PROP_PLANE_FB_DAMAGE_CLIPS => {
                                if val != 0 {
                                    let blob_len = st
                                        .kms
                                        .lookup_blob_len(val as u32)
                                        .ok_or(Errno::ENOENT)?;
                                    if blob_len % size_of::<DrmModeRect>() != 0 {
                                        return Err(Errno::EINVAL);
                                    }
                                }
                                staged_plane.fb_damage_clips = val as u32;
                            }
                            _ => return Err(Errno::EINVAL),
                        }
                    }
                    DRM_CURSOR_PLANE_ID => {
                        touched_cursor = true;
                        match prop_id {
                            PROP_PLANE_FB_ID => {
                                let fb_id = val as u32;
                                if fb_id != 0 {
                                    let fb = st.fbs.get(&fb_id).ok_or(Errno::ENOENT)?;
                                    if fb.width > 64 || fb.height > 64 {
                                        return Err(Errno::EINVAL);
                                    }
                                }
                                staged_cursor_plane.fb_id = fb_id;
                                cursor_fb_touched = true;
                            }
                            PROP_PLANE_CRTC_ID => {
                                if val != 0 && val != DRM_CRTC_ID as u64 {
                                    return Err(Errno::EINVAL);
                                }
                                staged_cursor_plane.crtc_id = val as u32;
                            }
                            PROP_PLANE_SRC_X => staged_cursor_plane.src_x = val,
                            PROP_PLANE_SRC_Y => staged_cursor_plane.src_y = val,
                            PROP_PLANE_SRC_W => staged_cursor_plane.src_w = val,
                            PROP_PLANE_SRC_H => staged_cursor_plane.src_h = val,
                            PROP_PLANE_CRTC_X => staged_cursor_plane.crtc_x = val as i64,
                            PROP_PLANE_CRTC_Y => staged_cursor_plane.crtc_y = val as i64,
                            PROP_PLANE_CRTC_W => staged_cursor_plane.crtc_w = val,
                            PROP_PLANE_CRTC_H => staged_cursor_plane.crtc_h = val,
                            PROP_PLANE_IN_FENCE_FD => {
                                let fd = val as i32;
                                if fd < -1 {
                                    return Err(Errno::EINVAL);
                                }
                            }
                            PROP_PLANE_HOTSPOT_X => {
                                staged_cursor_plane.hotspot_x = val as i32;
                            }
                            PROP_PLANE_HOTSPOT_Y => {
                                staged_cursor_plane.hotspot_y = val as i32;
                            }
                            _ => return Err(Errno::EINVAL),
                        }
                    }
                    DRM_CRTC_ID => match prop_id {
                        PROP_CRTC_ACTIVE => {
                            if val > 1 {
                                return Err(Errno::EINVAL);
                            }
                            staged_crtc.active = val;
                        }
                        PROP_CRTC_MODE_ID => {
                            if val == 0 {
                                staged_crtc.mode_id = 0;
                                staged_crtc.mode_valid = false;
                                staged_crtc.mode = DrmModeModeInfo::default();
                            } else {
                                let mode = st.kms.resolve_mode_blob(val as u32, def_w, def_h)?;
                                staged_crtc.mode_id = val as u32;
                                staged_crtc.mode = mode;
                                staged_crtc.mode_valid = true;
                            }
                        }
                        PROP_CRTC_OUT_FENCE_PTR => {
                            out_fence_ptr = val;
                        }
                        _ => return Err(Errno::EINVAL),
                    },
                    DRM_CONNECTOR_ID => match prop_id {
                        PROP_CONN_DPMS => {
                            if val > DRM_MODE_DPMS_OFF {
                                return Err(Errno::EINVAL);
                            }
                            staged_conn.dpms = val;
                        }
                        PROP_CONN_CRTC_ID => {
                            if val != 0 && val != DRM_CRTC_ID as u64 {
                                return Err(Errno::EINVAL);
                            }
                            staged_conn.crtc_id = val as u32;
                        }
                        _ => return Err(Errno::EINVAL),
                    },
                    _ => return Err(Errno::ENOENT),
                }
            }
        }

        if test_only {
            return Ok(0);
        }

        let crtc_active_or_mode_changed =
            staged_crtc.active != prev_crtc_active || staged_crtc.mode_id != prev_crtc_mode_id;
        let primary_state_changed = staged_plane.fb_id != prev_plane.fb_id
            || staged_plane.crtc_id != prev_plane.crtc_id
            || staged_plane.src_x != prev_plane.src_x
            || staged_plane.src_y != prev_plane.src_y
            || staged_plane.src_w != prev_plane.src_w
            || staged_plane.src_h != prev_plane.src_h
            || staged_plane.crtc_x != prev_plane.crtc_x
            || staged_plane.crtc_y != prev_plane.crtc_y
            || staged_plane.crtc_w != prev_plane.crtc_w
            || staged_plane.crtc_h != prev_plane.crtc_h
            || staged_plane.fb_damage_clips != 0;
        // wlroots re-emits unchanged primary plane props (with `FB_DAMAGE_CLIPS=0` and same `FB_ID`)
        // alongside `DRM_CURSOR_PLANE_ID` on pure cursor moves; treat that as cursor-only so pointer
        // motion performs ZERO primary framebuffer transfers or flushes.
        let is_cursor_only = touched_cursor
            && !crtc_active_or_mode_changed
            && (!touched_primary || (!primary_state_changed && prev_plane.fb_id != 0));
        (
            staged_plane,
            staged_cursor_plane,
            staged_crtc,
            staged_conn,
            out_fence_ptr,
            touched_cursor,
            cursor_fb_touched,
            is_cursor_only,
        )
    };

    // Write OUT_FENCE_PTR (`-1i32`, no async fence FD) outside lock BEFORE mutating hardware state
    // so an invalid user pointer fails cleanly with `EFAULT` and zero side effects.
    if out_fence_ptr != 0 {
        write_user_struct(out_fence_ptr as usize, &-1i32)?;
    }

    // Reserve pending-flip slot, resolve multi-rect `FB_DAMAGE_CLIPS`, and snapshot target FBs.
    let is_async = (req.flags & DRM_MODE_PAGE_FLIP_ASYNC) != 0;
    let (primary_action, cursor_action) = {
        let mut st = dev.state.lock();
        if let Some(now_ns) = DrmDevice::monotonic_now_ns() {
            st.advance_scheduled_flips(now_ns);
        }
        if want_event {
            let cli = st.client_mut(client_key);
            if cli.pending_flip {
                return Err(Errno::EBUSY);
            }
            cli.pending_flip = true;
        }

        let primary_action = if is_cursor_only {
            AtomicPrimaryAction::Noop
        } else if staged_crtc.active != 0 && staged_plane.fb_id != 0 {
            let fb_id = staged_plane.fb_id;
            let fb_meta = st.fbs.get(&fb_id).map(|fb| {
                (
                    fb.buffer.clone(),
                    fb.owned_res.clone(),
                    fb.effective_resource_id(),
                    fb.fb_id,
                    fb.width,
                    fb.height,
                    fb.pitch,
                    fb.bpp,
                    fb.pixel_format,
                    fb.pending_transfer,
                )
            });
            match fb_meta {
                Some((buf, owned_res, res_id, fb_id, w, h, pitch, bpp, pixel_format, prev_pending)) => {
                    // Collect individual clamped rects from `FB_DAMAGE_CLIPS` (up to 4 disjoint
                    // clips, or bounding union if >4 clips or no clips blob).
                    let mut damage_rects: Vec<DamageRect> = Vec::new();
                    let flush_rect: Option<DamageRect> = if staged_plane.fb_damage_clips != 0 {
                        if let Some(blob) = st.kms.user_blobs.get(&staged_plane.fb_damage_clips) {
                            if blob.len() >= size_of::<DrmModeRect>() {
                                let mut acc: Option<DamageRect> = None;
                                for chunk in blob.chunks_exact(size_of::<DrmModeRect>()) {
                                    let x1 = i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                    let y1 = i32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                                    let x2 = i32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                                    let y2 = i32::from_ne_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
                                    let cx1 = x1.max(0) as u32;
                                    let cy1 = y1.max(0) as u32;
                                    let cx2 = x2.max(0) as u32;
                                    let cy2 = y2.max(0) as u32;
                                    if cx2 > cx1 && cy2 > cy1 {
                                        if let Some(clamped) = (DamageRect {
                                            x: cx1,
                                            y: cy1,
                                            w: cx2 - cx1,
                                            h: cy2 - cy1,
                                        })
                                        .clamp(w, h)
                                        {
                                            acc = DamageRect::union_opt(acc, Some(clamped));
                                            if damage_rects.len() < 4 {
                                                damage_rects.push(clamped);
                                            }
                                        }
                                    }
                                }
                                if blob.len() / size_of::<DrmModeRect>() > 4 {
                                    damage_rects.clear();
                                    if let Some(u) = acc {
                                        damage_rects.push(u);
                                    }
                                }
                                acc
                            } else {
                                Some(DamageRect::full(w, h))
                            }
                        } else {
                            Some(DamageRect::full(w, h))
                        }
                    } else {
                        // Leave `damage_rects` empty when `FB_DAMAGE_CLIPS == 0` so persistent
                        // scanout diffs against `primary_fb` and skips unchanged cursor-move flips,
                        // while fallback backends still receive full-frame `flush_rect`.
                        Some(DamageRect::full(w, h))
                    };

                    // Keep swapchain `pending_transfer` exact for fallback backends (e.g. SoftwareDisplayBackend).
                    let transfer_rect =
                        DamageRect::union_opt(prev_pending, flush_rect).and_then(|r| r.clamp(w, h));
                    for (&other_id, other_fb) in st.fbs.iter_mut() {
                        if other_id == fb_id {
                            other_fb.pending_transfer = None;
                        } else if let Some(fr) = flush_rect {
                            let clamped = fr.clamp(other_fb.width, other_fb.height);
                            other_fb.pending_transfer =
                                DamageRect::union_opt(other_fb.pending_transfer, clamped);
                        }
                    }

                    AtomicPrimaryAction::Present {
                        buf,
                        _owned_res: owned_res,
                        res_id,
                        fb_id,
                        w,
                        h,
                        pitch,
                        bpp,
                        pixel_format,
                        damage_rects,
                        transfer_rect,
                        flush_rect,
                    }
                }
                None => {
                    if want_event {
                        st.client_mut(client_key).pending_flip = false;
                    }
                    return Err(Errno::ENOENT);
                }
            }
        } else {
            AtomicPrimaryAction::Disable
        };

        let cursor_action = if staged_crtc.active == 0 {
            if st.kms.cursor_plane.fb_id != 0 {
                AtomicCursorAction::Hide
            } else {
                AtomicCursorAction::Noop
            }
        } else if !touched_cursor {
            AtomicCursorAction::Noop
        } else if staged_cursor_plane.fb_id == 0 || staged_cursor_plane.crtc_id == 0 {
            AtomicCursorAction::Hide
        } else if cursor_fb_touched || st.kms.cursor_plane.fb_id != staged_cursor_plane.fb_id {
            match st.fbs.get(&staged_cursor_plane.fb_id) {
                Some(cfb) => AtomicCursorAction::Update {
                    buf: cfb.buffer.clone(),
                    w: cfb.width,
                    h: cfb.height,
                    pitch: cfb.pitch,
                    x: staged_cursor_plane.crtc_x as i32,
                    y: staged_cursor_plane.crtc_y as i32,
                    hot_x: staged_cursor_plane.hotspot_x,
                    hot_y: staged_cursor_plane.hotspot_y,
                },
                None => {
                    if want_event {
                        st.client_mut(client_key).pending_flip = false;
                    }
                    return Err(Errno::ENOENT);
                }
            }
        } else {
            AtomicCursorAction::Move {
                x: staged_cursor_plane.crtc_x as i32,
                y: staged_cursor_plane.crtc_y as i32,
                hot_x: staged_cursor_plane.hotspot_x,
                hot_y: staged_cursor_plane.hotspot_y,
            }
        };

        (primary_action, cursor_action)
    };

    // Perform hardware VirtIO-GPU 2D primary scanout & cursorq commands outside `dev.state` lock.
    r20_core::perf::PERF
        .drm_atomic_commits
        .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let flush_res: SysResult<bool> = match &primary_action {
        AtomicPrimaryAction::Noop => Ok(false),
        AtomicPrimaryAction::Disable => dev.disable_scanout().map(|_| false),
        AtomicPrimaryAction::Present {
            buf,
            res_id,
            fb_id,
            w,
            h,
            pitch,
            bpp,
            pixel_format,
            damage_rects,
            transfer_rect,
            flush_rect,
            ..
        } => {
            let flushed = dev.scanout_and_flush_damage_rects(
                buf,
                *res_id,
                *fb_id,
                *w,
                *h,
                *pitch,
                *bpp,
                *pixel_format,
                damage_rects,
                *transfer_rect,
                *flush_rect,
            )?;
            if flushed {
                let is_full = match flush_rect {
                    Some(r) => !damage_rects.is_empty() && r.w >= *w && r.h >= *h,
                    None => false,
                };
                if is_full {
                    r20_core::perf::PERF
                        .drm_full_flushes
                        .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                } else {
                    r20_core::perf::PERF
                        .drm_partial_flushes
                        .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                }
            }
            Ok(flushed)
        }
    };

    let primary_flushed = match flush_res {
        Ok(f) => f,
        Err(e) => {
            if want_event {
                dev.state.lock().client_mut(client_key).pending_flip = false;
            }
            return Err(e);
        }
    };

    match cursor_action {
        AtomicCursorAction::Noop => {}
        AtomicCursorAction::Hide => {
            let _ = dev.backend.update_cursor_2d(0, 0, 0, 0, 0, None);
        }
        AtomicCursorAction::Update {
            buf,
            w,
            h,
            pitch,
            x,
            y,
            hot_x,
            hot_y,
        } => {
            let _ = dev
                .backend
                .update_cursor_2d(0, x, y, hot_x, hot_y, Some((&buf.pages, w, h, pitch)));
        }
        AtomicCursorAction::Move { x, y, hot_x, hot_y } => {
            let _ = dev.backend.move_cursor_2d(0, x, y, hot_x, hot_y);
        }
    }

    // Commit staged state and emit flip event (cursor-only / pixel-unchanged commits complete
    // immediately without waiting on a primary 60 Hz VBlank slot).
    let effective_async = is_async || is_cursor_only || (touched_cursor && !primary_flushed);
    let wake_now = {
        let mut st = dev.state.lock();
        let mut committed_plane = staged_plane;
        // Linux DRM atomic semantics: `FB_DAMAGE_CLIPS` applies only to the current commit.
        committed_plane.fb_damage_clips = 0;
        st.kms.plane = committed_plane;
        st.kms.cursor_plane = staged_cursor_plane;
        st.kms.crtc = staged_crtc;
        st.kms.connector = staged_conn;
        st.crtc_fb_id = if staged_crtc.active != 0 {
            staged_plane.fb_id
        } else {
            0
        };
        if want_event {
            DrmDevice::emit_or_schedule_flip_locked(
                &mut st,
                client_key,
                req.user_data,
                effective_async,
            )
        } else {
            false
        }
    };

    if wake_now {
        dev.waitq.wake_all();
        r20_core::services::KernelServices::notify_io_event();
    }
    Ok(0)
}

fn handle_create_lease(
    dev: &DrmDevice,
    dev_arc: Option<&Arc<DrmDevice>>,
    arg: usize,
) -> SysResult<usize> {
    let mut req: DrmModeCreateLease = read_user_struct(arg)?;
    let allowed_flags =
        OpenFlags::O_CLOEXEC.bits() | OpenFlags::O_NONBLOCK.bits() | OpenFlags::O_ACCMODE;
    if (req.flags & !allowed_flags) != 0 {
        return Err(Errno::EINVAL);
    }
    if req.object_count > 64 {
        return Err(Errno::EINVAL);
    }

    let mut objects = Vec::new();
    if req.object_count > 0 {
        if req.object_ids == 0 {
            return Err(Errno::EFAULT);
        }
        let ids: Vec<u32> = read_user_slice(req.object_ids as usize, req.object_count as usize)?;
        for id in ids {
            if !matches!(
                id,
                DRM_CONNECTOR_ID
                    | DRM_ENCODER_ID
                    | DRM_CRTC_ID
                    | DRM_PLANE_ID
                    | DRM_CURSOR_PLANE_ID
            ) {
                return Err(Errno::ENOENT);
            }
            if objects.contains(&id) {
                return Err(Errno::EINVAL);
            }
            objects.push(id);
        }
    }

    let card_arc = dev_arc
        .cloned()
        .or_else(|| crate::drm_card_arc(dev.card_idx as usize))
        .ok_or(Errno::ENODEV)?;
    let open_flags = OpenFlags(
        OpenFlags::O_RDWR.bits()
            | (req.flags & (OpenFlags::O_NONBLOCK.bits() | OpenFlags::O_CLOEXEC.bits())),
    );
    let leased = card_arc.open_client(open_flags);

    let lessee_id = {
        let mut st = card_arc.state.lock();
        let lid = st.kms.next_lessee_id;
        st.kms.next_lessee_id = st.kms.next_lessee_id.wrapping_add(1).max(1);
        st.kms.leases.insert(
            lid,
            DrmLeaseEntry {
                objects,
                revoked: false,
            },
        );
        st.client_mut(leased.client_key).lessee_id = Some(lid);
        lid
    };

    let fd = match install_drm_fd(leased.clone(), req.flags) {
        Ok(fd) => fd,
        Err(e) => {
            card_arc.state.lock().kms.leases.remove(&lessee_id);
            return Err(e);
        }
    };

    req.lessee_id = lessee_id;
    req.fd = fd as u32;
    if let Err(e) = write_user_struct(arg, &req) {
        card_arc.state.lock().kms.leases.remove(&lessee_id);
        return Err(e);
    }
    Ok(0)
}

fn handle_list_lessees(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let mut req: DrmModeListLessees = read_user_struct(arg)?;
    let lessees: Vec<u32> = {
        let st = dev.state.lock();
        st.kms
            .leases
            .iter()
            .filter(|(_, entry)| !entry.revoked)
            .map(|(&id, _)| id)
            .collect()
    };
    let to_copy = (req.count_lessees as usize).min(lessees.len());
    if req.lessees_ptr != 0 && to_copy > 0 {
        write_user_slice(req.lessees_ptr as usize, &lessees[..to_copy])?;
    }
    req.count_lessees = lessees.len() as u32;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn handle_get_lease(dev: &DrmDevice, client_key: u64, arg: usize) -> SysResult<usize> {
    let mut req: DrmModeGetLease = read_user_struct(arg)?;
    let objects: Vec<u32> = {
        let st = dev.state.lock();
        if let Some(lid) = st.client_ref(client_key).and_then(|c| c.lessee_id) {
            match st.kms.leases.get(&lid) {
                Some(entry) if !entry.revoked => entry.objects.clone(),
                _ => Vec::new(),
            }
        } else {
            vec![DRM_CONNECTOR_ID, DRM_ENCODER_ID, DRM_CRTC_ID, DRM_PLANE_ID]
        }
    };
    let to_copy = (req.count_objects as usize).min(objects.len());
    if req.objects_ptr != 0 && to_copy > 0 {
        write_user_slice(req.objects_ptr as usize, &objects[..to_copy])?;
    }
    req.count_objects = objects.len() as u32;
    write_user_struct(arg, &req)?;
    Ok(0)
}

fn handle_revoke_lease(dev: &DrmDevice, arg: usize) -> SysResult<usize> {
    let req: DrmModeRevokeLease = read_user_struct(arg)?;
    let mut st = dev.state.lock();
    let entry = st.kms.leases.get_mut(&req.lessee_id).ok_or(Errno::ENOENT)?;
    entry.revoked = true;
    entry.objects.clear();
    Ok(0)
}

// ---------------------------------------------------------------------------
// Per-Open Isolated DRM Client Handle (`DrmClientFile`)
// ---------------------------------------------------------------------------

/// Per-open DRM card file description isolating `client_caps`, `O_NONBLOCK`,
/// and vblank/page-flip events across concurrent opens (e.g. `seatd` + `labwc`),
/// while sharing the underlying display hardware and dumb-buffer/FB pool.
pub struct DrmClientFile {
    device: Arc<DrmDevice>,
    client_key: u64,
    open_flags: IrqSpinLock<OpenFlags>,
}

impl DrmClientFile {
    pub(crate) fn new(device: Arc<DrmDevice>, client_key: u64, flags: OpenFlags) -> Self {
        Self {
            device,
            client_key,
            open_flags: IrqSpinLock::with_rank(flags, LockRank::File),
        }
    }

    pub fn device(&self) -> &Arc<DrmDevice> {
        &self.device
    }

    pub fn client_caps(&self) -> ClientCaps {
        self.device.client_caps_for(self.client_key)
    }
}

impl Drop for DrmClientFile {
    fn drop(&mut self) {
        let mut st = self.device.state.lock();
        if let Some(slot) = st.clients.remove(&self.client_key) {
            if let Some(lid) = slot.lessee_id {
                st.kms.leases.remove(&lid);
            }
        }
    }
}

impl FileOps for DrmClientFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.device
            .read_events_for_client(self.client_key, self.flags().is_nonblock(), buf)
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.device
            .ioctl_for_client(Some(&self.device), self.client_key, cmd, arg)
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        self.device.poll_events_for_client(self.client_key)
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.device.waitq.subscribe(wq);
        true
    }

    fn next_poll_deadline_ns(&self) -> Option<u64> {
        self.device.next_flip_deadline_for_client(self.client_key)
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.device.mmap_frame(page_offset)
    }

    fn stat(&self) -> SysResult<KStat> {
        self.device.stat()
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

// ---------------------------------------------------------------------------
// DRM Card CharDevice (`226:N`) & Render Node `/dev/dri/renderD128` (`226:128`)
// ---------------------------------------------------------------------------

/// `CharDevice` wrapper for `/dev/dri/cardN` exposing exact Linux `rdev = makedev(226, N)`.
pub struct DrmCardCharDevice {
    dev_name: String,
    card_idx: u32,
    device: Arc<DrmDevice>,
}

impl DrmCardCharDevice {
    pub fn new(card_idx: u32, device: Arc<DrmDevice>) -> Self {
        Self {
            dev_name: format!("dri/card{}", card_idx),
            card_idx,
            device,
        }
    }

    pub fn device(&self) -> &Arc<DrmDevice> {
        &self.device
    }
}

impl CharDevice for DrmCardCharDevice {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.device.read(buf)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.device.write(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.device.ioctl_for_client(
            Some(&self.device),
            DrmDevice::current_process_client_key(),
            cmd,
            arg,
        )
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        self.device.poll(events)
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.device.waitq.subscribe(wq);
        true
    }

    fn next_poll_deadline_ns(&self) -> Option<u64> {
        self.device
            .next_flip_deadline_for_client(DrmDevice::current_process_client_key())
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.device.mmap_frame(page_offset)
    }

    fn dev_rdev(&self) -> u64 {
        makedev(DRM_MAJOR, self.card_idx)
    }

    fn name(&self) -> &str {
        &self.dev_name
    }
}

/// Unprivileged DRM render node (`/dev/dri/renderD128`, `226:128`) implementing `FileOps`.
///
/// Permits buffer allocation/mapping/PRIME sharing (`VERSION`, `GET_CAP`, `CREATE_DUMB`,
/// `MAP_DUMB`, `DESTROY_DUMB`, `GEM_CLOSE`, `PRIME_HANDLE_TO_FD`, `PRIME_FD_TO_HANDLE`,
/// `mmap_frame`) while rejecting privileged KMS modeset/master ioctls with `EACCES`.
pub struct DrmRenderDevice {
    render_idx: u32,
    card: Arc<dyn FileOps>,
    open_flags: IrqSpinLock<OpenFlags>,
}

impl DrmRenderDevice {
    pub fn new(render_idx: u32, card: Arc<dyn FileOps>) -> Self {
        Self {
            render_idx,
            card,
            open_flags: IrqSpinLock::with_rank(OpenFlags::O_RDWR, LockRank::File),
        }
    }

    pub fn from_card(card: Arc<DrmDevice>) -> Self {
        Self::new(0, card)
    }

    fn is_render_allowed_ioctl(cmd: usize) -> bool {
        matches!(
            cmd,
            DRM_IOCTL_VERSION
                | DRM_IOCTL_GET_CAP
                | DRM_IOCTL_MODE_CREATE_DUMB
                | DRM_IOCTL_MODE_MAP_DUMB
                | DRM_IOCTL_MODE_DESTROY_DUMB
                | DRM_IOCTL_GEM_CLOSE
                | DRM_IOCTL_PRIME_HANDLE_TO_FD
                | DRM_IOCTL_PRIME_FD_TO_HANDLE
        )
    }

    fn is_privileged_drm_ioctl(cmd: usize) -> bool {
        if matches!(
            cmd,
            DRM_IOCTL_GET_MAGIC
                | DRM_IOCTL_AUTH_MAGIC
                | DRM_IOCTL_WAIT_VBLANK
                | DRM_IOCTL_SET_MASTER
                | DRM_IOCTL_DROP_MASTER
                | DRM_IOCTL_SET_CLIENT_CAP
                | DRM_IOCTL_MODE_GETRESOURCES
                | DRM_IOCTL_MODE_GETCRTC
                | DRM_IOCTL_MODE_SETCRTC
                | DRM_IOCTL_MODE_GETENCODER
                | DRM_IOCTL_MODE_GETCONNECTOR
                | DRM_IOCTL_MODE_GETFB
                | DRM_IOCTL_MODE_ADDFB
                | DRM_IOCTL_MODE_ADDFB2
                | DRM_IOCTL_MODE_RMFB
                | DRM_IOCTL_MODE_CLOSEFB
                | DRM_IOCTL_MODE_PAGE_FLIP
                | DRM_IOCTL_MODE_DIRTYFB
                | DRM_IOCTL_MODE_CURSOR
                | DRM_IOCTL_MODE_CURSOR2
                | DRM_IOCTL_MODE_GETPLANERESOURCES
                | DRM_IOCTL_MODE_GETPLANE
                | DRM_IOCTL_MODE_SETPLANE
                | DRM_IOCTL_MODE_OBJ_GETPROPERTIES
                | DRM_IOCTL_MODE_OBJ_SETPROPERTY
                | DRM_IOCTL_MODE_GETPROPERTY
                | DRM_IOCTL_MODE_SETPROPERTY
                | DRM_IOCTL_MODE_GETPROPBLOB
                | DRM_IOCTL_MODE_CREATEPROPBLOB
                | DRM_IOCTL_MODE_DESTROYPROPBLOB
                | DRM_IOCTL_MODE_ATOMIC
                | DRM_IOCTL_MODE_CREATE_LEASE
                | DRM_IOCTL_MODE_LIST_LESSEES
                | DRM_IOCTL_MODE_GET_LEASE
                | DRM_IOCTL_MODE_REVOKE_LEASE
        ) {
            return true;
        }
        // Any other DRM modeset ioctl (type 'd', nr >= 0xA0) is privileged on render nodes.
        ((cmd >> 8) & 0xFF) == (b'd' as usize) && (cmd & 0xFF) >= 0xA0
    }
}

impl FileOps for DrmRenderDevice {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.len() < size_of::<DrmEventVblank>() {
            return Err(Errno::EINVAL);
        }
        Err(Errno::EAGAIN)
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        if Self::is_render_allowed_ioctl(cmd) {
            self.card.ioctl(cmd, arg)
        } else if Self::is_privileged_drm_ioctl(cmd) {
            Err(Errno::EACCES)
        } else {
            Err(Errno::ENOTTY)
        }
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        PollEvents::EMPTY
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.card.mmap_frame(page_offset)
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::chr(0o666).bits(),
            st_nlink: 1,
            st_rdev: makedev(DRM_MAJOR, DRM_RENDER_MINOR_BASE + self.render_idx),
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

/// `CharDevice` wrapper for `/dev/dri/renderD128` exposing `rdev = makedev(226, 128)`.
pub struct DrmRenderCharDevice {
    dev_name: String,
    minor: u32,
    render: Arc<DrmRenderDevice>,
}

impl DrmRenderCharDevice {
    pub fn new(render_idx: u32, render: Arc<DrmRenderDevice>) -> Self {
        let minor = DRM_RENDER_MINOR_BASE + render_idx;
        Self {
            dev_name: format!("dri/renderD{}", minor),
            minor,
            render,
        }
    }

    pub fn from_card(card: Arc<DrmDevice>) -> Self {
        Self::new(0, Arc::new(DrmRenderDevice::from_card(card)))
    }

    pub fn default_render() -> Self {
        Self::new(0, open_drm_render_device())
    }
}

impl CharDevice for DrmRenderCharDevice {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.render.read(buf)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.render.write(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.render.ioctl(cmd, arg)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        self.render.poll(events)
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.render.mmap_frame(page_offset)
    }

    fn dev_rdev(&self) -> u64 {
        makedev(DRM_MAJOR, self.minor)
    }

    fn name(&self) -> &str {
        &self.dev_name
    }
}

fn open_drm_render_device() -> Arc<DrmRenderDevice> {
    let card: Arc<dyn FileOps> = match crate::open_drm_card(0) {
        Ok(c) => c,
        Err(_) => {
            let sw = SoftwareDisplayBackend::new_default()
                .expect("software display fallback allocation");
            Arc::new(DrmDevice::new(0, Arc::new(sw)))
        }
    };
    Arc::new(DrmRenderDevice::new(0, card))
}

/// Open `/dev/dri/renderD128` (`226:128`) as a `FileOps` object sharing `card0`'s
/// buffer/PRIME pool while rejecting privileged KMS modeset ioctls with `EACCES`.
pub fn open_drm_render() -> Arc<dyn FileOps> {
    open_drm_render_device()
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests for Full DRM/KMS & Render Node Compatibility
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use crate::drm::DRM_EVENT_FLIP_COMPLETE;
    use super::*;
    use crate::drm::{
        DrmGetCap, DrmModeCardRes, DrmModeCreateDumb, DrmModeCrtc, DrmModeCrtcPageFlip,
        DrmModeDestroyDumb, DrmModeFbCmd2, DrmModeFbDirtyCmd, DrmModeGetConnector,
        DrmModeGetEncoder, DrmModeMapDumb, DrmPrimeHandle, DrmVersion, DRM_CAP_ADDFB2_MODIFIERS,
        DRM_CAP_CRTC_IN_VBLANK_EVENT, DRM_CAP_DUMB_BUFFER, DRM_CAP_PRIME, DRM_ENCODER_ID,
        DRM_PRIME_CAP_EXPORT, DRM_PRIME_CAP_IMPORT,
    };

    fn make_test_drm() -> (Arc<SoftwareDisplayBackend>, Arc<DrmDevice>) {
        let sw = Arc::new(SoftwareDisplayBackend::new(640, 480).expect("sw backend"));
        let dev = Arc::new(DrmDevice::new(0, sw.clone()));
        (sw, dev)
    }

    #[test]
    fn test_distinct_kms_ids_and_32byte_getplane_uapi() {
        assert_eq!(size_of::<DrmModeGetPlane>(), 32);
        assert_eq!(DRM_CONNECTOR_ID, 1);
        assert_eq!(DRM_ENCODER_ID, 2);
        assert_eq!(DRM_CRTC_ID, 3);
        assert_eq!(DRM_PLANE_ID, 4);

        let (_sw, drm) = make_test_drm();

        // Set UNIVERSAL_PLANES & ATOMIC client caps.
        for cap_id in [
            DRM_CLIENT_CAP_STEREO_3D,
            DRM_CLIENT_CAP_UNIVERSAL_PLANES,
            DRM_CLIENT_CAP_ATOMIC,
            DRM_CLIENT_CAP_ASPECT_RATIO,
            DRM_CLIENT_CAP_WRITEBACK_CONNECTORS,
        ] {
            let cap = DrmSetClientCap {
                capability: cap_id,
                value: 1,
            };
            drm.ioctl(DRM_IOCTL_SET_CLIENT_CAP, &cap as *const _ as usize)
                .expect("SET_CLIENT_CAP");
        }
        // Invalid cap/value rejected with EINVAL.
        let bad_cap = DrmSetClientCap {
            capability: 99,
            value: 1,
        };
        assert_eq!(
            drm.ioctl(DRM_IOCTL_SET_CLIENT_CAP, &bad_cap as *const _ as usize),
            Err(Errno::EINVAL)
        );

        // GETRESOURCES returns distinct 1/2/3.
        let mut crtcs = [0u32; 2];
        let mut conns = [0u32; 2];
        let mut encs = [0u32; 2];
        let mut res = DrmModeCardRes {
            crtc_id_ptr: crtcs.as_mut_ptr() as u64,
            connector_id_ptr: conns.as_mut_ptr() as u64,
            encoder_id_ptr: encs.as_mut_ptr() as u64,
            count_crtcs: 2,
            count_connectors: 2,
            count_encoders: 2,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_GETRESOURCES, &mut res as *mut _ as usize)
            .expect("GETRESOURCES");
        assert_eq!((conns[0], encs[0], crtcs[0]), (1, 2, 3));

        // GETPLANERESOURCES returns [4].
        let mut planes = [0u32; 4];
        let mut pres = DrmModeGetPlaneRes {
            plane_id_ptr: planes.as_mut_ptr() as u64,
            count_planes: 4,
            _pad: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_GETPLANERESOURCES,
            &mut pres as *mut _ as usize,
        )
        .expect("GETPLANERESOURCES");
        assert_eq!(pres.count_planes, 1);
        assert_eq!(planes[0], 4);

        // GETPLANE returns exact 32B UAPI struct with XR24, AR24, XB24, AB24.
        let mut formats = [0u32; 8];
        let mut plane = DrmModeGetPlane {
            plane_id: DRM_PLANE_ID,
            count_format_types: 8,
            format_type_ptr: formats.as_mut_ptr() as u64,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_GETPLANE, &mut plane as *mut _ as usize)
            .expect("GETPLANE");
        assert_eq!(plane.plane_id, 4);
        assert_eq!(plane.possible_crtcs, 1);
        assert_eq!(plane.gamma_size, 0);
        assert_eq!(plane.count_format_types, 4);
        assert_eq!(formats[0], 0x3432_5258); // XR24
        assert_eq!(formats[1], 0x3432_5241); // AR24
        assert_eq!(formats[2], 0x3432_4258); // XB24
        assert_eq!(formats[3], 0x3432_4241); // AB24

        // Non-existent plane ID fails cleanly.
        let mut bad_plane = DrmModeGetPlane {
            plane_id: 1, // connector ID, not a plane!
            ..Default::default()
        };
        assert_eq!(
            drm.ioctl(DRM_IOCTL_MODE_GETPLANE, &mut bad_plane as *mut _ as usize),
            Err(Errno::ENOENT)
        );
    }

    #[test]
    fn test_edid_checksum_properties_blobs_and_in_formats() {
        let (_sw, drm) = make_test_drm();

        // 1. Query Connector 1 properties via DRM_MODE_OBJECT_ANY (zero ID collision!).
        let mut c_props = [0u32; 8];
        let mut c_vals = [0u64; 8];
        let mut obj = DrmModeObjGetProperties {
            props_ptr: c_props.as_mut_ptr() as u64,
            prop_values_ptr: c_vals.as_mut_ptr() as u64,
            count_props: 8,
            obj_id: DRM_CONNECTOR_ID,
            obj_type: DRM_MODE_OBJECT_ANY,
            _pad: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_OBJ_GETPROPERTIES,
            &mut obj as *mut _ as usize,
        )
        .expect("connector OBJ_GETPROPERTIES");
        assert_eq!(obj.count_props, 3);
        assert_eq!(c_props[0], PROP_CONN_EDID);
        assert_eq!(c_vals[0], BLOB_EDID_ID as u64);

        // Fetch EDID blob and verify 128-byte EDID 1.3 header + checksum == 0.
        let mut edid = [0u8; 128];
        let mut blob = DrmModeGetBlob {
            blob_id: c_vals[0] as u32,
            length: edid.len() as u32,
            data: edid.as_mut_ptr() as u64,
        };
        drm.ioctl(DRM_IOCTL_MODE_GETPROPBLOB, &mut blob as *mut _ as usize)
            .expect("GETPROPBLOB EDID");
        assert_eq!(blob.length, 128);
        assert_eq!(&edid[0..8], &[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
        assert_eq!(edid[18], 1);
        assert_eq!(edid[19], 3);
        assert_eq!(edid.iter().copied().fold(0u8, u8::wrapping_add), 0);

        // Also check GETCONNECTOR populates connector props.
        let mut cp = [0u32; 4];
        let mut cv = [0u64; 4];
        let mut encs = [0u32; 2];
        let mut modes = [DrmModeModeInfo::default(); 2];
        let mut conn = DrmModeGetConnector {
            encoders_ptr: encs.as_mut_ptr() as u64,
            modes_ptr: modes.as_mut_ptr() as u64,
            props_ptr: cp.as_mut_ptr() as u64,
            prop_values_ptr: cv.as_mut_ptr() as u64,
            count_modes: 2,
            count_props: 4,
            count_encoders: 2,
            connector_id: DRM_CONNECTOR_ID,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_GETCONNECTOR, &mut conn as *mut _ as usize)
            .expect("GETCONNECTOR");
        assert_eq!(conn.count_props, 3);
        assert_eq!(cp[0], PROP_CONN_EDID);
        assert_eq!(cv[0], BLOB_EDID_ID as u64);

        // 2. Query Plane 4 properties via DRM_MODE_OBJECT_ANY -> must get Plane (NOT Connector!).
        let mut p_props = [0u32; 16];
        let mut p_vals = [0u64; 16];
        let mut pobj = DrmModeObjGetProperties {
            props_ptr: p_props.as_mut_ptr() as u64,
            prop_values_ptr: p_vals.as_mut_ptr() as u64,
            count_props: 16,
            obj_id: DRM_PLANE_ID,
            obj_type: DRM_MODE_OBJECT_ANY,
            _pad: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_OBJ_GETPROPERTIES,
            &mut pobj as *mut _ as usize,
        )
        .expect("plane OBJ_GETPROPERTIES");
        assert_eq!(pobj.count_props, 14);
        assert_eq!(p_props[0], PROP_PLANE_TYPE);
        assert_eq!(p_vals[0], DRM_PLANE_TYPE_PRIMARY);
        assert_eq!(p_props[12], PROP_PLANE_IN_FENCE_FD);
        assert_eq!(p_vals[12], (-1i64) as u64);
        assert_eq!(p_props[13], PROP_PLANE_FB_DAMAGE_CLIPS);
        assert_eq!(p_vals[13], 0);

        // Verify `type` property metadata is ENUM | IMMUTABLE with Primary=1.
        let mut enums = [DrmModePropertyEnum::default(); 4];
        let mut gp = DrmModeGetProperty {
            enum_blob_ptr: enums.as_mut_ptr() as u64,
            prop_id: PROP_PLANE_TYPE,
            count_enum_blobs: 4,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_GETPROPERTY, &mut gp as *mut _ as usize)
            .expect("GETPROPERTY type");
        assert_eq!(&gp.name[..4], b"type");
        assert_ne!(gp.flags & DRM_MODE_PROP_ENUM, 0);
        assert_ne!(gp.flags & DRM_MODE_PROP_IMMUTABLE, 0);
        assert_eq!(gp.count_enum_blobs, 3);
        assert_eq!(enums[1].value, DRM_PLANE_TYPE_PRIMARY);
        assert_eq!(&enums[1].name[..7], b"Primary");

        // Verify `IN_FORMATS` blob layout (XR24/AR24/XB24/AB24 + linear modifier 0).
        let in_fmt_blob_id = p_vals[11] as u32;
        assert_eq!(in_fmt_blob_id, BLOB_IN_FORMATS_ID);
        let mut in_fmt_raw = [0u8; 80];
        let mut in_fmt_req = DrmModeGetBlob {
            blob_id: in_fmt_blob_id,
            length: in_fmt_raw.len() as u32,
            data: in_fmt_raw.as_mut_ptr() as u64,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_GETPROPBLOB,
            &mut in_fmt_req as *mut _ as usize,
        )
        .expect("GETPROPBLOB IN_FORMATS");
        assert_eq!(in_fmt_req.length, 64);
        let hdr = unsafe {
            core::ptr::read_unaligned(in_fmt_raw.as_ptr() as *const DrmFormatModifierBlob)
        };
        assert_eq!(hdr.version, FORMAT_BLOB_CURRENT);
        assert_eq!(hdr.count_formats, 4);
        assert_eq!(hdr.count_modifiers, 1);
        let mod0 = unsafe {
            core::ptr::read_unaligned(
                in_fmt_raw.as_ptr().add(hdr.modifiers_offset as usize) as *const DrmFormatModifier
            )
        };
        assert_eq!(mod0.formats, 0b1111);
        assert_eq!(mod0.modifier, DRM_FORMAT_MOD_LINEAR);

        // 3. CRTC 3 MODE_ID blob is exact 68-byte DrmModeModeInfo + OUT_FENCE_PTR + CREATE/DESTROYPROPBLOB.
        let mut crtc_props = [0u32; 4];
        let mut crtc_vals = [0u64; 4];
        let mut cobj = DrmModeObjGetProperties {
            props_ptr: crtc_props.as_mut_ptr() as u64,
            prop_values_ptr: crtc_vals.as_mut_ptr() as u64,
            count_props: 4,
            obj_id: DRM_CRTC_ID,
            obj_type: DRM_MODE_OBJECT_ANY,
            _pad: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_OBJ_GETPROPERTIES,
            &mut cobj as *mut _ as usize,
        )
        .expect("crtc OBJ_GETPROPERTIES");
        assert_eq!(cobj.count_props, 3);
        assert_eq!(crtc_props[0], PROP_CRTC_ACTIVE);
        assert_eq!(crtc_vals[0], 1);
        assert_eq!(crtc_props[1], PROP_CRTC_MODE_ID);
        assert_eq!(crtc_props[2], PROP_CRTC_OUT_FENCE_PTR);
        assert_eq!(crtc_vals[2], 0);

        let mut mode_raw = [0u8; 68];
        let mut mblob = DrmModeGetBlob {
            blob_id: crtc_vals[1] as u32,
            length: 68,
            data: mode_raw.as_mut_ptr() as u64,
        };
        drm.ioctl(DRM_IOCTL_MODE_GETPROPBLOB, &mut mblob as *mut _ as usize)
            .expect("GETPROPBLOB MODE_ID");
        assert_eq!(mblob.length, 68);
        let mode_info =
            unsafe { core::ptr::read_unaligned(mode_raw.as_ptr() as *const DrmModeModeInfo) };
        assert_eq!((mode_info.hdisplay, mode_info.vdisplay), (640, 480));

        // Create and destroy custom mode blob.
        let custom_mode = DrmModeModeInfo::standard_60hz(800, 600);
        let mut create = DrmModeCreateBlob {
            data: &custom_mode as *const _ as u64,
            length: size_of::<DrmModeModeInfo>() as u32,
            blob_id: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_CREATEPROPBLOB,
            &mut create as *mut _ as usize,
        )
        .expect("CREATEPROPBLOB");
        assert!(create.blob_id >= 60);

        let destroy = DrmModeDestroyBlob {
            blob_id: create.blob_id,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_DESTROYPROPBLOB,
            &destroy as *const _ as usize,
        )
        .expect("DESTROYPROPBLOB");
        let mut gone = DrmModeGetBlob {
            blob_id: create.blob_id,
            length: 0,
            data: 0,
        };
        assert_eq!(
            drm.ioctl(DRM_IOCTL_MODE_GETPROPBLOB, &mut gone as *mut _ as usize),
            Err(Errno::ENOENT)
        );
    }

    #[test]
    fn test_atomic_commit_test_only_magic_cursor_and_scanout_checksum() {
        let (sw, drm) = make_test_drm();

        // Magic + Master + Cursor + Cursor2.
        let mut auth = DrmAuth::default();
        drm.ioctl(DRM_IOCTL_GET_MAGIC, &mut auth as *mut _ as usize)
            .expect("GET_MAGIC");
        assert_ne!(auth.magic, 0);
        drm.ioctl(DRM_IOCTL_AUTH_MAGIC, &auth as *const _ as usize)
            .expect("AUTH_MAGIC");
        drm.ioctl(DRM_IOCTL_DROP_MASTER, 0).expect("DROP_MASTER");
        drm.ioctl(DRM_IOCTL_SET_MASTER, 0).expect("SET_MASTER");

        let cur = DrmModeCursor {
            flags: DRM_MODE_CURSOR_BO | DRM_MODE_CURSOR_MOVE,
            crtc_id: DRM_CRTC_ID,
            x: 100,
            y: 200,
            width: 64,
            height: 64,
            handle: 0,
        };
        drm.ioctl(DRM_IOCTL_MODE_CURSOR, &cur as *const _ as usize)
            .expect("CURSOR");
        let cur2 = DrmModeCursor2 {
            flags: DRM_MODE_CURSOR_BO | DRM_MODE_CURSOR_MOVE,
            crtc_id: DRM_CRTC_ID,
            x: 120,
            y: 220,
            width: 64,
            height: 64,
            handle: 0,
            hot_x: 4,
            hot_y: 4,
        };
        drm.ioctl(DRM_IOCTL_MODE_CURSOR2, &cur2 as *const _ as usize)
            .expect("CURSOR2");

        // Create dumb buffer, paint non-zero pixels, add FB2.
        let mut dumb = DrmModeCreateDumb {
            width: 64,
            height: 64,
            bpp: 32,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("CREATE_DUMB");
        let buf = drm.get_dumb_buffer(dumb.handle).unwrap();
        let px_pattern = [0xFFu8, 0x80, 0x40, 0xFF];
        for i in 0..128usize {
            buf.write_bytes(i * 4, &px_pattern);
        }

        let mut fb = DrmModeFbCmd2 {
            width: 64,
            height: 64,
            pixel_format: DRM_FORMAT_XRGB8888,
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb as *mut _ as usize)
            .expect("ADDFB2");

        // ATOMIC TEST_ONLY validates without mutating state or flushing.
        let objs = [DRM_CRTC_ID, DRM_PLANE_ID];
        let count_props = [2u32, 2u32];
        let props = [
            PROP_CRTC_ACTIVE,
            PROP_CRTC_MODE_ID,
            PROP_PLANE_FB_ID,
            PROP_PLANE_CRTC_ID,
        ];
        let vals = [
            1u64,
            BLOB_DEFAULT_MODE_ID as u64,
            fb.fb_id as u64,
            DRM_CRTC_ID as u64,
        ];
        let atomic_test = DrmModeAtomic {
            flags: DRM_MODE_ATOMIC_TEST_ONLY | DRM_MODE_ATOMIC_ALLOW_MODESET,
            count_objs: 2,
            objs_ptr: objs.as_ptr() as u64,
            count_props_ptr: count_props.as_ptr() as u64,
            props_ptr: props.as_ptr() as u64,
            prop_values_ptr: vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0,
        };
        drm.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic_test as *const _ as usize)
            .expect("ATOMIC TEST_ONLY");
        assert_eq!(sw.flush_count(), 0);
        assert_eq!(drm.scanout_stats().scanout_count, 0);

        // Real ATOMIC commit with PAGE_FLIP_EVENT flushes scanout, records pixel checksum, and queues vblank event!
        let atomic_commit = DrmModeAtomic {
            flags: DRM_MODE_ATOMIC_ALLOW_MODESET | DRM_MODE_PAGE_FLIP_EVENT,
            user_data: 0xABCD_1234_5678_90EF,
            ..atomic_test
        };
        drm.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic_commit as *const _ as usize)
            .expect("ATOMIC commit");
        assert_eq!(sw.flush_count(), 1);
        let stats = drm.scanout_stats();
        assert_eq!(stats.scanout_count, 1);
        assert_eq!(stats.last_fb_id, fb.fb_id);
        assert_eq!(stats.last_non_zero_pixels, 128);
        assert_ne!(stats.last_pixel_checksum, 0);
        assert!(drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

        // 2nd immediate ATOMIC with PAGE_FLIP_EVENT while previous unread -> EBUSY!
        assert_eq!(
            drm.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic_commit as *const _ as usize),
            Err(Errno::EBUSY)
        );

        let mut ev_raw = [0u8; 32];
        assert_eq!(drm.read(&mut ev_raw), Ok(32));
        let ev = unsafe { core::ptr::read_unaligned(ev_raw.as_ptr() as *const DrmEventVblank) };
        assert_eq!(ev.kind, DRM_EVENT_FLIP_COMPLETE);
        assert_eq!(ev.length, 32);
        assert_eq!(ev.user_data, 0xABCD_1234_5678_90EF);
        assert_eq!(ev.crtc_id, DRM_CRTC_ID);
        assert_eq!(ev.sequence, 1);
        assert!(!drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
    }

    #[test]
    fn test_page_flip_fifo_ebusy_read_and_next_flip() {
        let (_sw, drm) = make_test_drm();

        let mut dumb = DrmModeCreateDumb {
            width: 32,
            height: 32,
            bpp: 32,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("CREATE_DUMB");
        let mut fb = DrmModeFbCmd2 {
            width: 32,
            height: 32,
            pixel_format: DRM_FORMAT_XRGB8888,
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb as *mut _ as usize)
            .expect("ADDFB2");

        // 1st flip succeeds and sets pending flag.
        let flip1 = DrmModeCrtcPageFlip {
            crtc_id: DRM_CRTC_ID,
            fb_id: fb.fb_id,
            flags: DRM_MODE_PAGE_FLIP_EVENT,
            reserved: 0,
            user_data: 0x1111,
        };
        drm.ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip1 as *const _ as usize)
            .expect("PAGE_FLIP #1");
        assert!(drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

        // 2nd immediate flip while unread MUST return EBUSY!
        let flip2 = DrmModeCrtcPageFlip {
            user_data: 0x2222,
            ..flip1
        };
        assert_eq!(
            drm.ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip2 as *const _ as usize),
            Err(Errno::EBUSY)
        );

        // Read dequeues exact 32-byte drm_event_vblank and clears pending flag.
        let mut raw = [0u8; 32];
        assert_eq!(drm.read(&mut raw), Ok(32));
        let ev1 = unsafe { core::ptr::read_unaligned(raw.as_ptr() as *const DrmEventVblank) };
        assert_eq!(ev1.kind, DRM_EVENT_FLIP_COMPLETE);
        assert_eq!(ev1.length, 32);
        assert_eq!(ev1.user_data, 0x1111);
        assert_eq!(ev1.sequence, 1);
        assert_eq!(ev1.crtc_id, DRM_CRTC_ID);
        assert!(!drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

        // Next flip now succeeds with monotonically incremented sequence!
        drm.ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip2 as *const _ as usize)
            .expect("PAGE_FLIP #2");
        assert!(drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
        assert_eq!(drm.read(&mut raw), Ok(32));
        let ev2 = unsafe { core::ptr::read_unaligned(raw.as_ptr() as *const DrmEventVblank) };
        assert_eq!(ev2.user_data, 0x2222);
        assert_eq!(ev2.sequence, 2);

        // DIRTYFB updates flush_count & stats cleanly.
        let dirty = DrmModeFbDirtyCmd {
            fb_id: fb.fb_id,
            ..Default::default()
        };
        let prev_flushes = drm.scanout_stats().flush_count;
        drm.ioctl(DRM_IOCTL_MODE_DIRTYFB, &dirty as *const _ as usize)
            .expect("DIRTYFB");
        assert_eq!(drm.scanout_stats().flush_count, prev_flushes + 1);
    }

    #[test]
    fn test_render_d128_and_char_device_rdevs() {
        let (_sw, card) = make_test_drm();
        let card_chr = DrmCardCharDevice::new(0, card.clone());
        assert_eq!(card_chr.name(), "dri/card0");
        assert_eq!(card_chr.dev_rdev(), makedev(226, 0));

        let render_chr = DrmRenderCharDevice::from_card(card.clone());
        assert_eq!(render_chr.name(), "dri/renderD128");
        assert_eq!(render_chr.dev_rdev(), makedev(226, 128));

        let render = DrmRenderDevice::from_card(card.clone());
        let st = render.stat().expect("render stat");
        assert_eq!(st.st_rdev, makedev(226, 128));

        // Allowed render ioctls: VERSION, GET_CAP, CREATE_DUMB, MAP_DUMB, mmap_frame, PRIME, DESTROY_DUMB.
        let mut ver = DrmVersion::default();
        render
            .ioctl(DRM_IOCTL_VERSION, &mut ver as *mut _ as usize)
            .expect("render VERSION");
        assert_eq!(ver.version_major, 1);

        for (cap_id, expected) in [
            (DRM_CAP_DUMB_BUFFER, 1),
            (DRM_CAP_PRIME, DRM_PRIME_CAP_IMPORT | DRM_PRIME_CAP_EXPORT),
            (DRM_CAP_ADDFB2_MODIFIERS, 1),
            (DRM_CAP_CRTC_IN_VBLANK_EVENT, 1),
        ] {
            let mut cap = DrmGetCap {
                capability: cap_id,
                value: 0,
            };
            render
                .ioctl(DRM_IOCTL_GET_CAP, &mut cap as *mut _ as usize)
                .expect("render GET_CAP");
            assert_eq!(cap.value, expected);
        }

        let mut dumb = DrmModeCreateDumb {
            width: 32,
            height: 32,
            bpp: 32,
            ..Default::default()
        };
        render
            .ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("render CREATE_DUMB");
        let mut map = DrmModeMapDumb {
            handle: dumb.handle,
            ..Default::default()
        };
        render
            .ioctl(DRM_IOCTL_MODE_MAP_DUMB, &mut map as *mut _ as usize)
            .expect("render MAP_DUMB");
        let frame = render
            .mmap_frame(map.offset / PAGE_SIZE as u64)
            .expect("render mmap_frame");
        unsafe {
            core::ptr::write_volatile(frame.pa().as_u64() as *mut u32, 0x1234_5678);
        }

        // PRIME export on renderD128 -> import on card0 shares exact backing buffer!
        let mut exp = DrmPrimeHandle {
            handle: dumb.handle,
            flags: 0,
            fd: -1,
        };
        render
            .ioctl(DRM_IOCTL_PRIME_HANDLE_TO_FD, &mut exp as *mut _ as usize)
            .expect("render PRIME_HANDLE_TO_FD");
        let mut imp = DrmPrimeHandle {
            handle: 0,
            flags: 0,
            fd: exp.fd,
        };
        card.ioctl(DRM_IOCTL_PRIME_FD_TO_HANDLE, &mut imp as *mut _ as usize)
            .expect("card PRIME_FD_TO_HANDLE");
        assert_eq!(imp.handle, dumb.handle);

        let destroy = DrmModeDestroyDumb {
            handle: dumb.handle,
        };
        render
            .ioctl(DRM_IOCTL_MODE_DESTROY_DUMB, &destroy as *const _ as usize)
            .expect("render DESTROY_DUMB");

        // Privileged KMS modeset / master ioctls MUST fail with EACCES on renderD128!
        let mut res = DrmModeCardRes::default();
        assert_eq!(
            render.ioctl(DRM_IOCTL_MODE_GETRESOURCES, &mut res as *mut _ as usize),
            Err(Errno::EACCES)
        );
        let crtc = DrmModeCrtc {
            crtc_id: DRM_CRTC_ID,
            ..Default::default()
        };
        assert_eq!(
            render.ioctl(DRM_IOCTL_MODE_SETCRTC, &crtc as *const _ as usize),
            Err(Errno::EACCES)
        );
        let flip = DrmModeCrtcPageFlip {
            crtc_id: DRM_CRTC_ID,
            ..Default::default()
        };
        assert_eq!(
            render.ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip as *const _ as usize),
            Err(Errno::EACCES)
        );
        let atomic = DrmModeAtomic::default();
        assert_eq!(
            render.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic as *const _ as usize),
            Err(Errno::EACCES)
        );
        assert_eq!(render.ioctl(DRM_IOCTL_SET_MASTER, 0), Err(Errno::EACCES));
        assert_eq!(render.ioctl(DRM_IOCTL_DROP_MASTER, 0), Err(Errno::EACCES));
        let mut enc = DrmModeGetEncoder::default();
        assert_eq!(
            render.ioctl(DRM_IOCTL_MODE_GETENCODER, &mut enc as *mut _ as usize),
            Err(Errno::EACCES)
        );

        // Global helper `open_drm_render()` returns valid renderD128 FileOps with 226:128.
        let global_render = open_drm_render();
        assert_eq!(global_render.stat().unwrap().st_rdev, makedev(226, 128));
    }

    #[test]
    fn test_dmabuf_prime_lseek_offset_rw_sync_and_set_name() {
        use crate::drm::{
            DmaBufSync, DrmPrimeFile, DMA_BUF_IOCTL_SYNC, DMA_BUF_SET_NAME, DMA_BUF_SET_NAME_A,
            DMA_BUF_SET_NAME_LEGACY, DMA_BUF_SYNC_END, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_RW,
            DMA_BUF_SYNC_START, DMA_BUF_SYNC_WRITE,
        };
        use r20_core::vfs_iface::SeekFrom;

        let (_sw, drm) = make_test_drm();
        let mut dumb = DrmModeCreateDumb {
            width: 64,
            height: 32,
            bpp: 32,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("CREATE_DUMB");

        let prime_ops = drm
            .export_prime_file(dumb.handle, OpenFlags::O_RDWR)
            .expect("export_prime_file");

        // lseek(SEEK_END, 0) returns exact dma-buf byte size (required by wlroots/Mesa/Pixman).
        assert_eq!(prime_ops.seek(SeekFrom::End(0)), Ok(dumb.size));
        assert_eq!(prime_ops.seek(SeekFrom::End(-4)), Ok(dumb.size - 4));
        assert_eq!(prime_ops.seek(SeekFrom::Start(0)), Ok(0));
        assert_eq!(prime_ops.seek(SeekFrom::Current(-1)), Err(Errno::EINVAL));

        // Offset-aware write + seek + read.
        assert_eq!(prime_ops.write(&0x1122_3344u32.to_le_bytes()), Ok(4));
        assert_eq!(prime_ops.write(&0x5566_7788u32.to_le_bytes()), Ok(4));
        assert_eq!(prime_ops.seek(SeekFrom::Current(0)), Ok(8));
        assert_eq!(prime_ops.seek(SeekFrom::Start(4)), Ok(4));
        let mut out = [0u8; 4];
        assert_eq!(prime_ops.read(&mut out), Ok(4));
        assert_eq!(u32::from_le_bytes(out), 0x5566_7788);
        assert_eq!(prime_ops.seek(SeekFrom::Current(0)), Ok(8));

        // DMA_BUF_IOCTL_SYNC validates flags and succeeds on valid START/END + READ/WRITE/RW.
        for flags in [
            DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ,
            DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ,
            DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE,
            DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW,
        ] {
            let sync = DmaBufSync { flags };
            assert_eq!(
                prime_ops.ioctl(DMA_BUF_IOCTL_SYNC, &sync as *const _ as usize),
                Ok(0)
            );
        }
        // Invalid flags (missing READ/WRITE or unknown high bits) rejected with EINVAL.
        let bad0 = DmaBufSync { flags: 0 };
        assert_eq!(
            prime_ops.ioctl(DMA_BUF_IOCTL_SYNC, &bad0 as *const _ as usize),
            Err(Errno::EINVAL)
        );
        let bad_hi = DmaBufSync { flags: 0xFF };
        assert_eq!(
            prime_ops.ioctl(DMA_BUF_IOCTL_SYNC, &bad_hi as *const _ as usize),
            Err(Errno::EINVAL)
        );

        // DMA_BUF_SET_NAME (B, A, and legacy 0x4008_6202).
        let name1 = b"wlroots-shm\0";
        assert_eq!(
            prime_ops.ioctl(DMA_BUF_SET_NAME, name1.as_ptr() as usize),
            Ok(0)
        );
        let prime_concrete = prime_ops
            .as_any()
            .downcast_ref::<DrmPrimeFile>()
            .expect("downcast DrmPrimeFile");
        assert_eq!(prime_concrete.dma_buf_name().as_deref(), Some("wlroots-shm"));

        let name2 = b"mesa-bo\0";
        assert_eq!(
            prime_ops.ioctl(DMA_BUF_SET_NAME_A, name2.as_ptr() as usize),
            Ok(0)
        );
        assert_eq!(prime_concrete.dma_buf_name().as_deref(), Some("mesa-bo"));

        let name3 = b"pixman-fb\0";
        assert_eq!(
            prime_ops.ioctl(DMA_BUF_SET_NAME_LEGACY, name3.as_ptr() as usize),
            Ok(0)
        );
        assert_eq!(prime_concrete.dma_buf_name().as_deref(), Some("pixman-fb"));
    }

    #[test]
    fn test_wait_vblank_relative_absolute_nextonmiss_and_event() {
        let (_sw, drm) = make_test_drm();

        // 1. RELATIVE seq=0 queries current sequence without advancing.
        let mut q0 = DrmWaitVblankRequest {
            kind: DRM_VBLANK_RELATIVE,
            sequence: 0,
            signal: 0,
            _reserved: 0,
        };
        drm.ioctl(DRM_IOCTL_WAIT_VBLANK, &mut q0 as *mut _ as usize)
            .expect("WAIT_VBLANK RELATIVE 0");
        let r0 = unsafe { core::ptr::read(&q0 as *const _ as *const DrmWaitVblankReply) };
        assert_eq!(r0.sequence, 0);

        // 2. RELATIVE seq=1 + EVENT advances seq to 1 and queues 32B DRM_EVENT_VBLANK.
        let mut q1 = DrmWaitVblankRequest {
            kind: DRM_VBLANK_RELATIVE | DRM_VBLANK_EVENT,
            sequence: 1,
            signal: 0xDEAD_C0DE_0001,
            _reserved: 0,
        };
        drm.ioctl(DRM_IOCTL_WAIT_VBLANK, &mut q1 as *mut _ as usize)
            .expect("WAIT_VBLANK RELATIVE 1 | EVENT");
        let r1 = unsafe { core::ptr::read(&q1 as *const _ as *const DrmWaitVblankReply) };
        assert_eq!(r1.sequence, 1);
        assert!(drm.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));

        let mut ev_raw = [0u8; 32];
        assert_eq!(drm.read(&mut ev_raw), Ok(32));
        let ev = unsafe { core::ptr::read_unaligned(ev_raw.as_ptr() as *const DrmEventVblank) };
        assert_eq!(ev.kind, DRM_EVENT_VBLANK);
        assert_eq!(ev.length, 32);
        assert_eq!(ev.user_data, 0xDEAD_C0DE_0001);
        assert_eq!(ev.sequence, 1);
        assert_eq!(ev.crtc_id, DRM_CRTC_ID);

        // 3. ABSOLUTE seq=5 advances to 5; past ABSOLUTE seq=2 with NEXTONMISS advances to 6.
        let mut q2 = DrmWaitVblankRequest {
            kind: DRM_VBLANK_ABSOLUTE,
            sequence: 5,
            signal: 0,
            _reserved: 0,
        };
        drm.ioctl(DRM_IOCTL_WAIT_VBLANK, &mut q2 as *mut _ as usize)
            .expect("WAIT_VBLANK ABSOLUTE 5");
        let r2 = unsafe { core::ptr::read(&q2 as *const _ as *const DrmWaitVblankReply) };
        assert_eq!(r2.sequence, 5);

        let mut q3 = DrmWaitVblankRequest {
            kind: DRM_VBLANK_ABSOLUTE | DRM_VBLANK_NEXTONMISS | DRM_VBLANK_EVENT,
            sequence: 2,
            signal: 0xDEAD_C0DE_0006,
            _reserved: 0,
        };
        drm.ioctl(DRM_IOCTL_WAIT_VBLANK, &mut q3 as *mut _ as usize)
            .expect("WAIT_VBLANK NEXTONMISS");
        let r3 = unsafe { core::ptr::read(&q3 as *const _ as *const DrmWaitVblankReply) };
        assert_eq!(r3.sequence, 6);
        assert_eq!(drm.read(&mut ev_raw), Ok(32));
        let ev3 = unsafe { core::ptr::read_unaligned(ev_raw.as_ptr() as *const DrmEventVblank) };
        assert_eq!(ev3.sequence, 6);
        assert_eq!(ev3.user_data, 0xDEAD_C0DE_0006);

        // 4. Secondary CRTC rejected with EINVAL; renderD128 rejects WAIT_VBLANK with EACCES.
        let mut bad_crtc = DrmWaitVblankRequest {
            kind: DRM_VBLANK_RELATIVE | DRM_VBLANK_SECONDARY,
            sequence: 0,
            signal: 0,
            _reserved: 0,
        };
        assert_eq!(
            drm.ioctl(DRM_IOCTL_WAIT_VBLANK, &mut bad_crtc as *mut _ as usize),
            Err(Errno::EINVAL)
        );
        let render = DrmRenderDevice::from_card(drm.clone());
        assert_eq!(
            render.ioctl(DRM_IOCTL_WAIT_VBLANK, &mut q0 as *mut _ as usize),
            Err(Errno::EACCES)
        );
    }

    #[test]
    fn test_pixel_formats_xb24_ab24_ar24_virtio_mapping_and_atomic_fences_mode_id() {
        use crate::virtio::gpu::{
            VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
            VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM,
        };

        let (sw, drm) = make_test_drm();

        let mut dumb = DrmModeCreateDumb {
            width: 64,
            height: 64,
            bpp: 32,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("CREATE_DUMB");

        // ADDFB2 with XB24, AB24, AR24 creates exact VirtIO-GPU 2D format resources!
        for (fourcc, expected_vfmt) in [
            (DRM_FORMAT_XBGR8888, VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM),
            (DRM_FORMAT_ABGR8888, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM),
            (DRM_FORMAT_ARGB8888, VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM),
        ] {
            let mut fb = DrmModeFbCmd2 {
                width: 64,
                height: 64,
                pixel_format: fourcc,
                handles: [dumb.handle, 0, 0, 0],
                pitches: [dumb.pitch, 0, 0, 0],
                ..Default::default()
            };
            drm.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb as *mut _ as usize)
                .expect("ADDFB2 format");
            let sc = DrmModeCrtc {
                crtc_id: DRM_CRTC_ID,
                fb_id: fb.fb_id,
                ..Default::default()
            };
            drm.ioctl(DRM_IOCTL_MODE_SETCRTC, &sc as *const _ as usize)
                .expect("SETCRTC");
            let active_res = sw.active_scanout_resource();
            assert_eq!(sw.resource_format(active_res), Some(expected_vfmt));
            drm.ioctl(DRM_IOCTL_MODE_RMFB, &fb.fb_id as *const _ as usize)
                .expect("RMFB");
            // Dedicated format resource cleanly unreffed on RMFB!
            assert_eq!(sw.resource_format(active_res), None);
        }

        // Unsupported FourCC rejected cleanly with EINVAL.
        let mut bad_fb = DrmModeFbCmd2 {
            width: 64,
            height: 64,
            pixel_format: u32::from_le_bytes(*b"NV12"),
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        assert_eq!(
            drm.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut bad_fb as *mut _ as usize),
            Err(Errno::EINVAL)
        );

        // Create XB24 FB + custom 1280x720 MODE_ID blob + FB_DAMAGE_CLIPS blob + OUT_FENCE_PTR.
        let mut fb_xb24 = DrmModeFbCmd2 {
            width: 64,
            height: 64,
            pixel_format: DRM_FORMAT_XBGR8888,
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb_xb24 as *mut _ as usize)
            .expect("ADDFB2 XB24");

        let mode_720p = DrmModeModeInfo::standard_60hz(1280, 720);
        let mut mode_blob = DrmModeCreateBlob {
            data: &mode_720p as *const _ as u64,
            length: size_of::<DrmModeModeInfo>() as u32,
            blob_id: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_CREATEPROPBLOB,
            &mut mode_blob as *mut _ as usize,
        )
        .expect("create 720p mode blob");

        let damage = [DrmModeRect {
            x1: 0,
            y1: 0,
            x2: 32,
            y2: 32,
        }];
        let mut dmg_blob = DrmModeCreateBlob {
            data: damage.as_ptr() as u64,
            length: size_of::<DrmModeRect>() as u32,
            blob_id: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_CREATEPROPBLOB,
            &mut dmg_blob as *mut _ as usize,
        )
        .expect("create damage clips blob");

        let mut out_fence_fd: i32 = 42;
        let objs = [DRM_CRTC_ID, DRM_PLANE_ID];
        let cnts = [3u32, 4u32];
        let props = [
            PROP_CRTC_ACTIVE,
            PROP_CRTC_MODE_ID,
            PROP_CRTC_OUT_FENCE_PTR,
            PROP_PLANE_FB_ID,
            PROP_PLANE_CRTC_ID,
            PROP_PLANE_IN_FENCE_FD,
            PROP_PLANE_FB_DAMAGE_CLIPS,
        ];
        let vals = [
            1u64,
            mode_blob.blob_id as u64,
            &mut out_fence_fd as *mut i32 as u64,
            fb_xb24.fb_id as u64,
            DRM_CRTC_ID as u64,
            (-1i64) as u64,
            dmg_blob.blob_id as u64,
        ];
        let atomic = DrmModeAtomic {
            flags: DRM_MODE_ATOMIC_ALLOW_MODESET,
            count_objs: 2,
            objs_ptr: objs.as_ptr() as u64,
            count_props_ptr: cnts.as_ptr() as u64,
            props_ptr: props.as_ptr() as u64,
            prop_values_ptr: vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0,
        };
        drm.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic as *const _ as usize)
            .expect("ATOMIC with XB24 + MODE_ID + OUT_FENCE_PTR + IN_FENCE_FD + DAMAGE_CLIPS");

        // OUT_FENCE_PTR populated with `-1i32`.
        assert_eq!(out_fence_fd, -1);

        // GETCRTC reflects the new 1280x720 mode from MODE_ID blob!
        let mut crtc = DrmModeCrtc {
            crtc_id: DRM_CRTC_ID,
            ..Default::default()
        };
        drm.ioctl(DRM_IOCTL_MODE_GETCRTC, &mut crtc as *mut _ as usize)
            .expect("GETCRTC");
        assert_eq!(crtc.mode_valid, 1);
        assert_eq!((crtc.mode.hdisplay, crtc.mode.vdisplay), (1280, 720));

        // Invalid MODE_ID blob (wrong size) rejected cleanly with EINVAL.
        let bad_blob_data = [0u8; 16];
        let mut bad_blob = DrmModeCreateBlob {
            data: bad_blob_data.as_ptr() as u64,
            length: 16,
            blob_id: 0,
        };
        drm.ioctl(
            DRM_IOCTL_MODE_CREATEPROPBLOB,
            &mut bad_blob as *mut _ as usize,
        )
        .expect("create bad mode blob");
        let bad_objs = [DRM_CRTC_ID];
        let bad_cnts = [1u32];
        let bad_props = [PROP_CRTC_MODE_ID];
        let bad_vals = [bad_blob.blob_id as u64];
        let bad_atomic = DrmModeAtomic {
            flags: DRM_MODE_ATOMIC_ALLOW_MODESET,
            count_objs: 1,
            objs_ptr: bad_objs.as_ptr() as u64,
            count_props_ptr: bad_cnts.as_ptr() as u64,
            props_ptr: bad_props.as_ptr() as u64,
            prop_values_ptr: bad_vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0,
        };
        assert_eq!(
            drm.ioctl(DRM_IOCTL_MODE_ATOMIC, &bad_atomic as *const _ as usize),
            Err(Errno::EINVAL)
        );
    }

    #[test]
    fn test_per_open_drm_client_isolation() {
        let (_sw, card) = make_test_drm();
        let seatd = card.open_client(OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK);
        let labwc = card.open_client(OpenFlags::O_RDWR);

        // Client caps are isolated per open FD.
        let atomic_cap = DrmSetClientCap {
            capability: DRM_CLIENT_CAP_ATOMIC,
            value: 1,
        };
        labwc
            .ioctl(DRM_IOCTL_SET_CLIENT_CAP, &atomic_cap as *const _ as usize)
            .expect("labwc SET_CLIENT_CAP");
        assert!(labwc.client_caps().atomic);
        assert!(labwc.client_caps().universal_planes);
        assert!(!seatd.client_caps().atomic);
        assert!(!seatd.client_caps().universal_planes);

        // Shared dumb buffer + FB2 created by labwc.
        let mut dumb = DrmModeCreateDumb {
            width: 32,
            height: 32,
            bpp: 32,
            ..Default::default()
        };
        labwc
            .ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("CREATE_DUMB");
        let mut fb = DrmModeFbCmd2 {
            width: 32,
            height: 32,
            pixel_format: DRM_FORMAT_XRGB8888,
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        labwc
            .ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb as *mut _ as usize)
            .expect("ADDFB2");

        // labwc issues PAGE_FLIP -> only labwc receives POLLIN & event; seatd cannot steal it!
        let flip = DrmModeCrtcPageFlip {
            crtc_id: DRM_CRTC_ID,
            fb_id: fb.fb_id,
            flags: DRM_MODE_PAGE_FLIP_EVENT,
            reserved: 0,
            user_data: 0x7777_8888,
        };
        labwc
            .ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip as *const _ as usize)
            .expect("labwc PAGE_FLIP");
        assert!(labwc.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
        assert!(!seatd.poll(PollEvents::POLLIN).contains(PollEvents::POLLIN));
        let mut buf = [0u8; 32];
        assert_eq!(seatd.read(&mut buf), Err(Errno::EAGAIN));
        // labwc's 2nd immediate flip still returns EBUSY!
        assert_eq!(
            labwc.ioctl(DRM_IOCTL_MODE_PAGE_FLIP, &flip as *const _ as usize),
            Err(Errno::EBUSY)
        );
        // labwc reads its intact 32-byte flip event.
        assert_eq!(labwc.read(&mut buf), Ok(32));
        let ev = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const DrmEventVblank) };
        assert_eq!(ev.user_data, 0x7777_8888);
        assert_eq!(ev.kind, DRM_EVENT_FLIP_COMPLETE);

        // Dropping client handles cleanly removes their slots from card state.
        drop(seatd);
        drop(labwc);
        assert!(card.state.lock().clients.is_empty());
    }

    #[test]
    fn test_drm_mode_lease_lifecycle_empty_and_objects() {
        let (_sw, card) = make_test_drm();
        let master = card.open_client(OpenFlags::O_RDWR);

        // 1. Empty lease (wlroots `reopen_drm_node` pattern: object_ids=0, object_count=0, O_CLOEXEC).
        let mut create_empty = DrmModeCreateLease {
            object_ids: 0,
            object_count: 0,
            flags: OpenFlags::O_CLOEXEC.bits(),
            lessee_id: 0,
            fd: 0,
        };
        master
            .ioctl(
                DRM_IOCTL_MODE_CREATE_LEASE,
                &mut create_empty as *mut _ as usize,
            )
            .expect("empty CREATE_LEASE");
        assert!(create_empty.lessee_id >= 1);
        let empty_file = crate::drm::take_fallback_drm_fd(create_empty.fd as i32)
            .expect("leased fd installed");

        // Leased FD supports dumb-buffer allocation (wlroots drm_dumb_allocator).
        let mut dumb = DrmModeCreateDumb {
            width: 64,
            height: 64,
            bpp: 32,
            ..Default::default()
        };
        empty_file
            .ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("CREATE_DUMB on leased fd");
        assert!(dumb.handle >= 1 && dumb.size >= 64 * 64 * 4);

        // GET_LEASE on empty lessee returns 0 objects.
        let mut get_empty = DrmModeGetLease::default();
        empty_file
            .ioctl(DRM_IOCTL_MODE_GET_LEASE, &mut get_empty as *mut _ as usize)
            .expect("GET_LEASE empty");
        assert_eq!(get_empty.count_objects, 0);

        // 2. Non-empty lease with CRTC + Connector + Plane.
        let req_objs = [DRM_CONNECTOR_ID, DRM_CRTC_ID, DRM_PLANE_ID];
        let mut create_full = DrmModeCreateLease {
            object_ids: req_objs.as_ptr() as u64,
            object_count: req_objs.len() as u32,
            flags: OpenFlags::O_CLOEXEC.bits() | OpenFlags::O_NONBLOCK.bits(),
            lessee_id: 0,
            fd: 0,
        };
        master
            .ioctl(
                DRM_IOCTL_MODE_CREATE_LEASE,
                &mut create_full as *mut _ as usize,
            )
            .expect("object CREATE_LEASE");
        let full_file = crate::drm::take_fallback_drm_fd(create_full.fd as i32)
            .expect("second leased fd installed");
        assert!(full_file.flags().is_nonblock());

        // LIST_LESSEES returns both active lessees.
        let mut lessees = [0u32; 4];
        let mut list = DrmModeListLessees {
            count_lessees: 4,
            pad: 0,
            lessees_ptr: lessees.as_mut_ptr() as u64,
        };
        master
            .ioctl(DRM_IOCTL_MODE_LIST_LESSEES, &mut list as *mut _ as usize)
            .expect("LIST_LESSEES");
        assert_eq!(list.count_lessees, 2);
        assert!(lessees[..2].contains(&create_empty.lessee_id));
        assert!(lessees[..2].contains(&create_full.lessee_id));

        // GET_LEASE on full lessee returns the 3 leased objects.
        let mut got_objs = [0u32; 4];
        let mut get_full = DrmModeGetLease {
            count_objects: 4,
            pad: 0,
            objects_ptr: got_objs.as_mut_ptr() as u64,
        };
        full_file
            .ioctl(DRM_IOCTL_MODE_GET_LEASE, &mut get_full as *mut _ as usize)
            .expect("GET_LEASE full");
        assert_eq!(get_full.count_objects, 3);
        assert_eq!(&got_objs[..3], &req_objs);

        // REVOKE_LEASE removes lessee from LIST_LESSEES and clears GET_LEASE.
        let revoke = DrmModeRevokeLease {
            lessee_id: create_full.lessee_id,
        };
        master
            .ioctl(DRM_IOCTL_MODE_REVOKE_LEASE, &revoke as *const _ as usize)
            .expect("REVOKE_LEASE");
        let mut list2 = DrmModeListLessees {
            count_lessees: 4,
            pad: 0,
            lessees_ptr: lessees.as_mut_ptr() as u64,
        };
        master
            .ioctl(DRM_IOCTL_MODE_LIST_LESSEES, &mut list2 as *mut _ as usize)
            .expect("LIST_LESSEES after revoke");
        assert_eq!(list2.count_lessees, 1);
        assert_eq!(lessees[0], create_empty.lessee_id);

        let mut get_revoked = DrmModeGetLease::default();
        full_file
            .ioctl(
                DRM_IOCTL_MODE_GET_LEASE,
                &mut get_revoked as *mut _ as usize,
            )
            .expect("GET_LEASE revoked");
        assert_eq!(get_revoked.count_objects, 0);

        drop(empty_file);
        drop(full_file);
        drop(master);
        assert!(card.state.lock().kms.leases.is_empty());
    }

    #[test]
    fn test_cursor_plane_hotspot_cap_and_atomic_cursor_only_commits() {
        let sw = Arc::new(SoftwareDisplayBackend::new(1920, 1080).expect("sw"));
        let card = Arc::new(DrmDevice::new(0, sw.clone()));
        let cli = card.open_client(OpenFlags::O_RDWR);

        // Before opting into DRM_CLIENT_CAP_CURSOR_PLANE_HOTSPOT, only primary plane 4 is exposed.
        let mut pids = [0u32; 4];
        let mut pres = DrmModeGetPlaneRes {
            plane_id_ptr: pids.as_mut_ptr() as u64,
            count_planes: 4,
            _pad: 0,
        };
        cli.ioctl(DRM_IOCTL_MODE_GETPLANERESOURCES, &mut pres as *mut _ as usize)
            .expect("GETPLANERESOURCES default");
        assert_eq!(pres.count_planes, 1);
        assert_eq!(pids[0], DRM_PLANE_ID);

        // Enable ATOMIC + CURSOR_PLANE_HOTSPOT -> GETPLANERESOURCES exposes [4, 5].
        for cap in [DRM_CLIENT_CAP_ATOMIC, DRM_CLIENT_CAP_CURSOR_PLANE_HOTSPOT] {
            let sc = DrmSetClientCap {
                capability: cap,
                value: 1,
            };
            cli.ioctl(DRM_IOCTL_SET_CLIENT_CAP, &sc as *const _ as usize)
                .expect("SET_CLIENT_CAP");
        }
        pres.count_planes = 4;
        cli.ioctl(DRM_IOCTL_MODE_GETPLANERESOURCES, &mut pres as *mut _ as usize)
            .expect("GETPLANERESOURCES hotspot");
        assert_eq!(pres.count_planes, 2);
        assert_eq!(&pids[..2], &[DRM_PLANE_ID, DRM_CURSOR_PLANE_ID]);

        // GETPLANE on cursor plane 5 reports AR24 format.
        let mut fmts = [0u32; 4];
        let mut gp = DrmModeGetPlane {
            plane_id: DRM_CURSOR_PLANE_ID,
            count_format_types: 4,
            format_type_ptr: fmts.as_mut_ptr() as u64,
            ..Default::default()
        };
        cli.ioctl(DRM_IOCTL_MODE_GETPLANE, &mut gp as *mut _ as usize)
            .expect("GETPLANE cursor");
        assert_eq!(gp.count_format_types, 1);
        assert_eq!(fmts[0], DRM_FORMAT_ARGB8888);

        // OBJ_GETPROPERTIES on cursor plane 5 exposes type=CURSOR, HOTSPOT_X, HOTSPOT_Y, IN_FORMATS.
        let mut prop_ids = [0u32; 24];
        let mut prop_vals = [0u64; 24];
        let mut ogp = DrmModeObjGetProperties {
            props_ptr: prop_ids.as_mut_ptr() as u64,
            prop_values_ptr: prop_vals.as_mut_ptr() as u64,
            count_props: 24,
            obj_id: DRM_CURSOR_PLANE_ID,
            obj_type: DRM_MODE_OBJECT_PLANE,
            _pad: 0,
        };
        cli.ioctl(
            DRM_IOCTL_MODE_OBJ_GETPROPERTIES,
            &mut ogp as *mut _ as usize,
        )
        .expect("OBJ_GETPROPERTIES cursor");
        let n = ogp.count_props as usize;
        assert!(prop_ids[..n].contains(&PROP_PLANE_HOTSPOT_X));
        assert!(prop_ids[..n].contains(&PROP_PLANE_HOTSPOT_Y));
        let type_idx = prop_ids[..n]
            .iter()
            .position(|&p| p == PROP_PLANE_TYPE)
            .unwrap();
        assert_eq!(prop_vals[type_idx], DRM_PLANE_TYPE_CURSOR);

        // Create 64x64 AR24 cursor dumb buffer + FB.
        let mut dumb = DrmModeCreateDumb {
            width: 64,
            height: 64,
            bpp: 32,
            ..Default::default()
        };
        cli.ioctl(DRM_IOCTL_MODE_CREATE_DUMB, &mut dumb as *mut _ as usize)
            .expect("create cursor dumb");
        let mut fb2 = DrmModeFbCmd2 {
            width: 64,
            height: 64,
            pixel_format: DRM_FORMAT_ARGB8888,
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        cli.ioctl(DRM_IOCTL_MODE_ADDFB2, &mut fb2 as *mut _ as usize)
            .expect("addfb2 cursor");

        // Atomic cursor-only commit: updates hardware cursor WITHOUT touching primary scanout!
        assert_eq!(sw.flush_count(), 0);
        let objs = [DRM_CURSOR_PLANE_ID];
        let counts = [9u32];
        let props = [
            PROP_PLANE_FB_ID,
            PROP_PLANE_CRTC_ID,
            PROP_PLANE_SRC_W,
            PROP_PLANE_SRC_H,
            PROP_PLANE_CRTC_X,
            PROP_PLANE_CRTC_Y,
            PROP_PLANE_CRTC_W,
            PROP_PLANE_CRTC_H,
            PROP_PLANE_HOTSPOT_X,
        ];
        let vals = [
            fb2.fb_id as u64,
            DRM_CRTC_ID as u64,
            64u64 << 16,
            64u64 << 16,
            100u64,
            200u64,
            64u64,
            64u64,
            4u64,
        ];
        let atomic_show = DrmModeAtomic {
            flags: DRM_MODE_PAGE_FLIP_EVENT | DRM_MODE_ATOMIC_NONBLOCK,
            count_objs: 1,
            objs_ptr: objs.as_ptr() as u64,
            count_props_ptr: counts.as_ptr() as u64,
            props_ptr: props.as_ptr() as u64,
            prop_values_ptr: vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0xC001,
        };
        cli.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic_show as *const _ as usize)
            .expect("atomic cursor show");
        assert_eq!(sw.flush_count(), 0, "cursor-only commit must not flush primary FB");
        assert_eq!(sw.cursor_update_count(), 1);
        assert!(sw.cursor_visible());
        let mut ev = [0u8; size_of::<DrmEventVblank>()];
        assert_eq!(cli.read(&mut ev), Ok(size_of::<DrmEventVblank>()));

        // Cursor position-only move uses fast move_cursor_2d with ZERO primary flush!
        let m_counts = [2u32];
        let m_props = [PROP_PLANE_CRTC_X, PROP_PLANE_CRTC_Y];
        let m_vals = [150u64, 250u64];
        let atomic_move = DrmModeAtomic {
            flags: DRM_MODE_ATOMIC_NONBLOCK,
            count_objs: 1,
            objs_ptr: objs.as_ptr() as u64,
            count_props_ptr: m_counts.as_ptr() as u64,
            props_ptr: m_props.as_ptr() as u64,
            prop_values_ptr: m_vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0,
        };
        cli.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic_move as *const _ as usize)
            .expect("atomic cursor move");
        assert_eq!(sw.flush_count(), 0);
        assert_eq!(sw.cursor_move_count(), 1);

        // Hide cursor via FB_ID = 0.
        let h_counts = [2u32];
        let h_props = [PROP_PLANE_FB_ID, PROP_PLANE_CRTC_ID];
        let h_vals = [0u64, 0u64];
        let atomic_hide = DrmModeAtomic {
            flags: DRM_MODE_ATOMIC_NONBLOCK,
            count_objs: 1,
            objs_ptr: objs.as_ptr() as u64,
            count_props_ptr: h_counts.as_ptr() as u64,
            props_ptr: h_props.as_ptr() as u64,
            prop_values_ptr: h_vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0,
        };
        cli.ioctl(DRM_IOCTL_MODE_ATOMIC, &atomic_hide as *const _ as usize)
            .expect("atomic cursor hide");
        assert!(!sw.cursor_visible());
        assert_eq!(sw.flush_count(), 0);
    }
}
