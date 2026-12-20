//! `r20-wl-compositor`: Zero-libc pure-Rust 4-arch Wayland Wire Protocol Compositor for R20.
//!
//! Exercises the complete real Linux desktop stack:
//! - `$XDG_RUNTIME_DIR` (default `/tmp`) + `flock(LOCK_EX|LOCK_NB)` on `<dir>/wayland-0.lock`
//! - `AF_UNIX` `SOCK_STREAM` Wayland socket `<dir>/wayland-0` + `SO_PEERCRED` + `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`)
//! - `signalfd4` (`SIGTERM|SIGINT|SIGCHLD`) + `inotify_init1` watching `<dir>`
//! - `AF_NETLINK` `NETLINK_KOBJECT_UEVENT` group 1 coldplug replay (`ACTION=add`, `SEQNUM=`)
//! - `/dev/tty1` `KDSETMODE(KD_GRAPHICS -> KD_TEXT)`
//! - `/dev/dri/card0` `SET_CLIENT_CAP(UNIVERSAL_PLANES, ATOMIC)`, `GETRESOURCES`,
//!   `GETPLANERESOURCES`, `GETPLANE` (32B), 640x480 XR24 dumb buffer (`CREATE_DUMB`, `MAP_DUMB`,
//!   `mmap`, `ADDFB2`, `SETCRTC`), deep-blue desktop gradient (`0xFF1A3A6E`), client SHM window
//!   compositing at `(80, 60)`, `DIRTYFB`, and `PAGE_FLIP` + `epoll` 32B `drm_event_vblank`
//! - `/dev/input/event0` non-blocking seat input
//! - Single `epoll` loop multiplexing listen, client, DRM, evdev, signalfd, netlink, and inotify FDs.

#![no_std]
#![no_main]

use core::mem::size_of;

use r20_wayland::arch::arch_name;
use r20_wayland::drm::*;
use r20_wayland::sys::*;
use r20_wayland::wire::*;
use r20_wayland::{r20_wayland_entry, uprintln};

r20_wayland_entry!(compositor_entry, "r20-wl-compositor");

const FB_WIDTH: u32 = 640;
const FB_HEIGHT: u32 = 480;
const WIN_X: usize = 80;
const WIN_Y: usize = 60;

// Epoll event dispatch tags
const TAG_LISTEN: u64 = 1;
const TAG_DRM: u64 = 2;
const TAG_EVDEV: u64 = 3;
const TAG_SIGNAL: u64 = 4;
const TAG_NETLINK: u64 = 5;
const TAG_INOTIFY: u64 = 6;
const TAG_CLIENT: u64 = 7;

// Wayland global registry names
const GLOBAL_COMPOSITOR: u32 = 1;
const GLOBAL_SHM: u32 = 2;
const GLOBAL_XDG_WM_BASE: u32 = 3;
const GLOBAL_SEAT: u32 = 4;

// =============================================================================
// DRM / Software Framebuffer State
// =============================================================================

struct Framebuffer {
    drm_fd: i32,
    crtc_id: u32,
    connector_id: u32,
    plane_id: u32,
    dumb_handle: u32,
    fb_id: u32,
    pitch: u32,
    map_ptr: *mut u8,
    map_size: usize,
    is_real_drm: bool,
}

impl Framebuffer {
    fn empty() -> Self {
        Self {
            drm_fd: -1,
            crtc_id: 0,
            connector_id: 0,
            plane_id: 0,
            dumb_handle: 0,
            fb_id: 0,
            pitch: FB_WIDTH * 4,
            map_ptr: core::ptr::null_mut(),
            map_size: 0,
            is_real_drm: false,
        }
    }

    fn init_real_drm(&mut self) -> Result<(), &'static str> {
        let fd = openat(
            AT_FDCWD,
            b"/dev/dri/card0\0",
            O_RDWR | O_NONBLOCK | O_CLOEXEC,
            0,
        );
        if fd < 0 {
            return Err("open /dev/dri/card0 failed");
        }
        self.drm_fd = fd as i32;

        // Best-effort SET_MASTER (already master on first open, harmless if EACCES/EINVAL).
        let _ = ioctl(self.drm_fd, DRM_IOCTL_SET_MASTER, 0);

        // Verify SET_CLIENT_CAP(UNIVERSAL_PLANES=2) & SET_CLIENT_CAP(ATOMIC=3).
        let cap_up = DrmSetClientCap {
            capability: DRM_CLIENT_CAP_UNIVERSAL_PLANES,
            value: 1,
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_SET_CLIENT_CAP,
            &cap_up as *const _ as usize,
        ) < 0
        {
            return Err("DRM_IOCTL_SET_CLIENT_CAP(UNIVERSAL_PLANES) failed");
        }
        let cap_atomic = DrmSetClientCap {
            capability: DRM_CLIENT_CAP_ATOMIC,
            value: 1,
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_SET_CLIENT_CAP,
            &cap_atomic as *const _ as usize,
        ) < 0
        {
            return Err("DRM_IOCTL_SET_CLIENT_CAP(ATOMIC) failed");
        }

        // Query GETRESOURCES.
        let mut fbs = [0u32; 8];
        let mut crtcs = [0u32; 8];
        let mut conns = [0u32; 8];
        let mut encs = [0u32; 8];
        let mut res = DrmModeCardRes {
            fb_id_ptr: fbs.as_mut_ptr() as u64,
            crtc_id_ptr: crtcs.as_mut_ptr() as u64,
            connector_id_ptr: conns.as_mut_ptr() as u64,
            encoder_id_ptr: encs.as_mut_ptr() as u64,
            count_fbs: fbs.len() as u32,
            count_crtcs: crtcs.len() as u32,
            count_connectors: conns.len() as u32,
            count_encoders: encs.len() as u32,
            ..Default::default()
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_GETRESOURCES,
            &mut res as *mut _ as usize,
        ) < 0
        {
            return Err("DRM_IOCTL_MODE_GETRESOURCES failed");
        }
        if res.count_crtcs == 0 || res.count_connectors == 0 {
            return Err("DRM card has no CRTC or connector");
        }
        self.crtc_id = crtcs[0];
        self.connector_id = conns[0];

        // Query GETPLANERESOURCES & 32-byte GETPLANE.
        let mut plane_ids = [0u32; 8];
        let mut pres = DrmModeGetPlaneRes {
            plane_id_ptr: plane_ids.as_mut_ptr() as u64,
            count_planes: plane_ids.len() as u32,
            _pad: 0,
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_GETPLANERESOURCES,
            &mut pres as *mut _ as usize,
        ) < 0
            || pres.count_planes == 0
        {
            return Err("DRM_IOCTL_MODE_GETPLANERESOURCES failed");
        }
        self.plane_id = plane_ids[0];

        let mut formats = [0u32; 16];
        let mut plane = DrmModeGetPlane {
            plane_id: self.plane_id,
            count_format_types: formats.len() as u32,
            format_type_ptr: formats.as_mut_ptr() as u64,
            ..Default::default()
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_GETPLANE,
            &mut plane as *mut _ as usize,
        ) < 0
            || plane.plane_id != self.plane_id
        {
            return Err("DRM_IOCTL_MODE_GETPLANE (32B) failed");
        }

        // Query connector preferred mode (fallback to 640x480@60Hz).
        let mut modes = [DrmModeModeInfo::default(); 8];
        let mut conn_encs = [0u32; 4];
        let mut conn = DrmModeGetConnector {
            encoders_ptr: conn_encs.as_mut_ptr() as u64,
            modes_ptr: modes.as_mut_ptr() as u64,
            count_modes: modes.len() as u32,
            count_encoders: conn_encs.len() as u32,
            connector_id: self.connector_id,
            ..Default::default()
        };
        let mode = if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_GETCONNECTOR,
            &mut conn as *mut _ as usize,
        ) == 0
            && conn.count_modes > 0
        {
            modes[0]
        } else {
            DrmModeModeInfo::mode_640x480()
        };

        // CREATE_DUMB (640x480, 32bpp).
        let mut dumb = DrmModeCreateDumb {
            width: FB_WIDTH,
            height: FB_HEIGHT,
            bpp: 32,
            ..Default::default()
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_CREATE_DUMB,
            &mut dumb as *mut _ as usize,
        ) < 0
            || dumb.handle == 0
            || dumb.size < (FB_WIDTH * FB_HEIGHT * 4) as u64
        {
            return Err("DRM_IOCTL_MODE_CREATE_DUMB failed");
        }
        self.dumb_handle = dumb.handle;
        self.pitch = dumb.pitch;
        self.map_size = dumb.size as usize;

        // MAP_DUMB + mmap(MAP_SHARED).
        let mut map = DrmModeMapDumb {
            handle: self.dumb_handle,
            pad: 0,
            offset: 0,
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_MAP_DUMB,
            &mut map as *mut _ as usize,
        ) < 0
        {
            return Err("DRM_IOCTL_MODE_MAP_DUMB failed");
        }
        let ptr = mmap(
            0,
            self.map_size,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            self.drm_fd,
            map.offset,
        );
        if ptr < 0 || (ptr as usize) == usize::MAX {
            return Err("mmap DRM dumb buffer failed");
        }
        self.map_ptr = ptr as *mut u8;

        // ADDFB2 with XR24 (DRM_FORMAT_XRGB8888).
        let mut fb_cmd = DrmModeFbCmd2 {
            width: FB_WIDTH,
            height: FB_HEIGHT,
            pixel_format: DRM_FORMAT_XRGB8888,
            handles: [self.dumb_handle, 0, 0, 0],
            pitches: [self.pitch, 0, 0, 0],
            ..Default::default()
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_ADDFB2,
            &mut fb_cmd as *mut _ as usize,
        ) < 0
            || fb_cmd.fb_id == 0
        {
            return Err("DRM_IOCTL_MODE_ADDFB2 failed");
        }
        self.fb_id = fb_cmd.fb_id;
        self.is_real_drm = true;

        // Paint desktop gradient before initial scanout.
        self.paint_desktop_background();

        // SETCRTC to display initial desktop background.
        let conn_arr = [self.connector_id];
        let mut crtc = DrmModeCrtc {
            set_connectors_ptr: conn_arr.as_ptr() as u64,
            count_connectors: 1,
            crtc_id: self.crtc_id,
            fb_id: self.fb_id,
            x: 0,
            y: 0,
            gamma_size: 0,
            mode_valid: 1,
            mode,
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_SETCRTC,
            &mut crtc as *mut _ as usize,
        ) < 0
        {
            return Err("DRM_IOCTL_MODE_SETCRTC failed");
        }
        Ok(())
    }

    fn init_software_fallback(&mut self) -> Result<(), &'static str> {
        // Close any partially-initialized DRM fd/mapping before switching to software fallback.
        self.close_preserve_scanout();
        let size = ((FB_WIDTH * FB_HEIGHT * 4) as usize + 4095) & !4095;
        let ptr = mmap(
            0,
            size,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
        if ptr < 0 {
            return Err("software fb mmap failed");
        }
        self.drm_fd = -1;
        self.crtc_id = 0;
        self.connector_id = 0;
        self.plane_id = 0;
        self.pitch = FB_WIDTH * 4;
        self.map_ptr = ptr as *mut u8;
        self.map_size = size;
        self.is_real_drm = false;
        self.paint_desktop_background();
        Ok(())
    }

    /// Fill the 640x480 desktop framebuffer with a deep-blue desktop gradient centered around
    /// `0xFF1A3A6E`, plus a subtle bottom desktop panel strip.
    fn paint_desktop_background(&mut self) {
        if self.map_ptr.is_null() {
            return;
        }
        let pitch_px = (self.pitch / 4) as usize;
        let w = FB_WIDTH as usize;
        let h = FB_HEIGHT as usize;

        for y in 0..h {
            let row = unsafe {
                core::slice::from_raw_parts_mut(
                    (self.map_ptr as *mut u32).add(y * pitch_px),
                    w,
                )
            };
            // Top bar / taskbar accent at bottom 28px; deep-blue gradient around 0xFF1A3A6E elsewhere.
            if y >= h - 28 {
                let px = if y == h - 28 { 0xFF345E9E } else { 0xFF102544 };
                for x in 0..w {
                    row[x] = px;
                }
            } else {
                // Smooth vertical + subtle horizontal gradient centered on (0x1A, 0x3A, 0x6E).
                let dy = (y * 24) / h;
                let r = (0x12u32 + dy as u32).min(0xFF);
                let g = (0x2Eu32 + dy as u32).min(0xFF);
                let b = (0x5Au32 + (dy as u32) * 3 / 2).min(0xFF);
                let base_px = if y == 0 {
                    0xFF1A3A6E
                } else {
                    0xFF00_0000 | (r << 16) | (g << 8) | b
                };
                for x in 0..w {
                    let dx = (x * 8) / w;
                    let px = if y == 0 {
                        base_px
                    } else {
                        let rx = (r + dx as u32 / 2).min(0xFF);
                        let gx = (g + dx as u32).min(0xFF);
                        let bx = (b + dx as u32).min(0xFF);
                        0xFF00_0000 | (rx << 16) | (gx << 8) | bx
                    };
                    row[x] = px;
                }
            }
        }
    }

    /// Composite a client SHM buffer onto the desktop framebuffer at `(dst_x, dst_y)`.
    fn composite_shm(
        &mut self,
        src_ptr: *const u8,
        src_stride: usize,
        src_w: usize,
        src_h: usize,
        dst_x: usize,
        dst_y: usize,
    ) {
        if self.map_ptr.is_null() || src_ptr.is_null() {
            return;
        }
        let fb_w = FB_WIDTH as usize;
        let fb_h = FB_HEIGHT as usize;
        let pitch_px = (self.pitch / 4) as usize;

        // Subtle drop-shadow under the window (+4,+4) for authentic desktop feel.
        for sy in 0..src_h {
            let dy = dst_y + sy + 4;
            if dy >= fb_h {
                break;
            }
            for sx in 0..src_w {
                let dx = dst_x + sx + 4;
                if dx >= fb_w {
                    break;
                }
                unsafe {
                    let dst = (self.map_ptr as *mut u32).add(dy * pitch_px + dx);
                    let cur = *dst;
                    let r = ((cur >> 16) & 0xFF) / 2;
                    let g = ((cur >> 8) & 0xFF) / 2;
                    let b = (cur & 0xFF) / 2;
                    *dst = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                }
            }
        }

        // Blit client window pixels directly into dumb-buffer framebuffer.
        for sy in 0..src_h {
            let dy = dst_y + sy;
            if dy >= fb_h {
                break;
            }
            let src_row = unsafe { src_ptr.add(sy * src_stride) as *const u32 };
            let dst_row = unsafe { (self.map_ptr as *mut u32).add(dy * pitch_px) };
            let copy_w = src_w.min(fb_w.saturating_sub(dst_x));
            for sx in 0..copy_w {
                let px = unsafe { core::ptr::read_unaligned(src_row.add(sx)) };
                // Ensure opaque alpha for XR24 scanout.
                unsafe {
                    *dst_row.add(dst_x + sx) = px | 0xFF00_0000;
                }
            }
        }
    }

    /// Read a single ARGB/XRGB pixel from `(x, y)` in the composited framebuffer.
    fn sample_pixel(&self, x: usize, y: usize) -> u32 {
        if self.map_ptr.is_null() || x >= FB_WIDTH as usize || y >= FB_HEIGHT as usize {
            return 0;
        }
        let pitch_px = (self.pitch / 4) as usize;
        unsafe { *((self.map_ptr as *const u32).add(y * pitch_px + x)) }
    }

    /// Compute `(non_zero_px, fnv1a_64_crc)` over the entire 640x480 framebuffer.
    fn compute_stats(&self) -> (u64, u64) {
        if self.map_ptr.is_null() {
            return (0, 0);
        }
        let pitch_px = (self.pitch / 4) as usize;
        let w = FB_WIDTH as usize;
        let h = FB_HEIGHT as usize;
        let mut non_zero: u64 = 0;
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

        for y in 0..h {
            let row = unsafe {
                core::slice::from_raw_parts((self.map_ptr as *const u32).add(y * pitch_px), w)
            };
            for &px in row {
                if (px & 0x00FF_FFFF) != 0 {
                    non_zero += 1;
                }
                let bytes = px.to_le_bytes();
                for &b in &bytes {
                    hash ^= b as u64;
                    hash = hash.wrapping_mul(FNV_PRIME);
                }
            }
        }
        (non_zero, hash)
    }

    fn flush_and_page_flip(&self, clip_w: u32, clip_h: u32) -> Result<(), &'static str> {
        if !self.is_real_drm {
            return Ok(());
        }
        let clip = DrmClipRect {
            x1: WIN_X as u16,
            y1: WIN_Y as u16,
            x2: (WIN_X as u32 + clip_w).min(FB_WIDTH) as u16,
            y2: (WIN_Y as u32 + clip_h).min(FB_HEIGHT) as u16,
        };
        let dirty = DrmModeFbDirtyCmd {
            fb_id: self.fb_id,
            flags: 0,
            color: 0,
            num_clips: 1,
            clips_ptr: &clip as *const DrmClipRect as u64,
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_DIRTYFB,
            &dirty as *const _ as usize,
        ) < 0
        {
            return Err("DRM_IOCTL_MODE_DIRTYFB failed");
        }

        let flip = DrmModeCrtcPageFlip {
            crtc_id: self.crtc_id,
            fb_id: self.fb_id,
            flags: DRM_MODE_PAGE_FLIP_EVENT,
            reserved: 0,
            user_data: 0x5232_3057_4C01,
        };
        if ioctl(
            self.drm_fd,
            DRM_IOCTL_MODE_PAGE_FLIP,
            &flip as *const _ as usize,
        ) < 0
        {
            return Err("DRM_IOCTL_MODE_PAGE_FLIP failed");
        }
        Ok(())
    }

    fn close_preserve_scanout(&mut self) {
        if !self.map_ptr.is_null() && self.map_size > 0 {
            let _ = munmap(self.map_ptr as usize, self.map_size);
            self.map_ptr = core::ptr::null_mut();
        }
        if self.drm_fd >= 0 {
            let _ = close(self.drm_fd);
            self.drm_fd = -1;
        }
    }
}

// =============================================================================
// Wayland Client Object Table & Session State (Zero-Alloc)
// =============================================================================

#[derive(Copy, Clone, PartialEq, Eq)]
enum ObjKind {
    None,
    Display,
    Registry,
    Compositor,
    Shm,
    ShmPool,
    Buffer,
    Surface,
    XdgWmBase,
    XdgSurface,
    XdgToplevel,
    Seat,
    Keyboard,
}

#[derive(Copy, Clone)]
struct ObjEntry {
    id: u32,
    kind: ObjKind,
}

impl ObjEntry {
    const EMPTY: Self = Self {
        id: 0,
        kind: ObjKind::None,
    };
}

#[derive(Copy, Clone)]
struct ShmPool {
    id: u32,
    fd: i32,
    ptr: *mut u8,
    size: usize,
}

impl ShmPool {
    const EMPTY: Self = Self {
        id: 0,
        fd: -1,
        ptr: core::ptr::null_mut(),
        size: 0,
    };
}

#[derive(Copy, Clone)]
struct ShmBuffer {
    id: u32,
    pool_id: u32,
    offset: usize,
    width: usize,
    height: usize,
    stride: usize,
    format: u32,
}

impl ShmBuffer {
    const EMPTY: Self = Self {
        id: 0,
        pool_id: 0,
        offset: 0,
        width: 0,
        height: 0,
        stride: 0,
        format: 0,
    };
}

struct ClientSession {
    conn: WireConn,
    objects: [ObjEntry; 32],
    pools: [ShmPool; 4],
    buffers: [ShmBuffer; 4],
    surface_id: u32,
    xdg_surface_id: u32,
    toplevel_id: u32,
    keyboard_id: u32,
    pending_buffer_id: u32,
    pending_frame_cb: u32,
    active_buffer_id: u32,
    configure_acked: bool,
    peer_pid: i32,
    scm_cloexec_ok: bool,
    serial: u32,
}

impl ClientSession {
    fn new(fd: i32, peer_pid: i32) -> Self {
        let mut s = Self {
            conn: WireConn::new(fd),
            objects: [ObjEntry::EMPTY; 32],
            pools: [ShmPool::EMPTY; 4],
            buffers: [ShmBuffer::EMPTY; 4],
            surface_id: 0,
            xdg_surface_id: 0,
            toplevel_id: 0,
            keyboard_id: 0,
            pending_buffer_id: 0,
            pending_frame_cb: 0,
            active_buffer_id: 0,
            configure_acked: false,
            peer_pid,
            scm_cloexec_ok: false,
            serial: 1,
        };
        s.register_obj(WL_DISPLAY_ID, ObjKind::Display);
        s
    }

    fn next_serial(&mut self) -> u32 {
        let v = self.serial;
        self.serial = self.serial.wrapping_add(1);
        v
    }

    fn register_obj(&mut self, id: u32, kind: ObjKind) {
        for slot in &mut self.objects {
            if slot.id == id {
                slot.kind = kind;
                return;
            }
        }
        for slot in &mut self.objects {
            if slot.id == 0 {
                slot.id = id;
                slot.kind = kind;
                return;
            }
        }
    }

    fn lookup_obj(&self, id: u32) -> ObjKind {
        for slot in &self.objects {
            if slot.id == id {
                return slot.kind;
            }
        }
        ObjKind::None
    }

    fn find_pool(&self, id: u32) -> Option<&ShmPool> {
        self.pools.iter().find(|p| p.id == id && !p.ptr.is_null())
    }

    fn find_buffer(&self, id: u32) -> Option<&ShmBuffer> {
        self.buffers.iter().find(|b| b.id == id)
    }

    fn cleanup(&mut self) {
        for p in &mut self.pools {
            if !p.ptr.is_null() && p.size > 0 {
                let _ = munmap(p.ptr as usize, p.size);
                p.ptr = core::ptr::null_mut();
            }
            if p.fd >= 0 {
                let _ = close(p.fd);
                p.fd = -1;
            }
            p.id = 0;
        }
        while let Some(fd) = self.conn.pop_fd() {
            let _ = close(fd);
        }
        if self.conn.fd >= 0 {
            let _ = close(self.conn.fd);
            self.conn.fd = -1;
        }
    }

    fn send_presentation_events(&mut self) {
        // 1. wl_buffer::release
        if self.active_buffer_id != 0 {
            let mut m = WlMsgBuilder::new(self.active_buffer_id, WL_BUFFER_RELEASE);
            let _ = self.conn.send(m.finish());
        }
        // 2. wl_callback::done (frame presented!)
        let now_ms = monotonic_ms();
        if self.pending_frame_cb != 0 {
            let cb_id = self.pending_frame_cb;
            self.pending_frame_cb = 0;
            let mut m = WlMsgBuilder::new(cb_id, WL_CALLBACK_DONE);
            m.put_u32(now_ms);
            let _ = self.conn.send(m.finish());
            // Also notify wl_display::delete_id per Wayland spec for one-shot callbacks.
            let mut del = WlMsgBuilder::new(WL_DISPLAY_ID, WL_DISPLAY_DELETE_ID);
            del.put_u32(cb_id);
            let _ = self.conn.send(del.finish());
        }
        // 3. wl_seat -> wl_keyboard::enter + wl_keyboard::key event!
        if self.keyboard_id != 0 {
            let s1 = self.next_serial();
            let mut ent = WlMsgBuilder::new(self.keyboard_id, WL_KEYBOARD_ENTER);
            ent.put_u32(s1).put_u32(self.surface_id).put_array(&[]);
            let _ = self.conn.send(ent.finish());

            let s2 = self.next_serial();
            let mut key = WlMsgBuilder::new(self.keyboard_id, WL_KEYBOARD_KEY);
            key.put_u32(s2)
                .put_u32(now_ms)
                .put_u32(KEY_ENTER)
                .put_u32(WL_KEYBOARD_KEY_STATE_PRESSED);
            let _ = self.conn.send(key.finish());
        }
    }
}

/// Dispatch a single decoded Wayland client request. Returns `Ok(Some((w, h)))` when
/// `wl_surface::commit` composited a buffer and needs `DIRTYFB` + `PAGE_FLIP`.
fn handle_wayland_request(
    session: &mut ClientSession,
    fb: &mut Framebuffer,
    obj_id: u32,
    opcode: u16,
    payload: &[u8],
) -> Result<Option<(u32, u32)>, &'static str> {
    let kind = session.lookup_obj(obj_id);
    let mut rd = WlReader::new(payload);

    match (kind, opcode) {
        (ObjKind::Display, WL_DISPLAY_SYNC) => {
            let cb_id = rd.get_u32().ok_or("wl_display::sync bad args")?;
            let serial = session.next_serial();
            let mut m = WlMsgBuilder::new(cb_id, WL_CALLBACK_DONE);
            m.put_u32(serial);
            let _ = session.conn.send(m.finish());
            let mut del = WlMsgBuilder::new(WL_DISPLAY_ID, WL_DISPLAY_DELETE_ID);
            del.put_u32(cb_id);
            let _ = session.conn.send(del.finish());
        }
        (ObjKind::Display, WL_DISPLAY_GET_REGISTRY) => {
            let reg_id = rd.get_u32().ok_or("wl_display::get_registry bad args")?;
            session.register_obj(reg_id, ObjKind::Registry);
            // Advertise globals: wl_compositor v4, wl_shm v1, xdg_wm_base v2, wl_seat v7.
            let globals: &[(u32, &[u8], u32)] = &[
                (GLOBAL_COMPOSITOR, b"wl_compositor", 4),
                (GLOBAL_SHM, b"wl_shm", 1),
                (GLOBAL_XDG_WM_BASE, b"xdg_wm_base", 2),
                (GLOBAL_SEAT, b"wl_seat", 7),
            ];
            for &(name, iface, ver) in globals {
                let mut m = WlMsgBuilder::new(reg_id, WL_REGISTRY_GLOBAL);
                m.put_u32(name).put_str(iface).put_u32(ver);
                let _ = session.conn.send(m.finish());
            }
        }
        (ObjKind::Registry, WL_REGISTRY_BIND) => {
            let name = rd.get_u32().ok_or("wl_registry::bind name")?;
            let iface = rd.get_str().ok_or("wl_registry::bind iface")?;
            let _ver = rd.get_u32().ok_or("wl_registry::bind ver")?;
            let new_id = rd.get_u32().ok_or("wl_registry::bind new_id")?;

            let target = match (name, iface) {
                (GLOBAL_COMPOSITOR, _) | (_, b"wl_compositor") => ObjKind::Compositor,
                (GLOBAL_SHM, _) | (_, b"wl_shm") => ObjKind::Shm,
                (GLOBAL_XDG_WM_BASE, _) | (_, b"xdg_wm_base") => ObjKind::XdgWmBase,
                (GLOBAL_SEAT, _) | (_, b"wl_seat") => ObjKind::Seat,
                _ => return Err("wl_registry::bind unknown global"),
            };
            session.register_obj(new_id, target);

            if target == ObjKind::Shm {
                for &fmt in &[WL_SHM_FORMAT_ARGB8888, WL_SHM_FORMAT_XRGB8888] {
                    let mut m = WlMsgBuilder::new(new_id, WL_SHM_FORMAT);
                    m.put_u32(fmt);
                    let _ = session.conn.send(m.finish());
                }
            } else if target == ObjKind::Seat {
                let mut cap = WlMsgBuilder::new(new_id, WL_SEAT_CAPABILITIES);
                cap.put_u32(WL_SEAT_CAPABILITY_KEYBOARD | WL_SEAT_CAPABILITY_POINTER);
                let _ = session.conn.send(cap.finish());

                let mut nm = WlMsgBuilder::new(new_id, WL_SEAT_NAME);
                nm.put_str(b"seat0");
                let _ = session.conn.send(nm.finish());
            }
        }
        (ObjKind::Compositor, WL_COMPOSITOR_CREATE_SURFACE) => {
            let surf_id = rd.get_u32().ok_or("wl_compositor::create_surface")?;
            session.register_obj(surf_id, ObjKind::Surface);
            session.surface_id = surf_id;
        }
        (ObjKind::Shm, WL_SHM_CREATE_POOL) => {
            let pool_id = rd.get_u32().ok_or("wl_shm::create_pool id")?;
            let size = rd.get_i32().ok_or("wl_shm::create_pool size")?;
            if size <= 0 || size > 16 * 1024 * 1024 {
                return Err("wl_shm::create_pool invalid size");
            }
            let fd = session
                .conn
                .pop_fd()
                .ok_or("wl_shm::create_pool missing SCM_RIGHTS fd")?;
            let fd_flags = fcntl(fd, F_GETFD, 0);
            session.scm_cloexec_ok = fd_flags >= 0 && (fd_flags & FD_CLOEXEC) != 0;
            if !session.scm_cloexec_ok {
                let _ = close(fd);
                return Err("SCM_RIGHTS fd missing FD_CLOEXEC (MSG_CMSG_CLOEXEC)");
            }

            let ptr = mmap(0, size as usize, PROT_READ, MAP_SHARED, fd, 0);
            if ptr < 0 || (ptr as usize) == usize::MAX {
                let _ = close(fd);
                return Err("wl_shm::create_pool mmap failed");
            }
            session.register_obj(pool_id, ObjKind::ShmPool);
            for slot in &mut session.pools {
                if slot.id == 0 {
                    *slot = ShmPool {
                        id: pool_id,
                        fd,
                        ptr: ptr as *mut u8,
                        size: size as usize,
                    };
                    break;
                }
            }
        }
        (ObjKind::ShmPool, WL_SHM_POOL_CREATE_BUFFER) => {
            let buf_id = rd.get_u32().ok_or("create_buffer id")?;
            let offset = rd.get_i32().ok_or("create_buffer offset")?;
            let width = rd.get_i32().ok_or("create_buffer width")?;
            let height = rd.get_i32().ok_or("create_buffer height")?;
            let stride = rd.get_i32().ok_or("create_buffer stride")?;
            let format = rd.get_u32().ok_or("create_buffer format")?;

            if offset < 0 || width <= 0 || height <= 0 || stride < width * 4 {
                return Err("create_buffer invalid dimensions");
            }
            let pool = session
                .find_pool(obj_id)
                .ok_or("create_buffer unknown pool")?;
            let end = (offset as usize).saturating_add((stride as usize).saturating_mul(height as usize));
            if end > pool.size {
                return Err("create_buffer out of pool bounds");
            }
            session.register_obj(buf_id, ObjKind::Buffer);
            for slot in &mut session.buffers {
                if slot.id == 0 {
                    *slot = ShmBuffer {
                        id: buf_id,
                        pool_id: obj_id,
                        offset: offset as usize,
                        width: width as usize,
                        height: height as usize,
                        stride: stride as usize,
                        format,
                    };
                    break;
                }
            }
        }
        (ObjKind::ShmPool, WL_SHM_POOL_DESTROY) => {
            for p in &mut session.pools {
                if p.id == obj_id {
                    if !p.ptr.is_null() {
                        let _ = munmap(p.ptr as usize, p.size);
                        p.ptr = core::ptr::null_mut();
                    }
                    if p.fd >= 0 {
                        let _ = close(p.fd);
                        p.fd = -1;
                    }
                    p.id = 0;
                    break;
                }
            }
        }
        (ObjKind::XdgWmBase, XDG_WM_BASE_GET_XDG_SURFACE) => {
            let xdg_surf_id = rd.get_u32().ok_or("get_xdg_surface id")?;
            let _surf_id = rd.get_u32().ok_or("get_xdg_surface surface")?;
            session.register_obj(xdg_surf_id, ObjKind::XdgSurface);
            session.xdg_surface_id = xdg_surf_id;
        }
        (ObjKind::XdgSurface, XDG_SURFACE_GET_TOPLEVEL) => {
            let toplevel_id = rd.get_u32().ok_or("get_toplevel id")?;
            session.register_obj(toplevel_id, ObjKind::XdgToplevel);
            session.toplevel_id = toplevel_id;

            // Send xdg_toplevel::configure(320, 200, [ACTIVATED]) + xdg_surface::configure(serial).
            let states = XDG_TOPLEVEL_STATE_ACTIVATED.to_le_bytes();
            let mut tc = WlMsgBuilder::new(toplevel_id, XDG_TOPLEVEL_CONFIGURE);
            tc.put_i32(320).put_i32(200).put_array(&states);
            let _ = session.conn.send(tc.finish());

            let serial = session.next_serial();
            let mut sc = WlMsgBuilder::new(obj_id, XDG_SURFACE_CONFIGURE);
            sc.put_u32(serial);
            let _ = session.conn.send(sc.finish());
        }
        (ObjKind::XdgSurface, XDG_SURFACE_ACK_CONFIGURE) => {
            let _serial = rd.get_u32().ok_or("ack_configure serial")?;
            session.configure_acked = true;
        }
        (ObjKind::XdgToplevel, XDG_TOPLEVEL_SET_TITLE) => {
            let _ = rd.get_str();
        }
        (ObjKind::Seat, WL_SEAT_GET_KEYBOARD) => {
            let kb_id = rd.get_u32().ok_or("wl_seat::get_keyboard id")?;
            session.register_obj(kb_id, ObjKind::Keyboard);
            session.keyboard_id = kb_id;
        }
        (ObjKind::Surface, WL_SURFACE_ATTACH) => {
            let buf_id = rd.get_u32().ok_or("wl_surface::attach buf")?;
            let _x = rd.get_i32();
            let _y = rd.get_i32();
            session.pending_buffer_id = buf_id;
        }
        (ObjKind::Surface, WL_SURFACE_DAMAGE) => {
            let _ = (rd.get_i32(), rd.get_i32(), rd.get_i32(), rd.get_i32());
        }
        (ObjKind::Surface, WL_SURFACE_FRAME) => {
            let cb_id = rd.get_u32().ok_or("wl_surface::frame cb")?;
            session.pending_frame_cb = cb_id;
        }
        (ObjKind::Surface, WL_SURFACE_COMMIT) => {
            if session.pending_buffer_id != 0 {
                let buf = *session
                    .find_buffer(session.pending_buffer_id)
                    .ok_or("wl_surface::commit unknown buffer")?;
                let pool = *session
                    .find_pool(buf.pool_id)
                    .ok_or("wl_surface::commit unknown pool")?;
                let _ = buf.format;
                let src_ptr = unsafe { pool.ptr.add(buf.offset) };
                fb.composite_shm(src_ptr, buf.stride, buf.width, buf.height, WIN_X, WIN_Y);
                session.active_buffer_id = buf.id;
                session.pending_buffer_id = 0;
                return Ok(Some((buf.width as u32, buf.height as u32)));
            }
        }
        _ => {
            // Benign destroy/release or optional requests: ignore cleanly.
        }
    }
    Ok(None)
}

// =============================================================================
// Netlink Uevent Coldplug Helper
// =============================================================================

fn drain_uevents(nl_fd: i32, total: &mut u32, saw_drm: &mut bool, saw_input: &mut bool) {
    let mut buf = [0u8; 2048];
    loop {
        let n = recvfrom(nl_fd, &mut buf, 0, core::ptr::null_mut(), core::ptr::null_mut());
        if n <= 0 {
            break;
        }
        let msg = &buf[..n as usize];
        if bytes_contains(msg, b"ACTION=add") && bytes_contains(msg, b"SEQNUM=") {
            *total += 1;
            if bytes_contains(msg, b"SUBSYSTEM=drm") {
                *saw_drm = true;
            }
            if bytes_contains(msg, b"SUBSYSTEM=input") {
                *saw_input = true;
            }
        }
    }
}

// =============================================================================
// Compositor Main Entry
// =============================================================================

struct Cleanup {
    tty_fd: i32,
    tty_graphics: bool,
    lock_fd: i32,
    listen_fd: i32,
    sig_fd: i32,
    inotify_fd: i32,
    nl_fd: i32,
    evdev_fd: i32,
    epfd: i32,
    sock_path: PathBuf,
    lock_path: PathBuf,
}

impl Cleanup {
    fn run(&mut self, fb: &mut Framebuffer, session: &mut Option<ClientSession>) {
        if let Some(ref mut s) = session {
            s.cleanup();
        }
        fb.close_preserve_scanout();
        if self.tty_fd >= 0 {
            if self.tty_graphics {
                let _ = ioctl(self.tty_fd, KDSETMODE, KD_TEXT);
                self.tty_graphics = false;
            }
            let _ = close(self.tty_fd);
            self.tty_fd = -1;
        }
        if self.evdev_fd >= 0 {
            let _ = close(self.evdev_fd);
            self.evdev_fd = -1;
        }
        if self.nl_fd >= 0 {
            let _ = close(self.nl_fd);
            self.nl_fd = -1;
        }
        if self.inotify_fd >= 0 {
            let _ = close(self.inotify_fd);
            self.inotify_fd = -1;
        }
        if self.sig_fd >= 0 {
            let _ = close(self.sig_fd);
            self.sig_fd = -1;
        }
        if self.listen_fd >= 0 {
            let _ = close(self.listen_fd);
            self.listen_fd = -1;
        }
        if self.epfd >= 0 {
            let _ = close(self.epfd);
            self.epfd = -1;
        }
        if !self.sock_path.as_bytes().is_empty() {
            let _ = unlinkat(AT_FDCWD, self.sock_path.as_cstr(), 0);
        }
        if self.lock_fd >= 0 {
            let _ = flock(self.lock_fd, LOCK_UN);
            let _ = close(self.lock_fd);
            self.lock_fd = -1;
        }
        if !self.lock_path.as_bytes().is_empty() {
            let _ = unlinkat(AT_FDCWD, self.lock_path.as_cstr(), 0);
        }
    }
}

fn epoll_add(epfd: i32, fd: i32, tag: u64) -> isize {
    let ev = EpollEvent {
        events: EPOLLIN,
        #[cfg(not(target_arch = "x86_64"))]
        _pad: 0,
        data: tag,
    };
    epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &ev)
}

#[no_mangle]
pub extern "C" fn compositor_entry(initial_sp: *const u64) -> ! {
    let (argc, argv, envp) = unsafe { parse_stack(initial_sp) };

    let mut spawn_client = true;
    let mut headless_host = false;
    let mut client_path = PathBuf::from_bytes(b"/bin/r20-wl-client").unwrap();

    unsafe {
        let mut i = 1usize;
        while i < argc {
            let arg = *argv.add(i);
            if cstr_eq(arg, b"--self-test") {
                spawn_client = true;
            } else if cstr_eq(arg, b"--no-spawn") {
                spawn_client = false;
            } else if cstr_eq(arg, b"--headless-host") {
                headless_host = true;
            } else if cstr_eq(arg, b"--client") && i + 1 < argc {
                i += 1;
                let p = cstr_bytes(*argv.add(i), 120);
                if let Some(pb) = PathBuf::from_bytes(p) {
                    client_path = pb;
                }
            }
            i += 1;
        }
    }

    let runtime_dir_bytes: &[u8] =
        unsafe { getenv(envp, b"XDG_RUNTIME_DIR=").unwrap_or(b"/tmp") };
    let runtime_dir = match PathBuf::from_bytes(runtime_dir_bytes) {
        Some(p) => p,
        None => PathBuf::from_bytes(b"/tmp").unwrap(),
    };

    let sock_path = match PathBuf::join(runtime_dir.as_bytes(), b"wayland-0") {
        Some(p) => p,
        None => {
            uprintln!("[FAIL] r20-wl-compositor: XDG_RUNTIME_DIR path too long");
            exit_group(1);
        }
    };
    let lock_path = match PathBuf::join(runtime_dir.as_bytes(), b"wayland-0.lock") {
        Some(p) => p,
        None => {
            uprintln!("[FAIL] r20-wl-compositor: lock path too long");
            exit_group(1);
        }
    };

    let mut clean = Cleanup {
        tty_fd: -1,
        tty_graphics: false,
        lock_fd: -1,
        listen_fd: -1,
        sig_fd: -1,
        inotify_fd: -1,
        nl_fd: -1,
        evdev_fd: -1,
        epfd: -1,
        sock_path,
        lock_path,
    };
    let mut fb = Framebuffer::empty();
    let mut session: Option<ClientSession> = None;

    macro_rules! fail {
        ($($arg:tt)*) => {{
            uprintln!("[FAIL] r20-wl-compositor: {}", core::format_args!($($arg)*));
            clean.run(&mut fb, &mut session);
            exit_group(1);
        }};
    }

    // 1. Ensure runtime dir exists & acquire flock(LOCK_EX|LOCK_NB) on <dir>/wayland-0.lock.
    let _ = mkdirat(AT_FDCWD, runtime_dir.as_cstr(), 0o700);
    let lfd = openat(
        AT_FDCWD,
        clean.lock_path.as_cstr(),
        O_CREAT | O_RDWR | O_CLOEXEC,
        0o600,
    );
    if lfd < 0 {
        fail!("open lock file failed (rc={})", lfd);
    }
    clean.lock_fd = lfd as i32;
    let fl_rc = flock(clean.lock_fd, LOCK_EX | LOCK_NB);
    if fl_rc < 0 {
        fail!("flock(LOCK_EX|LOCK_NB) failed (rc={})", fl_rc);
    }

    // 2. Open inotify_init1 watching <dir> BEFORE creating socket so we catch IN_CREATE.
    let ifd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if ifd < 0 {
        fail!("inotify_init1 failed (rc={})", ifd);
    }
    clean.inotify_fd = ifd as i32;
    let wd = inotify_add_watch(
        clean.inotify_fd,
        runtime_dir.as_cstr(),
        IN_CREATE | IN_DELETE | IN_MOVED_TO,
    );
    if wd < 0 {
        fail!("inotify_add_watch failed (rc={})", wd);
    }

    // 3. Bind & listen AF_UNIX SOCK_STREAM at <dir>/wayland-0.
    let _ = unlinkat(AT_FDCWD, clean.sock_path.as_cstr(), 0);
    let sfd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if sfd < 0 {
        fail!("socket(AF_UNIX) failed (rc={})", sfd);
    }
    clean.listen_fd = sfd as i32;
    let (sa_un, sa_un_len) = match SockAddrUn::from_path(clean.sock_path.as_bytes()) {
        Some(v) => v,
        None => fail!("invalid socket path"),
    };
    let brc = bind(
        clean.listen_fd,
        &sa_un as *const SockAddrUn as *const u8,
        sa_un_len,
    );
    if brc < 0 {
        fail!("bind(wayland-0) failed (rc={})", brc);
    }
    let lrc = listen(clean.listen_fd, 8);
    if lrc < 0 {
        fail!("listen(wayland-0) failed (rc={})", lrc);
    }

    // 4. Block SIGTERM|SIGINT|SIGCHLD and open signalfd4.
    let sigmask: u64 = (1u64 << (SIGINT - 1)) | (1u64 << (SIGTERM - 1)) | (1u64 << (SIGCHLD - 1));
    let mrc = rt_sigprocmask(SIG_BLOCK, &sigmask, core::ptr::null_mut());
    if mrc < 0 {
        fail!("rt_sigprocmask(SIG_BLOCK) failed (rc={})", mrc);
    }
    let sigfd = signalfd4(-1, &sigmask, SFD_NONBLOCK | SFD_CLOEXEC);
    if sigfd < 0 {
        fail!("signalfd4 failed (rc={})", sigfd);
    }
    clean.sig_fd = sigfd as i32;

    // 5. Open AF_NETLINK NETLINK_KOBJECT_UEVENT, bind group 1, read initial replayed uevents.
    let mut uevents: u32 = 0;
    let mut saw_drm_uevent = false;
    let mut saw_input_uevent = false;
    let nlfd = socket(
        AF_NETLINK,
        SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC,
        NETLINK_KOBJECT_UEVENT,
    );
    if nlfd < 0 {
        if !headless_host {
            fail!("socket(AF_NETLINK, NETLINK_KOBJECT_UEVENT) failed (rc={})", nlfd);
        }
    } else {
        clean.nl_fd = nlfd as i32;
        let sa_nl = SockAddrNl {
            nl_family: AF_NETLINK,
            nl_pad: 0,
            nl_pid: getpid() as u32,
            nl_groups: 1,
        };
        let nbrc = bind(
            clean.nl_fd,
            &sa_nl as *const SockAddrNl as *const u8,
            size_of::<SockAddrNl>(),
        );
        if nbrc < 0 {
            if !headless_host {
                fail!("bind(AF_NETLINK group=1) failed (rc={})", nbrc);
            }
            let _ = close(clean.nl_fd);
            clean.nl_fd = -1;
        } else {
            drain_uevents(
                clean.nl_fd,
                &mut uevents,
                &mut saw_drm_uevent,
                &mut saw_input_uevent,
            );
            if !headless_host && uevents == 0 {
                fail!("expected initial replayed ACTION=add uevents with SEQNUM= on netlink bind");
            }
        }
    }

    // 6. Open /dev/tty1 and switch KDSETMODE -> KD_GRAPHICS.
    let tfd = openat(AT_FDCWD, b"/dev/tty1\0", O_RDWR | O_CLOEXEC, 0);
    if tfd < 0 {
        if !headless_host {
            fail!("open /dev/tty1 failed (rc={})", tfd);
        }
    } else {
        clean.tty_fd = tfd as i32;
        let kd_rc = ioctl(clean.tty_fd, KDSETMODE, KD_GRAPHICS);
        if kd_rc < 0 {
            if !headless_host {
                fail!("ioctl(/dev/tty1, KDSETMODE, KD_GRAPHICS) failed (rc={})", kd_rc);
            }
        } else {
            clean.tty_graphics = true;
        }
    }

    // 7. Open /dev/dri/card0 (real DRM/KMS dumb buffer + modeset) or software fallback on host.
    if let Err(err) = fb.init_real_drm() {
        if !headless_host {
            fail!("{}", err);
        }
        if let Err(sw_err) = fb.init_software_fallback() {
            fail!("{}", sw_err);
        }
    }

    // 8. Open /dev/input/event0 (non-blocking) for seat input.
    let efd = openat(
        AT_FDCWD,
        b"/dev/input/event0\0",
        O_RDONLY | O_NONBLOCK | O_CLOEXEC,
        0,
    );
    if efd < 0 {
        if !headless_host {
            fail!("open /dev/input/event0 failed (rc={})", efd);
        }
    } else {
        clean.evdev_fd = efd as i32;
    }

    // 9. Create epoll and register all active FDs.
    let epfd = epoll_create1(EPOLL_CLOEXEC);
    if epfd < 0 {
        fail!("epoll_create1 failed (rc={})", epfd);
    }
    clean.epfd = epfd as i32;

    if epoll_add(clean.epfd, clean.listen_fd, TAG_LISTEN) < 0 {
        fail!("epoll_ctl add listen_fd failed");
    }
    if epoll_add(clean.epfd, clean.sig_fd, TAG_SIGNAL) < 0 {
        fail!("epoll_ctl add sig_fd failed");
    }
    if clean.inotify_fd >= 0 && epoll_add(clean.epfd, clean.inotify_fd, TAG_INOTIFY) < 0 {
        fail!("epoll_ctl add inotify_fd failed");
    }
    if fb.drm_fd >= 0 && epoll_add(clean.epfd, fb.drm_fd, TAG_DRM) < 0 {
        fail!("epoll_ctl add drm_fd failed");
    }
    if clean.evdev_fd >= 0 && epoll_add(clean.epfd, clean.evdev_fd, TAG_EVDEV) < 0 {
        fail!("epoll_ctl add evdev_fd failed");
    }
    if clean.nl_fd >= 0 && epoll_add(clean.epfd, clean.nl_fd, TAG_NETLINK) < 0 {
        fail!("epoll_ctl add nl_fd failed");
    }

    uprintln!(
        "[r20-wl-compositor] arch={} drm={} crtc={} plane={} uevents={} (drm={} input={})",
        arch_name(),
        if fb.is_real_drm { "card0" } else { "headless-host" },
        fb.crtc_id,
        fb.plane_id,
        uevents,
        saw_drm_uevent as u8,
        saw_input_uevent as u8,
    );

    // 10. Spawn client via fork + execve when in --self-test mode.
    let mut child_pid: i32 = -1;
    if spawn_client {
        let pid = fork_via_clone();
        if pid < 0 {
            fail!("fork_via_clone failed (rc={})", pid);
        }
        if pid == 0 {
            // Child process: unblock signals and execve the Wayland client.
            let zero_mask: u64 = 0;
            let _ = rt_sigprocmask(SIG_SETMASK, &zero_mask, core::ptr::null_mut());
            let c_argv: [*const u8; 2] = [client_path.as_cstr().as_ptr(), core::ptr::null()];
            let erc = execve(client_path.as_cstr().as_ptr(), c_argv.as_ptr(), envp);
            uprintln!(
                "[FAIL] r20-wl-compositor child execve failed (rc={})",
                erc
            );
            exit_group(127);
        }
        child_pid = pid as i32;
    }

    // 11. Single epoll event loop multiplexing listen, client, DRM, evdev, signalfd, netlink, inotify.
    let mut non_zero_px: u64 = 0;
    let mut fb_crc: u64 = 0;
    let mut flip_seq: u32 = 0;
    let mut flip_pending = false;
    let mut frame_presented = false;
    let mut client_closed = false;
    let mut child_sigchld = false;
    let mut inotify_events: u32 = 0;
    let mut accepted_peer_pid: i32 = 0;
    let mut composited_px_ok = false;

    let mut events = [EpollEvent::default(); 16];
    let mut payload_buf = [0u8; 512];

    for _iter in 0..100 {
        let n = epoll_pwait(clean.epfd, &mut events, 150);
        if n < 0 {
            if -n == EINTR {
                continue;
            }
            fail!("epoll_pwait failed (rc={})", n);
        }
        for idx in 0..(n as usize) {
            let tag = { events[idx].data };
            match tag {
                TAG_LISTEN => {
                    let cfd = accept(clean.listen_fd, core::ptr::null_mut(), core::ptr::null_mut());
                    if cfd >= 0 {
                        let cfd = cfd as i32;
                        set_nonblock(cfd);
                        // Verify SO_PEERCRED on accepted Unix socket.
                        let mut cred = UCred::default();
                        let mut cred_len = size_of::<UCred>() as u32;
                        let grc = getsockopt(
                            cfd,
                            SOL_SOCKET,
                            SO_PEERCRED,
                            &mut cred as *mut UCred as *mut u8,
                            &mut cred_len,
                        );
                        if grc < 0 || cred_len < size_of::<UCred>() as u32 || cred.pid <= 0 {
                            let _ = close(cfd);
                            fail!(
                                "SO_PEERCRED verification failed (rc={} len={} pid={})",
                                grc,
                                cred_len,
                                cred.pid
                            );
                        }
                        if epoll_add(clean.epfd, cfd, TAG_CLIENT) < 0 {
                            let _ = close(cfd);
                            fail!("epoll_ctl add client_fd failed");
                        }
                        let sess = ClientSession::new(cfd, cred.pid);
                        accepted_peer_pid = sess.peer_pid;
                        session = Some(sess);
                    }
                }
                TAG_CLIENT => {
                    let mut remove_client = false;
                    if let Some(ref mut sess) = session {
                        loop {
                            match sess.conn.recv_once(MSG_DONTWAIT) {
                                Ok(0) => {
                                    remove_client = true;
                                    break;
                                }
                                Ok(_) => {
                                    while let Some((oid, op, plen)) =
                                        sess.conn.next_msg(&mut payload_buf)
                                    {
                                        match handle_wayland_request(
                                            sess,
                                            &mut fb,
                                            oid,
                                            op,
                                            &payload_buf[..plen],
                                        ) {
                                            Ok(Some((cw, ch))) => {
                                                let (nz, crc) = fb.compute_stats();
                                                non_zero_px = nz;
                                                fb_crc = crc;
                                                // Verify client's rendered SHM window pixels landed in FB at (WIN_X, WIN_Y).
                                                let bg_px = fb.sample_pixel(0, 0);
                                                let win_px = fb.sample_pixel(WIN_X + 10, WIN_Y + 10);
                                                composited_px_ok =
                                                    (win_px & 0x00FF_FFFF) != 0 && win_px != bg_px;
                                                if let Err(e) = fb.flush_and_page_flip(cw, ch) {
                                                    fail!("{}", e);
                                                }
                                                if fb.is_real_drm {
                                                    flip_pending = true;
                                                } else {
                                                    flip_seq = flip_seq.wrapping_add(1);
                                                    frame_presented = true;
                                                    sess.send_presentation_events();
                                                }
                                            }
                                            Ok(None) => {}
                                            Err(e) => {
                                                fail!("Wayland protocol error: {}", e);
                                            }
                                        }
                                    }
                                }
                                Err(e) if e == EAGAIN => break,
                                Err(e) if e == EINTR => continue,
                                Err(_) => {
                                    remove_client = true;
                                    break;
                                }
                            }
                        }
                    }
                    if remove_client {
                        if let Some(ref mut sess) = session {
                            let _ = epoll_ctl(clean.epfd, EPOLL_CTL_DEL, sess.conn.fd, core::ptr::null());
                            sess.cleanup();
                        }
                        session = None;
                        client_closed = true;
                    }
                }
                TAG_DRM => {
                    let mut ev_bytes = [0u8; 64];
                    let r = read(fb.drm_fd, &mut ev_bytes);
                    if r >= size_of::<DrmEventVblank>() as isize {
                        let ev = unsafe {
                            core::ptr::read_unaligned(ev_bytes.as_ptr() as *const DrmEventVblank)
                        };
                        if ev.length == size_of::<DrmEventVblank>() as u32
                            && (ev.kind == DRM_EVENT_FLIP_COMPLETE || ev.kind == DRM_EVENT_VBLANK)
                        {
                            flip_seq = ev.sequence;
                            if flip_pending {
                                flip_pending = false;
                                frame_presented = true;
                                if let Some(ref mut sess) = session {
                                    sess.send_presentation_events();
                                }
                            }
                        }
                    }
                }
                TAG_EVDEV => {
                    let mut ev_buf = [0u8; size_of::<InputEvent>() * 4];
                    let _ = read(clean.evdev_fd, &mut ev_buf);
                }
                TAG_NETLINK => {
                    drain_uevents(
                        clean.nl_fd,
                        &mut uevents,
                        &mut saw_drm_uevent,
                        &mut saw_input_uevent,
                    );
                }
                TAG_INOTIFY => {
                    let mut ibuf = [0u8; 256];
                    let r = read(clean.inotify_fd, &mut ibuf);
                    if r > 0 {
                        inotify_events += 1;
                    }
                }
                TAG_SIGNAL => {
                    let mut si = SignalfdSiginfo::default();
                    let sbytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            &mut si as *mut SignalfdSiginfo as *mut u8,
                            size_of::<SignalfdSiginfo>(),
                        )
                    };
                    if read(clean.sig_fd, sbytes) == size_of::<SignalfdSiginfo>() as isize {
                        if si.ssi_signo == SIGCHLD {
                            child_sigchld = true;
                        } else if si.ssi_signo == SIGINT || si.ssi_signo == SIGTERM {
                            fail!("interrupted by signal {}", si.ssi_signo);
                        }
                    }
                }
                _ => {}
            }
        }

        if frame_presented && (client_closed || child_sigchld) {
            break;
        }
        if child_sigchld && !frame_presented && !flip_pending {
            // Child exited before completing Wayland frame presentation.
            break;
        }
    }

    // 12. Reap spawned child via wait4.
    let mut client_rc: i32 = 0;
    if child_pid > 0 {
        let mut status: i32 = 0;
        let mut wrc = wait4(child_pid, &mut status, 0);
        while wrc == -EINTR {
            wrc = wait4(child_pid, &mut status, 0);
        }
        if wrc < 0 {
            fail!("wait4(pid={}) failed (rc={})", child_pid, wrc);
        }
        client_rc = if (status & 0x7f) == 0 {
            (status >> 8) & 0xff
        } else {
            128 + (status & 0x7f)
        };
    }

    let _ = inotify_events;

    // 13. Restore /dev/tty1 KD_TEXT and cleanup locks/sockets (preserving DRM scanout frame).
    clean.run(&mut fb, &mut session);

    if !frame_presented {
        uprintln!(
            "[FAIL] r20-wl-compositor: frame never presented (flip_pending={} client_rc={})",
            flip_pending as u8,
            client_rc
        );
        exit_group(1);
    }
    if non_zero_px == 0 || !composited_px_ok {
        uprintln!(
            "[FAIL] r20-wl-compositor: framebuffer verification failed (non_zero_px={} composited_ok={})",
            non_zero_px,
            composited_px_ok as u8
        );
        exit_group(1);
    }
    if accepted_peer_pid <= 0 {
        uprintln!("[FAIL] r20-wl-compositor: invalid accepted SO_PEERCRED pid={}", accepted_peer_pid);
        exit_group(1);
    }
    if client_rc != 0 {
        uprintln!(
            "[FAIL] r20-wl-compositor: client exited with rc={}",
            client_rc
        );
        exit_group(1);
    }

    uprintln!(
        "R20_WAYLAND_DESKTOP_OK compositor_fb={}x{} non_zero_px={} fb_crc={:016x} flip_seq={} uevents={} client_rc={}",
        FB_WIDTH,
        FB_HEIGHT,
        non_zero_px,
        fb_crc,
        flip_seq,
        uevents,
        client_rc
    );
    exit_group(0)
}
