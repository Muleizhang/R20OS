//! `r20-wl-client`: Zero-libc pure-Rust 4-arch authentic binary Wayland Wire Protocol Client.
//!
//! Connects to `$XDG_RUNTIME_DIR/wayland-0` (default `/tmp/wayland-0`), discovers and binds
//! `wl_compositor`, `wl_shm`, `xdg_wm_base`, and `wl_seat` (+ `wl_seat::get_keyboard`),
//! allocates a 320x200 XR24 window buffer via `memfd_create` + `ftruncate` + `mmap(MAP_SHARED)`,
//! paints a colorful desktop window (white border, gold titlebar, crisp teal client area),
//! passes the `memfd` via `sendmsg` `SCM_RIGHTS`, completes the `xdg_surface::configure` ->
//! `ack_configure` -> `attach`/`damage`/`frame`/`commit` lifecycle, waits for both
//! `wl_callback::done` and `wl_keyboard::key`, prints `R20_WL_CLIENT_OK`, and exits 0.

#![no_std]
#![no_main]

use r20_wayland::sys::*;
use r20_wayland::wire::*;
use r20_wayland::{r20_wayland_entry, uprintln};

r20_wayland_entry!(client_entry, "r20-wl-client");

const WIN_W: u32 = 320;
const WIN_H: u32 = 200;
const WIN_STRIDE: u32 = WIN_W * 4;
const WIN_SIZE: usize = (WIN_STRIDE * WIN_H) as usize;

// Client-allocated Wayland object IDs (ID 1 is pre-allocated wl_display).
const ID_REGISTRY: u32 = 2;
const ID_SYNC_CB: u32 = 3;
const ID_COMPOSITOR: u32 = 4;
const ID_SHM: u32 = 5;
const ID_XDG_WM_BASE: u32 = 6;
const ID_SEAT: u32 = 7;
const ID_KEYBOARD: u32 = 8;
const ID_SHM_POOL: u32 = 9;
const ID_BUFFER: u32 = 10;
const ID_SURFACE: u32 = 11;
const ID_XDG_SURFACE: u32 = 12;
const ID_XDG_TOPLEVEL: u32 = 13;
const ID_FRAME_CB: u32 = 14;

/// Paint the 320x200 XR24 Wayland window:
/// - Crisp white 3px outer border (`0xFFFFFFFF`)
/// - Gold titlebar (`0xFFFFC840`) with subtle window buttons & bottom separator
/// - Crisp teal client area (`0xFF28B496`) with a bright white/gold accent bar
fn paint_window(ptr: *mut u8) {
    let w = WIN_W as usize;
    let h = WIN_H as usize;
    let pixels = unsafe { core::slice::from_raw_parts_mut(ptr as *mut u32, w * h) };

    for y in 0..h {
        let row = &mut pixels[y * w..(y + 1) * w];
        for x in 0..w {
            let color = if x < 3 || x >= w - 3 || y < 3 || y >= h - 3 {
                // Crisp white window border
                0xFFFF_FFFF
            } else if y < 34 {
                // Gold titlebar
                if y == 33 {
                    0xFFD4_9E20
                } else if y >= 12 && y <= 22 && x >= w - 24 && x <= w - 14 {
                    // Close button accent (coral red)
                    0xFFE0_4848
                } else if y >= 12 && y <= 22 && x >= w - 42 && x <= w - 32 {
                    // Maximize button accent (emerald)
                    0xFF38_B868
                } else {
                    0xFFFF_C840
                }
            } else {
                // Crisp teal client area with a centered geometric inner panel accent
                if y >= 86 && y <= 146 && x >= 44 && x < w - 44 {
                    if y == 86 || y == 146 || x == 44 || x == w - 45 {
                        0xFFFF_FFFF
                    } else if y < 102 {
                        0xFFFF_C840
                    } else {
                        0xFF1F_9A80
                    }
                } else {
                    0xFF28_B496
                }
            };
            row[x] = color;
        }
    }
}

struct Globals {
    compositor_name: u32,
    compositor_ver: u32,
    shm_name: u32,
    shm_ver: u32,
    xdg_name: u32,
    xdg_ver: u32,
    seat_name: u32,
    seat_ver: u32,
}

impl Globals {
    const EMPTY: Self = Self {
        compositor_name: 0,
        compositor_ver: 0,
        shm_name: 0,
        shm_ver: 0,
        xdg_name: 0,
        xdg_ver: 0,
        seat_name: 0,
        seat_ver: 0,
    };

    fn all_found(&self) -> bool {
        self.compositor_name != 0
            && self.shm_name != 0
            && self.xdg_name != 0
            && self.seat_name != 0
    }
}

fn recv_more(conn: &mut WireConn) -> Result<(), &'static str> {
    for _ in 0..200 {
        match conn.recv_once(0) {
            Ok(0) => return Err("compositor closed connection unexpectedly"),
            Ok(_) => return Ok(()),
            Err(e) if e == EINTR => continue,
            Err(e) if e == EAGAIN => {
                sleep_ms(10);
                continue;
            }
            Err(_) => return Err("recvmsg from compositor failed"),
        }
    }
    Err("timed out waiting for compositor event")
}

#[no_mangle]
pub extern "C" fn client_entry(initial_sp: *const u64) -> ! {
    let (_argc, _argv, envp) = unsafe { parse_stack(initial_sp) };
    let runtime_dir: &[u8] = unsafe { getenv(envp, b"XDG_RUNTIME_DIR=").unwrap_or(b"/tmp") };
    let sock_path = match PathBuf::join(runtime_dir, b"wayland-0") {
        Some(p) => p,
        None => {
            uprintln!("[FAIL] r20-wl-client: socket path too long");
            exit_group(1);
        }
    };

    // 1. Connect to <dir>/wayland-0 via AF_UNIX SOCK_STREAM.
    let sfd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if sfd < 0 {
        uprintln!("[FAIL] r20-wl-client: socket(AF_UNIX) failed (rc={})", sfd);
        exit_group(1);
    }
    let sfd = sfd as i32;
    let (sa, sa_len) = match SockAddrUn::from_path(sock_path.as_bytes()) {
        Some(v) => v,
        None => {
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client: invalid socket path");
            exit_group(1);
        }
    };

    let mut connected = false;
    for _ in 0..50 {
        let rc = connect(sfd, &sa as *const SockAddrUn as *const u8, sa_len);
        if rc == 0 {
            connected = true;
            break;
        }
        sleep_ms(20);
    }
    if !connected {
        let _ = close(sfd);
        uprintln!("[FAIL] r20-wl-client: connect(wayland-0) failed");
        exit_group(1);
    }

    let mut conn = WireConn::new(sfd);
    let mut payload_buf = [0u8; 512];

    // 2. Send wl_display::get_registry(2) + wl_display::sync(3).
    {
        let mut reg = WlMsgBuilder::new(WL_DISPLAY_ID, WL_DISPLAY_GET_REGISTRY);
        reg.put_u32(ID_REGISTRY);
        if conn.send(reg.finish()) < 0 {
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client: send get_registry failed");
            exit_group(1);
        }

        let mut sync = WlMsgBuilder::new(WL_DISPLAY_ID, WL_DISPLAY_SYNC);
        sync.put_u32(ID_SYNC_CB);
        if conn.send(sync.finish()) < 0 {
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client: send sync failed");
            exit_group(1);
        }
    }

    // 3. Receive globals + sync wl_callback::done.
    let mut globals = Globals::EMPTY;
    let mut sync_done = false;
    while !sync_done {
        if let Some((oid, op, plen)) = conn.next_msg(&mut payload_buf) {
            let mut rd = WlReader::new(&payload_buf[..plen]);
            if oid == ID_REGISTRY && op == WL_REGISTRY_GLOBAL {
                if let (Some(name), Some(iface), Some(ver)) =
                    (rd.get_u32(), rd.get_str(), rd.get_u32())
                {
                    if iface == b"wl_compositor" {
                        globals.compositor_name = name;
                        globals.compositor_ver = ver.min(4);
                    } else if iface == b"wl_shm" {
                        globals.shm_name = name;
                        globals.shm_ver = ver.min(1);
                    } else if iface == b"xdg_wm_base" {
                        globals.xdg_name = name;
                        globals.xdg_ver = ver.min(2);
                    } else if iface == b"wl_seat" {
                        globals.seat_name = name;
                        globals.seat_ver = ver.min(7);
                    }
                }
            } else if oid == ID_SYNC_CB && op == WL_CALLBACK_DONE {
                sync_done = true;
            }
        } else if let Err(e) = recv_more(&mut conn) {
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client: {}", e);
            exit_group(1);
        }
    }

    if !globals.all_found() {
        let _ = close(sfd);
        uprintln!("[FAIL] r20-wl-client: missing required Wayland globals");
        exit_group(1);
    }

    // 4. Bind all 4 globals + wl_seat::get_keyboard.
    let binds: &[(u32, &[u8], u32, u32)] = &[
        (
            globals.compositor_name,
            b"wl_compositor",
            globals.compositor_ver,
            ID_COMPOSITOR,
        ),
        (globals.shm_name, b"wl_shm", globals.shm_ver, ID_SHM),
        (
            globals.xdg_name,
            b"xdg_wm_base",
            globals.xdg_ver,
            ID_XDG_WM_BASE,
        ),
        (globals.seat_name, b"wl_seat", globals.seat_ver, ID_SEAT),
    ];
    for &(name, iface, ver, new_id) in binds {
        let mut m = WlMsgBuilder::new(ID_REGISTRY, WL_REGISTRY_BIND);
        m.put_u32(name).put_str(iface).put_u32(ver).put_u32(new_id);
        if conn.send(m.finish()) < 0 {
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client: wl_registry::bind failed");
            exit_group(1);
        }
    }
    {
        let mut kb = WlMsgBuilder::new(ID_SEAT, WL_SEAT_GET_KEYBOARD);
        kb.put_u32(ID_KEYBOARD);
        if conn.send(kb.finish()) < 0 {
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client: wl_seat::get_keyboard failed");
            exit_group(1);
        }
    }

    // 5. Allocate 320x200 XR24 window buffer via memfd_create + ftruncate + mmap(MAP_SHARED).
    let mfd = memfd_create(b"r20-wl-window\0", MFD_CLOEXEC);
    if mfd < 0 {
        let _ = close(sfd);
        uprintln!("[FAIL] r20-wl-client: memfd_create failed (rc={})", mfd);
        exit_group(1);
    }
    let mfd = mfd as i32;
    if ftruncate(mfd, WIN_SIZE as i64) < 0 {
        let _ = close(mfd);
        let _ = close(sfd);
        uprintln!("[FAIL] r20-wl-client: ftruncate(memfd) failed");
        exit_group(1);
    }
    let map = mmap(0, WIN_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    if map < 0 || (map as usize) == usize::MAX {
        let _ = close(mfd);
        let _ = close(sfd);
        uprintln!("[FAIL] r20-wl-client: mmap(memfd) failed (rc={})", map);
        exit_group(1);
    }
    let shm_ptr = map as *mut u8;
    paint_window(shm_ptr);

    // 6. Send wl_shm::create_pool passing memfd via sendmsg SCM_RIGHTS!
    {
        let mut pool = WlMsgBuilder::new(ID_SHM, WL_SHM_CREATE_POOL);
        pool.put_u32(ID_SHM_POOL).put_i32(WIN_SIZE as i32);
        if conn.send_with_fd(pool.finish(), mfd) < 0 {
            let _ = munmap(shm_ptr as usize, WIN_SIZE);
            let _ = close(mfd);
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client: sendmsg wl_shm::create_pool SCM_RIGHTS failed");
            exit_group(1);
        }
    }

    // 7. Create wl_buffer, wl_surface, xdg_surface, xdg_toplevel.
    {
        let mut buf = WlMsgBuilder::new(ID_SHM_POOL, WL_SHM_POOL_CREATE_BUFFER);
        buf.put_u32(ID_BUFFER)
            .put_i32(0)
            .put_i32(WIN_W as i32)
            .put_i32(WIN_H as i32)
            .put_i32(WIN_STRIDE as i32)
            .put_u32(WL_SHM_FORMAT_XRGB8888);
        let _ = conn.send(buf.finish());

        let mut surf = WlMsgBuilder::new(ID_COMPOSITOR, WL_COMPOSITOR_CREATE_SURFACE);
        surf.put_u32(ID_SURFACE);
        let _ = conn.send(surf.finish());

        let mut xsurf = WlMsgBuilder::new(ID_XDG_WM_BASE, XDG_WM_BASE_GET_XDG_SURFACE);
        xsurf.put_u32(ID_XDG_SURFACE).put_u32(ID_SURFACE);
        let _ = conn.send(xsurf.finish());

        let mut top = WlMsgBuilder::new(ID_XDG_SURFACE, XDG_SURFACE_GET_TOPLEVEL);
        top.put_u32(ID_XDG_TOPLEVEL);
        let _ = conn.send(top.finish());

        let mut title = WlMsgBuilder::new(ID_XDG_TOPLEVEL, XDG_TOPLEVEL_SET_TITLE);
        title.put_str(b"R20 Wayland Desktop");
        let _ = conn.send(title.finish());

        let mut init_commit = WlMsgBuilder::new(ID_SURFACE, WL_SURFACE_COMMIT);
        let _ = conn.send(init_commit.finish());
    }

    // 8. Wait for xdg_surface::configure -> send ack_configure.
    let mut configure_serial: Option<u32> = None;
    let mut got_toplevel_cfg = false;
    while configure_serial.is_none() {
        if let Some((oid, op, plen)) = conn.next_msg(&mut payload_buf) {
            let mut rd = WlReader::new(&payload_buf[..plen]);
            if oid == ID_XDG_TOPLEVEL && op == XDG_TOPLEVEL_CONFIGURE {
                got_toplevel_cfg = true;
            } else if oid == ID_XDG_SURFACE && op == XDG_SURFACE_CONFIGURE {
                configure_serial = rd.get_u32();
            } else if oid == ID_XDG_WM_BASE && op == XDG_WM_BASE_PING {
                if let Some(serial) = rd.get_u32() {
                    let mut pong = WlMsgBuilder::new(ID_XDG_WM_BASE, XDG_WM_BASE_PONG);
                    pong.put_u32(serial);
                    let _ = conn.send(pong.finish());
                }
            }
        } else if let Err(e) = recv_more(&mut conn) {
            let _ = munmap(shm_ptr as usize, WIN_SIZE);
            let _ = close(mfd);
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client (configure): {}", e);
            exit_group(1);
        }
    }
    let _ = got_toplevel_cfg;

    {
        let mut ack = WlMsgBuilder::new(ID_XDG_SURFACE, XDG_SURFACE_ACK_CONFIGURE);
        ack.put_u32(configure_serial.unwrap());
        let _ = conn.send(ack.finish());

        // 9. Send wl_surface::attach, damage, frame, commit.
        let mut attach = WlMsgBuilder::new(ID_SURFACE, WL_SURFACE_ATTACH);
        attach.put_u32(ID_BUFFER).put_i32(0).put_i32(0);
        let _ = conn.send(attach.finish());

        let mut damage = WlMsgBuilder::new(ID_SURFACE, WL_SURFACE_DAMAGE);
        damage
            .put_i32(0)
            .put_i32(0)
            .put_i32(WIN_W as i32)
            .put_i32(WIN_H as i32);
        let _ = conn.send(damage.finish());

        let mut frame = WlMsgBuilder::new(ID_SURFACE, WL_SURFACE_FRAME);
        frame.put_u32(ID_FRAME_CB);
        let _ = conn.send(frame.finish());

        let mut commit = WlMsgBuilder::new(ID_SURFACE, WL_SURFACE_COMMIT);
        let _ = conn.send(commit.finish());
    }

    // 10. Wait for BOTH wl_callback::done (frame presented!) AND wl_keyboard::key event!
    let mut got_frame_done = false;
    let mut got_key_event = false;
    let mut rx_key_code: u32 = 0;

    while !got_frame_done || !got_key_event {
        if let Some((oid, op, plen)) = conn.next_msg(&mut payload_buf) {
            let mut rd = WlReader::new(&payload_buf[..plen]);
            if oid == ID_FRAME_CB && op == WL_CALLBACK_DONE {
                got_frame_done = true;
            } else if oid == ID_KEYBOARD && op == WL_KEYBOARD_KEY {
                let _serial = rd.get_u32();
                let _time = rd.get_u32();
                if let Some(key) = rd.get_u32() {
                    rx_key_code = key;
                }
                let _state = rd.get_u32();
                got_key_event = true;
            } else if oid == ID_XDG_WM_BASE && op == XDG_WM_BASE_PING {
                if let Some(serial) = rd.get_u32() {
                    let mut pong = WlMsgBuilder::new(ID_XDG_WM_BASE, XDG_WM_BASE_PONG);
                    pong.put_u32(serial);
                    let _ = conn.send(pong.finish());
                }
            }
        } else if let Err(e) = recv_more(&mut conn) {
            let _ = munmap(shm_ptr as usize, WIN_SIZE);
            let _ = close(mfd);
            let _ = close(sfd);
            uprintln!("[FAIL] r20-wl-client (present/key): {}", e);
            exit_group(1);
        }
    }

    let _ = munmap(shm_ptr as usize, WIN_SIZE);
    let _ = close(mfd);
    let _ = close(sfd);

    uprintln!("R20_WL_CLIENT_OK key={}", rx_key_code);
    exit_group(0)
}
