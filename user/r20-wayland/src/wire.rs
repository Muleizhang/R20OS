//! Authentic Binary Wayland Wire Protocol framing, encoding, decoding, and
//! `AF_UNIX` `sendmsg`/`recvmsg` `SCM_RIGHTS` transport.
//!
//! Wire format:
//!   word 0 (`u32`): `object_id`
//!   word 1 (`u32`): `(size_bytes << 16) | opcode`
//!   payload (`size_bytes - 8` bytes, 4-byte aligned, little-endian)
//!   file descriptors passed out-of-band via `SCM_RIGHTS` ancillary control data.

#![allow(dead_code)]

use core::mem::size_of;

use crate::sys::{
    cmsg_align, cmsg_space, recvmsg, sendmsg, CmsgHdr, IoVec, MsgHdr, EAGAIN, EINTR,
    MSG_CMSG_CLOEXEC, MSG_NOSIGNAL, SCM_RIGHTS, SOL_SOCKET,
};

// =============================================================================
// Standard Wayland & xdg-shell Object IDs, Opcodes, and Enum Constants
// =============================================================================

pub const WL_DISPLAY_ID: u32 = 1;

// wl_display requests (client -> server)
pub const WL_DISPLAY_SYNC: u16 = 0;
pub const WL_DISPLAY_GET_REGISTRY: u16 = 1;
// wl_display events (server -> client)
pub const WL_DISPLAY_ERROR: u16 = 0;
pub const WL_DISPLAY_DELETE_ID: u16 = 1;

// wl_registry requests / events
pub const WL_REGISTRY_BIND: u16 = 0;
pub const WL_REGISTRY_GLOBAL: u16 = 0;
pub const WL_REGISTRY_GLOBAL_REMOVE: u16 = 1;

// wl_callback events
pub const WL_CALLBACK_DONE: u16 = 0;

// wl_compositor requests
pub const WL_COMPOSITOR_CREATE_SURFACE: u16 = 0;

// wl_shm requests / events / formats
pub const WL_SHM_CREATE_POOL: u16 = 0;
pub const WL_SHM_FORMAT: u16 = 0;
pub const WL_SHM_FORMAT_ARGB8888: u32 = 0;
pub const WL_SHM_FORMAT_XRGB8888: u32 = 1;

// wl_shm_pool requests
pub const WL_SHM_POOL_CREATE_BUFFER: u16 = 0;
pub const WL_SHM_POOL_DESTROY: u16 = 1;
pub const WL_SHM_POOL_RESIZE: u16 = 2;

// wl_buffer requests / events
pub const WL_BUFFER_DESTROY: u16 = 0;
pub const WL_BUFFER_RELEASE: u16 = 0;

// wl_surface requests
pub const WL_SURFACE_DESTROY: u16 = 0;
pub const WL_SURFACE_ATTACH: u16 = 1;
pub const WL_SURFACE_DAMAGE: u16 = 2;
pub const WL_SURFACE_FRAME: u16 = 3;
pub const WL_SURFACE_COMMIT: u16 = 6;

// xdg_wm_base requests / events
pub const XDG_WM_BASE_DESTROY: u16 = 0;
pub const XDG_WM_BASE_GET_XDG_SURFACE: u16 = 2;
pub const XDG_WM_BASE_PONG: u16 = 3;
pub const XDG_WM_BASE_PING: u16 = 0;

// xdg_surface requests / events
pub const XDG_SURFACE_DESTROY: u16 = 0;
pub const XDG_SURFACE_GET_TOPLEVEL: u16 = 1;
pub const XDG_SURFACE_ACK_CONFIGURE: u16 = 4;
pub const XDG_SURFACE_CONFIGURE: u16 = 0;

// xdg_toplevel requests / events / states
pub const XDG_TOPLEVEL_DESTROY: u16 = 0;
pub const XDG_TOPLEVEL_SET_TITLE: u16 = 2;
pub const XDG_TOPLEVEL_CONFIGURE: u16 = 0;
pub const XDG_TOPLEVEL_CLOSE: u16 = 1;
pub const XDG_TOPLEVEL_STATE_ACTIVATED: u32 = 4;

// wl_seat requests / events / capabilities
pub const WL_SEAT_GET_POINTER: u16 = 0;
pub const WL_SEAT_GET_KEYBOARD: u16 = 1;
pub const WL_SEAT_RELEASE: u16 = 3;
pub const WL_SEAT_CAPABILITIES: u16 = 0;
pub const WL_SEAT_NAME: u16 = 1;
pub const WL_SEAT_CAPABILITY_POINTER: u32 = 1;
pub const WL_SEAT_CAPABILITY_KEYBOARD: u32 = 2;

// wl_keyboard requests / events
pub const WL_KEYBOARD_RELEASE: u16 = 0;
pub const WL_KEYBOARD_ENTER: u16 = 1;
pub const WL_KEYBOARD_LEAVE: u16 = 2;
pub const WL_KEYBOARD_KEY: u16 = 3;
pub const WL_KEYBOARD_KEY_STATE_RELEASED: u32 = 0;
pub const WL_KEYBOARD_KEY_STATE_PRESSED: u32 = 1;

// Linux evdev key code for Enter
pub const KEY_ENTER: u32 = 28;

// =============================================================================
// Wire Message Builder (zero-alloc fixed buffer)
// =============================================================================

pub struct WlMsgBuilder {
    buf: [u8; 512],
    len: usize,
}

impl WlMsgBuilder {
    pub fn new(obj_id: u32, opcode: u16) -> Self {
        let mut b = Self {
            buf: [0u8; 512],
            len: 8,
        };
        b.buf[0..4].copy_from_slice(&obj_id.to_le_bytes());
        // Size patched in finish(); store opcode now.
        b.buf[4..8].copy_from_slice(&(opcode as u32).to_le_bytes());
        b
    }

    pub fn put_u32(&mut self, v: u32) -> &mut Self {
        if self.len + 4 <= self.buf.len() {
            self.buf[self.len..self.len + 4].copy_from_slice(&v.to_le_bytes());
            self.len += 4;
        }
        self
    }

    pub fn put_i32(&mut self, v: i32) -> &mut Self {
        self.put_u32(v as u32)
    }

    /// Encode a Wayland `string`: `u32(bytes.len() + 1)` + bytes + NUL + 4-byte zero padding.
    pub fn put_str(&mut self, s: &[u8]) -> &mut Self {
        let slen = s.len() + 1;
        let padded = (slen + 3) & !3;
        if self.len + 4 + padded <= self.buf.len() {
            self.put_u32(slen as u32);
            self.buf[self.len..self.len + s.len()].copy_from_slice(s);
            for i in s.len()..padded {
                self.buf[self.len + i] = 0;
            }
            self.len += padded;
        }
        self
    }

    /// Encode a Wayland `array`: `u32(bytes.len())` + bytes + 4-byte zero padding.
    pub fn put_array(&mut self, data: &[u8]) -> &mut Self {
        let padded = (data.len() + 3) & !3;
        if self.len + 4 + padded <= self.buf.len() {
            self.put_u32(data.len() as u32);
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            for i in data.len()..padded {
                self.buf[self.len + i] = 0;
            }
            self.len += padded;
        }
        self
    }

    pub fn finish(&mut self) -> &[u8] {
        let opcode = u32::from_le_bytes([self.buf[4], self.buf[5], self.buf[6], self.buf[7]]) & 0xFFFF;
        let word1 = ((self.len as u32) << 16) | opcode;
        self.buf[4..8].copy_from_slice(&word1.to_le_bytes());
        &self.buf[..self.len]
    }
}

// =============================================================================
// Wire Payload Reader
// =============================================================================

pub struct WlReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WlReader<'a> {
    pub fn new(payload: &'a [u8]) -> Self {
        Self {
            data: payload,
            pos: 0,
        }
    }

    pub fn get_u32(&mut self) -> Option<u32> {
        if self.pos + 4 > self.data.len() {
            return None;
        }
        let v = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Some(v)
    }

    pub fn get_i32(&mut self) -> Option<i32> {
        self.get_u32().map(|v| v as i32)
    }

    /// Decode a Wayland `string` returning the bytes WITHOUT trailing NUL.
    pub fn get_str(&mut self) -> Option<&'a [u8]> {
        let slen = self.get_u32()? as usize;
        if slen == 0 {
            return Some(&[]);
        }
        let padded = (slen + 3) & !3;
        if self.pos + padded > self.data.len() {
            return None;
        }
        let raw = &self.data[self.pos..self.pos + slen];
        self.pos += padded;
        let end = if raw[slen - 1] == 0 { slen - 1 } else { slen };
        Some(&raw[..end])
    }

    /// Decode a Wayland `array` returning raw slice bytes.
    pub fn get_array(&mut self) -> Option<&'a [u8]> {
        let alen = self.get_u32()? as usize;
        let padded = (alen + 3) & !3;
        if self.pos + padded > self.data.len() {
            return None;
        }
        let raw = &self.data[self.pos..self.pos + alen];
        self.pos += padded;
        Some(raw)
    }
}

// =============================================================================
// Socket Send / Receive Helpers with `SCM_RIGHTS` FD Queue
// =============================================================================

/// Send raw Wayland wire bytes over an `AF_UNIX` stream socket, optionally attaching one FD
/// via `SCM_RIGHTS`.
pub fn send_wire_msg(fd: i32, data: &[u8], attach_fd: Option<i32>) -> isize {
    let mut off = 0usize;
    let mut pending_fd = attach_fd;

    while off < data.len() {
        let iov = IoVec {
            iov_base: unsafe { data.as_ptr().add(off) as u64 },
            iov_len: (data.len() - off) as u64,
        };
        let mut ctrl = [0u8; 32];
        let mut msg = MsgHdr {
            msg_name: 0,
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &iov as *const IoVec as u64,
            msg_iovlen: 1,
            msg_control: 0,
            msg_controllen: 0,
            msg_flags: 0,
            _pad1: 0,
        };

        if let Some(send_fd) = pending_fd {
            let cmsg_len = size_of::<CmsgHdr>() + size_of::<i32>();
            let hdr = CmsgHdr {
                cmsg_len: cmsg_len as u64,
                cmsg_level: SOL_SOCKET,
                cmsg_type: SCM_RIGHTS,
            };
            unsafe {
                core::ptr::write_unaligned(ctrl.as_mut_ptr() as *mut CmsgHdr, hdr);
                core::ptr::write_unaligned(
                    ctrl.as_mut_ptr().add(size_of::<CmsgHdr>()) as *mut i32,
                    send_fd,
                );
            }
            msg.msg_control = ctrl.as_ptr() as u64;
            msg.msg_controllen = cmsg_space(size_of::<i32>()) as u64;
        }

        let r = sendmsg(fd, &msg, MSG_NOSIGNAL);
        if r == -EINTR {
            continue;
        }
        if r == -EAGAIN {
            crate::sys::sched_yield();
            continue;
        }
        if r <= 0 {
            return r;
        }
        pending_fd = None;
        off += r as usize;
    }
    off as isize
}

/// Buffered Wayland wire-stream receiver with an out-of-band `SCM_RIGHTS` FD FIFO.
pub struct WireConn {
    pub fd: i32,
    rx_buf: [u8; 4096],
    rx_len: usize,
    rx_fds: [i32; 16],
    fd_head: usize,
    fd_tail: usize,
    pub eof: bool,
}

impl WireConn {
    pub fn new(fd: i32) -> Self {
        Self {
            fd,
            rx_buf: [0u8; 4096],
            rx_len: 0,
            rx_fds: [-1; 16],
            fd_head: 0,
            fd_tail: 0,
            eof: false,
        }
    }

    pub fn push_fd(&mut self, fd: i32) {
        let next = (self.fd_tail + 1) % self.rx_fds.len();
        if next != self.fd_head {
            self.rx_fds[self.fd_tail] = fd;
            self.fd_tail = next;
        } else {
            let _ = crate::sys::close(fd);
        }
    }

    pub fn pop_fd(&mut self) -> Option<i32> {
        if self.fd_head == self.fd_tail {
            return None;
        }
        let fd = self.rx_fds[self.fd_head];
        self.rx_fds[self.fd_head] = -1;
        self.fd_head = (self.fd_head + 1) % self.rx_fds.len();
        Some(fd)
    }

    /// Perform one `recvmsg` with `MSG_CMSG_CLOEXEC` (returns `Ok(n)` or `Err(errno)`).
    pub fn recv_once(&mut self, extra_flags: usize) -> Result<usize, isize> {
        if self.rx_len >= self.rx_buf.len() {
            return Ok(0);
        }
        let mut iov = IoVec {
            iov_base: unsafe { self.rx_buf.as_mut_ptr().add(self.rx_len) as u64 },
            iov_len: (self.rx_buf.len() - self.rx_len) as u64,
        };
        let mut ctrl = [0u8; 64];
        let mut msg = MsgHdr {
            msg_name: 0,
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &mut iov as *mut IoVec as u64,
            msg_iovlen: 1,
            msg_control: ctrl.as_mut_ptr() as u64,
            msg_controllen: ctrl.len() as u64,
            msg_flags: 0,
            _pad1: 0,
        };

        let n = recvmsg(self.fd, &mut msg, MSG_CMSG_CLOEXEC | extra_flags);
        if n < 0 {
            return Err(-n);
        }
        if n == 0 {
            self.eof = true;
            return Ok(0);
        }
        self.rx_len += n as usize;

        // Parse any SCM_RIGHTS FDs from msg_control.
        let ctrl_len = (msg.msg_controllen as usize).min(ctrl.len());
        let hdr_sz = size_of::<CmsgHdr>();
        let mut off = 0usize;
        while off + hdr_sz <= ctrl_len {
            let hdr = unsafe { core::ptr::read_unaligned(ctrl.as_ptr().add(off) as *const CmsgHdr) };
            let clen = hdr.cmsg_len as usize;
            if clen < hdr_sz || off + clen > ctrl_len {
                break;
            }
            if hdr.cmsg_level == SOL_SOCKET && hdr.cmsg_type == SCM_RIGHTS {
                let data_bytes = clen - hdr_sz;
                let n_fds = data_bytes / size_of::<i32>();
                for i in 0..n_fds {
                    let rx_fd = unsafe {
                        core::ptr::read_unaligned(
                            ctrl.as_ptr().add(off + hdr_sz + i * size_of::<i32>()) as *const i32,
                        )
                    };
                    if rx_fd >= 0 {
                        self.push_fd(rx_fd);
                    }
                }
            }
            let step = cmsg_align(clen);
            if step == 0 {
                break;
            }
            off += step;
        }
        Ok(n as usize)
    }

    /// Pop the next complete Wayland message `(obj_id, opcode, payload_len)` into `payload_out`.
    pub fn next_msg(&mut self, payload_out: &mut [u8; 512]) -> Option<(u32, u16, usize)> {
        if self.rx_len < 8 {
            return None;
        }
        let obj_id = u32::from_le_bytes([
            self.rx_buf[0],
            self.rx_buf[1],
            self.rx_buf[2],
            self.rx_buf[3],
        ]);
        let word1 = u32::from_le_bytes([
            self.rx_buf[4],
            self.rx_buf[5],
            self.rx_buf[6],
            self.rx_buf[7],
        ]);
        let msg_size = (word1 >> 16) as usize;
        let opcode = (word1 & 0xFFFF) as u16;
        if msg_size < 8 || msg_size > 520 {
            // Corrupt frame: discard stream.
            self.rx_len = 0;
            return None;
        }
        if self.rx_len < msg_size {
            return None;
        }
        let plen = msg_size - 8;
        payload_out[..plen].copy_from_slice(&self.rx_buf[8..msg_size]);
        // Shift remaining bytes left.
        let rem = self.rx_len - msg_size;
        if rem > 0 {
            self.rx_buf.copy_within(msg_size..self.rx_len, 0);
        }
        self.rx_len = rem;
        Some((obj_id, opcode, plen))
    }

    pub fn send(&self, data: &[u8]) -> isize {
        send_wire_msg(self.fd, data, None)
    }

    pub fn send_with_fd(&self, data: &[u8], fd: i32) -> isize {
        send_wire_msg(self.fd, data, Some(fd))
    }
}
