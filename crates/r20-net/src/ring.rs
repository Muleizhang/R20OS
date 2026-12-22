//! Bounded, lazily allocated circular byte ring buffer shared by TCP and `AF_UNIX` stream sockets.
//!
//! Uses at most two `copy_from_slice` bulk memcpys per read/write (zero `unsafe`, zero per-send
//! heap allocations, bounded memory footprint).

use alloc::vec;
use alloc::vec::Vec;

/// Fast slice-memcpy circular byte ring buffer (zero `unsafe`, lazy backing allocation).
pub struct ByteRing {
    buf: Vec<u8>,
    cap: usize,
    head: usize,
    len: usize,
}

impl ByteRing {
    pub const fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::new(),
            cap,
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn free_space(&self) -> usize {
        self.cap.saturating_sub(self.len)
    }

    /// Update buffer capacity if currently empty (zero-copy resize).
    pub fn set_capacity_if_empty(&mut self, new_cap: usize) {
        if self.len == 0 {
            self.cap = new_cap;
            self.head = 0;
            if !self.buf.is_empty() {
                self.buf.resize(new_cap, 0);
            }
        }
    }

    /// Update buffer capacity, preserving any currently buffered bytes if non-empty.
    pub fn set_capacity(&mut self, new_cap: usize) {
        if new_cap == self.cap {
            return;
        }
        if self.len == 0 {
            self.cap = new_cap;
            self.head = 0;
            if !self.buf.is_empty() {
                self.buf.resize(new_cap, 0);
            }
            return;
        }
        if new_cap < self.len {
            // Never drop unread bytes; keep capacity at least `self.len`.
            return;
        }
        let mut next = vec![0u8; new_cap];
        let keep = self.len;
        let first = keep.min(self.cap - self.head);
        next[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let second = keep - first;
        if second > 0 {
            next[first..keep].copy_from_slice(&self.buf[..second]);
        }
        self.buf = next;
        self.cap = new_cap;
        self.head = 0;
    }

    /// Bulk-write bytes from `src` using at most two `copy_from_slice` operations.
    #[inline]
    pub fn write_bytes(&mut self, src: &[u8]) -> usize {
        if self.cap == 0 || src.is_empty() {
            return 0;
        }
        let avail = self.cap - self.len;
        let to_write = src.len().min(avail);
        if to_write == 0 {
            return 0;
        }
        if self.buf.is_empty() {
            self.buf = vec![0u8; self.cap];
        }
        let tail = (self.head + self.len) % self.cap;
        let first = to_write.min(self.cap - tail);
        self.buf[tail..tail + first].copy_from_slice(&src[..first]);
        let second = to_write - first;
        if second > 0 {
            self.buf[..second].copy_from_slice(&src[first..to_write]);
        }
        self.len += to_write;
        to_write
    }

    /// Bulk-read bytes into `dst` using at most two `copy_from_slice` operations.
    #[inline]
    pub fn read_bytes(&mut self, dst: &mut [u8]) -> usize {
        if self.len == 0 || dst.is_empty() {
            return 0;
        }
        let to_read = dst.len().min(self.len);
        let first = to_read.min(self.cap - self.head);
        dst[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let second = to_read - first;
        if second > 0 {
            dst[first..to_read].copy_from_slice(&self.buf[..second]);
        }
        self.head = (self.head + to_read) % self.cap;
        self.len -= to_read;
        if self.len == 0 {
            self.head = 0;
        }
        to_read
    }

    /// Peek up to `dst.len()` bytes without consuming or allocating.
    #[inline]
    pub fn peek_bytes(&self, dst: &mut [u8]) -> usize {
        if self.len == 0 || dst.is_empty() {
            return 0;
        }
        let to_read = dst.len().min(self.len);
        let first = to_read.min(self.cap - self.head);
        dst[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let second = to_read - first;
        if second > 0 {
            dst[first..to_read].copy_from_slice(&self.buf[..second]);
        }
        to_read
    }
}
