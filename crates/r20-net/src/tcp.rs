//! Full RFC 793 / 7323 / 5681 / 8312 TCP stack over IPv4 & IPv6:
//! - All 11 RFC TCP states, 3-way handshake, accept backlog, clean RST/FIN/half-close
//! - Sliding window + RFC 7323 window scaling + out-of-order reassembly
//! - Jacobson/Karels RTT/RTO estimator, retransmission timer, fast retransmit (3 dup ACKs)
//! - Pure-integer RFC 8312 CUBIC congestion control (zero floating-point ops)
//! - Per-socket locking + sharded connection & listener tables (zero global big lock)

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicUsize, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{Ipv4Addr, Ipv6Addr, SockDomain, SocketAddr};
use r20_core::sync::{CachePadded, IrqSpinLock, LockRank, PollEvents, WaitQueue};

use crate::ipv4::{
    self, transport_checksum_v4, transport_checksum_v6, IPPROTO_TCP, IPV4_DEFAULT_TTL,
};
use crate::ipv6::{self, IPV6_DEFAULT_HOP_LIMIT};
use crate::ring::ByteRing;
use crate::socket::{
    NetStack, MSG_DONTWAIT, MSG_PEEK, MSG_WAITALL, SHUT_RD, SHUT_RDWR, SHUT_WR,
};
use crate::udp::{EPHEMERAL_PORT_END, EPHEMERAL_PORT_START};
use crate::{IpAddr, NetWaitQueue};

// --- TCP wire constants ---

pub const TCP_HEADER_MIN_LEN: usize = 20;
pub const TCP_MSS_V4: u16 = 1460;
pub const TCP_MSS_V6: u16 = 1440;
/// Large loopback MSS (matching Linux `lo` jumbo MTU 65535 -> fewer segments, higher throughput).
pub const TCP_LOOPBACK_MSS_V4: u16 = 32768;
pub const TCP_LOOPBACK_MSS_V6: u16 = 32768;
pub const TCP_MIN_MSS: u16 = 536;
pub const TCP_DEFAULT_WSCALE: u8 = 7;

pub const TCP_FIN: u8 = 0x01;
pub const TCP_SYN: u8 = 0x02;
pub const TCP_RST: u8 = 0x04;
pub const TCP_PSH: u8 = 0x08;
pub const TCP_ACK: u8 = 0x10;
pub const TCP_URG: u8 = 0x20;
pub const TCP_ECE: u8 = 0x40;
pub const TCP_CWR: u8 = 0x80;

const TCP_OPT_EOL: u8 = 0;
const TCP_OPT_NOP: u8 = 1;
const TCP_OPT_MSS: u8 = 2;
const TCP_OPT_WSCALE: u8 = 3;
const TCP_OPT_SACK_PERM: u8 = 4;
const TCP_OPT_SACK: u8 = 5;
const TCP_OPT_TIMESTAMPS: u8 = 8;

/// Default Linux TCP keepalive parameters (`TCP_KEEPIDLE` / `TCP_KEEPINTVL` / `TCP_KEEPCNT`).
pub const TCP_DEFAULT_KEEPIDLE_S: u32 = 7200;
pub const TCP_DEFAULT_KEEPINTVL_S: u32 = 75;
pub const TCP_DEFAULT_KEEPCNT: u32 = 9;

/// Default per-socket receive & send buffer sizes (2 MiB for high-BDP HTTPS / SLIRP / loopback,
/// lazily allocated on first write/recv).
pub const TCP_DEFAULT_RCVBUF: usize = 2 * 1024 * 1024;
pub const TCP_DEFAULT_SNDBUF: usize = 2 * 1024 * 1024;
/// Maximum congestion window (16 MiB).
pub const TCP_MAX_CWND: u32 = 16 * 1024 * 1024;
/// Initial RTO in milliseconds.
pub const TCP_INITIAL_RTO_MS: u64 = 200;
/// Minimum RTO in milliseconds.
pub const TCP_MIN_RTO_MS: u64 = 50;
/// Maximum RTO in milliseconds (60 seconds).
pub const TCP_MAX_RTO_MS: u64 = 60_000;
/// TIME_WAIT duration in milliseconds (2 seconds for responsive kernel/port recycling).
pub const TCP_TIME_WAIT_MS: u64 = 2_000;
/// Maximum retransmission attempts before aborting with `ETIMEDOUT`.
pub const TCP_MAX_RETRANSMITS: u32 = 12;
/// Maximum out-of-order segments buffered per connection.
pub const TCP_MAX_OOO_SEGMENTS: usize = 256;

const TCP_CONN_SHARDS: usize = 32;
const TCP_LISTEN_SHARDS: usize = 16;
const EPHEMERAL_SPAN: u16 = EPHEMERAL_PORT_END - EPHEMERAL_PORT_START + 1;

// --- Modular 32-bit sequence number arithmetic ---

#[inline]
pub const fn seq_lt(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) < 0
}

#[inline]
pub const fn seq_le(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) <= 0
}

#[inline]
pub const fn seq_gt(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) > 0
}

#[inline]
pub const fn seq_ge(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

/// Decoded TCP options (including RFC 2018 SACK blocks).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TcpOptions {
    pub mss: Option<u16>,
    pub window_scale: Option<u8>,
    pub sack_permitted: bool,
    pub timestamps: Option<(u32, u32)>,
    pub sack_blocks: [(u32, u32); 4],
    pub sack_block_count: u8,
}

/// Decoded TCP header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TcpHeader {
    pub src_port: u16,
    pub dst_port: u16,
    pub seq_num: u32,
    pub ack_num: u32,
    pub data_offset: u8,
    pub flags: u8,
    pub window: u16,
    pub checksum: u16,
    pub urgent_ptr: u16,
}

impl TcpHeader {
    /// Parse a TCP header, options, and payload slice from `buf`.
    pub fn parse(buf: &[u8]) -> Option<(Self, TcpOptions, &[u8])> {
        if buf.len() < TCP_HEADER_MIN_LEN {
            return None;
        }
        let data_offset = buf[12] >> 4;
        let hdr_len = (data_offset as usize) * 4;
        if hdr_len < TCP_HEADER_MIN_LEN || hdr_len > buf.len() {
            return None;
        }
        let hdr = Self {
            src_port: u16::from_be_bytes([buf[0], buf[1]]),
            dst_port: u16::from_be_bytes([buf[2], buf[3]]),
            seq_num: u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]),
            ack_num: u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]),
            data_offset,
            flags: buf[13],
            window: u16::from_be_bytes([buf[14], buf[15]]),
            checksum: u16::from_be_bytes([buf[16], buf[17]]),
            urgent_ptr: u16::from_be_bytes([buf[18], buf[19]]),
        };
        let opts = parse_tcp_options(&buf[TCP_HEADER_MIN_LEN..hdr_len]);
        Some((hdr, opts, &buf[hdr_len..]))
    }

    /// Verify TCP checksum over IPv4 or IPv6.
    pub fn verify_checksum(src: IpAddr, dst: IpAddr, tcp_bytes: &[u8]) -> bool {
        if tcp_bytes.len() < TCP_HEADER_MIN_LEN {
            return false;
        }
        match (src, dst) {
            (IpAddr::V4(s), IpAddr::V4(d)) => {
                transport_checksum_v4(s, d, IPPROTO_TCP, tcp_bytes) == 0
            }
            (IpAddr::V6(s), IpAddr::V6(d)) => {
                transport_checksum_v6(s, d, IPPROTO_TCP, tcp_bytes) == 0
            }
            _ => false,
        }
    }

    /// Encode TCP options into `opt_buf`, returning the 4-byte-padded option byte length.
    #[inline]
    fn encode_options(opts: &TcpOptions, opt_buf: &mut [u8; 40]) -> usize {
        let mut opt_len = 0usize;
        if let Some(mss) = opts.mss {
            opt_buf[opt_len] = TCP_OPT_MSS;
            opt_buf[opt_len + 1] = 4;
            opt_buf[opt_len + 2..opt_len + 4].copy_from_slice(&mss.to_be_bytes());
            opt_len += 4;
        }
        if let Some(ws) = opts.window_scale {
            opt_buf[opt_len] = TCP_OPT_NOP;
            opt_buf[opt_len + 1] = TCP_OPT_WSCALE;
            opt_buf[opt_len + 2] = 3;
            opt_buf[opt_len + 3] = ws.min(14);
            opt_len += 4;
        }
        if opts.sack_permitted {
            opt_buf[opt_len] = TCP_OPT_NOP;
            opt_buf[opt_len + 1] = TCP_OPT_NOP;
            opt_buf[opt_len + 2] = TCP_OPT_SACK_PERM;
            opt_buf[opt_len + 3] = 2;
            opt_len += 4;
        }
        let sack_n = (opts.sack_block_count as usize).min(4);
        if sack_n > 0 {
            let max_blocks = (40usize.saturating_sub(opt_len + 4)) / 8;
            let count = sack_n.min(max_blocks);
            if count > 0 {
                opt_buf[opt_len] = TCP_OPT_NOP;
                opt_buf[opt_len + 1] = TCP_OPT_NOP;
                opt_buf[opt_len + 2] = TCP_OPT_SACK;
                opt_buf[opt_len + 3] = (2 + count * 8) as u8;
                opt_len += 4;
                for &(left, right) in opts.sack_blocks.iter().take(count) {
                    opt_buf[opt_len..opt_len + 4].copy_from_slice(&left.to_be_bytes());
                    opt_buf[opt_len + 4..opt_len + 8].copy_from_slice(&right.to_be_bytes());
                    opt_len += 8;
                }
            }
        }
        while opt_len % 4 != 0 && opt_len < 40 {
            opt_buf[opt_len] = TCP_OPT_EOL;
            opt_len += 1;
        }
        opt_len
    }

    /// Write a TCP segment directly into pre-allocated `out` slice (length == `hdr_len + payload.len()`).
    #[inline]
    pub fn write_segment_into(
        out: &mut [u8],
        src: IpAddr,
        dst: IpAddr,
        src_port: u16,
        dst_port: u16,
        seq_num: u32,
        ack_num: u32,
        flags: u8,
        window: u16,
        opt_buf: &[u8],
        payload: &[u8],
    ) {
        let hdr_len = TCP_HEADER_MIN_LEN + opt_buf.len();
        out[0..2].copy_from_slice(&src_port.to_be_bytes());
        out[2..4].copy_from_slice(&dst_port.to_be_bytes());
        out[4..8].copy_from_slice(&seq_num.to_be_bytes());
        out[8..12].copy_from_slice(&ack_num.to_be_bytes());
        out[12] = ((hdr_len / 4) as u8) << 4;
        out[13] = flags;
        out[14..16].copy_from_slice(&window.to_be_bytes());
        out[16..18].copy_from_slice(&0u16.to_be_bytes());
        out[18..20].copy_from_slice(&0u16.to_be_bytes());
        if !opt_buf.is_empty() {
            out[TCP_HEADER_MIN_LEN..hdr_len].copy_from_slice(opt_buf);
        }
        if !payload.is_empty() {
            out[hdr_len..hdr_len + payload.len()].copy_from_slice(payload);
        }

        let csum = match (src, dst) {
            (IpAddr::V4(s), IpAddr::V4(d)) => transport_checksum_v4(s, d, IPPROTO_TCP, out),
            (IpAddr::V6(s), IpAddr::V6(d)) => transport_checksum_v6(s, d, IPPROTO_TCP, out),
            _ => 0,
        };
        out[16..18].copy_from_slice(&csum.to_be_bytes());
    }

    /// Build a complete TCP segment (header + options + payload) with valid pseudo-header checksum.
    pub fn build_segment(
        src: IpAddr,
        dst: IpAddr,
        src_port: u16,
        dst_port: u16,
        seq_num: u32,
        ack_num: u32,
        flags: u8,
        window: u16,
        opts: &TcpOptions,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut opt_buf = [0u8; 40];
        let opt_len = Self::encode_options(opts, &mut opt_buf);
        let hdr_len = TCP_HEADER_MIN_LEN + opt_len;
        let mut seg = vec![0u8; hdr_len + payload.len()];
        Self::write_segment_into(
            &mut seg,
            src,
            dst,
            src_port,
            dst_port,
            seq_num,
            ack_num,
            flags,
            window,
            &opt_buf[..opt_len],
            payload,
        );
        seg
    }

    /// Single-allocation combined IPv4/IPv6 + TCP packet builder.
    pub fn build_ip_packet(
        src: IpAddr,
        dst: IpAddr,
        ttl: u8,
        src_port: u16,
        dst_port: u16,
        seq_num: u32,
        ack_num: u32,
        flags: u8,
        window: u16,
        opts: &TcpOptions,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut opt_buf = [0u8; 40];
        let opt_len = Self::encode_options(opts, &mut opt_buf);
        let seg_len = TCP_HEADER_MIN_LEN + opt_len + payload.len();
        let opt_slice = &opt_buf[..opt_len];
        match (src, dst) {
            (IpAddr::V4(s), IpAddr::V4(d)) => {
                ipv4::build_packet_with(s, d, IPPROTO_TCP, ttl, seg_len, |out| {
                    Self::write_segment_into(
                        out, src, dst, src_port, dst_port, seq_num, ack_num, flags, window,
                        opt_slice, payload,
                    );
                })
            }
            (IpAddr::V6(s), IpAddr::V6(d)) => {
                ipv6::build_packet_with(s, d, IPPROTO_TCP, ttl, seg_len, |out| {
                    Self::write_segment_into(
                        out, src, dst, src_port, dst_port, seq_num, ack_num, flags, window,
                        opt_slice, payload,
                    );
                })
            }
            _ => Vec::new(),
        }
    }
}

// `ByteRing` is shared with `crate::unix` via `crate::ring::ByteRing`.

fn parse_tcp_options(bytes: &[u8]) -> TcpOptions {
    let mut opts = TcpOptions::default();
    let mut i = 0;
    while i < bytes.len() {
        let kind = bytes[i];
        match kind {
            TCP_OPT_EOL => break,
            TCP_OPT_NOP => {
                i += 1;
            }
            _ => {
                if i + 1 >= bytes.len() {
                    break;
                }
                let len = bytes[i + 1] as usize;
                if len < 2 || i + len > bytes.len() {
                    break;
                }
                match kind {
                    TCP_OPT_MSS if len == 4 => {
                        opts.mss = Some(u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]));
                    }
                    TCP_OPT_WSCALE if len == 3 => {
                        opts.window_scale = Some(bytes[i + 2].min(14));
                    }
                    TCP_OPT_SACK_PERM if len == 2 => {
                        opts.sack_permitted = true;
                    }
                    TCP_OPT_SACK if len >= 10 && (len - 2) % 8 == 0 => {
                        let mut pos = i + 2;
                        let end = i + len;
                        while pos + 8 <= end && (opts.sack_block_count as usize) < 4 {
                            let left = u32::from_be_bytes([
                                bytes[pos],
                                bytes[pos + 1],
                                bytes[pos + 2],
                                bytes[pos + 3],
                            ]);
                            let right = u32::from_be_bytes([
                                bytes[pos + 4],
                                bytes[pos + 5],
                                bytes[pos + 6],
                                bytes[pos + 7],
                            ]);
                            opts.sack_blocks[opts.sack_block_count as usize] = (left, right);
                            opts.sack_block_count += 1;
                            pos += 8;
                        }
                    }
                    TCP_OPT_TIMESTAMPS if len == 10 => {
                        let tsval = u32::from_be_bytes([
                            bytes[i + 2],
                            bytes[i + 3],
                            bytes[i + 4],
                            bytes[i + 5],
                        ]);
                        let tsecr = u32::from_be_bytes([
                            bytes[i + 6],
                            bytes[i + 7],
                            bytes[i + 8],
                            bytes[i + 9],
                        ]);
                        opts.timestamps = Some((tsval, tsecr));
                    }
                    _ => {}
                }
                i += len;
            }
        }
    }
    opts
}

// --- Pure-integer RFC 8312 CUBIC congestion control ---

/// Exact integer floor cube root (`floor(cbrt(n))`), zero floating-point instructions.
#[inline]
pub fn icbrt_u128(n: u128) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut lo: u128 = 1;
    // 2^42 cubed is 2^126 < u128::MAX.
    let mut hi: u128 = 1u128 << 42;
    while lo < hi {
        let mid = lo + ((hi - lo + 1) >> 1);
        let cube = mid.saturating_mul(mid).saturating_mul(mid);
        if cube <= n {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo as u64
}

/// Pure-integer RFC 8312 CUBIC congestion control state machine.
///
/// Uses fixed-point constants: `beta = 717/1024 (~0.7)` and `C = 410/1024 (~0.4)`.
#[derive(Clone, Debug)]
pub struct CubicCc {
    mss: u32,
    cwnd: u32,
    ssthresh: u32,
    w_max: u32,
    w_last_max: u32,
    origin_point: u32,
    k_ms: u64,
    epoch_start_ms: u64,
    min_rtt_ms: u64,
    tcp_cwnd: u32,
    tcp_ack_bytes: u32,
    ca_ack_bytes: u32,
    dup_acks: u32,
    in_fast_recovery: bool,
    recover_seq: u32,
}

const CUBIC_SCALE: u128 = 1024;
const CUBIC_BETA_NUM: u128 = 717; // ~0.7 * 1024
const CUBIC_C_NUM: u128 = 410; // ~0.4 * 1024
/// `3 * (1 - beta) / (1 + beta) * 1024` ≈ `542` (RFC 8312 TCP-friendly alpha).
const CUBIC_ALPHA_TCP: u64 = 542;

impl CubicCc {
    pub fn new(mss: u16) -> Self {
        let mss_u32 = (mss.max(TCP_MIN_MSS)) as u32;
        Self {
            mss: mss_u32,
            cwnd: mss_u32.saturating_mul(10), // RFC 6928 IW10
            ssthresh: u32::MAX,
            w_max: 0,
            w_last_max: 0,
            origin_point: 0,
            k_ms: 0,
            epoch_start_ms: 0,
            min_rtt_ms: 1,
            tcp_cwnd: 10,
            tcp_ack_bytes: 0,
            ca_ack_bytes: 0,
            dup_acks: 0,
            in_fast_recovery: false,
            recover_seq: 0,
        }
    }

    pub fn set_mss(&mut self, mss: u16) {
        let m = (mss.max(TCP_MIN_MSS)) as u32;
        self.mss = m;
        if self.cwnd < 2 * m {
            self.cwnd = 2 * m;
        }
    }

    #[inline]
    pub fn cwnd(&self) -> u32 {
        self.cwnd
    }

    #[inline]
    pub fn ssthresh(&self) -> u32 {
        self.ssthresh
    }

    #[inline]
    pub fn w_max(&self) -> u32 {
        self.w_max
    }

    #[inline]
    pub fn in_fast_recovery(&self) -> bool {
        self.in_fast_recovery
    }

    #[inline]
    pub fn on_rtt_sample(&mut self, rtt_ms: u64) {
        let r = rtt_ms.max(1);
        if self.min_rtt_ms == 1 || r < self.min_rtt_ms {
            self.min_rtt_ms = r;
        }
    }

    /// Update congestion window on receipt of an ACK advancing `snd_una` by `acked_bytes`.
    /// Returns `true` if this is a NewReno partial ACK during fast recovery (caller should
    /// immediately retransmit the next missing segment).
    pub fn on_ack(&mut self, ack_num: u32, acked_bytes: u32, now_ms: u64) -> bool {
        if acked_bytes == 0 {
            return false;
        }
        self.dup_acks = 0;

        if self.in_fast_recovery {
            if seq_ge(ack_num, self.recover_seq) {
                // Full recovery: exit fast recovery.
                self.in_fast_recovery = false;
                self.cwnd = self.ssthresh.max(2 * self.mss);
                self.epoch_start_ms = 0;
            } else {
                // Partial ACK during NewReno recovery: deflate cwnd and trigger immediate retransmit.
                self.cwnd = self
                    .cwnd
                    .saturating_sub(acked_bytes)
                    .saturating_add(self.mss)
                    .max(self.ssthresh);
                return true;
            }
        }

        if self.cwnd < self.ssthresh {
            // Slow start: exponential growth bounded per ACK.
            let inc = acked_bytes.min(self.mss * 2);
            self.cwnd = self.cwnd.saturating_add(inc).min(TCP_MAX_CWND);
            return false;
        }

        // CUBIC Congestion Avoidance (RFC 8312 §4.1 - §4.4).
        let cwnd_segs = (self.cwnd / self.mss).max(1);
        let t_now = now_ms.max(1);
        if self.epoch_start_ms == 0 {
            self.epoch_start_ms = t_now;
            if cwnd_segs < self.w_max {
                let diff = (self.w_max - cwnd_segs) as u128;
                // K_ms = cbrt((W_max - cwnd) / C) * 1000
                //      = cbrt(diff * 1024 * 10^9 / 410)
                let num = diff
                    .saturating_mul(CUBIC_SCALE)
                    .saturating_mul(1_000_000_000u128)
                    / CUBIC_C_NUM;
                self.k_ms = icbrt_u128(num);
                self.origin_point = self.w_max;
            } else {
                self.k_ms = 0;
                self.origin_point = cwnd_segs;
            }
            self.tcp_cwnd = cwnd_segs;
            self.tcp_ack_bytes = 0;
            self.ca_ack_bytes = 0;
        }

        let t_ms = t_now
            .saturating_sub(self.epoch_start_ms)
            .saturating_add(self.min_rtt_ms);
        let dt = t_ms.abs_diff(self.k_ms).min(1_000_000) as u128;
        let offs = ((CUBIC_C_NUM * dt * dt * dt) / (CUBIC_SCALE * 1_000_000_000u128)) as u32;
        let w_cubic = if t_ms < self.k_ms {
            self.origin_point.saturating_sub(offs)
        } else {
            self.origin_point.saturating_add(offs)
        };

        // TCP-friendly region (Reno equivalent).
        self.tcp_ack_bytes = self
            .tcp_ack_bytes
            .saturating_add(((acked_bytes as u64 * CUBIC_ALPHA_TCP) / 1024).max(1) as u32);
        let thresh = self.cwnd.max(self.mss);
        while self.tcp_ack_bytes >= thresh {
            self.tcp_ack_bytes -= thresh;
            self.tcp_cwnd = self.tcp_cwnd.saturating_add(1);
        }

        let target_segs = w_cubic.max(self.tcp_cwnd);
        let cnt_segs = if target_segs > cwnd_segs {
            (cwnd_segs / (target_segs - cwnd_segs)).max(1)
        } else {
            cwnd_segs.saturating_mul(100).max(1)
        };

        self.ca_ack_bytes = self.ca_ack_bytes.saturating_add(acked_bytes);
        let step_bytes = cnt_segs.saturating_mul(self.mss).max(self.mss);
        if self.ca_ack_bytes >= step_bytes {
            let inc_segs = (self.ca_ack_bytes / step_bytes).min(4);
            self.ca_ack_bytes %= step_bytes;
            self.cwnd = self
                .cwnd
                .saturating_add(inc_segs.saturating_mul(self.mss))
                .min(TCP_MAX_CWND);
        }
        false
    }

    /// Record a duplicate ACK. Returns `true` when 3rd duplicate ACK triggers Fast Retransmit.
    pub fn on_dup_ack(&mut self, snd_nxt: u32) -> bool {
        self.dup_acks = self.dup_acks.saturating_add(1);
        if !self.in_fast_recovery && self.dup_acks == 3 {
            self.on_loss(false, snd_nxt);
            true
        } else {
            if self.in_fast_recovery {
                self.cwnd = self.cwnd.saturating_add(self.mss).min(TCP_MAX_CWND);
            }
            false
        }
    }

    /// Multiplicative decrease on packet loss (timeout or 3 duplicate ACKs).
    pub fn on_loss(&mut self, is_timeout: bool, snd_nxt: u32) {
        let cwnd_segs = (self.cwnd / self.mss).max(2);
        // Fast convergence (RFC 8312 §4.6).
        if cwnd_segs < self.w_last_max {
            self.w_max = (((cwnd_segs as u128) * (CUBIC_SCALE + CUBIC_BETA_NUM))
                / (2 * CUBIC_SCALE)) as u32;
        } else {
            self.w_max = cwnd_segs;
        }
        self.w_last_max = cwnd_segs;

        let reduced = ((self.cwnd as u128 * CUBIC_BETA_NUM) / CUBIC_SCALE) as u32;
        self.ssthresh = reduced.max(2 * self.mss);
        self.epoch_start_ms = 0;

        if is_timeout {
            self.cwnd = self.mss;
            self.in_fast_recovery = false;
            self.dup_acks = 0;
        } else {
            self.cwnd = self.ssthresh;
            self.in_fast_recovery = true;
            self.recover_seq = snd_nxt;
        }
    }
}

/// Jacobson/Karels RTT & RTO estimator (pure integer microseconds/milliseconds).
#[derive(Copy, Clone, Debug)]
struct RttEstimator {
    has_sample: bool,
    srtt_us: u64,
    rttvar_us: u64,
    rto_ms: u64,
}

impl RttEstimator {
    const fn new() -> Self {
        Self {
            has_sample: false,
            srtt_us: 0,
            rttvar_us: 0,
            rto_ms: TCP_INITIAL_RTO_MS,
        }
    }

    fn update(&mut self, sample_us: u64) {
        let s = sample_us.max(500);
        if !self.has_sample {
            self.has_sample = true;
            self.srtt_us = s;
            self.rttvar_us = s / 2;
        } else {
            let diff = self.srtt_us.abs_diff(s);
            self.rttvar_us = (3 * self.rttvar_us + diff) / 4;
            self.srtt_us = (7 * self.srtt_us + s) / 8;
        }
        let rto_us = self.srtt_us + (4 * self.rttvar_us).max(20_000);
        self.rto_ms = (rto_us / 1000).clamp(TCP_MIN_RTO_MS, TCP_MAX_RTO_MS);
    }

    fn backoff(&mut self) {
        self.rto_ms = (self.rto_ms.saturating_mul(2)).clamp(TCP_MIN_RTO_MS, TCP_MAX_RTO_MS);
    }
}

/// All 11 RFC 793 TCP connection states.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TcpState {
    Closed,
    Listen,
    SynSent,
    SynRcvd,
    Established,
    FinWait1,
    FinWait2,
    CloseWait,
    Closing,
    LastAck,
    TimeWait,
}

/// Unique 4-tuple identifying an active TCP connection.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct TcpFourTuple {
    pub local_ip: IpAddr,
    pub local_port: u16,
    pub remote_ip: IpAddr,
    pub remote_port: u16,
}

impl TcpFourTuple {
    #[inline]
    fn shard_idx(&self) -> usize {
        let mut h: u64 = (self.local_port as u64) << 16 | (self.remote_port as u64);
        match self.local_ip {
            IpAddr::V4(v) => h ^= u32::from_be_bytes(v.0) as u64,
            IpAddr::V6(v) => {
                h ^= u64::from_be_bytes([v.0[8], v.0[9], v.0[10], v.0[11], v.0[12], v.0[13], v.0[14], v.0[15]]);
            }
        }
        match self.remote_ip {
            IpAddr::V4(v) => h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (u32::from_be_bytes(v.0) as u64),
            IpAddr::V6(v) => {
                h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ u64::from_be_bytes([v.0[8], v.0[9], v.0[10], v.0[11], v.0[12], v.0[13], v.0[14], v.0[15]]);
            }
        }
        (h as usize) % TCP_CONN_SHARDS
    }
}

struct TcpConnEntry {
    tuple: TcpFourTuple,
    sock: Arc<TcpSocket>,
}

struct TcpListenEntry {
    local_ip: IpAddr,
    local_port: u16,
    reuse_addr: bool,
    v6only: bool,
    sock: Weak<TcpSocket>,
}

/// Sharded TCP listener and connection tables + ISN / ephemeral port generators.
pub struct TcpTable {
    conns: [CachePadded<IrqSpinLock<Vec<TcpConnEntry>>>; TCP_CONN_SHARDS],
    listeners: [CachePadded<IrqSpinLock<Vec<TcpListenEntry>>>; TCP_LISTEN_SHARDS],
    next_ephemeral: AtomicU16,
    isn_counter: AtomicU32,
    active_conns: AtomicUsize,
    pending_acks: AtomicUsize,
}

impl TcpTable {
    pub fn new() -> Self {
        Self {
            conns: core::array::from_fn(|_| {
                CachePadded::new(IrqSpinLock::with_rank(Vec::new(), LockRank::Socket))
            }),
            listeners: core::array::from_fn(|_| {
                CachePadded::new(IrqSpinLock::with_rank(Vec::new(), LockRank::Socket))
            }),
            next_ephemeral: AtomicU16::new(0),
            isn_counter: AtomicU32::new(0x1020_3040),
            active_conns: AtomicUsize::new(0),
            pending_acks: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn note_pending_ack(&self) {
        self.pending_acks.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub fn has_pending_acks(&self) -> bool {
        self.pending_acks.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn listen_shard_idx(port: u16) -> usize {
        (port as usize) % TCP_LISTEN_SHARDS
    }

    /// Generate a monotonically advancing Initial Sequence Number (RFC 6528 style mixing).
    pub fn next_isn(&self, now_ns: u64) -> u32 {
        let c = self.isn_counter.fetch_add(64_001, Ordering::Relaxed);
        c.wrapping_add((now_ns >> 12) as u32)
    }

    /// Check if `port` is available for binding on `(local_ip, v6only)` respecting `SO_REUSEADDR`.
    fn is_port_in_use(
        &self,
        local_ip: IpAddr,
        port: u16,
        reuse_addr: bool,
        v6only: bool,
        self_ptr: *const TcpSocket,
    ) -> bool {
        {
            let mut lshard = self.listeners[Self::listen_shard_idx(port)].lock();
            lshard.retain(|l| l.sock.strong_count() > 0);
            for l in lshard.iter() {
                if l.local_port == port && l.sock.as_ptr() != self_ptr {
                    if tcp_addrs_overlap(l.local_ip, l.v6only, local_ip, v6only) {
                        let both_reuse_distinct = reuse_addr
                            && l.reuse_addr
                            && l.local_ip != local_ip;
                        if !both_reuse_distinct {
                            return true;
                        }
                    }
                }
            }
        }
        if !reuse_addr {
            for shard_lock in &self.conns {
                let shard = shard_lock.lock();
                for e in shard.iter() {
                    if e.tuple.local_port == port && Arc::as_ptr(&e.sock) != self_ptr {
                        if tcp_addrs_overlap(e.tuple.local_ip, false, local_ip, v6only) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn alloc_ephemeral_port(&self, local_ip: IpAddr, v6only: bool) -> SysResult<u16> {
        let start = self.next_ephemeral.fetch_add(1, Ordering::Relaxed) % EPHEMERAL_SPAN;
        for off in 0..EPHEMERAL_SPAN {
            let port = EPHEMERAL_PORT_START + ((start.wrapping_add(off)) % EPHEMERAL_SPAN);
            if !self.is_port_in_use(local_ip, port, false, v6only, core::ptr::null()) {
                return Ok(port);
            }
        }
        Err(Errno::EADDRNOTAVAIL)
    }

    fn register_listener(
        &self,
        local_ip: IpAddr,
        port: u16,
        reuse_addr: bool,
        v6only: bool,
        sock: &Arc<TcpSocket>,
    ) -> SysResult<()> {
        let mut shard = self.listeners[Self::listen_shard_idx(port)].lock();
        shard.retain(|l| l.sock.strong_count() > 0);
        for l in shard.iter() {
            if l.local_port == port {
                if l.sock.as_ptr() == Arc::as_ptr(sock) {
                    return Ok(());
                }
                if tcp_addrs_overlap(l.local_ip, l.v6only, local_ip, v6only) {
                    let both_reuse_distinct = reuse_addr
                        && l.reuse_addr
                        && l.local_ip != local_ip;
                    if !both_reuse_distinct {
                        return Err(Errno::EADDRINUSE);
                    }
                }
            }
        }
        shard.push(TcpListenEntry {
            local_ip,
            local_port: port,
            reuse_addr,
            v6only,
            sock: Arc::downgrade(sock),
        });
        Ok(())
    }

    fn unregister_listener(&self, port: u16, sock_ptr: *const TcpSocket) {
        if port == 0 {
            return;
        }
        let mut shard = self.listeners[Self::listen_shard_idx(port)].lock();
        shard.retain(|l| {
            l.sock.strong_count() > 0 && !(l.local_port == port && l.sock.as_ptr() == sock_ptr)
        });
    }

    fn register_conn(&self, tuple: TcpFourTuple, sock: Arc<TcpSocket>) -> SysResult<()> {
        let mut shard = self.conns[tuple.shard_idx()].lock();
        if shard.iter().any(|e| e.tuple == tuple) {
            return Err(Errno::EADDRINUSE);
        }
        shard.push(TcpConnEntry { tuple, sock });
        self.active_conns.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn unregister_conn(&self, tuple: TcpFourTuple, sock_ptr: *const TcpSocket) {
        let mut shard = self.conns[tuple.shard_idx()].lock();
        let before = shard.len();
        shard.retain(|e| !(e.tuple == tuple && Arc::as_ptr(&e.sock) == sock_ptr));
        let removed = before.saturating_sub(shard.len());
        if removed > 0 {
            self.active_conns.fetch_sub(removed, Ordering::Release);
        }
    }

    fn lookup_conn(&self, tuple: TcpFourTuple) -> Option<Arc<TcpSocket>> {
        let shard = self.conns[tuple.shard_idx()].lock();
        shard
            .iter()
            .find(|e| e.tuple == tuple)
            .map(|e| Arc::clone(&e.sock))
    }

    fn lookup_listener(&self, dst_ip: IpAddr, dst_port: u16) -> Option<Arc<TcpSocket>> {
        let mut shard = self.listeners[Self::listen_shard_idx(dst_port)].lock();
        shard.retain(|l| l.sock.strong_count() > 0);
        let mut best: Option<(u8, Arc<TcpSocket>)> = None;
        for l in shard.iter() {
            if l.local_port != dst_port {
                continue;
            }
            let score = match (l.local_ip, dst_ip) {
                (IpAddr::V4(a), IpAddr::V4(b)) if a == b => 2,
                (IpAddr::V4(a), IpAddr::V4(_)) if a.is_unspecified() => 1,
                (IpAddr::V6(a), IpAddr::V6(b)) if a == b => 2,
                (IpAddr::V6(a), IpAddr::V6(_)) if a.is_unspecified() => 1,
                (IpAddr::V6(a), IpAddr::V4(b)) if !l.v6only => {
                    if a.is_unspecified() {
                        1
                    } else if ipv6::to_ipv4_mapped(a) == Some(b) {
                        2
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            if let Some(s) = l.sock.upgrade() {
                if best.as_ref().map_or(true, |(bs, _)| score > *bs) {
                    best = Some((score, s));
                }
            }
        }
        best.map(|(_, s)| s)
    }

    /// Demultiplex and process an incoming TCP segment over IPv4 or IPv6.
    pub fn deliver(&self, stack: &Arc<NetStack>, src_ip: IpAddr, dst_ip: IpAddr, tcp_bytes: &[u8]) {
        self.deliver_fast(stack, src_ip, dst_ip, tcp_bytes, stack.now_ns(), false);
    }

    /// Fast-path TCP delivery reusing batch timestamp and skipping software checksum when
    /// validated by hardware offload.
    pub fn deliver_fast(
        &self,
        stack: &Arc<NetStack>,
        src_ip: IpAddr,
        dst_ip: IpAddr,
        tcp_bytes: &[u8],
        now_ns: u64,
        skip_csum: bool,
    ) {
        let Some((hdr, opts, payload)) = TcpHeader::parse(tcp_bytes) else {
            return;
        };
        if !skip_csum && !TcpHeader::verify_checksum(src_ip, dst_ip, tcp_bytes) {
            return;
        }

        let tuple = TcpFourTuple {
            local_ip: dst_ip,
            local_port: hdr.dst_port,
            remote_ip: src_ip,
            remote_port: hdr.src_port,
        };

        // 1. Exact 4-tuple active connection lookup (drops shard lock before touching socket!).
        if let Some(conn) = self.lookup_conn(tuple) {
            conn.handle_segment(stack, &hdr, &opts, payload, now_ns);
            return;
        }

        // 2. Listening socket lookup (only for non-RST segments).
        if (hdr.flags & TCP_RST) == 0 {
            if let Some(listener) = self.lookup_listener(dst_ip, hdr.dst_port) {
                listener.handle_listen_segment(stack, src_ip, dst_ip, &hdr, &opts);
                return;
            }
            // 3. No matching connection or listener: reply with RFC 793 RST!
            send_stateless_rst(stack, dst_ip, src_ip, &hdr, payload.len());
        }
    }

    /// Return total number of active connections registered across all shards (lock-free O(1)).
    #[inline]
    pub fn active_conn_count(&self) -> usize {
        self.active_conns.load(Ordering::Acquire)
    }

    /// Propagate an ICMP Destination Unreachable error onto a matching TCP connection in `SynSent`.
    pub fn deliver_icmp_error(
        &self,
        stack: &Arc<NetStack>,
        local_ip: IpAddr,
        local_port: u16,
        remote_ip: IpAddr,
        remote_port: u16,
        err: Errno,
    ) {
        let tuple = TcpFourTuple {
            local_ip,
            local_port,
            remote_ip,
            remote_port,
        };
        if let Some(conn) = self.lookup_conn(tuple) {
            conn.handle_icmp_error(stack, err);
        }
    }

    /// Flush coalesced delayed ACKs across all active TCP connections at the end of a NIC RX batch.
    pub fn flush_pending_acks(&self, stack: &Arc<NetStack>) {
        if self.pending_acks.swap(0, Ordering::AcqRel) == 0 {
            return;
        }
        let mut batch: Vec<Arc<TcpSocket>> = Vec::new();
        for shard_lock in &self.conns {
            batch.clear();
            {
                let shard = shard_lock.lock();
                if shard.is_empty() {
                    continue;
                }
                for e in shard.iter() {
                    batch.push(Arc::clone(&e.sock));
                }
            }
            for sock in batch.drain(..) {
                sock.flush_pending_ack(stack);
            }
        }
    }

    /// Format Linux-compatible `/proc/net/tcp` snapshot of IPv4 listeners and active connections.
    pub fn proc_summary(&self) -> String {
        let mut out = String::from(
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n",
        );
        let mut sl = 0usize;

        for lshard_lock in &self.listeners {
            let entries: Vec<(Ipv4Addr, u16)> = {
                let shard = lshard_lock.lock();
                shard
                    .iter()
                    .filter(|l| l.sock.strong_count() > 0)
                    .filter_map(|l| match l.local_ip {
                        IpAddr::V4(v4) => Some((v4, l.local_port)),
                        IpAddr::V6(v6) => ipv6::to_ipv4_mapped(v6).map(|v4| (v4, l.local_port)),
                    })
                    .collect()
            };
            for (lip, lport) in entries {
                let l_hex = u32::from_le_bytes(lip.0);
                let _ = writeln!(
                    out,
                    "{sl:4}: {l_hex:08X}:{lport:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 0"
                );
                sl += 1;
            }
        }

        for cshard_lock in &self.conns {
            let socks: Vec<(Ipv4Addr, u16, Ipv4Addr, u16, Arc<TcpSocket>)> = {
                let shard = cshard_lock.lock();
                shard
                    .iter()
                    .filter_map(|e| {
                        let lip = match e.tuple.local_ip {
                            IpAddr::V4(v4) => v4,
                            IpAddr::V6(v6) => ipv6::to_ipv4_mapped(v6)?,
                        };
                        let rip = match e.tuple.remote_ip {
                            IpAddr::V4(v4) => v4,
                            IpAddr::V6(v6) => ipv6::to_ipv4_mapped(v6)?,
                        };
                        Some((
                            lip,
                            e.tuple.local_port,
                            rip,
                            e.tuple.remote_port,
                            Arc::clone(&e.sock),
                        ))
                    })
                    .collect()
            };
            for (lip, lport, rip, rport, s) in socks {
                let (st_code, tx_q, rx_q) = {
                    let g = s.inner.lock();
                    let code: u8 = match g.state {
                        TcpState::Established => 1,
                        TcpState::SynSent => 2,
                        TcpState::SynRcvd => 3,
                        TcpState::FinWait1 => 4,
                        TcpState::FinWait2 => 5,
                        TcpState::TimeWait => 6,
                        TcpState::Closed => 7,
                        TcpState::CloseWait => 8,
                        TcpState::LastAck => 9,
                        TcpState::Listen => 10,
                        TcpState::Closing => 11,
                    };
                    (code, g.send_buf.len(), g.recv_buf.len())
                };
                let l_hex = u32::from_le_bytes(lip.0);
                let r_hex = u32::from_le_bytes(rip.0);
                let _ = writeln!(
                    out,
                    "{sl:4}: {l_hex:08X}:{lport:04X} {r_hex:08X}:{rport:04X} {st_code:02X} {tx_q:08X}:{rx_q:08X} 00:00000000 00000000     0        0 0"
                );
                sl += 1;
            }
        }
        out
    }

    /// Drive retransmission, persist, keepalive, and TIME_WAIT timers across all active TCP shards.
    pub fn poll_timers(&self, stack: &Arc<NetStack>, now_ns: u64) {
        if self.active_conns.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut batch: Vec<Arc<TcpSocket>> = Vec::new();
        for shard_lock in &self.conns {
            batch.clear();
            {
                let shard = shard_lock.lock();
                if shard.is_empty() {
                    continue;
                }
                for e in shard.iter() {
                    batch.push(Arc::clone(&e.sock));
                }
            }
            for sock in batch.drain(..) {
                sock.poll_timer(stack, now_ns);
            }
        }
    }
}

impl Default for TcpTable {
    fn default() -> Self {
        Self::new()
    }
}

fn tcp_addrs_overlap(a: IpAddr, a_v6only: bool, b: IpAddr, b_v6only: bool) -> bool {
    match (a, b) {
        (IpAddr::V4(x), IpAddr::V4(y)) => x == y || x.is_unspecified() || y.is_unspecified(),
        (IpAddr::V6(x), IpAddr::V6(y)) => x == y || x.is_unspecified() || y.is_unspecified(),
        (IpAddr::V6(v6), IpAddr::V4(_)) => v6.is_unspecified() && !a_v6only,
        (IpAddr::V4(_), IpAddr::V6(v6)) => v6.is_unspecified() && !b_v6only,
    }
}

fn send_stateless_rst(
    stack: &Arc<NetStack>,
    local_ip: IpAddr,
    remote_ip: IpAddr,
    hdr: &TcpHeader,
    payload_len: usize,
) {
    let (seq, ack, flags) = if (hdr.flags & TCP_ACK) != 0 {
        (hdr.ack_num, 0, TCP_RST)
    } else {
        let mut seg_len = payload_len as u32;
        if (hdr.flags & TCP_SYN) != 0 {
            seg_len += 1;
        }
        if (hdr.flags & TCP_FIN) != 0 {
            seg_len += 1;
        }
        (0, hdr.seq_num.wrapping_add(seg_len), TCP_RST | TCP_ACK)
    };
    let ip_pkt = TcpHeader::build_ip_packet(
        local_ip,
        remote_ip,
        IPV4_DEFAULT_TTL,
        hdr.dst_port,
        hdr.src_port,
        seq,
        ack,
        flags,
        0,
        &TcpOptions::default(),
        &[],
    );
    let _ = transmit_ip_packet(stack, remote_ip, ip_pkt);
}

struct TxSegment {
    dst_ip: IpAddr,
    ip_packet: Vec<u8>,
}

fn transmit_ip_packet(stack: &Arc<NetStack>, dst: IpAddr, ip_packet: Vec<u8>) -> SysResult<()> {
    match dst {
        IpAddr::V4(d) => stack.send_ipv4_packet(d, ip_packet),
        IpAddr::V6(d) => stack.send_ipv6_packet(d, ip_packet),
    }
}

fn transmit_batch(stack: &Arc<NetStack>, batch: Vec<TxSegment>) {
    for seg in batch {
        let _ = transmit_ip_packet(stack, seg.dst_ip, seg.ip_packet);
    }
}

/// An unacknowledged transmitted TCP segment tracked for retransmission & RTT measurement.
#[derive(Clone)]
struct UnackedSeg {
    seq: u32,
    flags: u8,
    data: Vec<u8>,
    opts: TcpOptions,
    sent_ns: u64,
    retransmits: u32,
    sacked: bool,
}

impl UnackedSeg {
    #[inline]
    fn seq_len(&self) -> u32 {
        let mut n = self.data.len() as u32;
        if (self.flags & TCP_SYN) != 0 {
            n += 1;
        }
        if (self.flags & TCP_FIN) != 0 {
            n += 1;
        }
        n
    }

    #[inline]
    fn end_seq(&self) -> u32 {
        self.seq.wrapping_add(self.seq_len())
    }
}

struct TcpInner {
    state: TcpState,
    local_ip: IpAddr,
    local_port: u16,
    remote_ip: IpAddr,
    remote_port: u16,
    bound: bool,
    conn_registered: bool,
    listen_registered: bool,

    // Sequence & window variables (RFC 793 + RFC 7323)
    iss: u32,
    snd_una: u32,
    snd_nxt: u32,
    snd_wnd: u32,
    snd_wl1: u32,
    snd_wl2: u32,
    irs: u32,
    rcv_nxt: u32,
    rcv_wnd_advertised: u32,

    mss: u16,
    user_maxseg: Option<u16>,
    snd_wscale: u8,
    rcv_wscale: u8,
    wscale_enabled: bool,
    sack_enabled: bool,
    pending_ack: bool,
    unacked_rx_segs: u16,

    // Buffers & queues
    recv_buf: ByteRing,
    ooo_segments: BTreeMap<u32, Vec<u8>>,
    ooo_fin_seq: Option<u32>,
    send_buf: VecDeque<u8>,
    unacked: VecDeque<UnackedSeg>,

    // Loopback direct fast-path peer cache
    loopback_peer: Option<Weak<TcpSocket>>,

    // Congestion control & timers
    cubic: CubicCc,
    rtt: RttEstimator,
    rto_deadline_ns: u64,
    persist_deadline_ns: u64,
    time_wait_deadline_ns: u64,
    last_rx_ns: u64,
    keepalive_probes_sent: u32,
    next_keepalive_ns: u64,

    // Listener queues (used when state == Listen)
    backlog: usize,
    syn_queue: Vec<Arc<TcpSocket>>,
    accept_queue: VecDeque<Arc<TcpSocket>>,
    parent_listener: Option<Weak<TcpSocket>>,

    // Shutdown / flags / options
    shut_rd: bool,
    shut_wr: bool,
    fin_pending: bool,
    fin_sent: bool,
    peer_fin: bool,
    user_closed: bool,
    so_error: i32,
    reuse_addr: bool,
    nodelay: bool,
    keepalive: bool,
    keepidle_s: u32,
    keepintvl_s: u32,
    keepcnt: u32,
    cork: bool,
    quickack: bool,
    linger_on: bool,
    linger_sec: i32,
    ip_tos: u8,
    v6only: bool,
    ttl: u8,
    rcvbuf_size: usize,
    sndbuf_size: usize,
    rcv_timeout_ns: Option<u64>,
    snd_timeout_ns: Option<u64>,

    // Stats / observability (also useful for tests!)
    retransmit_count: u64,
    fast_retransmit_count: u64,
}

impl TcpInner {
    fn new(domain: SockDomain) -> Self {
        let unspec = match domain {
            SockDomain::Inet => IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            _ => IpAddr::V6(Ipv6Addr::UNSPECIFIED),
        };
        let mss = match domain {
            SockDomain::Inet => TCP_MSS_V4,
            _ => TCP_MSS_V6,
        };
        Self {
            state: TcpState::Closed,
            local_ip: unspec,
            local_port: 0,
            remote_ip: unspec,
            remote_port: 0,
            bound: false,
            conn_registered: false,
            listen_registered: false,
            iss: 0,
            snd_una: 0,
            snd_nxt: 0,
            snd_wnd: 65535,
            snd_wl1: 0,
            snd_wl2: 0,
            irs: 0,
            rcv_nxt: 0,
            rcv_wnd_advertised: TCP_DEFAULT_RCVBUF as u32,
            mss,
            user_maxseg: None,
            snd_wscale: 0,
            rcv_wscale: TCP_DEFAULT_WSCALE,
            wscale_enabled: false,
            sack_enabled: false,
            pending_ack: false,
            unacked_rx_segs: 0,
            recv_buf: ByteRing::with_capacity(TCP_DEFAULT_RCVBUF),
            ooo_segments: BTreeMap::new(),
            ooo_fin_seq: None,
            send_buf: VecDeque::new(),
            unacked: VecDeque::new(),
            loopback_peer: None,
            cubic: CubicCc::new(mss),
            rtt: RttEstimator::new(),
            rto_deadline_ns: 0,
            persist_deadline_ns: 0,
            time_wait_deadline_ns: 0,
            last_rx_ns: 0,
            keepalive_probes_sent: 0,
            next_keepalive_ns: 0,
            backlog: 128,
            syn_queue: Vec::new(),
            accept_queue: VecDeque::new(),
            parent_listener: None,
            shut_rd: false,
            shut_wr: false,
            fin_pending: false,
            fin_sent: false,
            peer_fin: false,
            user_closed: false,
            so_error: 0,
            reuse_addr: false,
            nodelay: false,
            keepalive: false,
            keepidle_s: TCP_DEFAULT_KEEPIDLE_S,
            keepintvl_s: TCP_DEFAULT_KEEPINTVL_S,
            keepcnt: TCP_DEFAULT_KEEPCNT,
            cork: false,
            quickack: false,
            linger_on: false,
            linger_sec: 0,
            ip_tos: 0,
            v6only: false,
            ttl: match domain {
                SockDomain::Inet => IPV4_DEFAULT_TTL,
                _ => IPV6_DEFAULT_HOP_LIMIT,
            },
            rcvbuf_size: TCP_DEFAULT_RCVBUF,
            sndbuf_size: TCP_DEFAULT_SNDBUF,
            rcv_timeout_ns: None,
            snd_timeout_ns: None,
            retransmit_count: 0,
            fast_retransmit_count: 0,
        }
    }

    #[inline]
    fn four_tuple(&self) -> TcpFourTuple {
        TcpFourTuple {
            local_ip: self.local_ip,
            local_port: self.local_port,
            remote_ip: self.remote_ip,
            remote_port: self.remote_port,
        }
    }

    #[inline]
    fn rcv_window_raw(&self, is_syn: bool) -> u16 {
        let free = self.recv_buf.free_space() as u32;
        if is_syn || !self.wscale_enabled {
            free.min(u16::MAX as u32) as u16
        } else {
            (free >> self.rcv_wscale).min(u16::MAX as u32) as u16
        }
    }

    #[inline]
    fn rcv_window_bytes(&self) -> u32 {
        self.recv_buf.free_space() as u32
    }

    #[inline]
    fn bytes_in_flight(&self) -> u32 {
        self.snd_nxt.wrapping_sub(self.snd_una)
    }

    fn make_segment(
        &mut self,
        seq: u32,
        flags: u8,
        opts: &TcpOptions,
        payload: &[u8],
    ) -> TxSegment {
        let is_syn = (flags & TCP_SYN) != 0;
        let win = self.rcv_window_raw(is_syn);
        self.rcv_wnd_advertised = if is_syn || !self.wscale_enabled {
            win as u32
        } else {
            (win as u32) << self.rcv_wscale
        };
        let ack = if (flags & TCP_ACK) != 0 {
            self.pending_ack = false;
            self.unacked_rx_segs = 0;
            self.rcv_nxt
        } else {
            0
        };
        let ip_packet = TcpHeader::build_ip_packet(
            self.local_ip,
            self.remote_ip,
            self.ttl,
            self.local_port,
            self.remote_port,
            seq,
            ack,
            flags,
            win,
            opts,
            payload,
        );
        TxSegment {
            dst_ip: self.remote_ip,
            ip_packet,
        }
    }

    /// Build RFC 2018 SACK option blocks summarizing up to 4 disjoint out-of-order ranges.
    fn build_sack_options(&self) -> TcpOptions {
        let mut opts = TcpOptions::default();
        if !self.sack_enabled || self.ooo_segments.is_empty() {
            return opts;
        }
        // Collect (left, right) intervals ordered by relative offset ahead of `rcv_nxt`.
        let rcv_nxt = self.rcv_nxt;
        let mut ranges: Vec<(u32, u32, u32)> = self
            .ooo_segments
            .iter()
            .filter_map(|(&seq, data)| {
                if data.is_empty() || seq_le(seq.wrapping_add(data.len() as u32), rcv_nxt) {
                    return None;
                }
                let start = if seq_lt(seq, rcv_nxt) { rcv_nxt } else { seq };
                let end = seq.wrapping_add(data.len() as u32);
                let rel = start.wrapping_sub(rcv_nxt);
                Some((rel, start, end))
            })
            .collect();
        ranges.sort_unstable_by_key(|&(rel, _, _)| rel);

        let mut merged_count = 0usize;
        for (_, start, end) in ranges {
            if merged_count > 0 {
                let (prev_l, prev_r) = opts.sack_blocks[merged_count - 1];
                if seq_le(start, prev_r) {
                    if seq_gt(end, prev_r) {
                        opts.sack_blocks[merged_count - 1] = (prev_l, end);
                    }
                    continue;
                }
            }
            if merged_count >= 4 {
                break;
            }
            opts.sack_blocks[merged_count] = (start, end);
            merged_count += 1;
        }
        opts.sack_block_count = merged_count as u8;
        opts
    }

    /// Find the earliest unacknowledged segment that has not been SACKed by the peer.
    fn first_unsacked_unacked_mut(&mut self) -> Option<&mut UnackedSeg> {
        if let Some(idx) = self.unacked.iter().position(|seg| !seg.sacked) {
            self.unacked.get_mut(idx)
        } else {
            self.unacked.front_mut()
        }
    }

    /// Drain contiguous OOO data segments into `recv_buf`. Returns `true` if `rcv_nxt` advanced.
    fn drain_ooo_data(&mut self) -> bool {
        let mut advanced = false;
        loop {
            let next_key = self
                .ooo_segments
                .keys()
                .copied()
                .find(|&k| seq_le(k, self.rcv_nxt));
            let Some(k) = next_key else {
                break;
            };
            let Some(seg_data) = self.ooo_segments.remove(&k) else {
                break;
            };
            let skip = self.rcv_nxt.wrapping_sub(k) as usize;
            if skip >= seg_data.len() {
                continue;
            }
            let slice = &seg_data[skip..];
            let space = self.recv_buf.free_space();
            let take = slice.len().min(space);
            if take == 0 {
                self.ooo_segments.insert(self.rcv_nxt, slice.to_vec());
                r20_core::perf::inc(&r20_core::perf::PERF.tcp_ooo_pkts);
                break;
            }
            let written = self.recv_buf.write_bytes(&slice[..take]);
            self.rcv_nxt = self.rcv_nxt.wrapping_add(written as u32);
            advanced = true;
            if take < slice.len() {
                self.ooo_segments
                    .insert(self.rcv_nxt, slice[take..].to_vec());
                break;
            }
        }
        advanced
    }

    /// Consume `ooo_fin_seq` if `rcv_nxt` has reached it. Returns `true` if FIN was consumed.
    fn consume_pending_fin(&mut self, now_ns: u64) -> bool {
        if let Some(fseq) = self.ooo_fin_seq {
            if fseq == self.rcv_nxt {
                self.ooo_fin_seq = None;
                self.rcv_nxt = self.rcv_nxt.wrapping_add(1);
                self.peer_fin = true;
                match self.state {
                    TcpState::SynRcvd | TcpState::Established => {
                        self.state = TcpState::CloseWait;
                    }
                    TcpState::FinWait1 => {
                        if self.fin_sent && self.snd_una == self.snd_nxt {
                            self.state = TcpState::TimeWait;
                            self.time_wait_deadline_ns =
                                now_ns.saturating_add(TCP_TIME_WAIT_MS * 1_000_000);
                        } else {
                            self.state = TcpState::Closing;
                        }
                    }
                    TcpState::FinWait2 => {
                        self.state = TcpState::TimeWait;
                        self.time_wait_deadline_ns =
                            now_ns.saturating_add(TCP_TIME_WAIT_MS * 1_000_000);
                    }
                    TcpState::TimeWait => {
                        self.time_wait_deadline_ns =
                            now_ns.saturating_add(TCP_TIME_WAIT_MS * 1_000_000);
                    }
                    _ => {}
                }
                return true;
            }
        }
        false
    }

    /// Drain contiguous OOO segments into `recv_buf` and consume any newly reachable `ooo_fin_seq`.
    /// Returns `(data_advanced, fin_consumed)`.
    fn drain_ooo_and_fin(&mut self, now_ns: u64) -> (bool, bool) {
        let advanced = self.drain_ooo_data();
        let fin_consumed = self.consume_pending_fin(now_ns);
        (advanced, fin_consumed)
    }

    /// Flush queued `send_buf` data and pending FIN into outgoing segments respecting
    /// peer advertised window (`snd_wnd`) and CUBIC `cwnd`.
    fn flush_tx(&mut self, now_ns: u64, out: &mut Vec<TxSegment>) {
        if !matches!(self.state, TcpState::Established | TcpState::CloseWait) {
            return;
        }
        let mss = self.mss.max(TCP_MIN_MSS) as usize;

        loop {
            let eff_wnd = self.snd_wnd.min(self.cubic.cwnd());
            let in_flight = self.bytes_in_flight();
            let avail_wnd = eff_wnd.saturating_sub(in_flight) as usize;

            if !self.send_buf.is_empty() {
                if avail_wnd == 0 {
                    // Start zero-window persist timer if peer advertised 0 window and nothing is in flight.
                    if self.snd_wnd == 0 && self.unacked.is_empty() && self.persist_deadline_ns == 0 {
                        self.persist_deadline_ns =
                            now_ns.saturating_add(self.rtt.rto_ms * 1_000_000);
                    }
                    break;
                }
                self.persist_deadline_ns = 0;

                let chunk_len = self.send_buf.len().min(mss).min(avail_wnd);
                // TCP_CORK: hold partial segments until a full MSS is queued or cork/FIN completes.
                if self.cork && chunk_len < mss && !self.fin_pending && self.send_buf.len() < mss {
                    break;
                }
                // Nagle's algorithm: if !nodelay, data < mss, not finishing, and unacked data in flight, wait.
                if !self.nodelay
                    && chunk_len < mss
                    && !self.fin_pending
                    && self.send_buf.len() < mss
                    && !self.unacked.is_empty()
                {
                    break;
                }

                // Slice-copy chunk out of VecDeque without a byte-by-byte loop.
                let mut payload = vec![0u8; chunk_len];
                {
                    let (s1, s2) = self.send_buf.as_slices();
                    let n1 = chunk_len.min(s1.len());
                    payload[..n1].copy_from_slice(&s1[..n1]);
                    if n1 < chunk_len {
                        payload[n1..].copy_from_slice(&s2[..chunk_len - n1]);
                    }
                }
                self.send_buf.drain(..chunk_len);
                let seq = self.snd_nxt;
                self.snd_nxt = self.snd_nxt.wrapping_add(payload.len() as u32);
                let mut flags = TCP_ACK;
                if self.send_buf.is_empty() {
                    flags |= TCP_PSH;
                }

                let tx = self.make_segment(seq, flags, &TcpOptions::default(), &payload);
                out.push(tx);

                let was_empty = self.unacked.is_empty();
                self.unacked.push_back(UnackedSeg {
                    seq,
                    flags,
                    data: payload,
                    opts: TcpOptions::default(),
                    sent_ns: now_ns,
                    retransmits: 0,
                    sacked: false,
                });
                if was_empty {
                    self.rto_deadline_ns = now_ns.saturating_add(self.rtt.rto_ms * 1_000_000);
                }
            } else if self.fin_pending && !self.fin_sent {
                // All queued data sent; now emit FIN.
                self.fin_sent = true;
                let seq = self.snd_nxt;
                self.snd_nxt = self.snd_nxt.wrapping_add(1);
                let flags = TCP_FIN | TCP_ACK;
                let tx = self.make_segment(seq, flags, &TcpOptions::default(), &[]);
                out.push(tx);
                let was_empty = self.unacked.is_empty();
                self.unacked.push_back(UnackedSeg {
                    seq,
                    flags,
                    data: Vec::new(),
                    opts: TcpOptions::default(),
                    sent_ns: now_ns,
                    retransmits: 0,
                    sacked: false,
                });
                if was_empty {
                    self.rto_deadline_ns = now_ns.saturating_add(self.rtt.rto_ms * 1_000_000);
                }
                self.state = match self.state {
                    TcpState::Established => TcpState::FinWait1,
                    TcpState::CloseWait => TcpState::LastAck,
                    other => other,
                };
                break;
            } else {
                break;
            }
        }
    }

    /// Reassemble in-order payload + any newly contiguous OOO segments into `recv_buf`.
    /// Returns `true` if `rcv_nxt` advanced.
    fn ingest_payload(&mut self, mut seq: u32, mut payload: &[u8]) -> bool {
        let mut advanced = false;

        if !payload.is_empty() {
            if seq_lt(seq, self.rcv_nxt) {
                let overlap = self.rcv_nxt.wrapping_sub(seq) as usize;
                if overlap >= payload.len() {
                    payload = &[];
                } else {
                    payload = &payload[overlap..];
                    seq = self.rcv_nxt;
                }
            }

            if !payload.is_empty() {
                if seq == self.rcv_nxt {
                    let space = self.recv_buf.free_space();
                    let take = payload.len().min(space);
                    if take > 0 {
                        let written = self.recv_buf.write_bytes(&payload[..take]);
                        self.rcv_nxt = self.rcv_nxt.wrapping_add(written as u32);
                        advanced = true;
                    }
                } else if seq_gt(seq, self.rcv_nxt) {
                    let offset = seq.wrapping_sub(self.rcv_nxt) as usize;
                    if offset < self.recv_buf.capacity() && self.ooo_segments.len() < TCP_MAX_OOO_SEGMENTS {
                        let entry = self.ooo_segments.entry(seq).or_default();
                        if payload.len() > entry.len() {
                            *entry = payload.to_vec();
                        }
                    }
                }
            }
        }

        // Drain contiguous OOO segments now reachable from `rcv_nxt`.
        let ooo_adv = self.drain_ooo_data();
        advanced || ooo_adv
    }
}

/// Full RFC TCP socket (supports listening, active client, and accepted server connections).
pub struct TcpSocket {
    domain: SockDomain,
    stack: Weak<NetStack>,
    inner: IrqSpinLock<TcpInner>,
    rx_wait: NetWaitQueue,
    tx_wait: NetWaitQueue,
    accept_wait: NetWaitQueue,
    connect_wait: NetWaitQueue,
}

/// Result of attempting direct zero-packet loopback TCP send into a paired peer's `recv_buf`.
enum LoopbackSend {
    Sent(usize),
    WouldBlock(Arc<TcpSocket>, Option<u64>),
    Fallback,
}

impl TcpSocket {
    pub fn new(domain: SockDomain, stack: &Arc<NetStack>) -> Arc<Self> {
        Arc::new(Self {
            domain,
            stack: Arc::downgrade(stack),
            inner: IrqSpinLock::with_rank(TcpInner::new(domain), LockRank::Socket),
            rx_wait: NetWaitQueue::new(),
            tx_wait: NetWaitQueue::new(),
            accept_wait: NetWaitQueue::new(),
            connect_wait: NetWaitQueue::new(),
        })
    }

    #[inline]
    pub fn domain(&self) -> SockDomain {
        self.domain
    }

    #[inline]
    pub fn state(&self) -> TcpState {
        self.inner.lock().state
    }

    /// Diagnostic metrics for unit tests and observability.
    pub fn cwnd(&self) -> u32 {
        self.inner.lock().cubic.cwnd()
    }

    pub fn ssthresh(&self) -> u32 {
        self.inner.lock().cubic.ssthresh()
    }

    pub fn retransmit_count(&self) -> u64 {
        self.inner.lock().retransmit_count
    }

    pub fn fast_retransmit_count(&self) -> u64 {
        self.inner.lock().fast_retransmit_count
    }

    fn normalize_addr(&self, addr: &SocketAddr) -> SysResult<(IpAddr, u16)> {
        match (self.domain, addr) {
            (SockDomain::Inet, SocketAddr::V4(ip, port)) => Ok((IpAddr::V4(*ip), *port)),
            (SockDomain::Inet6, SocketAddr::V6(ip, port)) => Ok((IpAddr::V6(*ip), *port)),
            (SockDomain::Inet6, SocketAddr::V4(ip, port)) => {
                if self.inner.lock().v6only {
                    return Err(Errno::EAFNOSUPPORT);
                }
                Ok((IpAddr::V6(ipv6::from_ipv4_mapped(*ip)), *port))
            }
            _ => Err(Errno::EAFNOSUPPORT),
        }
    }

    fn format_addr(&self, ip: IpAddr, port: u16) -> SocketAddr {
        match (self.domain, ip) {
            (SockDomain::Inet, IpAddr::V4(v4)) => SocketAddr::V4(v4, port),
            (SockDomain::Inet6, IpAddr::V6(v6)) => SocketAddr::V6(v6, port),
            (SockDomain::Inet6, IpAddr::V4(v4)) => {
                SocketAddr::V6(ipv6::from_ipv4_mapped(v4), port)
            }
            (SockDomain::Inet, IpAddr::V6(v6)) => match ipv6::to_ipv4_mapped(v6) {
                Some(v4) => SocketAddr::V4(v4, port),
                None => SocketAddr::V6(v6, port),
            },
            _ => ip.to_socket_addr(port),
        }
    }

    pub fn bind(self: &Arc<Self>, addr: &SocketAddr) -> SysResult<()> {
        let (local_ip, req_port) = self.normalize_addr(addr)?;
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;

        let (reuse_addr, v6only) = {
            let inner = self.inner.lock();
            if inner.bound || inner.state != TcpState::Closed {
                return Err(Errno::EINVAL);
            }
            (inner.reuse_addr, inner.v6only)
        };

        let port = if req_port == 0 {
            stack.tcp_table().alloc_ephemeral_port(local_ip, v6only)?
        } else {
            if stack.tcp_table().is_port_in_use(
                local_ip,
                req_port,
                reuse_addr,
                v6only,
                Arc::as_ptr(self),
            ) {
                return Err(Errno::EADDRINUSE);
            }
            req_port
        };

        let mut inner = self.inner.lock();
        inner.local_ip = local_ip;
        inner.local_port = port;
        inner.bound = true;
        Ok(())
    }

    pub fn listen(self: &Arc<Self>, backlog: i32) -> SysResult<()> {
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;
        let bl = (backlog.max(1) as usize).clamp(1, 1024);

        let (local_ip, mut local_port, reuse_addr, v6only) = {
            let mut inner = self.inner.lock();
            match inner.state {
                TcpState::Listen => {
                    inner.backlog = bl;
                    return Ok(());
                }
                TcpState::Closed => {}
                _ => return Err(Errno::EINVAL),
            }
            (inner.local_ip, inner.local_port, inner.reuse_addr, inner.v6only)
        };

        if local_port == 0 {
            local_port = stack.tcp_table().alloc_ephemeral_port(local_ip, v6only)?;
        }

        stack
            .tcp_table()
            .register_listener(local_ip, local_port, reuse_addr, v6only, self)?;

        let mut inner = self.inner.lock();
        inner.local_port = local_port;
        inner.bound = true;
        inner.backlog = bl;
        inner.state = TcpState::Listen;
        inner.listen_registered = true;
        Ok(())
    }

    pub fn accept(self: &Arc<Self>, nonblock: bool) -> SysResult<(Arc<TcpSocket>, SocketAddr)> {
        let stack = self.stack.upgrade();
        if let Some(ref st) = stack {
            st.drain_loopback();
        }
        loop {
            let (timeout_ns, poll_nics) = {
                let mut inner = self.inner.lock();
                if inner.state != TcpState::Listen {
                    return Err(Errno::EINVAL);
                }
                if let Some(child) = inner.accept_queue.pop_front() {
                    drop(inner);
                    let peer = child.getpeername().unwrap_or(SocketAddr::Unspecified);
                    return Ok((child, peer));
                }
                if nonblock {
                    return Err(Errno::EAGAIN);
                }
                let is_lo_only = inner.local_ip.is_loopback();
                let need_nic = !is_lo_only
                    && stack.as_ref().map_or(false, |s| s.has_external_devices());
                (inner.rcv_timeout_ns, need_nic)
            };

            let st_ref = stack.clone();
            self.accept_wait.wait_until_with(
                || {
                    let inner = self.inner.lock();
                    !inner.accept_queue.is_empty() || inner.state != TcpState::Listen
                },
                || {
                    if let Some(ref st) = st_ref {
                        st.poll_devices();
                    }
                },
                timeout_ns,
                poll_nics,
            )?;
        }
    }

    pub fn connect(self: &Arc<Self>, addr: &SocketAddr, nonblock: bool) -> SysResult<()> {
        let (raw_dst_ip, dst_port) = self.normalize_addr(addr)?;
        if dst_port == 0 {
            return Err(Errno::ECONNREFUSED);
        }
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;
        let cfg = stack.config();

        // Map IPv4-mapped IPv6 destination onto IPv4 wire transport transparently.
        let dst_ip = match raw_dst_ip {
            IpAddr::V6(v6) => match ipv6::to_ipv4_mapped(v6) {
                Some(v4) => IpAddr::V4(v4),
                None => IpAddr::V6(v6),
            },
            IpAddr::V4(v4) => IpAddr::V4(v4),
        };

        // Fail immediately with ENETUNREACH when global IPv6 is unroutable so `curl`/`apk`/`dillo`
        // perform instant Happy-Eyeballs fallback to IPv4 instead of stalling on SYN retries.
        if let IpAddr::V6(v6) = dst_ip {
            if matches!(ipv6::route_ipv6(v6, &cfg), ipv6::Ipv6Route::Unreachable) {
                return Err(Errno::ENETUNREACH);
            }
        }

        let (src_ip, mut local_port, v6only) = {
            let inner = self.inner.lock();
            match inner.state {
                TcpState::Established => return Err(Errno::EISCONN),
                TcpState::SynSent | TcpState::SynRcvd => return Err(Errno::EALREADY),
                TcpState::Listen => return Err(Errno::EISCONN),
                TcpState::Closed => {}
                _ => return Err(Errno::EINVAL),
            }
            let src = match dst_ip {
                IpAddr::V4(d) => match inner.local_ip {
                    IpAddr::V4(l) if !l.is_unspecified() => IpAddr::V4(l),
                    IpAddr::V6(l) => IpAddr::V4(
                        ipv6::to_ipv4_mapped(l)
                            .filter(|v| !v.is_unspecified())
                            .unwrap_or_else(|| cfg.select_src_ipv4(d)),
                    ),
                    _ => IpAddr::V4(cfg.select_src_ipv4(d)),
                },
                IpAddr::V6(d) => match inner.local_ip {
                    IpAddr::V6(l) if !l.is_unspecified() => IpAddr::V6(l),
                    _ => IpAddr::V6(cfg.select_src_ipv6(d)),
                },
            };
            (src, inner.local_port, inner.v6only)
        };

        if local_port == 0 {
            local_port = stack.tcp_table().alloc_ephemeral_port(src_ip, v6only)?;
        }

        let tuple = TcpFourTuple {
            local_ip: src_ip,
            local_port,
            remote_ip: dst_ip,
            remote_port: dst_port,
        };
        let now_ns = stack.now_ns();
        let isn = stack.tcp_table().next_isn(now_ns);
        let default_mss = match dst_ip {
            IpAddr::V4(v) if v.is_loopback() => TCP_LOOPBACK_MSS_V4,
            IpAddr::V6(v) if v.is_loopback() => TCP_LOOPBACK_MSS_V6,
            IpAddr::V4(_) => TCP_MSS_V4,
            IpAddr::V6(_) => TCP_MSS_V6,
        };

        let syn_tx = {
            let mut inner = self.inner.lock();
            let mss = match inner.user_maxseg {
                Some(m) => m.clamp(TCP_MIN_MSS, default_mss),
                None => default_mss,
            };
            inner.local_ip = src_ip;
            inner.local_port = local_port;
            inner.remote_ip = dst_ip;
            inner.remote_port = dst_port;
            inner.bound = true;
            inner.mss = mss;
            inner.cubic.set_mss(mss);
            inner.iss = isn;
            inner.snd_una = isn;
            inner.snd_nxt = isn.wrapping_add(1);
            inner.state = TcpState::SynSent;
            inner.so_error = 0;

            let syn_opts = TcpOptions {
                mss: Some(mss),
                window_scale: Some(inner.rcv_wscale),
                sack_permitted: true,
                ..TcpOptions::default()
            };
            let tx = inner.make_segment(isn, TCP_SYN, &syn_opts, &[]);
            inner.unacked.push_back(UnackedSeg {
                seq: isn,
                flags: TCP_SYN,
                data: Vec::new(),
                opts: syn_opts,
                sent_ns: now_ns,
                retransmits: 0,
                sacked: false,
            });
            inner.rto_deadline_ns = now_ns.saturating_add(inner.rtt.rto_ms * 1_000_000);
            inner.conn_registered = true;
            tx
        };

        if let Err(e) = stack.tcp_table().register_conn(tuple, Arc::clone(self)) {
            let mut inner = self.inner.lock();
            inner.state = TcpState::Closed;
            inner.conn_registered = false;
            inner.unacked.clear();
            return Err(e);
        }

        // Transmit SYN with no locks held (for loopback this synchronously drains the 3-way handshake!).
        let _ = transmit_ip_packet(&stack, syn_tx.dst_ip, syn_tx.ip_packet);

        let poll_nics = !dst_ip.is_loopback() && stack.has_external_devices();
        loop {
            let timeout_ns = {
                let mut inner = self.inner.lock();
                match inner.state {
                    TcpState::Established | TcpState::CloseWait => return Ok(()),
                    TcpState::Closed => {
                        let e = inner.so_error;
                        inner.so_error = 0;
                        return Err(Errno::from_i32(e).unwrap_or(Errno::ECONNREFUSED));
                    }
                    _ => {
                        if nonblock {
                            return Err(Errno::EINPROGRESS);
                        }
                        inner.snd_timeout_ns
                    }
                }
            };

            let st_ref = Arc::clone(&stack);
            self.connect_wait.wait_until_with(
                || {
                    let inner = self.inner.lock();
                    !matches!(inner.state, TcpState::SynSent | TcpState::SynRcvd)
                },
                || {
                    if poll_nics {
                        st_ref.poll_devices();
                    } else {
                        st_ref.drain_loopback();
                    }
                },
                timeout_ns,
                poll_nics,
            )?;
        }
    }

    /// Zero-allocation direct-copy fast path for steady-state loopback (`127.0.0.1` / `::1`)
    /// TCP connections when loopback is neither paused nor fault-filtered.
    ///
    /// Acquires `(self.inner, peer.inner)` atomically in canonical pointer-address order so
    /// peer window/sequence state and sender sequence/window state update in one critical section
    /// with zero SMP race windows and zero deadlock risk.
    ///
    /// Returns:
    /// - `LoopbackSend::Sent(n)`: `n` bytes delivered directly into peer `recv_buf`.
    /// - `LoopbackSend::WouldBlock(peer, timeout_ns)`: peer `recv_buf` is full; caller should wait
    ///   for the peer reader to drain instead of dropping back to slow IPv4/checksum framing.
    /// - `LoopbackSend::Fallback`: not eligible for loopback fast-path; use standard TCP path.
    fn try_loopback_fast_send(
        self: &Arc<Self>,
        stack: &Arc<NetStack>,
        data: &[u8],
    ) -> LoopbackSend {
        if !stack.loopback().fast_path_allowed() {
            return LoopbackSend::Fallback;
        }
        let (rev_tuple, cached_peer) = {
            let inner = self.inner.lock();
            if inner.state != TcpState::Established
                || !inner.local_ip.is_loopback()
                || !inner.remote_ip.is_loopback()
                || !inner.send_buf.is_empty()
                || !inner.unacked.is_empty()
                || inner.shut_wr
                || inner.fin_pending
                || inner.so_error != 0
            {
                return LoopbackSend::Fallback;
            }
            let rev = TcpFourTuple {
                local_ip: inner.remote_ip,
                local_port: inner.remote_port,
                remote_ip: inner.local_ip,
                remote_port: inner.local_port,
            };
            (rev, inner.loopback_peer.clone())
        };

        let Some(peer) = cached_peer
            .and_then(|w| w.upgrade())
            .or_else(|| stack.tcp_table().lookup_conn(rev_tuple))
        else {
            return LoopbackSend::Fallback;
        };

        // Reject self-connected loopback sockets so we never double-lock the same mutex.
        if Arc::ptr_eq(self, &peer) {
            return LoopbackSend::Fallback;
        }

        let outcome = {
            // Canonical pointer-address lock ordering across all TcpSocket pairs (deadlock-free).
            let self_addr = Arc::as_ptr(self) as usize;
            let peer_addr = Arc::as_ptr(&peer) as usize;
            let (mut s_guard, mut p_guard) = if self_addr < peer_addr {
                let s = self.inner.lock();
                let p = peer.inner.lock();
                (s, p)
            } else {
                let p = peer.inner.lock();
                let s = self.inner.lock();
                (s, p)
            };

            if s_guard.loopback_peer.is_none() {
                s_guard.loopback_peer = Some(Arc::downgrade(&peer));
            }
            if p_guard.loopback_peer.is_none() {
                p_guard.loopback_peer = Some(Arc::downgrade(self));
            }

            if s_guard.state != TcpState::Established
                || !s_guard.send_buf.is_empty()
                || !s_guard.unacked.is_empty()
                || s_guard.shut_wr
                || s_guard.fin_pending
                || s_guard.so_error != 0
                || p_guard.state != TcpState::Established
                || p_guard.rcv_nxt != s_guard.snd_nxt
                || !p_guard.ooo_segments.is_empty()
                || p_guard.shut_rd
                || p_guard.user_closed
            {
                LoopbackSend::Fallback
            } else {
                let written = p_guard.recv_buf.write_bytes(data);
                if written > 0 {
                    let w32 = written as u32;
                    p_guard.rcv_nxt = p_guard.rcv_nxt.wrapping_add(w32);
                    let new_free = p_guard.recv_buf.free_space() as u32;
                    p_guard.rcv_wnd_advertised = new_free;

                    s_guard.snd_una = s_guard.snd_una.wrapping_add(w32);
                    s_guard.snd_nxt = s_guard.snd_nxt.wrapping_add(w32);
                    s_guard.snd_wnd = new_free;
                    s_guard.snd_wl1 = p_guard.snd_nxt;
                    s_guard.snd_wl2 = s_guard.snd_una;
                    LoopbackSend::Sent(written)
                } else {
                    p_guard.rcv_wnd_advertised = 0;
                    s_guard.snd_wnd = 0;
                    LoopbackSend::WouldBlock(Arc::clone(&peer), s_guard.snd_timeout_ns)
                }
            }
        };

        if let LoopbackSend::Sent(n) = outcome {
            if n > 0 {
                peer.rx_wait.wake_all();
            }
        }
        outcome
    }

    pub fn send(self: &Arc<Self>, buf: &[u8], flags: u32, nonblock: bool) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;
        let dontwait = nonblock || (flags & MSG_DONTWAIT) != 0;

        loop {
            match self.try_loopback_fast_send(&stack, buf) {
                LoopbackSend::Sent(n) => return Ok(n),
                LoopbackSend::WouldBlock(peer, timeout_ns) => {
                    if dontwait {
                        // Preserve POSIX non-blocking `SO_SNDBUF` queuing semantics when peer
                        // `recv_buf` is momentarily full (fallback queues into `self.send_buf`).
                        break;
                    }
                    self.tx_wait.wait_until_with(
                        || {
                            let p = peer.inner.lock();
                            p.recv_buf.free_space() > 0
                                || p.shut_rd
                                || p.user_closed
                                || p.state != TcpState::Established
                        },
                        || {},
                        timeout_ns,
                        false,
                    )?;
                    continue;
                }
                LoopbackSend::Fallback => break,
            }
        }

        let mut total_written = 0usize;
        loop {
            let mut tx_batch = Vec::new();
            let (timeout_ns, poll_nics) = {
                let mut inner = self.inner.lock();
                if inner.so_error != 0 {
                    let e = inner.so_error;
                    inner.so_error = 0;
                    if total_written > 0 {
                        return Ok(total_written);
                    }
                    return Err(Errno::from_i32(e).unwrap_or(Errno::ECONNRESET));
                }
                match inner.state {
                    TcpState::Established | TcpState::CloseWait => {
                        if inner.shut_wr || inner.fin_pending {
                            return Err(Errno::EPIPE);
                        }
                    }
                    TcpState::Closed => {
                        return Err(if inner.user_closed || inner.peer_fin {
                            Errno::EPIPE
                        } else {
                            Errno::ENOTCONN
                        });
                    }
                    TcpState::Listen | TcpState::SynSent | TcpState::SynRcvd => {
                        return Err(Errno::ENOTCONN);
                    }
                    _ => return Err(Errno::EPIPE),
                }

                let free = inner.sndbuf_size.saturating_sub(inner.send_buf.len());
                if free > 0 {
                    let take = (buf.len() - total_written).min(free);
                    inner
                        .send_buf
                        .extend(&buf[total_written..total_written + take]);
                    total_written += take;
                    let now_ns = stack.now_ns();
                    inner.flush_tx(now_ns, &mut tx_batch);
                }
                let need_nic = !inner.remote_ip.is_loopback() && stack.has_external_devices();
                (inner.snd_timeout_ns, need_nic)
            };

            if !tx_batch.is_empty() {
                transmit_batch(&stack, tx_batch);
            }

            if total_written > 0 {
                return Ok(total_written);
            }
            if dontwait {
                return Err(Errno::EAGAIN);
            }

            let st_ref = Arc::clone(&stack);
            self.tx_wait.wait_until_with(
                || {
                    let inner = self.inner.lock();
                    inner.send_buf.len() < inner.sndbuf_size
                        || inner.shut_wr
                        || inner.so_error != 0
                        || !matches!(inner.state, TcpState::Established | TcpState::CloseWait)
                },
                || {
                    if poll_nics {
                        st_ref.poll_devices();
                    } else {
                        st_ref.drain_loopback();
                    }
                },
                timeout_ns,
                poll_nics,
            )?;
        }
    }

    pub fn recv(self: &Arc<Self>, buf: &mut [u8], flags: u32, nonblock: bool) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let stack = self.stack.upgrade();
        if let Some(ref st) = stack {
            st.drain_loopback();
        }
        let dontwait = nonblock || (flags & MSG_DONTWAIT) != 0;
        let peek = (flags & MSG_PEEK) != 0;
        let waitall = (flags & MSG_WAITALL) != 0 && !peek && !dontwait;

        let mut total_read = 0usize;
        loop {
            let mut win_update: Option<TxSegment> = None;
            let mut wake_loopback_tx: Option<Arc<TcpSocket>> = None;
            let mut wake_rx_fin = false;
            let (timeout_ns, poll_nics) = {
                let mut inner = self.inner.lock();
                if !inner.recv_buf.is_empty() {
                    if peek {
                        let copy = inner.recv_buf.peek_bytes(buf);
                        return Ok(copy);
                    } else {
                        let old_adv = inner.rcv_wnd_advertised;
                        let n = inner.recv_buf.read_bytes(&mut buf[total_read..]);
                        total_read += n;
                        // Re-drain any OOO segments / delayed FIN that were waiting for buffer space!
                        let now_ns = stack.as_ref().map_or(0, |s| s.now_ns());
                        let (ooo_adv, fin_consumed) = inner.drain_ooo_and_fin(now_ns);
                        if fin_consumed {
                            wake_rx_fin = true;
                        }
                        // Fast loopback peer wakeup: skip constructing/transmitting an IPv4 Window
                        // Update packet ONLY when peer is in direct fast-path (zero-window
                        // recovery with queued `send_buf` still emits standard Window Update ACKs).
                        let fast_lo_peer = if !ooo_adv
                            && !fin_consumed
                            && old_adv > 0
                            && inner.local_ip.is_loopback()
                            && inner.remote_ip.is_loopback()
                            && inner.state == TcpState::Established
                            && stack
                                .as_ref()
                                .map_or(false, |s| s.loopback().fast_path_allowed())
                        {
                            inner.loopback_peer.as_ref().and_then(|w| w.upgrade())
                        } else {
                            None
                        };
                        if let Some(lp) = fast_lo_peer {
                            inner.rcv_wnd_advertised = inner.recv_buf.free_space() as u32;
                            wake_loopback_tx = Some(lp);
                        } else {
                            // Also wake any loopback sender parked on `WouldBlock` when reopening
                            // from zero window while still emitting the RFC Window Update ACK.
                            if inner.local_ip.is_loopback() && inner.remote_ip.is_loopback() {
                                wake_loopback_tx =
                                    inner.loopback_peer.as_ref().and_then(|w| w.upgrade());
                            }
                            // Trigger Window Update ACK on zero-window reopen, small-window reopen,
                            // newly consumed OOO/FIN, or when advertised window had shrunk below
                            // half of `rcvbuf_size` and opened by >= min(128 KiB, rcvbuf/4).
                            // Avoid spamming standalone window updates when peer already has
                            // >= 50% of a 2 MiB window open.
                            let new_win_raw = inner.rcv_window_raw(false);
                            let new_adv = if inner.wscale_enabled {
                                (new_win_raw as u32) << inner.rcv_wscale
                            } else {
                                new_win_raw as u32
                            };
                            let mss32 = (inner.mss.max(TCP_MIN_MSS)) as u32;
                            let half_buf = (inner.rcvbuf_size as u32) / 2;
                            let quarter_buf = ((inner.rcvbuf_size as u32) / 4)
                                .min(128 * 1024)
                                .max(mss32.saturating_mul(2))
                                .min(half_buf.max(1024));
                            let small_step = mss32.saturating_mul(2).min(half_buf).max(1024);
                            let should_update = fin_consumed
                                || (ooo_adv && inner.recv_buf.free_space() > 0)
                                || (old_adv == 0 && new_adv >= mss32.min(half_buf).max(1024))
                                || (old_adv < mss32.saturating_mul(4)
                                    && new_adv >= old_adv.saturating_add(small_step))
                                || (old_adv < half_buf
                                    && new_adv >= old_adv.saturating_add(quarter_buf));
                            if should_update
                                && matches!(
                                    inner.state,
                                    TcpState::Established
                                        | TcpState::FinWait1
                                        | TcpState::FinWait2
                                        | TcpState::CloseWait
                                        | TcpState::Closing
                                        | TcpState::TimeWait
                                )
                            {
                                let seq = inner.snd_nxt;
                                let ack_opts = inner.build_sack_options();
                                win_update = Some(inner.make_segment(seq, TCP_ACK, &ack_opts, &[]));
                            }
                        }
                    }
                }

                if total_read > 0 && (!waitall || total_read == buf.len()) {
                    drop(inner);
                    if let Some(lp) = wake_loopback_tx {
                        lp.tx_wait.wake_all();
                    }
                    if let (Some(st), Some(wu)) = (&stack, win_update) {
                        let _ = transmit_ip_packet(st, wu.dst_ip, wu.ip_packet);
                    }
                    if wake_rx_fin {
                        self.rx_wait.wake_all();
                    }
                    return Ok(total_read);
                }

                if inner.so_error != 0 {
                    let e = inner.so_error;
                    inner.so_error = 0;
                    if total_read > 0 {
                        return Ok(total_read);
                    }
                    return Err(Errno::from_i32(e).unwrap_or(Errno::ECONNRESET));
                }

                if inner.peer_fin
                    || inner.shut_rd
                    || matches!(
                        inner.state,
                        TcpState::CloseWait
                            | TcpState::Closing
                            | TcpState::LastAck
                            | TcpState::TimeWait
                            | TcpState::Closed
                    )
                {
                    if total_read > 0 {
                        return Ok(total_read);
                    }
                    return match inner.state {
                        TcpState::Closed if !inner.peer_fin && !inner.shut_rd => Err(Errno::ENOTCONN),
                        _ => Ok(0),
                    };
                }

                if dontwait {
                    return if total_read > 0 {
                        Ok(total_read)
                    } else {
                        Err(Errno::EAGAIN)
                    };
                }
                let need_nic = !inner.remote_ip.is_loopback()
                    && stack.as_ref().map_or(false, |s| s.has_external_devices());
                (inner.rcv_timeout_ns, need_nic)
            };

            if let (Some(st), Some(wu)) = (&stack, win_update) {
                let _ = transmit_ip_packet(st, wu.dst_ip, wu.ip_packet);
            }

            let st_ref = stack.clone();
            self.rx_wait.wait_until_with(
                || {
                    let inner = self.inner.lock();
                    !inner.recv_buf.is_empty()
                        || inner.peer_fin
                        || inner.shut_rd
                        || inner.so_error != 0
                        || matches!(
                            inner.state,
                            TcpState::CloseWait
                                | TcpState::Closing
                                | TcpState::LastAck
                                | TcpState::TimeWait
                                | TcpState::Closed
                        )
                },
                || {
                    if let Some(ref st) = st_ref {
                        st.poll_devices();
                    }
                },
                timeout_ns,
                poll_nics,
            )?;
        }
    }

    pub fn shutdown(self: &Arc<Self>, how: i32) -> SysResult<()> {
        let stack = self.stack.upgrade();
        let mut tx_batch = Vec::new();
        let mut unreg_listen: Option<u16> = None;
        let mut unreg_conn: Option<TcpFourTuple> = None;
        let mut wake_lo_peer: Option<Arc<TcpSocket>> = None;

        {
            let mut inner = self.inner.lock();
            match how {
                SHUT_RD => inner.shut_rd = true,
                SHUT_WR => inner.shut_wr = true,
                SHUT_RDWR => {
                    inner.shut_rd = true;
                    inner.shut_wr = true;
                }
                _ => return Err(Errno::EINVAL),
            }
            if inner.shut_rd {
                wake_lo_peer = inner.loopback_peer.as_ref().and_then(|w| w.upgrade());
            }

            if inner.shut_wr {
                match inner.state {
                    TcpState::Established | TcpState::CloseWait => {
                        inner.fin_pending = true;
                        let now_ns = stack.as_ref().map_or(0, |s| s.now_ns());
                        inner.flush_tx(now_ns, &mut tx_batch);
                    }
                    TcpState::Listen => {
                        inner.state = TcpState::Closed;
                        if inner.listen_registered {
                            inner.listen_registered = false;
                            unreg_listen = Some(inner.local_port);
                        }
                    }
                    TcpState::SynSent => {
                        inner.state = TcpState::Closed;
                        if inner.conn_registered {
                            inner.conn_registered = false;
                            unreg_conn = Some(inner.four_tuple());
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(st) = stack {
            if let Some(port) = unreg_listen {
                st.tcp_table().unregister_listener(port, Arc::as_ptr(self));
            }
            if let Some(tuple) = unreg_conn {
                st.tcp_table().unregister_conn(tuple, Arc::as_ptr(self));
            }
            transmit_batch(&st, tx_batch);
        }

        if let Some(lp) = wake_lo_peer {
            lp.tx_wait.wake_all();
        }
        self.rx_wait.wake_all();
        self.tx_wait.wake_all();
        self.accept_wait.wake_all();
        self.connect_wait.wake_all();
        Ok(())
    }

    /// Invoked when the last user `SocketFile` handle referencing this TCP socket is dropped.
    pub fn close_handle(self: &Arc<Self>) {
        let stack = self.stack.upgrade();
        let mut tx_batch = Vec::new();
        let mut unreg_listen: Option<u16> = None;
        let mut unreg_conn: Option<TcpFourTuple> = None;
        let mut pending_children: Vec<Arc<TcpSocket>> = Vec::new();
        let wake_lo_peer: Option<Arc<TcpSocket>>;

        {
            let mut inner = self.inner.lock();
            if inner.user_closed {
                return;
            }
            inner.user_closed = true;
            inner.shut_rd = true;
            inner.shut_wr = true;
            wake_lo_peer = inner.loopback_peer.as_ref().and_then(|w| w.upgrade());

            match inner.state {
                TcpState::Listen => {
                    inner.state = TcpState::Closed;
                    if inner.listen_registered {
                        inner.listen_registered = false;
                        unreg_listen = Some(inner.local_port);
                    }
                    pending_children.extend(inner.syn_queue.drain(..));
                    pending_children.extend(inner.accept_queue.drain(..));
                }
                TcpState::Established | TcpState::CloseWait => {
                    if inner.linger_on && inner.linger_sec == 0 {
                        let seq = inner.snd_nxt;
                        let rst = inner.make_segment(
                            seq,
                            TCP_RST | TCP_ACK,
                            &TcpOptions::default(),
                            &[],
                        );
                        tx_batch.push(rst);
                        inner.state = TcpState::Closed;
                        inner.unacked.clear();
                        inner.send_buf.clear();
                        if inner.conn_registered {
                            inner.conn_registered = false;
                            unreg_conn = Some(inner.four_tuple());
                        }
                    } else {
                        inner.fin_pending = true;
                        let now_ns = stack.as_ref().map_or(0, |s| s.now_ns());
                        inner.flush_tx(now_ns, &mut tx_batch);
                    }
                }
                TcpState::SynSent | TcpState::SynRcvd => {
                    if inner.state == TcpState::SynRcvd {
                        let seq = inner.snd_nxt;
                        let rst =
                            inner.make_segment(seq, TCP_RST | TCP_ACK, &TcpOptions::default(), &[]);
                        tx_batch.push(rst);
                    }
                    inner.state = TcpState::Closed;
                    inner.unacked.clear();
                    if inner.conn_registered {
                        inner.conn_registered = false;
                        unreg_conn = Some(inner.four_tuple());
                    }
                }
                TcpState::Closed => {
                    if inner.conn_registered {
                        inner.conn_registered = false;
                        unreg_conn = Some(inner.four_tuple());
                    }
                }
                // FinWait1 / FinWait2 / Closing / LastAck / TimeWait remain in TcpTable until complete.
                _ => {}
            }
        }

        if let Some(ref st) = stack {
            if let Some(port) = unreg_listen {
                st.tcp_table().unregister_listener(port, Arc::as_ptr(self));
            }
            if let Some(tuple) = unreg_conn {
                st.tcp_table().unregister_conn(tuple, Arc::as_ptr(self));
            }
            transmit_batch(st, tx_batch);
        }

        for child in pending_children {
            child.abort_reset();
        }

        if let Some(lp) = wake_lo_peer {
            lp.tx_wait.wake_all();
        }
        self.rx_wait.wake_all();
        self.tx_wait.wake_all();
        self.accept_wait.wake_all();
        self.connect_wait.wake_all();
    }

    /// Abort a connection immediately with RST and remove its 4-tuple from `TcpTable.conns`.
    pub(crate) fn abort_reset(self: &Arc<Self>) {
        let stack = self.stack.upgrade();
        let mut tx_batch = Vec::new();
        let mut unreg_conn: Option<TcpFourTuple> = None;

        {
            let mut inner = self.inner.lock();
            if inner.state != TcpState::Closed && inner.remote_port != 0 {
                let seq = inner.snd_nxt;
                let rst = inner.make_segment(seq, TCP_RST | TCP_ACK, &TcpOptions::default(), &[]);
                tx_batch.push(rst);
            }
            inner.state = TcpState::Closed;
            inner.user_closed = true;
            inner.shut_rd = true;
            inner.shut_wr = true;
            inner.unacked.clear();
            inner.send_buf.clear();
            inner.ooo_segments.clear();
            inner.rto_deadline_ns = 0;
            inner.persist_deadline_ns = 0;
            inner.time_wait_deadline_ns = 0;
            if inner.conn_registered {
                inner.conn_registered = false;
                unreg_conn = Some(inner.four_tuple());
            }
        }

        if let Some(ref st) = stack {
            if let Some(tuple) = unreg_conn {
                st.tcp_table().unregister_conn(tuple, Arc::as_ptr(self));
            }
            transmit_batch(st, tx_batch);
        }

        self.rx_wait.wake_all();
        self.tx_wait.wake_all();
        self.accept_wait.wake_all();
        self.connect_wait.wake_all();
    }

    pub fn getsockname(&self) -> SysResult<SocketAddr> {
        let inner = self.inner.lock();
        Ok(self.format_addr(inner.local_ip, inner.local_port))
    }

    pub fn getpeername(&self) -> SysResult<SocketAddr> {
        let inner = self.inner.lock();
        if inner.remote_port == 0 || matches!(inner.state, TcpState::Closed | TcpState::Listen) {
            return Err(Errno::ENOTCONN);
        }
        Ok(self.format_addr(inner.remote_ip, inner.remote_port))
    }

    #[inline]
    pub fn poll_event_gen(&self) -> u64 {
        self.rx_wait.current_seq()
    }

    pub fn subscribe_poll(&self, wq: &Arc<WaitQueue>) {
        self.rx_wait.subscribe(wq);
        self.tx_wait.subscribe(wq);
        self.accept_wait.subscribe(wq);
        self.connect_wait.subscribe(wq);
    }

    pub fn poll(&self, events: PollEvents) -> PollEvents {
        let eval = |inner: &TcpInner| -> PollEvents {
            let mut ready = PollEvents::EMPTY;
            match inner.state {
                TcpState::Listen => {
                    if !inner.accept_queue.is_empty() {
                        ready |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
                    }
                }
                TcpState::SynSent | TcpState::SynRcvd => {}
                TcpState::Established => {
                    if !inner.recv_buf.is_empty() || inner.shut_rd {
                        ready |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
                    }
                    if !inner.shut_wr && inner.send_buf.len() < inner.sndbuf_size {
                        ready |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
                    }
                }
                TcpState::CloseWait => {
                    ready |= PollEvents::POLLIN | PollEvents::POLLRDNORM | PollEvents::POLLRDHUP;
                    if !inner.shut_wr && inner.send_buf.len() < inner.sndbuf_size {
                        ready |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
                    }
                }
                TcpState::FinWait1 | TcpState::FinWait2 => {
                    if !inner.recv_buf.is_empty() || inner.shut_rd {
                        ready |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
                    }
                }
                TcpState::Closing | TcpState::LastAck | TcpState::TimeWait | TcpState::Closed => {
                    ready |= PollEvents::POLLHUP | PollEvents::POLLIN | PollEvents::POLLRDNORM;
                    if inner.state == TcpState::Closed && inner.so_error != 0 {
                        ready |= PollEvents::POLLOUT | PollEvents::POLLWRNORM | PollEvents::POLLERR;
                    }
                    if inner.peer_fin {
                        ready |= PollEvents::POLLRDHUP;
                    }
                }
            }
            if inner.so_error != 0 {
                ready |= PollEvents::POLLERR
                    | PollEvents::POLLHUP
                    | PollEvents::POLLOUT
                    | PollEvents::POLLWRNORM;
            }
            let always = PollEvents::POLLERR | PollEvents::POLLHUP | PollEvents::POLLNVAL;
            ready & (events | always)
        };

        let (initial, need_nic) = {
            let inner = self.inner.lock();
            let nic = !inner.remote_ip.is_loopback() && !inner.local_ip.is_loopback();
            (eval(&inner), nic)
        };
        if !initial.is_empty() {
            return initial;
        }
        if let Some(st) = self.stack.upgrade() {
            if need_nic && st.has_external_devices() {
                st.poll_devices_throttled();
            } else {
                st.drain_loopback();
            }
        }
        let inner = self.inner.lock();
        eval(&inner)
    }

    // --- Protocol RX state machine ---

    fn handle_listen_segment(
        self: &Arc<Self>,
        stack: &Arc<NetStack>,
        src_ip: IpAddr,
        dst_ip: IpAddr,
        hdr: &TcpHeader,
        opts: &TcpOptions,
    ) {
        if (hdr.flags & TCP_RST) != 0 {
            return;
        }
        if (hdr.flags & TCP_ACK) != 0 {
            send_stateless_rst(stack, dst_ip, src_ip, hdr, 0);
            return;
        }
        if (hdr.flags & TCP_SYN) == 0 {
            return;
        }

        let now_ns = stack.now_ns();
        let isn = stack.tcp_table().next_isn(now_ns);
        let default_mss = match dst_ip {
            IpAddr::V4(v) if v.is_loopback() && src_ip.is_loopback() => TCP_LOOPBACK_MSS_V4,
            IpAddr::V6(v) if v.is_loopback() && src_ip.is_loopback() => TCP_LOOPBACK_MSS_V6,
            IpAddr::V4(_) => TCP_MSS_V4,
            IpAddr::V6(_) => TCP_MSS_V6,
        };
        let base_mss = match self.inner.lock().user_maxseg {
            Some(m) => m.clamp(TCP_MIN_MSS, default_mss),
            None => default_mss,
        };
        let peer_mss = opts.mss.unwrap_or(base_mss).clamp(TCP_MIN_MSS, base_mss);

        // Create child socket in SYN_RCVD before acquiring listener lock.
        let child = TcpSocket::new(self.domain, stack);
        let (tuple, syn_ack_tx) = {
            let mut c = child.inner.lock();
            c.local_ip = dst_ip;
            c.local_port = hdr.dst_port;
            c.remote_ip = src_ip;
            c.remote_port = hdr.src_port;
            c.bound = true;
            c.state = TcpState::SynRcvd;
            c.mss = peer_mss;
            c.cubic.set_mss(peer_mss);
            c.iss = isn;
            c.snd_una = isn;
            c.snd_nxt = isn.wrapping_add(1);
            c.irs = hdr.seq_num;
            c.rcv_nxt = hdr.seq_num.wrapping_add(1);
            // SYN window is never scaled per RFC 7323.
            c.snd_wnd = hdr.window as u32;
            c.snd_wl1 = hdr.seq_num;
            c.snd_wl2 = isn;

            if let Some(peer_ws) = opts.window_scale {
                c.wscale_enabled = true;
                c.snd_wscale = peer_ws.min(14);
                c.rcv_wscale = TCP_DEFAULT_WSCALE;
            } else {
                c.wscale_enabled = false;
                c.snd_wscale = 0;
                c.rcv_wscale = 0;
            }

            c.parent_listener = Some(Arc::downgrade(self));
            c.conn_registered = true;
            c.sack_enabled = opts.sack_permitted;
            c.last_rx_ns = now_ns;

            let sa_opts = TcpOptions {
                mss: Some(base_mss),
                window_scale: if c.wscale_enabled {
                    Some(c.rcv_wscale)
                } else {
                    None
                },
                sack_permitted: opts.sack_permitted,
                ..TcpOptions::default()
            };
            let tx = c.make_segment(isn, TCP_SYN | TCP_ACK, &sa_opts, &[]);
            c.unacked.push_back(UnackedSeg {
                seq: isn,
                flags: TCP_SYN | TCP_ACK,
                data: Vec::new(),
                opts: sa_opts,
                sent_ns: now_ns,
                retransmits: 0,
                sacked: false,
            });
            c.rto_deadline_ns = now_ns.saturating_add(c.rtt.rto_ms * 1_000_000);
            (c.four_tuple(), tx)
        };

        // Check backlog and insert into listener's syn_queue.
        {
            let mut l = self.inner.lock();
            if l.state != TcpState::Listen {
                return;
            }
            if l.syn_queue.len() + l.accept_queue.len() >= l.backlog {
                return;
            }
            l.syn_queue.push(Arc::clone(&child));
        }

        if stack.tcp_table().register_conn(tuple, Arc::clone(&child)).is_err() {
            let mut l = self.inner.lock();
            l.syn_queue.retain(|c| !Arc::ptr_eq(c, &child));
            return;
        }

        let _ = transmit_ip_packet(stack, syn_ack_tx.dst_ip, syn_ack_tx.ip_packet);
    }

    fn promote_syn_child(&self, child: Arc<TcpSocket>) {
        let rejected = {
            let mut l = self.inner.lock();
            l.syn_queue.retain(|c| !Arc::ptr_eq(c, &child));
            if l.state == TcpState::Listen && l.accept_queue.len() < l.backlog {
                l.accept_queue.push_back(child);
                None
            } else {
                Some(child)
            }
        };
        if let Some(child) = rejected {
            child.abort_reset();
        } else {
            self.accept_wait.wake_all();
        }
    }

    fn handle_segment(
        self: &Arc<Self>,
        stack: &Arc<NetStack>,
        hdr: &TcpHeader,
        opts: &TcpOptions,
        payload: &[u8],
        now_ns: u64,
    ) {
        let now_ms = now_ns / 1_000_000;
        let in_batch = stack.in_rx_batch();
        let mut tx_batch: Vec<TxSegment> = Vec::new();
        let mut wake_rx = false;
        let mut wake_tx = false;
        let mut wake_connect = false;
        let mut had_parent = false;
        let mut promote_parent: Option<Arc<TcpSocket>> = None;
        let mut unreg_tuple: Option<TcpFourTuple> = None;

        {
            let mut inner = self.inner.lock();
            let has_syn = (hdr.flags & TCP_SYN) != 0;
            let has_ack = (hdr.flags & TCP_ACK) != 0;
            let has_rst = (hdr.flags & TCP_RST) != 0;
            let has_fin = (hdr.flags & TCP_FIN) != 0;

            match inner.state {
                TcpState::Closed => {
                    return;
                }
                TcpState::SynSent => {
                    if has_ack && (seq_le(hdr.ack_num, inner.iss) || seq_gt(hdr.ack_num, inner.snd_nxt)) {
                        if !has_rst {
                            let rst = inner.make_segment(
                                hdr.ack_num,
                                TCP_RST,
                                &TcpOptions::default(),
                                &[],
                            );
                            tx_batch.push(rst);
                        }
                    } else if has_rst {
                        if has_ack {
                            inner.state = TcpState::Closed;
                            inner.so_error = Errno::ECONNREFUSED.as_i32();
                            inner.unacked.clear();
                            if inner.conn_registered {
                                inner.conn_registered = false;
                                unreg_tuple = Some(inner.four_tuple());
                            }
                            wake_connect = true;
                            wake_rx = true;
                            wake_tx = true;
                        }
                    } else if has_syn && has_ack {
                        inner.irs = hdr.seq_num;
                        inner.rcv_nxt = hdr.seq_num.wrapping_add(1);
                        inner.snd_una = hdr.ack_num;
                        // SYN-ACK window is unscaled per RFC 7323.
                        inner.snd_wnd = hdr.window as u32;
                        inner.snd_wl1 = hdr.seq_num;
                        inner.snd_wl2 = hdr.ack_num;
                        if let Some(peer_mss) = opts.mss {
                            let m = peer_mss.clamp(TCP_MIN_MSS, inner.mss);
                            inner.mss = m;
                            inner.cubic.set_mss(m);
                        }
                        if let Some(peer_ws) = opts.window_scale {
                            inner.wscale_enabled = true;
                            inner.snd_wscale = peer_ws.min(14);
                        } else {
                            inner.wscale_enabled = false;
                            inner.snd_wscale = 0;
                            inner.rcv_wscale = 0;
                        }

                        inner.sack_enabled = opts.sack_permitted;
                        inner.last_rx_ns = now_ns;
                        inner.keepalive_probes_sent = 0;
                        inner.next_keepalive_ns = 0;

                        if let Some(syn_seg) = inner.unacked.pop_front() {
                            if syn_seg.retransmits == 0 {
                                let rtt_us = now_ns.saturating_sub(syn_seg.sent_ns) / 1000;
                                inner.rtt.update(rtt_us);
                                inner.cubic.on_rtt_sample(rtt_us / 1000);
                            }
                        }
                        inner.rto_deadline_ns = 0;
                        inner.state = TcpState::Established;

                        // Send 3rd handshake ACK immediately.
                        let seq = inner.snd_nxt;
                        let ack_tx = inner.make_segment(
                            seq,
                            TCP_ACK,
                            &TcpOptions::default(),
                            &[],
                        );
                        tx_batch.push(ack_tx);
                        wake_connect = true;
                        wake_tx = true;
                    } else if has_syn && !has_ack {
                        // Simultaneous open: SynSent -> SynRcvd.
                        inner.irs = hdr.seq_num;
                        inner.rcv_nxt = hdr.seq_num.wrapping_add(1);
                        inner.state = TcpState::SynRcvd;
                        let iss = inner.iss;
                        let sa = inner.make_segment(
                            iss,
                            TCP_SYN | TCP_ACK,
                            &TcpOptions::default(),
                            &[],
                        );
                        tx_batch.push(sa);
                    }
                }
                TcpState::SynRcvd
                | TcpState::Established
                | TcpState::FinWait1
                | TcpState::FinWait2
                | TcpState::CloseWait
                | TcpState::Closing
                | TcpState::LastAck
                | TcpState::TimeWait => {
                    // 1. Handle RST.
                    if has_rst {
                        let acceptable = seq_ge(hdr.seq_num, inner.rcv_nxt)
                            && seq_le(
                                hdr.seq_num,
                                inner.rcv_nxt.wrapping_add(inner.rcv_window_bytes().max(1)),
                            );
                        if acceptable || hdr.seq_num == inner.rcv_nxt {
                            inner.state = TcpState::Closed;
                            inner.so_error = Errno::ECONNRESET.as_i32();
                            inner.unacked.clear();
                            if inner.conn_registered {
                                inner.conn_registered = false;
                                unreg_tuple = Some(inner.four_tuple());
                            }
                            wake_rx = true;
                            wake_tx = true;
                            wake_connect = true;
                        }
                    } else if has_syn && inner.state == TcpState::SynRcvd && hdr.seq_num == inner.irs {
                        // Duplicate SYN while in SynRcvd: retransmit SYN-ACK.
                        if let Some(sa) = inner.unacked.front().cloned() {
                            let tx = inner.make_segment(sa.seq, sa.flags, &sa.opts, &sa.data);
                            tx_batch.push(tx);
                        }
                    } else {
                        inner.last_rx_ns = now_ns;
                        inner.keepalive_probes_sent = 0;
                        inner.next_keepalive_ns = 0;

                        let mut need_ack = false;
                        let mut immediate_ack = false;

                        // Duplicate SYN+ACK in Established (our 3rd handshake ACK was lost on wire).
                        if has_syn && has_ack && inner.state == TcpState::Established {
                            need_ack = true;
                            immediate_ack = true;
                        }

                        // Apply incoming RFC 2018 SACK blocks to mark selectively acknowledged segments.
                        if opts.sack_block_count > 0 && !inner.unacked.is_empty() {
                            let cnt = (opts.sack_block_count as usize).min(4);
                            for &(sl, sr) in opts.sack_blocks.iter().take(cnt) {
                                if seq_lt(sl, sr) {
                                    for seg in inner.unacked.iter_mut() {
                                        if !seg.data.is_empty()
                                            && seq_ge(seg.seq, sl)
                                            && seq_le(seg.end_seq(), sr)
                                        {
                                            seg.sacked = true;
                                        }
                                    }
                                }
                            }
                        }

                        // 2. Process ACK field.
                        if has_ack {
                            if inner.state == TcpState::SynRcvd {
                                if seq_gt(hdr.ack_num, inner.snd_una)
                                    && seq_le(hdr.ack_num, inner.snd_nxt)
                                {
                                    inner.snd_una = hdr.ack_num;
                                    if let Some(sa) = inner.unacked.pop_front() {
                                        if sa.retransmits == 0 {
                                            let rtt_us = now_ns.saturating_sub(sa.sent_ns) / 1000;
                                            inner.rtt.update(rtt_us);
                                            inner.cubic.on_rtt_sample(rtt_us / 1000);
                                        }
                                    }
                                    inner.rto_deadline_ns = 0;
                                    inner.state = TcpState::Established;
                                    let scaled_wnd = if inner.wscale_enabled {
                                        (hdr.window as u32) << inner.snd_wscale
                                    } else {
                                        hdr.window as u32
                                    };
                                    inner.snd_wnd = scaled_wnd;
                                    inner.snd_wl1 = hdr.seq_num;
                                    inner.snd_wl2 = hdr.ack_num;
                                    if let Some(parent_weak) = inner.parent_listener.take() {
                                        had_parent = true;
                                        promote_parent = parent_weak.upgrade();
                                    }
                                    wake_connect = true;
                                    wake_tx = true;
                                } else {
                                    let rst = inner.make_segment(
                                        hdr.ack_num,
                                        TCP_RST,
                                        &TcpOptions::default(),
                                        &[],
                                    );
                                    tx_batch.push(rst);
                                }
                            } else if seq_gt(hdr.ack_num, inner.snd_una)
                                && seq_le(hdr.ack_num, inner.snd_nxt)
                            {
                                let acked = hdr.ack_num.wrapping_sub(inner.snd_una);
                                inner.snd_una = hdr.ack_num;

                                // Pop acknowledged segments and sample RTT on non-retransmitted segments.
                                let mut rtt_sample_us: Option<u64> = None;
                                while let Some(front) = inner.unacked.front() {
                                    if seq_le(front.end_seq(), inner.snd_una) {
                                        let seg = inner.unacked.pop_front().unwrap();
                                        if seg.retransmits == 0 {
                                            rtt_sample_us =
                                                Some(now_ns.saturating_sub(seg.sent_ns) / 1000);
                                        }
                                    } else if seq_lt(front.seq, inner.snd_una) {
                                        // Partial ACK of front data segment.
                                        let snd_una = inner.snd_una;
                                        let front_mut = inner.unacked.front_mut().unwrap();
                                        let cut = snd_una.wrapping_sub(front_mut.seq) as usize;
                                        if cut < front_mut.data.len() {
                                            front_mut.data.drain(..cut);
                                            front_mut.seq = snd_una;
                                            front_mut.sacked = false;
                                        }
                                        break;
                                    } else {
                                        break;
                                    }
                                }

                                if let Some(us) = rtt_sample_us {
                                    inner.rtt.update(us);
                                    inner.cubic.on_rtt_sample(us / 1000);
                                }
                                let is_partial_recovery_ack =
                                    inner.cubic.on_ack(hdr.ack_num, acked, now_ms);

                                // NewReno / SACK partial ACK in Fast Recovery: immediately retransmit
                                // the next unsacked segment without waiting for RTO!
                                if is_partial_recovery_ack {
                                    if let Some(seg) = inner.first_unsacked_unacked_mut() {
                                        seg.retransmits += 1;
                                        seg.sent_ns = now_ns;
                                        let (fseq, fflags, fopts, fdata) =
                                            (seg.seq, seg.flags, seg.opts, seg.data.clone());
                                        inner.retransmit_count += 1;
                                        inner.fast_retransmit_count += 1;
                                        r20_core::perf::inc(&r20_core::perf::PERF.tcp_retransmits);
                                        let tx = inner.make_segment(fseq, fflags, &fopts, &fdata);
                                        tx_batch.push(tx);
                                    }
                                }

                                if inner.unacked.is_empty() {
                                    inner.rto_deadline_ns = 0;
                                } else {
                                    inner.rto_deadline_ns =
                                        now_ns.saturating_add(inner.rtt.rto_ms * 1_000_000);
                                }

                                // Update send window.
                                let scaled_wnd = if inner.wscale_enabled {
                                    (hdr.window as u32) << inner.snd_wscale
                                } else {
                                    hdr.window as u32
                                };
                                inner.snd_wnd = scaled_wnd;
                                inner.snd_wl1 = hdr.seq_num;
                                inner.snd_wl2 = hdr.ack_num;

                                // State transitions when our FIN is acknowledged.
                                if inner.fin_sent && inner.snd_una == inner.snd_nxt {
                                    match inner.state {
                                        TcpState::FinWait1 => inner.state = TcpState::FinWait2,
                                        TcpState::Closing => {
                                            inner.state = TcpState::TimeWait;
                                            inner.time_wait_deadline_ns =
                                                now_ns.saturating_add(TCP_TIME_WAIT_MS * 1_000_000);
                                        }
                                        TcpState::LastAck => {
                                            inner.state = TcpState::Closed;
                                            if inner.conn_registered {
                                                inner.conn_registered = false;
                                                unreg_tuple = Some(inner.four_tuple());
                                            }
                                            wake_rx = true;
                                        }
                                        _ => {}
                                    }
                                }
                                wake_tx = true;
                            } else if hdr.ack_num == inner.snd_una {
                                // Check for window update vs duplicate ACK.
                                let scaled_wnd = if inner.wscale_enabled {
                                    (hdr.window as u32) << inner.snd_wscale
                                } else {
                                    hdr.window as u32
                                };
                                let wnd_updated = scaled_wnd != inner.snd_wnd
                                    && (seq_lt(inner.snd_wl1, hdr.seq_num)
                                        || (inner.snd_wl1 == hdr.seq_num
                                            && seq_le(inner.snd_wl2, hdr.ack_num)));
                                if wnd_updated {
                                    inner.snd_wnd = scaled_wnd;
                                    inner.snd_wl1 = hdr.seq_num;
                                    inner.snd_wl2 = hdr.ack_num;
                                    wake_tx = true;
                                } else if payload.is_empty()
                                    && !has_fin
                                    && !has_syn
                                    && !inner.unacked.is_empty()
                                {
                                    // Pure duplicate ACK -> check for Fast Retransmit (SACK-aware)!
                                    let snd_nxt = inner.snd_nxt;
                                    if inner.cubic.on_dup_ack(snd_nxt) {
                                        if let Some(seg) = inner.first_unsacked_unacked_mut() {
                                            seg.retransmits += 1;
                                            seg.sent_ns = now_ns;
                                            let (fseq, fflags, fopts, fdata) = (
                                                seg.seq,
                                                seg.flags,
                                                seg.opts,
                                                seg.data.clone(),
                                            );
                                            inner.retransmit_count += 1;
                                            inner.fast_retransmit_count += 1;
                                            let tx =
                                                inner.make_segment(fseq, fflags, &fopts, &fdata);
                                            tx_batch.push(tx);
                                            inner.rto_deadline_ns =
                                                now_ns.saturating_add(inner.rtt.rto_ms * 1_000_000);
                                        }
                                    }
                                }
                            }
                        }

                        // 0-byte incoming keepalive / zero-window probe (`seq < rcv_nxt`, e.g. `rcv_nxt - 1`):
                        // RFC 1122 requires an immediate ACK carrying current `rcv_nxt` & window.
                        if payload.is_empty()
                            && !has_fin
                            && !has_syn
                            && has_ack
                            && seq_lt(hdr.seq_num, inner.rcv_nxt)
                        {
                            need_ack = true;
                            immediate_ack = true;
                        }

                        // 3. Process incoming payload (in-order or out-of-order reassembly).
                        if matches!(
                            inner.state,
                            TcpState::Established | TcpState::FinWait1 | TcpState::FinWait2
                        ) && !payload.is_empty()
                        {
                            let old_rcv_nxt = inner.rcv_nxt;
                            let was_empty = inner.recv_buf.is_empty();
                            let advanced = inner.ingest_payload(hdr.seq_num, payload);
                            if advanced && (!in_batch || was_empty) {
                                wake_rx = true;
                            }
                            // ALWAYS schedule an ACK on data arrival (including when `recv_buf` is
                            // full so the peer receives an immediate `win=0` ACK instead of RTO!).
                            need_ack = true;
                            if !advanced
                                || seq_gt(hdr.seq_num, old_rcv_nxt)
                                || seq_lt(hdr.seq_num, old_rcv_nxt)
                                || inner.recv_buf.free_space() == 0
                                || !inner.ooo_segments.is_empty()
                                || inner.quickack
                            {
                                immediate_ack = true;
                            }
                        }

                        // 4. Process FIN (including delayed FIN once OOO gap closes).
                        if has_fin {
                            let fin_seq = hdr.seq_num.wrapping_add(payload.len() as u32);
                            if fin_seq == inner.rcv_nxt {
                                inner.ooo_fin_seq = Some(fin_seq);
                            } else if seq_gt(fin_seq, inner.rcv_nxt) {
                                inner.ooo_fin_seq = Some(fin_seq);
                                need_ack = true;
                                immediate_ack = true;
                            } else {
                                // Retransmitted FIN already processed: re-ACK immediately.
                                need_ack = true;
                                immediate_ack = true;
                            }
                        }

                        if inner.consume_pending_fin(now_ns) {
                            need_ack = true;
                            immediate_ack = true;
                            wake_rx = true;
                        }

                        // 5. Try to pump any queued outgoing data/FIN before emitting standalone ACK.
                        let before_flush = tx_batch.len();
                        inner.flush_tx(now_ns, &mut tx_batch);
                        // If flush_tx already emitted a segment carrying ACK with the updated rcv_nxt,
                        // we don't need an extra empty ACK!
                        if need_ack && tx_batch.len() == before_flush && inner.state != TcpState::Closed {
                            // Inside a NIC RX burst, coalesce pure in-order ACKs up to 32 segments
                            // whenever receive window headroom is ample (>= 64 KiB); `poll_devices`
                            // always flushes all pending ACKs at the end of every RX pass.
                            if in_batch
                                && !immediate_ack
                                && inner.unacked_rx_segs < 32
                                && inner.recv_buf.free_space()
                                    >= (inner.rcvbuf_size / 4).min(65_536)
                            {
                                inner.pending_ack = true;
                                inner.unacked_rx_segs = inner.unacked_rx_segs.saturating_add(1);
                                stack.tcp_table().note_pending_ack();
                            } else {
                                let seq = inner.snd_nxt;
                                let ack_opts = inner.build_sack_options();
                                let ack_tx = inner.make_segment(seq, TCP_ACK, &ack_opts, &[]);
                                tx_batch.push(ack_tx);
                            }
                        }
                    }
                }
                TcpState::Listen => {}
            }
        }

        // Perform all cross-object work AFTER releasing `self.inner`.
        if let Some(tuple) = unreg_tuple {
            stack.tcp_table().unregister_conn(tuple, Arc::as_ptr(self));
        }
        if let Some(parent) = promote_parent {
            parent.promote_syn_child(Arc::clone(self));
        } else if had_parent {
            self.abort_reset();
        }
        transmit_batch(stack, tx_batch);

        if wake_rx {
            self.rx_wait.wake_all();
        }
        if wake_tx {
            self.tx_wait.wake_all();
        }
        if wake_connect {
            self.connect_wait.wake_all();
        }
    }

    fn poll_timer(self: &Arc<Self>, stack: &Arc<NetStack>, now_ns: u64) {
        let mut tx_batch = Vec::new();
        let mut unreg_tuple: Option<TcpFourTuple> = None;
        let mut wake_all = false;

        {
            let mut inner = self.inner.lock();
            match inner.state {
                TcpState::Closed | TcpState::Listen => return,
                TcpState::TimeWait => {
                    if inner.time_wait_deadline_ns != 0 && now_ns >= inner.time_wait_deadline_ns {
                        inner.state = TcpState::Closed;
                        if inner.conn_registered {
                            inner.conn_registered = false;
                            unreg_tuple = Some(inner.four_tuple());
                        }
                        wake_all = true;
                    }
                }
                _ => {
                    // Retransmission timer check.
                    if inner.rto_deadline_ns != 0
                        && now_ns >= inner.rto_deadline_ns
                        && !inner.unacked.is_empty()
                    {
                        let retries = inner.unacked.front().unwrap().retransmits;
                        if retries >= TCP_MAX_RETRANSMITS {
                            let seq = inner.snd_nxt;
                            let rst = inner.make_segment(
                                seq,
                                TCP_RST | TCP_ACK,
                                &TcpOptions::default(),
                                &[],
                            );
                            tx_batch.push(rst);
                            inner.state = TcpState::Closed;
                            inner.so_error = Errno::ETIMEDOUT.as_i32();
                            inner.unacked.clear();
                            inner.rto_deadline_ns = 0;
                            if inner.conn_registered {
                                inner.conn_registered = false;
                                unreg_tuple = Some(inner.four_tuple());
                            }
                            wake_all = true;
                        } else {
                            let snd_nxt = inner.snd_nxt;
                            inner.cubic.on_loss(true, snd_nxt);
                            inner.rtt.backoff();
                            let rto_ns = inner.rtt.rto_ms * 1_000_000;
                            let front = inner.unacked.front_mut().unwrap();
                            front.retransmits += 1;
                            front.sent_ns = now_ns;
                            let (fseq, fflags, fopts, fdata) =
                                (front.seq, front.flags, front.opts, front.data.clone());
                            inner.retransmit_count += 1;
                            r20_core::perf::inc(&r20_core::perf::PERF.tcp_retransmits);
                            let tx = inner.make_segment(fseq, fflags, &fopts, &fdata);
                            tx_batch.push(tx);
                            inner.rto_deadline_ns = now_ns.saturating_add(rto_ns);
                        }
                    } else if inner.persist_deadline_ns != 0
                        && now_ns >= inner.persist_deadline_ns
                        && inner.snd_wnd == 0
                        && !inner.send_buf.is_empty()
                    {
                        // Zero-window probe: elicit peer window update ACK.
                        let probe_seq = inner.snd_una.wrapping_sub(1);
                        let probe = inner.make_segment(
                            probe_seq,
                            TCP_ACK,
                            &TcpOptions::default(),
                            &[],
                        );
                        tx_batch.push(probe);
                        inner.persist_deadline_ns =
                            now_ns.saturating_add((inner.rtt.rto_ms * 2).min(5_000) * 1_000_000);
                    } else if inner.keepalive
                        && matches!(inner.state, TcpState::Established | TcpState::CloseWait)
                        && inner.unacked.is_empty()
                    {
                        let idle_ns = (inner.keepidle_s.max(1) as u64).saturating_mul(1_000_000_000);
                        let intvl_ns =
                            (inner.keepintvl_s.max(1) as u64).saturating_mul(1_000_000_000);
                        let deadline = if inner.keepalive_probes_sent == 0 {
                            inner.last_rx_ns.saturating_add(idle_ns)
                        } else {
                            inner.next_keepalive_ns
                        };
                        if deadline != 0 && now_ns >= deadline {
                            if inner.keepalive_probes_sent >= inner.keepcnt.max(1) {
                                let seq = inner.snd_nxt;
                                let rst = inner.make_segment(
                                    seq,
                                    TCP_RST | TCP_ACK,
                                    &TcpOptions::default(),
                                    &[],
                                );
                                tx_batch.push(rst);
                                inner.state = TcpState::Closed;
                                inner.so_error = Errno::ETIMEDOUT.as_i32();
                                inner.unacked.clear();
                                inner.rto_deadline_ns = 0;
                                if inner.conn_registered {
                                    inner.conn_registered = false;
                                    unreg_tuple = Some(inner.four_tuple());
                                }
                                wake_all = true;
                            } else {
                                let probe_seq = inner.snd_una.wrapping_sub(1);
                                let probe = inner.make_segment(
                                    probe_seq,
                                    TCP_ACK,
                                    &TcpOptions::default(),
                                    &[],
                                );
                                tx_batch.push(probe);
                                inner.keepalive_probes_sent += 1;
                                inner.next_keepalive_ns = now_ns.saturating_add(intvl_ns);
                            }
                        }
                    }
                }
            }
        }

        if let Some(tuple) = unreg_tuple {
            stack.tcp_table().unregister_conn(tuple, Arc::as_ptr(self));
        }
        transmit_batch(stack, tx_batch);
        if wake_all {
            self.rx_wait.wake_all();
            self.tx_wait.wake_all();
            self.connect_wait.wake_all();
        }
    }

    /// Flush a coalesced delayed ACK at the end of a NIC RX polling batch.
    fn flush_pending_ack(&self, stack: &Arc<NetStack>) {
        let ack_opt = {
            let mut inner = self.inner.lock();
            if inner.pending_ack && inner.state != TcpState::Closed {
                let seq = inner.snd_nxt;
                let opts = inner.build_sack_options();
                Some(inner.make_segment(seq, TCP_ACK, &opts, &[]))
            } else {
                None
            }
        };
        if let Some(ack_tx) = ack_opt {
            let _ = transmit_ip_packet(stack, ack_tx.dst_ip, ack_tx.ip_packet);
        }
    }

    /// Propagate an ICMP Destination Unreachable error onto a `SynSent` connection.
    fn handle_icmp_error(self: &Arc<Self>, stack: &Arc<NetStack>, err: Errno) {
        let unreg_tuple = {
            let mut inner = self.inner.lock();
            if inner.state != TcpState::SynSent {
                return;
            }
            inner.state = TcpState::Closed;
            inner.so_error = err.as_i32();
            inner.unacked.clear();
            inner.rto_deadline_ns = 0;
            if inner.conn_registered {
                inner.conn_registered = false;
                Some(inner.four_tuple())
            } else {
                None
            }
        };
        if let Some(tuple) = unreg_tuple {
            stack.tcp_table().unregister_conn(tuple, Arc::as_ptr(self));
        }
        self.connect_wait.wake_all();
        self.rx_wait.wake_all();
        self.tx_wait.wake_all();
    }

    /// Number of bytes currently buffered and immediately readable (`FIONREAD` / `SIOCINQ`).
    pub fn readable_bytes(&self) -> usize {
        self.inner.lock().recv_buf.len()
    }

    // --- Socket option helpers ---

    pub fn set_reuse_addr(&self, val: bool) {
        self.inner.lock().reuse_addr = val;
    }

    pub fn reuse_addr(&self) -> bool {
        self.inner.lock().reuse_addr
    }

    pub fn set_nodelay(&self, val: bool) {
        let mut tx_batch = Vec::new();
        {
            let mut inner = self.inner.lock();
            inner.nodelay = val;
            if val && !inner.send_buf.is_empty() {
                if let Some(st) = self.stack.upgrade() {
                    let now_ns = st.now_ns();
                    inner.flush_tx(now_ns, &mut tx_batch);
                }
            }
        }
        if !tx_batch.is_empty() {
            if let Some(st) = self.stack.upgrade() {
                transmit_batch(&st, tx_batch);
            }
        }
    }

    pub fn nodelay(&self) -> bool {
        self.inner.lock().nodelay
    }

    pub fn set_keepalive(&self, val: bool) {
        let mut inner = self.inner.lock();
        inner.keepalive = val;
        if val && inner.last_rx_ns == 0 {
            if let Some(st) = self.stack.upgrade() {
                inner.last_rx_ns = st.now_ns();
            }
        }
        if !val {
            inner.keepalive_probes_sent = 0;
            inner.next_keepalive_ns = 0;
        }
    }

    pub fn keepalive(&self) -> bool {
        self.inner.lock().keepalive
    }

    pub fn set_keepidle(&self, secs: u32) {
        self.inner.lock().keepidle_s = secs.clamp(1, 32767);
    }

    pub fn keepidle(&self) -> u32 {
        self.inner.lock().keepidle_s
    }

    pub fn set_keepintvl(&self, secs: u32) {
        self.inner.lock().keepintvl_s = secs.clamp(1, 32767);
    }

    pub fn keepintvl(&self) -> u32 {
        self.inner.lock().keepintvl_s
    }

    pub fn set_keepcnt(&self, cnt: u32) {
        self.inner.lock().keepcnt = cnt.clamp(1, 127);
    }

    pub fn keepcnt(&self) -> u32 {
        self.inner.lock().keepcnt
    }

    pub fn set_cork(&self, val: bool) {
        let mut tx_batch = Vec::new();
        {
            let mut inner = self.inner.lock();
            inner.cork = val;
            if !val && !inner.send_buf.is_empty() {
                if let Some(st) = self.stack.upgrade() {
                    let now_ns = st.now_ns();
                    inner.flush_tx(now_ns, &mut tx_batch);
                }
            }
        }
        if !tx_batch.is_empty() {
            if let Some(st) = self.stack.upgrade() {
                transmit_batch(&st, tx_batch);
            }
        }
    }

    pub fn cork(&self) -> bool {
        self.inner.lock().cork
    }

    pub fn set_quickack(&self, val: bool) {
        self.inner.lock().quickack = val;
    }

    pub fn quickack(&self) -> bool {
        self.inner.lock().quickack
    }

    pub fn set_linger(&self, on: bool, secs: i32) {
        let mut inner = self.inner.lock();
        inner.linger_on = on;
        inner.linger_sec = secs.max(0);
    }

    pub fn linger(&self) -> (bool, i32) {
        let inner = self.inner.lock();
        (inner.linger_on, inner.linger_sec)
    }

    pub fn set_ip_tos(&self, tos: u8) {
        self.inner.lock().ip_tos = tos;
    }

    pub fn ip_tos(&self) -> u8 {
        self.inner.lock().ip_tos
    }

    pub fn set_v6only(&self, val: bool) {
        self.inner.lock().v6only = val;
    }

    pub fn v6only(&self) -> bool {
        self.inner.lock().v6only
    }

    pub fn set_rcvbuf(&self, bytes: usize) {
        let clamped = bytes.clamp(4096, 4 * 1024 * 1024);
        let mut inner = self.inner.lock();
        inner.rcvbuf_size = clamped;
        inner.recv_buf.set_capacity_if_empty(clamped);
    }

    pub fn rcvbuf(&self) -> usize {
        self.inner.lock().rcvbuf_size
    }

    pub fn set_sndbuf(&self, bytes: usize) {
        self.inner.lock().sndbuf_size = bytes.clamp(4096, 4 * 1024 * 1024);
    }

    pub fn sndbuf(&self) -> usize {
        self.inner.lock().sndbuf_size
    }

    pub fn set_ttl(&self, ttl: u8) {
        self.inner.lock().ttl = ttl.max(1);
    }

    pub fn ttl(&self) -> u8 {
        self.inner.lock().ttl
    }

    pub fn set_rcv_timeout(&self, ns: Option<u64>) {
        self.inner.lock().rcv_timeout_ns = ns;
    }

    pub fn rcv_timeout(&self) -> Option<u64> {
        self.inner.lock().rcv_timeout_ns
    }

    pub fn set_snd_timeout(&self, ns: Option<u64>) {
        self.inner.lock().snd_timeout_ns = ns;
    }

    pub fn snd_timeout(&self) -> Option<u64> {
        self.inner.lock().snd_timeout_ns
    }

    pub fn is_listening(&self) -> bool {
        self.inner.lock().state == TcpState::Listen
    }

    pub fn maxseg(&self) -> u32 {
        self.inner.lock().mss as u32
    }

    pub fn set_maxseg(&self, mss: u16) {
        let clamped = mss.clamp(TCP_MIN_MSS, TCP_LOOPBACK_MSS_V4);
        let mut inner = self.inner.lock();
        inner.user_maxseg = Some(clamped);
        if inner.state == TcpState::Closed {
            inner.mss = clamped;
            inner.cubic.set_mss(clamped);
        }
    }

    pub fn take_error(&self) -> i32 {
        let mut inner = self.inner.lock();
        let e = inner.so_error;
        inner.so_error = 0;
        e
    }
}

impl Drop for TcpSocket {
    fn drop(&mut self) {
        let inner = self.inner.lock();
        if inner.listen_registered {
            let port = inner.local_port;
            drop(inner);
            if let Some(stack) = self.stack.upgrade() {
                stack
                    .tcp_table()
                    .unregister_listener(port, self as *const TcpSocket);
            }
        }
    }
}
