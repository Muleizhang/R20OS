//! Zero-lock hardware-tick kernel performance telemetry exposed via `/proc/r20_perf`.
//!
//! All hot-path updates use relaxed `AtomicU64` increments and raw HAL tick deltas
//! (converting ticks to microseconds only when `/proc/r20_perf` is read).

use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::services::KernelServices;

/// Runtime switch for detailed kernel performance telemetry (default: `false` for zero hot-path
/// overhead; toggle dynamically via `echo 1 > /proc/r20_perf` / `echo 0 > /proc/r20_perf`).
static PERF_ENABLED: AtomicBool = AtomicBool::new(false);

#[inline(always)]
pub fn is_enabled() -> bool {
    PERF_ENABLED.load(Ordering::Relaxed)
}

pub fn set_enabled(enabled: bool) {
    PERF_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Zero all telemetry counters (triggered by writing `reset` to `/proc/r20_perf`).
pub fn reset_all() {
    for i in 0..SYSCALL_BUCKET_COUNT {
        PERF.syscall_count[i].store(0, Ordering::Relaxed);
        PERF.syscall_ticks[i].store(0, Ordering::Relaxed);
    }
    for c in [
        &PERF.pf_total,
        &PERF.pf_ticks,
        &PERF.pf_anon,
        &PERF.pf_file,
        &PERF.pf_cow,
        &PERF.tlb_shootdowns,
        &PERF.tlb_shootdown_ticks,
        &PERF.blk_read_ops,
        &PERF.blk_read_bytes,
        &PERF.blk_read_ticks,
        &PERF.blk_write_ops,
        &PERF.blk_write_bytes,
        &PERF.blk_write_ticks,
        &PERF.blk_flush_ops,
        &PERF.blk_flush_ticks,
        &PERF.ext4_blk_hits,
        &PERF.ext4_blk_misses,
        &PERF.ext4_mmap_hits,
        &PERF.ext4_mmap_misses,
        &PERF.ext4_inode_reads,
        &PERF.ext4_read_calls,
        &PERF.ext4_read_ticks,
        &PERF.net_rx_pkts,
        &PERF.net_rx_bytes,
        &PERF.net_tx_pkts,
        &PERF.net_tx_bytes,
        &PERF.net_tx_wait_ticks,
        &PERF.net_poll_calls,
        &PERF.net_poll_ticks,
        &PERF.tcp_retransmits,
        &PERF.tcp_ooo_pkts,
        &PERF.tcp_acks_sent,
        &PERF.drm_atomic_commits,
        &PERF.drm_full_flushes,
        &PERF.drm_partial_flushes,
        &PERF.drm_transfer_pixels,
        &PERF.gpu_present_calls,
        &PERF.gpu_present_ticks,
        &PERF.input_events,
        &PERF.input_poll_calls,
        &PERF.input_poll_ticks,
        &PERF.ctx_switches,
        &PERF.idle_hlt_ticks,
        &PERF.io_wake_calls,
        &PERF.io_wake_tasks,
        &PERF.epoll_loops,
        &PERF.epoll_empty_loops,
        &PERF.poll_loops,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

/// Syscall latency/count aggregation buckets.
#[repr(usize)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SyscallBucket {
    ReadWrite = 0,
    Futex = 1,
    EpollPoll = 2,
    Ioctl = 3,
    MmOps = 4,
    NetIo = 5,
    ProcClone = 6,
    FsMeta = 7,
    ClockTime = 8,
    IpcPipeSig = 9,
    SchedYield = 10,
    Other = 11,
}

pub const SYSCALL_BUCKET_COUNT: usize = 12;

pub const SYSCALL_BUCKET_NAMES: [&str; SYSCALL_BUCKET_COUNT] = [
    "read_write",
    "futex",
    "epoll_poll",
    "ioctl",
    "mm_ops",
    "net_io",
    "proc_clone",
    "fs_meta",
    "clock_time",
    "ipc_pipe_sig",
    "sched_yield",
    "other",
];

/// Global lock-free kernel performance counters.
pub struct KernelPerfCounters {
    pub syscall_count: [AtomicU64; SYSCALL_BUCKET_COUNT],
    pub syscall_ticks: [AtomicU64; SYSCALL_BUCKET_COUNT],

    // Page faults & TLB shootdowns
    pub pf_total: AtomicU64,
    pub pf_ticks: AtomicU64,
    pub pf_anon: AtomicU64,
    pub pf_file: AtomicU64,
    pub pf_cow: AtomicU64,
    pub tlb_shootdowns: AtomicU64,
    pub tlb_shootdown_ticks: AtomicU64,

    // Block I/O & ext4
    pub blk_read_ops: AtomicU64,
    pub blk_read_bytes: AtomicU64,
    pub blk_read_ticks: AtomicU64,
    pub blk_write_ops: AtomicU64,
    pub blk_write_bytes: AtomicU64,
    pub blk_write_ticks: AtomicU64,
    pub blk_flush_ops: AtomicU64,
    pub blk_flush_ticks: AtomicU64,
    pub ext4_blk_hits: AtomicU64,
    pub ext4_blk_misses: AtomicU64,
    pub ext4_mmap_hits: AtomicU64,
    pub ext4_mmap_misses: AtomicU64,
    pub ext4_inode_reads: AtomicU64,
    pub ext4_read_calls: AtomicU64,
    pub ext4_read_ticks: AtomicU64,

    // Networking
    pub net_rx_pkts: AtomicU64,
    pub net_rx_bytes: AtomicU64,
    pub net_tx_pkts: AtomicU64,
    pub net_tx_bytes: AtomicU64,
    pub net_tx_wait_ticks: AtomicU64,
    pub net_poll_calls: AtomicU64,
    pub net_poll_ticks: AtomicU64,
    pub tcp_retransmits: AtomicU64,
    pub tcp_ooo_pkts: AtomicU64,
    pub tcp_acks_sent: AtomicU64,

    // Graphics & Input
    pub drm_atomic_commits: AtomicU64,
    pub drm_full_flushes: AtomicU64,
    pub drm_partial_flushes: AtomicU64,
    pub drm_transfer_pixels: AtomicU64,
    pub gpu_present_calls: AtomicU64,
    pub gpu_present_ticks: AtomicU64,
    pub input_events: AtomicU64,
    pub input_poll_calls: AtomicU64,
    pub input_poll_ticks: AtomicU64,

    // Scheduler & Event loop / Wakeup amplification
    pub ctx_switches: AtomicU64,
    pub idle_hlt_ticks: AtomicU64,
    pub io_wake_calls: AtomicU64,
    pub io_wake_tasks: AtomicU64,
    pub epoll_loops: AtomicU64,
    pub epoll_empty_loops: AtomicU64,
    pub poll_loops: AtomicU64,
}

impl KernelPerfCounters {
    pub const fn new() -> Self {
        Self {
            syscall_count: [const { AtomicU64::new(0) }; SYSCALL_BUCKET_COUNT],
            syscall_ticks: [const { AtomicU64::new(0) }; SYSCALL_BUCKET_COUNT],
            pf_total: AtomicU64::new(0),
            pf_ticks: AtomicU64::new(0),
            pf_anon: AtomicU64::new(0),
            pf_file: AtomicU64::new(0),
            pf_cow: AtomicU64::new(0),
            tlb_shootdowns: AtomicU64::new(0),
            tlb_shootdown_ticks: AtomicU64::new(0),
            blk_read_ops: AtomicU64::new(0),
            blk_read_bytes: AtomicU64::new(0),
            blk_read_ticks: AtomicU64::new(0),
            blk_write_ops: AtomicU64::new(0),
            blk_write_bytes: AtomicU64::new(0),
            blk_write_ticks: AtomicU64::new(0),
            blk_flush_ops: AtomicU64::new(0),
            blk_flush_ticks: AtomicU64::new(0),
            ext4_blk_hits: AtomicU64::new(0),
            ext4_blk_misses: AtomicU64::new(0),
            ext4_mmap_hits: AtomicU64::new(0),
            ext4_mmap_misses: AtomicU64::new(0),
            ext4_inode_reads: AtomicU64::new(0),
            ext4_read_calls: AtomicU64::new(0),
            ext4_read_ticks: AtomicU64::new(0),
            net_rx_pkts: AtomicU64::new(0),
            net_rx_bytes: AtomicU64::new(0),
            net_tx_pkts: AtomicU64::new(0),
            net_tx_bytes: AtomicU64::new(0),
            net_tx_wait_ticks: AtomicU64::new(0),
            net_poll_calls: AtomicU64::new(0),
            net_poll_ticks: AtomicU64::new(0),
            tcp_retransmits: AtomicU64::new(0),
            tcp_ooo_pkts: AtomicU64::new(0),
            tcp_acks_sent: AtomicU64::new(0),
            drm_atomic_commits: AtomicU64::new(0),
            drm_full_flushes: AtomicU64::new(0),
            drm_partial_flushes: AtomicU64::new(0),
            drm_transfer_pixels: AtomicU64::new(0),
            gpu_present_calls: AtomicU64::new(0),
            gpu_present_ticks: AtomicU64::new(0),
            input_events: AtomicU64::new(0),
            input_poll_calls: AtomicU64::new(0),
            input_poll_ticks: AtomicU64::new(0),
            ctx_switches: AtomicU64::new(0),
            idle_hlt_ticks: AtomicU64::new(0),
            io_wake_calls: AtomicU64::new(0),
            io_wake_tasks: AtomicU64::new(0),
            epoll_loops: AtomicU64::new(0),
            epoll_empty_loops: AtomicU64::new(0),
            poll_loops: AtomicU64::new(0),
        }
    }
}

pub static PERF: KernelPerfCounters = KernelPerfCounters::new();

#[inline]
pub fn ticks_now() -> u64 {
    KernelServices::hal().map(|h| h.ticks()).unwrap_or(0)
}

#[inline(always)]
pub fn ticks_if_enabled() -> u64 {
    if is_enabled() {
        ticks_now()
    } else {
        0
    }
}

#[inline(always)]
pub fn inc(counter: &AtomicU64) {
    if is_enabled() {
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn add(counter: &AtomicU64, delta: u64) {
    if is_enabled() {
        counter.fetch_add(delta, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn add_ticks(counter: &AtomicU64, t0: u64) {
    if is_enabled() {
        counter.fetch_add(ticks_now().wrapping_sub(t0), Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn record_syscall(bucket: SyscallBucket, elapsed_ticks: u64) {
    if is_enabled() {
        let i = bucket as usize;
        PERF.syscall_count[i].fetch_add(1, Ordering::Relaxed);
        PERF.syscall_ticks[i].fetch_add(elapsed_ticks, Ordering::Relaxed);
    }
}

#[inline]
fn ticks_to_us(ticks: u64, freq: u64) -> u64 {
    if freq == 0 {
        0
    } else {
        ((ticks as u128 * 1_000_000u128) / (freq as u128)) as u64
    }
}

/// Format all counters as machine- and human-readable `key value` pairs for `/proc/r20_perf`.
pub fn format_proc_r20_perf() -> String {
    let (now_ticks, freq, cpus) = KernelServices::hal()
        .map(|h| (h.ticks(), h.ticks_per_sec(), h.cpu_count() as u64))
        .unwrap_or((0, 1_000_000_000, 1));
    let uptime_us = ticks_to_us(now_ticks, freq);

    let mut out = format!(
        "enabled {}\nuptime_us {}\nticks_hz {}\ncpus {}\n",
        usize::from(is_enabled()),
        uptime_us,
        freq,
        cpus
    );

    let mut total_sys_cnt = 0u64;
    let mut total_sys_ticks = 0u64;
    for i in 0..SYSCALL_BUCKET_COUNT {
        let c = PERF.syscall_count[i].load(Ordering::Relaxed);
        let t = PERF.syscall_ticks[i].load(Ordering::Relaxed);
        total_sys_cnt += c;
        total_sys_ticks += t;
        out.push_str(&format!(
            "sys_{}_cnt {}\nsys_{}_us {}\n",
            SYSCALL_BUCKET_NAMES[i],
            c,
            SYSCALL_BUCKET_NAMES[i],
            ticks_to_us(t, freq)
        ));
    }
    out.push_str(&format!(
        "sys_total_cnt {}\nsys_total_us {}\n",
        total_sys_cnt,
        ticks_to_us(total_sys_ticks, freq)
    ));

    let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let us = |a: &AtomicU64| ticks_to_us(a.load(Ordering::Relaxed), freq);

    out.push_str(&format!(
        "pf_total {}\npf_us {}\npf_anon {}\npf_file {}\npf_cow {}\n\
         tlb_shootdowns {}\ntlb_shootdown_us {}\n\
         blk_read_ops {}\nblk_read_bytes {}\nblk_read_us {}\n\
         blk_write_ops {}\nblk_write_bytes {}\nblk_write_us {}\n\
         blk_flush_ops {}\nblk_flush_us {}\n\
         ext4_blk_hits {}\next4_blk_misses {}\next4_mmap_hits {}\next4_mmap_misses {}\n\
         ext4_inode_reads {}\next4_read_calls {}\next4_read_us {}\n\
         net_rx_pkts {}\nnet_rx_bytes {}\nnet_tx_pkts {}\nnet_tx_bytes {}\nnet_tx_wait_us {}\n\
         net_poll_calls {}\nnet_poll_us {}\ntcp_retransmits {}\ntcp_ooo_pkts {}\ntcp_acks_sent {}\n\
         drm_atomic_commits {}\ndrm_full_flushes {}\ndrm_partial_flushes {}\ndrm_transfer_pixels {}\n\
         gpu_present_calls {}\ngpu_present_us {}\n\
         input_events {}\ninput_poll_calls {}\ninput_poll_us {}\n\
         ctx_switches {}\nidle_hlt_us {}\n\
         io_wake_calls {}\nio_wake_tasks {}\nepoll_loops {}\nepoll_empty_loops {}\npoll_loops {}\n",
        load(&PERF.pf_total),
        us(&PERF.pf_ticks),
        load(&PERF.pf_anon),
        load(&PERF.pf_file),
        load(&PERF.pf_cow),
        load(&PERF.tlb_shootdowns),
        us(&PERF.tlb_shootdown_ticks),
        load(&PERF.blk_read_ops),
        load(&PERF.blk_read_bytes),
        us(&PERF.blk_read_ticks),
        load(&PERF.blk_write_ops),
        load(&PERF.blk_write_bytes),
        us(&PERF.blk_write_ticks),
        load(&PERF.blk_flush_ops),
        us(&PERF.blk_flush_ticks),
        load(&PERF.ext4_blk_hits),
        load(&PERF.ext4_blk_misses),
        load(&PERF.ext4_mmap_hits),
        load(&PERF.ext4_mmap_misses),
        load(&PERF.ext4_inode_reads),
        load(&PERF.ext4_read_calls),
        us(&PERF.ext4_read_ticks),
        load(&PERF.net_rx_pkts),
        load(&PERF.net_rx_bytes),
        load(&PERF.net_tx_pkts),
        load(&PERF.net_tx_bytes),
        us(&PERF.net_tx_wait_ticks),
        load(&PERF.net_poll_calls),
        us(&PERF.net_poll_ticks),
        load(&PERF.tcp_retransmits),
        load(&PERF.tcp_ooo_pkts),
        load(&PERF.tcp_acks_sent),
        load(&PERF.drm_atomic_commits),
        load(&PERF.drm_full_flushes),
        load(&PERF.drm_partial_flushes),
        load(&PERF.drm_transfer_pixels),
        load(&PERF.gpu_present_calls),
        us(&PERF.gpu_present_ticks),
        load(&PERF.input_events),
        load(&PERF.input_poll_calls),
        us(&PERF.input_poll_ticks),
        load(&PERF.ctx_switches),
        us(&PERF.idle_hlt_ticks),
        load(&PERF.io_wake_calls),
        load(&PERF.io_wake_tasks),
        load(&PERF.epoll_loops),
        load(&PERF.epoll_empty_loops),
        load(&PERF.poll_loops),
    ));

    out
}
