//! Microbenchmark suite (`--bench`) printing structured `BENCH <metric>=<val> <unit>` lines
//! compatible with `r20/tools/bench_compare.py` using zero floating-point instructions.

use core::mem::size_of;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::arch::clone_thread;
use crate::sys::*;
use crate::vdso::VdsoClockGettimeFn;

/// Print `BENCH <name>=<whole>.<frac2> <unit>` from value scaled by 100 (`val_x100`).
fn emit_bench_x100(name: &str, val_x100: u64, unit: &str) {
    uprintln!("BENCH {}={}.{:02} {}", name, val_x100 / 100, val_x100 % 100, unit);
}

/// Compute `ns_per_op * 100` safely avoiding division by zero.
fn ns_per_op_x100(elapsed_ns: u64, iters: u64) -> u64 {
    if iters == 0 {
        return 0;
    }
    (((elapsed_ns as u128) * 100) / (iters as u128)) as u64
}

/// Compute `MB/s * 100` from `(bytes, elapsed_ns)` (`MB = 1_000_000`).
fn mb_per_sec_x100(bytes: u64, elapsed_ns: u64) -> u64 {
    let ns = elapsed_ns.max(1);
    // bytes / (ns / 1e9) / 1e6 * 100 = bytes * 100_000 / ns
    (((bytes as u128) * 100_000) / (ns as u128)) as u64
}

fn bench_syscall_getpid() {
    let iters = 10_000u64;
    let t0 = monotonic_ns();
    for _ in 0..iters {
        let _ = getpid();
    }
    let dt = monotonic_ns().saturating_sub(t0);
    emit_bench_x100("syscall_getpid", ns_per_op_x100(dt, iters), "ns");
}

fn bench_vdso_clock_gettime(vdso_fn: Option<VdsoClockGettimeFn>) {
    let iters = 20_000u64;
    let mut ts = Timespec::default();
    let t0 = monotonic_ns();
    if let Some(f) = vdso_fn {
        for _ in 0..iters {
            unsafe {
                let _ = f(CLOCK_MONOTONIC, &mut ts);
            }
        }
    } else {
        for _ in 0..iters {
            let _ = clock_gettime(CLOCK_MONOTONIC, &mut ts);
        }
    }
    let dt = monotonic_ns().saturating_sub(t0);
    emit_bench_x100("vdso_clock_gettime", ns_per_op_x100(dt, iters), "ns");
}

fn bench_pipe_and_splice() {
    let mut p1 = [-1i32; 2];
    let mut p2 = [-1i32; 2];
    if pipe2(&mut p1, 0) != 0 || pipe2(&mut p2, 0) != 0 {
        return;
    }
    let buf = [0x5Au8; 4096];
    let mut rbuf = [0u8; 4096];
    let iters = 512u64;

    let t0 = monotonic_ns();
    for _ in 0..iters {
        let _ = write(p1[1], &buf);
        let _ = read(p1[0], &mut rbuf);
    }
    let dt_pipe = monotonic_ns().saturating_sub(t0);
    emit_bench_x100("pipe_bandwidth", mb_per_sec_x100(iters * 4096, dt_pipe), "MB/s");

    // True zero-copy pipe-to-pipe splice (32 KiB = 8x 4 KiB page frames bounced p1 <-> p2).
    const SPLICE_CHUNK: usize = 32 * 1024;
    let mut filled = 0usize;
    while filled < SPLICE_CHUNK {
        let w = write(p1[1], &buf);
        if w <= 0 {
            break;
        }
        filled += w as usize;
    }
    if filled > 0 {
        let splice_iters = 512u64;
        let mut total_spliced = 0u64;
        let t1 = monotonic_ns();
        for _ in 0..splice_iters {
            let n1 = splice(p1[0], core::ptr::null_mut(), p2[1], core::ptr::null_mut(), filled);
            if n1 <= 0 {
                break;
            }
            total_spliced += n1 as u64;
            let n2 = splice(p2[0], core::ptr::null_mut(), p1[1], core::ptr::null_mut(), n1 as usize);
            if n2 <= 0 {
                break;
            }
            total_spliced += n2 as u64;
        }
        let dt_splice = monotonic_ns().saturating_sub(t1);
        emit_bench_x100("splice_bandwidth", mb_per_sec_x100(total_spliced, dt_splice), "MB/s");
        let mut rem = filled;
        while rem > 0 {
            let r = read(p1[0], &mut rbuf);
            if r <= 0 {
                break;
            }
            rem = rem.saturating_sub(r as usize);
        }
    }

    let _ = close(p1[0]);
    let _ = close(p1[1]);
    let _ = close(p2[0]);
    let _ = close(p2[1]);
}

fn bench_mmap_4k_and_thp() {
    let pages = 256usize;
    let len_4k = pages * 4096;
    let p = mmap(0, len_4k, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if p >= 0 {
        let base = p as usize;
        let _ = madvise(base, len_4k, MADV_NOHUGEPAGE);
        let t0 = monotonic_ns();
        for i in 0..pages {
            unsafe {
                core::ptr::write_volatile((base + i * 4096) as *mut u64, i as u64);
            }
        }
        let dt = monotonic_ns().saturating_sub(t0);
        let _ = munmap(base, len_4k);
        emit_bench_x100("mmap_4k_fault", ns_per_op_x100(dt, pages as u64), "ns");
    }

    const FOUR_MB: usize = 4 * 1024 * 1024;
    const TWO_MB: usize = 2 * 1024 * 1024;
    let h = mmap(0, FOUR_MB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if h >= 0 {
        let raw = h as usize;
        let aligned = (raw + TWO_MB - 1) & !(TWO_MB - 1);
        let _ = madvise(aligned, TWO_MB, MADV_HUGEPAGE);
        let t0 = monotonic_ns();
        for i in 0..512usize {
            unsafe {
                core::ptr::write_volatile((aligned + i * 4096) as *mut u64, i as u64);
            }
        }
        let dt = monotonic_ns().saturating_sub(t0);
        let _ = munmap(raw, FOUR_MB);
        emit_bench_x100("mmap_2m_thp_fault", ns_per_op_x100(dt, 512), "ns");
    }
}

fn bench_fork_exit_wait() {
    let iters = 32u64;
    let t0 = monotonic_ns();
    for _ in 0..iters {
        let pid = fork_via_clone();
        if pid == 0 {
            exit_group(0);
        }
        if pid > 0 {
            let mut st = 0i32;
            let _ = wait4(pid as i32, &mut st, 0);
        }
    }
    let dt = monotonic_ns().saturating_sub(t0);
    // microseconds * 100 = dt / (iters * 10)
    let us_x100 = dt / (iters * 10).max(1);
    emit_bench_x100("fork_exit_wait", us_x100, "us");
}

#[repr(C)]
struct PingPong {
    turn: AtomicU32,
    iters: u32,
    ctid: AtomicU32,
}

extern "C" fn pingpong_worker(arg: usize) -> ! {
    let pp = unsafe { &*(arg as *const PingPong) };
    for _ in 0..pp.iters {
        while pp.turn.load(Ordering::Acquire) != 1 {
            let _ = futex_wait(pp.turn.as_ptr(), 0);
        }
        pp.turn.store(0, Ordering::Release);
        let _ = futex_wake(pp.turn.as_ptr(), 1);
    }
    unsafe {
        let _ = crate::arch::syscall1(nr::EXIT, 0);
    }
    loop {}
}

fn bench_futex_pingpong() {
    let stack = mmap(0, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if stack < 0 {
        return;
    }
    let iters = 200u32;
    let pp = PingPong {
        turn: AtomicU32::new(0),
        iters,
        ctid: AtomicU32::new(1),
    };
    let flags = CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_CHILD_CLEARTID;
    let tid = unsafe {
        clone_thread(
            flags,
            (stack as usize) + 65536,
            0,
            pp.ctid.as_ptr() as usize,
            0,
            pingpong_worker,
            &pp as *const PingPong as usize,
        )
    };
    if tid < 0 {
        let _ = munmap(stack as usize, 65536);
        return;
    }

    let t0 = monotonic_ns();
    for _ in 0..iters {
        pp.turn.store(1, Ordering::Release);
        let _ = futex_wake(pp.turn.as_ptr(), 1);
        while pp.turn.load(Ordering::Acquire) != 0 {
            let _ = futex_wait(pp.turn.as_ptr(), 1);
        }
    }
    let dt = monotonic_ns().saturating_sub(t0);
    for _ in 0..64 {
        if pp.ctid.load(Ordering::Acquire) == 0 {
            break;
        }
        sched_yield();
    }
    let _ = munmap(stack as usize, 65536);
    emit_bench_x100("futex_pingpong", ns_per_op_x100(dt, iters as u64), "ns");
}

fn bench_epoll_wait() {
    let epfd = epoll_create1(0) as i32;
    let efd = eventfd2(1, O_NONBLOCK) as i32;
    if epfd < 0 || efd < 0 {
        return;
    }
    let ev = EpollEvent {
        events: EPOLLIN,
        #[cfg(not(target_arch = "x86_64"))]
        _pad: 0,
        data: 1,
    };
    let _ = epoll_ctl(epfd, EPOLL_CTL_ADD, efd, &ev);
    let mut out = [EpollEvent::default(); 2];
    let iters = 2_000u64;
    let t0 = monotonic_ns();
    for _ in 0..iters {
        let _ = epoll_pwait(epfd, &mut out, 0);
    }
    let dt = monotonic_ns().saturating_sub(t0);
    let _ = close(efd);
    let _ = close(epfd);
    emit_bench_x100("epoll_wait_ready", ns_per_op_x100(dt, iters), "ns");
}

fn bench_io_uring_nop() {
    let mut params = IoUringParams::default();
    let ring_fd = io_uring_setup(32, &mut params) as i32;
    if ring_fd < 0 {
        return;
    }
    let ring_sz = (params.sq_off.array as usize) + (params.sq_entries as usize) * 4;
    let cq_sz = (params.cq_off.cqes as usize) + (params.cq_entries as usize) * size_of::<IoUringCqe>();
    let map_sz = if ring_sz > cq_sz { ring_sz } else { cq_sz };
    let sqes_sz = (params.sq_entries as usize) * size_of::<IoUringSqe>();

    let ring_ptr = mmap(0, map_sz, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, IORING_OFF_SQ_RING);
    let sqes_ptr = mmap(0, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, IORING_OFF_SQES);
    if ring_ptr < 0 || sqes_ptr < 0 {
        let _ = close(ring_fd);
        return;
    }

    let batches = 128u64;
    let batch_sz = 16u32;
    let t0 = monotonic_ns();
    unsafe {
        let rbase = ring_ptr as *mut u8;
        let sqes = sqes_ptr as *mut IoUringSqe;
        let sq_array = rbase.add(params.sq_off.array as usize) as *mut u32;
        let sq_tail = &*(rbase.add(params.sq_off.tail as usize) as *const AtomicU32);
        let sq_mask = *(rbase.add(params.sq_off.ring_mask as usize) as *const u32);
        let cq_head = &*(rbase.add(params.cq_off.head as usize) as *const AtomicU32);
        let cq_tail = &*(rbase.add(params.cq_off.tail as usize) as *const AtomicU32);

        let mut tail = sq_tail.load(Ordering::Relaxed);
        for _ in 0..batches {
            for j in 0..batch_sz {
                let idx = (tail & sq_mask) as usize;
                let mut sqe = IoUringSqe::default();
                sqe.opcode = IORING_OP_NOP;
                sqe.user_data = j as u64;
                core::ptr::write(sqes.add(idx), sqe);
                *sq_array.add(idx) = idx as u32;
                tail = tail.wrapping_add(1);
            }
            sq_tail.store(tail, Ordering::Release);
            let _ = io_uring_enter(ring_fd, batch_sz, batch_sz, IORING_ENTER_GETEVENTS);
            let ctail = cq_tail.load(Ordering::Acquire);
            cq_head.store(ctail, Ordering::Release);
        }
    }
    let dt = monotonic_ns().saturating_sub(t0);
    let _ = munmap(sqes_ptr as usize, sqes_sz);
    let _ = munmap(ring_ptr as usize, map_sz);
    let _ = close(ring_fd);
    emit_bench_x100("io_uring_nop", ns_per_op_x100(dt, batches * batch_sz as u64), "ns");
}

fn bench_unix_scm_rights() {
    let mfd = memfd_create(b"b-shm\0", 0) as i32;
    let mut sv = [-1i32; 2];
    if mfd < 0 || socketpair(AF_UNIX, SOCK_STREAM, 0, &mut sv) != 0 {
        return;
    }
    let mut ctrl_tx = [0u8; 32];
    let cmsg_len = size_of::<CmsgHdr>() + 4;
    unsafe {
        core::ptr::write_unaligned(
            ctrl_tx.as_mut_ptr() as *mut CmsgHdr,
            CmsgHdr {
                cmsg_len: cmsg_len as u64,
                cmsg_level: SOL_SOCKET,
                cmsg_type: SCM_RIGHTS,
            },
        );
        core::ptr::write_unaligned(ctrl_tx.as_mut_ptr().add(size_of::<CmsgHdr>()) as *mut i32, mfd);
    }
    let body = b"F";
    let tx_iov = IoVec { iov_base: body.as_ptr() as u64, iov_len: 1 };
    let tx_msg = MsgHdr {
        msg_iov: &tx_iov as *const _ as u64,
        msg_iovlen: 1,
        msg_control: ctrl_tx.as_ptr() as u64,
        msg_controllen: size_of_cmsg_aligned(4) as u64,
        ..Default::default()
    };

    let iters = 256u64;
    let mut rx_body = [0u8; 4];
    let mut ctrl_rx = [0u8; 32];
    let t0 = monotonic_ns();
    for _ in 0..iters {
        let _ = sendmsg(sv[0], &tx_msg, 0);
        let mut rx_iov = IoVec { iov_base: rx_body.as_mut_ptr() as u64, iov_len: 1 };
        let mut rx_msg = MsgHdr {
            msg_iov: &mut rx_iov as *mut _ as u64,
            msg_iovlen: 1,
            msg_control: ctrl_rx.as_mut_ptr() as u64,
            msg_controllen: ctrl_rx.len() as u64,
            ..Default::default()
        };
        if recvmsg(sv[1], &mut rx_msg, 0) == 1 && rx_msg.msg_controllen >= cmsg_len as u64 {
            let rx_fd = unsafe {
                core::ptr::read_unaligned(ctrl_rx.as_ptr().add(size_of::<CmsgHdr>()) as *const i32)
            };
            let _ = close(rx_fd);
        }
    }
    let dt = monotonic_ns().saturating_sub(t0);
    let _ = close(sv[0]);
    let _ = close(sv[1]);
    let _ = close(mfd);
    emit_bench_x100("unix_scm_rights", ns_per_op_x100(dt, iters), "ns");
}

fn bench_net_loopback() {
    // TCP v4 loopback throughput
    let srv = socket(AF_INET, SOCK_STREAM, 0) as i32;
    let cli = socket(AF_INET, SOCK_STREAM, 0) as i32;
    if srv >= 0 && cli >= 0 {
        let mut sa = SockAddrIn {
            sin_family: AF_INET as u16,
            sin_port: 0,
            sin_addr: [127, 0, 0, 1],
            sin_zero: [0; 8],
        };
        if bind(srv, &sa as *const _ as *const u8, size_of::<SockAddrIn>()) == 0 && listen(srv, 4) == 0 {
            let mut l = size_of::<SockAddrIn>() as u32;
            let _ = getsockname(srv, &mut sa as *mut _ as *mut u8, &mut l);
            if connect(cli, &sa as *const _ as *const u8, size_of::<SockAddrIn>()) == 0 {
                let acc = accept(srv, core::ptr::null_mut(), core::ptr::null_mut()) as i32;
                if acc >= 0 {
                    let tx = [0x42u8; 4096];
                    let mut rx = [0u8; 4096];
                    let iters = 256u64;
                    let t0 = monotonic_ns();
                    for _ in 0..iters {
                        let _ = write(cli, &tx);
                        let mut got = 0usize;
                        while got < tx.len() {
                            let n = read(acc, &mut rx[got..]);
                            if n <= 0 {
                                break;
                            }
                            got += n as usize;
                        }
                    }
                    let dt = monotonic_ns().saturating_sub(t0);
                    emit_bench_x100("tcp_v4_loopback", mb_per_sec_x100(iters * 4096, dt), "MB/s");
                    let _ = close(acc);
                }
            }
        }
        let _ = close(cli);
        let _ = close(srv);
    }

    // UDP v4 loopback packet rate (kpps)
    let usrv = socket(AF_INET, SOCK_DGRAM, 0) as i32;
    let ucli = socket(AF_INET, SOCK_DGRAM, 0) as i32;
    if usrv >= 0 && ucli >= 0 {
        let mut sa = SockAddrIn {
            sin_family: AF_INET as u16,
            sin_port: 0,
            sin_addr: [127, 0, 0, 1],
            sin_zero: [0; 8],
        };
        if bind(usrv, &sa as *const _ as *const u8, size_of::<SockAddrIn>()) == 0 {
            let mut l = size_of::<SockAddrIn>() as u32;
            let _ = getsockname(usrv, &mut sa as *mut _ as *mut u8, &mut l);
            let pkt = [0x77u8; 64];
            let mut rx = [0u8; 64];
            let iters = 1000u64;
            let t0 = monotonic_ns();
            for _ in 0..iters {
                let _ = sendto(ucli, &pkt, 0, &sa as *const _ as *const u8, size_of::<SockAddrIn>());
                let _ = recvfrom(usrv, &mut rx, 0, core::ptr::null_mut(), core::ptr::null_mut());
            }
            let dt = monotonic_ns().saturating_sub(t0).max(1);
            // kpps * 100 = (iters / (dt / 1e9)) / 1000 * 100 = iters * 1e8 / dt
            let kpps_x100 = (((iters as u128) * 100_000_000) / (dt as u128)) as u64;
            emit_bench_x100("udp_v4_loopback", kpps_x100, "kpps");
        }
        let _ = close(ucli);
        let _ = close(usrv);
    }

    // TCP v6 loopback throughput
    let srv6 = socket(AF_INET6, SOCK_STREAM, 0) as i32;
    let cli6 = socket(AF_INET6, SOCK_STREAM, 0) as i32;
    if srv6 >= 0 && cli6 >= 0 {
        let mut sa6 = SockAddrIn6 {
            sin6_family: AF_INET6 as u16,
            sin6_port: 0,
            sin6_flowinfo: 0,
            sin6_addr: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            sin6_scope_id: 0,
        };
        if bind(srv6, &sa6 as *const _ as *const u8, size_of::<SockAddrIn6>()) == 0
            && listen(srv6, 4) == 0
        {
            let mut l6 = size_of::<SockAddrIn6>() as u32;
            let _ = getsockname(srv6, &mut sa6 as *mut _ as *mut u8, &mut l6);
            if connect(cli6, &sa6 as *const _ as *const u8, size_of::<SockAddrIn6>()) == 0 {
                let acc6 = accept(srv6, core::ptr::null_mut(), core::ptr::null_mut()) as i32;
                if acc6 >= 0 {
                    let tx = [0x66u8; 4096];
                    let mut rx = [0u8; 4096];
                    let iters = 256u64;
                    let t0 = monotonic_ns();
                    for _ in 0..iters {
                        let _ = write(cli6, &tx);
                        let mut got = 0usize;
                        while got < tx.len() {
                            let n = read(acc6, &mut rx[got..]);
                            if n <= 0 {
                                break;
                            }
                            got += n as usize;
                        }
                    }
                    let dt = monotonic_ns().saturating_sub(t0);
                    emit_bench_x100("tcp_v6_loopback", mb_per_sec_x100(iters * 4096, dt), "MB/s");
                    let _ = close(acc6);
                }
            }
        }
        let _ = close(cli6);
        let _ = close(srv6);
    }
}

pub fn run_all(vdso_fn: Option<VdsoClockGettimeFn>) -> i32 {
    bench_syscall_getpid();
    bench_vdso_clock_gettime(vdso_fn);
    bench_pipe_and_splice();
    bench_mmap_4k_and_thp();
    bench_fork_exit_wait();
    bench_futex_pingpong();
    bench_epoll_wait();
    bench_io_uring_nop();
    bench_unix_scm_rights();
    bench_net_loopback();
    uprintln!("R20_PROBE_BENCH_OK");
    0
}
