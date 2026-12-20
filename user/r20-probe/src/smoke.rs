//! Comprehensive `--smoke` test suite exercising Linux 64-bit syscalls, fork/COW,
//! 2 MiB THP + split, SMP clone+futex, signals, pipe+splice/sendfile/tee, epoll/eventfd/timerfd,
//! io_uring, vDSO clock_gettime, memfd+AF_UNIX SCM_RIGHTS, IPv4/IPv6 TCP & UDP loopback,
//! DRM dumb-buffer + evdev ioctls, and ext4/FAT32 read/write.

use core::mem::size_of;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::arch::clone_thread;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::arch::r20_sigreturn_trampoline;
use crate::sys::*;
use crate::vdso::VdsoClockGettimeFn;

struct Runner {
    passed: u32,
    failed: u32,
    skipped: u32,
}

impl Runner {
    fn new() -> Self {
        Self {
            passed: 0,
            failed: 0,
            skipped: 0,
        }
    }

    fn run(&mut self, name: &str, f: impl FnOnce() -> TestOutcome) {
        match f() {
            TestOutcome::Pass => {
                self.passed += 1;
                uprintln!("[PROBE PASS] {}", name);
            }
            TestOutcome::Skip(reason) => {
                self.skipped += 1;
                uprintln!("[PROBE SKIP] {} ({})", name, reason);
            }
            TestOutcome::Fail(reason) => {
                self.failed += 1;
                uprintln!("[PROBE FAIL] {}: {}", name, reason);
            }
        }
    }
}

enum TestOutcome {
    Pass,
    Skip(&'static str),
    Fail(&'static str),
}

// =============================================================================
// 1. Basic syscalls
// =============================================================================

fn test_basic_syscalls() -> TestOutcome {
    if getpid() <= 0 {
        return TestOutcome::Fail("getpid <= 0");
    }
    if gettid() <= 0 {
        return TestOutcome::Fail("gettid <= 0");
    }
    let _ = getppid();
    let _ = getuid();

    let mut uts = UtsName::default();
    if uname(&mut uts) != 0 || uts.sysname[0] == 0 {
        return TestOutcome::Fail("uname failed");
    }
    let mut cwd = [0u8; 256];
    if getcwd(&mut cwd) <= 0 || cwd[0] != b'/' {
        return TestOutcome::Fail("getcwd failed");
    }
    let mut rnd = [0u8; 16];
    if getrandom(&mut rnd) != 16 {
        return TestOutcome::Fail("getrandom failed");
    }
    let mut info = SysInfo::default();
    if sysinfo(&mut info) != 0 {
        return TestOutcome::Fail("sysinfo failed");
    }
    let t1 = monotonic_ns();
    let t2 = monotonic_ns();
    if t2 < t1 {
        return TestOutcome::Fail("monotonic clock went backwards");
    }
    TestOutcome::Pass
}

// =============================================================================
// 2. fork() + COW page isolation + wait4()
// =============================================================================

fn test_fork_cow() -> TestOutcome {
    let page = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if page < 0 {
        return TestOutcome::Fail("mmap failed");
    }
    let ptr = page as *mut u32;
    unsafe {
        core::ptr::write_volatile(ptr, 0x1122_3344);
    }

    let pid = fork_via_clone();
    if pid < 0 {
        let _ = munmap(page as usize, 4096);
        return TestOutcome::Fail("fork failed");
    }
    if pid == 0 {
        // Child mutates its COW copy and exits with status 42.
        let v = unsafe { core::ptr::read_volatile(ptr) };
        if v != 0x1122_3344 {
            exit_group(99);
        }
        unsafe {
            core::ptr::write_volatile(ptr, 0xAABB_CCDD);
        }
        let v2 = unsafe { core::ptr::read_volatile(ptr) };
        exit_group(if v2 == 0xAABB_CCDD { 42 } else { 98 });
    }

    let mut wstatus: i32 = 0;
    let w = wait4(pid as i32, &mut wstatus, 0);
    let parent_val = unsafe { core::ptr::read_volatile(ptr) };
    let _ = munmap(page as usize, 4096);

    if w != pid {
        return TestOutcome::Fail("wait4 returned wrong pid");
    }
    if (wstatus & 0x7f) != 0 || ((wstatus >> 8) & 0xff) != 42 {
        return TestOutcome::Fail("child exit status != 42");
    }
    if parent_val != 0x1122_3344 {
        return TestOutcome::Fail("COW isolation violated");
    }
    TestOutcome::Pass
}

// =============================================================================
// 3. 2 MiB THP + partial mprotect + partial munmap split
// =============================================================================

fn test_thp_split() -> TestOutcome {
    const FOUR_MB: usize = 4 * 1024 * 1024;
    const TWO_MB: usize = 2 * 1024 * 1024;

    let base = mmap(
        0,
        FOUR_MB,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0,
    );
    if base < 0 {
        return TestOutcome::Fail("mmap 4MiB failed");
    }
    let raw = base as usize;
    let aligned_2m = (raw + TWO_MB - 1) & !(TWO_MB - 1);

    let _ = madvise(aligned_2m, TWO_MB, MADV_HUGEPAGE);

    // Touch pages across the 2 MiB region.
    let mut off = 0usize;
    while off < TWO_MB {
        unsafe {
            core::ptr::write_volatile((aligned_2m + off) as *mut u64, (off as u64) ^ 0xA5A5_5A5A);
        }
        off += 4096;
    }

    // Split the 2 MiB huge page by changing protection on a middle 4 KiB page.
    let mid = aligned_2m + 128 * 4096;
    if mprotect(mid, 4096, PROT_READ) != 0 {
        let _ = munmap(raw, FOUR_MB);
        return TestOutcome::Fail("mprotect middle 4K failed");
    }

    // Verify surrounding pages still hold data & remain writable.
    let before = unsafe { core::ptr::read_volatile((mid - 4096) as *const u64) };
    let middle = unsafe { core::ptr::read_volatile(mid as *const u64) };
    let after = unsafe { core::ptr::read_volatile((mid + 4096) as *const u64) };
    if before != (((127 * 4096) as u64) ^ 0xA5A5_5A5A)
        || middle != (((128 * 4096) as u64) ^ 0xA5A5_5A5A)
        || after != (((129 * 4096) as u64) ^ 0xA5A5_5A5A)
    {
        let _ = munmap(raw, FOUR_MB);
        return TestOutcome::Fail("THP split corrupted data");
    }

    // Partial unmap of a single 4 KiB page inside the 2 MiB region.
    if munmap(aligned_2m + 256 * 4096, 4096) != 0 {
        let _ = munmap(raw, FOUR_MB);
        return TestOutcome::Fail("partial munmap failed");
    }

    // Verify page right after the hole still holds exact data.
    let after_hole = unsafe { core::ptr::read_volatile((aligned_2m + 257 * 4096) as *const u64) };
    let _ = munmap(raw, aligned_2m + 256 * 4096 - raw);
    let tail_start = aligned_2m + 257 * 4096;
    let _ = munmap(tail_start, (raw + FOUR_MB) - tail_start);

    if after_hole != (((257 * 4096) as u64) ^ 0xA5A5_5A5A) {
        return TestOutcome::Fail("data corrupted after partial munmap");
    }
    TestOutcome::Pass
}

// =============================================================================
// 4. SMP clone() + futex() synchronization
// =============================================================================

#[repr(C)]
struct FutexShared {
    done: AtomicU32,
    counter: AtomicU32,
    ctid: AtomicU32,
}

extern "C" fn futex_worker(arg: usize) -> ! {
    let sh = unsafe { &*(arg as *const FutexShared) };
    sh.counter.fetch_add(1234, Ordering::SeqCst);
    sh.done.store(1, Ordering::Release);
    let _ = futex_wake(sh.done.as_ptr(), 1);
    unsafe {
        let _ = crate::arch::syscall1(nr::EXIT, 0);
    }
    loop {}
}

fn test_smp_clone_futex() -> TestOutcome {
    let stack = mmap(
        0,
        65536,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0,
    );
    if stack < 0 {
        return TestOutcome::Fail("stack mmap failed");
    }
    let sh = FutexShared {
        done: AtomicU32::new(0),
        counter: AtomicU32::new(0),
        ctid: AtomicU32::new(1),
    };
    let flags = CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_CHILD_CLEARTID;
    let tid = unsafe {
        clone_thread(
            flags,
            (stack as usize) + 65536,
            0,
            sh.ctid.as_ptr() as usize,
            0,
            futex_worker,
            &sh as *const FutexShared as usize,
        )
    };
    if tid < 0 {
        let _ = munmap(stack as usize, 65536);
        return TestOutcome::Fail("clone thread failed");
    }

    while sh.done.load(Ordering::Acquire) == 0 {
        let _ = futex_wait(sh.done.as_ptr(), 0);
    }
    let val = sh.counter.load(Ordering::SeqCst);
    // Wait via true CLONE_CHILD_CLEARTID shared futex until the kernel zeros `sh.ctid` on worker
    // exit before unmapping the worker's stack (eliminates SMP stack-unmap race; matches Linux/musl
    // `pthread_join`, since kernel `CLONE_CHILD_CLEARTID` wakes on the shared futex key!).
    loop {
        let cur = sh.ctid.load(Ordering::Acquire);
        if cur == 0 {
            break;
        }
        let _ = futex_wait_shared(sh.ctid.as_ptr(), cur);
    }
    let _ = munmap(stack as usize, 65536);

    if val != 1234 {
        return TestOutcome::Fail("futex worker counter mismatch");
    }
    TestOutcome::Pass
}

// =============================================================================
// 5. Signals (rt_sigaction, rt_sigprocmask, tgkill, rt_sigreturn)
// =============================================================================

static SIGUSR1_HITS: AtomicU32 = AtomicU32::new(0);

extern "C" fn sigusr1_handler(_sig: i32) {
    SIGUSR1_HITS.fetch_add(1, Ordering::SeqCst);
}

fn test_signals() -> TestOutcome {
    SIGUSR1_HITS.store(0, Ordering::SeqCst);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let act = KSigAction {
        sa_handler: sigusr1_handler as *const () as usize as u64,
        sa_flags: SA_RESTORER,
        sa_restorer: r20_sigreturn_trampoline as *const () as usize as u64,
        sa_mask: 0,
    };
    #[cfg(any(target_arch = "riscv64", target_arch = "loongarch64"))]
    let act = KSigAction {
        sa_handler: sigusr1_handler as *const () as usize as u64,
        sa_flags: 0,
        sa_mask: 0,
    };
    let mut old = KSigAction::default();
    if rt_sigaction(SIGUSR1, &act, &mut old) != 0 {
        return TestOutcome::Fail("rt_sigaction failed");
    }

    let mask: u64 = 1u64 << (SIGUSR1 - 1);
    if rt_sigprocmask(SIG_BLOCK, &mask, core::ptr::null_mut()) != 0 {
        return TestOutcome::Fail("rt_sigprocmask(BLOCK) failed");
    }

    let pid = getpid() as i32;
    let tid = gettid() as i32;
    if tgkill(pid, tid, SIGUSR1) != 0 {
        return TestOutcome::Fail("tgkill failed");
    }
    if SIGUSR1_HITS.load(Ordering::SeqCst) != 0 {
        return TestOutcome::Fail("signal delivered while masked");
    }

    let mut pending: u64 = 0;
    let _ = rt_sigpending(&mut pending);

    if rt_sigprocmask(SIG_UNBLOCK, &mask, core::ptr::null_mut()) != 0 {
        return TestOutcome::Fail("rt_sigprocmask(UNBLOCK) failed");
    }
    // Yield once in case delivery happens on next trap return.
    if SIGUSR1_HITS.load(Ordering::SeqCst) == 0 {
        sched_yield();
    }

    // Restore default handler.
    let _ = rt_sigaction(SIGUSR1, &old, core::ptr::null_mut());

    if SIGUSR1_HITS.load(Ordering::SeqCst) < 1 {
        return TestOutcome::Fail("SIGUSR1 handler did not run after unblock");
    }
    TestOutcome::Pass
}

// =============================================================================
// 6. Pipe + splice + tee + sendfile + copy_file_range
// =============================================================================

fn test_pipe_splice_sendfile() -> TestOutcome {
    let mut p1 = [-1i32; 2];
    let mut p2 = [-1i32; 2];
    if pipe2(&mut p1, O_NONBLOCK) != 0 || pipe2(&mut p2, O_NONBLOCK) != 0 {
        return TestOutcome::Fail("pipe2 failed");
    }

    let msg = b"R20_PIPE_SPLICE_SENDFILE_OK!";
    if write(p1[1], msg) != msg.len() as isize {
        return TestOutcome::Fail("pipe write failed");
    }

    // tee duplicates from p1[0] -> p2[1] without consuming p1[0]
    let t = tee(p1[0], p2[1], msg.len());
    if t == msg.len() as isize {
        let mut tbuf = [0u8; 64];
        let r = read(p2[0], &mut tbuf);
        if r != msg.len() as isize || &tbuf[..msg.len()] != msg {
            return TestOutcome::Fail("tee data mismatch");
        }
    }

    // splice moves p1[0] -> p2[1]
    if splice(p1[0], core::ptr::null_mut(), p2[1], core::ptr::null_mut(), msg.len())
        != msg.len() as isize
    {
        return TestOutcome::Fail("splice failed");
    }
    let mut sbuf = [0u8; 64];
    if read(p2[0], &mut sbuf) != msg.len() as isize || &sbuf[..msg.len()] != msg {
        return TestOutcome::Fail("splice data mismatch");
    }

    // memfd + sendfile -> p2[1]
    let mfd = memfd_create(b"probe-sf\0", 0) as i32;
    if mfd >= 0 {
        let _ = write(mfd, msg);
        let mut off: i64 = 0;
        let sf = sendfile(p2[1], mfd, &mut off, msg.len());
        let mut fbuf = [0u8; 64];
        let fr = read(p2[0], &mut fbuf);
        let _ = close(mfd);
        if sf != msg.len() as isize || fr != msg.len() as isize || &fbuf[..msg.len()] != msg {
            let _ = close(p1[0]);
            let _ = close(p1[1]);
            let _ = close(p2[0]);
            let _ = close(p2[1]);
            return TestOutcome::Fail("sendfile mismatch");
        }
    }

    let _ = close(p1[0]);
    let _ = close(p1[1]);
    let _ = close(p2[0]);
    let _ = close(p2[1]);
    TestOutcome::Pass
}

// =============================================================================
// 7. epoll + eventfd + timerfd
// =============================================================================

fn test_epoll_eventfd_timerfd() -> TestOutcome {
    let epfd = epoll_create1(0) as i32;
    if epfd < 0 {
        return TestOutcome::Fail("epoll_create1 failed");
    }
    let efd = eventfd2(0, O_NONBLOCK) as i32;
    if efd < 0 {
        let _ = close(epfd);
        return TestOutcome::Fail("eventfd2 failed");
    }
    let ev = EpollEvent {
        events: EPOLLIN | EPOLLET,
        #[cfg(not(target_arch = "x86_64"))]
        _pad: 0,
        data: 0x1234_5678_9ABC_DEF0,
    };
    if epoll_ctl(epfd, EPOLL_CTL_ADD, efd, &ev) != 0 {
        let _ = close(efd);
        let _ = close(epfd);
        return TestOutcome::Fail("epoll_ctl ADD failed");
    }
    let one: u64 = 1;
    let _ = write(efd, &one.to_ne_bytes());

    let mut out = [EpollEvent::default(); 4];
    let n = epoll_pwait(epfd, &mut out, 100);
    let data = out[0].data;
    let _ = close(efd);
    let _ = close(epfd);

    if n != 1 || data != 0x1234_5678_9ABC_DEF0 {
        return TestOutcome::Fail("epoll_pwait event mismatch");
    }

    let tfd = timerfd_create(CLOCK_MONOTONIC, O_NONBLOCK) as i32;
    if tfd >= 0 {
        let spec = ITimerSpec {
            it_interval: Timespec { tv_sec: 0, tv_nsec: 0 },
            it_value: Timespec { tv_sec: 1, tv_nsec: 0 },
        };
        let mut cur = ITimerSpec::default();
        let ok = timerfd_settime(tfd, 0, &spec, core::ptr::null_mut()) == 0
            && timerfd_gettime(tfd, &mut cur) == 0;
        let _ = close(tfd);
        if !ok {
            return TestOutcome::Fail("timerfd settime/gettime failed");
        }
    }
    TestOutcome::Pass
}

// =============================================================================
// 8. io_uring shared SQ/CQ ring test
// =============================================================================

fn test_io_uring() -> TestOutcome {
    let mut params = IoUringParams::default();
    let ring_fd = io_uring_setup(8, &mut params) as i32;
    if ring_fd < 0 {
        return TestOutcome::Fail("io_uring_setup failed");
    }

    let ring_sz = (params.sq_off.array as usize) + (params.sq_entries as usize) * 4;
    let cq_sz = (params.cq_off.cqes as usize) + (params.cq_entries as usize) * size_of::<IoUringCqe>();
    let map_sz = if ring_sz > cq_sz { ring_sz } else { cq_sz };

    let ring_ptr = mmap(0, map_sz, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, IORING_OFF_SQ_RING);
    let sqes_ptr = mmap(
        0,
        (params.sq_entries as usize) * size_of::<IoUringSqe>(),
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        ring_fd,
        IORING_OFF_SQES,
    );
    if ring_ptr < 0 || sqes_ptr < 0 {
        let _ = close(ring_fd);
        return TestOutcome::Fail("io_uring mmap failed");
    }

    let mut pipefds = [-1i32; 2];
    if pipe2(&mut pipefds, O_NONBLOCK) != 0 {
        let _ = close(ring_fd);
        return TestOutcome::Fail("pipe2 for io_uring failed");
    }

    let tx = b"IO_URING_OK";
    let mut rx = [0u8; 16];

    unsafe {
        let rbase = ring_ptr as *mut u8;
        let sqes = sqes_ptr as *mut IoUringSqe;
        let sq_array = rbase.add(params.sq_off.array as usize) as *mut u32;
        let sq_tail = &*(rbase.add(params.sq_off.tail as usize) as *const AtomicU32);
        let cq_head = &*(rbase.add(params.cq_off.head as usize) as *const AtomicU32);
        let cq_tail = &*(rbase.add(params.cq_off.tail as usize) as *const AtomicU32);
        let cq_mask = *(rbase.add(params.cq_off.ring_mask as usize) as *const u32);
        let cqes = rbase.add(params.cq_off.cqes as usize) as *const IoUringCqe;

        // SQE 0: NOP
        let mut s0 = IoUringSqe::default();
        s0.opcode = IORING_OP_NOP;
        s0.user_data = 1;
        core::ptr::write(sqes.add(0), s0);
        *sq_array.add(0) = 0;

        // SQE 1: WRITE to pipe
        let mut s1 = IoUringSqe::default();
        s1.opcode = IORING_OP_WRITE;
        s1.fd = pipefds[1];
        s1.addr = tx.as_ptr() as u64;
        s1.len = tx.len() as u32;
        s1.off = u64::MAX;
        s1.user_data = 2;
        core::ptr::write(sqes.add(1), s1);
        *sq_array.add(1) = 1;

        // SQE 2: POLL_ADD on pipe read end
        let mut s2 = IoUringSqe::default();
        s2.opcode = IORING_OP_POLL_ADD;
        s2.fd = pipefds[0];
        s2.op_flags = EPOLLIN;
        s2.user_data = 3;
        core::ptr::write(sqes.add(2), s2);
        *sq_array.add(2) = 2;

        // SQE 3: READ from pipe
        let mut s3 = IoUringSqe::default();
        s3.opcode = IORING_OP_READ;
        s3.fd = pipefds[0];
        s3.addr = rx.as_mut_ptr() as u64;
        s3.len = tx.len() as u32;
        s3.off = u64::MAX;
        s3.user_data = 4;
        core::ptr::write(sqes.add(3), s3);
        *sq_array.add(3) = 3;

        sq_tail.store(4, Ordering::Release);

        let sub = io_uring_enter(ring_fd, 4, 4, IORING_ENTER_GETEVENTS);
        let mut ok = sub == 4;
        let tail = cq_tail.load(Ordering::Acquire);
        let mut head = cq_head.load(Ordering::Relaxed);
        let mut seen = 0u32;
        while head != tail {
            let cqe = core::ptr::read(cqes.add((head & cq_mask) as usize));
            if cqe.user_data == 1 && cqe.res != 0 {
                ok = false;
            }
            if cqe.user_data == 2 && cqe.res != tx.len() as i32 {
                ok = false;
            }
            if cqe.user_data == 4 && cqe.res != tx.len() as i32 {
                ok = false;
            }
            head = head.wrapping_add(1);
            seen += 1;
        }
        cq_head.store(head, Ordering::Release);

        let _ = munmap(sqes_ptr as usize, (params.sq_entries as usize) * size_of::<IoUringSqe>());
        let _ = munmap(ring_ptr as usize, map_sz);
        let _ = close(pipefds[0]);
        let _ = close(pipefds[1]);
        let _ = close(ring_fd);

        if !ok || seen < 4 || &rx[..tx.len()] != tx {
            return TestOutcome::Fail("io_uring CQE/payload verification failed");
        }
    }
    TestOutcome::Pass
}

// =============================================================================
// 9. vDSO clock_gettime
// =============================================================================

fn test_vdso_clock(vdso_fn: Option<VdsoClockGettimeFn>) -> TestOutcome {
    let mut ts_sys = Timespec::default();
    if clock_gettime(CLOCK_MONOTONIC, &mut ts_sys) != 0 {
        return TestOutcome::Fail("syscall clock_gettime failed");
    }
    if let Some(f) = vdso_fn {
        let mut ts_vdso = Timespec::default();
        let rc = unsafe { f(CLOCK_MONOTONIC, &mut ts_vdso) };
        if rc != 0 {
            return TestOutcome::Fail("vdso clock_gettime returned non-zero");
        }
        let mut ts_after = Timespec::default();
        let _ = clock_gettime(CLOCK_MONOTONIC, &mut ts_after);
        if ts_vdso.to_ns() + 10_000_000 < ts_sys.to_ns() {
            return TestOutcome::Fail("vdso time trailed syscall significantly");
        }
        TestOutcome::Pass
    } else {
        TestOutcome::Pass
    }
}

// =============================================================================
// 10. memfd_create + seals + AF_UNIX SCM_RIGHTS FD passing
// =============================================================================

fn test_memfd_scm_rights() -> TestOutcome {
    let mfd = memfd_create(b"probe-shm\0", MFD_ALLOW_SEALING) as i32;
    if mfd < 0 {
        return TestOutcome::Fail("memfd_create failed");
    }
    let payload = b"R20_WAYLAND_SCM_RIGHTS_OK";
    if write(mfd, payload) != payload.len() as isize {
        let _ = close(mfd);
        return TestOutcome::Fail("memfd write failed");
    }
    let _ = fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK);
    let _ = lseek(mfd, 0, 0);

    let mut sv = [-1i32; 2];
    if socketpair(AF_UNIX, SOCK_STREAM, 0, &mut sv) != 0 {
        let _ = close(mfd);
        return TestOutcome::Fail("AF_UNIX socketpair failed");
    }

    let mut ctrl_tx = [0u8; 32];
    let cmsg_len = size_of::<CmsgHdr>() + 4;
    let hdr = CmsgHdr {
        cmsg_len: cmsg_len as u64,
        cmsg_level: SOL_SOCKET,
        cmsg_type: SCM_RIGHTS,
    };
    unsafe {
        core::ptr::write_unaligned(ctrl_tx.as_mut_ptr() as *mut CmsgHdr, hdr);
        core::ptr::write_unaligned(ctrl_tx.as_mut_ptr().add(size_of::<CmsgHdr>()) as *mut i32, mfd);
    }
    let body = b"X";
    let tx_iov = IoVec {
        iov_base: body.as_ptr() as u64,
        iov_len: 1,
    };
    let tx_msg = MsgHdr {
        msg_iov: &tx_iov as *const _ as u64,
        msg_iovlen: 1,
        msg_control: ctrl_tx.as_ptr() as u64,
        msg_controllen: size_of_cmsg_aligned(4) as u64,
        ..Default::default()
    };
    if sendmsg(sv[0], &tx_msg, 0) != 1 {
        let _ = close(sv[0]);
        let _ = close(sv[1]);
        let _ = close(mfd);
        return TestOutcome::Fail("sendmsg SCM_RIGHTS failed");
    }

    let mut rx_body = [0u8; 4];
    let mut rx_iov = IoVec {
        iov_base: rx_body.as_mut_ptr() as u64,
        iov_len: 1,
    };
    let mut ctrl_rx = [0u8; 32];
    let mut rx_msg = MsgHdr {
        msg_iov: &mut rx_iov as *mut _ as u64,
        msg_iovlen: 1,
        msg_control: ctrl_rx.as_mut_ptr() as u64,
        msg_controllen: ctrl_rx.len() as u64,
        ..Default::default()
    };
    if recvmsg(sv[1], &mut rx_msg, 0) != 1 || rx_msg.msg_controllen < cmsg_len as u64 {
        let _ = close(sv[0]);
        let _ = close(sv[1]);
        let _ = close(mfd);
        return TestOutcome::Fail("recvmsg SCM_RIGHTS failed");
    }
    let rx_fd = unsafe {
        core::ptr::read_unaligned(ctrl_rx.as_ptr().add(size_of::<CmsgHdr>()) as *const i32)
    };
    let mut verify = [0u8; 64];
    let n = read(rx_fd, &mut verify);
    let _ = close(rx_fd);
    let _ = close(sv[0]);
    let _ = close(sv[1]);
    let _ = close(mfd);

    if n != payload.len() as isize || &verify[..payload.len()] != payload {
        return TestOutcome::Fail("received memfd payload mismatch");
    }
    TestOutcome::Pass
}

// =============================================================================
// 11. IPv4 & IPv6 TCP + UDP loopback
// =============================================================================

fn test_net_loopback() -> TestOutcome {
    // --- IPv4 UDP loopback ---
    let u4_srv = socket(AF_INET, SOCK_DGRAM, 0) as i32;
    let u4_cli = socket(AF_INET, SOCK_DGRAM, 0) as i32;
    if u4_srv < 0 || u4_cli < 0 {
        return TestOutcome::Fail("IPv4 UDP socket failed");
    }
    let mut sa4 = SockAddrIn {
        sin_family: AF_INET as u16,
        sin_port: 0,
        sin_addr: [127, 0, 0, 1],
        sin_zero: [0; 8],
    };
    if bind(u4_srv, &sa4 as *const _ as *const u8, size_of::<SockAddrIn>()) != 0 {
        let _ = close(u4_srv);
        let _ = close(u4_cli);
        return TestOutcome::Fail("IPv4 UDP bind failed");
    }
    let mut len4 = size_of::<SockAddrIn>() as u32;
    let _ = getsockname(u4_srv, &mut sa4 as *mut _ as *mut u8, &mut len4);
    let msg4 = b"UDP4_PING";
    let mut buf4 = [0u8; 32];
    if sendto(u4_cli, msg4, 0, &sa4 as *const _ as *const u8, size_of::<SockAddrIn>())
        != msg4.len() as isize
        || recvfrom(u4_srv, &mut buf4, 0, core::ptr::null_mut(), core::ptr::null_mut())
            != msg4.len() as isize
        || &buf4[..msg4.len()] != msg4
    {
        let _ = close(u4_srv);
        let _ = close(u4_cli);
        return TestOutcome::Fail("IPv4 UDP loopback mismatch");
    }
    let _ = close(u4_srv);
    let _ = close(u4_cli);

    // --- IPv4 TCP loopback ---
    let t4_srv = socket(AF_INET, SOCK_STREAM, 0) as i32;
    let t4_cli = socket(AF_INET, SOCK_STREAM, 0) as i32;
    if t4_srv < 0 || t4_cli < 0 {
        return TestOutcome::Fail("IPv4 TCP socket failed");
    }
    let one: i32 = 1;
    let _ = setsockopt(t4_srv, SOL_SOCKET, SO_REUSEADDR, &one as *const _ as *const u8, 4);
    let mut tsa4 = SockAddrIn {
        sin_family: AF_INET as u16,
        sin_port: 0,
        sin_addr: [127, 0, 0, 1],
        sin_zero: [0; 8],
    };
    if bind(t4_srv, &tsa4 as *const _ as *const u8, size_of::<SockAddrIn>()) != 0
        || listen(t4_srv, 4) != 0
    {
        let _ = close(t4_srv);
        let _ = close(t4_cli);
        return TestOutcome::Fail("IPv4 TCP bind/listen failed");
    }
    let mut tlen4 = size_of::<SockAddrIn>() as u32;
    let _ = getsockname(t4_srv, &mut tsa4 as *mut _ as *mut u8, &mut tlen4);
    if connect(t4_cli, &tsa4 as *const _ as *const u8, size_of::<SockAddrIn>()) != 0 {
        let _ = close(t4_srv);
        let _ = close(t4_cli);
        return TestOutcome::Fail("IPv4 TCP connect failed");
    }
    let t4_acc = accept(t4_srv, core::ptr::null_mut(), core::ptr::null_mut()) as i32;
    if t4_acc < 0 {
        let _ = close(t4_srv);
        let _ = close(t4_cli);
        return TestOutcome::Fail("IPv4 TCP accept failed");
    }
    let tmsg = b"TCP4_OK!";
    let mut tbuf = [0u8; 32];
    let ok_t4 = write(t4_cli, tmsg) == tmsg.len() as isize
        && read(t4_acc, &mut tbuf) == tmsg.len() as isize
        && &tbuf[..tmsg.len()] == tmsg;
    let _ = close(t4_acc);
    let _ = close(t4_cli);
    let _ = close(t4_srv);
    if !ok_t4 {
        return TestOutcome::Fail("IPv4 TCP data mismatch");
    }

    // --- IPv6 UDP + TCP loopback ---
    let u6_srv = socket(AF_INET6, SOCK_DGRAM, 0) as i32;
    let u6_cli = socket(AF_INET6, SOCK_DGRAM, 0) as i32;
    if u6_srv >= 0 && u6_cli >= 0 {
        let mut sa6 = SockAddrIn6 {
            sin6_family: AF_INET6 as u16,
            sin6_port: 0,
            sin6_flowinfo: 0,
            sin6_addr: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            sin6_scope_id: 0,
        };
        if bind(u6_srv, &sa6 as *const _ as *const u8, size_of::<SockAddrIn6>()) == 0 {
            let mut len6 = size_of::<SockAddrIn6>() as u32;
            let _ = getsockname(u6_srv, &mut sa6 as *mut _ as *mut u8, &mut len6);
            let msg6 = b"UDP6_PING";
            let mut buf6 = [0u8; 32];
            let ok6 = sendto(u6_cli, msg6, 0, &sa6 as *const _ as *const u8, size_of::<SockAddrIn6>())
                == msg6.len() as isize
                && recvfrom(u6_srv, &mut buf6, 0, core::ptr::null_mut(), core::ptr::null_mut())
                    == msg6.len() as isize
                && &buf6[..msg6.len()] == msg6;
            let _ = close(u6_srv);
            let _ = close(u6_cli);
            if !ok6 {
                return TestOutcome::Fail("IPv6 UDP loopback mismatch");
            }
        } else {
            let _ = close(u6_srv);
            let _ = close(u6_cli);
        }
    }

    let t6_srv = socket(AF_INET6, SOCK_STREAM, 0) as i32;
    let t6_cli = socket(AF_INET6, SOCK_STREAM, 0) as i32;
    if t6_srv >= 0 && t6_cli >= 0 {
        let mut tsa6 = SockAddrIn6 {
            sin6_family: AF_INET6 as u16,
            sin6_port: 0,
            sin6_flowinfo: 0,
            sin6_addr: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            sin6_scope_id: 0,
        };
        if bind(t6_srv, &tsa6 as *const _ as *const u8, size_of::<SockAddrIn6>()) == 0
            && listen(t6_srv, 4) == 0
        {
            let mut tlen6 = size_of::<SockAddrIn6>() as u32;
            let _ = getsockname(t6_srv, &mut tsa6 as *mut _ as *mut u8, &mut tlen6);
            if connect(t6_cli, &tsa6 as *const _ as *const u8, size_of::<SockAddrIn6>()) == 0 {
                let t6_acc = accept(t6_srv, core::ptr::null_mut(), core::ptr::null_mut()) as i32;
                if t6_acc >= 0 {
                    let msg6 = b"TCP6_OK!";
                    let mut b6 = [0u8; 32];
                    let ok = write(t6_cli, msg6) == msg6.len() as isize
                        && read(t6_acc, &mut b6) == msg6.len() as isize
                        && &b6[..msg6.len()] == msg6;
                    let _ = close(t6_acc);
                    if !ok {
                        let _ = close(t6_cli);
                        let _ = close(t6_srv);
                        return TestOutcome::Fail("IPv6 TCP data mismatch");
                    }
                }
            }
        }
        let _ = close(t6_cli);
        let _ = close(t6_srv);
    }

    TestOutcome::Pass
}

// =============================================================================
// 12. DRM dumb-buffer (`/dev/dri/card0`) & evdev (`/dev/input/event0`)
// =============================================================================

#[repr(C)]
#[derive(Default)]
struct DrmVersion {
    version_major: i32,
    version_minor: i32,
    version_patchlevel: i32,
    _pad: i32,
    name_len: usize,
    name: usize,
    date_len: usize,
    date: usize,
    desc_len: usize,
    desc: usize,
}

#[repr(C)]
#[derive(Default)]
struct DrmGetCap {
    capability: u64,
    value: u64,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeCreateDumb {
    height: u32,
    width: u32,
    bpp: u32,
    flags: u32,
    handle: u32,
    pitch: u32,
    size: u64,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeMapDumb {
    handle: u32,
    pad: u32,
    offset: u64,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeDestroyDumb {
    handle: u32,
}

fn test_drm_and_evdev() -> TestOutcome {
    let mut ran_any = false;

    let dri = openat(AT_FDCWD, b"/dev/dri/card0\0", O_RDWR, 0) as i32;
    if dri >= 0 {
        ran_any = true;
        let drm_ver_cmd = ioc(3, b'd', 0x00, size_of::<DrmVersion>());
        let drm_cap_cmd = ioc(3, b'd', 0x0c, size_of::<DrmGetCap>());
        let drm_create_dumb = ioc(3, b'd', 0xB2, size_of::<DrmModeCreateDumb>());
        let drm_map_dumb = ioc(3, b'd', 0xB3, size_of::<DrmModeMapDumb>());
        let drm_destroy_dumb = ioc(3, b'd', 0xB4, size_of::<DrmModeDestroyDumb>());

        let mut name_buf = [0u8; 32];
        let mut ver = DrmVersion {
            name_len: name_buf.len(),
            name: name_buf.as_mut_ptr() as usize,
            ..Default::default()
        };
        if ioctl(dri, drm_ver_cmd, &mut ver as *mut _ as usize) != 0 {
            let _ = close(dri);
            return TestOutcome::Fail("DRM_IOCTL_VERSION failed");
        }
        let mut cap = DrmGetCap {
            capability: 1, // DRM_CAP_DUMB_BUFFER
            value: 0,
        };
        let _ = ioctl(dri, drm_cap_cmd, &mut cap as *mut _ as usize);

        let mut dumb = DrmModeCreateDumb {
            width: 64,
            height: 64,
            bpp: 32,
            ..Default::default()
        };
        if ioctl(dri, drm_create_dumb, &mut dumb as *mut _ as usize) == 0 && dumb.size >= 64 * 64 * 4 {
            let mut map = DrmModeMapDumb {
                handle: dumb.handle,
                pad: 0,
                offset: 0,
            };
            if ioctl(dri, drm_map_dumb, &mut map as *mut _ as usize) == 0 {
                let fb = mmap(
                    0,
                    dumb.size as usize,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    dri,
                    map.offset,
                );
                if fb >= 0 {
                    unsafe {
                        core::ptr::write_volatile(fb as *mut u32, 0x00FF_8040);
                    }
                    let _ = munmap(fb as usize, dumb.size as usize);
                }
            }
            let mut destroy = DrmModeDestroyDumb { handle: dumb.handle };
            let _ = ioctl(dri, drm_destroy_dumb, &mut destroy as *mut _ as usize);
        }
        let _ = close(dri);
    }

    let ev = openat(AT_FDCWD, b"/dev/input/event0\0", O_RDONLY | O_NONBLOCK, 0) as i32;
    if ev >= 0 {
        ran_any = true;
        let eviocgversion = ioc(2, b'E', 0x01, 4);
        let eviocgname = ioc(2, b'E', 0x06, 64);
        let mut ver: i32 = 0;
        let mut ename = [0u8; 64];
        let _ = ioctl(ev, eviocgversion, &mut ver as *mut i32 as usize);
        let _ = ioctl(ev, eviocgname, ename.as_mut_ptr() as usize);
        let mut pfd = PollFd {
            fd: ev,
            events: EPOLLIN as i16,
            revents: 0,
        };
        let _ = poll_one(&mut pfd, 0);
        let _ = close(ev);
    }

    if !ran_any {
        return TestOutcome::Skip("/dev/dri/card0 and /dev/input/event0 not accessible");
    }
    TestOutcome::Pass
}

// =============================================================================
// 13. ext4 & FAT32 storage RW check
// =============================================================================

fn test_storage_ext4_fat32() -> TestOutcome {
    let mut checked = 0u32;

    // ext4 check
    let fd = openat(AT_FDCWD, b"/mnt/ext4/hello.txt\0", O_RDONLY, 0) as i32;
    if fd >= 0 {
        checked += 1;
        let mut buf = [0u8; 64];
        let n = read(fd, &mut buf);
        let _ = close(fd);
        if n <= 0 {
            return TestOutcome::Fail("ext4 hello.txt read failed");
        }
        // RW test file on ext4
        let wf = openat(
            AT_FDCWD,
            b"/mnt/ext4/probe_rw.tmp\0",
            O_CREAT | O_RDWR | O_TRUNC,
            0o644,
        ) as i32;
        if wf >= 0 {
            let msg = b"R20_EXT4_RW_OK";
            let wn = write(wf, msg);
            let _ = lseek(wf, 0, 0);
            let mut rb = [0u8; 32];
            let rn = read(wf, &mut rb);
            let _ = close(wf);
            let _ = unlinkat(AT_FDCWD, b"/mnt/ext4/probe_rw.tmp\0", 0);
            if wn != msg.len() as isize || rn != msg.len() as isize || &rb[..msg.len()] != msg {
                return TestOutcome::Fail("ext4 read/write roundtrip mismatch");
            }
        }
        // Persistent write check (NOT unlinked — verified post-QEMU via host e2fsck + debugfs).
        let pf = openat(
            AT_FDCWD,
            b"/mnt/ext4/r20_persist.txt\0",
            O_CREAT | O_RDWR | O_TRUNC,
            0o644,
        ) as i32;
        if pf < 0 {
            return TestOutcome::Fail("ext4 open /mnt/ext4/r20_persist.txt failed");
        }
        let pmsg = b"R20_EXT4_PERSIST_OK\n";
        let wn = write(pf, pmsg);
        let fsrc = fsync(pf);
        let _ = lseek(pf, 0, 0);
        let mut prb = [0u8; 32];
        let rn = read(pf, &mut prb);
        let _ = close(pf);
        if wn != pmsg.len() as isize || fsrc < 0 || rn != pmsg.len() as isize || &prb[..pmsg.len()] != pmsg {
            return TestOutcome::Fail("ext4 persistent file write/fsync/readback failed");
        }
    }

    // FAT32 check
    let fat_fd = {
        let f1 = openat(AT_FDCWD, b"/mnt/fat32/HELLO.TXT\0", O_RDONLY, 0) as i32;
        if f1 >= 0 {
            f1
        } else {
            openat(AT_FDCWD, b"/mnt/fat32/hello.txt\0", O_RDONLY, 0) as i32
        }
    };
    if fat_fd >= 0 {
        checked += 1;
        let mut buf = [0u8; 64];
        let n = read(fat_fd, &mut buf);
        let _ = close(fat_fd);
        if n <= 0 {
            return TestOutcome::Fail("fat32 HELLO.TXT read failed");
        }
        let wf = openat(
            AT_FDCWD,
            b"/mnt/fat32/PROBE.TMP\0",
            O_CREAT | O_RDWR | O_TRUNC,
            0o644,
        ) as i32;
        if wf >= 0 {
            let msg = b"R20_FAT32_RW_OK";
            let wn = write(wf, msg);
            let _ = lseek(wf, 0, 0);
            let mut rb = [0u8; 32];
            let rn = read(wf, &mut rb);
            let _ = close(wf);
            let _ = unlinkat(AT_FDCWD, b"/mnt/fat32/PROBE.TMP\0", 0);
            if wn != msg.len() as isize || rn != msg.len() as isize || &rb[..msg.len()] != msg {
                return TestOutcome::Fail("fat32 read/write roundtrip mismatch");
            }
        }
        // Persistent write check (NOT unlinked — verified post-QEMU via host fsck.fat + mtype).
        let pf = openat(
            AT_FDCWD,
            b"/mnt/fat32/PERSIST.TXT\0",
            O_CREAT | O_RDWR | O_TRUNC,
            0o644,
        ) as i32;
        if pf < 0 {
            return TestOutcome::Fail("fat32 open /mnt/fat32/PERSIST.TXT failed");
        }
        let pmsg = b"R20_FAT32_PERSIST_OK\n";
        let wn = write(pf, pmsg);
        let fsrc = fsync(pf);
        let _ = lseek(pf, 0, 0);
        let mut prb = [0u8; 32];
        let rn = read(pf, &mut prb);
        let _ = close(pf);
        if wn != pmsg.len() as isize || fsrc < 0 || rn != pmsg.len() as isize || &prb[..pmsg.len()] != pmsg {
            return TestOutcome::Fail("fat32 persistent file write/fsync/readback failed");
        }
    }

    if checked == 0 {
        return TestOutcome::Skip("/mnt/ext4 and /mnt/fat32 not mounted");
    }
    sync();
    TestOutcome::Pass
}

// =============================================================================
// 14. VirtIO-Net SLIRP UDP probe (ARP + TX/RX path to 10.0.2.3:53)
// =============================================================================

fn test_net_slirp_virtio() -> TestOutcome {
    let fd = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK, 0) as i32;
    if fd < 0 {
        return TestOutcome::Skip("UDP socket creation unavailable");
    }
    // RFC 1035 minimal DNS A-record query for "a." (txid=0x5232, RD=1, QDCOUNT=1).
    let dns_query: [u8; 19] = [
        0x52, 0x32, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, b'a', 0x00,
        0x00, 0x01, 0x00, 0x01,
    ];
    let slirp_dns = SockAddrIn {
        sin_family: AF_INET as u16,
        sin_port: 53u16.to_be(),
        sin_addr: [10, 0, 2, 3],
        sin_zero: [0; 8],
    };
    let sent = sendto(
        fd,
        &dns_query,
        0,
        &slirp_dns as *const SockAddrIn as *const u8,
        size_of::<SockAddrIn>(),
    );
    if sent < 0 {
        let _ = close(fd);
        // -ENETUNREACH (-101), -EHOSTUNREACH (-113), -ENETDOWN (-100), -EAGAIN (-11):
        // gracefully skip when running without VirtIO-Net/SLIRP or offline route.
        return TestOutcome::Skip("SLIRP 10.0.2.3:53 route unavailable");
    }
    if sent != dns_query.len() as isize {
        let _ = close(fd);
        return TestOutcome::Fail("short UDP sendto on SLIRP probe");
    }
    // Brief non-blocking poll to exercise VirtIO-Net RX completion if SLIRP replies.
    let mut pfd = PollFd {
        fd,
        events: EPOLLIN as i16,
        revents: 0,
    };
    if poll_one(&mut pfd, 30) > 0 && (pfd.revents & (EPOLLIN as i16)) != 0 {
        let mut rx = [0u8; 256];
        let _ = recvfrom(fd, &mut rx, 0, core::ptr::null_mut(), core::ptr::null_mut());
    }
    let _ = close(fd);
    TestOutcome::Pass
}

// =============================================================================
// 15. Wayland / wlroots / seatd / libdrm / libudev / libinput Compatibility Suite
// =============================================================================

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmAuth {
    magic: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmSetClientCap {
    capability: u64,
    value: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeCardRes {
    fb_id_ptr: u64,
    crtc_id_ptr: u64,
    connector_id_ptr: u64,
    encoder_id_ptr: u64,
    count_fbs: u32,
    count_crtcs: u32,
    count_connectors: u32,
    count_encoders: u32,
    min_width: u32,
    max_width: u32,
    min_height: u32,
    max_height: u32,
}
const _: () = assert!(size_of::<DrmModeCardRes>() == 64);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeGetPlaneRes {
    plane_id_ptr: u64,
    count_planes: u32,
    _pad: u32,
}
const _: () = assert!(size_of::<DrmModeGetPlaneRes>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeGetPlane {
    plane_id: u32,
    crtc_id: u32,
    fb_id: u32,
    possible_crtcs: u32,
    gamma_size: u32,
    count_format_types: u32,
    format_type_ptr: u64,
}
const _: () = assert!(size_of::<DrmModeGetPlane>() == 32);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeObjGetProperties {
    props_ptr: u64,
    prop_values_ptr: u64,
    count_props: u32,
    obj_id: u32,
    obj_type: u32,
    _pad: u32,
}
const _: () = assert!(size_of::<DrmModeObjGetProperties>() == 32);

#[repr(C)]
#[derive(Copy, Clone)]
struct DrmModeGetProperty {
    values_ptr: u64,
    enum_blob_ptr: u64,
    prop_id: u32,
    flags: u32,
    name: [u8; 32],
    count_values: u32,
    count_enum_blobs: u32,
}
const _: () = assert!(size_of::<DrmModeGetProperty>() == 64);

impl Default for DrmModeGetProperty {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeGetBlob {
    blob_id: u32,
    length: u32,
    data: u64,
}
const _: () = assert!(size_of::<DrmModeGetBlob>() == 16);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeFbCmd2 {
    fb_id: u32,
    width: u32,
    height: u32,
    pixel_format: u32,
    flags: u32,
    handles: [u32; 4],
    pitches: [u32; 4],
    offsets: [u32; 4],
    modifier: [u64; 4],
}
const _: () = assert!(size_of::<DrmModeFbCmd2>() == 104);

#[repr(C)]
#[derive(Copy, Clone)]
struct DrmModeCrtc {
    set_connectors_ptr: u64,
    count_connectors: u32,
    crtc_id: u32,
    fb_id: u32,
    x: u32,
    y: u32,
    gamma_size: u32,
    mode_valid: u32,
    mode: [u8; 68],
}
const _: () = assert!(size_of::<DrmModeCrtc>() == 104);

impl Default for DrmModeCrtc {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeCrtcPageFlip {
    crtc_id: u32,
    fb_id: u32,
    flags: u32,
    reserved: u32,
    user_data: u64,
}
const _: () = assert!(size_of::<DrmModeCrtcPageFlip>() == 24);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeAtomic {
    flags: u32,
    count_objs: u32,
    objs_ptr: u64,
    count_props_ptr: u64,
    props_ptr: u64,
    prop_values_ptr: u64,
    reserved: u64,
    user_data: u64,
}
const _: () = assert!(size_of::<DrmModeAtomic>() == 56);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmModeCursor2 {
    flags: u32,
    crtc_id: u32,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    handle: u32,
    hot_x: i32,
    hot_y: i32,
}
const _: () = assert!(size_of::<DrmModeCursor2>() == 36);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct DrmEventVblank {
    ev_type: u32,
    length: u32,
    user_data: u64,
    tv_sec: u32,
    tv_usec: u32,
    sequence: u32,
    crtc_id: u32,
}
const _: () = assert!(size_of::<DrmEventVblank>() == 32);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct VtStat {
    v_active: u16,
    v_signal: u16,
    v_state: u16,
}

fn cstr_eq(buf: &[u8], target: &[u8]) -> bool {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    &buf[..n] == target
}

fn parse_uevent_seqnum(pkt: &[u8]) -> Option<u64> {
    let mut i = 0usize;
    while i < pkt.len() {
        let mut end = i;
        while end < pkt.len() && pkt[end] != 0 {
            end += 1;
        }
        let tok = &pkt[i..end];
        if tok.len() > 7 && &tok[..7] == b"SEQNUM=" {
            let mut val = 0u64;
            for &b in &tok[7..] {
                if !b.is_ascii_digit() {
                    return None;
                }
                val = val.saturating_mul(10).saturating_add((b - b'0') as u64);
            }
            return Some(val);
        }
        i = end + 1;
    }
    None
}

fn uevent_has_tok(pkt: &[u8], needle: &[u8]) -> bool {
    let mut i = 0usize;
    while i < pkt.len() {
        let mut end = i;
        while end < pkt.len() && pkt[end] != 0 {
            end += 1;
        }
        if &pkt[i..end] == needle {
            return true;
        }
        i = end + 1;
    }
    false
}

fn is_r20_kernel() -> bool {
    let mut u = UtsName::default();
    if uname(&mut u) != 0 {
        return false;
    }
    let rel = &u.release;
    let n = rel.iter().position(|&b| b == 0).unwrap_or(rel.len());
    let s = &rel[..n];
    // Matches "6.12.0-r20"
    s.windows(3).any(|w| w == b"r20")
}

fn test_wayland_stack_compat() -> TestOutcome {
    let on_r20 = is_r20_kernel();

    // --- (h) signalfd4 in epoll receiving blocked SIGUSR1 (128B signalfd_siginfo) ---
    {
        let mask: u64 = 1u64 << (SIGUSR1 - 1);
        if rt_sigprocmask(SIG_BLOCK, &mask, core::ptr::null_mut()) != 0 {
            return TestOutcome::Fail("(h) rt_sigprocmask(SIG_BLOCK, SIGUSR1) failed");
        }
        let sfd = signalfd4(-1, &mask, SFD_NONBLOCK | SFD_CLOEXEC) as i32;
        if sfd < 0 {
            let _ = rt_sigprocmask(SIG_UNBLOCK, &mask, core::ptr::null_mut());
            return TestOutcome::Fail("(h) signalfd4 create failed");
        }
        let epfd = epoll_create1(O_CLOEXEC) as i32;
        if epfd < 0 {
            let _ = close(sfd);
            let _ = rt_sigprocmask(SIG_UNBLOCK, &mask, core::ptr::null_mut());
            return TestOutcome::Fail("(h) epoll_create1 failed");
        }
        let ev = EpollEvent {
            events: EPOLLIN,
            #[cfg(not(target_arch = "x86_64"))]
            _pad: 0,
            data: 0x516F,
        };
        if epoll_ctl(epfd, EPOLL_CTL_ADD, sfd, &ev) != 0 {
            let _ = close(epfd);
            let _ = close(sfd);
            let _ = rt_sigprocmask(SIG_UNBLOCK, &mask, core::ptr::null_mut());
            return TestOutcome::Fail("(h) epoll_ctl(ADD, signalfd) failed");
        }
        let pid = getpid() as i32;
        let tid = gettid() as i32;
        let _ = tgkill(pid, tid, SIGUSR1);

        let mut out_ev = [EpollEvent::default(); 2];
        let ready = epoll_pwait(epfd, &mut out_ev, 50);
        if ready < 1 || (out_ev[0].events & EPOLLIN) == 0 {
            let _ = close(epfd);
            let _ = close(sfd);
            let _ = rt_sigprocmask(SIG_UNBLOCK, &mask, core::ptr::null_mut());
            return TestOutcome::Fail("(h) epoll did not report EPOLLIN on signalfd4");
        }
        let mut ssi = SignalfdSiginfo::default();
        let ssi_slice = unsafe {
            core::slice::from_raw_parts_mut(
                &mut ssi as *mut SignalfdSiginfo as *mut u8,
                size_of::<SignalfdSiginfo>(),
            )
        };
        let n = read(sfd, ssi_slice);
        let _ = close(epfd);
        let _ = close(sfd);
        let _ = rt_sigprocmask(SIG_UNBLOCK, &mask, core::ptr::null_mut());
        if n != 128 || ssi.ssi_signo != SIGUSR1 {
            return TestOutcome::Fail("(h) signalfd4 read did not return 128B SIGUSR1 siginfo");
        }
    }

    // --- (i) inotify_init1 / add_watch / rm_watch in epoll detecting create in /tmp ---
    {
        let ifd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC) as i32;
        if ifd < 0 {
            return TestOutcome::Fail("(i) inotify_init1 failed");
        }
        let wd = inotify_add_watch(ifd, b"/tmp\0", IN_CREATE | IN_DELETE) as i32;
        if wd < 0 {
            let _ = close(ifd);
            return TestOutcome::Fail("(i) inotify_add_watch(/tmp) failed");
        }
        let epfd = epoll_create1(O_CLOEXEC) as i32;
        let ev = EpollEvent {
            events: EPOLLIN,
            #[cfg(not(target_arch = "x86_64"))]
            _pad: 0,
            data: 0x1107,
        };
        let _ = epoll_ctl(epfd, EPOLL_CTL_ADD, ifd, &ev);

        let tf = openat(AT_FDCWD, b"/tmp/r20_ino_test\0", O_CREAT | O_RDWR | O_TRUNC, 0o644) as i32;
        if tf >= 0 {
            let _ = close(tf);
        }
        let _ = unlinkat(AT_FDCWD, b"/tmp/r20_ino_test\0", 0);

        let mut out_ev = [EpollEvent::default(); 2];
        let ready = epoll_pwait(epfd, &mut out_ev, 50);
        let mut buf = [0u8; 512];
        let n = if ready >= 1 { read(ifd, &mut buf) } else { 0 };
        let rm_rc = inotify_rm_watch(ifd, wd);
        let _ = close(epfd);
        let _ = close(ifd);

        if ready < 1 || n < size_of::<InotifyEventHdr>() as isize || rm_rc != 0 {
            return TestOutcome::Fail("(i) inotify epoll/read/rm_watch failed");
        }
        let mut found_create = false;
        let mut off = 0usize;
        let total = n as usize;
        while off + size_of::<InotifyEventHdr>() <= total {
            let hdr = unsafe { core::ptr::read_unaligned(buf.as_ptr().add(off) as *const InotifyEventHdr) };
            let name_start = off + size_of::<InotifyEventHdr>();
            let name_end = (name_start + hdr.len as usize).min(total);
            if hdr.wd == wd && (hdr.mask & IN_CREATE) != 0 && cstr_eq(&buf[name_start..name_end], b"r20_ino_test") {
                found_create = true;
                break;
            }
            off = name_end;
        }
        if !found_create {
            return TestOutcome::Fail("(i) inotify missed IN_CREATE for r20_ino_test");
        }
    }

    // --- (j) flock(LOCK_EX|LOCK_NB) mutual exclusion + PR_SET_PDEATHSIG / PR_GET_PDEATHSIG ---
    {
        let f1 = openat(AT_FDCWD, b"/tmp/r20_flock.lock\0", O_CREAT | O_RDWR | O_TRUNC, 0o644) as i32;
        let f2 = openat(AT_FDCWD, b"/tmp/r20_flock.lock\0", O_RDWR, 0) as i32;
        if f1 < 0 || f2 < 0 {
            if f1 >= 0 { let _ = close(f1); }
            if f2 >= 0 { let _ = close(f2); }
            return TestOutcome::Fail("(j) open /tmp/r20_flock.lock failed");
        }
        let rc1 = flock(f1, LOCK_EX | LOCK_NB);
        let rc2 = flock(f2, LOCK_EX | LOCK_NB);
        let rc_un = flock(f1, LOCK_UN);
        let rc3 = flock(f2, LOCK_EX | LOCK_NB);
        let _ = close(f1);
        let _ = close(f2);
        let _ = unlinkat(AT_FDCWD, b"/tmp/r20_flock.lock\0", 0);
        if rc1 != 0 || rc2 >= 0 || rc_un != 0 || rc3 != 0 {
            return TestOutcome::Fail("(j) flock(LOCK_EX|LOCK_NB) mutual exclusion failed");
        }

        if prctl(PR_SET_PDEATHSIG, SIGTERM as usize, 0, 0, 0) != 0 {
            return TestOutcome::Fail("(j) prctl(PR_SET_PDEATHSIG) failed");
        }
        let mut got_sig: i32 = 0;
        if prctl(PR_GET_PDEATHSIG, &mut got_sig as *mut i32 as usize, 0, 0, 0) != 0
            || got_sig != SIGTERM as i32
        {
            let _ = prctl(PR_SET_PDEATHSIG, 0, 0, 0, 0);
            return TestOutcome::Fail("(j) prctl(PR_GET_PDEATHSIG) mismatch");
        }
        let _ = prctl(PR_SET_PDEATHSIG, 0, 0, 0, 0);
    }

    // --- (k) AF_UNIX SO_PEERCRED + SCM_RIGHTS MSG_CMSG_CLOEXEC + /dev/shm ftruncate+mmap ---
    {
        let mut sv = [-1i32; 2];
        if socketpair(AF_UNIX, SOCK_STREAM, 0, &mut sv) != 0 {
            return TestOutcome::Fail("(k) AF_UNIX socketpair failed");
        }
        let mut cred = UCred::default();
        let mut cred_len = size_of::<UCred>() as u32;
        if getsockopt(
            sv[0],
            SOL_SOCKET,
            SO_PEERCRED,
            &mut cred as *mut UCred as *mut u8,
            &mut cred_len,
        ) != 0
            || cred_len as usize != size_of::<UCred>()
            || cred.pid != getpid() as i32
        {
            let _ = close(sv[0]);
            let _ = close(sv[1]);
            return TestOutcome::Fail("(k) getsockopt(SO_PEERCRED) failed or pid mismatch");
        }

        let mfd = memfd_create(b"wl-cmsg\0", 0) as i32;
        if mfd < 0 {
            let _ = close(sv[0]);
            let _ = close(sv[1]);
            return TestOutcome::Fail("(k) memfd_create failed");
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
        let body = b"C";
        let tx_iov = IoVec { iov_base: body.as_ptr() as u64, iov_len: 1 };
        let tx_msg = MsgHdr {
            msg_iov: &tx_iov as *const _ as u64,
            msg_iovlen: 1,
            msg_control: ctrl_tx.as_ptr() as u64,
            msg_controllen: size_of_cmsg_aligned(4) as u64,
            ..Default::default()
        };
        let mut rx_body = [0u8; 4];
        let mut rx_iov = IoVec { iov_base: rx_body.as_mut_ptr() as u64, iov_len: 1 };
        let mut ctrl_rx = [0u8; 32];
        let mut rx_msg = MsgHdr {
            msg_iov: &mut rx_iov as *mut _ as u64,
            msg_iovlen: 1,
            msg_control: ctrl_rx.as_mut_ptr() as u64,
            msg_controllen: ctrl_rx.len() as u64,
            ..Default::default()
        };
        let s_rc = sendmsg(sv[0], &tx_msg, 0);
        let r_rc = recvmsg(sv[1], &mut rx_msg, MSG_CMSG_CLOEXEC);
        let mut cloexec_ok = false;
        if s_rc == 1 && r_rc == 1 && rx_msg.msg_controllen >= cmsg_len as u64 {
            let rx_fd = unsafe {
                core::ptr::read_unaligned(ctrl_rx.as_ptr().add(size_of::<CmsgHdr>()) as *const i32)
            };
            if rx_fd >= 0 {
                let fd_flags = fcntl(rx_fd, F_GETFD, 0);
                cloexec_ok = (fd_flags & FD_CLOEXEC) != 0;
                let _ = close(rx_fd);
            }
        }
        let _ = close(mfd);
        let _ = close(sv[0]);
        let _ = close(sv[1]);
        if !cloexec_ok {
            return TestOutcome::Fail("(k) MSG_CMSG_CLOEXEC did not set FD_CLOEXEC on received FD");
        }

        let sfd = openat(AT_FDCWD, b"/dev/shm/r20_wl_shm_test\0", O_CREAT | O_RDWR | O_TRUNC, 0o600) as i32;
        if sfd < 0 {
            return TestOutcome::Fail("(k) open /dev/shm/r20_wl_shm_test failed");
        }
        if ftruncate(sfd, 4096) != 0 {
            let _ = close(sfd);
            let _ = unlinkat(AT_FDCWD, b"/dev/shm/r20_wl_shm_test\0", 0);
            return TestOutcome::Fail("(k) ftruncate on /dev/shm failed");
        }
        let ptr = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
        if ptr < 0 {
            let _ = close(sfd);
            let _ = unlinkat(AT_FDCWD, b"/dev/shm/r20_wl_shm_test\0", 0);
            return TestOutcome::Fail("(k) mmap(MAP_SHARED) on /dev/shm failed");
        }
        let magic: u64 = 0x5232_3057_4C53_484D;
        unsafe {
            core::ptr::write_volatile(ptr as *mut u64, magic);
        }
        let _ = lseek(sfd, 0, 0);
        let mut rb = [0u8; 8];
        let rn = read(sfd, &mut rb);
        let _ = munmap(ptr as usize, 4096);
        let _ = close(sfd);
        let _ = unlinkat(AT_FDCWD, b"/dev/shm/r20_wl_shm_test\0", 0);
        if rn != 8 || u64::from_ne_bytes(rb) != magic {
            return TestOutcome::Fail("(k) /dev/shm MAP_SHARED write/readback mismatch");
        }
    }

    // On host Linux without R20 virtual DRM/VT/sysfs/netlink privileges, stop here with Pass.
    if !on_r20 {
        return TestOutcome::Pass;
    }

    // --- (a) devfs st_rdev checks: card0=226:0, renderD128=226:128, event0=13:64 ---
    if stat_rdev(b"/dev/dri/card0\0") != Some((226, 0)) {
        return TestOutcome::Fail("(a) /dev/dri/card0 st_rdev != 226:0");
    }
    if stat_rdev(b"/dev/dri/renderD128\0") != Some((226, 128)) {
        return TestOutcome::Fail("(a) /dev/dri/renderD128 st_rdev != 226:128");
    }
    if stat_rdev(b"/dev/input/event0\0") != Some((13, 64)) {
        return TestOutcome::Fail("(a) /dev/input/event0 st_rdev != 13:64");
    }

    // --- (b) sysfs readlink byte-equality + device/drm + Virtual-1 + PCI config ---
    {
        let mut l1 = [0u8; 128];
        let mut l2 = [0u8; 128];
        let n1 = readlinkat(AT_FDCWD, b"/sys/dev/char/226:0\0", &mut l1);
        let n2 = readlinkat(AT_FDCWD, b"/sys/class/drm/card0\0", &mut l2);
        if n1 <= 0 || n1 != n2 || l1[..n1 as usize] != l2[..n2 as usize] {
            return TestOutcome::Fail("(b) readlink(/sys/dev/char/226:0) != readlink(/sys/class/drm/card0)");
        }
        let sys_paths: [&[u8]; 7] = [
            b"/sys/dev/char/226:0/device/drm/card0/dev\0",
            b"/sys/class/drm/card0/card0-Virtual-1/enabled\0",
            b"/sys/class/drm/card0/card0-Virtual-1/status\0",
            b"/sys/class/drm/card0/card0-Virtual-1/modes\0",
            b"/sys/class/drm/card0/device/vendor\0",
            b"/sys/class/drm/card0/device/device\0",
            b"/sys/class/drm/card0/device/config\0",
        ];
        for (idx, p) in sys_paths.iter().enumerate() {
            let f = openat(AT_FDCWD, p, O_RDONLY, 0) as i32;
            if f < 0 {
                return TestOutcome::Fail("(b) required DRM sysfs attribute missing");
            }
            let mut b = [0u8; 256];
            let nr = read(f, &mut b);
            let _ = close(f);
            if nr <= 0 || (idx == 6 && nr < 64) {
                return TestOutcome::Fail("(b) required DRM sysfs attribute empty/short");
            }
        }
    }

    // --- (c) & (d) DRM/KMS 32B GETPLANE, distinct IDs 1/2/3/4, EDID/type props, ATOMIC, flip FIFO ---
    {
        let dri = openat(AT_FDCWD, b"/dev/dri/card0\0", O_RDWR, 0) as i32;
        if dri < 0 {
            return TestOutcome::Fail("(c) open /dev/dri/card0 failed");
        }
        let drm_get_magic = ioc(2, b'd', 0x02, size_of::<DrmAuth>());
        let drm_set_client_cap = ioc(1, b'd', 0x0d, size_of::<DrmSetClientCap>());
        let drm_auth_magic = ioc(1, b'd', 0x11, size_of::<DrmAuth>());
        let drm_set_master = ioc(0, b'd', 0x1e, 0);
        let drm_get_res = ioc(3, b'd', 0xA0, size_of::<DrmModeCardRes>());
        let drm_set_crtc = ioc(3, b'd', 0xA2, size_of::<DrmModeCrtc>());
        let drm_get_prop = ioc(3, b'd', 0xAA, size_of::<DrmModeGetProperty>());
        let drm_get_blob = ioc(3, b'd', 0xAC, size_of::<DrmModeGetBlob>());
        let drm_rmfb = ioc(3, b'd', 0xAF, 4);
        let drm_page_flip = ioc(3, b'd', 0xB0, size_of::<DrmModeCrtcPageFlip>());
        let drm_create_dumb = ioc(3, b'd', 0xB2, size_of::<DrmModeCreateDumb>());
        let drm_destroy_dumb = ioc(3, b'd', 0xB4, size_of::<DrmModeDestroyDumb>());
        let drm_get_plane_res = ioc(3, b'd', 0xB5, size_of::<DrmModeGetPlaneRes>());
        let drm_get_plane = ioc(3, b'd', 0xB6, size_of::<DrmModeGetPlane>());
        let drm_addfb2 = ioc(3, b'd', 0xB8, size_of::<DrmModeFbCmd2>());
        let drm_obj_get_props = ioc(3, b'd', 0xB9, size_of::<DrmModeObjGetProperties>());
        let drm_cursor2 = ioc(3, b'd', 0xBB, size_of::<DrmModeCursor2>());
        let drm_atomic = ioc(3, b'd', 0xBC, size_of::<DrmModeAtomic>());

        // SET_CLIENT_CAP(UNIVERSAL_PLANES=2, ATOMIC=3) + GET_MAGIC/AUTH_MAGIC + CURSOR2
        let cap_up = DrmSetClientCap { capability: 2, value: 1 };
        let cap_at = DrmSetClientCap { capability: 3, value: 1 };
        if ioctl(dri, drm_set_client_cap, &cap_up as *const _ as usize) != 0
            || ioctl(dri, drm_set_client_cap, &cap_at as *const _ as usize) != 0
        {
            let _ = close(dri);
            return TestOutcome::Fail("(c) DRM_IOCTL_SET_CLIENT_CAP(UNIVERSAL_PLANES/ATOMIC) failed");
        }
        let mut magic = DrmAuth::default();
        if ioctl(dri, drm_get_magic, &mut magic as *mut _ as usize) != 0
            || ioctl(dri, drm_auth_magic, &magic as *const _ as usize) != 0
        {
            let _ = close(dri);
            return TestOutcome::Fail("(c) DRM GET_MAGIC/AUTH_MAGIC failed");
        }
        let cur2 = DrmModeCursor2 { flags: 0x01, crtc_id: 3, width: 64, height: 64, ..Default::default() };
        if ioctl(dri, drm_cursor2, &cur2 as *const _ as usize) != 0 {
            let _ = close(dri);
            return TestOutcome::Fail("(c) DRM_IOCTL_MODE_CURSOR2 failed");
        }

        // Distinct IDs: connector=1, encoder=2, crtc=3, plane=4
        let mut conn_ids = [0u32; 4];
        let mut enc_ids = [0u32; 4];
        let mut crtc_ids = [0u32; 4];
        let mut res = DrmModeCardRes {
            connector_id_ptr: conn_ids.as_mut_ptr() as u64,
            encoder_id_ptr: enc_ids.as_mut_ptr() as u64,
            crtc_id_ptr: crtc_ids.as_mut_ptr() as u64,
            count_connectors: 4,
            count_encoders: 4,
            count_crtcs: 4,
            ..Default::default()
        };
        if ioctl(dri, drm_get_res, &mut res as *mut _ as usize) != 0
            || res.count_connectors < 1
            || res.count_encoders < 1
            || res.count_crtcs < 1
            || conn_ids[0] != 1
            || enc_ids[0] != 2
            || crtc_ids[0] != 3
        {
            let _ = close(dri);
            return TestOutcome::Fail("(c) DRM_IOCTL_MODE_GETRESOURCES IDs != 1/2/3");
        }

        let mut plane_ids = [0u32; 4];
        let mut pres = DrmModeGetPlaneRes {
            plane_id_ptr: plane_ids.as_mut_ptr() as u64,
            count_planes: 4,
            _pad: 0,
        };
        if ioctl(dri, drm_get_plane_res, &mut pres as *mut _ as usize) != 0
            || pres.count_planes < 1
            || plane_ids[0] != 4
        {
            let _ = close(dri);
            return TestOutcome::Fail("(c) DRM_IOCTL_MODE_GETPLANERESOURCES plane_id != 4");
        }

        let mut fmts = [0u32; 8];
        let mut gp = DrmModeGetPlane {
            plane_id: 4,
            count_format_types: 8,
            format_type_ptr: fmts.as_mut_ptr() as u64,
            ..Default::default()
        };
        if ioctl(dri, drm_get_plane, &mut gp as *mut _ as usize) != 0
            || gp.plane_id != 4
            || gp.count_format_types < 2
        {
            let _ = close(dri);
            return TestOutcome::Fail("(c) 32B DRM_IOCTL_MODE_GETPLANE failed");
        }

        // Connector 1 EDID blob property check (header + checksum == 0)
        let mut c_props = [0u32; 16];
        let mut c_vals = [0u64; 16];
        let mut ogp_c = DrmModeObjGetProperties {
            props_ptr: c_props.as_mut_ptr() as u64,
            prop_values_ptr: c_vals.as_mut_ptr() as u64,
            count_props: 16,
            obj_id: 1,
            obj_type: 0xc0c0_c0c0,
            _pad: 0,
        };
        let mut edid_ok = false;
        if ioctl(dri, drm_obj_get_props, &mut ogp_c as *mut _ as usize) == 0 {
            let n = (ogp_c.count_props as usize).min(16);
            for i in 0..n {
                let mut prop = DrmModeGetProperty { prop_id: c_props[i], ..Default::default() };
                if ioctl(dri, drm_get_prop, &mut prop as *mut _ as usize) == 0
                    && cstr_eq(&prop.name, b"EDID")
                {
                    let mut edid = [0u8; 128];
                    let mut blob = DrmModeGetBlob {
                        blob_id: c_vals[i] as u32,
                        length: 128,
                        data: edid.as_mut_ptr() as u64,
                    };
                    if ioctl(dri, drm_get_blob, &mut blob as *mut _ as usize) == 0
                        && blob.length >= 128
                        && edid[..8] == [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]
                        && edid.iter().fold(0u8, |a, &b| a.wrapping_add(b)) == 0
                    {
                        edid_ok = true;
                    }
                }
            }
        }
        if !edid_ok {
            let _ = close(dri);
            return TestOutcome::Fail("(c) Connector 1 EDID blob missing or bad header/checksum");
        }

        // Plane 4 `type == PRIMARY (1)` & `FB_ID` property via DRM_MODE_OBJECT_ANY (0)
        let mut p_props = [0u32; 16];
        let mut p_vals = [0u64; 16];
        let mut ogp_p = DrmModeObjGetProperties {
            props_ptr: p_props.as_mut_ptr() as u64,
            prop_values_ptr: p_vals.as_mut_ptr() as u64,
            count_props: 16,
            obj_id: 4,
            obj_type: 0, // DRM_MODE_OBJECT_ANY
            _pad: 0,
        };
        let mut plane_primary_ok = false;
        let mut fb_prop_id = 0u32;
        if ioctl(dri, drm_obj_get_props, &mut ogp_p as *mut _ as usize) == 0 {
            let n = (ogp_p.count_props as usize).min(16);
            for i in 0..n {
                let mut prop = DrmModeGetProperty { prop_id: p_props[i], ..Default::default() };
                if ioctl(dri, drm_get_prop, &mut prop as *mut _ as usize) == 0 {
                    if cstr_eq(&prop.name, b"type") && p_vals[i] == 1 {
                        plane_primary_ok = true;
                    } else if cstr_eq(&prop.name, b"FB_ID") {
                        fb_prop_id = p_props[i];
                    }
                }
            }
        }
        if !plane_primary_ok || fb_prop_id == 0 {
            let _ = close(dri);
            return TestOutcome::Fail("(c) Plane 4 type!=PRIMARY or missing FB_ID prop");
        }

        // Create dumb buffer + ADDFB2 + SETCRTC + ATOMIC(TEST_ONLY) + Page-Flip FIFO EBUSY->read->next
        let mut dumb = DrmModeCreateDumb { width: 64, height: 64, bpp: 32, ..Default::default() };
        if ioctl(dri, drm_create_dumb, &mut dumb as *mut _ as usize) != 0 {
            let _ = close(dri);
            return TestOutcome::Fail("(d) CREATE_DUMB failed");
        }
        let mut fb2 = DrmModeFbCmd2 {
            width: 64,
            height: 64,
            pixel_format: 0x3432_5258, // XR24
            handles: [dumb.handle, 0, 0, 0],
            pitches: [dumb.pitch, 0, 0, 0],
            ..Default::default()
        };
        if ioctl(dri, drm_addfb2, &mut fb2 as *mut _ as usize) != 0 || fb2.fb_id == 0 {
            let mut d = DrmModeDestroyDumb { handle: dumb.handle };
            let _ = ioctl(dri, drm_destroy_dumb, &mut d as *mut _ as usize);
            let _ = close(dri);
            return TestOutcome::Fail("(d) ADDFB2 failed");
        }
        let conn1: u32 = 1;
        let mut sc = DrmModeCrtc {
            set_connectors_ptr: &conn1 as *const u32 as u64,
            count_connectors: 1,
            crtc_id: 3,
            fb_id: fb2.fb_id,
            mode_valid: 1,
            ..Default::default()
        };
        if ioctl(dri, drm_set_crtc, &mut sc as *mut _ as usize) != 0 {
            let _ = close(dri);
            return TestOutcome::Fail("(d) SETCRTC failed");
        }

        // ATOMIC test-only commit on Plane 4 FB_ID
        let a_objs = [4u32];
        let a_cnts = [1u32];
        let a_props = [fb_prop_id];
        let a_vals = [fb2.fb_id as u64];
        let atomic = DrmModeAtomic {
            flags: 0x100, // DRM_MODE_ATOMIC_TEST_ONLY
            count_objs: 1,
            objs_ptr: a_objs.as_ptr() as u64,
            count_props_ptr: a_cnts.as_ptr() as u64,
            props_ptr: a_props.as_ptr() as u64,
            prop_values_ptr: a_vals.as_ptr() as u64,
            reserved: 0,
            user_data: 0,
        };
        if ioctl(dri, drm_atomic, &atomic as *const _ as usize) != 0 {
            let _ = close(dri);
            return TestOutcome::Fail("(c) DRM_IOCTL_MODE_ATOMIC(TEST_ONLY) failed");
        }

        // Page-Flip FIFO: 1st succeeds -> 2nd immediate returns EBUSY (-16) -> poll+read 32B -> next flip seq++
        let flip1 = DrmModeCrtcPageFlip {
            crtc_id: 3,
            fb_id: fb2.fb_id,
            flags: 1, // DRM_MODE_PAGE_FLIP_EVENT
            reserved: 0,
            user_data: 0xCAFE_BABE_0001,
        };
        let r1 = ioctl(dri, drm_page_flip, &flip1 as *const _ as usize);
        let r_busy = ioctl(dri, drm_page_flip, &flip1 as *const _ as usize);
        let mut pfd = PollFd { fd: dri, events: EPOLLIN as i16, revents: 0 };
        let pr = poll_one(&mut pfd, 100);
        let mut ev1 = DrmEventVblank::default();
        let ev1_bytes = unsafe {
            core::slice::from_raw_parts_mut(&mut ev1 as *mut _ as *mut u8, size_of::<DrmEventVblank>())
        };
        let rd1 = read(dri, ev1_bytes);

        let flip2 = DrmModeCrtcPageFlip {
            crtc_id: 3,
            fb_id: fb2.fb_id,
            flags: 1,
            reserved: 0,
            user_data: 0xCAFE_BABE_0002,
        };
        let r2 = ioctl(dri, drm_page_flip, &flip2 as *const _ as usize);
        let mut ev2 = DrmEventVblank::default();
        let ev2_bytes = unsafe {
            core::slice::from_raw_parts_mut(&mut ev2 as *mut _ as *mut u8, size_of::<DrmEventVblank>())
        };
        let rd2 = read(dri, ev2_bytes);

        let mut rm_id = fb2.fb_id;
        let _ = ioctl(dri, drm_rmfb, &mut rm_id as *mut u32 as usize);
        let mut d = DrmModeDestroyDumb { handle: dumb.handle };
        let _ = ioctl(dri, drm_destroy_dumb, &mut d as *mut _ as usize);
        let _ = close(dri);

        if r1 != 0 || r_busy != -16 || pr <= 0 || (pfd.revents & EPOLLIN as i16) == 0
            || rd1 != 32 || ev1.ev_type != 2 || ev1.user_data != 0xCAFE_BABE_0001
            || r2 != 0 || rd2 != 32 || ev2.user_data != 0xCAFE_BABE_0002 || ev2.sequence <= ev1.sequence
        {
            return TestOutcome::Fail("(d) DRM page-flip FIFO / EBUSY / 32B vblank event failed");
        }

        // Render node check (/dev/dri/renderD128 rejects privileged SET_MASTER with EACCES)
        let rfd = openat(AT_FDCWD, b"/dev/dri/renderD128\0", O_RDWR, 0) as i32;
        if rfd < 0 {
            return TestOutcome::Fail("(c) open /dev/dri/renderD128 failed");
        }
        let m_rc = ioctl(rfd, drm_set_master, 0);
        let _ = close(rfd);
        if m_rc >= 0 {
            return TestOutcome::Fail("(c) /dev/dri/renderD128 allowed privileged SET_MASTER");
        }
    }

    // --- (e) AF_NETLINK NETLINK_KOBJECT_UEVENT coldplug replay + sysfs live uevent ---
    {
        let nl = socket(AF_NETLINK, SOCK_RAW | SOCK_NONBLOCK, NETLINK_KOBJECT_UEVENT) as i32;
        if nl < 0 {
            return TestOutcome::Fail("(e) socket(AF_NETLINK, NETLINK_KOBJECT_UEVENT) failed");
        }
        let sa = SockAddrNl {
            nl_family: AF_NETLINK as u16,
            nl_pad: 0,
            nl_pid: getpid() as u32,
            nl_groups: 1,
        };
        if bind(nl, &sa as *const _ as *const u8, size_of::<SockAddrNl>()) != 0 {
            let _ = close(nl);
            return TestOutcome::Fail("(e) netlink bind(groups=1) failed");
        }
        let mut buf = [0u8; 1024];
        let mut replay_cnt = 0u32;
        let mut last_seq = 0u64;
        let mut saw_drm = false;
        let mut saw_input = false;
        for _ in 0..32 {
            let n = recvfrom(nl, &mut buf, 0, core::ptr::null_mut(), core::ptr::null_mut());
            if n <= 0 {
                break;
            }
            let pkt = &buf[..n as usize];
            if !uevent_has_tok(pkt, b"ACTION=add") {
                let _ = close(nl);
                return TestOutcome::Fail("(e) replayed uevent missing ACTION=add");
            }
            let Some(seq) = parse_uevent_seqnum(pkt) else {
                let _ = close(nl);
                return TestOutcome::Fail("(e) replayed uevent missing SEQNUM=");
            };
            if seq <= last_seq {
                let _ = close(nl);
                return TestOutcome::Fail("(e) replayed uevent SEQNUM not strictly monotonic");
            }
            last_seq = seq;
            if uevent_has_tok(pkt, b"SUBSYSTEM=drm") {
                saw_drm = true;
            }
            if uevent_has_tok(pkt, b"SUBSYSTEM=input") {
                saw_input = true;
            }
            replay_cnt += 1;
        }
        if replay_cnt < 2 || !saw_drm || !saw_input {
            let _ = close(nl);
            return TestOutcome::Fail("(e) netlink coldplug replay missing DRM or input uevents");
        }

        // Write "add" to /sys/class/drm/card0/uevent -> triggers live uevent with SEQNUM > last_seq
        let uf = openat(AT_FDCWD, b"/sys/class/drm/card0/uevent\0", O_WRONLY, 0) as i32;
        if uf < 0 {
            let _ = close(nl);
            return TestOutcome::Fail("(e) open /sys/class/drm/card0/uevent O_WRONLY failed");
        }
        let wn = write(uf, b"add\n");
        let _ = close(uf);
        let mut pfd = PollFd { fd: nl, events: EPOLLIN as i16, revents: 0 };
        let pr = poll_one(&mut pfd, 100);
        let ln = if pr > 0 {
            recvfrom(nl, &mut buf, 0, core::ptr::null_mut(), core::ptr::null_mut())
        } else {
            0
        };
        let _ = close(nl);
        let live_seq = if ln > 0 { parse_uevent_seqnum(&buf[..ln as usize]) } else { None };
        if wn <= 0 || ln <= 0 || live_seq.map_or(true, |s| s <= last_seq) {
            return TestOutcome::Fail("(e) sysfs uevent write did not trigger live netlink uevent");
        }
    }

    // --- (f) /dev/tty1 VT_GETSTATE / KDGETMODE / KDSETMODE(GRAPHICS->TEXT) / KDGKBMODE ---
    {
        let tty = openat(AT_FDCWD, b"/dev/tty1\0", O_RDWR, 0) as i32;
        if tty < 0 {
            return TestOutcome::Fail("(f) open /dev/tty1 failed");
        }
        let mut vts = VtStat::default();
        let mut kd_mode: u32 = 99;
        let mut kb_mode: u32 = 99;
        let rc_st = ioctl(tty, 0x5603, &mut vts as *mut _ as usize); // VT_GETSTATE
        let rc_g1 = ioctl(tty, 0x4B3B, &mut kd_mode as *mut u32 as usize); // KDGETMODE
        let rc_sg = ioctl(tty, 0x4B3A, 1); // KDSETMODE(KD_GRAPHICS)
        let mut kd_gfx: u32 = 99;
        let rc_g2 = ioctl(tty, 0x4B3B, &mut kd_gfx as *mut u32 as usize);
        let rc_stxt = ioctl(tty, 0x4B3A, 0); // KDSETMODE(KD_TEXT)
        let rc_kb = ioctl(tty, 0x4B44, &mut kb_mode as *mut u32 as usize); // KDGKBMODE
        let _ = close(tty);
        if rc_st != 0 || rc_g1 != 0 || rc_sg != 0 || rc_g2 != 0 || kd_gfx != 1 || rc_stxt != 0 || rc_kb != 0 {
            return TestOutcome::Fail("(f) /dev/tty1 VT/KD ioctls failed");
        }
    }

    // --- (g) /dev/input getdents64 + /dev/input/event0 EVIOCGPHYS/GPROP/SCLOCKID/GBIT ---
    {
        let dir = openat(AT_FDCWD, b"/dev/input\0", O_RDONLY, 0) as i32;
        if dir < 0 {
            return TestOutcome::Fail("(g) open /dev/input dir failed");
        }
        let mut dbuf = [0u8; 512];
        let dn = getdents64(dir, &mut dbuf);
        let _ = close(dir);
        let mut saw_ev0 = false;
        if dn > 0 {
            let mut pos = 0usize;
            while pos + 19 <= dn as usize {
                let reclen = u16::from_le_bytes([dbuf[pos + 16], dbuf[pos + 17]]) as usize;
                if reclen == 0 || pos + reclen > dn as usize {
                    break;
                }
                if cstr_eq(&dbuf[pos + 19..pos + reclen], b"event0") {
                    saw_ev0 = true;
                    break;
                }
                pos += reclen;
            }
        }
        if !saw_ev0 {
            return TestOutcome::Fail("(g) /dev/input getdents64 missing event0");
        }

        let ev = openat(AT_FDCWD, b"/dev/input/event0\0", O_RDONLY | O_NONBLOCK, 0) as i32;
        if ev < 0 {
            return TestOutcome::Fail("(g) open /dev/input/event0 failed");
        }
        let mut phys = [0u8; 64];
        let mut prop = [0u8; 8];
        let mut ev_bits = [0u8; 8];
        let mut key_bits = [0u8; 96];
        let clkid: u32 = CLOCK_MONOTONIC as u32;
        let rc_phys = ioctl(ev, ioc(2, b'E', 0x07, 64), phys.as_mut_ptr() as usize);
        let rc_prop = ioctl(ev, ioc(2, b'E', 0x09, 8), prop.as_mut_ptr() as usize);
        let rc_clk = ioctl(ev, ioc(1, b'E', 0xA0, 4), &clkid as *const u32 as usize);
        let rc_eb = ioctl(ev, ioc(2, b'E', 0x20, 8), ev_bits.as_mut_ptr() as usize);
        let rc_kb = ioctl(ev, ioc(2, b'E', 0x21, 96), key_bits.as_mut_ptr() as usize);
        let _ = close(ev);
        if rc_phys < 0 || rc_prop < 0 || rc_clk != 0 || rc_eb < 0 || rc_kb < 0 || ev_bits[0] == 0 {
            return TestOutcome::Fail("(g) /dev/input/event0 evdev ioctls failed");
        }
    }

    TestOutcome::Pass
}

// =============================================================================
// 16. Stage 2 + Stage 3 Desktop & Networking ABI Parity
//     (`capget`, `F_GETLK`/`F_SETLK`, `SCM_CREDENTIALS`, `NETLINK_ROUTE`,
//      `SIOCGIF*`, `DMA_BUF_IOCTL_SYNC`, `EVIOCGREP`, POSIX PTY `/dev/ptmx`)
// =============================================================================

fn test_desktop_net_abi_parity() -> TestOutcome {
    // (1) `capget` with `_LINUX_CAPABILITY_VERSION_3`
    {
        let mut hdr = CapUserHeader {
            version: LINUX_CAPABILITY_VERSION_3,
            pid: 0,
        };
        let mut data = [CapUserData::default(); 2];
        if capget(&mut hdr, data.as_mut_ptr()) != 0 {
            return TestOutcome::Fail("(1) capget(VERSION_3) failed");
        }
        if geteuid() == 0 && data[0].effective == 0 {
            return TestOutcome::Fail("(1) capget(uid=0) returned zero effective caps");
        }
    }

    // (2) `fcntl(F_GETLK)` writes `F_UNLCK` when unlocked + `F_SETLK` lock/unlock
    {
        let fd = memfd_create(b"r20_lock\0", MFD_CLOEXEC) as i32;
        if fd < 0 {
            return TestOutcome::Fail("(2) memfd_create failed");
        }
        let mut fl = LinuxFlock {
            l_type: F_WRLCK,
            l_whence: SEEK_SET as i16,
            _pad0: 0,
            l_start: 0,
            l_len: 64,
            l_pid: 0,
            _pad1: 0,
        };
        let rc_g = fcntl(fd, F_GETLK, &mut fl as *mut LinuxFlock as usize);
        if rc_g != 0 || fl.l_type != F_UNLCK {
            let _ = close(fd);
            return TestOutcome::Fail("(2) fcntl(F_GETLK) did not report F_UNLCK");
        }
        fl.l_type = F_WRLCK;
        let rc_s = fcntl(fd, F_SETLK, &mut fl as *mut LinuxFlock as usize);
        fl.l_type = F_UNLCK;
        let rc_u = fcntl(fd, F_SETLK, &mut fl as *mut LinuxFlock as usize);
        let _ = close(fd);
        if rc_s != 0 || rc_u != 0 {
            return TestOutcome::Fail("(2) fcntl(F_SETLK) lock/unlock failed");
        }
    }

    // (3) `AF_UNIX` `SO_PASSCRED` + `SCM_CREDENTIALS`
    {
        let mut sv = [-1i32; 2];
        if socketpair(AF_UNIX, SOCK_DGRAM, 0, &mut sv) != 0 {
            return TestOutcome::Fail("(3) socketpair(AF_UNIX, SOCK_DGRAM) failed");
        }
        let on: i32 = 1;
        let rc_opt = setsockopt(sv[1], SOL_SOCKET, SO_PASSCRED, &on as *const i32 as *const u8, 4);
        let payload = b"cred";
        let tx_iov = IoVec {
            iov_base: payload.as_ptr() as u64,
            iov_len: payload.len() as u64,
        };
        let mut tx_ctrl = [0u8; 32];
        let hdr_sz = size_of::<CmsgHdr>();
        let cmsg_hdr = CmsgHdr {
            cmsg_len: (hdr_sz + size_of::<UCred>()) as u64,
            cmsg_level: SOL_SOCKET,
            cmsg_type: SCM_CREDENTIALS,
        };
        let my_cred = UCred {
            pid: getpid() as i32,
            uid: geteuid() as u32,
            gid: 0,
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                &cmsg_hdr as *const CmsgHdr as *const u8,
                tx_ctrl.as_mut_ptr(),
                hdr_sz,
            );
            core::ptr::copy_nonoverlapping(
                &my_cred as *const UCred as *const u8,
                tx_ctrl.as_mut_ptr().add(hdr_sz),
                size_of::<UCred>(),
            );
        }
        let smsg = MsgHdr {
            msg_name: 0,
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &tx_iov as *const IoVec as u64,
            msg_iovlen: 1,
            msg_control: tx_ctrl.as_ptr() as u64,
            msg_controllen: 32,
            msg_flags: 0,
            _pad1: 0,
        };
        // Note: on host Linux non-root gid may != 0; if sendmsg returns EPERM, retry without explicit cmsg (SO_PASSCRED auto-fills!).
        let mut s_rc = sendmsg(sv[0], &smsg, 0);
        if s_rc < 0 {
            let smsg_auto = MsgHdr {
                msg_control: 0,
                msg_controllen: 0,
                ..smsg
            };
            s_rc = sendmsg(sv[0], &smsg_auto, 0);
        }
        let mut rx_buf = [0u8; 16];
        let mut rx_iov = IoVec {
            iov_base: rx_buf.as_mut_ptr() as u64,
            iov_len: rx_buf.len() as u64,
        };
        let mut rx_ctrl = [0u8; 64];
        let mut rmsg = MsgHdr {
            msg_name: 0,
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &mut rx_iov as *mut IoVec as u64,
            msg_iovlen: 1,
            msg_control: rx_ctrl.as_mut_ptr() as u64,
            msg_controllen: rx_ctrl.len() as u64,
            msg_flags: 0,
            _pad1: 0,
        };
        let r_rc = recvmsg(sv[1], &mut rmsg, 0);
        let _ = close(sv[0]);
        let _ = close(sv[1]);
        if rc_opt != 0 || s_rc != 4 || r_rc != 4 || rmsg.msg_controllen < (hdr_sz + 12) as u64 {
            return TestOutcome::Fail("(3) AF_UNIX SO_PASSCRED/SCM_CREDENTIALS recv failed");
        }
        let rx_hdr = unsafe { core::ptr::read_unaligned(rx_ctrl.as_ptr() as *const CmsgHdr) };
        let rx_cred = unsafe { core::ptr::read_unaligned(rx_ctrl.as_ptr().add(hdr_sz) as *const UCred) };
        if rx_hdr.cmsg_level != SOL_SOCKET || rx_hdr.cmsg_type != SCM_CREDENTIALS || rx_cred.pid != getpid() as i32 {
            return TestOutcome::Fail("(3) SCM_CREDENTIALS cmsg payload mismatch");
        }
    }

    // (4) `AF_NETLINK` `NETLINK_ROUTE (0)` `RTM_GETLINK` dump
    {
        let nl = socket(AF_NETLINK, SOCK_RAW | SOCK_NONBLOCK, NETLINK_ROUTE) as i32;
        if nl < 0 {
            return TestOutcome::Fail("(4) socket(AF_NETLINK, NETLINK_ROUTE) failed");
        }
        let sa = SockAddrNl {
            nl_family: AF_NETLINK as u16,
            nl_pad: 0,
            nl_pid: 0,
            nl_groups: 0,
        };
        if bind(nl, &sa as *const _ as *const u8, size_of::<SockAddrNl>()) != 0 {
            let _ = close(nl);
            return TestOutcome::Fail("(4) NETLINK_ROUTE bind failed");
        }
        // Build 32-byte nlmsghdr (16B) + ifinfomsg (16B): RTM_GETLINK (18), NLM_F_REQUEST|NLM_F_DUMP (0x301)
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&32u32.to_le_bytes()); // nlmsg_len
        req[4..6].copy_from_slice(&18u16.to_le_bytes()); // RTM_GETLINK
        req[6..8].copy_from_slice(&0x0301u16.to_le_bytes()); // NLM_F_REQUEST | NLM_F_DUMP
        req[8..12].copy_from_slice(&1u32.to_le_bytes()); // nlmsg_seq
        let dst = SockAddrNl { nl_family: AF_NETLINK as u16, nl_pad: 0, nl_pid: 0, nl_groups: 0 };
        let sn = sendto(nl, &req, 0, &dst as *const _ as *const u8, size_of::<SockAddrNl>());
        let mut rbuf = [0u8; 4096];
        let mut pfd = PollFd { fd: nl, events: EPOLLIN as i16, revents: 0 };
        let _ = poll_one(&mut pfd, 100);
        let rn = recvfrom(nl, &mut rbuf, 0, core::ptr::null_mut(), core::ptr::null_mut());
        let _ = close(nl);
        if sn != 32 || rn < 16 {
            return TestOutcome::Fail("(4) NETLINK_ROUTE RTM_GETLINK dump failed");
        }
        let nlmsg_type = u16::from_le_bytes([rbuf[4], rbuf[5]]);
        if nlmsg_type != 16 && nlmsg_type != 3 {
            // RTM_NEWLINK (16) or NLMSG_DONE (3)
            return TestOutcome::Fail("(4) NETLINK_ROUTE unexpected reply nlmsg_type");
        }
    }

    // (5) `SIOCGIF*` (`SIOCGIFINDEX`, `SIOCGIFNAME`, `SIOCGIFFLAGS`, `SIOCGIFMTU`, `SIOCGIFADDR`, `SIOCGIFCONF`)
    {
        let s = socket(AF_INET, SOCK_DGRAM, 0) as i32;
        if s < 0 {
            return TestOutcome::Fail("(5) socket(AF_INET, SOCK_DGRAM) failed");
        }
        let mut req = IfReq::default();
        req.ifr_name[0] = b'l';
        req.ifr_name[1] = b'o';
        let r_idx = ioctl(s, SIOCGIFINDEX, &mut req as *mut _ as usize);
        let lo_idx = i32::from_ne_bytes([req.ifr_ifru[0], req.ifr_ifru[1], req.ifr_ifru[2], req.ifr_ifru[3]]);
        let r_flg = ioctl(s, SIOCGIFFLAGS, &mut req as *mut _ as usize);
        let r_mtu = ioctl(s, SIOCGIFMTU, &mut req as *mut _ as usize);
        let r_ip = ioctl(s, SIOCGIFADDR, &mut req as *mut _ as usize);
        let lo_ip = [req.ifr_ifru[4], req.ifr_ifru[5], req.ifr_ifru[6], req.ifr_ifru[7]];
        let mut nreq = IfReq::default();
        nreq.ifr_ifru[0..4].copy_from_slice(&lo_idx.to_ne_bytes());
        let r_nam = ioctl(s, SIOCGIFNAME, &mut nreq as *mut _ as usize);
        let mut conf_buf = [IfReq::default(); 8];
        let mut conf = IfConf {
            ifc_len: (8 * size_of::<IfReq>()) as i32,
            _pad: 0,
            ifc_buf: conf_buf.as_mut_ptr() as u64,
        };
        let r_cfg = ioctl(s, SIOCGIFCONF, &mut conf as *mut _ as usize);
        let _ = close(s);
        if r_idx != 0 || lo_idx <= 0 || r_flg != 0 || r_mtu != 0 || r_ip != 0
            || lo_ip != [127, 0, 0, 1] || r_nam != 0 || &nreq.ifr_name[..3] != b"lo\0"
            || r_cfg != 0 || (conf.ifc_len as usize) < size_of::<IfReq>()
        {
            return TestOutcome::Fail("(5) SIOCGIF* queries for lo failed");
        }
    }

    // (6) `DMA_BUF_IOCTL_SYNC` + `lseek(SEEK_END)` on PRIME dma-buf (when /dev/dri/card0 available)
    {
        let dri = openat(AT_FDCWD, b"/dev/dri/card0\0", O_RDWR, 0) as i32;
        if dri >= 0 {
            let mut dumb = DrmModeCreateDumb {
                height: 32,
                width: 32,
                bpp: 32,
                ..Default::default()
            };
            let drm_create_dumb = ioc(3, b'd', 0xB2, size_of::<DrmModeCreateDumb>());
            let drm_destroy_dumb = ioc(3, b'd', 0xB4, size_of::<DrmModeDestroyDumb>());
            let drm_prime_h2fd = ioc(3, b'd', 0x2D, size_of::<DrmPrimeHandle>());
            if ioctl(dri, drm_create_dumb, &mut dumb as *mut _ as usize) == 0 {
                let mut ph = DrmPrimeHandle {
                    handle: dumb.handle,
                    flags: O_CLOEXEC as u32 | O_RDWR as u32,
                    fd: -1,
                };
                if ioctl(dri, drm_prime_h2fd, &mut ph as *mut _ as usize) == 0 && ph.fd >= 0 {
                    let sz = lseek(ph.fd, 0, SEEK_END);
                    // Linux `<linux/dma-buf.h>`: READ=1, WRITE=2, START=0, END=4 (valid mask 0x7).
                    let sync_start: u64 = 1; // DMA_BUF_SYNC_READ | DMA_BUF_SYNC_START
                    let sync_end: u64 = 1 | 4; // DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END
                    let s1 = ioctl(ph.fd, DMA_BUF_IOCTL_SYNC, &sync_start as *const u64 as usize);
                    let s2 = ioctl(ph.fd, DMA_BUF_IOCTL_SYNC, &sync_end as *const u64 as usize);
                    let _ = close(ph.fd);
                    let mut d = DrmModeDestroyDumb { handle: dumb.handle };
                    let _ = ioctl(dri, drm_destroy_dumb, &mut d as *mut _ as usize);
                    let _ = close(dri);
                    if sz < dumb.size as isize || s1 != 0 || s2 != 0 {
                        return TestOutcome::Fail("(6) dma-buf lseek(SEEK_END) / DMA_BUF_IOCTL_SYNC failed");
                    }
                } else {
                    let mut d = DrmModeDestroyDumb { handle: dumb.handle };
                    let _ = ioctl(dri, drm_destroy_dumb, &mut d as *mut _ as usize);
                    let _ = close(dri);
                }
            } else {
                let _ = close(dri);
            }
        }
    }

    // (7) `EVIOCGREP` on `/dev/input/event0` (when accessible)
    {
        let ev = openat(AT_FDCWD, b"/dev/input/event0\0", O_RDONLY | O_NONBLOCK, 0) as i32;
        if ev >= 0 {
            let mut rep = [0u32; 2];
            let rc_rep = ioctl(ev, ioc(2, b'E', 0x03, 8), rep.as_mut_ptr() as usize);
            let _ = close(ev);
            // Succeeds on EV_REP keyboards (0), or returns -ENOSYS (-38) / -EOPNOTSUPP (-95) / -ENOTTY (-25) on non-EV_REP devices.
            if rc_rep != 0 && rc_rep != -38 && rc_rep != -95 && rc_rep != -25 {
                return TestOutcome::Fail("(7) EVIOCGREP returned unexpected error");
            }
        }
    }

    // (8) POSIX PTY `/dev/ptmx` (`TIOCGPTN` / `TIOCSPTLCK`) + `/dev/pts/<n>` round-trip
    {
        let ptmx = openat(AT_FDCWD, b"/dev/ptmx\0", O_RDWR | O_NOCTTY | O_NONBLOCK, 0) as i32;
        if ptmx >= 0 {
            let mut ptn: u32 = u32::MAX;
            let rc_ptn = ioctl(ptmx, TIOCGPTN, &mut ptn as *mut u32 as usize);
            let unlock: i32 = 0;
            let rc_lck = ioctl(ptmx, TIOCSPTLCK, &unlock as *const i32 as usize);
            if rc_ptn != 0 || rc_lck != 0 || ptn > 1024 {
                let _ = close(ptmx);
                return TestOutcome::Fail("(8) /dev/ptmx TIOCGPTN/TIOCSPTLCK failed");
            }
            let mut pts_path = [0u8; 32];
            let prefix = b"/dev/pts/";
            pts_path[..prefix.len()].copy_from_slice(prefix);
            let mut pos = prefix.len();
            let mut digits = [0u8; 10];
            let mut nd = 0usize;
            let mut v = ptn;
            if v == 0 {
                digits[0] = b'0';
                nd = 1;
            } else {
                while v > 0 {
                    digits[nd] = b'0' + (v % 10) as u8;
                    v /= 10;
                    nd += 1;
                }
            }
            for i in (0..nd).rev() {
                pts_path[pos] = digits[i];
                pos += 1;
            }
            pts_path[pos] = 0;
            let pts = openat(AT_FDCWD, &pts_path[..=pos], O_RDWR | O_NOCTTY | O_NONBLOCK, 0) as i32;
            if pts >= 0 {
                let w = write(pts, b"pty!");
                let mut rbuf = [0u8; 16];
                let r = read(ptmx, &mut rbuf);
                let _ = close(pts);
                let _ = close(ptmx);
                if w != 4 || r < 4 || &rbuf[..4] != b"pty!" {
                    return TestOutcome::Fail("(8) PTY master/slave I/O round-trip failed");
                }
            } else {
                let _ = close(ptmx);
                // Only fail if running as root (R20 always runs as uid 0); unprivileged containers may restrict /dev/pts.
                if geteuid() == 0 {
                    return TestOutcome::Fail("(8) open /dev/pts/<n> failed");
                }
            }
        }
    }

    TestOutcome::Pass
}

// =============================================================================
// Public Smoke Runner
// =============================================================================

pub fn run_all(vdso_fn: Option<VdsoClockGettimeFn>) -> i32 {
    let mut r = Runner::new();
    r.run("syscalls_basic", test_basic_syscalls);
    r.run("fork_cow", test_fork_cow);
    r.run("thp_2m_split", test_thp_split);
    r.run("smp_clone_futex", test_smp_clone_futex);
    r.run("signals", test_signals);
    r.run("pipe_splice_sendfile", test_pipe_splice_sendfile);
    r.run("epoll_eventfd_timerfd", test_epoll_eventfd_timerfd);
    r.run("io_uring", test_io_uring);
    r.run("vdso_clock_gettime", || test_vdso_clock(vdso_fn));
    r.run("memfd_scm_rights", test_memfd_scm_rights);
    r.run("net_ipv4_ipv6_loopback", test_net_loopback);
    r.run("drm_evdev", test_drm_and_evdev);
    r.run("storage_ext4_fat32", test_storage_ext4_fat32);
    r.run("net_slirp_virtio", test_net_slirp_virtio);
    r.run("wayland_stack_compat", test_wayland_stack_compat);
    r.run("desktop_net_abi_parity", test_desktop_net_abi_parity);

    uprintln!(
        "[r20-probe] smoke summary: passed={} skipped={} failed={}",
        r.passed,
        r.skipped,
        r.failed
    );
    if r.failed == 0 {
        uprintln!("R20_PROBE_SMOKE_OK");
        0
    } else {
        1
    }
}
