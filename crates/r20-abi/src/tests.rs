//! Comprehensive host unit tests for `r20-abi`:
//! - Arch-specific `struct stat`, `struct epoll_event`, and AArch64 `O_*` flag translation
//! - Dual-arch (`x86_64` + `asm-generic`) syscall decoding & dispatch
//! - Pipe, `splice`, `sendfile`, `tee`, `copy_file_range`, `memfd` seals, `eventfd`, `timerfd`, `epoll` (LT/ET/ONESHOT), `poll`, `select`
//! - `AF_UNIX` `sendmsg`/`recvmsg` with full `CMSG` / `SCM_RIGHTS` FD array passing + `MSG_CTRUNC`
//! - Static + PIE + Dynamic (`PT_INTERP`) + `PT_TLS` + vDSO + `#!` shebang ELF64 loader (x86_64 & RISC-V Sv39)
//! - Full shared-ring `io_uring` (`NOP`, `READ`, `WRITE`, `READ_FIXED`, `WRITE_FIXED`, `POLL_ADD`, `FSYNC`, `CLOSE`, `IOSQE_IO_LINK`, `IOSQE_FIXED_FILE`, `register`)
//! - Safe usercopy bounds/overflow protection & `rt_sigreturn` frame restoration

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::mem::{offset_of, size_of};
use core::sync::atomic::{AtomicU32, Ordering};

use r20_core::addr::{VirtAddr, PAGE_SIZE};
use r20_core::elf::{
    AT_BASE, AT_ENTRY, AT_EXECFN, AT_NULL, AT_PAGESZ, AT_PHDR, AT_PHENT, AT_PHNUM, AT_RANDOM,
    AT_SYSINFO_EHDR, ELFCLASS64, ELFDATA2LSB, ELFMAG, EM_AARCH64, EM_RISCV, EM_X86_64, ET_DYN,
    ET_EXEC, EV_CURRENT, PF_R, PF_X, PT_INTERP, PT_LOAD, PT_PHDR, PT_TLS,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, TrapFrame, TrapRegs};
use r20_core::mm_iface::MmapProt;
use r20_core::net_iface::{Ipv4Addr, Ipv6Addr, ScmRights, SocketAddr, SocketOps};
use r20_core::sched_iface::SignalSet;
use r20_core::sync::{PollEvents, SpinLock};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{FileMode, FileOps, InodeOps, KStat, OpenFlags};

use crate::elf_loader::{load_elf_image, parse_shebang, register_vdso_image, UserImageWriter};
use crate::io_uring::{
    empty_sqe, IoUringCqe, IoUringInstance, IoUringParams, IoUringProbeHeader, IoUringProbeOp,
    IoUringSqe, IORING_ENTER_GETEVENTS, IORING_FEAT_SINGLE_MMAP, IORING_OFF_CQ_RING,
    IORING_OFF_SQES, IORING_OFF_SQ_RING, IORING_OP_CLOSE, IORING_OP_FSYNC, IORING_OP_NOP,
    IORING_OP_POLL_ADD, IORING_OP_READ, IORING_OP_READ_FIXED, IORING_OP_WRITE,
    IORING_OP_WRITE_FIXED, IORING_REGISTER_BUFFERS, IORING_REGISTER_EVENTFD,
    IORING_REGISTER_FILES, IORING_REGISTER_PROBE, IOSQE_FIXED_FILE, IOSQE_IO_LINK,
    IO_URING_OP_SUPPORTED,
};
use crate::process::{current_process, SavedSigFrame, SocketFdAdapter};
use crate::syscall::{dispatch_for_arch, nr_generic, nr_x86_64, SyscallId};
use crate::types::{
    cmsg_align, open_flags_from_user, open_flags_to_user, pod_as_bytes, pod_from_bytes, CmsgHdr,
    EpollEventGeneric, EpollEventX86_64, ITimerSpec, IoVec, MsgHdr, PollFd, RLimit, SigAltStack,
    StatGeneric64, StatX86_64, Statx, UserLayout, UtsName, ARCH_GET_FS, ARCH_SET_FS,
    CLOSE_RANGE_CLOEXEC, EFD_NONBLOCK, EFD_SEMAPHORE, EPOLL_CTL_ADD, EPOLL_CTL_DEL, EPOLL_CTL_MOD,
    FD_CLOEXEC, F_ADD_SEALS, F_DUPFD_CLOEXEC, F_GETFD, F_GET_SEALS, F_SEAL_SHRINK, F_SEAL_WRITE,
    MFD_ALLOW_SEALING, MSG_CMSG_CLOEXEC, MSG_CTRUNC, PR_GET_NAME, PR_SET_NAME, RLIMIT_NOFILE,
    SCM_RIGHTS, SEEK_SET, SOL_SOCKET, TFD_NONBLOCK,
};
use crate::usercopy::{copy_from_user, copy_to_user, validate_user_range};

/// Serialize host unit tests that share PID 1's global `ProcessContext` / `FdTable`.
static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock_test() -> std::sync::MutexGuard<'static, ()> {
    TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn call_x86(nr: usize, args: [usize; 6]) -> isize {
    let mut regs = TrapRegs {
        syscall_nr: nr,
        args,
        is_user: true,
        ..Default::default()
    };
    dispatch_for_arch(ArchKind::X86_64, &mut regs);
    regs.ret() as isize
}

fn call_generic(arch: ArchKind, nr: usize, args: [usize; 6]) -> isize {
    let mut regs = TrapRegs {
        syscall_nr: nr,
        args,
        is_user: true,
        ..Default::default()
    };
    dispatch_for_arch(arch, &mut regs);
    regs.ret() as isize
}

#[test]
fn test_arch_stat_epoll_and_open_flags_abi() {
    // Exact struct stat sizes and field offsets (x86_64 vs asm-generic).
    assert_eq!(size_of::<StatX86_64>(), 144);
    assert_eq!(offset_of!(StatX86_64, st_nlink), 16);
    assert_eq!(offset_of!(StatX86_64, st_mode), 24);
    assert_eq!(offset_of!(StatX86_64, st_size), 48);

    assert_eq!(size_of::<StatGeneric64>(), 128);
    assert_eq!(offset_of!(StatGeneric64, st_mode), 16);
    assert_eq!(offset_of!(StatGeneric64, st_nlink), 20);
    assert_eq!(offset_of!(StatGeneric64, st_size), 48);

    assert_eq!(size_of::<Statx>(), 256);

    // Epoll event packing difference (12B on x86_64 vs 16B on aarch64/riscv64/loongarch64).
    assert_eq!(size_of::<EpollEventX86_64>(), 12);
    assert_eq!(size_of::<EpollEventGeneric>(), 16);

    // AArch64 O_DIRECTORY / O_NOFOLLOW / O_DIRECT / O_LARGEFILE bit translation.
    let arm64_o_dir = 0o0040000u32;
    let arm64_o_nofollow = 0o0100000u32;
    let arm64_o_direct = 0o0200000u32;
    let arm64_o_largefile = 0o0400000u32;

    let translated = open_flags_from_user(
        ArchKind::Aarch64,
        arm64_o_dir | arm64_o_largefile | OpenFlags::O_CLOEXEC.bits(),
    );
    assert!(translated.contains(OpenFlags::O_DIRECTORY));
    assert!(!translated.contains(OpenFlags::O_NOFOLLOW));
    assert!(translated.contains(OpenFlags::O_CLOEXEC));

    let roundtrip = open_flags_to_user(ArchKind::Aarch64, translated);
    assert_eq!(
        roundtrip,
        arm64_o_dir | arm64_o_largefile | OpenFlags::O_CLOEXEC.bits()
    );

    let arm64_nf_dir = open_flags_from_user(ArchKind::Aarch64, arm64_o_nofollow | arm64_o_direct);
    assert!(arm64_nf_dir.contains(OpenFlags::O_NOFOLLOW));
    assert!(arm64_nf_dir.contains(OpenFlags::O_DIRECT));
    assert_eq!(
        open_flags_to_user(ArchKind::Aarch64, arm64_nf_dir),
        arm64_o_nofollow | arm64_o_direct
    );
}

#[test]
fn test_dual_arch_syscall_tables_and_basic_dispatch() {
    let _g = lock_test();
    // Verify critical syscalls decode identically on x86_64 and asm-generic.
    let pairs = [
        (nr_x86_64::NR_READ, nr_generic::NR_READ, SyscallId::Read),
        (nr_x86_64::NR_WRITE, nr_generic::NR_WRITE, SyscallId::Write),
        (nr_x86_64::NR_OPENAT, nr_generic::NR_OPENAT, SyscallId::Openat),
        (nr_x86_64::NR_MMAP, nr_generic::NR_MMAP, SyscallId::Mmap),
        (nr_x86_64::NR_CLONE, nr_generic::NR_CLONE, SyscallId::Clone),
        (nr_x86_64::NR_CLONE3, nr_generic::NR_CLONE3, SyscallId::Clone3),
        (nr_x86_64::NR_EXECVE, nr_generic::NR_EXECVE, SyscallId::Execve),
        (nr_x86_64::NR_FUTEX, nr_generic::NR_FUTEX, SyscallId::Futex),
        (nr_x86_64::NR_SPLICE, nr_generic::NR_SPLICE, SyscallId::Splice),
        (nr_x86_64::NR_SENDFILE, nr_generic::NR_SENDFILE, SyscallId::Sendfile),
        (nr_x86_64::NR_TEE, nr_generic::NR_TEE, SyscallId::Tee),
        (
            nr_x86_64::NR_COPY_FILE_RANGE,
            nr_generic::NR_COPY_FILE_RANGE,
            SyscallId::CopyFileRange,
        ),
        (nr_x86_64::NR_SENDMSG, nr_generic::NR_SENDMSG, SyscallId::Sendmsg),
        (nr_x86_64::NR_RECVMSG, nr_generic::NR_RECVMSG, SyscallId::Recvmsg),
        (
            nr_x86_64::NR_IO_URING_SETUP,
            nr_generic::NR_IO_URING_SETUP,
            SyscallId::IoUringSetup,
        ),
        (
            nr_x86_64::NR_IO_URING_ENTER,
            nr_generic::NR_IO_URING_ENTER,
            SyscallId::IoUringEnter,
        ),
        (
            nr_x86_64::NR_IO_URING_REGISTER,
            nr_generic::NR_IO_URING_REGISTER,
            SyscallId::IoUringRegister,
        ),
        (nr_x86_64::NR_STATX, nr_generic::NR_STATX, SyscallId::Statx),
    ];
    for (xnr, gnr, expected) in pairs {
        assert_eq!(nr_x86_64::decode(xnr), Some(expected));
        assert_eq!(nr_generic::decode(gnr), Some(expected));
    }

    // Count decoded entries across both tables (must exceed 150 on x86_64).
    let x86_count = (0..512).filter(|&n| nr_x86_64::decode(n).is_some()).count();
    let gen_count = (0..512).filter(|&n| nr_generic::decode(n).is_some()).count();
    assert!(x86_count >= 165, "expected >=165 x86_64 syscalls, got {x86_count}");
    assert!(gen_count >= 145, "expected >=145 generic syscalls, got {gen_count}");

    // Dispatch uname on x86_64, aarch64, riscv64, loongarch64.
    for (arch, nr) in [
        (ArchKind::X86_64, nr_x86_64::NR_UNAME),
        (ArchKind::Aarch64, nr_generic::NR_UNAME),
        (ArchKind::Riscv64, nr_generic::NR_UNAME),
        (ArchKind::Loongarch64, nr_generic::NR_UNAME),
    ] {
        let mut uts = UtsName::for_arch(ArchKind::X86_64);
        let r = call_generic(arch, nr, [&mut uts as *mut _ as usize, 0, 0, 0, 0, 0]);
        assert_eq!(r, 0);
        let machine_end = uts.machine.iter().position(|&b| b == 0).unwrap();
        assert_eq!(&uts.machine[..machine_end], arch.as_str().as_bytes());
    }

    // Unknown syscall returns -ENOSYS.
    assert_eq!(
        call_x86(9999, [0; 6]),
        Errno::ENOSYS.to_isize()
    );

    // getrandom produces non-zero entropy.
    let mut rnd = [0u8; 32];
    assert_eq!(
        call_x86(nr_x86_64::NR_GETRANDOM, [rnd.as_mut_ptr() as usize, 32, 0, 0, 0, 0]),
        32
    );
    assert!(rnd.iter().any(|&b| b != 0));

    // prctl PR_SET_NAME / PR_GET_NAME + arch_prctl ARCH_SET_FS / ARCH_GET_FS.
    let name = b"r20-worker\0";
    assert_eq!(
        call_x86(
            nr_x86_64::NR_PRCTL,
            [PR_SET_NAME as usize, name.as_ptr() as usize, 0, 0, 0, 0]
        ),
        0
    );
    let mut out_name = [0u8; 16];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_PRCTL,
            [PR_GET_NAME as usize, out_name.as_mut_ptr() as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert_eq!(&out_name[..10], b"r20-worker");

    let mut frame = TrapRegs {
        syscall_nr: nr_x86_64::NR_ARCH_PRCTL,
        args: [ARCH_SET_FS, 0x0000_7000_1234_5678, 0, 0, 0, 0],
        is_user: true,
        ..Default::default()
    };
    dispatch_for_arch(ArchKind::X86_64, &mut frame);
    assert_eq!(frame.ret(), 0);
    assert_eq!(frame.tls(), 0x0000_7000_1234_5678);

    let mut fs_out = 0u64;
    frame.args = [ARCH_GET_FS, &mut fs_out as *mut u64 as usize, 0, 0, 0, 0];
    dispatch_for_arch(ArchKind::X86_64, &mut frame);
    assert_eq!(frame.ret(), 0);
    assert_eq!(fs_out, 0x0000_7000_1234_5678);

    // prlimit64 get/set RLIMIT_NOFILE.
    let mut old_lim = RLimit::default();
    assert_eq!(
        call_x86(
            nr_x86_64::NR_PRLIMIT64,
            [0, RLIMIT_NOFILE as usize, 0, &mut old_lim as *mut _ as usize, 0, 0]
        ),
        0
    );
    assert!(old_lim.rlim_cur >= 1024);
}

#[test]
fn test_pipe_splice_tee_sendfile_copy_file_range_and_memfd_seals() {
    let _g = lock_test();
    // 1. Create two pipes via pipe2.
    let mut p1 = [-1i32; 2];
    let mut p2 = [-1i32; 2];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_PIPE2,
            [p1.as_mut_ptr() as usize, OpenFlags::O_NONBLOCK.bits() as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert_eq!(
        call_x86(
            nr_x86_64::NR_PIPE2,
            [p2.as_mut_ptr() as usize, OpenFlags::O_NONBLOCK.bits() as usize, 0, 0, 0, 0]
        ),
        0
    );

    // 2. Write via writev into p1[1].
    let seg1 = b"R20_SPLICE_";
    let seg2 = b"ZERO_COPY!";
    let iovs = [
        IoVec {
            iov_base: seg1.as_ptr() as u64,
            iov_len: seg1.len() as u64,
        },
        IoVec {
            iov_base: seg2.as_ptr() as u64,
            iov_len: seg2.len() as u64,
        },
    ];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_WRITEV,
            [p1[1] as usize, iovs.as_ptr() as usize, 2, 0, 0, 0]
        ),
        21
    );

    // 3. tee from p1[0] -> p2[1] WITHOUT consuming p1[0]!
    assert_eq!(
        call_x86(
            nr_x86_64::NR_TEE,
            [p1[0] as usize, p2[1] as usize, 21, 0, 0, 0]
        ),
        21
    );
    let mut got_p2 = [0u8; 32];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_READ,
            [p2[0] as usize, got_p2.as_mut_ptr() as usize, 32, 0, 0, 0]
        ),
        21
    );
    assert_eq!(&got_p2[..21], b"R20_SPLICE_ZERO_COPY!");

    // 4. splice from p1[0] -> p2[1] (now consumes p1[0]!).
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SPLICE,
            [p1[0] as usize, 0, p2[1] as usize, 0, 21, 0]
        ),
        21
    );
    let mut got_splice = [0u8; 32];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_READ,
            [p2[0] as usize, got_splice.as_mut_ptr() as usize, 32, 0, 0, 0]
        ),
        21
    );
    assert_eq!(&got_splice[..21], b"R20_SPLICE_ZERO_COPY!");

    // 5. memfd_create + write + sendfile + copy_file_range + F_ADD_SEALS.
    let mname = b"test_memfd\0";
    let mfd1 = call_x86(
        nr_x86_64::NR_MEMFD_CREATE,
        [mname.as_ptr() as usize, MFD_ALLOW_SEALING as usize, 0, 0, 0, 0],
    ) as i32;
    assert!(mfd1 >= 3);
    let mfd2 = call_x86(
        nr_x86_64::NR_MEMFD_CREATE,
        [mname.as_ptr() as usize, MFD_ALLOW_SEALING as usize, 0, 0, 0, 0],
    ) as i32;
    assert!(mfd2 >= 3);

    let payload = b"0123456789ABCDEF";
    assert_eq!(
        call_x86(
            nr_x86_64::NR_WRITE,
            [mfd1 as usize, payload.as_ptr() as usize, payload.len(), 0, 0, 0]
        ),
        16
    );

    // sendfile with explicit offset from mfd1 -> p2[1]
    let mut sf_off: i64 = 4;
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SENDFILE,
            [
                p2[1] as usize,
                mfd1 as usize,
                &mut sf_off as *mut i64 as usize,
                8,
                0,
                0
            ]
        ),
        8
    );
    assert_eq!(sf_off, 12);
    let mut sf_out = [0u8; 8];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_READ,
            [p2[0] as usize, sf_out.as_mut_ptr() as usize, 8, 0, 0, 0]
        ),
        8
    );
    assert_eq!(&sf_out, b"456789AB");

    // copy_file_range from mfd1[off=2] -> mfd2[off=0], len=10.
    let mut cfr_in: i64 = 2;
    let mut cfr_out: i64 = 0;
    assert_eq!(
        call_x86(
            nr_x86_64::NR_COPY_FILE_RANGE,
            [
                mfd1 as usize,
                &mut cfr_in as *mut i64 as usize,
                mfd2 as usize,
                &mut cfr_out as *mut i64 as usize,
                10,
                0,
            ]
        ),
        10
    );
    assert_eq!(cfr_in, 12);
    assert_eq!(cfr_out, 10);
    assert_eq!(
        call_x86(nr_x86_64::NR_LSEEK, [mfd2 as usize, 0, SEEK_SET as usize, 0, 0, 0]),
        0
    );
    let mut cfr_verify = [0u8; 10];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_READ,
            [mfd2 as usize, cfr_verify.as_mut_ptr() as usize, 10, 0, 0, 0]
        ),
        10
    );
    assert_eq!(&cfr_verify, b"23456789AB");

    // Apply F_SEAL_WRITE | F_SEAL_SHRINK to mfd1 and verify writes/truncates fail with EPERM!
    let seals = (F_SEAL_WRITE | F_SEAL_SHRINK) as usize;
    assert_eq!(
        call_x86(nr_x86_64::NR_FCNTL, [mfd1 as usize, F_ADD_SEALS as usize, seals, 0, 0, 0]),
        0
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_FCNTL, [mfd1 as usize, F_GET_SEALS as usize, 0, 0, 0, 0]),
        seals as isize
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_WRITE, [mfd1 as usize, payload.as_ptr() as usize, 4, 0, 0, 0]),
        Errno::EPERM.to_isize()
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_FTRUNCATE, [mfd1 as usize, 4, 0, 0, 0, 0]),
        Errno::EPERM.to_isize()
    );

    // fcntl F_DUPFD_CLOEXEC + close_range.
    let dup_fd = call_x86(
        nr_x86_64::NR_FCNTL,
        [mfd1 as usize, F_DUPFD_CLOEXEC as usize, 50, 0, 0, 0],
    ) as i32;
    assert!(dup_fd >= 50);
    assert_eq!(
        call_x86(nr_x86_64::NR_FCNTL, [dup_fd as usize, F_GETFD as usize, 0, 0, 0, 0]),
        FD_CLOEXEC as isize
    );
    assert_eq!(
        call_x86(
            nr_x86_64::NR_CLOSE_RANGE,
            [dup_fd as usize, dup_fd as usize, CLOSE_RANGE_CLOEXEC as usize, 0, 0, 0]
        ),
        0
    );
    for fd in [p1[0], p1[1], p2[0], p2[1], mfd1, mfd2, dup_fd] {
        assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd as usize, 0, 0, 0, 0, 0]), 0);
    }
}

#[test]
fn test_eventfd_timerfd_epoll_lt_et_oneshot_and_poll() {
    let _g = lock_test();
    // 1. eventfd2 with semaphore mode.
    let efd = call_x86(
        nr_x86_64::NR_EVENTFD2,
        [2, (EFD_SEMAPHORE | EFD_NONBLOCK) as usize, 0, 0, 0, 0],
    ) as i32;
    assert!(efd >= 3);
    let mut val = 0u64;
    assert_eq!(
        call_x86(nr_x86_64::NR_READ, [efd as usize, &mut val as *mut u64 as usize, 8, 0, 0, 0]),
        8
    );
    assert_eq!(val, 1); // semaphore decrements by 1

    // 2. timerfd_create / settime / gettime.
    let tfd = call_x86(nr_x86_64::NR_TIMERFD_CREATE, [1, TFD_NONBLOCK as usize, 0, 0, 0, 0]) as i32;
    assert!(tfd >= 3);
    let new_spec = ITimerSpec {
        it_interval: Timespec::ZERO,
        it_value: Timespec::new(0, 1), // 1 ns -> expires immediately on next clock tick!
    };
    let mut old_spec = ITimerSpec::default();
    assert_eq!(
        call_x86(
            nr_x86_64::NR_TIMERFD_SETTIME,
            [
                tfd as usize,
                0,
                &new_spec as *const _ as usize,
                &mut old_spec as *mut _ as usize,
                0,
                0
            ]
        ),
        0
    );
    let mut cur_spec = ITimerSpec::default();
    assert_eq!(
        call_x86(
            nr_x86_64::NR_TIMERFD_GETTIME,
            [tfd as usize, &mut cur_spec as *mut _ as usize, 0, 0, 0, 0]
        ),
        0
    );
    let mut exp_cnt = 0u64;
    assert_eq!(
        call_x86(nr_x86_64::NR_READ, [tfd as usize, &mut exp_cnt as *mut u64 as usize, 8, 0, 0, 0]),
        8
    );
    assert!(exp_cnt >= 1);

    // 3. epoll on x86_64 (12B packed EpollEventX86_64) testing EPOLLET!
    let epfd = call_x86(nr_x86_64::NR_EPOLL_CREATE1, [0; 6]) as i32;
    assert!(epfd >= 3);
    let ev_et = EpollEventX86_64 {
        events: (PollEvents::POLLIN | PollEvents::EPOLLET).bits(),
        data: 0xDEAD_BEEF_1234_5678,
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_EPOLL_CTL,
            [
                epfd as usize,
                EPOLL_CTL_ADD as usize,
                efd as usize,
                &ev_et as *const _ as usize,
                0,
                0
            ]
        ),
        0
    );
    // efd still has count == 1 -> first ET wait returns 1 event.
    let mut out_x86 = [EpollEventX86_64::default(); 4];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_EPOLL_PWAIT,
            [epfd as usize, out_x86.as_mut_ptr() as usize, 4, 0, 0, 0]
        ),
        1
    );
    let got_data = out_x86[0].data;
    assert_eq!(got_data, 0xDEAD_BEEF_1234_5678);

    // Second ET wait without draining efd returns 0 (edge already delivered!).
    assert_eq!(
        call_x86(
            nr_x86_64::NR_EPOLL_PWAIT,
            [epfd as usize, out_x86.as_mut_ptr() as usize, 4, 0, 0, 0]
        ),
        0
    );

    // Switch to EPOLLONESHOT on AArch64 ABI (16B EpollEventGeneric)!
    let ev_arm = EpollEventGeneric {
        events: (PollEvents::POLLIN | PollEvents::EPOLLONESHOT).bits(),
        _pad: 0,
        data: 0xCAFE_BABE,
    };
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_EPOLL_CTL,
            [
                epfd as usize,
                EPOLL_CTL_MOD as usize,
                efd as usize,
                &ev_arm as *const _ as usize,
                0,
                0
            ]
        ),
        0
    );
    let mut out_arm = [EpollEventGeneric::default(); 4];
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_EPOLL_PWAIT,
            [epfd as usize, out_arm.as_mut_ptr() as usize, 4, 0, 0, 0]
        ),
        1
    );
    assert_eq!(out_arm[0].data, 0xCAFE_BABE);
    // ONESHOT is now disarmed -> 0 events!
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_EPOLL_PWAIT,
            [epfd as usize, out_arm.as_mut_ptr() as usize, 4, 0, 0, 0]
        ),
        0
    );

    // 4. poll() sees efd readable & invalid FD as POLLNVAL.
    let mut pfds = [
        PollFd {
            fd: efd,
            events: PollEvents::POLLIN.bits() as i16,
            revents: 0,
        },
        PollFd {
            fd: 999,
            events: PollEvents::POLLIN.bits() as i16,
            revents: 0,
        },
    ];
    assert_eq!(
        call_x86(nr_x86_64::NR_POLL, [pfds.as_mut_ptr() as usize, 2, 0, 0, 0, 0]),
        2
    );
    assert_ne!(pfds[0].revents & (PollEvents::POLLIN.bits() as i16), 0);
    assert_ne!(pfds[1].revents & (PollEvents::POLLNVAL.bits() as i16), 0);

    assert_eq!(
        call_x86(
            nr_x86_64::NR_EPOLL_CTL,
            [epfd as usize, EPOLL_CTL_DEL as usize, efd as usize, 0, 0, 0]
        ),
        0
    );
    for fd in [efd, tfd, epfd] {
        assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd as usize, 0, 0, 0, 0, 0]), 0);
    }
}

/// Minimal in-memory mock `AF_UNIX` socket pair supporting `sendmsg`/`recvmsg` + `SCM_RIGHTS`.
struct MockUnixPair {
    queue: Arc<SpinLock<Vec<(Vec<u8>, ScmRights)>>>,
}

impl FileOps for MockUnixPair {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.recvfrom(buf, 0).map(|(n, _)| n)
    }
    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.sendto(buf, 0, None)
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::sock(0o777).bits(),
            ..Default::default()
        })
    }
    fn as_socket(&self) -> Option<&dyn SocketOps> {
        Some(self)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl SocketOps for MockUnixPair {
    fn bind(&self, _addr: &SocketAddr) -> SysResult<()> {
        Ok(())
    }
    fn listen(&self, _backlog: i32) -> SysResult<()> {
        Ok(())
    }
    fn accept(&self, _flags: u32) -> SysResult<(Arc<dyn SocketOps>, SocketAddr)> {
        Err(Errno::EAGAIN)
    }
    fn connect(&self, _addr: &SocketAddr) -> SysResult<()> {
        Ok(())
    }
    fn sendto(&self, buf: &[u8], _flags: u32, _dest: Option<&SocketAddr>) -> SysResult<usize> {
        self.queue.lock().push((buf.to_vec(), ScmRights::new()));
        Ok(buf.len())
    }
    fn recvfrom(&self, buf: &mut [u8], _flags: u32) -> SysResult<(usize, SocketAddr)> {
        let mut q = self.queue.lock();
        if q.is_empty() {
            return Err(Errno::EAGAIN);
        }
        let (data, _) = q.remove(0);
        let n = buf.len().min(data.len());
        buf[..n].copy_from_slice(&data[..n]);
        Ok((n, SocketAddr::Unix(String::from("/tmp/mock.sock"))))
    }
    fn sendmsg(
        &self,
        data: &[u8],
        _dest: Option<&SocketAddr>,
        rights: ScmRights,
        _flags: u32,
    ) -> SysResult<usize> {
        self.queue.lock().push((data.to_vec(), rights));
        Ok(data.len())
    }
    fn recvmsg(
        &self,
        buf: &mut [u8],
        _flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmRights)> {
        let mut q = self.queue.lock();
        if q.is_empty() {
            return Err(Errno::EAGAIN);
        }
        let (data, rights) = q.remove(0);
        let n = buf.len().min(data.len());
        buf[..n].copy_from_slice(&data[..n]);
        Ok((n, Some(SocketAddr::Unix(String::from("/tmp/peer.sock"))), rights))
    }
    fn shutdown(&self, _how: i32) -> SysResult<()> {
        Ok(())
    }
    fn getsockname(&self) -> SysResult<SocketAddr> {
        Ok(SocketAddr::V4(Ipv4Addr::LOCALHOST, 8080))
    }
    fn getpeername(&self) -> SysResult<SocketAddr> {
        Ok(SocketAddr::V6(Ipv6Addr::LOCALHOST, 9090))
    }
    fn setsockopt(&self, _level: i32, _optname: i32, _val: &[u8]) -> SysResult<()> {
        Ok(())
    }
    fn getsockopt(&self, _level: i32, _optname: i32, out: &mut [u8]) -> SysResult<usize> {
        if out.len() >= 4 {
            out[..4].copy_from_slice(&1i32.to_ne_bytes());
            Ok(4)
        } else {
            Err(Errno::EINVAL)
        }
    }
}

#[test]
fn test_unix_scm_rights_sendmsg_recvmsg_and_sockaddr_codecs() {
    let _g = lock_test();
    let shared_q = Arc::new(SpinLock::new(Vec::new()));
    let s0: Arc<dyn SocketOps> = Arc::new(MockUnixPair {
        queue: Arc::clone(&shared_q),
    });
    let s1: Arc<dyn SocketOps> = Arc::new(MockUnixPair { queue: shared_q });

    let proc = current_process();
    let (fd0, fd1) = {
        let mut tbl = proc.fd_table.lock();
        let a = tbl.alloc(SocketFdAdapter::new(s0), false, None).unwrap();
        let b = tbl.alloc(SocketFdAdapter::new(s1), false, None).unwrap();
        (a, b)
    };

    // Create a memfd, write payload into it, and pass its FD via sendmsg SCM_RIGHTS!
    let mname = b"wayland-shm\0";
    let memfd = call_x86(
        nr_x86_64::NR_MEMFD_CREATE,
        [mname.as_ptr() as usize, 0, 0, 0, 0, 0],
    ) as i32;
    let secret = b"WAYLAND_SHM_SURFACE_OK";
    assert_eq!(
        call_x86(nr_x86_64::NR_WRITE, [memfd as usize, secret.as_ptr() as usize, secret.len(), 0, 0, 0]),
        secret.len() as isize
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_LSEEK, [memfd as usize, 0, SEEK_SET as usize, 0, 0, 0]),
        0
    );

    // Build Linux cmsghdr + i32 FD payload.
    let cmsg_len = size_of::<CmsgHdr>() + size_of::<i32>();
    let mut ctrl_tx = vec![0u8; cmsg_align(cmsg_len)];
    let hdr = CmsgHdr {
        cmsg_len: cmsg_len as u64,
        cmsg_level: SOL_SOCKET,
        cmsg_type: SCM_RIGHTS,
    };
    ctrl_tx[..size_of::<CmsgHdr>()].copy_from_slice(pod_as_bytes(&hdr));
    ctrl_tx[size_of::<CmsgHdr>()..cmsg_len].copy_from_slice(&memfd.to_ne_bytes());

    let msg_body = b"FD!";
    let tx_iov = IoVec {
        iov_base: msg_body.as_ptr() as u64,
        iov_len: msg_body.len() as u64,
    };
    let tx_msg = MsgHdr {
        msg_name: 0,
        msg_namelen: 0,
        _pad0: 0,
        msg_iov: &tx_iov as *const _ as u64,
        msg_iovlen: 1,
        msg_control: ctrl_tx.as_ptr() as u64,
        msg_controllen: ctrl_tx.len() as u64,
        msg_flags: 0,
        _pad1: 0,
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SENDMSG,
            [fd0 as usize, &tx_msg as *const _ as usize, 0, 0, 0, 0]
        ),
        3
    );

    // Receive via recvmsg with MSG_CMSG_CLOEXEC!
    let mut rx_body = [0u8; 16];
    let mut rx_iov = IoVec {
        iov_base: rx_body.as_mut_ptr() as u64,
        iov_len: rx_body.len() as u64,
    };
    let mut ctrl_rx = vec![0u8; 64];
    let mut rx_msg = MsgHdr {
        msg_name: 0,
        msg_namelen: 0,
        _pad0: 0,
        msg_iov: &mut rx_iov as *mut _ as u64,
        msg_iovlen: 1,
        msg_control: ctrl_rx.as_mut_ptr() as u64,
        msg_controllen: ctrl_rx.len() as u64,
        msg_flags: 0,
        _pad1: 0,
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_RECVMSG,
            [
                fd1 as usize,
                &mut rx_msg as *mut _ as usize,
                MSG_CMSG_CLOEXEC as usize,
                0,
                0,
                0
            ]
        ),
        3
    );
    assert_eq!(&rx_body[..3], b"FD!");
    assert_eq!(rx_msg.msg_flags & MSG_CTRUNC, 0);
    let rx_hdr = pod_from_bytes::<CmsgHdr>(&ctrl_rx).unwrap();
    assert_eq!(rx_hdr.cmsg_level, SOL_SOCKET);
    assert_eq!(rx_hdr.cmsg_type, SCM_RIGHTS);
    let rx_fd = i32::from_ne_bytes(
        ctrl_rx[size_of::<CmsgHdr>()..size_of::<CmsgHdr>() + 4]
            .try_into()
            .unwrap(),
    );
    assert_ne!(rx_fd, memfd);
    assert_eq!(
        call_x86(nr_x86_64::NR_FCNTL, [rx_fd as usize, F_GETFD as usize, 0, 0, 0, 0]),
        FD_CLOEXEC as isize
    );
    let mut check = [0u8; 32];
    assert_eq!(
        call_x86(nr_x86_64::NR_READ, [rx_fd as usize, check.as_mut_ptr() as usize, 32, 0, 0, 0]),
        secret.len() as isize
    );
    assert_eq!(&check[..secret.len()], secret);

    // Also test MSG_CTRUNC when control buffer is too small.
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SENDMSG,
            [fd0 as usize, &tx_msg as *const _ as usize, 0, 0, 0, 0]
        ),
        3
    );
    let mut tiny_ctrl = [0u8; 8];
    let mut trunc_msg = MsgHdr {
        msg_iov: &mut rx_iov as *mut _ as u64,
        msg_iovlen: 1,
        msg_control: tiny_ctrl.as_mut_ptr() as u64,
        msg_controllen: 8,
        ..Default::default()
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_RECVMSG,
            [fd1 as usize, &mut trunc_msg as *mut _ as usize, 0, 0, 0, 0]
        ),
        3
    );
    assert_ne!(trunc_msg.msg_flags & MSG_CTRUNC, 0);
    assert_eq!(trunc_msg.msg_controllen, 0);

    // Verify IPv4 & IPv6 sockaddr encode/decode round-trip.
    let mut sa4_buf = [0u8; 32];
    let mut sa4_len = 32u32;
    assert_eq!(
        call_x86(
            nr_x86_64::NR_GETSOCKNAME,
            [
                fd0 as usize,
                sa4_buf.as_mut_ptr() as usize,
                &mut sa4_len as *mut u32 as usize,
                0,
                0,
                0
            ]
        ),
        0
    );
    assert_eq!(sa4_len, 16);
    assert_eq!(
        crate::syscall::net::read_sockaddr(sa4_buf.as_ptr() as usize, sa4_len).unwrap(),
        SocketAddr::V4(Ipv4Addr::LOCALHOST, 8080)
    );

    let mut sa6_buf = [0u8; 32];
    let mut sa6_len = 32u32;
    assert_eq!(
        call_x86(
            nr_x86_64::NR_GETPEERNAME,
            [
                fd0 as usize,
                sa6_buf.as_mut_ptr() as usize,
                &mut sa6_len as *mut u32 as usize,
                0,
                0,
                0
            ]
        ),
        0
    );
    assert_eq!(sa6_len, 28);
    assert_eq!(
        crate::syscall::net::read_sockaddr(sa6_buf.as_ptr() as usize, sa6_len).unwrap(),
        SocketAddr::V6(Ipv6Addr::LOCALHOST, 9090)
    );

    for fd in [fd0, fd1, memfd, rx_fd] {
        assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd as usize, 0, 0, 0, 0, 0]), 0);
    }
}

/// In-memory virtual address space for verifying `elf_loader.rs` byte-for-byte on host.
struct MockImageWriter {
    pages: BTreeMap<u64, (Vec<u8>, MmapProt)>,
    brk: u64,
    vdso_va: u64,
}

impl MockImageWriter {
    fn new() -> Self {
        Self {
            pages: BTreeMap::new(),
            brk: 0,
            vdso_va: 0,
        }
    }

    fn read_u64(&self, va: u64) -> u64 {
        let mut b = [0u8; 8];
        self.read_bytes(va, &mut b);
        u64::from_le_bytes(b)
    }

    fn read_bytes(&self, va: u64, dst: &mut [u8]) {
        for (i, byte) in dst.iter_mut().enumerate() {
            let a = va + i as u64;
            let pg = a & !(PAGE_SIZE as u64 - 1);
            let off = (a as usize) & (PAGE_SIZE - 1);
            *byte = self.pages.get(&pg).map(|(d, _)| d[off]).unwrap_or(0);
        }
    }

    fn read_cstr(&self, va: u64) -> String {
        let mut out = Vec::new();
        let mut a = va;
        for _ in 0..256 {
            let mut b = [0u8; 1];
            self.read_bytes(a, &mut b);
            if b[0] == 0 {
                break;
            }
            out.push(b[0]);
            a += 1;
        }
        String::from_utf8(out).unwrap()
    }
}

impl UserImageWriter for MockImageWriter {
    fn map_segment_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()> {
        let mut a = start_va;
        let end = start_va + len as u64;
        while a < end {
            self.pages
                .entry(a)
                .or_insert_with(|| (vec![0u8; PAGE_SIZE], prot));
            a += PAGE_SIZE as u64;
        }
        Ok(())
    }

    fn protect_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()> {
        let mut a = start_va;
        let end = start_va + len as u64;
        while a < end {
            if let Some(entry) = self.pages.get_mut(&a) {
                entry.1 = prot;
            }
            a += PAGE_SIZE as u64;
        }
        Ok(())
    }

    fn write_bytes(&mut self, va: u64, data: &[u8]) -> SysResult<()> {
        for (i, &byte) in data.iter().enumerate() {
            let a = va + i as u64;
            let pg = a & !(PAGE_SIZE as u64 - 1);
            let off = (a as usize) & (PAGE_SIZE - 1);
            let entry = self.pages.get_mut(&pg).ok_or(Errno::EFAULT)?;
            entry.0[off] = byte;
        }
        Ok(())
    }

    fn map_vdso(&mut self, vdso_code: &[u8], layout: &UserLayout) -> SysResult<u64> {
        let aligned = ((vdso_code.len() + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        self.map_segment_pages(layout.vdso_base, aligned, MmapProt::READ | MmapProt::EXEC)?;
        self.write_bytes(layout.vdso_base, vdso_code)?;
        self.vdso_va = layout.vdso_base;
        Ok(layout.vdso_base)
    }

    fn set_brk_base(&mut self, brk: u64) -> SysResult<()> {
        self.brk = brk;
        Ok(())
    }
}

fn build_synthetic_elf(
    e_type: u16,
    e_machine: u16,
    entry: u64,
    code_vaddr: u64,
    interp: Option<&str>,
    with_tls: bool,
) -> Vec<u8> {
    let mut phdrs: Vec<[u8; 56]> = Vec::new();
    let code_off = 0x1000u64;
    let code_bytes = [0x90u8, 0xC3, 0xCC, 0x90];
    let interp_off = 0x1100u64;

    let mut make_ph = |ptype: u32, pflags: u32, off: u64, va: u64, fsz: u64, msz: u64| {
        let mut p = [0u8; 56];
        p[0..4].copy_from_slice(&ptype.to_le_bytes());
        p[4..8].copy_from_slice(&pflags.to_le_bytes());
        p[8..16].copy_from_slice(&off.to_le_bytes());
        p[16..24].copy_from_slice(&va.to_le_bytes());
        p[32..40].copy_from_slice(&fsz.to_le_bytes());
        p[40..48].copy_from_slice(&msz.to_le_bytes());
        p[48..56].copy_from_slice(&4096u64.to_le_bytes());
        phdrs.push(p);
    };

    // PT_PHDR
    make_ph(PT_PHDR, PF_R, 64, code_vaddr + 64, 56 * 3, 56 * 3);
    // PT_LOAD: code (RX) + BSS tail (memsz > filesz)
    make_ph(PT_LOAD, PF_R | PF_X, code_off, code_vaddr, 0x100, 0x2000);
    if let Some(ip) = interp {
        let ilen = (ip.len() + 1) as u64;
        make_ph(PT_INTERP, PF_R, interp_off, code_vaddr + 0x100, ilen, ilen);
    }
    if with_tls {
        make_ph(PT_TLS, PF_R, code_off, code_vaddr + 0x10, 4, 32);
    }

    let mut img = vec![0u8; 0x2000];
    img[0..4].copy_from_slice(&ELFMAG);
    img[4] = ELFCLASS64;
    img[5] = ELFDATA2LSB;
    img[6] = EV_CURRENT;
    img[16..18].copy_from_slice(&e_type.to_le_bytes());
    img[18..20].copy_from_slice(&e_machine.to_le_bytes());
    img[20..24].copy_from_slice(&1u32.to_le_bytes());
    img[24..32].copy_from_slice(&entry.to_le_bytes());
    img[32..40].copy_from_slice(&64u64.to_le_bytes());
    img[52..54].copy_from_slice(&64u16.to_le_bytes());
    img[54..56].copy_from_slice(&56u16.to_le_bytes());
    img[56..58].copy_from_slice(&(phdrs.len() as u16).to_le_bytes());

    for (i, ph) in phdrs.iter().enumerate() {
        let pos = 64 + i * 56;
        img[pos..pos + 56].copy_from_slice(ph);
    }
    img[code_off as usize..code_off as usize + 4].copy_from_slice(&code_bytes);
    if let Some(ip) = interp {
        img[interp_off as usize..interp_off as usize + ip.len()].copy_from_slice(ip.as_bytes());
        img[interp_off as usize + ip.len()] = 0;
    }
    img
}

#[test]
fn test_elf_loader_dynamic_pie_interp_tls_vdso_sv39_and_shebang() {
    // 1. Shebang parsing.
    assert_eq!(
        parse_shebang(b"#!/bin/sh\necho ok\n"),
        Some((String::from("/bin/sh"), None))
    );
    assert_eq!(
        parse_shebang(b"#!/usr/bin/env -S busybox\n"),
        Some((String::from("/usr/bin/env"), Some(String::from("-S busybox"))))
    );
    assert_eq!(parse_shebang(b"\x7fELF..."), None);

    // 2. Register a synthetic vDSO ELF blob so AT_SYSINFO_EHDR is populated.
    static FAKE_VDSO: [u8; 64] = *b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0\
        \x03\0\x3e\0\x01\0\0\0\0\0\0\0\0\0\0\0\
        \0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\
        \0\0\0\0\x40\0\x38\0\0\0\0\0\0\0\0\0";
    register_vdso_image(&FAKE_VDSO);

    // 3. Dynamic PIE binary on x86_64 with PT_INTERP + PT_TLS!
    let main_elf = build_synthetic_elf(
        ET_DYN,
        EM_X86_64,
        0x1000,
        0x0,
        Some("/lib/ld-musl-x86_64.so.1"),
        true,
    );
    let interp_elf = build_synthetic_elf(ET_DYN, EM_X86_64, 0x2000, 0x0, None, false);

    let mut mem = MockImageWriter::new();
    let argv = vec![String::from("/bin/app"), String::from("--smoke")];
    let envp = vec![String::from("PATH=/bin"), String::from("R20_MODE=smoke")];

    let loaded = load_elf_image(
        ArchKind::X86_64,
        "/bin/app",
        &main_elf,
        &argv,
        &envp,
        &mut mem,
        |interp_path| {
            assert_eq!(interp_path, "/lib/ld-musl-x86_64.so.1");
            Ok(interp_elf.clone())
        },
    )
    .expect("dynamic ELF load");

    let layout = UserLayout::for_arch(ArchKind::X86_64);
    // Entry must jump to dynamic linker, while AT_ENTRY points to PIE main!
    assert_eq!(loaded.entry.as_u64(), layout.interp_base + 0x2000);
    assert_eq!(loaded.main_entry.as_u64(), layout.pie_base + 0x1000);
    assert_eq!(loaded.interp_base.as_u64(), layout.interp_base);
    assert_eq!(loaded.vdso_base.as_u64(), layout.vdso_base);
    assert_eq!(loaded.sp.as_u64() & 15, 0, "initial SP must be 16-byte aligned");
    assert!(loaded.tls.is_some());
    assert_eq!(loaded.tls.unwrap().memsz, 32);

    // Verify mapped code bytes and final RX permissions.
    let mut code_check = [0u8; 4];
    mem.read_bytes(layout.pie_base, &mut code_check);
    assert_eq!(code_check, [0x90, 0xC3, 0xCC, 0x90]);
    assert_eq!(
        mem.pages.get(&layout.pie_base).unwrap().1,
        MmapProt::READ | MmapProt::EXEC
    );

    // Walk initial user stack from `loaded.sp` and verify argc/argv/envp/auxv!
    let mut sp = loaded.sp.as_u64();
    let argc = mem.read_u64(sp);
    assert_eq!(argc, 2);
    sp += 8;
    let argv0 = mem.read_cstr(mem.read_u64(sp));
    let argv1 = mem.read_cstr(mem.read_u64(sp + 8));
    assert_eq!(argv0, "/bin/app");
    assert_eq!(argv1, "--smoke");
    assert_eq!(mem.read_u64(sp + 16), 0); // argv NULL terminator
    sp += 24;

    let env0 = mem.read_cstr(mem.read_u64(sp));
    let env1 = mem.read_cstr(mem.read_u64(sp + 8));
    assert_eq!(env0, "PATH=/bin");
    assert_eq!(env1, "R20_MODE=smoke");
    assert_eq!(mem.read_u64(sp + 16), 0); // envp NULL terminator
    sp += 24;

    let mut aux_map = BTreeMap::new();
    loop {
        let k = mem.read_u64(sp);
        let v = mem.read_u64(sp + 8);
        sp += 16;
        if k == AT_NULL {
            break;
        }
        aux_map.insert(k, v);
    }
    assert_eq!(aux_map[&AT_PAGESZ], 4096);
    assert_eq!(aux_map[&AT_ENTRY], layout.pie_base + 0x1000);
    assert_eq!(aux_map[&AT_BASE], layout.interp_base);
    assert_eq!(aux_map[&AT_PHENT], 56);
    assert_eq!(aux_map[&AT_PHNUM], 4);
    assert_eq!(aux_map[&AT_PHDR], layout.pie_base + 64);
    assert_eq!(aux_map[&AT_SYSINFO_EHDR], layout.vdso_base);
    assert_eq!(mem.read_cstr(aux_map[&AT_EXECFN]), "/bin/app");
    assert_ne!(aux_map[&AT_RANDOM], 0);

    // 4. Static RISC-V 64 ELF must stay strictly inside Sv39 lower half (< 0x40_0000_0000)!
    let rv_elf = build_synthetic_elf(ET_EXEC, EM_RISCV, 0x0040_0000, 0x0040_0000, None, false);
    let mut rv_mem = MockImageWriter::new();
    let rv_loaded = load_elf_image(
        ArchKind::Riscv64,
        "/bin/r20-probe",
        &rv_elf,
        &[String::from("/bin/r20-probe")],
        &[],
        &mut rv_mem,
        |_| Err(Errno::ENOENT),
    )
    .expect("riscv64 Sv39 ELF load");
    assert_eq!(rv_loaded.entry.as_u64(), 0x0040_0000);
    assert_eq!(rv_loaded.sp.as_u64() & 15, 0);
    assert!(
        rv_loaded.sp.as_u64() < 0x0000_0040_0000_0000,
        "RISC-V Sv39 stack must be < 256 GiB"
    );

    // 5. Wrong architecture machine type is rejected with ENOEXEC.
    let arm_elf = build_synthetic_elf(ET_EXEC, EM_AARCH64, 0x0040_0000, 0x0040_0000, None, false);
    let mut bad_mem = MockImageWriter::new();
    assert_eq!(
        load_elf_image(
            ArchKind::X86_64,
            "/bin/arm",
            &arm_elf,
            &[],
            &[],
            &mut bad_mem,
            |_| Err(Errno::ENOENT),
        )
        .unwrap_err(),
        Errno::ENOEXEC
    );
}

#[test]
fn test_io_uring_shared_rings_ops_link_fixed_and_register() {
    let _g = lock_test();
    let mut params = IoUringParams::default();
    let ring_fd = call_x86(
        nr_x86_64::NR_IO_URING_SETUP,
        [16, &mut params as *mut _ as usize, 0, 0, 0, 0],
    ) as i32;
    assert!(ring_fd >= 3);
    assert_eq!(params.sq_entries, 16);
    assert_eq!(params.cq_entries, 32);
    assert_ne!(params.features & IORING_FEAT_SINGLE_MMAP, 0);

    // Retrieve IoUringInstance to verify mmap_frame + direct shared ring access.
    let ring_file = current_process().fd_table.lock().get_file(ring_fd).unwrap();
    assert!(ring_file.mmap_frame(IORING_OFF_SQ_RING / PAGE_SIZE as u64).is_ok());
    assert!(ring_file.mmap_frame(IORING_OFF_CQ_RING / PAGE_SIZE as u64).is_ok());
    assert!(ring_file.mmap_frame(IORING_OFF_SQES / PAGE_SIZE as u64).is_ok());

    let ring = ring_file.as_any().downcast_ref::<IoUringInstance>().unwrap();
    let ring_base = ring.ring_base_ptr();
    let sqes_base = ring.sqes_base_ptr() as *mut IoUringSqe;

    // Create pipe for READ/WRITE/POLL_ADD + eventfd for completion notifications.
    let mut pipefds = [-1i32; 2];
    assert_eq!(
        call_x86(nr_x86_64::NR_PIPE2, [pipefds.as_mut_ptr() as usize, 0, 0, 0, 0, 0]),
        0
    );
    let efd = call_x86(
        nr_x86_64::NR_EVENTFD2,
        [0, EFD_NONBLOCK as usize, 0, 0, 0, 0],
    ) as i32;

    // Register eventfd, fixed buffer, fixed file, and probe supported opcodes!
    assert_eq!(
        call_x86(
            nr_x86_64::NR_IO_URING_REGISTER,
            [
                ring_fd as usize,
                IORING_REGISTER_EVENTFD as usize,
                &efd as *const i32 as usize,
                1,
                0,
                0
            ]
        ),
        0
    );

    let mut fixed_buf = [0u8; 64];
    fixed_buf[..11].copy_from_slice(b"URING_FIXED");
    let reg_iov = IoVec {
        iov_base: fixed_buf.as_mut_ptr() as u64,
        iov_len: fixed_buf.len() as u64,
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_IO_URING_REGISTER,
            [
                ring_fd as usize,
                IORING_REGISTER_BUFFERS as usize,
                &reg_iov as *const _ as usize,
                1,
                0,
                0
            ]
        ),
        0
    );

    let reg_files = [pipefds[0], pipefds[1]];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_IO_URING_REGISTER,
            [
                ring_fd as usize,
                IORING_REGISTER_FILES as usize,
                reg_files.as_ptr() as usize,
                2,
                0,
                0
            ]
        ),
        0
    );

    // Probe supported opcodes.
    let mut probe_buf = vec![0u8; size_of::<IoUringProbeHeader>() + 32 * size_of::<IoUringProbeOp>()];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_IO_URING_REGISTER,
            [
                ring_fd as usize,
                IORING_REGISTER_PROBE as usize,
                probe_buf.as_mut_ptr() as usize,
                32,
                0,
                0
            ]
        ),
        0
    );
    let nop_op = pod_from_bytes::<IoUringProbeOp>(&probe_buf[size_of::<IoUringProbeHeader>()..]).unwrap();
    assert_ne!(nop_op.flags & IO_URING_OP_SUPPORTED, 0);

    // Queue 6 SQEs directly into the shared ring:
    // 0: NOP
    // 1: WRITE_FIXED (fixed file 1 = pipe write end, fixed buf 0 -> "URING_FIXED")
    // 2: POLL_ADD (pipe read end POLLIN -> immediately ready)
    // 3: READ_FIXED (fixed file 0 = pipe read end -> into fixed_buf[32..43])
    // 4: FSYNC (pipe read end -> Ok(0))
    // 5: WRITE to bad FD (-1) with IOSQE_IO_LINK
    // 6: NOP linked after SQE 5 -> must complete with -ECANCELED!
    let mut sqes = [empty_sqe(); 7];
    sqes[0].opcode = IORING_OP_NOP;
    sqes[0].user_data = 100;

    sqes[1].opcode = IORING_OP_WRITE_FIXED;
    sqes[1].flags = IOSQE_FIXED_FILE;
    sqes[1].fd = 1;
    sqes[1].addr = fixed_buf.as_ptr() as u64;
    sqes[1].len = 11;
    sqes[1].buf_index = 0;
    sqes[1].user_data = 101;

    sqes[2].opcode = IORING_OP_POLL_ADD;
    sqes[2].fd = pipefds[0];
    sqes[2].op_flags = PollEvents::POLLIN.bits();
    sqes[2].user_data = 102;

    sqes[3].opcode = IORING_OP_READ_FIXED;
    sqes[3].flags = IOSQE_FIXED_FILE;
    sqes[3].fd = 0;
    sqes[3].addr = unsafe { fixed_buf.as_mut_ptr().add(32) } as u64;
    sqes[3].len = 11;
    sqes[3].buf_index = 0;
    sqes[3].user_data = 103;

    sqes[4].opcode = IORING_OP_FSYNC;
    sqes[4].fd = pipefds[0];
    sqes[4].user_data = 104;

    sqes[5].opcode = IORING_OP_WRITE;
    sqes[5].flags = IOSQE_IO_LINK;
    sqes[5].fd = 9999; // invalid FD -> EBADF
    sqes[5].addr = fixed_buf.as_ptr() as u64;
    sqes[5].len = 4;
    sqes[5].user_data = 105;

    sqes[6].opcode = IORING_OP_NOP;
    sqes[6].user_data = 106;

    // Write SQEs & advance shared `sq_tail`.
    unsafe {
        for (i, sqe) in sqes.iter().enumerate() {
            core::ptr::write(sqes_base.add(i), *sqe);
        }
        let sq_tail = &*(ring_base.add(params.sq_off.tail as usize) as *const AtomicU32);
        sq_tail.store(7, Ordering::Release);
    }

    let submitted = call_x86(
        nr_x86_64::NR_IO_URING_ENTER,
        [ring_fd as usize, 7, 7, IORING_ENTER_GETEVENTS as usize, 0, 0],
    );
    assert_eq!(submitted, 7);

    // Verify CQEs from shared CQ ring!
    let cqes_ptr = unsafe { ring_base.add(params.cq_off.cqes as usize) as *const IoUringCqe };
    let cq_tail = unsafe {
        (*(ring_base.add(params.cq_off.tail as usize) as *const AtomicU32)).load(Ordering::Acquire)
    };
    assert_eq!(cq_tail, 7);

    let read_cqe = |idx: usize| unsafe { core::ptr::read(cqes_ptr.add(idx)) };
    assert_eq!((read_cqe(0).user_data, read_cqe(0).res), (100, 0));
    assert_eq!((read_cqe(1).user_data, read_cqe(1).res), (101, 11));
    assert_eq!(read_cqe(2).user_data, 102);
    assert_ne!(read_cqe(2).res as u32 & PollEvents::POLLIN.bits(), 0);
    assert_eq!((read_cqe(3).user_data, read_cqe(3).res), (103, 11));
    assert_eq!(&fixed_buf[32..43], b"URING_FIXED");
    assert_eq!((read_cqe(4).user_data, read_cqe(4).res), (104, 0));
    assert_eq!(
        (read_cqe(5).user_data, read_cqe(5).res),
        (105, Errno::EBADF.to_isize() as i32)
    );
    assert_eq!(
        (read_cqe(6).user_data, read_cqe(6).res),
        (106, Errno::ECANCELED.to_isize() as i32)
    );

    // Verify registered eventfd received completion notifications!
    let mut efd_cnt = 0u64;
    assert_eq!(
        call_x86(nr_x86_64::NR_READ, [efd as usize, &mut efd_cnt as *mut u64 as usize, 8, 0, 0, 0]),
        8
    );
    assert_eq!(efd_cnt, 7);

    // Also test non-fixed IORING_OP_WRITE + IORING_OP_READ directly on pipefds.
    let msg_rw = b"DIRECT_URING";
    let mut rx_rw = [0u8; 16];
    let mut w_sqe = empty_sqe();
    w_sqe.opcode = IORING_OP_WRITE;
    w_sqe.fd = pipefds[1];
    w_sqe.addr = msg_rw.as_ptr() as u64;
    w_sqe.len = msg_rw.len() as u32;
    w_sqe.off = u64::MAX;
    w_sqe.user_data = 198;

    let mut r_sqe = empty_sqe();
    r_sqe.opcode = IORING_OP_READ;
    r_sqe.fd = pipefds[0];
    r_sqe.addr = rx_rw.as_mut_ptr() as u64;
    r_sqe.len = msg_rw.len() as u32;
    r_sqe.off = u64::MAX;
    r_sqe.user_data = 199;

    // Test IORING_OP_CLOSE on pipefds[1] via io_uring!
    let mut close_sqe = empty_sqe();
    close_sqe.opcode = IORING_OP_CLOSE;
    close_sqe.fd = pipefds[1];
    close_sqe.user_data = 200;
    unsafe {
        core::ptr::write(sqes_base.add(7), w_sqe);
        core::ptr::write(sqes_base.add(8), r_sqe);
        core::ptr::write(sqes_base.add(9), close_sqe);
        let sq_tail = &*(ring_base.add(params.sq_off.tail as usize) as *const AtomicU32);
        sq_tail.store(10, Ordering::Release);
    }
    assert_eq!(
        call_x86(
            nr_x86_64::NR_IO_URING_ENTER,
            [ring_fd as usize, 3, 3, IORING_ENTER_GETEVENTS as usize, 0, 0]
        ),
        3
    );
    assert_eq!((read_cqe(7).user_data, read_cqe(7).res), (198, 12));
    assert_eq!((read_cqe(8).user_data, read_cqe(8).res), (199, 12));
    assert_eq!(&rx_rw[..12], b"DIRECT_URING");
    assert_eq!((read_cqe(9).user_data, read_cqe(9).res), (200, 0));

    // Confirm pipefds[1] is now closed (EBADF).
    assert_eq!(
        call_x86(nr_x86_64::NR_CLOSE, [pipefds[1] as usize, 0, 0, 0, 0, 0]),
        Errno::EBADF.to_isize()
    );
    for fd in [pipefds[0], efd, ring_fd] {
        assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd as usize, 0, 0, 0, 0, 0]), 0);
    }
}

#[test]
fn test_usercopy_bounds_and_signal_altstack_and_sigreturn() {
    let _g = lock_test();
    // User pointer validation rejects NULL, kernel-high addresses, and u64::MAX wraparound.
    assert_eq!(validate_user_range(VirtAddr::ZERO, 1), Err(Errno::EFAULT));
    assert_eq!(
        validate_user_range(VirtAddr::new(0xFFFF_8000_0000_1000), 16),
        Err(Errno::EFAULT)
    );
    assert_eq!(
        validate_user_range(VirtAddr::new(u64::MAX - 4), 16),
        Err(Errno::EFAULT)
    );
    let mut tmp = [0u8; 8];
    assert_eq!(copy_from_user(&mut tmp, VirtAddr::ZERO), Err(Errno::EFAULT));
    assert_eq!(copy_to_user(VirtAddr::new(0xFFFF_8000_0000_0000), &tmp), Err(Errno::EFAULT));

    // sigaltstack rejects undersized stack with ENOMEM, accepts valid stack, and reads it back.
    let small = SigAltStack {
        ss_sp: 0x2000_0000,
        ss_flags: 0,
        _pad: 0,
        ss_size: 512,
    };
    assert_eq!(
        call_x86(nr_x86_64::NR_SIGALTSTACK, [&small as *const _ as usize, 0, 0, 0, 0, 0]),
        Errno::ENOMEM.to_isize()
    );
    let valid = SigAltStack {
        ss_sp: 0x2000_0000,
        ss_flags: 0,
        _pad: 0,
        ss_size: 8192,
    };
    let mut old = SigAltStack::default();
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SIGALTSTACK,
            [&valid as *const _ as usize, &mut old as *mut _ as usize, 0, 0, 0, 0]
        ),
        0
    );
    let mut readback = SigAltStack::default();
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SIGALTSTACK,
            [0, &mut readback as *mut _ as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert_eq!(readback.ss_sp, 0x2000_0000);
    assert_eq!(readback.ss_size, 8192);

    // rt_sigreturn restores pushed signal frame registers accurately.
    let orig = TrapRegs {
        ret: 0x1234,
        ip: 0x0040_1234,
        sp: 0x7FFF_1000,
        tls: 0x7000_8000,
        flags: 0x202,
        is_user: true,
        ..Default::default()
    };
    crate::syscall::signal::push_saved_sigframe(SavedSigFrame {
        regs: orig,
        old_mask: SignalSet::empty(),
    });
    let mut sig_frame = TrapRegs {
        syscall_nr: nr_x86_64::NR_RT_SIGRETURN,
        ip: 0x0040_9999,
        sp: 0x7FFF_0000,
        is_user: true,
        ..Default::default()
    };
    dispatch_for_arch(ArchKind::X86_64, &mut sig_frame);
    assert_eq!(sig_frame.ip(), orig.ip);
    assert_eq!(sig_frame.sp(), orig.sp);
    assert_eq!(sig_frame.ret(), orig.ret);
    assert_eq!(sig_frame.tls(), orig.tls);
}

#[test]
fn test_fstat_statx_getdents64_and_madvise_thp() {
    let _g = lock_test();
    use r20_core::vfs_iface::{Dirent, DT_DIR, DT_REG};

    // Create a memfd and check fstat on BOTH x86_64 (144B) and aarch64 (128B) + statx (256B)!
    let name = b"stat_test\0";
    let mfd = call_x86(nr_x86_64::NR_MEMFD_CREATE, [name.as_ptr() as usize, 0, 0, 0, 0, 0]) as i32;
    assert_eq!(call_x86(nr_x86_64::NR_WRITE, [mfd as usize, b"hello!".as_ptr() as usize, 6, 0, 0, 0]), 6);

    let mut st_x86 = StatX86_64::default();
    assert_eq!(
        call_x86(nr_x86_64::NR_FSTAT, [mfd as usize, &mut st_x86 as *mut _ as usize, 0, 0, 0, 0]),
        0
    );
    assert_eq!(st_x86.st_size, 6);
    assert!(FileMode::new(st_x86.st_mode).is_reg());

    let mut st_arm = StatGeneric64::default();
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_FSTAT,
            [mfd as usize, &mut st_arm as *mut _ as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert_eq!(st_arm.st_size, 6);
    assert!(FileMode::new(st_arm.st_mode).is_reg());

    let empty = b"\0";
    let mut sx = Statx::default();
    assert_eq!(
        call_generic(
            ArchKind::Loongarch64,
            nr_generic::NR_STATX,
            [
                mfd as usize,
                empty.as_ptr() as usize,
                crate::types::AT_EMPTY_PATH as usize,
                crate::types::STATX_BASIC_STATS as usize,
                &mut sx as *mut _ as usize,
                0
            ]
        ),
        0
    );
    assert_eq!(sx.stx_size, 6);
    assert_eq!(sx.stx_mode as u32, st_x86.st_mode);

    // Mock directory FileOps to test getdents64 cursor progression and EOF (0).
    struct MockDir;
    impl FileOps for MockDir {
        fn read(&self, _: &mut [u8]) -> SysResult<usize> { Err(Errno::EISDIR) }
        fn write(&self, _: &[u8]) -> SysResult<usize> { Err(Errno::EBADF) }
        fn stat(&self) -> SysResult<KStat> {
            Ok(KStat { st_mode: FileMode::dir(0o755).bits(), ..Default::default() })
        }
        fn readdir(&self) -> SysResult<Vec<Dirent>> {
            Ok(vec![
                Dirent { ino: 1, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 2, file_type: DT_REG, name: String::from("r20-probe") },
            ])
        }
        fn as_any(&self) -> &dyn Any { self }
    }
    let dfd = current_process()
        .fd_table
        .lock()
        .alloc(Arc::new(MockDir), false, Some(Arc::from("/bin")))
        .unwrap();
    let mut dbuf = [0u8; 32]; // Small buffer -> forces pagination across 2 calls!
    let n1 = call_x86(nr_x86_64::NR_GETDENTS64, [dfd as usize, dbuf.as_mut_ptr() as usize, dbuf.len(), 0, 0, 0]);
    assert_eq!(n1, 24); // "." fits in 24 bytes
    let n2 = call_x86(nr_x86_64::NR_GETDENTS64, [dfd as usize, dbuf.as_mut_ptr() as usize, dbuf.len(), 0, 0, 0]);
    assert_eq!(n2, 32); // "r20-probe" fits in 32 bytes
    let n3 = call_x86(nr_x86_64::NR_GETDENTS64, [dfd as usize, dbuf.as_mut_ptr() as usize, dbuf.len(), 0, 0, 0]);
    assert_eq!(n3, 0); // EOF!

    // madvise validates MADV_HUGEPAGE / MADV_NOHUGEPAGE and rejects unknown advice.
    assert_eq!(
        call_x86(
            nr_x86_64::NR_MADVISE,
            [0x1000_0000, 2 * 1024 * 1024, crate::types::MADV_HUGEPAGE as usize, 0, 0, 0]
        ),
        0
    );
    assert_eq!(
        call_x86(
            nr_x86_64::NR_MADVISE,
            [0x1000_0000, 2 * 1024 * 1024, crate::types::MADV_NOHUGEPAGE as usize, 0, 0, 0]
        ),
        0
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_MADVISE, [0x1000_0000, 4096, 9999, 0, 0, 0]),
        Errno::EINVAL.to_isize()
    );

    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [mfd as usize, 0, 0, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [dfd as usize, 0, 0, 0, 0, 0]), 0);
}

#[test]
fn test_audit_66_and_phase2_67_regressions() {
    let _g = lock_test();

    // 1. UserLayout stays strictly below r20-mm's 0x3F_0000_0000 across ALL 4 arches
    //    and stays clear of DEFAULT_MMAP_BASE = 0x20_0000_0000.
    for arch in [
        ArchKind::X86_64,
        ArchKind::Aarch64,
        ArchKind::Riscv64,
        ArchKind::Loongarch64,
    ] {
        let layout = UserLayout::for_arch(arch);
        assert!(layout.stack_top < 0x0000_003F_0000_0000);
        assert!(layout.vdso_base < 0x0000_003F_0000_0000);
        assert!(layout.pie_base < 0x0000_0020_0000_0000);
        assert!(layout.interp_base > 0x0000_0020_0000_0000 && layout.interp_base < layout.stack_top);
    }

    // 2. KSigActionGeneric is exact 24B (riscv64/loongarch64) vs KSigActionRestorer 32B (x86_64/aarch64).
    assert_eq!(size_of::<crate::types::KSigActionGeneric>(), 24);
    assert_eq!(size_of::<crate::types::KSigActionRestorer>(), 32);

    // 3. `parse_cmsg_rights` rejects wrapping `off + cmsg_len` cleanly without panicking!
    let shared_q = Arc::new(SpinLock::new(Vec::new()));
    let sock: Arc<dyn SocketOps> = Arc::new(MockUnixPair { queue: shared_q });
    let sfd = current_process()
        .fd_table
        .lock()
        .alloc(SocketFdAdapter::new(sock), false, None)
        .unwrap();
    // Craft 2 cmsgs: first valid 16B header (0 FDs), second with cmsg_len = u64::MAX - 8 (wraps!).
    let mut bad_ctrl = [0u8; 32];
    let h1 = CmsgHdr {
        cmsg_len: 16,
        cmsg_level: SOL_SOCKET,
        cmsg_type: SCM_RIGHTS,
    };
    let h2 = CmsgHdr {
        cmsg_len: u64::MAX - 8,
        cmsg_level: SOL_SOCKET,
        cmsg_type: SCM_RIGHTS,
    };
    bad_ctrl[0..16].copy_from_slice(pod_as_bytes(&h1));
    bad_ctrl[16..32].copy_from_slice(pod_as_bytes(&h2));
    let body = b"A";
    let iv = IoVec {
        iov_base: body.as_ptr() as u64,
        iov_len: 1,
    };
    let bad_msg = MsgHdr {
        msg_iov: &iv as *const _ as u64,
        msg_iovlen: 1,
        msg_control: bad_ctrl.as_ptr() as u64,
        msg_controllen: 32,
        ..Default::default()
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SENDMSG,
            [sfd as usize, &bad_msg as *const _ as usize, 0, 0, 0, 0]
        ),
        Errno::EINVAL.to_isize()
    );
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [sfd as usize, 0, 0, 0, 0, 0]), 0);

    // 4. `sys_mincore` rejects kernel-high addresses with EFAULT before probing.
    let mut vec_out = [0u8; 4];
    assert_eq!(
        call_x86(
            nr_x86_64::NR_MINCORE,
            [0xFFFF_8000_0000_0000, 4096, vec_out.as_mut_ptr() as usize, 0, 0, 0]
        ),
        Errno::EFAULT.to_isize()
    );

    // 5. `sys_clone3` rejects non-zero low byte of `flags` or `exit_signal > 64` with EINVAL.
    let bad_c3_flags = crate::types::Clone3Args {
        flags: 17, // CSIGNAL in flags is invalid for clone3!
        ..Default::default()
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_CLONE3,
            [&bad_c3_flags as *const _ as usize, 64, 0, 0, 0, 0]
        ),
        Errno::EINVAL.to_isize()
    );
    let bad_c3_sig = crate::types::Clone3Args {
        flags: 0,
        exit_signal: 65,
        ..Default::default()
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_CLONE3,
            [&bad_c3_sig as *const _ as usize, 64, 0, 0, 0, 0]
        ),
        Errno::EINVAL.to_isize()
    );

    // 6. AArch64 `pipe2` translates AArch64 `O_DIRECT` (0o200000) cleanly instead of rejecting!
    let mut arm_p = [-1i32; 2];
    let arm64_o_direct = 0o0200000usize;
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_PIPE2,
            [arm_p.as_mut_ptr() as usize, arm64_o_direct, 0, 0, 0, 0]
        ),
        0
    );
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [arm_p[0] as usize, 0, 0, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [arm_p[1] as usize, 0, 0, 0, 0, 0]), 0);

    // 7. `cleanup_thread` preserves shared process FdTable when leader thread exits, while
    //    `register_cloned_process` does not overwrite an already-initialized child context.
    let p_ctx = crate::process::process_for_pid(777);
    let mfd = crate::process::AbiMemFd::new("shared", 0);
    let fd_num = p_ctx.fd_table.lock().alloc(mfd, false, None).unwrap();
    crate::process::cleanup_thread(777, 777);
    assert!(crate::process::process_for_pid(777).fd_table.lock().get(fd_num).is_some());

    // Simulate child already inheriting context and opening an extra FD before parent registers.
    crate::process::begin_clone(777, r20_core::sched_iface::CloneFlags::default());
    let child_ctx = crate::process::ProcessContext::fork_from(
        &p_ctx,
        778,
        r20_core::sched_iface::CloneFlags::default(),
    );
    let extra_fd = child_ctx
        .fd_table
        .lock()
        .alloc(crate::process::AbiMemFd::new("child_only", 0), false, None)
        .unwrap();
    // Insert child directly, then call register_cloned_process -> must NOT clobber `extra_fd`.
    let _ = crate::process::process_for_pid(778);
    let _ = crate::process::process_for_pid(778)
        .fd_table
        .lock()
        .insert_at(
            extra_fd,
            crate::process::FdEntry {
                file: crate::process::AbiMemFd::new("child_only", 0),
                cloexec: false,
                path: None,
                dir_offset: 0,
            },
        );
    crate::process::register_cloned_process(
        777,
        778,
        r20_core::sched_iface::CloneFlags::default(),
    );
    crate::process::end_clone(777);
    assert!(crate::process::process_for_pid(778).fd_table.lock().get(extra_fd).is_some());
    crate::process::unregister_process(777);
    crate::process::unregister_process(778);

    // 8. `r20_abi::init` registers `KernelServices::fd_{get,insert,close}` + `dispatch_sigreturn` + `resolve_vdso_data_pa`.
    crate::init(&r20_core::hal::BootInfo::empty(ArchKind::X86_64));
    let inserted = r20_core::services::KernelServices::fd_insert(
        crate::process::AbiMemFd::new("prime_fd", 0),
        true,
    )
    .expect("fd_insert hook registered")
    .unwrap();
    assert!(r20_core::services::KernelServices::fd_get(inserted)
        .expect("fd_get hook registered")
        .is_some());
    assert!(r20_core::services::KernelServices::fd_close(inserted)
        .expect("fd_close hook registered")
        .is_ok());

    crate::elf_loader::register_vdso_data_pa(r20_core::addr::PhysAddr::new(0x0212_3000));
    assert_eq!(
        crate::elf_loader::resolve_vdso_data_pa(0xFFFF_8000_0000_0000),
        r20_core::addr::PhysAddr::new(0x0212_3000)
    );
}

struct CountingBlockDev {
    flushes: core::sync::atomic::AtomicUsize,
}

impl r20_core::dev_iface::BlockDevice for CountingBlockDev {
    fn read_blocks(&self, _lba: u64, _buf: &mut [u8]) -> SysResult<usize> {
        Ok(0)
    }
    fn write_blocks(&self, _lba: u64, _buf: &[u8]) -> SysResult<usize> {
        Ok(0)
    }
    fn flush(&self) -> SysResult<()> {
        self.flushes.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    fn block_size(&self) -> usize {
        512
    }
    fn num_blocks(&self) -> u64 {
        64
    }
    fn name(&self) -> &str {
        "mock-sync-blk"
    }
}

#[test]
fn test_phase3_zero_copy_pipe_splice_tee_creds_and_sync() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());

    // 1. Zero-copy 32 KiB page-chunk pipe-to-pipe splice & tee round-trip.
    let mut p1 = [-1i32; 2];
    let mut p2 = [-1i32; 2];
    assert_eq!(
        call_x86(nr_x86_64::NR_PIPE2, [p1.as_mut_ptr() as usize, 0, 0, 0, 0, 0]),
        0
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_PIPE2, [p2.as_mut_ptr() as usize, 0, 0, 0, 0, 0]),
        0
    );

    let mut payload = vec![0u8; 32 * 1024];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 31 + 7) & 0xff) as u8;
    }
    for chunk in payload.chunks(4096) {
        assert_eq!(
            call_x86(nr_x86_64::NR_WRITE, [p1[1] as usize, chunk.as_ptr() as usize, chunk.len(), 0, 0, 0]),
            4096
        );
    }

    // Bounce 32 KiB p1 -> p2 -> p1 4 times via zero-copy `splice`.
    for _ in 0..4 {
        assert_eq!(
            call_x86(nr_x86_64::NR_SPLICE, [p1[0] as usize, 0, p2[1] as usize, 0, 32 * 1024, 0]),
            (32 * 1024) as isize
        );
        assert_eq!(
            call_x86(nr_x86_64::NR_SPLICE, [p2[0] as usize, 0, p1[1] as usize, 0, 32 * 1024, 0]),
            (32 * 1024) as isize
        );
    }

    // Zero-copy `tee` duplicates 8 KiB from p1 into p2 without consuming p1.
    assert_eq!(
        call_x86(nr_x86_64::NR_TEE, [p1[0] as usize, p2[1] as usize, 8192, 0, 0, 0]),
        8192
    );
    let mut tee_out = vec![0u8; 8192];
    let mut got = 0usize;
    while got < 8192 {
        let n = call_x86(
            nr_x86_64::NR_READ,
            [p2[0] as usize, unsafe { tee_out.as_mut_ptr().add(got) } as usize, 8192 - got, 0, 0, 0],
        );
        assert!(n > 0);
        got += n as usize;
    }
    assert_eq!(&tee_out[..], &payload[..8192]);

    // Original 32 KiB must remain intact in p1!
    let mut out = vec![0u8; 32 * 1024];
    got = 0;
    while got < out.len() {
        let n = call_x86(
            nr_x86_64::NR_READ,
            [p1[0] as usize, unsafe { out.as_mut_ptr().add(got) } as usize, out.len() - got, 0, 0, 0],
        );
        assert!(n > 0);
        got += n as usize;
    }
    assert_eq!(out, payload);

    for fd in [p1[0], p1[1], p2[0], p2[1]] {
        assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd as usize, 0, 0, 0, 0, 0]), 0);
    }

    // 2. FdTable O(1) fast array (< 32) + overflow (>= 32) + get_two_files + close_range.
    let mut tbl = crate::process::FdTable::with_stdio();
    let f_hi = crate::process::AbiMemFd::new("overflow", 0);
    tbl.insert_at(
        40,
        crate::process::FdEntry {
            file: f_hi,
            cloexec: false,
            path: None,
            dir_offset: 0,
        },
    )
    .unwrap();
    let (a, b) = tbl.get_two_files(1, 40).unwrap();
    assert_ne!(a.stat().unwrap().st_ino, b.stat().unwrap().st_ino);
    assert!(tbl.get_two_files(1, 99).is_err());
    tbl.close_range(35, 45, false);
    assert!(tbl.get(40).is_none());

    // 3. Credentials fast path (`getuid`/`getgid` -> `setuid` -> `getuid` -> restore `0`).
    assert_eq!(call_x86(nr_x86_64::NR_GETUID, [0; 6]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_GETGID, [0; 6]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_SETUID, [1000, 0, 0, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_GETUID, [0; 6]), 1000);
    assert_eq!(call_x86(nr_x86_64::NR_GETEUID, [0; 6]), 1000);
    assert_eq!(call_x86(nr_x86_64::NR_SETUID, [0, 0, 0, 0, 0, 0]), 0);

    // 4. `sys_sync` flushes registered block devices.
    let blk = Arc::new(CountingBlockDev {
        flushes: core::sync::atomic::AtomicUsize::new(0),
    });
    r20_core::services::KernelServices::register_block_device(blk.clone());
    let before = blk.flushes.load(core::sync::atomic::Ordering::SeqCst);
    assert_eq!(call_x86(nr_x86_64::NR_SYNC, [0; 6]), 0);
    assert_eq!(blk.flushes.load(core::sync::atomic::Ordering::SeqCst), before + 1);
    assert_eq!(call_generic(ArchKind::Aarch64, nr_generic::NR_SYNC, [0; 6]), 0);
    assert_eq!(blk.flushes.load(core::sync::atomic::Ordering::SeqCst), before + 2);
}

#[test]
fn test_phase3_real_4arch_dynamic_elf_interp_loading() {
    let build_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build");
    let arches = [
        ("x86_64", ArchKind::X86_64),
        ("aarch64", ArchKind::Aarch64),
        ("riscv64", ArchKind::Riscv64),
        ("loongarch64", ArchKind::Loongarch64),
    ];

    for (name, arch) in arches {
        let dyn_path = build_dir.join(alloc::format!("r20-dyn-{name}"));
        let ld_path = build_dir.join(alloc::format!("r20-ld-{name}"));
        if !dyn_path.is_file() || !ld_path.is_file() {
            panic!("missing built dynamic ELF pair for {name}: {:?} / {:?}", dyn_path, ld_path);
        }
        let dyn_bytes = std::fs::read(&dyn_path).expect("read r20-dyn");
        let ld_bytes = std::fs::read(&ld_path).expect("read r20-ld");

        let dyn_elf = r20_core::elf::Elf64File::parse(&dyn_bytes).expect("parse r20-dyn");
        let ld_elf = r20_core::elf::Elf64File::parse(&ld_bytes).expect("parse r20-ld");
        assert!(dyn_elf.is_pie(), "r20-dyn-{name} must be ET_DYN PIE");
        assert!(ld_elf.is_pie(), "r20-ld-{name} must be ET_DYN PIE");
        assert_eq!(dyn_elf.interp(), Some("/lib/r20-ld.so"));
        assert!(ld_elf.interp().is_none());

        let layout = UserLayout::for_arch(arch);
        let mut writer = MockImageWriter::new();
        let loaded = load_elf_image(
            arch,
            "/bin/r20-dyn-hello",
            &dyn_bytes,
            &[String::from("/bin/r20-dyn-hello")],
            &[String::from("PATH=/bin")],
            &mut writer,
            |interp_path| {
                assert_eq!(interp_path, "/lib/r20-ld.so");
                Ok(ld_bytes.clone())
            },
        )
        .expect("load real 4-arch dynamic ELF pair");

        assert_eq!(loaded.interp_base.as_u64(), layout.interp_base);
        assert_eq!(loaded.entry.as_u64(), layout.interp_base + ld_elf.entry());
        assert_eq!(loaded.sp.as_u64() & 15, 0);

        // Walk initial stack exactly as `/lib/r20-ld.so` does at runtime!
        let mut p = loaded.sp.as_u64();
        let argc = writer.read_u64(p);
        assert_eq!(argc, 1);
        p += (1 + argc + 1) * 8;
        while writer.read_u64(p) != 0 {
            p += 8;
        }
        p += 8;

        let mut aux_phdr = 0u64;
        let mut aux_phent = 0u64;
        let mut aux_phnum = 0u64;
        let mut aux_base = 0u64;
        let mut aux_entry = 0u64;
        loop {
            let k = writer.read_u64(p);
            let v = writer.read_u64(p + 8);
            p += 16;
            if k == AT_NULL {
                break;
            }
            match k {
                AT_PHDR => aux_phdr = v,
                AT_PHENT => aux_phent = v,
                AT_PHNUM => aux_phnum = v,
                AT_BASE => aux_base = v,
                AT_ENTRY => aux_entry = v,
                _ => {}
            }
        }
        assert_eq!(aux_base, layout.interp_base);
        assert_eq!(aux_entry, layout.pie_base + dyn_elf.entry());
        assert_eq!(aux_phent, 56);
        assert!(aux_phnum >= 5);
        assert_eq!(aux_phdr, layout.pie_base + 0x40);

        // Verify mapped PHDR table at `AT_PHDR` is readable and contains PT_INTERP (3) & PT_LOAD (1).
        let mut found_interp = false;
        let mut found_loads = 0u32;
        for i in 0..aux_phnum {
            let ph_va = aux_phdr + i * aux_phent;
            let mut tb = [0u8; 4];
            writer.read_bytes(ph_va, &mut tb);
            let p_type = u32::from_le_bytes(tb);
            if p_type == 1 {
                found_loads += 1;
            } else if p_type == 3 {
                found_interp = true;
            }
        }
        assert!(found_interp, "mapped PHDR for {name} missing PT_INTERP");
        assert!(found_loads >= 3, "mapped PHDR for {name} missing PT_LOADs");
    }
}

/// Minimal shared-inode mock file so two distinct `Arc<dyn FileOps>` open file descriptions
/// share the same `(st_dev, st_ino)` for testing real `flock(2)` mutual exclusion & auto-release.
struct SharedInodeFile {
    dev: u64,
    ino: u64,
}

impl FileOps for SharedInodeFile {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Ok(0)
    }
    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: self.dev,
            st_ino: self.ino,
            st_mode: FileMode::reg(0o644).bits(),
            st_nlink: 1,
            ..Default::default()
        })
    }
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

/// Minimal socket stub returning explicit `peer_cred()` for testing `getsockopt(SO_PEERCRED)`.
struct PeerCredMockSocket {
    pid: u32,
    uid: u32,
    gid: u32,
}

impl FileOps for PeerCredMockSocket {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Ok(0)
    }
    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat::default())
    }
    fn as_socket(&self) -> Option<&dyn SocketOps> {
        Some(self)
    }
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl SocketOps for PeerCredMockSocket {
    fn bind(&self, _addr: &SocketAddr) -> SysResult<()> {
        Ok(())
    }
    fn listen(&self, _backlog: i32) -> SysResult<()> {
        Ok(())
    }
    fn accept(&self, _flags: u32) -> SysResult<(Arc<dyn SocketOps>, SocketAddr)> {
        Err(Errno::EOPNOTSUPP)
    }
    fn connect(&self, _addr: &SocketAddr) -> SysResult<()> {
        Ok(())
    }
    fn sendto(&self, buf: &[u8], _flags: u32, _dest: Option<&SocketAddr>) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn recvfrom(&self, _buf: &mut [u8], _flags: u32) -> SysResult<(usize, SocketAddr)> {
        Ok((0, SocketAddr::Unspecified))
    }
    fn sendmsg(
        &self,
        buf: &[u8],
        _dest: Option<&SocketAddr>,
        _rights: ScmRights,
        _flags: u32,
    ) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn recvmsg(
        &self,
        _buf: &mut [u8],
        _flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmRights)> {
        Ok((0, None, ScmRights::new()))
    }
    fn shutdown(&self, _how: i32) -> SysResult<()> {
        Ok(())
    }
    fn getsockname(&self) -> SysResult<SocketAddr> {
        Ok(SocketAddr::Netlink { pid: self.pid, groups: 1 })
    }
    fn getpeername(&self) -> SysResult<SocketAddr> {
        Ok(SocketAddr::Netlink { pid: 0, groups: 1 })
    }
    fn setsockopt(&self, _level: i32, _optname: i32, _val: &[u8]) -> SysResult<()> {
        Ok(())
    }
    fn getsockopt(&self, _level: i32, _optname: i32, _out: &mut [u8]) -> SysResult<usize> {
        Err(Errno::ENOPROTOOPT)
    }
    fn peer_cred(&self) -> SysResult<(u32, u32, u32)> {
        Ok((self.pid, self.uid, self.gid))
    }
}

#[test]
fn test_wayland_flock_pdeathsig_netlink_ucred_signalfd_inotify() {
    use crate::types::{
        SockAddrNl, UCred, AF_NETLINK, LOCK_EX, LOCK_NB, LOCK_SH, LOCK_UN, PR_GET_PDEATHSIG,
        PR_SET_PDEATHSIG, SO_PEERCRED,
    };
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let proc = crate::process::current_process();

    // 1. Advisory `flock(2)`: LOCK_SH coexistence, LOCK_EX mutual exclusion, auto-release on close.
    let f1: Arc<dyn FileOps> = Arc::new(SharedInodeFile { dev: 99, ino: 4242 });
    let f2: Arc<dyn FileOps> = Arc::new(SharedInodeFile { dev: 99, ino: 4242 });
    let fd1 = proc.fd_table.lock().alloc(f1, false, None).unwrap();
    let fd2 = proc.fd_table.lock().alloc(f2, false, None).unwrap();

    // Shared locks coexist across two distinct open file descriptions.
    assert_eq!(call_x86(nr_x86_64::NR_FLOCK, [fd1 as usize, (LOCK_SH | LOCK_NB) as usize, 0, 0, 0, 0]), 0);
    assert_eq!(call_generic(ArchKind::Aarch64, nr_generic::NR_FLOCK, [fd2 as usize, (LOCK_SH | LOCK_NB) as usize, 0, 0, 0, 0]), 0);
    // Exclusive upgrade on fd1 fails with EAGAIN while fd2 holds LOCK_SH.
    assert_eq!(
        call_x86(nr_x86_64::NR_FLOCK, [fd1 as usize, (LOCK_EX | LOCK_NB) as usize, 0, 0, 0, 0]),
        Errno::EAGAIN.to_isize()
    );
    // Unlock fd2 -> fd1 upgrades to LOCK_EX -> fd2 blocked -> close(fd1) auto-releases -> fd2 succeeds!
    assert_eq!(call_x86(nr_x86_64::NR_FLOCK, [fd2 as usize, LOCK_UN as usize, 0, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_FLOCK, [fd1 as usize, (LOCK_EX | LOCK_NB) as usize, 0, 0, 0, 0]), 0);
    assert_eq!(
        call_x86(nr_x86_64::NR_FLOCK, [fd2 as usize, (LOCK_EX | LOCK_NB) as usize, 0, 0, 0, 0]),
        Errno::EAGAIN.to_isize()
    );
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd1 as usize, 0, 0, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_FLOCK, [fd2 as usize, (LOCK_EX | LOCK_NB) as usize, 0, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd2 as usize, 0, 0, 0, 0, 0]), 0);

    // 2. `PR_SET_PDEATHSIG` / `PR_GET_PDEATHSIG` + parent_pid tracking on fork & parent exit.
    let mut got_sig: i32 = -1;
    assert_eq!(call_x86(nr_x86_64::NR_PRCTL, [PR_SET_PDEATHSIG as usize, 15, 0, 0, 0, 0]), 0);
    assert_eq!(
        call_generic(
            ArchKind::Riscv64,
            nr_generic::NR_PRCTL,
            [PR_GET_PDEATHSIG as usize, &mut got_sig as *mut i32 as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert_eq!(got_sig, 15);
    assert_eq!(call_x86(nr_x86_64::NR_PRCTL, [PR_SET_PDEATHSIG as usize, 0, 0, 0, 0, 0]), 0);

    let parent_ctx = crate::process::process_for_pid(810);
    crate::process::register_cloned_process(810, 811, r20_core::sched_iface::CloneFlags::default());
    let child_ctx = crate::process::process_for_pid(811);
    assert_eq!(child_ctx.parent_pid.load(core::sync::atomic::Ordering::Acquire), 810);
    child_ctx.pdeathsig.store(15, core::sync::atomic::Ordering::Release);
    drop(parent_ctx);
    crate::process::unregister_process(810);
    assert_eq!(child_ctx.parent_pid.load(core::sync::atomic::Ordering::Acquire), 0);
    crate::process::unregister_process(811);

    // 3. `AF_NETLINK` `SockAddrNl` 12B codec + `getsockopt(SOL_SOCKET, SO_PEERCRED)` 12B `UCred`.
    let nl_in = SockAddrNl {
        nl_family: AF_NETLINK,
        nl_pad: 0,
        nl_pid: 1234,
        nl_groups: 1,
    };
    let parsed_nl = crate::syscall::net::read_sockaddr(
        &nl_in as *const SockAddrNl as usize,
        size_of::<SockAddrNl>() as u32,
    )
    .unwrap();
    assert_eq!(parsed_nl, SocketAddr::Netlink { pid: 1234, groups: 1 });

    let sock_fd = proc
        .fd_table
        .lock()
        .alloc(Arc::new(PeerCredMockSocket { pid: 42, uid: 1000, gid: 1000 }), false, None)
        .unwrap();
    let mut nl_out = SockAddrNl::default();
    let mut nl_len = size_of::<SockAddrNl>() as u32;
    assert_eq!(
        call_x86(
            nr_x86_64::NR_GETSOCKNAME,
            [sock_fd as usize, &mut nl_out as *mut _ as usize, &mut nl_len as *mut _ as usize, 0, 0, 0]
        ),
        0
    );
    assert_eq!(nl_len, 12);
    assert_eq!(nl_out.nl_family, AF_NETLINK);
    assert_eq!(nl_out.nl_pid, 42);
    assert_eq!(nl_out.nl_groups, 1);

    let mut ucred = UCred::default();
    let mut ucred_len = size_of::<UCred>() as u32;
    assert_eq!(
        call_x86(
            nr_x86_64::NR_GETSOCKOPT,
            [
                sock_fd as usize,
                SOL_SOCKET as usize,
                SO_PEERCRED as usize,
                &mut ucred as *mut _ as usize,
                &mut ucred_len as *mut _ as usize,
                0,
            ]
        ),
        0
    );
    assert_eq!(ucred_len, 12);
    assert_eq!(ucred, UCred { pid: 42, uid: 1000, gid: 1000 });
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [sock_fd as usize, 0, 0, 0, 0, 0]), 0);

    // 4. Dual-arch `signalfd4` & `inotify_*` syscall dispatch (x86_64 + asm-generic).
    let mask: u64 = 1u64 << 9; // SIGUSR1
    let sfd = call_x86(
        nr_x86_64::NR_SIGNALFD4,
        [usize::MAX, &mask as *const u64 as usize, 8, (crate::signalfd::SFD_NONBLOCK | crate::signalfd::SFD_CLOEXEC) as usize, 0, 0],
    ) as i32;
    assert!(sfd >= 0);
    // Update existing signalfd via asm-generic syscall table!
    let sfd2 = call_generic(
        ArchKind::Loongarch64,
        nr_generic::NR_SIGNALFD4,
        [sfd as usize, &mask as *const u64 as usize, 8, crate::signalfd::SFD_NONBLOCK as usize, 0, 0],
    ) as i32;
    assert_eq!(sfd2, sfd);
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [sfd as usize, 0, 0, 0, 0, 0]), 0);

    let ifd = call_generic(
        ArchKind::Aarch64,
        nr_generic::NR_INOTIFY_INIT1,
        [(crate::inotify::IN_NONBLOCK | crate::inotify::IN_CLOEXEC) as usize, 0, 0, 0, 0, 0],
    ) as i32;
    assert!(ifd >= 0);
    let wpath = b"/tmp/r20_abi_sysc_watch\0";
    let wd = call_x86(
        nr_x86_64::NR_INOTIFY_ADD_WATCH,
        [ifd as usize, wpath.as_ptr() as usize, crate::inotify::IN_CREATE as usize, 0, 0, 0],
    ) as i32;
    assert!(wd >= 1);
    crate::inotify::notify_fs_event("/tmp/r20_abi_sysc_watch", "wl-0", crate::inotify::IN_CREATE);
    let mut ibuf = [0u8; 64];
    let n = call_x86(nr_x86_64::NR_READ, [ifd as usize, ibuf.as_mut_ptr() as usize, ibuf.len(), 0, 0, 0]);
    assert!(n >= 24);
    assert_eq!(
        call_generic(ArchKind::Riscv64, nr_generic::NR_INOTIFY_RM_WATCH, [ifd as usize, wd as usize, 0, 0, 0, 0]),
        0
    );
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [ifd as usize, 0, 0, 0, 0, 0]), 0);
}

// =============================================================================
// Stage 1 + Stage 2 + Stage 3 Regression Tests (#199, #208)
// =============================================================================

struct TruncAndAncillaryMockSocket {
    /// Queued `(payload, peer, ancillary)` messages.
    rx_queue: SpinLock<alloc::collections::VecDeque<(Vec<u8>, Option<SocketAddr>, r20_core::net_iface::ScmAncillary)>>,
    last_bound: SpinLock<Option<SocketAddr>>,
    last_sent_cred: SpinLock<Option<r20_core::net_iface::UCred>>,
    poll_events: SpinLock<PollEvents>,
    readable: core::sync::atomic::AtomicUsize,
}

impl TruncAndAncillaryMockSocket {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            rx_queue: SpinLock::with_rank(alloc::collections::VecDeque::new(), r20_core::sync::LockRank::File),
            last_bound: SpinLock::with_rank(None, r20_core::sync::LockRank::File),
            last_sent_cred: SpinLock::with_rank(None, r20_core::sync::LockRank::File),
            poll_events: SpinLock::with_rank(PollEvents::EMPTY, r20_core::sync::LockRank::File),
            readable: core::sync::atomic::AtomicUsize::new(0),
        })
    }
}

impl FileOps for TruncAndAncillaryMockSocket {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Ok(0)
    }
    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn poll(&self, _events: PollEvents) -> PollEvents {
        *self.poll_events.lock()
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat::default())
    }
    fn as_socket(&self) -> Option<&dyn SocketOps> {
        Some(self)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl SocketOps for TruncAndAncillaryMockSocket {
    fn bind(&self, addr: &SocketAddr) -> SysResult<()> {
        *self.last_bound.lock() = Some(addr.clone());
        Ok(())
    }
    fn listen(&self, _backlog: i32) -> SysResult<()> {
        Ok(())
    }
    fn accept(&self, _flags: u32) -> SysResult<(Arc<dyn SocketOps>, SocketAddr)> {
        Err(Errno::EOPNOTSUPP)
    }
    fn connect(&self, addr: &SocketAddr) -> SysResult<()> {
        *self.last_bound.lock() = Some(addr.clone());
        Ok(())
    }
    fn sendto(&self, buf: &[u8], _flags: u32, _dest: Option<&SocketAddr>) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn recvfrom(&self, buf: &mut [u8], flags: u32) -> SysResult<(usize, SocketAddr)> {
        let mut q = self.rx_queue.lock();
        let Some((data, peer, _)) = (if (flags & crate::types::MSG_PEEK) != 0 {
            q.front().map(|(d, p, _)| (d.clone(), p.clone(), r20_core::net_iface::ScmAncillary::new()))
        } else {
            q.pop_front()
        }) else {
            return Err(Errno::EAGAIN);
        };
        let copy_n = data.len().min(buf.len());
        buf[..copy_n].copy_from_slice(&data[..copy_n]);
        let ret_n = if (flags & crate::types::MSG_TRUNC) != 0 {
            data.len()
        } else {
            copy_n
        };
        Ok((ret_n, peer.unwrap_or(SocketAddr::Unspecified)))
    }
    fn sendmsg(
        &self,
        buf: &[u8],
        _dest: Option<&SocketAddr>,
        _rights: ScmRights,
        _flags: u32,
    ) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn recvmsg(
        &self,
        _buf: &mut [u8],
        _flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmRights)> {
        Err(Errno::EAGAIN)
    }
    fn sendmsg_ancillary(
        &self,
        data: &[u8],
        dest: Option<&SocketAddr>,
        ancillary: r20_core::net_iface::ScmAncillary,
        _flags: u32,
    ) -> SysResult<usize> {
        *self.last_sent_cred.lock() = ancillary.cred;
        self.rx_queue.lock().push_back((data.to_vec(), dest.cloned(), ancillary));
        self.readable.fetch_add(data.len(), Ordering::SeqCst);
        Ok(data.len())
    }
    fn recvmsg_ancillary(
        &self,
        buf: &mut [u8],
        flags: u32,
    ) -> SysResult<(usize, Option<SocketAddr>, r20_core::net_iface::ScmAncillary)> {
        let mut q = self.rx_queue.lock();
        let Some((data, peer, anc)) = q.pop_front() else {
            return Err(Errno::EAGAIN);
        };
        let copy_n = data.len().min(buf.len());
        buf[..copy_n].copy_from_slice(&data[..copy_n]);
        let ret_n = if (flags & crate::types::MSG_TRUNC) != 0 {
            data.len()
        } else {
            copy_n
        };
        Ok((ret_n, peer, anc))
    }
    fn shutdown(&self, _how: i32) -> SysResult<()> {
        Ok(())
    }
    fn getsockname(&self) -> SysResult<SocketAddr> {
        Ok(self
            .last_bound
            .lock()
            .clone()
            .unwrap_or(SocketAddr::Unspecified))
    }
    fn getpeername(&self) -> SysResult<SocketAddr> {
        Ok(SocketAddr::Unspecified)
    }
    fn setsockopt(&self, _level: i32, _optname: i32, _val: &[u8]) -> SysResult<()> {
        Ok(())
    }
    fn getsockopt(&self, _level: i32, _optname: i32, _out: &mut [u8]) -> SysResult<usize> {
        Err(Errno::ENOPROTOOPT)
    }
    fn readable_bytes(&self) -> usize {
        self.readable.load(Ordering::SeqCst)
    }
}

struct Stage2MockNetOps;

impl r20_core::net_iface::NetOps for Stage2MockNetOps {
    fn socket(
        &self,
        _domain: r20_core::net_iface::SockDomain,
        _sock_type: r20_core::net_iface::SockType,
        _protocol: i32,
        _flags: u32,
    ) -> SysResult<Arc<dyn SocketOps>> {
        Err(Errno::ENOSYS)
    }
    fn socketpair(
        &self,
        _domain: r20_core::net_iface::SockDomain,
        _sock_type: r20_core::net_iface::SockType,
        _protocol: i32,
        _flags: u32,
    ) -> SysResult<(Arc<dyn SocketOps>, Arc<dyn SocketOps>)> {
        Err(Errno::ENOSYS)
    }
    fn poll_network(&self) {}
    fn list_interfaces(&self) -> Vec<r20_core::net_iface::NetIfInfo> {
        vec![
            r20_core::net_iface::NetIfInfo {
                name: r20_core::net_iface::NetIfInfo::name_bytes("lo"),
                index: 1,
                flags: 0x0049, // IFF_UP | IFF_LOOPBACK | IFF_RUNNING
                mtu: 65536,
                mac: [0; 6],
                ipv4: Some(Ipv4Addr::LOCALHOST),
                ipv4_prefix: 8,
                ipv4_netmask: Some(Ipv4Addr::new(255, 0, 0, 0)),
                ipv4_broadcast: None,
                ipv6_ll: None,
            },
            r20_core::net_iface::NetIfInfo {
                name: r20_core::net_iface::NetIfInfo::name_bytes("eth0"),
                index: 2,
                flags: 0x1043, // IFF_UP | IFF_BROADCAST | IFF_RUNNING | IFF_MULTICAST
                mtu: 1500,
                mac: [0x52, 0x54, 0x00, 0x12, 0x34, 0x56],
                ipv4: Some(Ipv4Addr::new(10, 0, 2, 15)),
                ipv4_prefix: 24,
                ipv4_netmask: Some(Ipv4Addr::new(255, 255, 255, 0)),
                ipv4_broadcast: Some(Ipv4Addr::new(10, 0, 2, 255)),
                ipv6_ll: Some(Ipv6Addr([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2])),
            },
        ]
    }
}

struct MockXattrUtimensInode {
    xattrs: SpinLock<BTreeMap<String, Vec<u8>>>,
    atime: SpinLock<Timespec>,
    mtime: SpinLock<Timespec>,
}

impl MockXattrUtimensInode {
    fn new() -> Self {
        Self {
            xattrs: SpinLock::with_rank(BTreeMap::new(), r20_core::sync::LockRank::File),
            atime: SpinLock::with_rank(Timespec::ZERO, r20_core::sync::LockRank::File),
            mtime: SpinLock::with_rank(Timespec::ZERO, r20_core::sync::LockRank::File),
        }
    }
}

impl r20_core::vfs_iface::InodeOps for MockXattrUtimensInode {
    fn ino(&self) -> r20_core::vfs_iface::InodeId {
        8888
    }
    fn open(&self, _flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Err(Errno::ENOSYS)
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 7,
            st_ino: 8888,
            st_mode: FileMode::reg(0o644).bits(),
            st_nlink: 1,
            st_atime: *self.atime.lock(),
            st_mtime: *self.mtime.lock(),
            ..Default::default()
        })
    }
    fn utimens(&self, atime: Option<Timespec>, mtime: Option<Timespec>) -> SysResult<()> {
        if let Some(a) = atime {
            *self.atime.lock() = a;
        }
        if let Some(m) = mtime {
            *self.mtime.lock() = m;
        }
        Ok(())
    }
    fn getxattr(&self, name: &str, buf: &mut [u8]) -> SysResult<usize> {
        let map = self.xattrs.lock();
        let val = map.get(name).ok_or(Errno::ENODATA)?;
        if buf.is_empty() {
            return Ok(val.len());
        }
        if buf.len() < val.len() {
            return Err(Errno::ERANGE);
        }
        buf[..val.len()].copy_from_slice(val);
        Ok(val.len())
    }
    fn setxattr(&self, name: &str, val: &[u8], _flags: u32) -> SysResult<()> {
        self.xattrs.lock().insert(String::from(name), val.to_vec());
        Ok(())
    }
    fn listxattr(&self, buf: &mut [u8]) -> SysResult<usize> {
        let map = self.xattrs.lock();
        let mut raw = Vec::new();
        for k in map.keys() {
            raw.extend_from_slice(k.as_bytes());
            raw.push(0);
        }
        if buf.is_empty() {
            return Ok(raw.len());
        }
        if buf.len() < raw.len() {
            return Err(Errno::ERANGE);
        }
        buf[..raw.len()].copy_from_slice(&raw);
        Ok(raw.len())
    }
    fn removexattr(&self, name: &str) -> SysResult<()> {
        self.xattrs.lock().remove(name).ok_or(Errno::ENODATA)?;
        Ok(())
    }
}

struct Stage3MockVfsOps {
    inode: Arc<MockXattrUtimensInode>,
    sync_all_calls: AtomicU32,
}

impl r20_core::vfs_iface::VfsOps for Stage3MockVfsOps {
    fn open(&self, _cwd: &str, _path: &str, _flags: OpenFlags, _mode: FileMode) -> SysResult<Arc<dyn FileOps>> {
        Err(Errno::ENOENT)
    }
    fn lookup(&self, _cwd: &str, path: &str, _follow: bool) -> SysResult<Arc<dyn r20_core::vfs_iface::InodeOps>> {
        if path.ends_with("xattr_test") {
            return Ok(self.inode.clone());
        }
        Err(Errno::ENOENT)
    }
    fn stat(&self, _cwd: &str, path: &str, _follow: bool) -> SysResult<KStat> {
        if path.ends_with("xattr_test") {
            return self.inode.stat();
        }
        if path.starts_with("/tmp/") {
            return Ok(KStat {
                st_dev: 2,
                st_ino: 123,
                st_mode: FileMode::dir(0o755).bits(),
                st_nlink: 2,
                ..Default::default()
            });
        }
        Err(Errno::ENOENT)
    }
    fn mkdir(&self, _cwd: &str, _path: &str, _mode: FileMode) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn unlink(&self, _cwd: &str, _path: &str) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn rmdir(&self, _cwd: &str, _path: &str) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn rename(&self, _cwd: &str, _old: &str, _new: &str) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn symlink(&self, _cwd: &str, _tgt: &str, _lp: &str) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn readlink(&self, _cwd: &str, _path: &str) -> SysResult<String> { Err(Errno::ENOSYS) }
    fn link(&self, _cwd: &str, _old: &str, _new: &str) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn mount(&self, _s: &str, _t: &str, _fs: &str, _f: u64) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn umount(&self, _t: &str, _f: u64) -> SysResult<()> { Err(Errno::ENOSYS) }
    fn create_pipe(&self, _flags: OpenFlags) -> SysResult<(Arc<dyn FileOps>, Arc<dyn FileOps>)> { Err(Errno::ENOSYS) }
    fn create_eventfd(&self, _initval: u64, _flags: u32) -> SysResult<Arc<dyn FileOps>> { Err(Errno::ENOSYS) }
    fn create_timerfd(&self, _clockid: r20_core::time::ClockId, _flags: u32) -> SysResult<Arc<dyn FileOps>> { Err(Errno::ENOSYS) }
    fn create_epoll(&self, _flags: u32) -> SysResult<Arc<dyn FileOps>> { Err(Errno::ENOSYS) }
    fn mount_initramfs(&self, _cpio: &[u8]) -> SysResult<usize> { Err(Errno::ENOSYS) }
    fn sync_all(&self) -> SysResult<()> {
        self.sync_all_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn statfs(&self, path: &str) -> SysResult<r20_core::vfs_iface::KStatFs> {
        let f_type = if path.starts_with("/ext4") {
            0xEF53
        } else if path.starts_with("/proc") {
            0x9FA0
        } else {
            0x0102_1994
        };
        Ok(r20_core::vfs_iface::KStatFs {
            f_type,
            f_bsize: 4096,
            f_blocks: 196_608,
            f_bfree: 90_000,
            f_bavail: 88_000,
            f_files: 49_152,
            f_ffree: 42_000,
            f_namelen: 255,
            f_frsize: 4096,
            f_flags: 0,
        })
    }
}

static STAGE2_MOCK_NET: Stage2MockNetOps = Stage2MockNetOps;

#[test]
fn test_stage1_stage2_smp_clone_msg_trunc_recvmmsg_select_epoll_siocgif_scm_cred() {
    use crate::types::{
        IfConf, IfReq, MMsgHdr, SockAddrIn, SockAddrUn, UCred, AF_INET, AF_UNIX,
        ARPHRD_ETHER, ARPHRD_LOOPBACK, FIONREAD, MSG_PEEK, MSG_TRUNC, SCM_CREDENTIALS,
        SIOCGIFADDR, SIOCGIFBRDADDR, SIOCGIFCONF, SIOCGIFFLAGS, SIOCGIFHWADDR, SIOCGIFINDEX,
        SIOCGIFMTU, SIOCGIFNAME, SIOCGIFNETMASK,
    };
    let _serial = lock_test();
    let _ = r20_core::services::KernelServices::register_net(&STAGE2_MOCK_NET);
    let proc = current_process();

    // 1. Stage 1: Multi-threaded `INFLIGHT_CLONES` isolation across sibling TIDs +
    //    SMP fork/early-exit anti-resurrection check (child exits before parent calls finish_clone_tid).
    crate::process::begin_clone_tid(910, 9101, r20_core::sched_iface::CloneFlags::FILES);
    crate::process::begin_clone_tid(910, 9102, r20_core::sched_iface::CloneFlags::FS);
    // CLONE_THREAD must not disturb non-thread clone tracking.
    crate::process::begin_clone_tid(
        910,
        9103,
        r20_core::sched_iface::CloneFlags::THREAD | r20_core::sched_iface::CloneFlags::VM,
    );
    crate::process::end_clone_tid(910, 9101);
    // Sibling thread 9102's entry is still intact until 9102 finishes.
    crate::process::end_clone_tid(910, 9102);

    // Pre-enqueue registration + fast child exit before `finish_clone_tid` must NEVER resurrect
    // the exited child or leak its pipe write end.
    let parent_915 = crate::process::process_for_pid(915);
    let (pr, pw) = crate::process::create_abi_pipe(r20_core::vfs_iface::OpenFlags::O_NONBLOCK);
    let p_rfd = parent_915.fd_table.lock().alloc(pr.clone(), false, None).unwrap();
    let p_wfd = parent_915.fd_table.lock().alloc(pw, false, None).unwrap();
    crate::process::begin_clone_tid(915, 915, r20_core::sched_iface::CloneFlags::default());
    crate::process::pre_register_cloned_process(915, 915, 916);
    // Child 916 exits immediately on another SMP CPU before parent calls `finish_clone_tid`.
    crate::process::unregister_process(916);
    crate::process::finish_clone_tid(915, 915, 916, r20_core::sched_iface::CloneFlags::default());
    assert!(
        crate::process::inspect_proc(916).is_none(),
        "finish_clone_tid must NOT resurrect an already-exited pre-registered child"
    );
    let _ = parent_915.fd_table.lock().remove(p_wfd).unwrap();
    let mut eof_buf = [0u8; 8];
    assert_eq!(pr.read(&mut eof_buf).unwrap(), 0, "pipe must reach EOF with zero leaked writers");
    let _ = parent_915.fd_table.lock().remove(p_rfd);
    crate::process::unregister_process(915);

    // 2. Stage 2: P0 `MSG_TRUNC` panic regression in `recvfrom` (incl. NULL/0 probe) & `recvmsg`.
    let sock = TruncAndAncillaryMockSocket::new();
    sock.rx_queue.lock().push_back((
        b"0123456789ABCDEF0123456789ABCDEF".to_vec(), // 32 bytes
        Some(SocketAddr::V4(Ipv4Addr::LOCALHOST, 5353)),
        r20_core::net_iface::ScmAncillary::new(),
    ));
    let sfd = proc.fd_table.lock().alloc(sock.clone(), false, None).unwrap();

    // NULL buf + len=0 + MSG_PEEK|MSG_TRUNC must NOT EFAULT or panic!
    let peek_len = call_x86(
        nr_x86_64::NR_RECVFROM,
        [sfd as usize, 0, 0, (MSG_PEEK | MSG_TRUNC) as usize, 0, 0],
    );
    assert_eq!(peek_len, 32);

    // Small 8B buffer with MSG_TRUNC must copy 8B safely and return full 32B!
    let mut small = [0u8; 8];
    let trunc_len = call_x86(
        nr_x86_64::NR_RECVFROM,
        [sfd as usize, small.as_mut_ptr() as usize, small.len(), MSG_TRUNC as usize, 0, 0],
    );
    assert_eq!(trunc_len, 32);
    assert_eq!(&small, b"01234567");

    // `recvmsg` with 4B iovec on 20B datagram: sets MSG_TRUNC, copies 4B, returns 20B (no panic!).
    sock.rx_queue.lock().push_back((
        b"ABCDEFGHIJKLMNOPQRST".to_vec(),
        None,
        r20_core::net_iface::ScmAncillary::new(),
    ));
    let mut tiny = [0u8; 4];
    let mut iov = IoVec {
        iov_base: tiny.as_mut_ptr() as u64,
        iov_len: tiny.len() as u64,
    };
    let mut rmsg = MsgHdr {
        msg_iov: &mut iov as *mut IoVec as u64,
        msg_iovlen: 1,
        ..Default::default()
    };
    let rm = call_x86(
        nr_x86_64::NR_RECVMSG,
        [sfd as usize, &mut rmsg as *mut MsgHdr as usize, MSG_TRUNC as usize, 0, 0, 0],
    );
    assert_eq!(rm, 20);
    assert_eq!(&tiny, b"ABCD");
    assert_ne!(rmsg.msg_flags & MSG_TRUNC, 0);

    // 3. `recvmmsg` with vlen=2 when only 1 packet is queued returns 1 immediately without blocking.
    sock.rx_queue.lock().push_back((
        b"dns-reply".to_vec(),
        None,
        r20_core::net_iface::ScmAncillary::new(),
    ));
    let mut d0 = [0u8; 16];
    let mut d1 = [0u8; 16];
    let mut iov0 = IoVec { iov_base: d0.as_mut_ptr() as u64, iov_len: 16 };
    let mut iov1 = IoVec { iov_base: d1.as_mut_ptr() as u64, iov_len: 16 };
    let mut mmsgs = [
        MMsgHdr {
            msg_hdr: MsgHdr { msg_iov: &mut iov0 as *mut _ as u64, msg_iovlen: 1, ..Default::default() },
            msg_len: 0,
            _pad: 0,
        },
        MMsgHdr {
            msg_hdr: MsgHdr { msg_iov: &mut iov1 as *mut _ as u64, msg_iovlen: 1, ..Default::default() },
            msg_len: 0,
            _pad: 0,
        },
    ];
    let mut tmo = Timespec::new(0, 5_000_000);
    let rc_m = call_x86(
        nr_x86_64::NR_RECVMMSG,
        [sfd as usize, mmsgs.as_mut_ptr() as usize, 2, 0, &mut tmo as *mut Timespec as usize, 0],
    );
    assert_eq!(rc_m, 1);
    assert_eq!(mmsgs[0].msg_len, 9);
    assert_eq!(&d0[..9], b"dns-reply");

    // 4. `select` reports POLLERR|POLLHUP on BOTH readfds and writefds (failed non-blocking connect!).
    *sock.poll_events.lock() = PollEvents::POLLERR | PollEvents::POLLHUP;
    let mut rfds = [0u8; 16];
    let mut wfds = [0u8; 16];
    rfds[(sfd as usize) / 8] |= 1u8 << ((sfd as usize) % 8);
    wfds[(sfd as usize) / 8] |= 1u8 << ((sfd as usize) % 8);
    let mut zero_tv = r20_core::time::Timeval { tv_sec: 0, tv_usec: 0 };
    let sel_rc = call_x86(
        nr_x86_64::NR_SELECT,
        [
            (sfd + 1) as usize,
            rfds.as_mut_ptr() as usize,
            wfds.as_mut_ptr() as usize,
            0,
            &mut zero_tv as *mut _ as usize,
            0,
        ],
    );
    assert_eq!(sel_rc, 2);
    assert_ne!(rfds[(sfd as usize) / 8] & (1u8 << ((sfd as usize) % 8)), 0);
    assert_ne!(wfds[(sfd as usize) / 8] & (1u8 << ((sfd as usize) % 8)), 0);

    // 5. `AF_UNIX`: relative path normalization + abstract sockaddr exact length + SCM_CREDENTIALS round-trip!
    let prev_cwd = proc.cwd.lock().clone();
    *proc.cwd.lock() = String::from("/run");
    let mut un_rel = SockAddrUn::default();
    un_rel.sun_family = AF_UNIX;
    un_rel.sun_path[..10].copy_from_slice(b"seatd.sock");
    assert_eq!(
        call_x86(nr_x86_64::NR_BIND, [sfd as usize, &un_rel as *const _ as usize, 13, 0, 0, 0]),
        0
    );
    assert_eq!(*sock.last_bound.lock(), Some(SocketAddr::Unix(String::from("/run/seatd.sock"))));
    *proc.cwd.lock() = prev_cwd;

    // Abstract AF_UNIX `getsockname`: exact length `2 + 5 = 7` (NO extra trailing NUL!).
    *sock.last_bound.lock() = Some(SocketAddr::Unix(String::from("\0wl00")));
    let mut un_out = SockAddrUn::default();
    let mut un_len = size_of::<SockAddrUn>() as u32;
    assert_eq!(
        call_x86(
            nr_x86_64::NR_GETSOCKNAME,
            [sfd as usize, &mut un_out as *mut _ as usize, &mut un_len as *mut _ as usize, 0, 0, 0]
        ),
        0
    );
    assert_eq!(un_len, 7);
    assert_eq!(&un_out.sun_path[..5], b"\0wl00");

    // `sendmsg`/`recvmsg` with `SCM_CREDENTIALS` (2) + `SCM_RIGHTS` (1) together!
    let mut ctrl_tx = [0u8; 64];
    let cred_in = UCred { pid: 1234, uid: 1000, gid: 1000 };
    let hdr_sz = size_of::<CmsgHdr>();
    let cmsg_cred = CmsgHdr {
        cmsg_len: (hdr_sz + size_of::<UCred>()) as u64,
        cmsg_level: SOL_SOCKET,
        cmsg_type: SCM_CREDENTIALS,
    };
    ctrl_tx[..hdr_sz].copy_from_slice(pod_as_bytes(&cmsg_cred));
    ctrl_tx[hdr_sz..hdr_sz + 12].copy_from_slice(pod_as_bytes(&cred_in));
    let next_off = cmsg_align(hdr_sz + 12);
    let mfd_fd = call_x86(nr_x86_64::NR_MEMFD_CREATE, [b"cred\0".as_ptr() as usize, 0, 0, 0, 0, 0]) as i32;
    let cmsg_r = CmsgHdr {
        cmsg_len: (hdr_sz + 4) as u64,
        cmsg_level: SOL_SOCKET,
        cmsg_type: SCM_RIGHTS,
    };
    ctrl_tx[next_off..next_off + hdr_sz].copy_from_slice(pod_as_bytes(&cmsg_r));
    ctrl_tx[next_off + hdr_sz..next_off + hdr_sz + 4].copy_from_slice(&mfd_fd.to_ne_bytes());
    let total_ctrl = cmsg_align(next_off + hdr_sz + 4);

    let pay = b"seatd";
    let tx_iov = IoVec { iov_base: pay.as_ptr() as u64, iov_len: pay.len() as u64 };
    let smsg = MsgHdr {
        msg_iov: &tx_iov as *const _ as u64,
        msg_iovlen: 1,
        msg_control: ctrl_tx.as_ptr() as u64,
        msg_controllen: total_ctrl as u64,
        ..Default::default()
    };
    assert_eq!(call_x86(nr_x86_64::NR_SENDMSG, [sfd as usize, &smsg as *const _ as usize, 0, 0, 0, 0]), 5);
    assert_eq!(*sock.last_sent_cred.lock(), Some(cred_in));

    let mut rx_pay = [0u8; 16];
    let mut rx_iov = IoVec { iov_base: rx_pay.as_mut_ptr() as u64, iov_len: 16 };
    let mut ctrl_rx = [0u8; 96];
    let mut rmsg2 = MsgHdr {
        msg_iov: &mut rx_iov as *mut _ as u64,
        msg_iovlen: 1,
        msg_control: ctrl_rx.as_mut_ptr() as u64,
        msg_controllen: ctrl_rx.len() as u64,
        ..Default::default()
    };
    assert_eq!(call_x86(nr_x86_64::NR_RECVMSG, [sfd as usize, &mut rmsg2 as *mut _ as usize, 0, 0, 0, 0]), 5);
    assert_eq!(&rx_pay[..5], b"seatd");
    let rx_hdr0 = pod_from_bytes::<CmsgHdr>(&ctrl_rx).unwrap();
    assert_eq!(rx_hdr0.cmsg_level, SOL_SOCKET);
    assert_eq!(rx_hdr0.cmsg_type, SCM_CREDENTIALS);
    let rx_cred = pod_from_bytes::<UCred>(&ctrl_rx[hdr_sz..]).unwrap();
    assert_eq!(rx_cred, cred_in);
    let rx_off1 = cmsg_align(rx_hdr0.cmsg_len as usize);
    let rx_hdr1 = pod_from_bytes::<CmsgHdr>(&ctrl_rx[rx_off1..]).unwrap();
    assert_eq!(rx_hdr1.cmsg_type, SCM_RIGHTS);
    let recv_mfd = i32::from_ne_bytes(ctrl_rx[rx_off1 + hdr_sz..rx_off1 + hdr_sz + 4].try_into().unwrap());
    assert!(recv_mfd >= 0 && recv_mfd != mfd_fd);
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [recv_mfd as usize, 0, 0, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [mfd_fd as usize, 0, 0, 0, 0, 0]), 0);

    // 6. `FIONREAD` on socket + all `SIOCGIF*` ioctls (`eth0` & `lo`).
    let mut fion_n: i32 = -1;
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, FIONREAD, &mut fion_n as *mut i32 as usize, 0, 0, 0]), 0);
    assert_eq!(fion_n, 5);

    let mut req = IfReq::default();
    req.ifr_name[..4].copy_from_slice(b"eth0");
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFINDEX, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(i32::from_ne_bytes(req.ifr_ifru[0..4].try_into().unwrap()), 2);
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFMTU, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(i32::from_ne_bytes(req.ifr_ifru[0..4].try_into().unwrap()), 1500);
    // Regression (#228): musl sign-extends 32-bit ioctl cmds with bit 31 set into upper 32 bits!
    let sign_ext_mtu = 0xFFFF_FFFF_0000_0000usize | SIOCGIFMTU;
    req.ifr_ifru.fill(0);
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, sign_ext_mtu, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(i32::from_ne_bytes(req.ifr_ifru[0..4].try_into().unwrap()), 1500);
    // SIOCGIFTXQLEN (0x8942) for busybox `ip addr`.
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, crate::types::SIOCGIFTXQLEN, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(i32::from_ne_bytes(req.ifr_ifru[0..4].try_into().unwrap()), 1000);
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFFLAGS, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(u16::from_ne_bytes(req.ifr_ifru[0..2].try_into().unwrap()), 0x1043);
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFADDR, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    let sa_ip = pod_from_bytes::<SockAddrIn>(&req.ifr_ifru).unwrap();
    assert_eq!(sa_ip.sin_family, AF_INET);
    assert_eq!(sa_ip.sin_addr, [10, 0, 2, 15]);
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFNETMASK, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(pod_from_bytes::<SockAddrIn>(&req.ifr_ifru).unwrap().sin_addr, [255, 255, 255, 0]);
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFBRDADDR, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(pod_from_bytes::<SockAddrIn>(&req.ifr_ifru).unwrap().sin_addr, [10, 0, 2, 255]);
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFHWADDR, &mut req as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(u16::from_ne_bytes(req.ifr_ifru[0..2].try_into().unwrap()), ARPHRD_ETHER);
    assert_eq!(&req.ifr_ifru[2..8], &[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]);

    // SIOCGIFNAME by index 1 -> "lo" + ARPHRD_LOOPBACK
    let mut nreq = IfReq::default();
    nreq.ifr_ifru[0..4].copy_from_slice(&1i32.to_ne_bytes());
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFNAME, &mut nreq as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(&nreq.ifr_name[..3], b"lo\0");
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFHWADDR, &mut nreq as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(u16::from_ne_bytes(nreq.ifr_ifru[0..2].try_into().unwrap()), ARPHRD_LOOPBACK);

    // SIOCGIFCONF returns both `lo` and `eth0`.
    let mut ifreqs = [IfReq::default(); 4];
    let mut conf = IfConf {
        ifc_len: (4 * size_of::<IfReq>()) as i32,
        _pad: 0,
        ifc_buf: ifreqs.as_mut_ptr() as u64,
    };
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [sfd as usize, SIOCGIFCONF, &mut conf as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(conf.ifc_len as usize, 2 * size_of::<IfReq>());
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [sfd as usize, 0, 0, 0, 0, 0]), 0);

    // 7. `AbiEpoll` EPOLLET re-triggers on new data arrival after a partial read!
    let mut p = [-1i32; 2];
    assert_eq!(call_x86(nr_x86_64::NR_PIPE2, [p.as_mut_ptr() as usize, 0, 0, 0, 0, 0]), 0);
    let ep = call_x86(nr_x86_64::NR_EPOLL_CREATE1, [0; 6]) as i32;
    let ev_add = EpollEventX86_64 {
        events: (PollEvents::POLLIN | PollEvents::EPOLLET).bits(),
        data: 0xAA,
    };
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_CTL, [ep as usize, EPOLL_CTL_ADD as usize, p[0] as usize, &ev_add as *const _ as usize, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_WRITE, [p[1] as usize, b"0123456789".as_ptr() as usize, 10, 0, 0, 0]), 10);
    let mut ev_out = [EpollEventX86_64::default(); 2];
    // First wait triggers edge (10 bytes available).
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [ep as usize, ev_out.as_mut_ptr() as usize, 2, 0, 0, 0]), 1);
    // Immediate second wait without new data must NOT trigger.
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [ep as usize, ev_out.as_mut_ptr() as usize, 2, 0, 0, 0]), 0);
    // Partial read (4 bytes -> 6 remaining) + poll updates tracked readable count down to 6.
    let mut part = [0u8; 4];
    assert_eq!(call_x86(nr_x86_64::NR_READ, [p[0] as usize, part.as_mut_ptr() as usize, 4, 0, 0, 0]), 4);
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [ep as usize, ev_out.as_mut_ptr() as usize, 2, 0, 0, 0]), 0);
    // New data arrival (+6 bytes -> 12 total > 6) MUST trigger fresh EPOLLET edge!
    assert_eq!(call_x86(nr_x86_64::NR_WRITE, [p[1] as usize, b"ABCDEF".as_ptr() as usize, 6, 0, 0, 0]), 6);
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [ep as usize, ev_out.as_mut_ptr() as usize, 2, 0, 0, 0]), 1);
    // FIONREAD on pipe reports 12 bytes.
    let mut pipe_avail: i32 = 0;
    assert_eq!(call_x86(nr_x86_64::NR_IOCTL, [p[0] as usize, FIONREAD, &mut pipe_avail as *mut i32 as usize, 0, 0, 0]), 0);
    assert_eq!(pipe_avail, 12);
    for fd in [ep, p[0], p[1]] {
        assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd as usize, 0, 0, 0, 0, 0]), 0);
    }
}

#[test]
fn test_stage3_capget_posix_locks_xattr_statfs_utimens_preadv2_procfs_lazy_stack() {
    use crate::types::{
        CapUserData, CapUserHeader, LinuxFlock, StatFs, F_GETLK, F_OFD_GETLK, F_OFD_SETLK,
        F_RDLCK, F_SETLK, F_UNLCK, F_WRLCK, LINUX_CAPABILITY_VERSION_3, UTIME_NOW, UTIME_OMIT,
    };
    let _serial = lock_test();
    let mock_vfs: &'static Stage3MockVfsOps = Box::leak(Box::new(Stage3MockVfsOps {
        inode: Arc::new(MockXattrUtimensInode::new()),
        sync_all_calls: AtomicU32::new(0),
    }));
    let _ = r20_core::services::KernelServices::register_vfs(mock_vfs);

    // 1. `capget` / `capset` (_LINUX_CAPABILITY_VERSION_3 + full root caps).
    let mut bad_hdr = CapUserHeader { version: 0, pid: 0 };
    assert_eq!(call_x86(nr_x86_64::NR_CAPGET, [&mut bad_hdr as *mut _ as usize, 0, 0, 0, 0, 0]), 0);
    assert_eq!(bad_hdr.version, LINUX_CAPABILITY_VERSION_3);

    let hdr = CapUserHeader { version: LINUX_CAPABILITY_VERSION_3, pid: 0 };
    let mut caps = [CapUserData::default(); 2];
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_CAPGET,
            [&hdr as *const _ as usize, caps.as_mut_ptr() as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert_eq!(caps[0], CapUserData::FULL_ROOT);
    assert_eq!(caps[1], CapUserData::FULL_ROOT);

    // 2. POSIX & OFD byte-range record locks (`F_GETLK`/`F_SETLK` + `F_OFD_GETLK`/`F_OFD_SETLK`).
    let proc = current_process();
    let f_a: Arc<dyn FileOps> = Arc::new(SharedInodeFile { dev: 77, ino: 5555 });
    let f_b: Arc<dyn FileOps> = Arc::new(SharedInodeFile { dev: 77, ino: 5555 });
    let fd_a = proc.fd_table.lock().alloc(f_a, false, None).unwrap();
    let fd_b = proc.fd_table.lock().alloc(f_b, false, None).unwrap();

    // Unlocked `F_GETLK` MUST overwrite `l_type` with `F_UNLCK`!
    let mut fl = LinuxFlock {
        l_type: F_WRLCK,
        l_whence: SEEK_SET as i16,
        _pad0: 0,
        l_start: 0,
        l_len: 100,
        l_pid: 0,
        _pad1: 0,
    };
    assert_eq!(call_x86(nr_x86_64::NR_FCNTL, [fd_a as usize, F_GETLK as usize, &mut fl as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(fl.l_type, F_UNLCK);

    // OFD write lock on fd_a [10..50) conflicts with OFD read lock on fd_b [40..60).
    let mut ofd_a = LinuxFlock { l_type: F_WRLCK, l_whence: SEEK_SET as i16, l_start: 10, l_len: 40, l_pid: 0, ..Default::default() };
    assert_eq!(call_x86(nr_x86_64::NR_FCNTL, [fd_a as usize, F_OFD_SETLK as usize, &mut ofd_a as *mut _ as usize, 0, 0, 0]), 0);
    let mut ofd_q = LinuxFlock { l_type: F_RDLCK, l_whence: SEEK_SET as i16, l_start: 40, l_len: 20, l_pid: 0, ..Default::default() };
    assert_eq!(call_x86(nr_x86_64::NR_FCNTL, [fd_b as usize, F_OFD_GETLK as usize, &mut ofd_q as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(ofd_q.l_type, F_WRLCK);
    assert_eq!(ofd_q.l_start, 10);
    assert_eq!(ofd_q.l_len, 40);
    assert_eq!(ofd_q.l_pid, -1);
    assert_eq!(
        call_x86(nr_x86_64::NR_FCNTL, [fd_b as usize, F_OFD_SETLK as usize, &mut LinuxFlock { l_type: F_RDLCK, l_whence: SEEK_SET as i16, l_start: 40, l_len: 20, ..Default::default() } as *mut _ as usize, 0, 0, 0]),
        Errno::EAGAIN.to_isize()
    );
    // Non-zero `l_pid` rejected for F_OFD_*.
    let mut bad_ofd = LinuxFlock { l_type: F_WRLCK, l_whence: SEEK_SET as i16, l_pid: 99, ..Default::default() };
    assert_eq!(
        call_x86(nr_x86_64::NR_FCNTL, [fd_a as usize, F_OFD_SETLK as usize, &mut bad_ofd as *mut _ as usize, 0, 0, 0]),
        Errno::EINVAL.to_isize()
    );
    // Partial unlock [20..30) splits fd_a's lock into [10..20) and [30..50); [20..30) becomes free!
    let mut unl = LinuxFlock { l_type: F_UNLCK, l_whence: SEEK_SET as i16, l_start: 20, l_len: 10, ..Default::default() };
    assert_eq!(call_x86(nr_x86_64::NR_FCNTL, [fd_a as usize, F_OFD_SETLK as usize, &mut unl as *mut _ as usize, 0, 0, 0]), 0);
    let mut q_mid = LinuxFlock { l_type: F_WRLCK, l_whence: SEEK_SET as i16, l_start: 20, l_len: 10, ..Default::default() };
    assert_eq!(call_x86(nr_x86_64::NR_FCNTL, [fd_b as usize, F_OFD_GETLK as usize, &mut q_mid as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(q_mid.l_type, F_UNLCK);
    // Closing fd_a auto-releases its remaining OFD locks so fd_b succeeds.
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd_a as usize, 0, 0, 0, 0, 0]), 0);
    let mut pos_b = LinuxFlock { l_type: F_WRLCK, l_whence: SEEK_SET as i16, l_start: 0, l_len: 100, ..Default::default() };
    assert_eq!(call_x86(nr_x86_64::NR_FCNTL, [fd_b as usize, F_SETLK as usize, &mut pos_b as *mut _ as usize, 0, 0, 0]), 0);
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd_b as usize, 0, 0, 0, 0, 0]), 0);

    // 3. `MAP_SHARED_VALIDATE (0x03)` accepted (does not return EINVAL), while invalid MAP_TYPE fails EINVAL.
    assert_eq!(
        call_x86(nr_x86_64::NR_MMAP, [0, 4096, 3, 0x23 /* MAP_SHARED_VALIDATE|MAP_ANON */, usize::MAX, 0]),
        Errno::ENOMEM.to_isize() // Passed validation, reached `current_aspace()` -> ENOMEM in mock test
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_MMAP, [0, 4096, 3, 0x20 /* neither SHARED nor PRIVATE */, usize::MAX, 0]),
        Errno::EINVAL.to_isize()
    );

    // 4. All 12 `*xattr` syscalls decode on BOTH x86_64 & asm-generic + full round-trip via InodeOps.
    let xattr_pairs = [
        (nr_x86_64::NR_SETXATTR, nr_generic::NR_SETXATTR, SyscallId::Setxattr),
        (nr_x86_64::NR_LSETXATTR, nr_generic::NR_LSETXATTR, SyscallId::Lsetxattr),
        (nr_x86_64::NR_FSETXATTR, nr_generic::NR_FSETXATTR, SyscallId::Fsetxattr),
        (nr_x86_64::NR_GETXATTR, nr_generic::NR_GETXATTR, SyscallId::Getxattr),
        (nr_x86_64::NR_LGETXATTR, nr_generic::NR_LGETXATTR, SyscallId::Lgetxattr),
        (nr_x86_64::NR_FGETXATTR, nr_generic::NR_FGETXATTR, SyscallId::Fgetxattr),
        (nr_x86_64::NR_LISTXATTR, nr_generic::NR_LISTXATTR, SyscallId::Listxattr),
        (nr_x86_64::NR_LLISTXATTR, nr_generic::NR_LLISTXATTR, SyscallId::Llistxattr),
        (nr_x86_64::NR_FLISTXATTR, nr_generic::NR_FLISTXATTR, SyscallId::Flistxattr),
        (nr_x86_64::NR_REMOVEXATTR, nr_generic::NR_REMOVEXATTR, SyscallId::Removexattr),
        (nr_x86_64::NR_LREMOVEXATTR, nr_generic::NR_LREMOVEXATTR, SyscallId::Lremovexattr),
        (nr_x86_64::NR_FREMOVEXATTR, nr_generic::NR_FREMOVEXATTR, SyscallId::Fremovexattr),
    ];
    for (xnr, gnr, expected) in xattr_pairs {
        assert_eq!(nr_x86_64::decode(xnr), Some(expected));
        assert_eq!(nr_generic::decode(gnr), Some(expected));
    }
    let xp = b"/xattr_test\0";
    let xn = b"user.alpine\0";
    let xv = b"musl-3.21";
    assert_eq!(
        call_x86(nr_x86_64::NR_SETXATTR, [xp.as_ptr() as usize, xn.as_ptr() as usize, xv.as_ptr() as usize, xv.len(), 0, 0]),
        0
    );
    let mut gx = [0u8; 32];
    assert_eq!(
        call_generic(ArchKind::Riscv64, nr_generic::NR_GETXATTR, [xp.as_ptr() as usize, xn.as_ptr() as usize, gx.as_mut_ptr() as usize, gx.len(), 0, 0]),
        xv.len() as isize
    );
    assert_eq!(&gx[..xv.len()], xv);
    let mut lx = [0u8; 32];
    assert_eq!(
        call_x86(nr_x86_64::NR_LISTXATTR, [xp.as_ptr() as usize, lx.as_mut_ptr() as usize, lx.len(), 0, 0, 0]),
        xn.len() as isize
    );
    assert_eq!(&lx[..xn.len()], xn);
    assert_eq!(
        call_x86(nr_x86_64::NR_REMOVEXATTR, [xp.as_ptr() as usize, xn.as_ptr() as usize, 0, 0, 0, 0]),
        0
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_GETXATTR, [xp.as_ptr() as usize, xn.as_ptr() as usize, gx.as_mut_ptr() as usize, gx.len(), 0, 0]),
        Errno::ENODATA.to_isize()
    );

    // 5. `statfs`, `utimensat` (`UTIME_NOW`/`UTIME_OMIT`), and `sync` -> `VfsOps::sync_all()`.
    let mut sf = StatFs::default();
    assert_eq!(
        call_x86(nr_x86_64::NR_STATFS, [b"/ext4/usr\0".as_ptr() as usize, &mut sf as *mut _ as usize, 0, 0, 0, 0]),
        0
    );
    assert_eq!(sf.f_type, 0xEF53);
    assert_eq!(sf.f_blocks, 196_608);

    let ut = [Timespec::new(1_765_000_000, 123), Timespec::new(0, UTIME_OMIT)];
    assert_eq!(
        call_x86(nr_x86_64::NR_UTIMENSAT, [crate::types::AT_FDCWD as usize, xp.as_ptr() as usize, ut.as_ptr() as usize, 0, 0, 0]),
        0
    );
    assert_eq!(mock_vfs.inode.atime.lock().tv_sec, 1_765_000_000);
    assert_eq!(mock_vfs.inode.mtime.lock().tv_sec, 0);
    let ut_now = [Timespec::new(0, UTIME_OMIT), Timespec::new(0, UTIME_NOW)];
    assert_eq!(
        call_x86(nr_x86_64::NR_UTIMENSAT, [crate::types::AT_FDCWD as usize, xp.as_ptr() as usize, ut_now.as_ptr() as usize, 0, 0, 0]),
        0
    );
    assert_eq!(mock_vfs.inode.atime.lock().tv_sec, 1_765_000_000);

    let before_sync = mock_vfs.sync_all_calls.load(Ordering::SeqCst);
    assert_eq!(call_x86(nr_x86_64::NR_SYNC, [0; 6]), 0);
    assert_eq!(mock_vfs.sync_all_calls.load(Ordering::SeqCst), before_sync + 1);

    // 6. `preadv2`/`pwritev2` with `offset == -1` uses current file offset; unknown RWF flag -> EOPNOTSUPP.
    let mfd = call_x86(nr_x86_64::NR_MEMFD_CREATE, [b"pv2\0".as_ptr() as usize, 0, 0, 0, 0, 0]) as i32;
    let w_data = b"hello-rwv2";
    let w_iov = IoVec { iov_base: w_data.as_ptr() as u64, iov_len: w_data.len() as u64 };
    assert_eq!(
        call_x86(nr_x86_64::NR_PWRITEV2, [mfd as usize, &w_iov as *const _ as usize, 1, usize::MAX, usize::MAX, 0]),
        10
    );
    assert_eq!(call_x86(nr_x86_64::NR_LSEEK, [mfd as usize, 0, SEEK_SET as usize, 0, 0, 0]), 0);
    let mut r_data = [0u8; 10];
    let mut r_iov = IoVec { iov_base: r_data.as_mut_ptr() as u64, iov_len: 10 };
    assert_eq!(
        call_x86(nr_x86_64::NR_PREADV2, [mfd as usize, &mut r_iov as *mut _ as usize, 1, usize::MAX, usize::MAX, 0]),
        10
    );
    assert_eq!(&r_data, b"hello-rwv2");
    assert_eq!(
        call_x86(nr_x86_64::NR_PREADV2, [mfd as usize, &mut r_iov as *mut _ as usize, 1, 0, 0, 0x8000]),
        Errno::EOPNOTSUPP.to_isize()
    );
    assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [mfd as usize, 0, 0, 0, 0, 0]), 0);

    // 7. 8 MiB lazy stack layout + live Procfs Inspector + `on_execve` clears `pdeathsig`.
    assert_eq!(UserLayout::for_arch(ArchKind::X86_64).stack_size, 8 * 1024 * 1024);
    assert_eq!(UserLayout::for_arch(ArchKind::Loongarch64).stack_size, 8 * 1024 * 1024);

    let p920 = crate::process::process_for_pid(920);
    p920.pdeathsig.store(15, Ordering::Release);
    p920.on_execve_with_args("/usr/bin/labwc", &[String::from("labwc"), String::from("-s"), String::from("foot")]);
    assert_eq!(p920.pdeathsig.load(Ordering::Acquire), 0);
    let info = crate::process::inspect_proc(920).expect("live proc info");
    assert_eq!(info.exe, "/usr/bin/labwc");
    assert_eq!(info.comm, "labwc");
    assert_eq!(info.cmdline, b"labwc\0-s\0foot\0");
    assert!(info.fds.iter().any(|(fd, _)| *fd == 0));
    assert!(crate::process::list_proc_pids().contains(&920));
    assert!(crate::process::get_proc_fd_file(920, 0).is_some());
    assert!(crate::process::inspect_proc(999_999).is_none());
    crate::process::unregister_process(920);
}

#[test]
fn test_nested_epoll_nonconsuming_and_epollet_event_gen() {
    use core::sync::atomic::AtomicU64;

    struct GenMockFile {
        ready: SpinLock<PollEvents>,
        gen: AtomicU64,
    }
    impl FileOps for GenMockFile {
        fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
            Ok(0)
        }
        fn write(&self, buf: &[u8]) -> SysResult<usize> {
            Ok(buf.len())
        }
        fn poll(&self, events: PollEvents) -> PollEvents {
            *self.ready.lock() & events
        }
        fn poll_event_gen(&self) -> u64 {
            self.gen.load(Ordering::Acquire)
        }
        fn stat(&self) -> SysResult<KStat> {
            Ok(KStat::default())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    let _serial = lock_test();
    let proc = current_process();
    let src = Arc::new(GenMockFile {
        ready: SpinLock::with_rank(PollEvents::POLLIN, r20_core::sync::LockRank::File),
        gen: AtomicU64::new(1),
    });
    let sfd = proc.fd_table.lock().alloc(src.clone(), false, None).unwrap();

    // Inner epoll watches `sfd` with EPOLLET|EPOLLONESHOT; outer epoll watches inner epoll.
    let inner_ep = call_x86(nr_x86_64::NR_EPOLL_CREATE1, [0; 6]) as i32;
    let outer_ep = call_x86(nr_x86_64::NR_EPOLL_CREATE1, [0; 6]) as i32;
    let ev_in = EpollEventX86_64 {
        events: (PollEvents::POLLIN | PollEvents::EPOLLET | PollEvents::EPOLLONESHOT).bits(),
        data: 0x1111,
    };
    let ev_out_reg = EpollEventX86_64 {
        events: PollEvents::POLLIN.bits(),
        data: 0x2222,
    };
    assert_eq!(
        call_x86(nr_x86_64::NR_EPOLL_CTL, [inner_ep as usize, EPOLL_CTL_ADD as usize, sfd as usize, &ev_in as *const _ as usize, 0, 0]),
        0
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_EPOLL_CTL, [outer_ep as usize, EPOLL_CTL_ADD as usize, inner_ep as usize, &ev_out_reg as *const _ as usize, 0, 0]),
        0
    );

    // Waiting on outer_ep must NOT consume inner_ep's EPOLLET/EPOLLONESHOT edge!
    let mut evs = [EpollEventX86_64::default(); 2];
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [outer_ep as usize, evs.as_mut_ptr() as usize, 2, 0, 0, 0]), 1);
    assert_eq!({ evs[0].data }, 0x2222);
    // Inner epoll still delivers the event!
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [inner_ep as usize, evs.as_mut_ptr() as usize, 2, 0, 0, 0]), 1);
    assert_eq!({ evs[0].data }, 0x1111);
    // Now disarmed by EPOLLONESHOT -> outer_ep reports 0!
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [outer_ep as usize, evs.as_mut_ptr() as usize, 2, 0, 0, 0]), 0);

    // Re-arm as pure EPOLLET (no ONESHOT) and verify monotonic `poll_event_gen()` re-triggers
    // even when POLLIN stayed continuously set (rapid drain+smaller-refill / XWayland accept queue)!
    let ev_et = EpollEventX86_64 {
        events: (PollEvents::POLLIN | PollEvents::EPOLLET).bits(),
        data: 0x3333,
    };
    assert_eq!(
        call_x86(nr_x86_64::NR_EPOLL_CTL, [inner_ep as usize, crate::types::EPOLL_CTL_MOD as usize, sfd as usize, &ev_et as *const _ as usize, 0, 0]),
        0
    );
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [inner_ep as usize, evs.as_mut_ptr() as usize, 2, 0, 0, 0]), 1);
    // Without bumping gen -> 0 (no spurious re-fire).
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [inner_ep as usize, evs.as_mut_ptr() as usize, 2, 0, 0, 0]), 0);
    // Bump event gen (simulating new message or 2nd X11 client connecting before epoll_wait) -> triggers!
    src.gen.fetch_add(1, Ordering::Release);
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [outer_ep as usize, evs.as_mut_ptr() as usize, 2, 0, 0, 0]), 1);
    assert_eq!(call_x86(nr_x86_64::NR_EPOLL_WAIT, [inner_ep as usize, evs.as_mut_ptr() as usize, 2, 0, 0, 0]), 1);
    assert_eq!({ evs[0].data }, 0x3333);

    for fd in [outer_ep, inner_ep, sfd] {
        assert_eq!(call_x86(nr_x86_64::NR_CLOSE, [fd as usize, 0, 0, 0, 0, 0]), 0);
    }
}

#[test]
fn test_posix_timers_itimers_alarm_and_sigsuspend_mask() {
    use crate::types::{ITimerSpec, ITimerVal, SigEvent, ITIMER_REAL, SIGEV_SIGNAL};
    use r20_core::sched_iface::SignalSet;
    use r20_core::time::{Timespec, Timeval};

    let _serial = lock_test();

    // 1. POSIX `timer_create` / `timer_settime` / `timer_gettime` / `timer_getoverrun` / `timer_delete`
    //    verified across both x86_64 and asm-generic syscall tables (fixes Vim 9 E1286).
    let mut tid_x86: i32 = -1;
    let sev = SigEvent {
        sigev_value: 0,
        sigev_signo: 14, // SIGALRM
        sigev_notify: SIGEV_SIGNAL,
        sigev_notify_thread_id: 0,
        _pad: [0; 11],
    };
    assert_eq!(
        call_x86(
            nr_x86_64::NR_TIMER_CREATE,
            [1 /* CLOCK_MONOTONIC */, &sev as *const _ as usize, &mut tid_x86 as *mut _ as usize, 0, 0, 0]
        ),
        0
    );
    assert!(tid_x86 >= 0);

    let new_spec = ITimerSpec {
        it_interval: Timespec { tv_sec: 0, tv_nsec: 50_000_000 },
        it_value: Timespec { tv_sec: 5, tv_nsec: 0 },
    };
    let mut old_spec = ITimerSpec::default();
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_TIMER_SETTIME,
            [tid_x86 as usize, 0, &new_spec as *const _ as usize, &mut old_spec as *mut _ as usize, 0, 0]
        ),
        0
    );
    assert!(crate::process::has_active_timers());

    let mut cur_spec = ITimerSpec::default();
    assert_eq!(
        call_generic(
            ArchKind::Riscv64,
            nr_generic::NR_TIMER_GETTIME,
            [tid_x86 as usize, &mut cur_spec as *mut _ as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert!(cur_spec.it_value.tv_sec > 0 || cur_spec.it_value.tv_nsec > 0);
    assert_eq!(cur_spec.it_interval.tv_nsec, 50_000_000);
    assert_eq!(
        call_generic(ArchKind::Loongarch64, nr_generic::NR_TIMER_GETOVERRUN, [tid_x86 as usize, 0, 0, 0, 0, 0]),
        0
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_TIMER_DELETE, [tid_x86 as usize, 0, 0, 0, 0, 0]),
        0
    );
    assert_eq!(
        call_x86(nr_x86_64::NR_TIMER_GETTIME, [tid_x86 as usize, &mut cur_spec as *mut _ as usize, 0, 0, 0, 0]),
        Errno::EINVAL.to_isize()
    );

    // 2. `setitimer` / `getitimer` + `alarm`
    let itv = ITimerVal {
        it_interval: Timeval { tv_sec: 0, tv_usec: 0 },
        it_value: Timeval { tv_sec: 4, tv_usec: 0 },
    };
    let mut old_itv = ITimerVal::default();
    assert_eq!(
        call_x86(
            nr_x86_64::NR_SETITIMER,
            [ITIMER_REAL as usize, &itv as *const _ as usize, &mut old_itv as *mut _ as usize, 0, 0, 0]
        ),
        0
    );
    let mut cur_itv = ITimerVal::default();
    assert_eq!(
        call_generic(
            ArchKind::Aarch64,
            nr_generic::NR_GETITIMER,
            [ITIMER_REAL as usize, &mut cur_itv as *mut _ as usize, 0, 0, 0, 0]
        ),
        0
    );
    assert!(cur_itv.it_value.tv_sec > 0 || cur_itv.it_value.tv_usec > 0);
    let prev_alarm = call_x86(nr_x86_64::NR_ALARM, [0, 0, 0, 0, 0, 0]);
    assert!(prev_alarm >= 1);
    assert!(!crate::process::has_active_timers());

    // 3. `TIF_RESTORE_SIGMASK` saved `rt_sigsuspend` mask tracking + cleanup
    let proc = current_process();
    let test_mask = SignalSet(1u64 << 13);
    crate::process::set_saved_sigsuspend_mask(proc.pid, 9999, test_mask);
    assert!(crate::process::has_saved_sigsuspend_masks());
    assert_eq!(crate::process::take_saved_sigsuspend_mask(proc.pid, 9999), Some(test_mask));
    assert_eq!(crate::process::take_saved_sigsuspend_mask(proc.pid, 9999), None);
    assert!(!crate::process::has_saved_sigsuspend_masks());
}
