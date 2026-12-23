//! Process lifecycle, scheduling, credentials, resource limits, `prctl`/`arch_prctl`,
//! `futex`, and robust-list syscalls.

use alloc::vec;
use core::mem::size_of;
use core::sync::atomic::Ordering;

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, TrapFrame};
use r20_core::sched_iface::{sig, CloneArgs, CloneFlags, SchedPolicy, WaitStatus};
use r20_core::services::KernelServices;
use r20_core::time::Timespec;

use crate::process::{
    begin_clone_tid, cleanup_thread, current_pid, current_process, current_tid, end_clone_tid,
    finish_clone_tid, monotonic_now_ns, normalize_path, process_for_pid, unregister_process,
};
use crate::types::{
    pod_from_bytes, CapUserData, CapUserHeader, Clone3Args, RLimit, RUsage, SchedParam, SigInfo,
    Tms, ARCH_GET_FS, ARCH_GET_GS, ARCH_SET_FS, ARCH_SET_GS, AT_EMPTY_PATH, CLONE_ARGS_SIZE_VER0,
    FUTEX_BITSET_MATCH_ANY, FUTEX_CLOCK_REALTIME, FUTEX_CMD_MASK, FUTEX_CMP_REQUEUE,
    FUTEX_PRIVATE_FLAG, FUTEX_REQUEUE, FUTEX_WAIT, FUTEX_WAIT_BITSET, FUTEX_WAKE,
    FUTEX_WAKE_BITSET, FUTEX_WAKE_OP, LINUX_CAPABILITY_VERSION_1, LINUX_CAPABILITY_VERSION_2,
    LINUX_CAPABILITY_VERSION_3, PR_GET_DUMPABLE, PR_GET_NAME, PR_GET_NO_NEW_PRIVS,
    PR_GET_PDEATHSIG, PR_GET_THP_DISABLE, PR_SET_DUMPABLE, PR_SET_NAME, PR_SET_NO_NEW_PRIVS,
    PR_SET_PDEATHSIG, PR_SET_THP_DISABLE, PR_SET_VMA, P_ALL, P_PGID, P_PID, RLIMIT_NOFILE,
    RLIM_NLIMITS,
};
use crate::usercopy::{
    copy_from_user, copy_to_user, read_user_cstr, read_user_cstr_array, read_user_val,
    write_user_val, MAX_EXEC_ARGS, PATH_MAX,
};

// =============================================================================
// Clone / Fork / Vfork / Execve / Exit / Wait
// =============================================================================

pub fn sys_clone(arch: ArchKind, frame: &mut dyn TrapFrame, args: [usize; 6]) -> SysResult<usize> {
    let flags = CloneFlags(args[0] as u64);
    let stack = VirtAddr::new(args[1] as u64);
    let parent_tid_ptr = VirtAddr::new(args[2] as u64);
    // CRITICAL LINUX ABI DIFFERENCE:
    // - x86_64:                     clone(flags, stack, ptid, ctid, tls)
    // - aarch64/riscv64/loongarch64: clone(flags, stack, ptid, tls, ctid)  (CLONE_BACKWARDS)
    let (child_tid_ptr, tls) = match arch {
        ArchKind::X86_64 => (VirtAddr::new(args[3] as u64), args[4]),
        ArchKind::Aarch64 | ArchKind::Riscv64 | ArchKind::Loongarch64 => {
            (VirtAddr::new(args[4] as u64), args[3])
        }
    };

    do_clone(
        frame,
        CloneArgs {
            flags,
            stack,
            parent_tid_ptr,
            child_tid_ptr,
            tls,
        },
    )
}

pub fn sys_clone3(frame: &mut dyn TrapFrame, uargs_ptr: usize, size: usize) -> SysResult<usize> {
    if size < CLONE_ARGS_SIZE_VER0 || size > 4096 {
        return Err(Errno::EINVAL);
    }
    let copy_len = size.min(size_of::<Clone3Args>());
    let mut raw = [0u8; size_of::<Clone3Args>()];
    copy_from_user(&mut raw[..copy_len], VirtAddr::new(uargs_ptr as u64))?;
    let c3 = pod_from_bytes::<Clone3Args>(&raw).ok_or(Errno::EINVAL)?;
    if (c3.flags & CloneFlags::CSIGNAL_MASK) != 0 || c3.exit_signal > sig::NSIG as u64 {
        return Err(Errno::EINVAL);
    }

    let combined_flags = (c3.flags & !CloneFlags::CSIGNAL_MASK) | (c3.exit_signal & 0xff);
    let stack_top = if c3.stack != 0 && c3.stack_size != 0 {
        c3.stack.checked_add(c3.stack_size).ok_or(Errno::EINVAL)?
    } else {
        c3.stack
    };

    do_clone(
        frame,
        CloneArgs {
            flags: CloneFlags(combined_flags),
            stack: VirtAddr::new(stack_top),
            parent_tid_ptr: VirtAddr::new(c3.parent_tid),
            child_tid_ptr: VirtAddr::new(c3.child_tid),
            tls: c3.tls as usize,
        },
    )
}

pub fn sys_fork(frame: &mut dyn TrapFrame) -> SysResult<usize> {
    do_clone(
        frame,
        CloneArgs {
            flags: CloneFlags(sig::SIGCHLD as u64),
            ..Default::default()
        },
    )
}

pub fn sys_vfork(frame: &mut dyn TrapFrame) -> SysResult<usize> {
    do_clone(
        frame,
        CloneArgs {
            flags: CloneFlags::VM | CloneFlags::VFORK | CloneFlags(sig::SIGCHLD as u64),
            ..Default::default()
        },
    )
}

fn do_clone(frame: &mut dyn TrapFrame, args: CloneArgs) -> SysResult<usize> {
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let parent_pid = sched.current_pid();
    let parent_tid = sched.current_tid();
    let parent_regs = frame.to_portable();
    begin_clone_tid(parent_pid, parent_tid, args.flags);
    let clone_res = sched.clone_task(&args, &parent_regs);
    let child_tid = match clone_res {
        Ok(tid) => tid,
        Err(e) => {
            end_clone_tid(parent_pid, parent_tid);
            return Err(e);
        }
    };

    finish_clone_tid(parent_pid, parent_tid, child_tid, args.flags);

    if args.flags.contains(CloneFlags::PARENT_SETTID) && !args.parent_tid_ptr.is_null() {
        let _ = write_user_val(args.parent_tid_ptr, &child_tid);
    }

    Ok(child_tid as usize)
}

pub fn sys_execve(
    arch: ArchKind,
    frame: &mut dyn TrapFrame,
    dirfd: i32,
    pathname_ptr: usize,
    argv_ptr: usize,
    envp_ptr: usize,
    flags: u32,
) -> SysResult<()> {
    let proc = current_process();
    let raw_path = read_user_cstr(VirtAddr::new(pathname_ptr as u64), PATH_MAX)?;
    let (base, path) = if raw_path.is_empty() && (flags & AT_EMPTY_PATH) != 0 {
        let entry = proc.fd_table.lock().get(dirfd).ok_or(Errno::EBADF)?;
        let p = entry.path.ok_or(Errno::ENOENT)?;
        (alloc::string::String::from("/"), alloc::string::String::from(&*p))
    } else {
        let b = proc.resolve_at_base(dirfd, &raw_path)?;
        (b, raw_path)
    };

    let argv = read_user_cstr_array(VirtAddr::new(argv_ptr as u64), MAX_EXEC_ARGS)?;
    let envp = read_user_cstr_array(VirtAddr::new(envp_ptr as u64), MAX_EXEC_ARGS)?;

    let loaded = crate::elf_loader::exec_from_vfs(arch, &base, &path, &argv, &envp)?;
    let full_exec_path = normalize_path(&base, &path);
    proc.on_execve_with_args(&full_exec_path, &argv);
    if !loaded.resolved_exe.is_empty() {
        *proc.exe_path.lock() = loaded.resolved_exe;
    }
    if let Some(sched) = KernelServices::sched() {
        sched.on_execve(&full_exec_path);
    }

    frame.reset_for_exec(loaded.entry.as_usize(), loaded.sp.as_usize(), loaded.tls_base);
    if let Some(hal) = KernelServices::hal() {
        hal.set_user_tls(loaded.tls_base);
        hal.set_user_gs_base(0);
    }
    Ok(())
}

pub fn sys_exit(code: i32) -> SysResult<usize> {
    if let Some(sched) = KernelServices::sched() {
        let pid = sched.current_pid();
        let tid = sched.current_tid();
        // Only clean up per-thread state here; sibling `CLONE_THREAD` threads still share
        // the process's `FdTable`/CWD/rlimits until `exit_group` terminates the thread group.
        cleanup_thread(pid, tid);
        sched.exit_current(code);
    }
    Err(Errno::ENOSYS)
}

pub fn sys_exit_group(code: i32) -> SysResult<usize> {
    if let Some(sched) = KernelServices::sched() {
        let pid = sched.current_pid();
        unregister_process(pid);
        sched.exit_group(code);
    }
    Err(Errno::ENOSYS)
}

pub fn sys_wait4(
    pid: i32,
    wstatus_ptr: usize,
    options: u32,
    rusage_ptr: usize,
) -> SysResult<usize> {
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let (child_pid, status) = sched.waitpid(pid, options)?;
    if child_pid == 0 {
        return Ok(0);
    }
    if wstatus_ptr != 0 {
        let ws = status.to_linux_wstatus();
        write_user_val(VirtAddr::new(wstatus_ptr as u64), &ws)?;
    }
    if rusage_ptr != 0 {
        let ru = RUsage::default();
        write_user_val(VirtAddr::new(rusage_ptr as u64), &ru)?;
    }
    Ok(child_pid as usize)
}

pub fn sys_waitid(
    idtype: u32,
    id: i32,
    infop_ptr: usize,
    options: u32,
    rusage_ptr: usize,
) -> SysResult<usize> {
    let target_pid = match idtype {
        P_ALL => -1,
        P_PID => id,
        P_PGID => -id.abs(),
        _ => return Err(Errno::EINVAL),
    };
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let (child_pid, status) = sched.waitpid(target_pid, options)?;
    if infop_ptr != 0 {
        let mut si = SigInfo::default();
        if child_pid > 0 {
            si.si_signo = sig::SIGCHLD as i32;
            si.si_pid = child_pid;
            match status {
                WaitStatus::Exited(c) => {
                    si.si_code = 1; // CLD_EXITED
                    si.si_status = c;
                }
                WaitStatus::Signaled { sig, .. } => {
                    si.si_code = 2; // CLD_KILLED
                    si.si_status = sig as i32;
                }
                WaitStatus::Stopped(sig) => {
                    si.si_code = 5; // CLD_STOPPED
                    si.si_status = sig as i32;
                }
                WaitStatus::Continued => {
                    si.si_code = 6; // CLD_CONTINUED
                    si.si_status = sig::SIGCONT as i32;
                }
            }
        }
        write_user_val(VirtAddr::new(infop_ptr as u64), &si)?;
    }
    if rusage_ptr != 0 {
        write_user_val(VirtAddr::new(rusage_ptr as u64), &RUsage::default())?;
    }
    Ok(0)
}

// =============================================================================
// Identity, Credentials, Process Groups, Sessions
// =============================================================================

pub fn sys_getpid() -> SysResult<usize> {
    Ok(current_pid() as usize)
}

pub fn sys_getppid() -> SysResult<usize> {
    Ok(KernelServices::sched().map(|s| s.current_ppid()).unwrap_or(0) as usize)
}

pub fn sys_gettid() -> SysResult<usize> {
    Ok(current_tid() as usize)
}

pub fn sys_set_tid_address(tidptr: usize) -> SysResult<usize> {
    if let Some(sched) = KernelServices::sched() {
        return Ok(sched.set_tid_address(VirtAddr::new(tidptr as u64)) as usize);
    }
    Ok(current_tid() as usize)
}

pub fn sys_getuid() -> SysResult<usize> {
    if !crate::process::CREDS_MODIFIED.load(Ordering::Acquire) {
        return Ok(0);
    }
    Ok(current_process().creds.lock().uid as usize)
}

pub fn sys_geteuid() -> SysResult<usize> {
    if !crate::process::CREDS_MODIFIED.load(Ordering::Acquire) {
        return Ok(0);
    }
    Ok(current_process().creds.lock().euid as usize)
}

pub fn sys_getgid() -> SysResult<usize> {
    if !crate::process::CREDS_MODIFIED.load(Ordering::Acquire) {
        return Ok(0);
    }
    Ok(current_process().creds.lock().gid as usize)
}

pub fn sys_getegid() -> SysResult<usize> {
    if !crate::process::CREDS_MODIFIED.load(Ordering::Acquire) {
        return Ok(0);
    }
    Ok(current_process().creds.lock().egid as usize)
}

pub fn sys_getresuid(ruid_ptr: usize, euid_ptr: usize, suid_ptr: usize) -> SysResult<usize> {
    let (uid, euid, suid) = if !crate::process::CREDS_MODIFIED.load(Ordering::Acquire) {
        (0u32, 0u32, 0u32)
    } else {
        let c = *current_process().creds.lock();
        (c.uid, c.euid, c.suid)
    };
    write_user_val(VirtAddr::new(ruid_ptr as u64), &uid)?;
    write_user_val(VirtAddr::new(euid_ptr as u64), &euid)?;
    write_user_val(VirtAddr::new(suid_ptr as u64), &suid)?;
    Ok(0)
}

pub fn sys_getresgid(rgid_ptr: usize, egid_ptr: usize, sgid_ptr: usize) -> SysResult<usize> {
    let (gid, egid, sgid) = if !crate::process::CREDS_MODIFIED.load(Ordering::Acquire) {
        (0u32, 0u32, 0u32)
    } else {
        let c = *current_process().creds.lock();
        (c.gid, c.egid, c.sgid)
    };
    write_user_val(VirtAddr::new(rgid_ptr as u64), &gid)?;
    write_user_val(VirtAddr::new(egid_ptr as u64), &egid)?;
    write_user_val(VirtAddr::new(sgid_ptr as u64), &sgid)?;
    Ok(0)
}

pub fn sys_setuid(uid: u32) -> SysResult<usize> {
    crate::process::CREDS_MODIFIED.store(true, Ordering::Release);
    let proc = current_process();
    let mut c = proc.creds.lock();
    c.uid = uid;
    c.euid = uid;
    c.suid = uid;
    Ok(0)
}

pub fn sys_setgid(gid: u32) -> SysResult<usize> {
    crate::process::CREDS_MODIFIED.store(true, Ordering::Release);
    let proc = current_process();
    let mut c = proc.creds.lock();
    c.gid = gid;
    c.egid = gid;
    c.sgid = gid;
    Ok(0)
}

pub fn sys_setreuid(ruid: u32, euid: u32) -> SysResult<usize> {
    crate::process::CREDS_MODIFIED.store(true, Ordering::Release);
    let proc = current_process();
    let mut c = proc.creds.lock();
    if ruid != u32::MAX {
        c.uid = ruid;
    }
    if euid != u32::MAX {
        c.euid = euid;
    }
    Ok(0)
}

pub fn sys_setregid(rgid: u32, egid: u32) -> SysResult<usize> {
    crate::process::CREDS_MODIFIED.store(true, Ordering::Release);
    let proc = current_process();
    let mut c = proc.creds.lock();
    if rgid != u32::MAX {
        c.gid = rgid;
    }
    if egid != u32::MAX {
        c.egid = egid;
    }
    Ok(0)
}

pub fn sys_setresuid(ruid: u32, euid: u32, suid: u32) -> SysResult<usize> {
    crate::process::CREDS_MODIFIED.store(true, Ordering::Release);
    let proc = current_process();
    let mut c = proc.creds.lock();
    if ruid != u32::MAX {
        c.uid = ruid;
    }
    if euid != u32::MAX {
        c.euid = euid;
    }
    if suid != u32::MAX {
        c.suid = suid;
    }
    Ok(0)
}

pub fn sys_setresgid(rgid: u32, egid: u32, sgid: u32) -> SysResult<usize> {
    crate::process::CREDS_MODIFIED.store(true, Ordering::Release);
    let proc = current_process();
    let mut c = proc.creds.lock();
    if rgid != u32::MAX {
        c.gid = rgid;
    }
    if egid != u32::MAX {
        c.egid = egid;
    }
    if sgid != u32::MAX {
        c.sgid = sgid;
    }
    Ok(0)
}

pub fn sys_getgroups(size: i32, list_ptr: usize) -> SysResult<usize> {
    if size < 0 {
        return Err(Errno::EINVAL);
    }
    if size > 0 && list_ptr != 0 {
        let gid = current_process().creds.lock().gid;
        write_user_val(VirtAddr::new(list_ptr as u64), &gid)?;
    }
    Ok(1)
}

pub fn sys_getpgid(_pid: i32) -> SysResult<usize> {
    Ok(KernelServices::sched().map(|s| s.current_pgid()).unwrap_or(1) as usize)
}

pub fn sys_setpgid(pid: i32, pgid: i32) -> SysResult<usize> {
    if pgid < 0 {
        return Err(Errno::EINVAL);
    }
    if let Some(sched) = KernelServices::sched() {
        sched.set_pgid(pid, pgid)?;
    }
    Ok(0)
}

pub fn sys_setsid() -> SysResult<usize> {
    if let Some(sched) = KernelServices::sched() {
        return Ok(sched.setsid()? as usize);
    }
    Ok(current_pid() as usize)
}

pub fn sys_getsid(_pid: i32) -> SysResult<usize> {
    Ok(KernelServices::sched().map(|s| s.current_sid()).unwrap_or(1) as usize)
}

// =============================================================================
// Scheduling, Affinity, RLimits, Prctl, ArchPrctl, Futex, Robust List
// =============================================================================

pub fn sys_sched_yield() -> SysResult<usize> {
    if let Some(sched) = KernelServices::sched() {
        sched.yield_now();
    }
    Ok(0)
}

pub fn sys_sched_setaffinity(pid: i32, cpusetsize: usize, mask_ptr: usize) -> SysResult<usize> {
    if cpusetsize < 8 {
        return Err(Errno::EINVAL);
    }
    let mask: u64 = read_user_val(VirtAddr::new(mask_ptr as u64))?;
    if mask == 0 {
        return Err(Errno::EINVAL);
    }
    let target_tid = if pid == 0 { current_tid() } else { pid };
    current_process().affinities.lock().insert(target_tid, mask);
    if let Some(sched) = KernelServices::sched() {
        sched.set_affinity(target_tid, mask)?;
    }
    Ok(0)
}

pub fn sys_sched_getaffinity(pid: i32, cpusetsize: usize, mask_ptr: usize) -> SysResult<usize> {
    if cpusetsize < 8 {
        return Err(Errno::EINVAL);
    }
    let target_tid = if pid == 0 { current_tid() } else { pid };
    let ncpus = KernelServices::hal().map(|h| h.cpu_count()).unwrap_or(1).clamp(1, 64);
    let default_mask = if ncpus == 64 { u64::MAX } else { (1u64 << ncpus) - 1 };
    let mask = current_process()
        .affinities
        .lock()
        .get(&target_tid)
        .copied()
        .unwrap_or_else(|| {
            KernelServices::sched()
                .and_then(|s| s.get_affinity(target_tid).ok())
                .map(|m| m & default_mask)
                .filter(|&m| m != 0)
                .unwrap_or(default_mask)
        });
    let mut out = vec![0u8; cpusetsize.min(128)];
    out[..8].copy_from_slice(&mask.to_le_bytes());
    copy_to_user(VirtAddr::new(mask_ptr as u64), &out)?;
    Ok(out.len())
}

pub fn sys_sched_setscheduler(pid: i32, policy: u32, param_ptr: usize) -> SysResult<usize> {
    let param: SchedParam = read_user_val(VirtAddr::new(param_ptr as u64))?;
    let sp = match policy & 0xff {
        0 => SchedPolicy::Normal,
        1 => SchedPolicy::Fifo,
        2 => SchedPolicy::Rr,
        3 => SchedPolicy::Batch,
        5 => SchedPolicy::Idle,
        _ => return Err(Errno::EINVAL),
    };
    let target = if pid == 0 { current_tid() } else { pid };
    current_process()
        .sched_params
        .lock()
        .insert(target, (policy & 0xff, param.sched_priority));
    if let Some(sched) = KernelServices::sched() {
        sched.set_scheduler(target, sp, param.sched_priority)?;
    }
    Ok(0)
}

pub fn sys_sched_getscheduler(pid: i32) -> SysResult<usize> {
    let target = if pid == 0 { current_tid() } else { pid };
    if let Some(&(pol, _)) = current_process().sched_params.lock().get(&target) {
        return Ok(pol as usize);
    }
    if let Some(sched) = KernelServices::sched() {
        let (pol, _) = sched.get_scheduler(target)?;
        return Ok(pol as usize);
    }
    Ok(SchedPolicy::Normal as usize)
}

pub fn sys_sched_setparam(pid: i32, param_ptr: usize) -> SysResult<usize> {
    let param: SchedParam = read_user_val(VirtAddr::new(param_ptr as u64))?;
    let target = if pid == 0 { current_tid() } else { pid };
    let proc = current_process();
    let mut map = proc.sched_params.lock();
    let pol = map.get(&target).map(|&(p, _)| p).unwrap_or(0);
    map.insert(target, (pol, param.sched_priority));
    Ok(0)
}

pub fn sys_sched_getparam(pid: i32, param_ptr: usize) -> SysResult<usize> {
    let target = if pid == 0 { current_tid() } else { pid };
    let prio = current_process()
        .sched_params
        .lock()
        .get(&target)
        .map(|&(_, pr)| pr)
        .unwrap_or(0);
    write_user_val(VirtAddr::new(param_ptr as u64), &SchedParam { sched_priority: prio })?;
    Ok(0)
}

pub fn sys_sched_get_priority_max(policy: u32) -> SysResult<usize> {
    match policy {
        1 | 2 => Ok(99),
        0 | 3 | 5 => Ok(0),
        _ => Err(Errno::EINVAL),
    }
}

pub fn sys_sched_get_priority_min(policy: u32) -> SysResult<usize> {
    match policy {
        1 | 2 => Ok(1),
        0 | 3 | 5 => Ok(0),
        _ => Err(Errno::EINVAL),
    }
}

pub fn sys_sched_rr_get_interval(_pid: i32, tp_ptr: usize) -> SysResult<usize> {
    let ts = Timespec::new(0, 100_000_000); // 100ms
    write_user_val(VirtAddr::new(tp_ptr as u64), &ts)?;
    Ok(0)
}

pub fn sys_prlimit64(
    pid: i32,
    resource: u32,
    new_limit_ptr: usize,
    old_limit_ptr: usize,
) -> SysResult<usize> {
    let idx = resource as usize;
    if idx >= RLIM_NLIMITS {
        return Err(Errno::EINVAL);
    }
    let new_lim_opt = if new_limit_ptr != 0 {
        let nl: RLimit = read_user_val(VirtAddr::new(new_limit_ptr as u64))?;
        if nl.rlim_cur > nl.rlim_max {
            return Err(Errno::EINVAL);
        }
        Some(nl)
    } else {
        None
    };

    let proc = if pid == 0 {
        current_process()
    } else {
        process_for_pid(pid)
    };
    let old_lim = {
        let mut rlims = proc.rlimits.lock();
        let old = rlims[idx];
        if let Some(nl) = new_lim_opt {
            rlims[idx] = nl;
        }
        old
    };

    if let Some(nl) = new_lim_opt {
        if resource == RLIMIT_NOFILE {
            let lim = (nl.rlim_cur as usize).clamp(3, 65536);
            proc.fd_table.lock().set_limit(lim);
        }
    }
    if old_limit_ptr != 0 {
        write_user_val(VirtAddr::new(old_limit_ptr as u64), &old_lim)?;
    }
    Ok(0)
}

pub fn sys_getrusage(_who: i32, usage_ptr: usize) -> SysResult<usize> {
    write_user_val(VirtAddr::new(usage_ptr as u64), &RUsage::default())?;
    Ok(0)
}

pub fn sys_times(buf_ptr: usize) -> SysResult<usize> {
    if buf_ptr != 0 {
        write_user_val(VirtAddr::new(buf_ptr as u64), &Tms::default())?;
    }
    let ticks_10ms = monotonic_now_ns() / 10_000_000;
    Ok(ticks_10ms as usize)
}

pub fn sys_prctl(
    option: i32,
    arg2: usize,
    _arg3: usize,
    _arg4: usize,
    _arg5: usize,
) -> SysResult<usize> {
    let proc = current_process();
    match option {
        PR_SET_PDEATHSIG => {
            if arg2 > sig::NSIG as usize {
                return Err(Errno::EINVAL);
            }
            proc.pdeathsig.store(arg2 as u32, Ordering::Relaxed);
            Ok(0)
        }
        PR_GET_PDEATHSIG => {
            let sig = proc.pdeathsig.load(Ordering::Relaxed) as i32;
            write_user_val(VirtAddr::new(arg2 as u64), &sig)?;
            Ok(0)
        }
        PR_GET_DUMPABLE => Ok(proc.dumpable.load(Ordering::Relaxed) as usize),
        PR_SET_DUMPABLE => {
            proc.dumpable.store(if arg2 != 0 { 1 } else { 0 }, Ordering::Relaxed);
            Ok(0)
        }
        PR_SET_NAME => {
            let name = read_user_cstr(VirtAddr::new(arg2 as u64), 16)?;
            let mut buf = [0u8; 16];
            let b = name.as_bytes();
            let n = b.len().min(15);
            buf[..n].copy_from_slice(&b[..n]);
            let tid = current_tid();
            if tid == proc.pid {
                *proc.comm.lock() = buf;
            } else {
                proc.thread_comms.lock().insert(tid, buf);
            }
            Ok(0)
        }
        PR_GET_NAME => {
            let tid = current_tid();
            let comm = if tid != proc.pid {
                proc.thread_comms
                    .lock()
                    .get(&tid)
                    .copied()
                    .unwrap_or_else(|| *proc.comm.lock())
            } else {
                *proc.comm.lock()
            };
            copy_to_user(VirtAddr::new(arg2 as u64), &comm)?;
            Ok(0)
        }
        PR_SET_NO_NEW_PRIVS => {
            if arg2 != 1 {
                return Err(Errno::EINVAL);
            }
            proc.no_new_privs.store(true, Ordering::Relaxed);
            Ok(0)
        }
        PR_GET_NO_NEW_PRIVS => Ok(usize::from(proc.no_new_privs.load(Ordering::Relaxed))),
        PR_SET_THP_DISABLE => {
            proc.thp_disable.store(arg2 != 0, Ordering::Relaxed);
            Ok(0)
        }
        PR_GET_THP_DISABLE => Ok(usize::from(proc.thp_disable.load(Ordering::Relaxed))),
        PR_SET_VMA => Ok(0),
        _ => Err(Errno::EINVAL),
    }
}

pub fn sys_arch_prctl(frame: &mut dyn TrapFrame, code: usize, addr: usize) -> SysResult<usize> {
    let proc = current_process();
    let tid = current_tid();
    match code {
        ARCH_SET_FS => {
            frame.set_tls(addr);
            if let Some(hal) = KernelServices::hal() {
                hal.set_user_tls(addr);
            }
            if let Some(sched) = KernelServices::sched() {
                sched.set_current_tls(addr);
            }
            let mut map = proc.thread_tls.lock();
            let entry = map.entry(tid).or_insert((0, 0));
            entry.0 = addr;
            Ok(0)
        }
        ARCH_GET_FS => {
            let fs = proc
                .thread_tls
                .lock()
                .get(&tid)
                .map(|&(fs, _)| fs)
                .unwrap_or_else(|| frame.tls());
            write_user_val(VirtAddr::new(addr as u64), &(fs as u64))?;
            Ok(0)
        }
        ARCH_SET_GS => {
            if addr >= 0x0000_8000_0000_0000 {
                return Err(Errno::EPERM);
            }
            if let Some(hal) = KernelServices::hal() {
                hal.set_user_gs_base(addr);
            }
            if let Some(sched) = KernelServices::sched() {
                sched.set_current_gs_base(addr);
            }
            let mut map = proc.thread_tls.lock();
            let entry = map.entry(tid).or_insert((0, 0));
            entry.1 = addr;
            Ok(0)
        }
        ARCH_GET_GS => {
            let gs = proc.thread_tls.lock().get(&tid).map(|&(_, gs)| gs).unwrap_or(0);
            write_user_val(VirtAddr::new(addr as u64), &(gs as u64))?;
            Ok(0)
        }
        _ => Err(Errno::EINVAL),
    }
}

pub fn sys_capget(hdr_ptr: usize, data_ptr: usize) -> SysResult<usize> {
    let hdr_va = VirtAddr::new(hdr_ptr as u64);
    let mut hdr: CapUserHeader = read_user_val(hdr_va)?;
    let count = match hdr.version {
        LINUX_CAPABILITY_VERSION_1 => 1usize,
        LINUX_CAPABILITY_VERSION_2 | LINUX_CAPABILITY_VERSION_3 => 2usize,
        _ => {
            hdr.version = LINUX_CAPABILITY_VERSION_3;
            write_user_val(hdr_va, &hdr)?;
            if data_ptr == 0 {
                return Ok(0);
            }
            return Err(Errno::EINVAL);
        }
    };
    if hdr.pid < 0 {
        return Err(Errno::EINVAL);
    }
    if data_ptr == 0 {
        return Ok(0);
    }
    let target = if hdr.pid == 0 {
        current_process()
    } else {
        process_for_pid(hdr.pid)
    };
    let euid = target.creds.lock().euid;
    let caps = if euid == 0 {
        *target.capabilities.lock()
    } else {
        [CapUserData::default(), CapUserData::default()]
    };
    let data_base = VirtAddr::new(data_ptr as u64);
    for i in 0..count {
        let va = data_base
            .checked_add((i * size_of::<CapUserData>()) as u64)
            .ok_or(Errno::EFAULT)?;
        write_user_val(va, &caps[i])?;
    }
    Ok(0)
}

pub fn sys_capset(hdr_ptr: usize, data_ptr: usize) -> SysResult<usize> {
    let hdr_va = VirtAddr::new(hdr_ptr as u64);
    let mut hdr: CapUserHeader = read_user_val(hdr_va)?;
    let count = match hdr.version {
        LINUX_CAPABILITY_VERSION_1 => 1usize,
        LINUX_CAPABILITY_VERSION_2 | LINUX_CAPABILITY_VERSION_3 => 2usize,
        _ => {
            hdr.version = LINUX_CAPABILITY_VERSION_3;
            write_user_val(hdr_va, &hdr)?;
            return Err(Errno::EINVAL);
        }
    };
    if hdr.pid < 0 || (hdr.pid != 0 && hdr.pid != current_pid()) {
        return Err(Errno::EPERM);
    }
    let data_base = VirtAddr::new(data_ptr as u64);
    let mut caps = [CapUserData::default(), CapUserData::default()];
    for i in 0..count {
        let va = data_base
            .checked_add((i * size_of::<CapUserData>()) as u64)
            .ok_or(Errno::EFAULT)?;
        caps[i] = read_user_val(va)?;
    }
    let proc = current_process();
    *proc.capabilities.lock() = caps;
    Ok(0)
}

pub fn sys_futex(
    uaddr_raw: usize,
    futex_op: u32,
    val: u32,
    timeout_or_val2: usize,
    uaddr2_raw: usize,
    val3: u32,
) -> SysResult<usize> {
    let uaddr = VirtAddr::new(uaddr_raw as u64);
    if uaddr.is_null() || (uaddr.as_u64() & 3) != 0 {
        return Err(Errno::EINVAL);
    }
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let cmd = futex_op & FUTEX_CMD_MASK;
    let private = (futex_op & FUTEX_PRIVATE_FLAG) != 0;
    let realtime_clock = (futex_op & FUTEX_CLOCK_REALTIME) != 0;

    match cmd {
        FUTEX_WAIT | FUTEX_WAIT_BITSET => {
            let bitset = if cmd == FUTEX_WAIT_BITSET {
                if val3 == 0 {
                    return Err(Errno::EINVAL);
                }
                val3
            } else {
                FUTEX_BITSET_MATCH_ANY
            };
            let (timeout_ns, pass_realtime) = if timeout_or_val2 != 0 {
                let ts: Timespec = read_user_val(VirtAddr::new(timeout_or_val2 as u64))?;
                if !ts.is_valid() {
                    return Err(Errno::EINVAL);
                }
                if cmd == FUTEX_WAIT_BITSET {
                    if realtime_clock {
                        // Forward absolute CLOCK_REALTIME ns directly to `SchedOps::futex_wait_ex`.
                        (Some(ts.to_nanos()), true)
                    } else {
                        let now = crate::process::current_clock_timespec(
                            r20_core::time::ClockId::Monotonic,
                        )
                        .to_nanos();
                        (Some(ts.to_nanos().saturating_sub(now)), false)
                    }
                } else {
                    (Some(ts.to_nanos()), false)
                }
            } else {
                (None, false)
            };
            // Verify user word before parking so invalid pointers return EFAULT immediately.
            let cur: u32 = read_user_val(uaddr)?;
            if cur != val {
                return Err(Errno::EAGAIN);
            }
            sched.futex_wait_ex(uaddr_raw, val, timeout_ns, bitset, private, pass_realtime)?;
            Ok(0)
        }
        FUTEX_WAKE | FUTEX_WAKE_BITSET => {
            let bitset = if cmd == FUTEX_WAKE_BITSET {
                if val3 == 0 {
                    return Err(Errno::EINVAL);
                }
                val3
            } else {
                FUTEX_BITSET_MATCH_ANY
            };
            sched.futex_wake_ex(uaddr_raw, val as usize, bitset, private)
        }
        FUTEX_REQUEUE => {
            let uaddr2 = VirtAddr::new(uaddr2_raw as u64);
            if uaddr2.is_null() || (uaddr2.as_u64() & 3) != 0 {
                return Err(Errno::EINVAL);
            }
            sched.futex_requeue_ex(uaddr_raw, val as usize, timeout_or_val2, uaddr2_raw, None, private)
        }
        FUTEX_CMP_REQUEUE => {
            let uaddr2 = VirtAddr::new(uaddr2_raw as u64);
            if uaddr2.is_null() || (uaddr2.as_u64() & 3) != 0 {
                return Err(Errno::EINVAL);
            }
            // Validate user address upfront for immediate EFAULT; atomic `cmp_val` check runs
            // inside `r20-sched`'s bucket lock with zero TOCTOU.
            let _: u32 = read_user_val(uaddr)?;
            sched.futex_requeue_ex(
                uaddr_raw,
                val as usize,
                timeout_or_val2,
                uaddr2_raw,
                Some(val3),
                private,
            )
        }
        FUTEX_WAKE_OP => {
            let uaddr2 = VirtAddr::new(uaddr2_raw as u64);
            if uaddr2.is_null() || (uaddr2.as_u64() & 3) != 0 {
                return Err(Errno::EINVAL);
            }
            let _: u32 = read_user_val(uaddr2)?;
            sched.futex_wake_op(
                uaddr_raw,
                val as usize,
                uaddr2_raw,
                timeout_or_val2,
                val3,
                private,
            )
        }
        _ => Err(Errno::ENOSYS),
    }
}

pub fn sys_set_robust_list(head_ptr: usize, len: usize) -> SysResult<usize> {
    if len != 24 {
        return Err(Errno::EINVAL);
    }
    let proc = current_process();
    proc.robust_lists
        .lock()
        .insert(current_tid(), (VirtAddr::new(head_ptr as u64), len));
    Ok(0)
}

pub fn sys_get_robust_list(pid: i32, head_ptr_out: usize, len_ptr_out: usize) -> SysResult<usize> {
    let tid = if pid == 0 { current_tid() } else { pid };
    let proc = current_process();
    let (head, len) = proc
        .robust_lists
        .lock()
        .get(&tid)
        .copied()
        .unwrap_or((VirtAddr::ZERO, 0));
    write_user_val(VirtAddr::new(head_ptr_out as u64), &head.as_u64())?;
    write_user_val(VirtAddr::new(len_ptr_out as u64), &(len as u64))?;
    Ok(0)
}
