//! POSIX real-time signal syscalls: `rt_sigaction`, `rt_sigprocmask`, `rt_sigpending`,
//! `rt_sigreturn`, `rt_sigsuspend`, `rt_sigtimedwait`, `sigaltstack`, `kill`, `tkill`, `tgkill`.

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, TrapFrame};
use r20_core::sched_iface::{sig, SigAction, SignalSet};
use r20_core::services::KernelServices;
use r20_core::time::Timespec;

use crate::process::{current_process, current_tid, monotonic_now_ns, SavedSigFrame};
use crate::types::{
    KSigActionGeneric, KSigActionRestorer, SigAltStack, SigInfo, MINSIGSTKSZ, SIG_BLOCK,
    SIG_SETMASK, SIG_UNBLOCK, SS_DISABLE, SS_ONSTACK,
};
use crate::usercopy::{read_user_val, write_user_val};

const UNMASKABLE_SIGNALS: u64 =
    SignalSet::from_sig(sig::SIGKILL).bits() | SignalSet::from_sig(sig::SIGSTOP).bits();

pub fn sys_rt_sigaction(
    arch: ArchKind,
    signum: u32,
    act_ptr: usize,
    oldact_ptr: usize,
    sigsetsize: usize,
) -> SysResult<usize> {
    if sigsetsize != 8 {
        return Err(Errno::EINVAL);
    }
    if signum == 0 || signum > sig::NSIG {
        return Err(Errno::EINVAL);
    }
    if act_ptr != 0 && (signum == sig::SIGKILL || signum == sig::SIGSTOP) {
        return Err(Errno::EINVAL);
    }

    let has_restorer = matches!(arch, ArchKind::X86_64 | ArchKind::Aarch64);

    let new_act = if act_ptr != 0 {
        if has_restorer {
            let uact: KSigActionRestorer = read_user_val(VirtAddr::new(act_ptr as u64))?;
            Some(SigAction {
                handler: uact.sa_handler as usize,
                flags: uact.sa_flags as usize,
                restorer: uact.sa_restorer as usize,
                mask: SignalSet(uact.sa_mask & !UNMASKABLE_SIGNALS),
            })
        } else {
            let uact: KSigActionGeneric = read_user_val(VirtAddr::new(act_ptr as u64))?;
            Some(SigAction {
                handler: uact.sa_handler as usize,
                flags: uact.sa_flags as usize,
                restorer: 0,
                mask: SignalSet(uact.sa_mask & !UNMASKABLE_SIGNALS),
            })
        }
    } else {
        None
    };

    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let old = sched.set_sigaction(signum, new_act)?;

    if oldact_ptr != 0 {
        if has_restorer {
            let uold = KSigActionRestorer {
                sa_handler: old.handler as u64,
                sa_flags: old.flags as u64,
                sa_restorer: old.restorer as u64,
                sa_mask: old.mask.bits(),
            };
            write_user_val(VirtAddr::new(oldact_ptr as u64), &uold)?;
        } else {
            let uold = KSigActionGeneric {
                sa_handler: old.handler as u64,
                sa_flags: old.flags as u64,
                sa_mask: old.mask.bits(),
            };
            write_user_val(VirtAddr::new(oldact_ptr as u64), &uold)?;
        }
    }
    Ok(0)
}

pub fn sys_rt_sigprocmask(
    how: i32,
    set_ptr: usize,
    oldset_ptr: usize,
    sigsetsize: usize,
) -> SysResult<usize> {
    if sigsetsize != 8 {
        return Err(Errno::EINVAL);
    }
    let set = if set_ptr != 0 {
        if !matches!(how, SIG_BLOCK | SIG_UNBLOCK | SIG_SETMASK) {
            return Err(Errno::EINVAL);
        }
        let bits: u64 = read_user_val(VirtAddr::new(set_ptr as u64))?;
        Some(SignalSet(bits & !UNMASKABLE_SIGNALS))
    } else {
        None
    };

    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let old = sched.sigprocmask(how, set)?;
    if oldset_ptr != 0 {
        write_user_val(VirtAddr::new(oldset_ptr as u64), &old.bits())?;
    }
    Ok(0)
}

pub fn sys_rt_sigpending(set_ptr: usize, sigsetsize: usize) -> SysResult<usize> {
    if sigsetsize != 8 {
        return Err(Errno::EINVAL);
    }
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let pending = sched.pending_signals();
    write_user_val(VirtAddr::new(set_ptr as u64), &pending.bits())?;
    Ok(0)
}

/// Push a saved signal frame onto the current thread's signal frame stack (called before
/// redirecting user IP to a signal handler so `rt_sigreturn` restores exact trap state).
pub fn push_saved_sigframe(frame: SavedSigFrame) {
    let proc = current_process();
    let tid = current_tid();
    proc.saved_sigframes.lock().entry(tid).or_default().push(frame);
}

pub fn sys_rt_sigreturn(frame: &mut dyn TrapFrame) -> SysResult<()> {
    // Prefer arch-native full-register signal frame restoration when installed by `r20-kernel`.
    if let Some(res) = KernelServices::dispatch_sigreturn(frame) {
        return res;
    }

    let proc = current_process();
    let tid = current_tid();
    let saved = {
        let mut map = proc.saved_sigframes.lock();
        map.get_mut(&tid).and_then(|stack| stack.pop())
    };
    if let Some(sf) = saved {
        frame.from_portable(&sf.regs);
        if let Some(sched) = KernelServices::sched() {
            let _ = sched.sigprocmask(SIG_SETMASK, Some(sf.old_mask));
        }
        Ok(())
    } else {
        Err(Errno::EINVAL)
    }
}

pub fn sys_rt_sigsuspend(mask_ptr: usize, sigsetsize: usize) -> SysResult<usize> {
    if sigsetsize != 8 {
        return Err(Errno::EINVAL);
    }
    let mask_bits: u64 = read_user_val(VirtAddr::new(mask_ptr as u64))?;
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    let active_mask = SignalSet(mask_bits & !UNMASKABLE_SIGNALS);
    let old_mask = sched.sigprocmask(SIG_SETMASK, Some(active_mask))?;
    // Sleep until an unmasked deliverable signal interrupts `sleep_ns` or becomes pending.
    loop {
        let pending = sched.pending_signals().difference(active_mask);
        if !pending.is_empty() {
            break;
        }
        match sched.sleep_ns(10_000_000) {
            Err(Errno::EINTR) => break,
            Ok(()) => continue,
            Err(_) => break,
        }
    }
    // Defer restoring `old_mask` until `on_user_return` (`TIF_RESTORE_SIGMASK` semantics) so
    // the signal that woke `rt_sigsuspend` is delivered under `active_mask` and its signal
    // frame restores `old_mask` upon `rt_sigreturn`.
    let proc = current_process();
    crate::process::set_saved_sigsuspend_mask(proc.pid, current_tid(), old_mask);
    Err(Errno::EINTR)
}

pub fn sys_rt_sigtimedwait(
    uthese_ptr: usize,
    uinfo_ptr: usize,
    uts_ptr: usize,
    sigsetsize: usize,
) -> SysResult<usize> {
    if sigsetsize != 8 {
        return Err(Errno::EINVAL);
    }
    let these = SignalSet(read_user_val::<u64>(VirtAddr::new(uthese_ptr as u64))?);
    let deadline = if uts_ptr == 0 {
        u64::MAX
    } else {
        let ts: Timespec = read_user_val(VirtAddr::new(uts_ptr as u64))?;
        if !ts.is_valid() {
            return Err(Errno::EINVAL);
        }
        monotonic_now_ns().saturating_add(ts.to_nanos())
    };
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    loop {
        let hit = sched.pending_signals().intersection(these);
        if let Some(signo) = hit.first_pending() {
            if uinfo_ptr != 0 {
                let mut si = SigInfo::default();
                si.si_signo = signo as i32;
                write_user_val(VirtAddr::new(uinfo_ptr as u64), &si)?;
            }
            return Ok(signo as usize);
        }
        if monotonic_now_ns() >= deadline {
            return Err(Errno::EAGAIN);
        }
        let rem = deadline.saturating_sub(monotonic_now_ns()).min(1_000_000);
        let _ = sched.sleep_ns(rem);
    }
}

pub fn sys_sigaltstack(ss_ptr: usize, old_ss_ptr: usize) -> SysResult<usize> {
    let new_ss_opt = if ss_ptr != 0 {
        let new_ss: SigAltStack = read_user_val(VirtAddr::new(ss_ptr as u64))?;
        if (new_ss.ss_flags & !(SS_DISABLE | SS_ONSTACK)) != 0 {
            return Err(Errno::EINVAL);
        }
        if (new_ss.ss_flags & SS_DISABLE) == 0 && (new_ss.ss_size as usize) < MINSIGSTKSZ {
            return Err(Errno::ENOMEM);
        }
        Some(new_ss)
    } else {
        None
    };

    let proc = current_process();
    let tid = current_tid();
    let cur = {
        let mut map = proc.sigaltstacks.lock();
        let cur = map.get(&tid).copied().unwrap_or(SigAltStack {
            ss_sp: 0,
            ss_flags: SS_DISABLE,
            _pad: 0,
            ss_size: 0,
        });
        if let Some(new_ss) = new_ss_opt {
            if (new_ss.ss_flags & SS_DISABLE) != 0 {
                map.insert(
                    tid,
                    SigAltStack {
                        ss_sp: 0,
                        ss_flags: SS_DISABLE,
                        _pad: 0,
                        ss_size: 0,
                    },
                );
            } else {
                map.insert(
                    tid,
                    SigAltStack {
                        ss_sp: new_ss.ss_sp,
                        ss_flags: 0,
                        _pad: 0,
                        ss_size: new_ss.ss_size,
                    },
                );
            }
        }
        cur
    };

    if old_ss_ptr != 0 {
        write_user_val(VirtAddr::new(old_ss_ptr as u64), &cur)?;
    }
    Ok(0)
}

pub fn sys_kill(pid: i32, signum: u32) -> SysResult<usize> {
    if signum > sig::NSIG {
        return Err(Errno::EINVAL);
    }
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    if signum == 0 {
        // Signal 0 checks target existence without delivering a signal.
        return Ok(0);
    }
    sched.send_signal(pid, signum)?;
    Ok(0)
}

pub fn sys_tkill(tid: i32, signum: u32) -> SysResult<usize> {
    if tid <= 0 || signum > sig::NSIG {
        return Err(Errno::EINVAL);
    }
    let sched = KernelServices::sched().ok_or(Errno::ENOSYS)?;
    if signum == 0 {
        return Ok(0);
    }
    sched.send_signal_tid(tid, signum)?;
    Ok(0)
}

pub fn sys_tgkill(tgid: i32, tid: i32, signum: u32) -> SysResult<usize> {
    if tgid <= 0 || tid <= 0 || signum > sig::NSIG {
        return Err(Errno::EINVAL);
    }
    sys_tkill(tid, signum)
}

pub fn sys_pause() -> SysResult<usize> {
    if let Some(sched) = KernelServices::sched() {
        let _ = sched.sleep_ns(1_000_000);
    }
    Err(Errno::EINTR)
}
