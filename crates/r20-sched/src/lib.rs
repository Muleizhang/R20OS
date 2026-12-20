//! R20 SMP preemptive scheduler, task/process table, POSIX signals, high-resolution
//! timer wheel, and hashed futex subsystem.
//!
//! # Architecture
//! - [`eevdf`]: Per-CPU runqueues with RT tier (`SCHED_FIFO`/`SCHED_RR`, prio `1..=99`),
//!   augmented treap **EEVDF** scheduler (`O(log n)` earliest-eligible virtual deadline selection
//!   using subtree `min_vruntime` + `O(log n)` affinity-aware non-blocking cross-CPU work-stealing),
//!   CPU affinity masks, and `need_resched` preemption control.
//! - [`task`]: Strict separation of logical [`r20_core::sched_iface::TaskState`] and atomic
//!   physical [`task::CpuOwnership`] (`Unowned` <-> `OnRq` -> `Dispatching` -> `OnCpu`),
//!   scheduling entities, and shareable FD tables.
//! - [`proc`]: PID/TID/PGID/SID tables, `fork`/`vfork`/`clone`/`clone3`, `execve` state reset,
//!   `exit`/`exit_group`, `wait4`/`waitid` zombie reaping + `SIGCHLD`, and [`r20_core::sched_iface::SchedOps`].
//! - [`signal`]: Per-process and per-thread pending signals, `sigmask`, `rt_sigaction`,
//!   `rt_sigprocmask`, `rt_sigpending`, `sigaltstack`, default actions, and arch-agnostic
//!   signal delivery + `rt_sigreturn` state machine.
//! - [`futex`]: 256 cache-line-padded hashed Futex wait buckets supporting `WAIT`/`WAKE`/
//!   `WAIT_BITSET`/`WAKE_BITSET`/`REQUEUE`/`CMP_REQUEUE`/`PRIVATE` with tokenized
//!   [`r20_core::sync::WaitQueue`] wakeup safety.
//! - [`timer`]: Min-heap high-resolution timer wheel for `nanosleep`/`clock_nanosleep`,
//!   futex timeouts, and `poll`/`epoll` timeouts.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod eevdf;
pub mod futex;
pub mod proc;
pub mod signal;
pub mod task;
pub mod timer;

#[cfg(test)]
mod tests;

use alloc::boxed::Box;
use core::sync::atomic::{AtomicUsize, Ordering};

use r20_core::hal::BootInfo;
use r20_core::services::KernelServices;

pub use eevdf::{CpuMask, EevdfEntry, EevdfTree, RqEntry, RtEntry, RtRunQueue, SmpRunQueues};
pub use futex::{FutexKey, FutexTable, FutexWaiterHandle};
pub use proc::{
    Clone3Args, ContextSwitchFn, ExecveParams, Process, ProcessTable, Scheduler, UserMemoryOps,
    VforkCompletion, WaitIdType, WCONTINUED, WEXITED, WNOHANG, WNOWAIT, WSTOPPED, WUNTRACED,
};
pub use signal::{
    default_action, DefaultAction, RtSigFrame, SigAltStack, SigHandlers, SigInfo,
    SignalDeliveryOutcome, SignalFrameSetup, ThreadSignalState, SIG_BLOCK, SIG_SETMASK,
    SIG_UNBLOCK, SS_AUTODISARM, SS_DISABLE, SS_ONSTACK,
};
pub use task::{AtomicCpuOwnership, CpuOwnership, FdTable, SchedEntity, Task};
pub use timer::{TimerAction, TimerId, TimerWheel, TIMER_ABSTIME};

static GLOBAL_SCHED: AtomicUsize = AtomicUsize::new(0);

/// Initialize the global SMP scheduler, bootstrap the initial task (`PID 1 / TID 1`),
/// and register it with [`KernelServices`].
pub fn init(boot_info: &BootInfo) {
    if GLOBAL_SCHED.load(Ordering::Acquire) != 0 {
        return;
    }

    let num_cpus = (boot_info.cpu_count as usize).max(1);
    let boot_cpu = boot_info.boot_cpu_id as usize;
    let sched: &'static Scheduler = Box::leak(Box::new(Scheduler::new(num_cpus, boot_cpu)));
    let ptr = sched as *const Scheduler as usize;

    if GLOBAL_SCHED
        .compare_exchange(0, ptr, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let _ = KernelServices::register_sched(sched);
        r20_core::kinfo!(
            "r20-sched: initialized SMP EEVDF+RT scheduler ({} CPU(s), boot CPU {})",
            sched.num_cpus(),
            sched.boot_cpu()
        );
    }
}

/// Access the globally initialized [`Scheduler`] instance (if [`init`] has been called).
#[inline]
pub fn scheduler() -> Option<&'static Scheduler> {
    let ptr = GLOBAL_SCHED.load(Ordering::Acquire);
    if ptr == 0 {
        None
    } else {
        // SAFETY: `GLOBAL_SCHED` is only written once with a leaked `&'static Scheduler`.
        Some(unsafe { &*(ptr as *const Scheduler) })
    }
}
