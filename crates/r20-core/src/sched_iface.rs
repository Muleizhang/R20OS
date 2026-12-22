//! Scheduler, task/process lifecycle, signal, clone, wait, and futex interface definitions.

use alloc::string::String;
use alloc::sync::Arc;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use crate::addr::VirtAddr;
use crate::errno::{Errno, SysResult};
use crate::hal::TrapRegs;
use crate::mm_iface::AddressSpaceOps;
use crate::sync::WaitToken;
use crate::vfs_iface::FileOps;

pub type Pid = i32;
pub type Tid = i32;

/// Unique kernel task identifier.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TaskId(pub u64);

impl TaskId {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// POSIX / Linux scheduling policies (`SCHED_*`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum SchedPolicy {
    #[default]
    Normal = 0,
    Fifo = 1,
    Rr = 2,
    Batch = 3,
    Idle = 5,
}

/// Standard POSIX signal numbers (1..=64).
pub mod sig {
    pub const SIGHUP: u32 = 1;
    pub const SIGINT: u32 = 2;
    pub const SIGQUIT: u32 = 3;
    pub const SIGILL: u32 = 4;
    pub const SIGTRAP: u32 = 5;
    pub const SIGABRT: u32 = 6;
    pub const SIGBUS: u32 = 7;
    pub const SIGFPE: u32 = 8;
    pub const SIGKILL: u32 = 9;
    pub const SIGUSR1: u32 = 10;
    pub const SIGSEGV: u32 = 11;
    pub const SIGUSR2: u32 = 12;
    pub const SIGPIPE: u32 = 13;
    pub const SIGALRM: u32 = 14;
    pub const SIGTERM: u32 = 15;
    pub const SIGSTKFLT: u32 = 16;
    pub const SIGCHLD: u32 = 17;
    pub const SIGCONT: u32 = 18;
    pub const SIGSTOP: u32 = 19;
    pub const SIGTSTP: u32 = 20;
    pub const SIGTTIN: u32 = 21;
    pub const SIGTTOU: u32 = 22;
    pub const SIGURG: u32 = 23;
    pub const SIGXCPU: u32 = 24;
    pub const SIGXFSZ: u32 = 25;
    pub const SIGVTALRM: u32 = 26;
    pub const SIGPROF: u32 = 27;
    pub const SIGWINCH: u32 = 28;
    pub const SIGIO: u32 = 29;
    pub const SIGPWR: u32 = 30;
    pub const SIGSYS: u32 = 31;
    pub const NSIG: u32 = 64;
}

/// 64-bit POSIX signal bitmask (`sigset_t`), where signal `n` (`1..=64`) maps to bit `n - 1`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct SignalSet(pub u64);

impl SignalSet {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn from_sig(sig: u32) -> Self {
        if sig >= 1 && sig <= 64 {
            Self(1u64 << (sig - 1))
        } else {
            Self(0)
        }
    }

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, sig: u32) -> bool {
        if sig >= 1 && sig <= 64 {
            (self.0 & (1u64 << (sig - 1))) != 0
        } else {
            false
        }
    }

    #[inline]
    pub fn add(&mut self, sig: u32) {
        if sig >= 1 && sig <= 64 {
            self.0 |= 1u64 << (sig - 1);
        }
    }

    #[inline]
    pub fn remove(&mut self, sig: u32) {
        if sig >= 1 && sig <= 64 {
            self.0 &= !(1u64 << (sig - 1));
        }
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Return the lowest-numbered signal present in this set (`1..=64`).
    #[inline]
    pub const fn first_pending(self) -> Option<u32> {
        if self.0 == 0 {
            None
        } else {
            Some(self.0.trailing_zeros() + 1)
        }
    }
}

/// Linux `sigaction` handler action constants and flags.
pub const SIG_DFL: usize = 0;
pub const SIG_IGN: usize = 1;
pub const SA_NOCLDSTOP: usize = 0x0000_0001;
pub const SA_NOCLDWAIT: usize = 0x0000_0002;
pub const SA_SIGINFO: usize = 0x0000_0004;
pub const SA_RESTORER: usize = 0x0400_0000;
pub const SA_ONSTACK: usize = 0x0800_0000;
pub const SA_RESTART: usize = 0x1000_0000;
pub const SA_NODEFER: usize = 0x4000_0000;
pub const SA_RESETHAND: usize = 0x8000_0000;

/// Kernel-internal representation of a registered signal handler.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SigAction {
    pub handler: usize,
    pub flags: usize,
    pub restorer: usize,
    pub mask: SignalSet,
}

/// Task execution state.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum TaskState {
    Ready,
    Running,
    Blocked,
    Stopped,
    Zombie,
}

/// Linux `clone` / `clone3` flags bitmask.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct CloneFlags(pub u64);

impl CloneFlags {
    pub const CSIGNAL_MASK: u64 = 0x0000_00FF;
    pub const VM: Self = Self(0x0000_0100);
    pub const FS: Self = Self(0x0000_0200);
    pub const FILES: Self = Self(0x0000_0400);
    pub const SIGHAND: Self = Self(0x0000_0800);
    pub const VFORK: Self = Self(0x0000_4000);
    pub const PARENT: Self = Self(0x0000_8000);
    pub const THREAD: Self = Self(0x0001_0000);
    pub const NEWNS: Self = Self(0x0002_0000);
    pub const SYSVSEM: Self = Self(0x0004_0000);
    pub const SETTLS: Self = Self(0x0008_0000);
    pub const PARENT_SETTID: Self = Self(0x0010_0000);
    pub const CHILD_CLEARTID: Self = Self(0x0020_0000);
    pub const DETACHED: Self = Self(0x0040_0000);
    pub const CHILD_SETTID: Self = Self(0x0100_0000);

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn exit_signal(self) -> u32 {
        (self.0 & Self::CSIGNAL_MASK) as u32
    }
}

impl BitOr for CloneFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for CloneFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for CloneFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for CloneFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Child termination/stop status returned by `wait4` / `waitpid`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WaitStatus {
    Exited(i32),
    Signaled { sig: u32, core_dumped: bool },
    Stopped(u32),
    Continued,
}

impl WaitStatus {
    /// Encode into standard Linux `wstatus` integer expected by `WIFEXITED`/`WEXITSTATUS`/etc.
    #[inline]
    pub const fn to_linux_wstatus(self) -> i32 {
        match self {
            Self::Exited(code) => (code & 0xff) << 8,
            Self::Signaled { sig, core_dumped } => {
                (sig as i32 & 0x7f) | if core_dumped { 0x80 } else { 0 }
            }
            Self::Stopped(sig) => ((sig as i32 & 0xff) << 8) | 0x7f,
            Self::Continued => 0xffff,
        }
    }
}

/// Parameters for `clone` / `fork` / `vfork` task creation.
#[derive(Clone, Debug, Default)]
pub struct CloneArgs {
    pub flags: CloneFlags,
    pub stack: VirtAddr,
    pub parent_tid_ptr: VirtAddr,
    pub child_tid_ptr: VirtAddr,
    pub tls: usize,
}

/// Scheduler & process management service trait implemented by `r20-sched`.
pub trait SchedOps: Send + Sync {
    fn current_task_id(&self) -> TaskId;
    fn current_pid(&self) -> Pid;
    fn current_tid(&self) -> Tid;
    fn current_ppid(&self) -> Pid;
    fn current_pgid(&self) -> Pid;
    fn current_sid(&self) -> Pid;
    fn current_uid(&self) -> u32 {
        0
    }
    fn current_gid(&self) -> u32 {
        0
    }
    fn current_address_space(&self) -> Option<Arc<dyn AddressSpaceOps>>;
    fn yield_now(&self);
    fn sleep_ns(&self, ns: u64) -> SysResult<()>;
    /// Park the current task using a tokenized [`WaitToken`] from [`crate::sync::WaitQueue`].
    fn park_task(&self, token: WaitToken) -> SysResult<()>;
    /// Park the current task using `token` until woken OR `timeout_ns` elapses (or `EINTR`).
    fn park_task_timeout(&self, token: WaitToken, timeout_ns: u64) -> SysResult<()> {
        let _ = token;
        self.sleep_ns(timeout_ns)
    }
    /// Wake a blocked task by [`TaskId`]. Returns `true` if the task was made runnable.
    fn wake_task(&self, task_id: TaskId) -> bool;
    /// Synchronous-locality wake (`WF_SYNC`): hint that the waker is about to yield/block so
    /// a single woken peer stays on the hot local CPU when idle, avoiding cross-CPU IPIs.
    fn wake_task_sync(&self, task_id: TaskId) -> bool {
        self.wake_task(task_id)
    }
    fn exit_current(&self, code: i32) -> !;
    fn exit_group(&self, code: i32) -> !;
    fn clone_task(&self, args: &CloneArgs, parent_regs: &TrapRegs) -> SysResult<Tid>;
    fn waitpid(&self, pid: Pid, options: u32) -> SysResult<(Pid, WaitStatus)>;
    fn send_signal(&self, pid: Pid, sig: u32) -> SysResult<()>;
    fn send_signal_tid(&self, tid: Tid, sig: u32) -> SysResult<()>;
    fn set_sigaction(&self, sig: u32, act: Option<SigAction>) -> SysResult<SigAction>;
    fn sigprocmask(&self, how: i32, set: Option<SignalSet>) -> SysResult<SignalSet>;
    fn pending_signals(&self) -> SignalSet;
    fn futex_wait(&self, uaddr: VirtAddr, expected: u32, timeout_ns: Option<u64>) -> SysResult<()>;
    fn futex_wake(&self, uaddr: VirtAddr, count: u32) -> SysResult<usize>;
    fn futex_requeue(
        &self,
        uaddr: VirtAddr,
        wake_count: u32,
        requeue_count: u32,
        uaddr2: VirtAddr,
    ) -> SysResult<usize>;
    fn set_tid_address(&self, tidptr: VirtAddr) -> Tid;
    fn set_pgid(&self, pid: Pid, pgid: Pid) -> SysResult<()>;
    fn setsid(&self) -> SysResult<Pid>;
    /// Called from the per-CPU timer interrupt handler to advance time slices and timers.
    fn on_timer_tick(&self, cpu_id: usize);
    fn task_count(&self) -> usize;

    /// Per-task monotonic wake counter incremented by [`Self::wake_task`].
    /// Used by [`crate::sync::WaitQueue::wait_until`] to eliminate lost wakeups between
    /// condition checks and [`Self::park_task`]. Returning `0` falls back to queue-local seq.
    fn current_wake_seq(&self) -> u64 {
        0
    }
    /// Replace the current process's address space (used by `execve`).
    fn set_current_address_space(&self, _aspace: Arc<dyn AddressSpaceOps>) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    /// Current process working directory.
    fn current_cwd(&self) -> String {
        String::from("/")
    }
    /// Update current process working directory (`chdir`/`fchdir`).
    fn set_current_cwd(&self, _path: &str) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    /// Current process file creation mask (`umask`).
    fn current_umask(&self) -> u32 {
        0o022
    }
    /// Update current process umask, returning the previous value.
    fn set_current_umask(&self, _mask: u32) -> u32 {
        0o022
    }
    /// CPU affinity mask getter/setter (`sched_getaffinity` / `sched_setaffinity`).
    fn set_affinity(&self, _pid: Pid, _mask: u64) -> SysResult<()> {
        Ok(())
    }
    fn get_affinity(&self, _pid: Pid) -> SysResult<u64> {
        Ok(u64::MAX)
    }
    /// Scheduler policy/priority getter/setter.
    fn set_scheduler(&self, _pid: Pid, _policy: SchedPolicy, _prio: i32) -> SysResult<()> {
        Ok(())
    }
    fn get_scheduler(&self, _pid: Pid) -> SysResult<(SchedPolicy, i32)> {
        Ok((SchedPolicy::Normal, 0))
    }
    /// Optional per-process FD table hooks when `r20-sched` owns `CLONE_FILES` sharing.
    fn current_fd_get(&self, _fd: i32) -> Option<Arc<dyn FileOps>> {
        None
    }
    fn current_fd_insert(&self, _file: Arc<dyn FileOps>, _cloexec: bool) -> SysResult<i32> {
        Err(Errno::ENOSYS)
    }
    fn current_fd_close(&self, _fd: i32) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    /// Persist the current thread's user-space TLS pointer (e.g. `arch_prctl(ARCH_SET_FS)`)
    /// so subsequent context switches restore it via `ArchHalOps::set_user_tls`.
    fn set_current_tls(&self, _tls: usize) {}
    /// Persist the current thread's user-space `GS_BASE` (`arch_prctl(ARCH_SET_GS)`)
    /// so subsequent context switches restore it via `ArchHalOps::set_user_gs_base`.
    fn set_current_gs_base(&self, _gs: usize) {}
    /// Reset scheduler-owned process/thread state on `execve`: reset caught signal handlers to
    /// `SIG_DFL` (preserving `SIG_IGN`), clear `sigaltstack`/`clear_child_tid`/`robust_list`/`tls`,
    /// update comm name, terminate sibling threads, and wake any `vfork` parent.
    fn on_execve(&self, _name: &str) {}
    /// Atomically dequeue one pending signal matching `mask` (from thread-private or process-shared
    /// pending sets) without delivering a handler — used by `signalfd` / `rt_sigtimedwait`.
    fn dequeue_pending_signal(&self, _mask: SignalSet) -> SysResult<Option<u32>> {
        Err(Errno::ENOSYS)
    }
    /// Take any deferred user `CLONE_CHILD_SETTID` pointer to write inside the child's own address
    /// space on first user return (prevents parent writing into the wrong MM after `fork`!).
    fn take_pending_child_tid(&self) -> Option<usize> {
        None
    }
    /// Extended futex wait supporting bitsets (`FUTEX_WAIT_BITSET`), private/shared key scoping,
    /// and `CLOCK_REALTIME` vs `CLOCK_MONOTONIC` absolute timeouts.
    fn futex_wait_ex(
        &self,
        uaddr: usize,
        expected: u32,
        timeout_ns: Option<u64>,
        _bitset: u32,
        _private: bool,
        _realtime_clock: bool,
    ) -> SysResult<()> {
        self.futex_wait(VirtAddr::new(uaddr as u64), expected, timeout_ns)
    }
    /// Extended futex wake supporting bitsets (`FUTEX_WAKE_BITSET`) and private/shared key scoping.
    fn futex_wake_ex(
        &self,
        uaddr: usize,
        count: usize,
        _bitset: u32,
        _private: bool,
    ) -> SysResult<usize> {
        self.futex_wake(VirtAddr::new(uaddr as u64), count.min(u32::MAX as usize) as u32)
    }
    /// Extended futex requeue supporting `FUTEX_CMP_REQUEUE` (`cmp_val`) and private/shared scoping.
    fn futex_requeue_ex(
        &self,
        uaddr: usize,
        max_wake: usize,
        max_requeue: usize,
        uaddr2: usize,
        _cmp_val: Option<u32>,
        _private: bool,
    ) -> SysResult<usize> {
        self.futex_requeue(
            VirtAddr::new(uaddr as u64),
            max_wake.min(u32::MAX as usize) as u32,
            max_requeue.min(u32::MAX as usize) as u32,
            VirtAddr::new(uaddr2 as u64),
        )
    }
    /// Linux `FUTEX_WAKE_OP` atomic read-modify-write + dual-address wake.
    fn futex_wake_op(
        &self,
        _uaddr: usize,
        _max_wake: usize,
        _uaddr2: usize,
        _max_wake2: usize,
        _op: u32,
        _private: bool,
    ) -> SysResult<usize> {
        Err(Errno::ENOSYS)
    }
    /// Queue a synchronous/directed signal to `tid` with explicit `siginfo_t` metadata
    /// (`si_code`, `si_addr` such as `SEGV_MAPERR`/`SEGV_ACCERR` + faulting VA).
    fn send_signal_tid_info(
        &self,
        tid: Tid,
        sig: u32,
        _code: i32,
        _addr: u64,
    ) -> SysResult<()> {
        self.send_signal_tid(tid, sig)
    }
    /// Consume pending `siginfo_t` metadata `(sig, si_code, si_addr, si_pid, si_uid)` for the
    /// current task right before constructing an `SA_SIGINFO` signal frame.
    fn take_fault_siginfo(&self) -> Option<(u32, i32, u64, Pid, u32)> {
        None
    }
}
