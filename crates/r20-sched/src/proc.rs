//! Process/thread tables (`PID`/`TID`/`PGID`/`SID`), `fork`/`vfork`/`clone`/`clone3`,
//! `execve` state reset, `exit`/`exit_group`, `wait4`/`waitid` zombie reaping + `SIGCHLD`,
//! signal dispatch integration, futex operations, and full [`SchedOps`] implementation.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::TrapRegs;
use r20_core::mm_iface::AddressSpaceOps;
use r20_core::sched_iface::{
    sig, CloneArgs, CloneFlags, Pid, SchedOps, SchedPolicy, SigAction, SignalSet, TaskId,
    TaskState, Tid, WaitStatus, SA_NOCLDSTOP, SA_NOCLDWAIT, SIG_DFL, SIG_IGN,
};
use r20_core::services::KernelServices;
use r20_core::sync::{current_cpu_id, CachePadded, IrqSpinLock, LockRank, WaitQueue, WaitToken};
use r20_core::time::{ClockId, Timespec};
use r20_core::vfs_iface::FileOps;

use crate::eevdf::{CpuMask, RqEntry, RunningTaskMeta, SmpRunQueues, RESCHED_IPI_VECTOR};
use crate::futex::{
    FutexKey, FutexTable, FUTEX_BITSET_MATCH_ANY, FUTEX_CLOCK_REALTIME, FUTEX_CMD_MASK,
    FUTEX_CMP_REQUEUE, FUTEX_PRIVATE_FLAG, FUTEX_REQUEUE, FUTEX_WAIT, FUTEX_WAIT_BITSET,
    FUTEX_WAKE, FUTEX_WAKE_BITSET, FUTEX_WAKE_OP,
};
use crate::signal::{
    default_action, is_valid_signal, DefaultAction, SigAltStack, SigHandlers, SigInfo,
    SignalDeliveryOutcome, ThreadSignalState, CLD_CONTINUED, CLD_DUMPED, CLD_EXITED, CLD_KILLED,
    CLD_STOPPED, STOP_SIGNALS,
};
use crate::task::{CpuOwnership, SchedEntity, Task, TASK_COMM_LEN};
use crate::timer::{TimerAction, TimerId, TimerWheel, DEFAULT_TICK_NS, TIMER_ABSTIME};

/// `wait4` / `waitpid` / `waitid` option bitflags.
pub const WNOHANG: u32 = 0x0000_0001;
pub const WUNTRACED: u32 = 0x0000_0002;
pub const WSTOPPED: u32 = 0x0000_0002;
pub const WEXITED: u32 = 0x0000_0004;
pub const WCONTINUED: u32 = 0x0000_0008;
pub const WNOWAIT: u32 = 0x0100_0000;

/// Linux `waitid(2)` `idtype_t` selector.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WaitIdType {
    All = 0,
    Pid = 1,
    Pgid = 2,
}

impl WaitIdType {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::All),
            1 => Some(Self::Pid),
            2 => Some(Self::Pgid),
            _ => None,
        }
    }
}

/// Linux `clone3(2)` extended argument structure.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Clone3Args {
    pub flags: u64,
    pub pidfd: u64,
    pub child_tid: u64,
    pub parent_tid: u64,
    pub exit_signal: u64,
    pub stack: u64,
    pub stack_size: u64,
    pub tls: u64,
    pub set_tid: u64,
    pub set_tid_size: u64,
    pub cgroup: u64,
}

impl Clone3Args {
    /// Convert `clone3` arguments into [`CloneArgs`].
    /// Computes `stack_top = stack + stack_size` when a stack base is supplied.
    pub fn to_clone_args(&self) -> SysResult<CloneArgs> {
        if self.exit_signal > sig::NSIG as u64 {
            return Err(Errno::EINVAL);
        }
        if (self.flags & CloneFlags::CSIGNAL_MASK) != 0 {
            return Err(Errno::EINVAL);
        }
        if self.stack != 0 && self.stack_size == 0 {
            return Err(Errno::EINVAL);
        }
        let stack_top = if self.stack != 0 {
            self.stack
                .checked_add(self.stack_size)
                .ok_or(Errno::EINVAL)?
        } else {
            0
        };
        Ok(CloneArgs {
            flags: CloneFlags(self.flags | (self.exit_signal & CloneFlags::CSIGNAL_MASK)),
            stack: VirtAddr::new(stack_top),
            parent_tid_ptr: VirtAddr::new(self.parent_tid),
            child_tid_ptr: VirtAddr::new(self.child_tid),
            tls: self.tls as usize,
        })
    }
}

/// Parameters for resetting task/process state on `execve`.
pub struct ExecveParams<'a> {
    pub name: &'a str,
    pub new_addr_space: Option<Arc<dyn AddressSpaceOps>>,
    pub entry_ip: usize,
    pub stack_sp: usize,
}

/// Architecture context-switch callback invoked by `schedule_cpu(cpu)` when switching tasks.
pub type ContextSwitchFn = fn(prev: TaskId, next: TaskId);

/// Pluggable user memory word reader/writer for futex & `SETTID`/`CLEARTID`.
/// Defaults to `KernelServices::hal().usercopy_from/to` when no custom hook is registered.
pub trait UserMemoryOps: Send + Sync {
    fn read_u32(&self, addr: VirtAddr) -> SysResult<u32>;
    fn write_u32(&self, addr: VirtAddr, val: u32) -> SysResult<()>;
}

/// Completion object synchronizing a `vfork` parent until the child calls `execve` or exits.
pub struct VforkCompletion {
    done: AtomicBool,
    waitq: WaitQueue,
}

impl VforkCompletion {
    pub const fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
            waitq: WaitQueue::new(),
        }
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    pub fn complete(&self) {
        if !self.done.swap(true, Ordering::AcqRel) {
            self.waitq.wake_all();
        }
    }

    pub fn waitq(&self) -> &WaitQueue {
        &self.waitq
    }
}

impl Default for VforkCompletion {
    fn default() -> Self {
        Self::new()
    }
}

/// Process (POSIX thread group) state indexed by `pid` (equal to the leader's `tid`).
pub struct Process {
    pub pid: Pid,
    pub ppid: Pid,
    pub pgid: Pid,
    pub sid: Pid,
    pub uid: u32,
    pub euid: u32,
    pub suid: u32,
    pub gid: u32,
    pub egid: u32,
    pub sgid: u32,
    pub umask: u32,
    pub cwd: String,
    /// Process-directed pending signals (`kill` / `SIGCHLD`).
    pub shared_pending: SignalSet,
    /// Pending process-directed `SA_SIGINFO` metadata `(sig, si_code, si_addr, si_pid, si_uid)`.
    pub pending_siginfo: Option<(u32, i32, u64, Pid, u32)>,
    /// Live threads belonging to this thread group.
    pub threads: Vec<TaskId>,
    /// All threads ever belonging to this thread group still in `ProcessTable` (cleaned up on reap).
    pub all_threads: Vec<TaskId>,
    /// Direct child process PIDs.
    pub children: Vec<Pid>,
    /// Signal delivered to parent upon termination (typically `SIGCHLD`).
    pub exit_signal: u32,
    /// True once all threads in the thread group have exited.
    pub exited: bool,
    pub exit_status: Option<WaitStatus>,
    /// Job-control stop / continue state for `wait4(WUNTRACED | WCONTINUED)`.
    pub stopped: bool,
    pub stop_sig: u32,
    pub stop_reported: bool,
    pub continued_unreported: bool,
    /// Optional `vfork` completion notified on `execve` or process exit.
    pub vfork_done: Option<Arc<VforkCompletion>>,
    /// Wait queue notified whenever a child exits, stops, or continues.
    pub child_waitq: Arc<WaitQueue>,
}

impl Process {
    pub fn new(
        pid: Pid,
        ppid: Pid,
        pgid: Pid,
        sid: Pid,
        leader_id: TaskId,
        exit_signal: u32,
    ) -> Self {
        Self::new_with_cwd(
            pid,
            ppid,
            pgid,
            sid,
            leader_id,
            exit_signal,
            String::from("/"),
        )
    }

    pub fn new_with_cwd(
        pid: Pid,
        ppid: Pid,
        pgid: Pid,
        sid: Pid,
        leader_id: TaskId,
        exit_signal: u32,
        cwd: String,
    ) -> Self {
        let mut threads = Vec::with_capacity(1);
        threads.push(leader_id);
        let mut all_threads = Vec::with_capacity(1);
        all_threads.push(leader_id);
        Self {
            pid,
            ppid,
            pgid,
            sid,
            uid: 0,
            euid: 0,
            suid: 0,
            gid: 0,
            egid: 0,
            sgid: 0,
            umask: 0o022,
            cwd,
            shared_pending: SignalSet::EMPTY,
            pending_siginfo: None,
            threads,
            all_threads,
            children: Vec::new(),
            exit_signal,
            exited: false,
            exit_status: None,
            stopped: false,
            stop_sig: 0,
            stop_reported: false,
            continued_unreported: false,
            vfork_done: None,
            child_waitq: Arc::new(WaitQueue::new()),
        }
    }

    pub fn queue_shared_signal(&mut self, sig_num: u32) {
        if sig_num == sig::SIGCONT {
            self.shared_pending = self.shared_pending.difference(STOP_SIGNALS);
        } else if STOP_SIGNALS.contains(sig_num) {
            self.shared_pending.remove(sig::SIGCONT);
        }
        self.shared_pending.add(sig_num);
    }
}

/// Direct-indexed fast slot table size for `O(1)` PID/TID lookups without `BTreeMap` traversal.
const FAST_PROC_SLOTS: usize = 512;

/// Number of hash slots for lock-free pending signal hints (`tid & 255` / `pid & 255`).
const SIG_HINT_SLOTS: usize = 256;

struct ProcessTableInner {
    fast_tasks: Vec<Option<Arc<Task>>>,
    fast_procs: Vec<Option<Arc<IrqSpinLock<Process>>>>,
    tasks: BTreeMap<TaskId, Arc<Task>>,
    tid_map: BTreeMap<Tid, TaskId>,
    processes: BTreeMap<Pid, Arc<IrqSpinLock<Process>>>,
    pgroups: BTreeMap<Pid, Vec<Pid>>,
    sessions: BTreeMap<Pid, Vec<Pid>>,
}

impl ProcessTableInner {
    const fn new() -> Self {
        Self {
            fast_tasks: Vec::new(),
            fast_procs: Vec::new(),
            tasks: BTreeMap::new(),
            tid_map: BTreeMap::new(),
            processes: BTreeMap::new(),
            pgroups: BTreeMap::new(),
            sessions: BTreeMap::new(),
        }
    }

    #[inline]
    fn ensure_fast_tables(&mut self) {
        if self.fast_tasks.is_empty() {
            self.fast_tasks.resize_with(FAST_PROC_SLOTS, || None);
            self.fast_procs.resize_with(FAST_PROC_SLOTS, || None);
        }
    }

    #[inline]
    fn fast_task(&self, id: u64) -> Option<&Arc<Task>> {
        let idx = id as usize;
        if idx < self.fast_tasks.len() {
            self.fast_tasks[idx].as_ref()
        } else {
            self.tasks.get(&TaskId::new(id))
        }
    }

    #[inline]
    fn fast_proc(&self, pid: Pid) -> Option<&Arc<IrqSpinLock<Process>>> {
        if pid >= 0 {
            let idx = pid as usize;
            if idx < self.fast_procs.len() {
                return self.fast_procs[idx].as_ref();
            }
        }
        self.processes.get(&pid)
    }

    fn is_id_in_use(&self, id: i32) -> bool {
        if id <= 0 {
            return true;
        }
        let idx = id as usize;
        if idx < self.fast_tasks.len()
            && (self.fast_tasks[idx].is_some() || self.fast_procs[idx].is_some())
        {
            return true;
        }
        self.tid_map.contains_key(&id)
            || self.processes.contains_key(&id)
            || self.pgroups.contains_key(&id)
            || self.sessions.contains_key(&id)
    }

    fn insert_task_slot(&mut self, task: Arc<Task>) {
        self.ensure_fast_tables();
        let tid = task.tid;
        let task_id = task.id;
        let idx = task_id.as_u64() as usize;
        if idx < self.fast_tasks.len() {
            self.fast_tasks[idx] = Some(Arc::clone(&task));
        }
        self.tasks.insert(task_id, task);
        self.tid_map.insert(tid, task_id);
    }

    fn remove_task_slot(&mut self, task_id: TaskId) -> Option<Arc<Task>> {
        let idx = task_id.as_u64() as usize;
        if idx < self.fast_tasks.len() {
            self.fast_tasks[idx] = None;
        }
        let removed = self.tasks.remove(&task_id);
        if let Some(ref t) = removed {
            self.tid_map.remove(&t.tid);
        }
        removed
    }

    fn insert_proc_slot(&mut self, pid: Pid, proc_arc: Arc<IrqSpinLock<Process>>) {
        self.ensure_fast_tables();
        if pid >= 0 {
            let idx = pid as usize;
            if idx < self.fast_procs.len() {
                self.fast_procs[idx] = Some(Arc::clone(&proc_arc));
            }
        }
        self.processes.insert(pid, proc_arc);
    }

    fn remove_proc_slot(&mut self, pid: Pid) -> Option<Arc<IrqSpinLock<Process>>> {
        if pid >= 0 {
            let idx = pid as usize;
            if idx < self.fast_procs.len() {
                self.fast_procs[idx] = None;
            }
        }
        self.processes.remove(&pid)
    }

    fn add_to_pgroup(&mut self, pgid: Pid, pid: Pid) {
        let members = self.pgroups.entry(pgid).or_default();
        if !members.contains(&pid) {
            members.push(pid);
        }
    }

    fn remove_from_pgroup(&mut self, pgid: Pid, pid: Pid) {
        if let Some(members) = self.pgroups.get_mut(&pgid) {
            members.retain(|&p| p != pid);
            if members.is_empty() {
                self.pgroups.remove(&pgid);
            }
        }
    }

    fn add_to_session(&mut self, sid: Pid, pid: Pid) {
        let members = self.sessions.entry(sid).or_default();
        if !members.contains(&pid) {
            members.push(pid);
        }
    }

    fn remove_from_session(&mut self, sid: Pid, pid: Pid) {
        if let Some(members) = self.sessions.get_mut(&sid) {
            members.retain(|&p| p != pid);
            if members.is_empty() {
                self.sessions.remove(&sid);
            }
        }
    }
}

/// Global PID/TID/PGID/SID registry protected at [`LockRank::Process`].
pub struct ProcessTable {
    next_id: AtomicI32,
    inner: IrqSpinLock<ProcessTableInner>,
}

impl Default for ProcessTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessTable {
    pub const fn new() -> Self {
        Self {
            next_id: AtomicI32::new(2),
            inner: IrqSpinLock::with_rank(ProcessTableInner::new(), LockRank::Process),
        }
    }

    /// Allocate a fresh unique PID/TID (`>= 2`, wrapping cleanly around `32768..i32::MAX`).
    pub fn alloc_tid(&self) -> Tid {
        let guard = self.inner.lock();
        loop {
            let candidate = self.next_id.fetch_add(1, Ordering::Relaxed);
            if candidate <= 1 || candidate >= i32::MAX - 16 {
                let _ = self.next_id.compare_exchange(
                    candidate.wrapping_add(1),
                    2,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                continue;
            }
            if !guard.is_id_in_use(candidate) {
                return candidate;
            }
        }
    }

    pub fn insert_process_and_task(&self, proc: Process, task: Arc<Task>) {
        let pid = proc.pid;
        let pgid = proc.pgid;
        let sid = proc.sid;
        let proc_arc = Arc::new(IrqSpinLock::with_rank(proc, LockRank::Process));

        let mut inner = self.inner.lock();
        inner.insert_task_slot(task);
        inner.insert_proc_slot(pid, proc_arc);
        inner.add_to_pgroup(pgid, pid);
        inner.add_to_session(sid, pid);
    }

    /// Insert a new child process + task AND look up `parent_pid`'s process handle in a single lock.
    pub fn insert_process_task_and_get_parent(
        &self,
        proc: Process,
        task: Arc<Task>,
        parent_pid: Pid,
    ) -> Option<Arc<IrqSpinLock<Process>>> {
        let pid = proc.pid;
        let pgid = proc.pgid;
        let sid = proc.sid;
        let proc_arc = Arc::new(IrqSpinLock::with_rank(proc, LockRank::Process));

        let mut inner = self.inner.lock();
        inner.insert_task_slot(task);
        inner.insert_proc_slot(pid, proc_arc);
        inner.add_to_pgroup(pgid, pid);
        inner.add_to_session(sid, pid);
        inner.fast_proc(parent_pid).cloned()
    }

    pub fn insert_thread(&self, task: Arc<Task>) {
        let mut inner = self.inner.lock();
        inner.insert_task_slot(task);
    }

    pub fn get_task(&self, task_id: TaskId) -> Option<Arc<Task>> {
        self.inner.lock().fast_task(task_id.as_u64()).cloned()
    }

    pub fn get_task_by_tid(&self, tid: Tid) -> Option<Arc<Task>> {
        if tid <= 0 {
            return None;
        }
        let inner = self.inner.lock();
        if let Some(t) = inner.fast_task(tid as u64) {
            if t.tid == tid {
                return Some(Arc::clone(t));
            }
        }
        let id = *inner.tid_map.get(&tid)?;
        inner.tasks.get(&id).cloned()
    }

    pub fn get_process(&self, pid: Pid) -> Option<Arc<IrqSpinLock<Process>>> {
        self.inner.lock().fast_proc(pid).cloned()
    }

    /// Fetch both `Task` and its owning `Process` in a single `ProcessTable` lock acquisition.
    pub fn get_task_and_process(
        &self,
        task_id: TaskId,
    ) -> Option<(Arc<Task>, Arc<IrqSpinLock<Process>>)> {
        let inner = self.inner.lock();
        let task = inner.fast_task(task_id.as_u64())?.clone();
        let proc_arc = inner.fast_proc(task.tgid)?.clone();
        Some((task, proc_arc))
    }

    pub fn pgroup_members(&self, pgid: Pid) -> Vec<Pid> {
        self.inner
            .lock()
            .pgroups
            .get(&pgid)
            .cloned()
            .unwrap_or_default()
    }

    pub fn session_members(&self, sid: Pid) -> Vec<Pid> {
        self.inner
            .lock()
            .sessions
            .get(&sid)
            .cloned()
            .unwrap_or_default()
    }

    pub fn all_pids(&self) -> Vec<Pid> {
        self.inner.lock().processes.keys().copied().collect()
    }

    pub fn task_count(&self) -> usize {
        self.inner.lock().tasks.len()
    }

    pub fn process_count(&self) -> usize {
        self.inner.lock().processes.len()
    }

    pub fn remove_task_entry(&self, task_id: TaskId) {
        let removed = {
            let mut inner = self.inner.lock();
            inner.remove_task_slot(task_id)
        };
        drop(removed);
    }

    /// Reap a terminated process and all of its remaining zombie task entries, returning
    /// `(leftover_proc_pending_bits_count, Vec<(tid, leftover_thread_pending_bits_count)>)`
    /// so the scheduler can keep lock-free signal hint counters exact.
    pub fn reap_process_with_sig_counts(&self, pid: Pid) -> (u32, Vec<(Tid, u32)>) {
        let proc_arc = {
            let mut inner = self.inner.lock();
            inner.remove_proc_slot(pid)
        };
        let Some(proc_arc) = proc_arc else {
            return (0, Vec::new());
        };
        let (pgid, sid, all_threads, proc_pending_cnt) = {
            let mut p = proc_arc.lock();
            let cnt = p.shared_pending.bits().count_ones();
            p.shared_pending = SignalSet::EMPTY;
            (p.pgid, p.sid, core::mem::take(&mut p.all_threads), cnt)
        };
        let mut removed_tasks = Vec::with_capacity(all_threads.len());
        {
            let mut inner = self.inner.lock();
            inner.remove_from_pgroup(pgid, pid);
            inner.remove_from_session(sid, pid);
            for tid in all_threads {
                if let Some(t) = inner.remove_task_slot(tid) {
                    removed_tasks.push(t);
                }
            }
        }
        let mut thread_counts = Vec::new();
        for t in removed_tasks {
            let cnt = {
                let mut ti = t.inner.lock();
                let c = ti.signals.pending.bits().count_ones();
                ti.signals.pending = SignalSet::EMPTY;
                c
            };
            if cnt > 0 {
                thread_counts.push((t.tid, cnt));
            }
        }
        (proc_pending_cnt, thread_counts)
    }

    /// Reap a terminated process and all of its remaining zombie task entries.
    pub fn reap_process(&self, pid: Pid) {
        let _ = self.reap_process_with_sig_counts(pid);
    }

    pub fn move_process_pgroup(&self, pid: Pid, old_pgid: Pid, new_pgid: Pid) {
        let mut inner = self.inner.lock();
        inner.remove_from_pgroup(old_pgid, pid);
        inner.add_to_pgroup(new_pgid, pid);
    }

    pub fn move_process_session(
        &self,
        pid: Pid,
        old_pgid: Pid,
        old_sid: Pid,
        new_sid: Pid,
    ) {
        let mut inner = self.inner.lock();
        inner.remove_from_pgroup(old_pgid, pid);
        inner.remove_from_session(old_sid, pid);
        inner.add_to_pgroup(new_sid, pid);
        inner.add_to_session(new_sid, pid);
    }
}

// ============================================================================
// Unified SMP Scheduler implementing SchedOps
// ============================================================================

/// Complete R20 SMP scheduler, process/thread manager, signal dispatcher,
/// high-resolution timer wheel, and futex wait subsystem.
pub struct Scheduler {
    runqueues: SmpRunQueues,
    procs: ProcessTable,
    timers: TimerWheel,
    futexes: FutexTable,
    /// Per-CPU cached handle to the currently executing [`Task`] (avoids global `ProcessTable` lock).
    current_tasks: Vec<CachePadded<IrqSpinLock<Option<Arc<Task>>>>>,
    /// Lock-free pending-signal count hints indexed by `tid & 255` and `pid & 255`.
    /// Strictly `>=` exact pending counts (incremented before adding bits, decremented after removing).
    sig_hint_tid: [AtomicU32; SIG_HINT_SLOTS],
    sig_hint_pid: [AtomicU32; SIG_HINT_SLOTS],
    boot_cpu: usize,
    tick_ns: AtomicU64,
    context_switch_hook: AtomicUsize,
    has_custom_user_mem: AtomicBool,
    user_mem: IrqSpinLock<Option<Arc<dyn UserMemoryOps>>>,
}

impl Scheduler {
    /// Construct a new SMP [`Scheduler`] for `num_cpus` logical CPUs, bootstrapping the initial
    /// task (`TaskId(1)`, PID 1, TID 1) as `Running` (`OnCpu(boot_cpu)`).
    pub fn new(num_cpus: usize, boot_cpu: usize) -> Self {
        let runqueues = SmpRunQueues::new(num_cpus);
        let n = runqueues.num_cpus();
        let boot = boot_cpu % n;
        let procs = ProcessTable::new();

        let init_id = TaskId::new(1);
        let init_sched = SchedEntity::new_normal(CpuMask::all_for_cpus(n), boot);
        let sighand = Arc::new(IrqSpinLock::with_rank(
            SigHandlers::new(),
            LockRank::Process,
        ));

        let init_task = Arc::new(Task::new(
            init_id,
            1,
            1,
            true,
            "init",
            init_sched,
            TrapRegs::default(),
            None,
            sighand,
            None,
            ThreadSignalState::new(),
        ));
        {
            let mut ti = init_task.inner.lock();
            init_task.set_state_locked(&mut ti, TaskState::Running);
        }
        init_task
            .ownership
            .bootstrap_on_cpu(boot)
            .expect("bootstrap init task ownership");

        let init_proc = Process::new(1, 0, 1, 1, init_id, 0);
        procs.insert_process_and_task(init_proc, Arc::clone(&init_task));
        runqueues.set_running_with_ids(boot, Some(init_sched.to_running_meta(init_id)), 1, 1);

        let mut current_tasks = Vec::with_capacity(n);
        for c in 0..n {
            let slot = if c == boot {
                Some(Arc::clone(&init_task))
            } else {
                None
            };
            current_tasks.push(CachePadded::new(IrqSpinLock::with_rank(
                slot,
                LockRank::Sched,
            )));
        }

        Self {
            runqueues,
            procs,
            timers: TimerWheel::new(),
            futexes: FutexTable::new(),
            current_tasks,
            sig_hint_tid: [const { AtomicU32::new(0) }; SIG_HINT_SLOTS],
            sig_hint_pid: [const { AtomicU32::new(0) }; SIG_HINT_SLOTS],
            boot_cpu: boot,
            tick_ns: AtomicU64::new(DEFAULT_TICK_NS),
            context_switch_hook: AtomicUsize::new(0),
            has_custom_user_mem: AtomicBool::new(false),
            user_mem: IrqSpinLock::with_rank(None, LockRank::None),
        }
    }

    #[inline]
    fn add_proc_sig_hint(&self, pid: Pid, count: u32) {
        if count > 0 {
            self.sig_hint_pid[(pid as usize) & (SIG_HINT_SLOTS - 1)]
                .fetch_add(count, Ordering::SeqCst);
        }
    }

    #[inline]
    fn sub_proc_sig_hint(&self, pid: Pid, count: u32) {
        if count > 0 {
            self.sig_hint_pid[(pid as usize) & (SIG_HINT_SLOTS - 1)]
                .fetch_sub(count, Ordering::Release);
        }
    }

    #[inline]
    fn add_thread_sig_hint(&self, tid: Tid, count: u32) {
        if count > 0 {
            self.sig_hint_tid[(tid as usize) & (SIG_HINT_SLOTS - 1)]
                .fetch_add(count, Ordering::SeqCst);
        }
    }

    #[inline]
    fn sub_thread_sig_hint(&self, tid: Tid, count: u32) {
        if count > 0 {
            self.sig_hint_tid[(tid as usize) & (SIG_HINT_SLOTS - 1)]
                .fetch_sub(count, Ordering::Release);
        }
    }

    #[inline]
    fn fast_no_signals_for_ids(&self, pid: Pid, tid: Tid) -> bool {
        self.sig_hint_tid[(tid as usize) & (SIG_HINT_SLOTS - 1)].load(Ordering::Acquire) == 0
            && self.sig_hint_pid[(pid as usize) & (SIG_HINT_SLOTS - 1)].load(Ordering::Acquire) == 0
    }

    fn reap_process_and_hints(&self, pid: Pid) {
        let (proc_cnt, thread_cnts) = self.procs.reap_process_with_sig_counts(pid);
        self.sub_proc_sig_hint(pid, proc_cnt);
        for (tid, cnt) in thread_cnts {
            self.sub_thread_sig_hint(tid, cnt);
        }
    }

    #[inline]
    pub fn runqueues(&self) -> &SmpRunQueues {
        &self.runqueues
    }

    #[inline]
    pub fn procs(&self) -> &ProcessTable {
        &self.procs
    }

    #[inline]
    pub fn timers(&self) -> &TimerWheel {
        &self.timers
    }

    #[inline]
    pub fn futexes(&self) -> &FutexTable {
        &self.futexes
    }

    #[inline]
    pub fn num_cpus(&self) -> usize {
        self.runqueues.num_cpus()
    }

    #[inline]
    pub fn boot_cpu(&self) -> usize {
        self.boot_cpu
    }

    #[inline]
    pub fn set_tick_ns(&self, ns: u64) {
        let clamped = ns.max(1_000);
        self.tick_ns.store(clamped, Ordering::Release);
        self.timers.set_max_hw_tick_ns(clamped);
    }

    /// Register an architecture context-switch callback invoked whenever `schedule_cpu` changes tasks.
    pub fn register_context_switch_hook(&self, hook: ContextSwitchFn) {
        self.context_switch_hook
            .store(hook as usize, Ordering::Release);
    }

    #[inline]
    pub fn has_context_switch_hook(&self) -> bool {
        self.context_switch_hook.load(Ordering::Acquire) != 0
    }

    /// Install a custom [`UserMemoryOps`] backend (useful for host unit tests without a HAL).
    pub fn set_user_memory_ops(&self, ops: Option<Arc<dyn UserMemoryOps>>) {
        let has = ops.is_some();
        let old = {
            let mut guard = self.user_mem.lock();
            core::mem::replace(&mut *guard, ops)
        };
        self.has_custom_user_mem.store(has, Ordering::Release);
        drop(old);
    }

    #[inline]
    fn active_cpu(&self) -> usize {
        current_cpu_id() % self.runqueues.num_cpus()
    }

    #[inline]
    fn read_user_u32(&self, addr: VirtAddr) -> SysResult<u32> {
        if addr.is_null() {
            return Err(Errno::EFAULT);
        }
        if self.has_custom_user_mem.load(Ordering::Acquire) {
            if let Some(ops) = self.user_mem.lock().clone() {
                return ops.read_u32(addr);
            }
        }
        if let Some(hal) = KernelServices::hal() {
            let mut buf = [0u8; 4];
            hal.usercopy_from(&mut buf, addr)?;
            return Ok(u32::from_ne_bytes(buf));
        }
        Err(Errno::EFAULT)
    }

    #[inline]
    fn write_user_u32(&self, addr: VirtAddr, val: u32) -> SysResult<()> {
        if addr.is_null() {
            return Err(Errno::EFAULT);
        }
        if self.has_custom_user_mem.load(Ordering::Acquire) {
            if let Some(ops) = self.user_mem.lock().clone() {
                return ops.write_u32(addr, val);
            }
        }
        if let Some(hal) = KernelServices::hal() {
            let buf = val.to_ne_bytes();
            hal.usercopy_to(addr, &buf)?;
            return Ok(());
        }
        Err(Errno::EFAULT)
    }

    /// Return the current [`TaskId`] executing on `cpu_id`.
    #[inline]
    pub fn current_task_on_cpu(&self, cpu_id: usize) -> TaskId {
        self.runqueues.cpu(cpu_id).current_task_id()
    }

    /// Return the current [`Task`] executing on `cpu_id` via its per-CPU cache (0 global locks).
    pub fn current_task_arc_on_cpu(&self, cpu_id: usize) -> Option<Arc<Task>> {
        let cpu = cpu_id % self.num_cpus();
        let tid = self.current_task_on_cpu(cpu);
        if tid == TaskId::INVALID {
            return None;
        }
        if let Some(t) = self.current_tasks[cpu].lock().clone() {
            if t.id == tid {
                return Some(t);
            }
        }
        self.procs.get_task(tid)
    }

    /// Fast lookup of `task_id` checking the current CPU's per-CPU cache before `ProcessTable`.
    #[inline]
    fn get_task_fast(&self, task_id: TaskId, cpu_hint: usize) -> Option<Arc<Task>> {
        let cpu = cpu_hint % self.num_cpus();
        if self.runqueues.cpu(cpu).current_task_id() == task_id {
            if let Some(t) = self.current_tasks[cpu].lock().clone() {
                if t.id == task_id {
                    return Some(t);
                }
            }
        }
        self.procs.get_task(task_id)
    }

    #[inline]
    fn swap_cpu_current_task_cache(
        &self,
        cpu: usize,
        task: Option<Arc<Task>>,
    ) -> Option<Arc<Task>> {
        let mut slot = self.current_tasks[cpu % self.num_cpus()].lock();
        core::mem::replace(&mut *slot, task)
    }

    #[inline]
    fn set_cpu_current_task_cache(&self, cpu: usize, task: Option<Arc<Task>>) {
        let prev = self.swap_cpu_current_task_cache(cpu, task);
        // Drop previous `Arc<Task>` strictly outside `LockRank::Sched` (avoids `90 -> 60`
        // inversion if this was the final reference holding an `AddressSpace`).
        drop(prev);
    }

    /// Re-sample the live CPU ID inside blocking loops whenever a real arch context-switch hook
    /// is installed so a task that woke and migrated across CPUs never parks on its stale CPU.
    #[inline]
    fn live_cpu_for_park(&self, cpu_id: usize) -> usize {
        if self.context_switch_hook.load(Ordering::Relaxed) != 0 {
            self.active_cpu()
        } else {
            cpu_id
        }
    }

    /// Return the current [`Task`] executing on the calling CPU (falling back to PID 1 if idle).
    fn current_task_arc(&self) -> Option<Arc<Task>> {
        self.current_task_arc_on_cpu(self.active_cpu())
            .or_else(|| self.procs.get_task(TaskId::new(1)))
    }

    /// Spawn a standalone kernel or user task as a child of `parent_pid` and enqueue it.
    pub fn spawn_task(
        &self,
        parent_pid: Pid,
        name: &str,
        is_kernel: bool,
        policy: SchedPolicy,
        rt_priority: u8,
        nice: i8,
        affinity: CpuMask,
        trap_regs: TrapRegs,
        addr_space: Option<Arc<dyn AddressSpaceOps>>,
    ) -> SysResult<TaskId> {
        let allowed = affinity.intersect(CpuMask::all_for_cpus(self.num_cpus()));
        if allowed.is_empty() {
            return Err(Errno::EINVAL);
        }
        let target_cpu = self.runqueues.select_target_cpu(allowed, self.active_cpu());
        let mut sched = SchedEntity::new_normal(allowed, target_cpu);
        sched.set_nice(nice);
        sched.set_policy(policy, rt_priority)?;

        let tid = self.procs.alloc_tid();
        let task_id = TaskId::new(tid as u64);

        let (pgid, sid) = if let Some(p) = self.procs.get_process(parent_pid) {
            let pg = p.lock();
            (pg.pgid, pg.sid)
        } else {
            (tid, tid)
        };

        let sighand = Arc::new(IrqSpinLock::with_rank(
            SigHandlers::new(),
            LockRank::Process,
        ));

        let task = Arc::new(Task::new(
            task_id,
            tid,
            tid,
            is_kernel,
            name,
            sched,
            trap_regs,
            addr_space,
            sighand,
            None,
            ThreadSignalState::new(),
        ));

        let proc = Process::new(tid, parent_pid, pgid, sid, task_id, sig::SIGCHLD);
        self.procs.insert_process_and_task(proc, Arc::clone(&task));

        if let Some(parent_arc) = self.procs.get_process(parent_pid) {
            parent_arc.lock().children.push(tid);
        }

        self.enqueue_unowned_task(&task, target_cpu, true, false);
        Ok(task_id)
    }

    /// Transition an `Unowned` runnable task to `OnRq(target_cpu)` and insert it into `runqueues`.
    fn enqueue_unowned_task(
        &self,
        task: &Task,
        target_cpu: usize,
        place_on_vtime: bool,
        front_if_fifo: bool,
    ) -> bool {
        if task.ownership.enqueue(target_cpu).is_err() {
            return false;
        }
        let entry = {
            let mut inner = task.inner.lock();
            task.set_state_locked(&mut inner, TaskState::Ready);
            inner.sched.last_cpu = target_cpu;
            inner.sched.to_rq_entry(task.id)
        };
        let preempt = self
            .runqueues
            .enqueue(target_cpu, entry, place_on_vtime, front_if_fifo);
        if preempt && target_cpu != self.active_cpu() {
            if let Some(hal) = KernelServices::hal() {
                hal.send_ipi(target_cpu, RESCHED_IPI_VECTOR);
            }
        }
        true
    }

    // ========================================================================
    // Core Scheduling, Preemption, Affinity, and Work-Stealing
    // ========================================================================

    /// Run the scheduler on `cpu_id`, enforcing strict `CpuOwnership` transitions:
    /// `OnCpu -> OnRq/Unowned`, `OnRq -> Dispatching -> OnCpu`.
    /// Performs non-blocking cross-CPU work-stealing if `cpu_id`'s local runqueue is empty.
    pub fn schedule_cpu(&self, cpu_id: usize) -> Option<TaskId> {
        self.schedule_cpu_ex(cpu_id, false)
    }

    /// Extended scheduler entry point distinguishing voluntary yield (`is_yield = true`)
    /// from preemption (`is_yield = false`, preserving head-of-queue for `SCHED_FIFO`).
    pub fn schedule_cpu_ex(&self, cpu_id: usize, is_yield: bool) -> Option<TaskId> {
        let cpu = cpu_id % self.num_cpus();
        let prev_tid = self.runqueues.cpu(cpu).current_task_id();
        let mut prev_aspace_root = None;

        // Fast-path voluntary yield when no other task is queued anywhere in the system.
        if is_yield && prev_tid != TaskId::INVALID && self.runqueues.cpu(cpu).nr_queued() == 0 {
            let mut any_remote = false;
            for c in 0..self.num_cpus() {
                if c != cpu && self.runqueues.cpu(c).nr_queued() > 0 {
                    any_remote = true;
                    break;
                }
            }
            if !any_remote {
                if let Some(prev_task) = self.get_task_fast(prev_tid, cpu) {
                    if prev_task.state() == TaskState::Running {
                        let keep_running = {
                            let inner = prev_task.inner.lock();
                            inner.state == TaskState::Running && inner.sched.affinity.allows(cpu)
                        };
                        if keep_running {
                            self.runqueues.cpu(cpu).clear_need_resched();
                            return Some(prev_tid);
                        }
                    }
                }
            }
        }

        // 1. Save outgoing task state and transition `OnCpu(cpu)` -> `OnRq(dst)` or `Unowned`.
        let mut pre_picked_local: Option<RqEntry> = None;
        if prev_tid != TaskId::INVALID {
            let prev_task_opt = self.get_task_fast(prev_tid, cpu);

            // Fast-path in-place resume if a blocking task's wakeup already raced ahead before
            // we even detach it from `cpu` (avoids 2 `rq.inner` locks and `leave_cpu` churn).
            if let Some(ref prev_task) = prev_task_opt {
                if prev_task.state() == TaskState::Blocked
                    && self.runqueues.cpu(cpu).nr_queued() == 0
                    && prev_task.pending_wakeup.swap(false, Ordering::SeqCst)
                {
                    let mut inner = prev_task.inner.lock();
                    if inner.state == TaskState::Blocked && inner.sched.affinity.allows(cpu) {
                        prev_task.set_state_locked(&mut inner, TaskState::Running);
                        drop(inner);
                        self.runqueues.cpu(cpu).clear_need_resched();
                        return Some(prev_tid);
                    }
                    // Affinity narrowed or state changed concurrently: preserve latch for normal path.
                    prev_task.pending_wakeup.store(true, Ordering::SeqCst);
                }
            }

            let prev_non_running = prev_task_opt
                .as_ref()
                .map_or(false, |t| !matches!(t.state(), TaskState::Running | TaskState::Ready));
            let prev_meta = if prev_non_running {
                let (m, next_local) = self.runqueues.take_running_and_pick_local(cpu);
                pre_picked_local = next_local;
                m
            } else {
                self.runqueues.take_running(cpu)
            };

            if let Some(prev_task) = prev_task_opt {
                prev_aspace_root = prev_task
                    .address_space()
                    .map(|a| a.page_table_root());

                let (prev_state, entry_opt, affinity) = {
                    let mut inner = prev_task.inner.lock();
                    if let Some(ref meta) = prev_meta {
                        inner.sched.sync_from_running_meta(meta);
                    }
                    let st = inner.state;
                    let aff = inner.sched.affinity;
                    if matches!(st, TaskState::Running | TaskState::Ready) {
                        prev_task.set_state_locked(&mut inner, TaskState::Ready);
                        let e = inner.sched.to_rq_entry(prev_tid);
                        (st, Some(e), aff)
                    } else {
                        (st, None, aff)
                    }
                };

                if matches!(prev_state, TaskState::Running | TaskState::Ready) {
                    let entry = entry_opt.expect("runnable task entry");
                    let dst_cpu = if affinity.allows(cpu) {
                        cpu
                    } else {
                        self.runqueues.select_target_cpu(affinity, cpu)
                    };
                    if prev_task.ownership.requeue_from_cpu(cpu, dst_cpu).is_ok() {
                        let place = dst_cpu != cpu;
                        let front_fifo = !is_yield;
                        let preempt = self.runqueues.enqueue(dst_cpu, entry, place, front_fifo);
                        if dst_cpu != cpu && preempt {
                            if let Some(hal) = KernelServices::hal() {
                                hal.send_ipi(dst_cpu, RESCHED_IPI_VECTOR);
                            }
                        }
                    }
                } else {
                    // Blocked, Stopped, or Zombie: release CPU ownership -> `Unowned`.
                    let _ = prev_task.ownership.leave_cpu(cpu);

                    // Lost-wakeup barrier (SeqCst Dekker pair with `wake_task_arc` / `resume_stopped_thread`):
                    // re-verify live `inner.state` and `inner.sched.affinity` under `prev_task.inner.lock()`
                    // BEFORE touching ownership so a concurrent `Zombie`/`Stopped` transition or affinity
                    // narrowing after `leave_cpu(cpu)` can never resurrect or misplace the task.
                    core::sync::atomic::fence(Ordering::SeqCst);
                    if matches!(prev_state, TaskState::Blocked | TaskState::Stopped)
                        && prev_task.pending_wakeup.swap(false, Ordering::SeqCst)
                    {
                        enum PostLeaveResume {
                            ResumeInPlace(RunningTaskMeta),
                            Enqueue(usize, RqEntry),
                            None,
                        }
                        let resume_action = {
                            let mut inner = prev_task.inner.lock();
                            let can_resume = (prev_state == TaskState::Blocked
                                && inner.state == TaskState::Blocked)
                                || (prev_state == TaskState::Stopped
                                    && inner.state == TaskState::Ready);
                            if !can_resume {
                                PostLeaveResume::None
                            } else {
                                let live_affinity = inner.sched.affinity;
                                if pre_picked_local.is_none()
                                    && live_affinity.allows(cpu)
                                    && self.runqueues.cpu(cpu).nr_queued() == 0
                                    && prev_task.ownership.bootstrap_on_cpu(cpu).is_ok()
                                {
                                    prev_task.set_state_locked(&mut inner, TaskState::Running);
                                    inner.sched.last_cpu = cpu;
                                    PostLeaveResume::ResumeInPlace(
                                        inner.sched.to_running_meta(prev_tid),
                                    )
                                } else {
                                    let dst_cpu = self
                                        .runqueues
                                        .select_target_cpu(live_affinity, cpu);
                                    if prev_task.ownership.enqueue(dst_cpu).is_ok() {
                                        prev_task.set_state_locked(&mut inner, TaskState::Ready);
                                        inner.sched.last_cpu = dst_cpu;
                                        PostLeaveResume::Enqueue(
                                            dst_cpu,
                                            inner.sched.to_rq_entry(prev_tid),
                                        )
                                    } else {
                                        PostLeaveResume::None
                                    }
                                }
                            }
                        };

                        match resume_action {
                            PostLeaveResume::ResumeInPlace(meta) => {
                                let pid = prev_task.tgid;
                                let tid = prev_task.tid;
                                self.set_cpu_current_task_cache(cpu, Some(prev_task));
                                self.runqueues
                                    .set_running_with_ids(cpu, Some(meta), pid, tid);
                                self.runqueues.cpu(cpu).clear_need_resched();
                                return Some(prev_tid);
                            }
                            PostLeaveResume::Enqueue(dst_cpu, entry) => {
                                let preempt =
                                    self.runqueues.enqueue(dst_cpu, entry, true, false);
                                if preempt && dst_cpu != cpu {
                                    if let Some(hal) = KernelServices::hal() {
                                        hal.send_ipi(dst_cpu, RESCHED_IPI_VECTOR);
                                    }
                                }
                            }
                            PostLeaveResume::None => {}
                        }
                    }
                }
            }
        }

        // 2. Pick next runnable task locally (RT > EEVDF > Idle), else work-steal non-blockingly.
        //    Loop if a popped candidate is concurrently invalidated or its affinity changed in flight.
        let (next_tid, next_task, next_meta, next_tls, next_gs) = loop {
            let picked = if let Some(entry) = pre_picked_local.take() {
                Some((cpu, entry))
            } else {
                match self.runqueues.pick_next_local(cpu) {
                    Some(entry) => Some((cpu, entry)),
                    None => self.runqueues.try_steal(cpu),
                }
            };

            let Some((src_cpu, next_entry)) = picked else {
                if prev_tid != TaskId::INVALID {
                    self.set_cpu_current_task_cache(cpu, None);
                }
                self.runqueues.cpu(cpu).clear_need_resched();
                if prev_tid != TaskId::INVALID {
                    let hook = self.context_switch_hook.load(Ordering::Acquire);
                    if hook != 0 {
                        self.runqueues.cpu(cpu).record_context_switch();
                        // SAFETY: only written by `register_context_switch_hook` with a valid `ContextSwitchFn`.
                        let f: ContextSwitchFn = unsafe { core::mem::transmute(hook) };
                        f(prev_tid, TaskId::INVALID);
                    }
                }
                return None;
            };

            let cand_tid = next_entry.task_id();
            let Some(cand_task) = self.procs.get_task(cand_tid) else {
                continue;
            };

            // 3. Strict ownership handoff: `OnRq(src_cpu) -> Dispatching(cpu) -> OnCpu(cpu)`.
            if cand_task.ownership.begin_dispatch(src_cpu, cpu).is_err() {
                continue;
            }

            let dispatch_decision = {
                let mut inner = cand_task.inner.lock();
                if inner.state != TaskState::Ready {
                    // Killed, stopped, or blocked while in flight; drop ownership back to Unowned.
                    let _ = cand_task.ownership.abort_dispatch(cpu);
                    Err(None)
                } else if !inner.sched.affinity.allows(cpu) {
                    // Affinity narrowed concurrently while in flight; re-enqueue onto an allowed CPU.
                    let dst = self
                        .runqueues
                        .select_target_cpu(inner.sched.affinity, inner.sched.last_cpu);
                    let _ = cand_task.ownership.abort_dispatch(cpu);
                    Err(Some(dst))
                } else {
                    inner.sched.sync_from_rq_entry(&next_entry);
                    inner.sched.last_cpu = cpu;
                    cand_task.set_state_locked(&mut inner, TaskState::Running);
                    let meta = inner.sched.to_running_meta(cand_tid);
                    let tls = inner.tls;
                    let gs = inner.gs_base;
                    Ok((meta, tls, gs))
                }
            };

            match dispatch_decision {
                Ok((meta, tls, gs)) => break (cand_tid, cand_task, meta, tls, gs),
                Err(Some(dst)) => {
                    self.enqueue_unowned_task(&cand_task, dst, true, false);
                    continue;
                }
                Err(None) => continue,
            }
        };

        // Switch address space BEFORE masking local IRQs so `AddressSpace.inner` LockRank
        // and any remote TLB shootdowns execute cleanly with IRQs enabled.
        if let Some(next_aspace) = next_task.address_space() {
            if prev_aspace_root != Some(next_aspace.page_table_root()) {
                next_aspace.activate();
            }
        }

        // Release any previous cached `Arc<Task>` on `cpu` BEFORE disabling IRQs and BEFORE
        // `context_switch_hook` so (a) `AddressSpace::drop` never runs with IRQs disabled and
        // (b) exiting `Zombie` tasks never leak an `Arc<Task>` on their abandoned kernel stack.
        if prev_tid != TaskId::INVALID {
            self.set_cpu_current_task_cache(cpu, None);
        }

        // Mask local IRQs across TLS update, `Dispatching -> OnCpu` handoff, per-CPU identity
        // publication, and `context_switch_hook` so no IRQ can ever observe mismatched
        // `(current_task = next, kstack = prev)`. Deferred `CLONE_CHILD_SETTID` is consumed
        // safely by `child_fork_trampoline` via `SchedOps::take_pending_child_tid()` on the
        // child's own stack with IRQs enabled.
        let hal_opt = KernelServices::hal();
        let saved_irq_flags = hal_opt.map(|h| h.irq_save_disable());

        if let Some(hal) = hal_opt {
            hal.set_user_tls(next_tls);
            hal.set_user_gs_base(next_gs);
        }

        let next_pid = next_task.tgid;
        let next_user_tid = next_task.tid;
        next_task
            .ownership
            .enter_cpu(cpu)
            .expect("Dispatching -> OnCpu transition");
        let prev_slot = self.swap_cpu_current_task_cache(cpu, Some(next_task));
        self.runqueues
            .set_running_with_ids(cpu, Some(next_meta), next_pid, next_user_tid);
        self.runqueues.cpu(cpu).clear_need_resched();

        if next_tid != prev_tid {
            self.runqueues.cpu(cpu).record_context_switch();
            let hook = self.context_switch_hook.load(Ordering::Acquire);
            if hook != 0 {
                // SAFETY: only written by `register_context_switch_hook` with a valid `ContextSwitchFn`.
                let f: ContextSwitchFn = unsafe { core::mem::transmute(hook) };
                f(prev_tid, next_tid);
            }
        }

        if let (Some(hal), Some(flags)) = (hal_opt, saved_irq_flags) {
            hal.irq_restore(flags);
        }
        drop(prev_slot);

        Some(next_tid)
    }

    /// Consume any deferred `CLONE_CHILD_SETTID` user pointer for `task_id` (used by
    /// `child_fork_trampoline` to write child TID on the child's own stack with IRQs enabled).
    pub fn take_pending_child_tid_for(&self, task_id: TaskId) -> Option<VirtAddr> {
        let task = self.get_task_fast(task_id, self.active_cpu())?;
        let ptr = {
            let mut inner = task.inner.lock();
            let p = inner.pending_set_child_tid;
            inner.pending_set_child_tid = VirtAddr::ZERO;
            p
        };
        if ptr.is_null() {
            None
        } else {
            Some(ptr)
        }
    }

    /// Check or toggle kernel preemption state for `cpu_id`.
    #[inline]
    pub fn need_resched(&self, cpu_id: usize) -> bool {
        self.runqueues.cpu(cpu_id).need_resched()
    }

    #[inline]
    pub fn preempt_disable(&self, cpu_id: usize) {
        self.runqueues.cpu(cpu_id).preempt_disable();
    }

    #[inline]
    pub fn preempt_enable(&self, cpu_id: usize) {
        self.runqueues.cpu(cpu_id).preempt_enable();
    }

    #[inline]
    pub fn can_preempt(&self, cpu_id: usize) -> bool {
        self.runqueues.cpu(cpu_id).can_preempt()
    }

    /// Trigger kernel preemption on `cpu_id` if `can_preempt(cpu_id)` is true.
    pub fn maybe_preempt(&self, cpu_id: usize) -> bool {
        if self.can_preempt(cpu_id) {
            self.schedule_cpu_ex(cpu_id, false);
            true
        } else {
            false
        }
    }

    /// Update scheduling policy and RT priority for `task_id` (`sched_setscheduler`).
    pub fn set_task_scheduler(
        &self,
        task_id: TaskId,
        policy: SchedPolicy,
        rt_priority: u8,
    ) -> SysResult<()> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let (old_vdeadline, new_entry, running_meta) = {
            let mut inner = task.inner.lock();
            let old_vd = inner.sched.vdeadline;
            inner.sched.set_policy(policy, rt_priority)?;
            (
                old_vd,
                inner.sched.to_rq_entry(task_id),
                inner.sched.to_running_meta(task_id),
            )
        };

        match task.ownership() {
            CpuOwnership::OnRq(cpu) => {
                if self
                    .runqueues
                    .remove_from_cpu(cpu, task_id, Some(old_vdeadline))
                    .is_some()
                {
                    let _ = task.ownership.dequeue_from_rq(cpu);
                    self.enqueue_unowned_task(&task, cpu, false, false);
                }
            }
            CpuOwnership::OnCpu(cpu) => {
                self.runqueues.set_running(cpu, Some(running_meta));
                if matches!(new_entry, RqEntry::Idle(_)) {
                    self.runqueues.cpu(cpu).set_need_resched();
                }
            }
            CpuOwnership::Unowned | CpuOwnership::Dispatching(_) => {}
        }
        Ok(())
    }

    /// Query scheduling policy and RT priority for `task_id` (`sched_getscheduler`).
    pub fn get_task_scheduler(&self, task_id: TaskId) -> SysResult<(SchedPolicy, u8)> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let inner = task.inner.lock();
        Ok((inner.sched.policy, inner.sched.rt_priority))
    }

    /// Update nice value (`-20..=+19`) for `task_id`.
    pub fn set_task_nice(&self, task_id: TaskId, nice: i8) -> SysResult<()> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let (old_vd, meta) = {
            let mut inner = task.inner.lock();
            let vd = inner.sched.vdeadline;
            inner.sched.set_nice(nice);
            (vd, inner.sched.to_running_meta(task_id))
        };
        match task.ownership() {
            CpuOwnership::OnRq(cpu) => {
                if self
                    .runqueues
                    .remove_from_cpu(cpu, task_id, Some(old_vd))
                    .is_some()
                {
                    let _ = task.ownership.dequeue_from_rq(cpu);
                    self.enqueue_unowned_task(&task, cpu, false, false);
                }
            }
            CpuOwnership::OnCpu(cpu) => {
                self.runqueues.set_running(cpu, Some(meta));
            }
            CpuOwnership::Unowned | CpuOwnership::Dispatching(_) => {}
        }
        Ok(())
    }

    /// Update CPU affinity mask (`sched_setaffinity`) and migrate off disallowed CPUs.
    pub fn set_task_affinity(&self, task_id: TaskId, mask: CpuMask) -> SysResult<()> {
        let valid = mask.intersect(CpuMask::all_for_cpus(self.num_cpus()));
        if valid.is_empty() {
            return Err(Errno::EINVAL);
        }
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let old_vd = {
            let mut inner = task.inner.lock();
            let vd = inner.sched.vdeadline;
            inner.sched.affinity = valid;
            vd
        };

        match task.ownership() {
            CpuOwnership::OnRq(cpu) => {
                if self
                    .runqueues
                    .remove_from_cpu(cpu, task_id, Some(old_vd))
                    .is_some()
                {
                    let _ = task.ownership.dequeue_from_rq(cpu);
                    let dst = if valid.allows(cpu) {
                        cpu
                    } else {
                        self.runqueues.select_target_cpu(valid, cpu)
                    };
                    self.enqueue_unowned_task(&task, dst, dst != cpu, false);
                }
            }
            CpuOwnership::OnCpu(cpu) => {
                if !valid.allows(cpu) {
                    self.runqueues.cpu(cpu).set_need_resched();
                    if cpu != self.active_cpu() {
                        if let Some(hal) = KernelServices::hal() {
                            hal.send_ipi(cpu, RESCHED_IPI_VECTOR);
                        }
                    }
                }
            }
            CpuOwnership::Unowned | CpuOwnership::Dispatching(_) => {}
        }
        Ok(())
    }

    /// Query CPU affinity mask (`sched_getaffinity`).
    pub fn get_task_affinity(&self, task_id: TaskId) -> SysResult<CpuMask> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let aff = task.inner.lock().sched.affinity;
        Ok(aff)
    }

    // ========================================================================
    // Timer Tick, Wakeup, Blocking, and Sleep
    // ========================================================================

    /// Advance timers and per-CPU scheduling slices by `delta_ns`.
    pub fn on_timer_tick_with_delta(&self, cpu_id: usize, delta_ns: u64) {
        let cpu = cpu_id % self.num_cpus();

        // Advance monotonic clock and fire expired timers (boot CPU or any CPU driving time).
        let now_ns = if cpu == self.boot_cpu || KernelServices::hal().is_some() {
            let hw_or_cached = self.timers.now_monotonic_ns();
            let target = hw_or_cached.saturating_add(if KernelServices::hal().is_some() {
                0
            } else {
                delta_ns
            });
            self.timers.advance_clock_to(target)
        } else {
            self.timers.now_monotonic_ns()
        };

        self.process_expired_timers(now_ns);

        let outcome = self.runqueues.on_tick(cpu, delta_ns);
        let cur_tid = self.runqueues.cpu(cpu).current_task_id();
        if cur_tid != TaskId::INVALID {
            if let Some(task) = self.get_task_fast(cur_tid, cpu) {
                let mut inner = task.inner.lock();
                inner.sched.exec_ns = inner.sched.exec_ns.saturating_add(delta_ns);
                if let Some(vr) = outcome.updated_vruntime {
                    inner.sched.vruntime = vr;
                }
                if let Some(vd) = outcome.updated_vdeadline {
                    inner.sched.vdeadline = vd;
                }
                if let Some(rr) = outcome.updated_rr_remaining_ns {
                    inner.sched.rr_remaining_ns = rr;
                }
            }
        }
    }

    /// Collect and dispatch all timers expired at or before `now_ns`.
    pub fn process_expired_timers(&self, now_ns: u64) -> usize {
        let actions = self.timers.collect_expired(now_ns);
        let n = actions.len();
        for action in actions {
            match action {
                TimerAction::WakeTask(tid) => {
                    self.wake_task_internal(tid);
                }
                TimerAction::WakeQueue(wq) => {
                    wq.wake_all();
                }
                TimerAction::Callback(func, arg) => {
                    func(arg);
                }
            }
        }
        n
    }

    /// Wake a blocked task given its resolved [`Arc<Task>`], eliminating `ProcessTable` lookup
    /// and duplicate `task.inner` locking. When `sync_local` is true (single-waiter same-process
    /// `futex_wake`), prefers keeping the woken sibling on the calling CPU if allowed and no other
    /// task is queued locally (`WF_SYNC` locality); otherwise spreads across idle CPUs and sends
    /// `RESCHED_IPI_VECTOR` immediately when waking onto a remote CPU.
    fn wake_task_arc(&self, task: &Arc<Task>, sync_local: bool) -> bool {
        task.wake_epoch.fetch_add(1, Ordering::AcqRel);
        task.pending_wakeup.store(true, Ordering::SeqCst);
        core::sync::atomic::fence(Ordering::SeqCst);

        let cur_cpu = self.active_cpu();
        let (target_cpu, entry) = {
            let mut inner = task.inner.lock();
            if inner.state != TaskState::Blocked {
                return false;
            }
            if task.ownership() != CpuOwnership::Unowned {
                // Still switching off CPU; `schedule_cpu_ex` will observe `pending_wakeup`.
                return false;
            }
            let affinity = inner.sched.affinity;
            let dst = if sync_local
                && affinity.allows(cur_cpu)
                && self.runqueues.cpu(cur_cpu).nr_queued() == 0
            {
                cur_cpu
            } else {
                self.runqueues
                    .select_target_cpu(affinity, inner.sched.last_cpu)
            };
            if task.ownership.enqueue(dst).is_err() {
                return false;
            }
            task.pending_wakeup.store(false, Ordering::SeqCst);
            task.set_state_locked(&mut inner, TaskState::Ready);
            inner.sched.last_cpu = dst;
            (dst, inner.sched.to_rq_entry(task.id))
        };

        let preempt = self.runqueues.enqueue(target_cpu, entry, true, false);
        if preempt && target_cpu != cur_cpu {
            if let Some(hal) = KernelServices::hal() {
                hal.send_ipi(target_cpu, RESCHED_IPI_VECTOR);
            }
        }
        true
    }

    /// Wake a blocked task by [`TaskId`].
    ///
    /// Sets `pending_wakeup` so concurrent `park_task` calls never lose a wakeup, and
    /// transitions `Blocked` + `Unowned` tasks to `Ready` + `OnRq(target_cpu)`.
    pub fn wake_task_internal(&self, task_id: TaskId) -> bool {
        let Some(task) = self.procs.get_task(task_id) else {
            return false;
        };
        self.wake_task_arc(&task, false)
    }

    /// Check whether `task` currently has any unblocked actionable (non-ignored) pending signals.
    /// Lock-free when no signals are pending for `task.tgid`/`task.tid`.
    #[inline]
    fn has_deliverable_signal_for_task(&self, task: &Task) -> bool {
        if self.fast_no_signals_for_ids(task.tgid, task.tid) {
            return false;
        }
        let shared = self
            .procs
            .get_process(task.tgid)
            .map_or(SignalSet::EMPTY, |p| p.lock().shared_pending);
        let deliverable = task.inner.lock().signals.deliverable(shared);
        if deliverable.is_empty() {
            return false;
        }
        let sighand = task.sighand();
        let actionable = sighand.lock().has_actionable(deliverable);
        actionable
    }

    /// Check whether `task_id` currently has any unblocked actionable (non-ignored) pending signals.
    pub fn has_deliverable_signal(&self, task_id: TaskId) -> bool {
        let cpu = self.active_cpu();
        let (pid, tid) = self.runqueues.cpu(cpu).current_pid_tid();
        if tid > 0
            && (tid as u64) == task_id.as_u64()
            && pid > 0
            && self.fast_no_signals_for_ids(pid, tid)
        {
            return false;
        }
        let Some(task) = self.get_task_fast(task_id, cpu) else {
            return false;
        };
        self.has_deliverable_signal_for_task(&task)
    }

    /// Return the monotonic per-task wake epoch of `task_id` (always >= 1 for live tasks).
    #[inline]
    pub fn task_wake_seq(&self, task_id: TaskId) -> u64 {
        self.get_task_fast(task_id, self.active_cpu())
            .map_or(0, |t| t.wake_epoch.load(Ordering::Acquire))
    }

    /// Mark `task` as `Blocked` unless a pending wakeup, wake epoch advance, or actionable
    /// signal beat us (reuses an already-resolved `Task` handle with zero `ProcessTable` locks).
    fn prepare_block_for_task(
        &self,
        task: &Task,
        expected_wake_seq: Option<u64>,
    ) -> SysResult<bool> {
        if self.has_deliverable_signal_for_task(task) {
            return Err(Errno::EINTR);
        }
        if let Some(seq) = expected_wake_seq {
            if seq != 0 && task.wake_epoch.load(Ordering::SeqCst) != seq {
                task.pending_wakeup.store(false, Ordering::SeqCst);
                return Ok(false);
            }
        }
        if task.pending_wakeup.swap(false, Ordering::SeqCst) {
            return Ok(false);
        }
        let mut inner = task.inner.lock();
        if let Some(seq) = expected_wake_seq {
            if seq != 0 && task.wake_epoch.load(Ordering::SeqCst) != seq {
                task.pending_wakeup.store(false, Ordering::SeqCst);
                return Ok(false);
            }
        }
        if task.pending_wakeup.swap(false, Ordering::SeqCst) {
            return Ok(false);
        }
        if inner.state == TaskState::Running || inner.state == TaskState::Ready {
            task.set_state_locked(&mut inner, TaskState::Blocked);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Mark `task_id` as `Blocked` unless a pending wakeup, wake epoch advance, or actionable
    /// signal beat us. Returns `Ok(true)` if transitioned to `Blocked`, `Ok(false)` if woken.
    pub fn prepare_block_task_with_seq(
        &self,
        task_id: TaskId,
        expected_wake_seq: Option<u64>,
    ) -> SysResult<bool> {
        let task = self
            .get_task_fast(task_id, self.active_cpu())
            .ok_or(Errno::ESRCH)?;
        self.prepare_block_for_task(&task, expected_wake_seq)
    }

    /// Mark `task_id` as `Blocked` unless a pending wakeup or deliverable signal beat us.
    /// Returns `Ok(true)` if the task transitioned to `Blocked`, `Ok(false)` if already woken.
    pub fn prepare_block_task(&self, task_id: TaskId) -> SysResult<bool> {
        self.prepare_block_task_with_seq(task_id, None)
    }

    /// Fast internal park helper reusing an already-fetched `Task` handle (zero `ProcessTable` locks).
    fn park_task_on_cpu_for_task(
        &self,
        cpu_id: usize,
        task: &Task,
        wait_seq: u64,
    ) -> SysResult<()> {
        let cpu = cpu_id % self.num_cpus();
        let task_id = task.id;
        let expected_seq = if wait_seq != 0 { Some(wait_seq) } else { None };
        if !self.prepare_block_for_task(task, expected_seq)? {
            return Ok(());
        }

        // Switch off CPU if we are the active task on `cpu`.
        if self.current_task_on_cpu(cpu) == task_id {
            self.schedule_cpu_ex(cpu, false);
        }

        // If an arch context switcher is active, returning here means we were rescheduled back on CPU.
        if self.has_context_switch_hook() {
            return if self.has_deliverable_signal_for_task(task) {
                Err(Errno::EINTR)
            } else {
                Ok(())
            };
        }

        // Cooperative wait fallback (used on bare-metal pre-switcher or multi-threaded host tests).
        while task.state() == TaskState::Blocked {
            if self.has_deliverable_signal_for_task(task) {
                self.wake_task_internal(task_id);
                return Err(Errno::EINTR);
            }
            if let Some(hal) = KernelServices::hal() {
                hal.irq_enable();
                hal.halt();
            } else {
                #[cfg(test)]
                std::thread::yield_now();
                #[cfg(not(test))]
                core::hint::spin_loop();
            }
        }

        // Reclaim CPU if idle and no context-switch hook ran us back onto `cpu`.
        // Loop briefly if `wake_task_arc` set `Ready` just before inserting into `runqueues`.
        while task.state() == TaskState::Ready && self.current_task_on_cpu(cpu) == TaskId::INVALID {
            if self.schedule_cpu_ex(cpu, false).is_none() {
                if !task.inner.lock().sched.affinity.allows(cpu) {
                    break;
                }
                #[cfg(test)]
                std::thread::yield_now();
                #[cfg(not(test))]
                core::hint::spin_loop();
            }
        }

        if self.has_deliverable_signal_for_task(task) {
            Err(Errno::EINTR)
        } else {
            Ok(())
        }
    }

    /// Park the current task on `cpu_id` until woken or interrupted by a deliverable signal.
    pub fn park_task_on_cpu(&self, cpu_id: usize, token: WaitToken) -> SysResult<()> {
        let cpu = cpu_id % self.num_cpus();
        let task_id = if token.task_id != TaskId::INVALID {
            token.task_id
        } else {
            self.current_task_on_cpu(cpu)
        };
        let Some(task) = self.get_task_fast(task_id, cpu) else {
            return Ok(());
        };
        self.park_task_on_cpu_for_task(cpu, &task, token.wait_seq)
    }

    /// Park the current task on `cpu_id` until woken, `timeout_ns` elapses, or interrupted.
    pub fn park_task_timeout_on_cpu(
        &self,
        cpu_id: usize,
        token: WaitToken,
        timeout_ns: u64,
    ) -> SysResult<()> {
        if timeout_ns == 0 {
            return Ok(());
        }
        let cpu = cpu_id % self.num_cpus();
        let task_id = if token.task_id != TaskId::INVALID {
            token.task_id
        } else {
            self.current_task_on_cpu(cpu)
        };
        let Some(task) = self.get_task_fast(task_id, cpu) else {
            return Ok(());
        };
        // Fast check: if a wakeup already arrived since `token.wait_seq` was captured,
        // skip arming/cancelling a timer completely.
        if token.wait_seq != 0 && task.wake_epoch.load(Ordering::Acquire) != token.wait_seq {
            return Ok(());
        }
        let timer_id = self.timers.arm_task_after(task_id, timeout_ns);
        let res = self.park_task_on_cpu_for_task(cpu, &task, token.wait_seq);
        self.timers.cancel(timer_id);
        res
    }

    /// `nanosleep` / `clock_nanosleep` implementation returning remaining time on `EINTR`.
    pub fn clock_nanosleep_for(
        &self,
        task_id: TaskId,
        cpu_id: usize,
        clock: ClockId,
        flags: u32,
        req: Timespec,
    ) -> Result<(), (Errno, Timespec)> {
        let deadline_ns = self
            .timers
            .compute_sleep_deadline(clock, flags, req)
            .map_err(|e| (e, Timespec::ZERO))?;

        let now = self.timers.now_monotonic_ns();
        if deadline_ns <= now {
            self.schedule_cpu_ex(self.live_cpu_for_park(cpu_id), true);
            return Ok(());
        }

        let task = self
            .get_task_fast(task_id, cpu_id)
            .ok_or((Errno::ESRCH, Timespec::ZERO))?;
        let timer_id: TimerId = self.timers.arm_task_at(task_id, deadline_ns);
        loop {
            let wake_seq = task.wake_epoch.load(Ordering::Acquire);
            let cur_now = self.timers.now_monotonic_ns();
            if cur_now >= deadline_ns {
                self.timers.cancel(timer_id);
                return Ok(());
            }
            if self.has_deliverable_signal_for_task(&task) {
                let rem_ns = deadline_ns.saturating_sub(cur_now);
                self.timers.cancel(timer_id);
                let rem = if (flags & TIMER_ABSTIME) != 0 {
                    Timespec::ZERO
                } else {
                    Timespec::from_nanos(rem_ns)
                };
                return Err((Errno::EINTR, rem));
            }
            let cur_cpu = self.live_cpu_for_park(cpu_id);
            if let Err(e) = self.park_task_on_cpu_for_task(cur_cpu, &task, wake_seq) {
                let rem_ns = deadline_ns.saturating_sub(self.timers.now_monotonic_ns());
                self.timers.cancel(timer_id);
                let rem = if (flags & TIMER_ABSTIME) != 0 {
                    Timespec::ZERO
                } else {
                    Timespec::from_nanos(rem_ns)
                };
                return Err((e, rem));
            }
        }
    }

    // ========================================================================
    // Process Lifecycle: fork / vfork / clone / clone3 / execve / exit / wait4 / waitid
    // ========================================================================

    /// Create a new process or thread from `parent_id` using Linux `clone` semantics.
    pub fn clone_task_for(
        &self,
        parent_id: TaskId,
        args: &CloneArgs,
        parent_regs: &TrapRegs,
    ) -> SysResult<Tid> {
        let flags = args.flags;

        // Linux clone flag validation rules.
        if flags.contains(CloneFlags::THREAD) && !flags.contains(CloneFlags::SIGHAND) {
            return Err(Errno::EINVAL);
        }
        if flags.contains(CloneFlags::SIGHAND) && !flags.contains(CloneFlags::VM) {
            return Err(Errno::EINVAL);
        }

        let (parent_task, parent_proc_arc) = self
            .procs
            .get_task_and_process(parent_id)
            .ok_or(Errno::ESRCH)?;

        // Snapshot parent process metadata (LockRank::Process).
        let (parent_pid, parent_ppid, parent_pgid, parent_sid, uid, euid, suid, gid, egid, sgid, umask, cwd) = {
            let p = parent_proc_arc.lock();
            (
                p.pid,
                p.ppid,
                p.pgid,
                p.sid,
                p.uid,
                p.euid,
                p.suid,
                p.gid,
                p.egid,
                p.sgid,
                p.umask,
                p.cwd.clone(),
            )
        };

        // Extract Arcs from `parent_task.resources` and DROP the Process-rank lock BEFORE
        // calling `clone_cow()` (`AddressSpace=60`/`PageTable=70`) to preserve strict lock rank.
        let (parent_aspace, parent_sighand, parent_files) = {
            let res = parent_task.resources.lock();
            (
                res.addr_space.clone(),
                Arc::clone(&res.sighand),
                res.files.clone(),
            )
        };

        let child_aspace = if flags.contains(CloneFlags::VM) {
            parent_aspace
        } else if let Some(ref a) = parent_aspace {
            Some(a.clone_cow()?)
        } else {
            None
        };
        let child_sighand = if flags.contains(CloneFlags::SIGHAND) {
            parent_sighand
        } else {
            let copy = parent_sighand.lock().clone();
            Arc::new(IrqSpinLock::with_rank(copy, LockRank::Process))
        };
        let child_files = match parent_files {
            None => None,
            Some(pf) if flags.contains(CloneFlags::FILES) => Some(pf),
            Some(pf) => {
                let copy = pf.lock().clone();
                Some(Arc::new(IrqSpinLock::with_rank(copy, LockRank::Process)))
            }
        };

        // Snapshot parent task scheduling/signal attributes (LockRank::Sched) with zero heap allocs for comm.
        let (child_sched_base, child_signals, parent_comm_buf, parent_comm_len, parent_tls) = {
            let ti = parent_task.inner.lock();
            (
                ti.sched,
                ti.signals.clone_for_child(),
                ti.comm,
                ti.comm_len,
                ti.tls,
            )
        };
        let parent_comm = core::str::from_utf8(
            &parent_comm_buf[..(parent_comm_len as usize).min(TASK_COMM_LEN)],
        )
        .unwrap_or("");

        let child_tid = self.procs.alloc_tid();
        let child_id = TaskId::new(child_tid as u64);
        let child_tgid = if flags.contains(CloneFlags::THREAD) {
            parent_pid
        } else {
            child_tid
        };

        let target_cpu = self
            .runqueues
            .select_target_cpu(child_sched_base.affinity, child_sched_base.last_cpu);

        let mut child_sched = child_sched_base;
        child_sched.exec_ns = 0;
        child_sched.vlag = 0;
        child_sched.last_cpu = target_cpu;

        let mut child_regs = *parent_regs;
        child_regs.ret = 0; // Child sees 0 return value from fork/clone.
        if !args.stack.is_null() {
            child_regs.sp = args.stack.as_usize();
        }
        if flags.contains(CloneFlags::SETTLS) {
            child_regs.tls = args.tls;
        } else if parent_tls != 0 {
            child_regs.tls = parent_tls;
        } else {
            child_regs.tls = parent_regs.tls;
        }

        let child_task = Arc::new(Task::new(
            child_id,
            child_tid,
            child_tgid,
            parent_task.is_kernel && !child_regs.is_user,
            &parent_comm,
            child_sched,
            child_regs,
            child_aspace,
            child_sighand,
            child_files,
            child_signals,
        ));

        let parent_gs = parent_task.inner.lock().gs_base;
        {
            let mut ci = child_task.inner.lock();
            ci.gs_base = parent_gs;
            if flags.contains(CloneFlags::CHILD_CLEARTID) {
                ci.clear_child_tid = args.child_tid_ptr;
            }
            if flags.contains(CloneFlags::CHILD_SETTID) {
                ci.set_child_tid = args.child_tid_ptr;
                if !flags.contains(CloneFlags::VM) && !args.child_tid_ptr.is_null() {
                    // Defer writing into the child's distinct address space until child runs.
                    ci.pending_set_child_tid = args.child_tid_ptr;
                }
            }
        }

        let mut vfork_completion = None;

        if flags.contains(CloneFlags::THREAD) {
            self.procs.insert_thread(Arc::clone(&child_task));
            let mut p = parent_proc_arc.lock();
            p.threads.push(child_id);
            p.all_threads.push(child_id);
        } else {
            let new_ppid = if flags.contains(CloneFlags::PARENT) {
                parent_ppid
            } else {
                parent_pid
            };
            let mut child_proc = Process::new_with_cwd(
                child_tid,
                new_ppid,
                parent_pgid,
                parent_sid,
                child_id,
                flags.exit_signal(),
                cwd,
            );
            child_proc.uid = uid;
            child_proc.euid = euid;
            child_proc.suid = suid;
            child_proc.gid = gid;
            child_proc.egid = egid;
            child_proc.sgid = sgid;
            child_proc.umask = umask;

            if flags.contains(CloneFlags::VFORK) {
                let comp = Arc::new(VforkCompletion::new());
                child_proc.vfork_done = Some(Arc::clone(&comp));
                vfork_completion = Some(comp);
            }

            let real_parent = if new_ppid == parent_pid {
                self.procs
                    .insert_process_and_task(child_proc, Arc::clone(&child_task));
                Some(Arc::clone(&parent_proc_arc))
            } else {
                self.procs.insert_process_task_and_get_parent(
                    child_proc,
                    Arc::clone(&child_task),
                    new_ppid,
                )
            };

            if let Some(real_parent) = real_parent {
                real_parent.lock().children.push(child_tid);
            }
        }

        // Handle CLONE_PARENT_SETTID (always parent VM) and CLONE_CHILD_SETTID (only immediate
        // when `CLONE_VM` shares the address space; non-VM `fork()` defers until child activates
        // its own page table so the parent's TLS is never clobbered!).
        if flags.contains(CloneFlags::PARENT_SETTID) && !args.parent_tid_ptr.is_null() {
            let _ = self.write_user_u32(args.parent_tid_ptr, child_tid as u32);
        }
        if flags.contains(CloneFlags::CHILD_SETTID)
            && flags.contains(CloneFlags::VM)
            && !args.child_tid_ptr.is_null()
        {
            let _ = self.write_user_u32(args.child_tid_ptr, child_tid as u32);
        }

        // Notify kernel runtime to allocate child's kernel stack & full arch trap frame
        // BEFORE making the child runnable on any SMP runqueue.
        KernelServices::notify_task_cloned(parent_id, child_id, &child_regs);

        self.enqueue_unowned_task(&child_task, target_cpu, true, false);

        // If `CLONE_VFORK` and real multitasking context-switching is active, block parent until exec/exit.
        if let Some(comp) = vfork_completion {
            if self.has_context_switch_hook() {
                while !comp.is_done() {
                    let wake_seq = self.task_wake_seq(parent_id);
                    let q_tok = comp.waitq().prepare_wait(parent_id);
                    if comp.is_done() {
                        comp.waitq().finish_wait(q_tok);
                        break;
                    }
                    let park_tok = WaitToken {
                        task_id: parent_id,
                        wait_seq: wake_seq,
                    };
                    let res = self.park_task_on_cpu(self.active_cpu(), park_tok);
                    comp.waitq().finish_wait(q_tok);
                    if res.is_err() {
                        break;
                    }
                }
            }
        }

        Ok(child_tid)
    }

    /// Standard POSIX `fork(2)` wrapper.
    pub fn fork_task(&self, parent_id: TaskId, parent_regs: &TrapRegs) -> SysResult<Tid> {
        let args = CloneArgs {
            flags: CloneFlags(sig::SIGCHLD as u64),
            ..Default::default()
        };
        self.clone_task_for(parent_id, &args, parent_regs)
    }

    /// Standard POSIX `vfork(2)` wrapper.
    pub fn vfork_task(&self, parent_id: TaskId, parent_regs: &TrapRegs) -> SysResult<Tid> {
        let args = CloneArgs {
            flags: CloneFlags::VM | CloneFlags::VFORK | CloneFlags(sig::SIGCHLD as u64),
            ..Default::default()
        };
        self.clone_task_for(parent_id, &args, parent_regs)
    }

    /// Linux `clone3(2)` wrapper.
    pub fn clone3_task(
        &self,
        parent_id: TaskId,
        args3: &Clone3Args,
        parent_regs: &TrapRegs,
    ) -> SysResult<Tid> {
        let args = args3.to_clone_args()?;
        self.clone_task_for(parent_id, &args, parent_regs)
    }

    /// Retrieve the `vfork` completion object for `child_pid`, if created via `CLONE_VFORK`.
    pub fn vfork_completion(&self, child_pid: Pid) -> Option<Arc<VforkCompletion>> {
        self.procs
            .get_process(child_pid)
            .and_then(|p| p.lock().vfork_done.clone())
    }

    /// Reset thread/process state upon `execve`:
    /// - Terminate sibling threads in the thread group.
    /// - Replace address space, unshare & reset signal handlers (preserving `SIG_IGN`),
    ///   unshare & close `FD_CLOEXEC` file descriptors.
    /// - Reset `sigaltstack`, `clear_child_tid`, `robust_list_head`, comm name, and `TrapRegs`.
    /// - Complete any pending `vfork` synchronization so the parent resumes.
    pub fn execve_reset(&self, task_id: TaskId, params: ExecveParams<'_>) -> SysResult<()> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let proc_arc = self.procs.get_process(task.tgid).ok_or(Errno::ESRCH)?;

        // Collect sibling threads and vfork completion.
        let (siblings, vfork_done) = {
            let mut p = proc_arc.lock();
            let sibs: Vec<TaskId> = p
                .threads
                .iter()
                .copied()
                .filter(|&id| id != task_id)
                .collect();
            p.threads.retain(|&id| id == task_id);
            let vf = p.vfork_done.take();
            (sibs, vf)
        };

        // Terminate sibling threads and remove them from runqueues.
        for sib_id in siblings {
            if let Some(sib) = self.procs.get_task(sib_id) {
                self.force_zombie_thread(&sib);
            }
        }

        // Unshare and reset process resources (`LockRank::Process`), dropping old `AddressSpace`
        // strictly outside `task.resources.lock()` (`Process=80` must never drop `AddressSpace=60`).
        let old_aspace = {
            let mut res = task.resources.lock();
            let prev_as = core::mem::replace(&mut res.addr_space, params.new_addr_space.clone());

            if Arc::strong_count(&res.sighand) > 1 {
                let mut cloned = res.sighand.lock().clone();
                cloned.reset_for_exec();
                res.sighand = Arc::new(IrqSpinLock::with_rank(cloned, LockRank::Process));
            } else {
                res.sighand.lock().reset_for_exec();
            }

            if let Some(ref files) = res.files {
                if Arc::strong_count(files) > 1 {
                    let mut cloned = files.lock().clone();
                    cloned.close_cloexec();
                    res.files = Some(Arc::new(IrqSpinLock::with_rank(cloned, LockRank::Process)));
                } else {
                    files.lock().close_cloexec();
                }
            }
            prev_as
        };
        // Activate new address space BEFORE dropping `old_aspace` so the hardware page-table
        // register never points at freed/unmapped frames if `old_aspace` is the last reference.
        if let Some(ref aspace) = params.new_addr_space {
            aspace.activate();
        }
        drop(old_aspace);

        // Reset per-thread execution & signal stack state (`LockRank::Sched`).
        {
            let mut inner = task.inner.lock();
            inner.signals.reset_for_exec();
            inner.pending_siginfo = None;
            inner.clear_child_tid = VirtAddr::ZERO;
            inner.set_child_tid = VirtAddr::ZERO;
            inner.pending_set_child_tid = VirtAddr::ZERO;
            inner.robust_list_head = VirtAddr::ZERO;
            inner.tls = 0;
            let comm = params
                .name
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or(params.name);
            inner.set_comm(comm);
            inner.tls = 0;
            inner.gs_base = 0;
            inner.trap_regs = TrapRegs {
                syscall_nr: 0,
                args: [0; 6],
                ret: 0,
                ip: params.entry_ip,
                sp: params.stack_sp,
                tls: 0,
                flags: 0,
                is_user: true,
            };
        }

        if let Some(hal) = KernelServices::hal() {
            hal.set_user_tls(0);
            hal.set_user_gs_base(0);
        }

        // Wake any vfork parent waiting on this child.
        if let Some(vf) = vfork_done {
            vf.complete();
        }

        Ok(())
    }

    /// Force a thread into `Zombie` state, removing it from any runqueue and performing `CLEARTID`.
    fn force_zombie_thread(&self, task: &Task) {
        let (clear_tid, old_vd, cleared_sig_cnt) = {
            let mut inner = task.inner.lock();
            let ctid = inner.clear_child_tid;
            inner.clear_child_tid = VirtAddr::ZERO;
            let vd = inner.sched.vdeadline;
            let sig_cnt = inner.signals.pending.bits().count_ones();
            inner.signals.pending = SignalSet::EMPTY;
            task.set_state_locked(&mut inner, TaskState::Zombie);
            (ctid, vd, sig_cnt)
        };
        self.sub_thread_sig_hint(task.tid, cleared_sig_cnt);

        if !clear_tid.is_null() {
            let _ = self.write_user_u32(clear_tid, 0);
            let _ = self.futex_wake_for(task.id, clear_tid, 1, false);
            let _ = self.futex_wake_for(task.id, clear_tid, 1, true);
        }

        match task.ownership() {
            CpuOwnership::OnRq(cpu) => {
                if self
                    .runqueues
                    .remove_from_cpu(cpu, task.id, Some(old_vd))
                    .is_some()
                {
                    let _ = task.ownership.dequeue_from_rq(cpu);
                }
            }
            CpuOwnership::OnCpu(cpu) => {
                self.runqueues.cpu(cpu).set_need_resched();
            }
            CpuOwnership::Unowned | CpuOwnership::Dispatching(_) => {}
        }
    }

    /// Terminate a single thread (`exit(2)`). If it is the last live thread in its process,
    /// finalizes the process zombie state, reparents children to PID 1, completes `vfork`,
    /// delivers `SIGCHLD` to parent, and wakes parent's `wait4` queue.
    /// Return `true` if `tid` has either been removed from the process table or reached
    /// `TaskState::Zombie` (so its kernel stack may be reclaimed once `on_cpu == false`).
    #[inline]
    pub fn is_task_reapable(&self, tid: TaskId) -> bool {
        self.procs
            .get_task(tid)
            .map_or(true, |t| t.state() == TaskState::Zombie)
    }

    pub fn do_exit_task(&self, task_id: TaskId, status: WaitStatus) {
        let Some((task, proc_arc)) = self.procs.get_task_and_process(task_id) else {
            return;
        };
        self.do_exit_task_resolved(task, proc_arc, status, true);
    }

    fn do_exit_task_resolved(
        &self,
        task: Arc<Task>,
        proc_arc: Arc<IrqSpinLock<Process>>,
        status: WaitStatus,
        reap_non_leader: bool,
    ) {
        let task_id = task.id;
        self.force_zombie_thread(&task);

        let (is_last, did_reap_thread, pid, ppid, child_uid, exit_sig, orphans, vfork_done) = {
            let mut p = proc_arc.lock();
            p.threads.retain(|&id| id != task_id);
            let last = p.threads.is_empty();
            if last && !p.exited {
                p.exited = true;
                p.stopped = false;
                p.exit_status = Some(status);
                let orphans = core::mem::take(&mut p.children);
                let vf = p.vfork_done.take();
                (true, false, p.pid, p.ppid, p.uid, p.exit_signal, orphans, vf)
            } else {
                let reap_now = !last && reap_non_leader && task.tid != p.pid;
                if reap_now {
                    // Single non-leader thread exiting (`sys_exit` / `pthread_exit`): detach
                    // immediately from `all_threads` so its `Task` & 64 KiB kernel stack are
                    // reclaimed rather than leaking until the entire process exits.
                    p.all_threads.retain(|&id| id != task_id);
                }
                (false, reap_now, p.pid, p.ppid, p.uid, 0, Vec::new(), None)
            }
        };

        if !is_last {
            if did_reap_thread {
                let leftover_sigs = {
                    let mut ti = task.inner.lock();
                    let c = ti.signals.pending.bits().count_ones();
                    ti.signals.pending = SignalSet::EMPTY;
                    c
                };
                self.sub_thread_sig_hint(task.tid, leftover_sigs);
                self.procs.remove_task_entry(task_id);
            }
            return;
        }

        // Complete vfork if child exited before execve.
        if let Some(vf) = vfork_done {
            vf.complete();
        }

        // Reparent any remaining children to PID 1 (`init`).
        if !orphans.is_empty() && pid != 1 {
            let mut any_zombie_orphan = false;
            for child_pid in &orphans {
                if let Some(child_arc) = self.procs.get_process(*child_pid) {
                    let mut cp = child_arc.lock();
                    cp.ppid = 1;
                    if cp.exited {
                        any_zombie_orphan = true;
                    }
                }
            }
            if let Some(init_arc) = self.procs.get_process(1) {
                let init_waitq = {
                    let mut init_p = init_arc.lock();
                    for child_pid in orphans {
                        if !init_p.children.contains(&child_pid) {
                            init_p.children.push(child_pid);
                        }
                    }
                    Arc::clone(&init_p.child_waitq)
                };
                if any_zombie_orphan {
                    let _ = self.queue_signal_to_proc_arc(&init_arc, 1, sig::SIGCHLD, true);
                    init_waitq.wake_all();
                }
            }
        }

        // Notify parent process (SIGCHLD + wake child_waitq, or auto-reap on SA_NOCLDWAIT/SIG_IGN)
        // using a single `ProcessTable` lookup for `ppid`.
        if ppid > 0 {
            if let Some(parent_arc) = self.procs.get_process(ppid) {
                let (leader_id, child_waitq) = {
                    let pp = parent_arc.lock();
                    (pp.threads.first().copied(), Arc::clone(&pp.child_waitq))
                };
                let (auto_reap, exit_sig_actionable) = if exit_sig != 0 {
                    if let Some(leader_task) = leader_id.and_then(|tid| self.procs.get_task(tid)) {
                        let sighand = leader_task.sighand();
                        let guard = sighand.lock();
                        if let Ok(act) = guard.get(exit_sig) {
                            let ar = exit_sig == sig::SIGCHLD
                                && (act.handler == SIG_IGN || (act.flags & SA_NOCLDWAIT) != 0);
                            let actionable = !(act.handler == SIG_IGN
                                || (act.handler == SIG_DFL
                                    && default_action(exit_sig) == DefaultAction::Ign));
                            (ar, actionable)
                        } else {
                            (false, true)
                        }
                    } else {
                        (false, false)
                    }
                } else {
                    (false, false)
                };

                let wake_parent_directly = !self.is_global_scheduler();
                if auto_reap {
                    parent_arc.lock().children.retain(|&c| c != pid);
                    child_waitq.wake_all();
                    if wake_parent_directly {
                        if let Some(tid) = leader_id {
                            self.wake_task_internal(tid);
                        }
                    }
                    self.reap_process_and_hints(pid);
                } else {
                    if exit_sig != 0 {
                        let cld_code = match status {
                            WaitStatus::Exited(_) => CLD_EXITED,
                            WaitStatus::Signaled { core_dumped: true, .. } => CLD_DUMPED,
                            WaitStatus::Signaled { core_dumped: false, .. } => CLD_KILLED,
                            WaitStatus::Stopped(_) => CLD_STOPPED,
                            WaitStatus::Continued => CLD_CONTINUED,
                        };
                        let info = Some((exit_sig, cld_code, 0, pid, child_uid));
                        let _ = self.queue_signal_to_proc_arc_with_info(
                            &parent_arc,
                            ppid,
                            exit_sig,
                            exit_sig_actionable || wake_parent_directly,
                            info,
                        );
                    } else if wake_parent_directly {
                        if let Some(tid) = leader_id {
                            self.wake_task_internal(tid);
                        }
                    }
                    child_waitq.wake_all();
                }
            }
        }
    }

    /// Terminate every thread in `task_id`'s thread group (`exit_group(2)`).
    pub fn do_exit_group(&self, task_id: TaskId, status: WaitStatus) {
        let Some((task, proc_arc)) = self.procs.get_task_and_process(task_id) else {
            return;
        };
        let siblings: Vec<TaskId> = {
            let p = proc_arc.lock();
            if p.threads.len() <= 1 {
                Vec::new()
            } else {
                p.threads
                    .iter()
                    .copied()
                    .filter(|&id| id != task_id)
                    .collect()
            }
        };

        for sib in siblings {
            if let Some((sib_task, sib_proc)) = self.procs.get_task_and_process(sib) {
                self.do_exit_task_resolved(sib_task, sib_proc, status, false);
            }
        }
        self.do_exit_task_resolved(task, proc_arc, status, false);
    }

    /// Non-blocking single pass of `wait4` / `waitpid`.
    /// Returns:
    /// - `Ok(Some((child_pid, status)))` when a matching child event was found (and reaped unless `WNOWAIT`).
    /// - `Ok(None)` when matching children exist but none have changed state yet.
    /// - `Err(Errno::ECHILD)` when no matching children exist.
    pub fn try_wait4_once(
        &self,
        caller_pid: Pid,
        pid: Pid,
        options: u32,
    ) -> SysResult<Option<(Pid, WaitStatus)>> {
        let parent_arc = self.procs.get_process(caller_pid).ok_or(Errno::ESRCH)?;
        self.try_wait4_once_with_parent(&parent_arc, pid, options)
    }

    fn try_wait4_once_with_parent(
        &self,
        parent_arc: &Arc<IrqSpinLock<Process>>,
        pid: Pid,
        options: u32,
    ) -> SysResult<Option<(Pid, WaitStatus)>> {
        let (caller_pgid, single_child, extra_children) = {
            let p = parent_arc.lock();
            if p.children.is_empty() {
                return Err(Errno::ECHILD);
            } else if p.children.len() == 1 {
                (p.pgid, Some(p.children[0]), Vec::new())
            } else {
                (p.pgid, None, p.children.clone())
            }
        };

        let mut matched_any = false;
        let nowait = (options & WNOWAIT) != 0;
        let want_stopped = (options & WUNTRACED) != 0;
        let want_continued = (options & WCONTINUED) != 0;

        let iter_slice: &[Pid] = match single_child {
            Some(ref c) => core::slice::from_ref(c),
            None => &extra_children,
        };

        for &child_pid in iter_slice {
            if pid > 0 && child_pid != pid {
                continue;
            }
            let Some(child_arc) = self.procs.get_process(child_pid) else {
                continue;
            };
            // Single lock on `child_arc` merges selector match + status inspection.
            let (matches_selector, event) = {
                let mut cp = child_arc.lock();
                let matches = if pid > 0 {
                    cp.pid == pid
                } else if pid == -1 {
                    true
                } else if pid == 0 {
                    cp.pgid == caller_pgid
                } else {
                    cp.pgid == -pid
                };
                if !matches {
                    (false, None)
                } else if cp.exited {
                    let st = cp.exit_status.unwrap_or(WaitStatus::Exited(0));
                    (true, Some((st, true)))
                } else if want_stopped && cp.stopped && !cp.stop_reported {
                    if !nowait {
                        cp.stop_reported = true;
                    }
                    (true, Some((WaitStatus::Stopped(cp.stop_sig), false)))
                } else if want_continued && cp.continued_unreported {
                    if !nowait {
                        cp.continued_unreported = false;
                    }
                    (true, Some((WaitStatus::Continued, false)))
                } else {
                    (true, None)
                }
            };
            if !matches_selector {
                continue;
            }
            matched_any = true;

            if let Some((status, should_reap)) = event {
                if should_reap && !nowait {
                    parent_arc.lock().children.retain(|&c| c != child_pid);
                    self.reap_process_and_hints(child_pid);
                }
                return Ok(Some((child_pid, status)));
            }
        }

        if !matched_any {
            Err(Errno::ECHILD)
        } else {
            Ok(None)
        }
    }

    /// Full POSIX `wait4` / `waitpid` implementation for `caller_id`.
    pub fn wait4_for(
        &self,
        caller_id: TaskId,
        cpu_id: usize,
        pid: Pid,
        options: u32,
    ) -> SysResult<(Pid, WaitStatus)> {
        let (caller, parent_arc) = self
            .procs
            .get_task_and_process(caller_id)
            .ok_or(Errno::ESRCH)?;
        let child_waitq = Arc::clone(&parent_arc.lock().child_waitq);

        loop {
            if let Some(res) = self.try_wait4_once_with_parent(&parent_arc, pid, options)? {
                return Ok(res);
            }
            if (options & WNOHANG) != 0 {
                return Ok((0, WaitStatus::Exited(0)));
            }
            if self.has_deliverable_signal_for_task(&caller) {
                return Err(Errno::EINTR);
            }
            let wake_seq = caller.wake_epoch.load(Ordering::Acquire);
            let q_tok = child_waitq.prepare_wait(caller_id);
            if let Some(res) = self.try_wait4_once_with_parent(&parent_arc, pid, options)? {
                child_waitq.finish_wait(q_tok);
                return Ok(res);
            }
            if child_waitq.is_token_woken(q_tok) {
                child_waitq.finish_wait(q_tok);
                continue;
            }
            let cur_cpu = self.live_cpu_for_park(cpu_id);
            let park_res = self.park_task_on_cpu_for_task(cur_cpu, &caller, wake_seq);
            child_waitq.finish_wait(q_tok);
            if let Some(res) = self.try_wait4_once_with_parent(&parent_arc, pid, options)? {
                return Ok(res);
            }
            park_res?;
        }
    }

    /// Full POSIX `waitid(idtype, id, options)` returning structured [`SigInfo`].
    pub fn waitid_for(
        &self,
        caller_id: TaskId,
        cpu_id: usize,
        idtype: WaitIdType,
        id: Pid,
        options: u32,
    ) -> SysResult<SigInfo> {
        if (options & (WEXITED | WSTOPPED | WCONTINUED)) == 0 {
            return Err(Errno::EINVAL);
        }
        let pid_selector = match idtype {
            WaitIdType::All => -1,
            WaitIdType::Pid => {
                if id <= 0 {
                    return Err(Errno::EINVAL);
                }
                id
            }
            WaitIdType::Pgid => {
                if id < 0 {
                    return Err(Errno::EINVAL);
                }
                if id == 0 {
                    0
                } else {
                    -id
                }
            }
        };

        let (child_pid, status) = self.wait4_for(caller_id, cpu_id, pid_selector, options)?;
        if child_pid == 0 {
            return Ok(SigInfo::default());
        }
        let (si_code, si_status) = match status {
            WaitStatus::Exited(code) => (CLD_EXITED, code),
            WaitStatus::Signaled { sig, core_dumped } => {
                (if core_dumped { CLD_DUMPED } else { CLD_KILLED }, sig as i32)
            }
            WaitStatus::Stopped(sig) => (CLD_STOPPED, sig as i32),
            WaitStatus::Continued => (CLD_CONTINUED, sig::SIGCONT as i32),
        };
        Ok(SigInfo {
            si_signo: sig::SIGCHLD as i32,
            si_errno: 0,
            si_code,
            si_pid: child_pid,
            si_uid: 0,
            si_status,
            si_addr: 0,
        })
    }

    // ========================================================================
    // PGID / SID Management
    // ========================================================================

    pub fn set_pgid_for(&self, caller_pid: Pid, pid: Pid, pgid: Pid) -> SysResult<()> {
        if pgid < 0 {
            return Err(Errno::EINVAL);
        }
        let target_pid = if pid == 0 { caller_pid } else { pid };
        let new_pgid = if pgid == 0 { target_pid } else { pgid };

        let caller_sid = self
            .procs
            .get_process(caller_pid)
            .ok_or(Errno::ESRCH)?
            .lock()
            .sid;

        let target_arc = self.procs.get_process(target_pid).ok_or(Errno::ESRCH)?;
        let (old_pgid, target_sid, target_ppid) = {
            let tp = target_arc.lock();
            (tp.pgid, tp.sid, tp.ppid)
        };

        // Must be self or a direct child.
        if target_pid != caller_pid && target_ppid != caller_pid {
            return Err(Errno::ESRCH);
        }
        // Session leader cannot change its process group.
        if target_pid == target_sid {
            return Err(Errno::EPERM);
        }
        // Target must belong to caller's session.
        if target_sid != caller_sid {
            return Err(Errno::EPERM);
        }
        // If joining an existing process group other than `target_pid`, verify it's in same session.
        if new_pgid != target_pid {
            let members = self.procs.pgroup_members(new_pgid);
            if members.is_empty() {
                return Err(Errno::EPERM);
            }
            let same_session = members.iter().any(|&mpid| {
                self.procs
                    .get_process(mpid)
                    .map_or(false, |m| m.lock().sid == caller_sid)
            });
            if !same_session {
                return Err(Errno::EPERM);
            }
        }

        if old_pgid != new_pgid {
            target_arc.lock().pgid = new_pgid;
            self.procs.move_process_pgroup(target_pid, old_pgid, new_pgid);
        }
        Ok(())
    }

    pub fn setsid_for(&self, caller_pid: Pid) -> SysResult<Pid> {
        let proc_arc = self.procs.get_process(caller_pid).ok_or(Errno::ESRCH)?;
        // Fail with EPERM if any process already has pgid == caller_pid.
        if !self.procs.pgroup_members(caller_pid).is_empty() {
            return Err(Errno::EPERM);
        }
        let (old_pgid, old_sid) = {
            let mut p = proc_arc.lock();
            let old = (p.pgid, p.sid);
            p.pgid = caller_pid;
            p.sid = caller_pid;
            old
        };
        self.procs
            .move_process_session(caller_pid, old_pgid, old_sid, caller_pid);
        Ok(caller_pid)
    }

    // ========================================================================
    // Signal Sending (`kill`/`tkill`/`tgkill`), Stop/Continue, Delivery & `rt_sigreturn`
    // ========================================================================

    /// Queue a process-directed signal to `target_pid` and wake an appropriate thread.
    fn queue_signal_to_process(&self, target_pid: Pid, sig_num: u32) -> SysResult<()> {
        self.queue_signal_to_process_with_info(target_pid, sig_num, None)
    }

    fn queue_signal_to_process_with_info(
        &self,
        target_pid: Pid,
        sig_num: u32,
        siginfo: Option<(u32, i32, u64, Pid, u32)>,
    ) -> SysResult<()> {
        if sig_num > sig::NSIG {
            return Err(Errno::EINVAL);
        }
        let proc_arc = self.procs.get_process(target_pid).ok_or(Errno::ESRCH)?;
        if sig_num == 0 {
            return Ok(());
        }
        self.queue_signal_to_proc_arc_with_info(&proc_arc, target_pid, sig_num, true, siginfo)
    }

    fn queue_signal_to_proc_arc(
        &self,
        proc_arc: &Arc<IrqSpinLock<Process>>,
        target_pid: Pid,
        sig_num: u32,
        wake_threads: bool,
    ) -> SysResult<()> {
        self.queue_signal_to_proc_arc_with_info(proc_arc, target_pid, sig_num, wake_threads, None)
    }

    fn queue_signal_to_proc_arc_with_info(
        &self,
        proc_arc: &Arc<IrqSpinLock<Process>>,
        target_pid: Pid,
        sig_num: u32,
        wake_threads: bool,
        siginfo: Option<(u32, i32, u64, Pid, u32)>,
    ) -> SysResult<()> {
        if !is_valid_signal(sig_num) {
            return Err(Errno::EINVAL);
        }

        let (single_thread, extra_threads, was_stopped, ppid) = {
            let mut p = proc_arc.lock();
            if p.exited {
                return Ok(());
            }
            // Increment lock-free hint BEFORE mutating `shared_pending`, then reconcile
            // any stop/continue cancellation so hint is always >= actual pending count.
            let old_cnt = p.shared_pending.bits().count_ones();
            let will_add = u32::from(!p.shared_pending.contains(sig_num));
            if will_add > 0 {
                self.add_proc_sig_hint(target_pid, will_add);
            }
            p.queue_shared_signal(sig_num);
            if let Some(info) = siginfo {
                p.pending_siginfo = Some(info);
            }
            let new_cnt = p.shared_pending.bits().count_ones();
            let expected = old_cnt + will_add;
            if expected > new_cnt {
                self.sub_proc_sig_hint(target_pid, expected - new_cnt);
            }

            let was_stopped = p.stopped;
            if sig_num == sig::SIGCONT && p.stopped {
                p.stopped = false;
                p.stop_sig = 0;
                p.stop_reported = false;
                p.continued_unreported = true;
            }
            let need_threads = wake_threads
                || sig_num == sig::SIGKILL
                || (sig_num == sig::SIGCONT && was_stopped);
            let (st, et) = if !need_threads || p.threads.is_empty() {
                (None, Vec::new())
            } else if p.threads.len() == 1 {
                (Some(p.threads[0]), Vec::new())
            } else {
                (None, p.threads.clone())
            };
            (st, et, was_stopped, p.ppid)
        };

        let threads: &[TaskId] = match single_thread {
            Some(ref id) => core::slice::from_ref(id),
            None => &extra_threads,
        };

        // Side-effect: `SIGCONT` resumes stopped threads and notifies parent `wait4(WCONTINUED)`.
        if sig_num == sig::SIGCONT && was_stopped {
            for &tid in threads {
                self.resume_stopped_thread(tid);
            }
            if ppid > 0 {
                if let Some(parent_arc) = self.procs.get_process(ppid) {
                    let wq = Arc::clone(&parent_arc.lock().child_waitq);
                    wq.wake_all();
                }
            }
            return Ok(());
        }

        // `SIGKILL` immediately wakes all stopped/blocked threads so they die promptly.
        if sig_num == sig::SIGKILL {
            for &tid in threads {
                self.resume_stopped_thread(tid);
                self.wake_task_internal(tid);
            }
            return Ok(());
        }

        if !wake_threads {
            return Ok(());
        }

        // Wake the first thread that does not mask `sig_num`.
        for &tid in threads {
            if let Some(t) = self.procs.get_task(tid) {
                let masked = t.inner.lock().signals.sigmask.contains(sig_num);
                if !masked {
                    self.wake_task_arc(&t, false);
                    break;
                }
            }
        }
        KernelServices::notify_signal_event();
        Ok(())
    }

    fn resume_stopped_thread(&self, task_id: TaskId) {
        let Some(task) = self.procs.get_task(task_id) else {
            return;
        };
        let cur_cpu = self.active_cpu();
        let enqueued = {
            let mut inner = task.inner.lock();
            if inner.state != TaskState::Stopped {
                return;
            }
            task.set_state_locked(&mut inner, TaskState::Ready);
            task.pending_wakeup.store(true, Ordering::SeqCst);
            core::sync::atomic::fence(Ordering::SeqCst);
            if task.ownership() != CpuOwnership::Unowned {
                // Still switching off CPU; `schedule_cpu_ex` will observe `Ready` or `pending_wakeup`.
                return;
            }
            let dst = self
                .runqueues
                .select_target_cpu(inner.sched.affinity, inner.sched.last_cpu);
            if task.ownership.enqueue(dst).is_err() {
                return;
            }
            task.pending_wakeup.store(false, Ordering::SeqCst);
            inner.sched.last_cpu = dst;
            (dst, inner.sched.to_rq_entry(task.id))
        };
        let (target_cpu, entry) = enqueued;
        let preempt = self.runqueues.enqueue(target_cpu, entry, true, false);
        if preempt && target_cpu != cur_cpu {
            if let Some(hal) = KernelServices::hal() {
                hal.send_ipi(target_cpu, RESCHED_IPI_VECTOR);
            }
        }
    }

    /// Transition all live threads in `pid` into `TaskState::Stopped` and notify parent.
    pub fn stop_process(&self, pid: Pid, stop_sig: u32) {
        let Some(proc_arc) = self.procs.get_process(pid) else {
            return;
        };
        let (threads, ppid) = {
            let mut p = proc_arc.lock();
            if p.exited {
                return;
            }
            p.stopped = true;
            p.stop_sig = stop_sig;
            p.stop_reported = false;
            p.continued_unreported = false;
            (p.threads.clone(), p.ppid)
        };

        for tid in threads {
            if let Some(task) = self.procs.get_task(tid) {
                let old_vd = {
                    let mut inner = task.inner.lock();
                    let vd = inner.sched.vdeadline;
                    if inner.state != TaskState::Zombie {
                        task.set_state_locked(&mut inner, TaskState::Stopped);
                    }
                    vd
                };
                match task.ownership() {
                    CpuOwnership::OnRq(cpu) => {
                        if self
                            .runqueues
                            .remove_from_cpu(cpu, tid, Some(old_vd))
                            .is_some()
                        {
                            let _ = task.ownership.dequeue_from_rq(cpu);
                        }
                    }
                    CpuOwnership::OnCpu(cpu) => {
                        self.runqueues.cpu(cpu).set_need_resched();
                    }
                    CpuOwnership::Unowned | CpuOwnership::Dispatching(_) => {}
                }
            }
        }

        if ppid > 0 {
            let send_chld = self
                .procs
                .get_process(ppid)
                .and_then(|p| p.lock().threads.first().copied())
                .and_then(|t| self.procs.get_task(t))
                .map_or(true, |pt| {
                    pt.sighand()
                        .lock()
                        .get(sig::SIGCHLD)
                        .map_or(true, |act| (act.flags & SA_NOCLDSTOP) == 0)
                });
            if send_chld {
                let _ = self.queue_signal_to_process(ppid, sig::SIGCHLD);
            }
            if let Some(parent_arc) = self.procs.get_process(ppid) {
                let wq = Arc::clone(&parent_arc.lock().child_waitq);
                wq.wake_all();
            }
        }
    }

    /// Standard POSIX `kill(pid, sig)` sent from `caller_pid`.
    pub fn kill_from(&self, caller_pid: Pid, pid: Pid, sig_num: u32) -> SysResult<()> {
        if sig_num > sig::NSIG {
            return Err(Errno::EINVAL);
        }
        let siginfo = if sig_num != 0 {
            let caller_uid = self
                .procs
                .get_process(caller_pid)
                .map_or(0, |p| p.lock().uid);
            Some((sig_num, 0i32, 0u64, caller_pid, caller_uid))
        } else {
            None
        };
        if pid > 0 {
            return self.queue_signal_to_process_with_info(pid, sig_num, siginfo);
        }
        if pid == 0 {
            let pgid = self
                .procs
                .get_process(caller_pid)
                .ok_or(Errno::ESRCH)?
                .lock()
                .pgid;
            let members = self.procs.pgroup_members(pgid);
            if members.is_empty() {
                return Err(Errno::ESRCH);
            }
            for target in members {
                let _ = self.queue_signal_to_process_with_info(target, sig_num, siginfo);
            }
            return Ok(());
        }
        if pid == -1 {
            let mut sent = false;
            for target in self.procs.all_pids() {
                if target > 1 && target != caller_pid {
                    let _ = self.queue_signal_to_process_with_info(target, sig_num, siginfo);
                    sent = true;
                }
            }
            return if sent { Ok(()) } else { Err(Errno::ESRCH) };
        }
        // pid < -1: send to process group `-pid`.
        let pgid = -pid;
        let members = self.procs.pgroup_members(pgid);
        if members.is_empty() {
            return Err(Errno::ESRCH);
        }
        for target in members {
            let _ = self.queue_signal_to_process_with_info(target, sig_num, siginfo);
        }
        Ok(())
    }

    /// Linux `tkill(tid, sig)` sending a thread-directed signal.
    pub fn tkill(&self, tid: Tid, sig_num: u32) -> SysResult<()> {
        self.tkill_with_info(tid, sig_num, None)
    }

    /// Queue a directed signal to `tid` with explicit `SA_SIGINFO` metadata
    /// `(si_code, si_addr, sender_pid, sender_uid)` (e.g., synchronous `SIGSEGV`/`SIGBUS`/`SIGILL`).
    pub fn send_signal_tid_info_for(
        &self,
        tid: Tid,
        sig_num: u32,
        si_code: i32,
        si_addr: u64,
        sender_pid: Pid,
        sender_uid: u32,
    ) -> SysResult<()> {
        self.tkill_with_info(
            tid,
            sig_num,
            Some((sig_num, si_code, si_addr, sender_pid, sender_uid)),
        )
    }

    fn tkill_with_info(
        &self,
        tid: Tid,
        sig_num: u32,
        siginfo: Option<(u32, i32, u64, Pid, u32)>,
    ) -> SysResult<()> {
        if tid <= 0 || sig_num > sig::NSIG {
            return Err(Errno::EINVAL);
        }
        let task = self.procs.get_task_by_tid(tid).ok_or(Errno::ESRCH)?;
        if sig_num == 0 {
            return Ok(());
        }
        if !is_valid_signal(sig_num) {
            return Err(Errno::EINVAL);
        }
        let masked = {
            let mut inner = task.inner.lock();
            if inner.state == TaskState::Zombie {
                return Ok(());
            }
            let old_cnt = inner.signals.pending.bits().count_ones();
            let will_add = u32::from(!inner.signals.pending.contains(sig_num));
            if will_add > 0 {
                self.add_thread_sig_hint(task.tid, will_add);
            }
            inner.signals.queue_thread_signal(sig_num)?;
            if let Some(info) = siginfo {
                inner.pending_siginfo = Some(info);
            }
            let new_cnt = inner.signals.pending.bits().count_ones();
            let expected = old_cnt + will_add;
            if expected > new_cnt {
                self.sub_thread_sig_hint(task.tid, expected - new_cnt);
            }
            inner.signals.sigmask.contains(sig_num)
        };
        if sig_num == sig::SIGCONT {
            let _ = self.queue_signal_to_process(task.tgid, sig::SIGCONT);
        } else if sig_num == sig::SIGKILL {
            self.resume_stopped_thread(task.id);
            self.wake_task_arc(&task, false);
        } else if !masked {
            self.wake_task_arc(&task, false);
        }
        KernelServices::notify_signal_event();
        Ok(())
    }

    /// Consume pending `SA_SIGINFO` metadata `(sig, si_code, si_addr, si_pid, si_uid)` for `task_id`,
    /// preferring thread-specific fault metadata over process-directed signal metadata.
    pub fn take_fault_siginfo_for(
        &self,
        task_id: TaskId,
    ) -> Option<(u32, i32, u64, Pid, u32)> {
        let task = self.get_task_fast(task_id, self.active_cpu())?;
        // 1. Thread-private fault/tkill siginfo first (`LockRank::Sched`, dropped before `Process`).
        if let Some(info) = task.inner.lock().pending_siginfo.take() {
            return Some(info);
        }
        // 2. Process-shared siginfo (`LockRank::Process`, zero lock nesting).
        let proc_arc = self.procs.get_process(task.tgid)?;
        let info = proc_arc.lock().pending_siginfo.take();
        info
    }

    /// Linux `tgkill(tgid, tid, sig)` verifying `tid` belongs to process `tgid`.
    pub fn tgkill(&self, tgid: Pid, tid: Tid, sig_num: u32) -> SysResult<()> {
        if tgid <= 0 || tid <= 0 || sig_num > sig::NSIG {
            return Err(Errno::EINVAL);
        }
        let task = self.procs.get_task_by_tid(tid).ok_or(Errno::ESRCH)?;
        if task.tgid != tgid {
            return Err(Errno::ESRCH);
        }
        self.tkill(tid, sig_num)
    }

    /// Configure or query `rt_sigaction` for `task_id`'s signal handler table.
    pub fn set_sigaction_for(
        &self,
        task_id: TaskId,
        sig_num: u32,
        act: Option<SigAction>,
    ) -> SysResult<SigAction> {
        if !is_valid_signal(sig_num) {
            return Err(Errno::EINVAL);
        }
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let sighand = task.sighand();
        let old = sighand.lock().set(sig_num, act)?;
        Ok(old)
    }

    /// Update `rt_sigprocmask` for `task_id`.
    pub fn sigprocmask_for(
        &self,
        task_id: TaskId,
        how: i32,
        set: Option<SignalSet>,
    ) -> SysResult<SignalSet> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let res = task.inner.lock().signals.sigprocmask(how, set);
        res
    }

    /// Single-pass lock-free check for the userspace return fast path (`on_user_return`):
    /// returns `true` only if `cpu` needs preemptive rescheduling or its running task may have
    /// pending signals, avoiding redundant `active_cpu()` / task lookups on every syscall.
    #[inline]
    pub fn needs_user_return_work(&self, cpu: usize) -> bool {
        let rq = self.runqueues.cpu(cpu);
        if rq.need_resched() && rq.can_preempt() {
            return true;
        }
        let (pid, tid) = rq.current_pid_tid();
        if tid <= 0 || pid <= 0 {
            return false;
        }
        !self.fast_no_signals_for_ids(pid, tid)
    }

    /// Query `rt_sigpending` (thread-directed | process-directed) for `task_id`.
    /// Lock-free (0 spinlocks) on the common case where no signals are pending for this task.
    pub fn pending_signals_for(&self, task_id: TaskId) -> SignalSet {
        let cpu = self.active_cpu();
        let (pid, tid) = self.runqueues.cpu(cpu).current_pid_tid();
        if tid > 0
            && (tid as u64) == task_id.as_u64()
            && pid > 0
            && self.fast_no_signals_for_ids(pid, tid)
        {
            return SignalSet::EMPTY;
        }
        let Some(task) = self.get_task_fast(task_id, cpu) else {
            return SignalSet::EMPTY;
        };
        if self.fast_no_signals_for_ids(task.tgid, task.tid) {
            return SignalSet::EMPTY;
        }
        let shared = self
            .procs
            .get_process(task.tgid)
            .map_or(SignalSet::EMPTY, |p| p.lock().shared_pending);
        let pending = task.inner.lock().signals.combined_pending(shared);
        pending
    }

    /// Atomically dequeue the lowest pending signal matching `mask` from `task_id`'s
    /// thread-private `pending` set first, then process-shared `shared_pending`, keeping
    /// lock-free `sig_hint_tid` / `sig_hint_pid` counters exact (used by `signalfd` / `rt_sigtimedwait`).
    pub fn dequeue_pending_signal_for(
        &self,
        task_id: TaskId,
        mask: SignalSet,
    ) -> SysResult<Option<u32>> {
        if mask.is_empty() {
            return Ok(None);
        }
        let cpu = self.active_cpu();
        let (pid, tid) = self.runqueues.cpu(cpu).current_pid_tid();
        if tid > 0
            && (tid as u64) == task_id.as_u64()
            && pid > 0
            && self.fast_no_signals_for_ids(pid, tid)
        {
            return Ok(None);
        }
        let (task, proc_arc) = self
            .procs
            .get_task_and_process(task_id)
            .ok_or(Errno::ESRCH)?;
        if self.fast_no_signals_for_ids(task.tgid, task.tid) {
            return Ok(None);
        }

        // 1. Thread-private pending signals first (`LockRank::Sched`, dropped before `Process`).
        let thread_sig = {
            let mut ti = task.inner.lock();
            let matching = SignalSet(ti.signals.pending.bits() & mask.bits());
            if let Some(sig_num) = matching.first_pending() {
                let old_cnt = ti.signals.pending.bits().count_ones();
                ti.signals.pending.remove(sig_num);
                let new_cnt = ti.signals.pending.bits().count_ones();
                Some((sig_num, old_cnt.saturating_sub(new_cnt)))
            } else {
                None
            }
        };
        if let Some((sig_num, removed)) = thread_sig {
            self.sub_thread_sig_hint(task.tid, removed);
            return Ok(Some(sig_num));
        }

        // 2. Process-shared pending signals (`LockRank::Process`, zero lock nesting).
        let proc_sig = {
            let mut p = proc_arc.lock();
            let matching = SignalSet(p.shared_pending.bits() & mask.bits());
            if let Some(sig_num) = matching.first_pending() {
                let old_cnt = p.shared_pending.bits().count_ones();
                p.shared_pending.remove(sig_num);
                let new_cnt = p.shared_pending.bits().count_ones();
                Some((sig_num, old_cnt.saturating_sub(new_cnt)))
            } else {
                None
            }
        };
        if let Some((sig_num, removed)) = proc_sig {
            self.sub_proc_sig_hint(task.tgid, removed);
            return Ok(Some(sig_num));
        }

        Ok(None)
    }

    /// Configure or query `sigaltstack` for `task_id`.
    pub fn sigaltstack_for(
        &self,
        task_id: TaskId,
        new: Option<SigAltStack>,
        current_sp: usize,
    ) -> SysResult<SigAltStack> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let res = task.inner.lock().signals.altstack.apply(new, current_sp);
        res
    }

    /// Deliver the next pending unmasked signal for `task_id`, mutating `regs` for handler entry
    /// or applying kernel Stop/Terminate actions.
    ///
    /// Releases all process/scheduler spinlocks before copying the serialized `RtSigFrame` to
    /// userspace (avoiding `#PF` -> `AddressSpace(60)` lock inversion) and converts a faulty
    /// user signal stack into `SIGSEGV`.
    pub fn deliver_pending_signal_for(
        &self,
        task_id: TaskId,
        regs: &mut TrapRegs,
        arch_restorer: usize,
    ) -> SignalDeliveryOutcome {
        self.deliver_pending_signal_with_copy(task_id, regs, arch_restorer, |va, bytes| {
            if let Some(hal) = KernelServices::hal() {
                hal.usercopy_to(va, bytes).map(|_| ())
            } else {
                Ok(())
            }
        })
    }

    /// Signal delivery helper with an injectable frame-copy callback (for arch integration & tests).
    pub fn deliver_pending_signal_with_copy<F>(
        &self,
        task_id: TaskId,
        regs: &mut TrapRegs,
        arch_restorer: usize,
        copy_frame_to_user: F,
    ) -> SignalDeliveryOutcome
    where
        F: FnOnce(VirtAddr, &[u8]) -> SysResult<()>,
    {
        let Some((task, proc_arc)) = self.procs.get_task_and_process(task_id) else {
            return SignalDeliveryOutcome::None;
        };
        if self.fast_no_signals_for_ids(task.tgid, task.tid) {
            return SignalDeliveryOutcome::None;
        }
        let sighand_arc = task.sighand();

        // Strict lock order: Process (80) -> drop -> SigHandlers (80) -> TaskInner (90) -> drop all!
        let (sender_pid, sender_uid, initial_shared) = {
            let p = proc_arc.lock();
            (p.pid, p.uid, p.shared_pending)
        };
        let mut shared_pending = initial_shared;

        let ((mut outcome, pending_frame_copy), removed_thread_sigs) = {
            let mut handlers = sighand_arc.lock();
            let mut ti = task.inner.lock();
            let old_t_cnt = ti.signals.pending.bits().count_ones();
            let res = ti.signals.deliver_pending(
                &mut shared_pending,
                &mut handlers,
                regs,
                arch_restorer,
                sender_pid,
                sender_uid,
            );
            let new_t_cnt = ti.signals.pending.bits().count_ones();
            (res, old_t_cnt.saturating_sub(new_t_cnt))
        };
        self.sub_thread_sig_hint(task.tid, removed_thread_sigs);

        // Write back ONLY bits consumed during delivery, preserving concurrently queued signals.
        let consumed = initial_shared.difference(shared_pending);
        if !consumed.is_empty() {
            let clear_ignored_info = matches!(outcome, SignalDeliveryOutcome::None);
            let removed_proc_sigs = {
                let mut p = proc_arc.lock();
                let old_p_cnt = p.shared_pending.bits().count_ones();
                p.shared_pending = p.shared_pending.difference(consumed);
                if clear_ignored_info
                    && p.pending_siginfo
                        .map_or(false, |info| consumed.contains(info.0))
                {
                    p.pending_siginfo = None;
                }
                let new_p_cnt = p.shared_pending.bits().count_ones();
                old_p_cnt.saturating_sub(new_p_cnt)
            };
            self.sub_proc_sig_hint(task.tgid, removed_proc_sigs);
        }

        // Copy serialized `RtSigFrame` to user stack with ZERO locks held (IRQs enabled).
        if let Some((frame_sp, user_frame)) = pending_frame_copy {
            let bytes = user_frame.to_bytes();
            if copy_frame_to_user(VirtAddr::new(frame_sp as u64), &bytes).is_err() {
                // Faulty user signal stack -> roll back frame and force SIGSEGV (Linux `force_sigsegv`).
                let _ = task.inner.lock().signals.rt_sigreturn(regs);
                outcome = SignalDeliveryOutcome::Terminate {
                    sig: sig::SIGSEGV,
                    core_dumped: true,
                };
            }
        }

        match outcome {
            SignalDeliveryOutcome::Terminate { sig, core_dumped } => {
                self.do_exit_group(task_id, WaitStatus::Signaled { sig, core_dumped });
            }
            SignalDeliveryOutcome::Stop(sig_num) => {
                self.stop_process(task.tgid, sig_num);
            }
            SignalDeliveryOutcome::None
            | SignalDeliveryOutcome::Continue
            | SignalDeliveryOutcome::InvokeHandler(_) => {}
        }

        outcome
    }

    /// Execute `rt_sigreturn` for `task_id`, restoring interrupted registers and signal mask.
    pub fn rt_sigreturn_for(&self, task_id: TaskId, regs: &mut TrapRegs) -> SysResult<u32> {
        let task = self.procs.get_task(task_id).ok_or(Errno::ESRCH)?;
        let res = task.inner.lock().signals.rt_sigreturn(regs);
        res
    }

    // ========================================================================
    // Futex Operations (`WAIT`, `WAKE`, `WAIT_BITSET`, `WAKE_BITSET`, `REQUEUE`, `CMP_REQUEUE`, `PRIVATE`)
    // ========================================================================

    fn futex_key_for_task(&self, task: &Task, uaddr: VirtAddr, private: bool) -> SysResult<FutexKey> {
        let aspace = task.address_space();
        let mm_id = match aspace.as_ref() {
            Some(a) => {
                let root = a.page_table_root().as_u64();
                if root != 0 {
                    root
                } else {
                    (Arc::as_ptr(a) as *const () as usize) as u64
                }
            }
            None => task.tgid as u64,
        };
        FutexKey::from_uaddr(uaddr, private, mm_id, aspace.as_ref())
    }

    /// Extended `futex_wait` / `futex_wait_bitset` for `task_id`.
    pub fn futex_wait_for(
        &self,
        task_id: TaskId,
        cpu_id: usize,
        uaddr: VirtAddr,
        expected: u32,
        timeout_ns: Option<u64>,
        bitset: u32,
        private: bool,
        abstime_clock: Option<ClockId>,
    ) -> SysResult<()> {
        if bitset == 0 {
            return Err(Errno::EINVAL);
        }
        let task = self
            .get_task_fast(task_id, cpu_id)
            .ok_or(Errno::ESRCH)?;
        let key = self.futex_key_for_task(&task, uaddr, private)?;

        // Fast pre-check outside bucket lock before claiming the task's cached handle.
        if self.read_user_u32(uaddr)? != expected {
            return Err(Errno::EAGAIN);
        }

        let deadline_ns = match timeout_ns {
            Some(t) => match abstime_clock {
                Some(ClockId::Realtime) => {
                    let ts = Timespec::from_nanos(t);
                    Some(
                        self.timers
                            .compute_sleep_deadline(ClockId::Realtime, TIMER_ABSTIME, ts)?,
                    )
                }
                Some(_) => Some(t),
                None => Some(self.timers.now_monotonic_ns().saturating_add(t)),
            },
            None => None,
        };

        let cached = task.take_cached_futex_handle();
        let handle = match self.futexes.prepare_wait_direct(
            key,
            Arc::clone(&task),
            expected,
            bitset,
            cached,
            || self.read_user_u32(uaddr),
        ) {
            Ok(h) => h,
            Err((e, maybe_h)) => {
                if let Some(h) = maybe_h {
                    task.stash_cached_futex_handle(h);
                }
                return Err(e);
            }
        };

        let timer_id = deadline_ns.map(|dl| self.timers.arm_task_at(task_id, dl));

        let result = loop {
            let wake_seq = task.wake_epoch.load(Ordering::Acquire);
            if handle.is_woken() {
                break Ok(());
            }
            if let Some(dl) = deadline_ns {
                if self.timers.now_monotonic_ns() >= dl {
                    break Err(Errno::ETIMEDOUT);
                }
            }
            if self.has_deliverable_signal_for_task(&task) {
                break Err(Errno::EINTR);
            }
            let cur_cpu = self.live_cpu_for_park(cpu_id);
            match self.park_task_on_cpu_for_task(cur_cpu, &task, wake_seq) {
                Ok(()) => continue,
                Err(Errno::EINTR) => {
                    if handle.is_woken() {
                        break Ok(());
                    }
                    break Err(Errno::EINTR);
                }
                Err(e) => break Err(e),
            }
        };

        if let Some(tid) = timer_id {
            self.timers.cancel(tid);
        }

        // Skip bucket lock completely if the waker already popped our entry (common case).
        let was_still_queued = if handle.was_popped_by_waker() {
            false
        } else {
            self.futexes.cancel_waiter(&handle)
        };
        let out = if !was_still_queued && handle.is_woken() {
            Ok(())
        } else {
            result
        };
        task.stash_cached_futex_handle(handle);
        out
    }

    /// Extended `futex_wake` / `futex_wake_bitset` for `task_id`.
    pub fn futex_wake_for(
        &self,
        task_id: TaskId,
        uaddr: VirtAddr,
        count: u32,
        private: bool,
    ) -> SysResult<usize> {
        self.futex_wake_bitset_for(task_id, uaddr, count, FUTEX_BITSET_MATCH_ANY, private)
    }

    /// True if `self` is the globally registered `KernelServices::sched()` instance.
    /// Used to avoid double-waking tasks when `WaitQueue::wake_one()` already notified `self`.
    #[inline]
    fn is_global_scheduler(&self) -> bool {
        crate::scheduler().map_or(false, |g| core::ptr::eq(g, self))
            && KernelServices::sched().is_some()
    }

    pub fn futex_wake_bitset_for(
        &self,
        task_id: TaskId,
        uaddr: VirtAddr,
        count: u32,
        bitset: u32,
        private: bool,
    ) -> SysResult<usize> {
        let waker = self
            .get_task_fast(task_id, self.active_cpu())
            .ok_or(Errno::ESRCH)?;
        let key = self.futex_key_for_task(&waker, uaddr, private)?;
        let waker_tgid = waker.tgid;
        let is_global = self.is_global_scheduler();
        let allow_sync = count == 1;
        self.futexes
            .wake_fast_with_task(key, count, bitset, |tid, task_opt, woken_by_wq| {
                if woken_by_wq && is_global {
                    return;
                }
                if let Some(t) = task_opt {
                    let sync_local = allow_sync && t.tgid == waker_tgid;
                    self.wake_task_arc(&t, sync_local);
                } else {
                    self.wake_task_internal(tid);
                }
            })
    }

    /// Extended `FUTEX_REQUEUE` (`cmp_val = None`) and `FUTEX_CMP_REQUEUE` (`cmp_val = Some(v)`).
    pub fn futex_requeue_for(
        &self,
        task_id: TaskId,
        uaddr: VirtAddr,
        wake_count: u32,
        requeue_count: u32,
        uaddr2: VirtAddr,
        cmp_val: Option<u32>,
        private: bool,
    ) -> SysResult<usize> {
        let task = self
            .get_task_fast(task_id, self.active_cpu())
            .ok_or(Errno::ESRCH)?;
        let key1 = self.futex_key_for_task(&task, uaddr, private)?;
        let key2 = self.futex_key_for_task(&task, uaddr2, private)?;
        let is_global = self.is_global_scheduler();
        let (woken, requeued) = self.futexes.requeue_with_callback(
            key1,
            key2,
            wake_count,
            requeue_count,
            cmp_val,
            || self.read_user_u32(uaddr),
            |tid, task_opt, woken_by_wq| {
                if woken_by_wq && is_global {
                    return;
                }
                if let Some(t) = task_opt {
                    self.wake_task_arc(&t, false);
                } else {
                    self.wake_task_internal(tid);
                }
            },
        )?;
        if cmp_val.is_some() {
            Ok(woken + requeued)
        } else {
            Ok(woken)
        }
    }

    /// Extended `FUTEX_WAKE_OP`: atomically execute `op` on `*uaddr2`, always wake up to
    /// `wake_count` waiters on `uaddr`, and if `cmp(oldval, cmparg)` holds also wake up to
    /// `wake_count2` waiters on `uaddr2`.
    #[allow(clippy::too_many_arguments)]
    pub fn futex_wake_op_for(
        &self,
        task_id: TaskId,
        uaddr: VirtAddr,
        wake_count: u32,
        uaddr2: VirtAddr,
        wake_count2: u32,
        op: u32,
        private: bool,
    ) -> SysResult<usize> {
        let task = self
            .get_task_fast(task_id, self.active_cpu())
            .ok_or(Errno::ESRCH)?;
        let key1 = self.futex_key_for_task(&task, uaddr, private)?;
        let key2 = self.futex_key_for_task(&task, uaddr2, private)?;
        let is_global = self.is_global_scheduler();
        self.futexes.wake_op_with_callback(
            key1,
            wake_count,
            key2,
            wake_count2,
            op,
            || self.read_user_u32(uaddr2),
            |val| self.write_user_u32(uaddr2, val),
            |tid, task_opt, woken_by_wq| {
                if woken_by_wq && is_global {
                    return;
                }
                if let Some(t) = task_opt {
                    self.wake_task_arc(&t, false);
                } else {
                    self.wake_task_internal(tid);
                }
            },
        )
    }

    /// Unified Linux `futex(uaddr, futex_op, val, timeout_or_val2, uaddr2, val3)` dispatcher.
    #[allow(clippy::too_many_arguments)]
    pub fn futex_op(
        &self,
        task_id: TaskId,
        cpu_id: usize,
        uaddr: VirtAddr,
        futex_op: u32,
        val: u32,
        timeout_or_val2: Option<u64>,
        uaddr2: VirtAddr,
        val3: u32,
    ) -> SysResult<usize> {
        let private = (futex_op & FUTEX_PRIVATE_FLAG) != 0;
        let use_realtime = (futex_op & FUTEX_CLOCK_REALTIME) != 0;
        let cmd = futex_op & FUTEX_CMD_MASK;

        match cmd {
            FUTEX_WAIT => {
                if use_realtime {
                    return Err(Errno::ENOSYS);
                }
                self.futex_wait_for(
                    task_id,
                    cpu_id,
                    uaddr,
                    val,
                    timeout_or_val2,
                    FUTEX_BITSET_MATCH_ANY,
                    private,
                    None,
                )?;
                Ok(0)
            }
            FUTEX_WAIT_BITSET => {
                let clock = if use_realtime {
                    ClockId::Realtime
                } else {
                    ClockId::Monotonic
                };
                self.futex_wait_for(
                    task_id,
                    cpu_id,
                    uaddr,
                    val,
                    timeout_or_val2,
                    val3,
                    private,
                    Some(clock),
                )?;
                Ok(0)
            }
            FUTEX_WAKE => self.futex_wake_for(task_id, uaddr, val, private),
            FUTEX_WAKE_BITSET => self.futex_wake_bitset_for(task_id, uaddr, val, val3, private),
            FUTEX_REQUEUE => {
                let requeue_count = timeout_or_val2.unwrap_or(0) as u32;
                self.futex_requeue_for(task_id, uaddr, val, requeue_count, uaddr2, None, private)
            }
            FUTEX_CMP_REQUEUE => {
                let requeue_count = timeout_or_val2.unwrap_or(0) as u32;
                self.futex_requeue_for(
                    task_id,
                    uaddr,
                    val,
                    requeue_count,
                    uaddr2,
                    Some(val3),
                    private,
                )
            }
            FUTEX_WAKE_OP => {
                let wake_count2 = timeout_or_val2.unwrap_or(0) as u32;
                self.futex_wake_op_for(task_id, uaddr, val, uaddr2, wake_count2, val3, private)
            }
            _ => Err(Errno::ENOSYS),
        }
    }
    #[cfg(test)]
    pub(crate) fn sig_hint_counts(&self, pid: Pid, tid: Tid) -> (u32, u32) {
        (
            self.sig_hint_pid[(pid as usize) & (SIG_HINT_SLOTS - 1)].load(Ordering::Acquire),
            self.sig_hint_tid[(tid as usize) & (SIG_HINT_SLOTS - 1)].load(Ordering::Acquire),
        )
    }
}

// ============================================================================
// SchedOps Trait Implementation
// ============================================================================

impl SchedOps for Scheduler {
    fn current_task_id(&self) -> TaskId {
        let tid = self.current_task_on_cpu(self.active_cpu());
        if tid != TaskId::INVALID {
            tid
        } else {
            TaskId::new(1)
        }
    }

    fn current_pid(&self) -> Pid {
        let pid = self.runqueues.cpu(self.active_cpu()).current_pid();
        if pid > 0 {
            pid
        } else {
            1
        }
    }

    fn current_tid(&self) -> Tid {
        let tid = self.runqueues.cpu(self.active_cpu()).current_tid();
        if tid > 0 {
            tid
        } else {
            1
        }
    }

    fn current_ppid(&self) -> Pid {
        let pid = self.current_pid();
        self.procs
            .get_process(pid)
            .map_or(0, |p| p.lock().ppid)
    }

    fn current_pgid(&self) -> Pid {
        let pid = self.current_pid();
        self.procs
            .get_process(pid)
            .map_or(pid, |p| p.lock().pgid)
    }

    fn current_sid(&self) -> Pid {
        let pid = self.current_pid();
        self.procs
            .get_process(pid)
            .map_or(pid, |p| p.lock().sid)
    }

    fn current_uid(&self) -> u32 {
        let pid = self.current_pid();
        self.procs
            .get_process(pid)
            .map_or(0, |p| p.lock().uid)
    }

    fn current_gid(&self) -> u32 {
        let pid = self.current_pid();
        self.procs
            .get_process(pid)
            .map_or(0, |p| p.lock().gid)
    }

    fn current_address_space(&self) -> Option<Arc<dyn AddressSpaceOps>> {
        self.current_task_arc().and_then(|t| t.address_space())
    }

    fn yield_now(&self) {
        self.schedule_cpu_ex(self.active_cpu(), true);
    }

    fn sleep_ns(&self, ns: u64) -> SysResult<()> {
        let tid = self.current_task_id();
        let cpu = self.active_cpu();
        let req = Timespec::from_nanos(ns);
        self.clock_nanosleep_for(tid, cpu, ClockId::Monotonic, 0, req)
            .map_err(|(e, _)| e)
    }

    fn park_task(&self, token: WaitToken) -> SysResult<()> {
        self.park_task_on_cpu(self.active_cpu(), token)
    }

    fn park_task_timeout(&self, token: WaitToken, timeout_ns: u64) -> SysResult<()> {
        self.park_task_timeout_on_cpu(self.active_cpu(), token, timeout_ns)
    }

    fn wake_task(&self, task_id: TaskId) -> bool {
        self.wake_task_internal(task_id)
    }

    fn wake_task_sync(&self, task_id: TaskId) -> bool {
        let Some(task) = self.procs.get_task(task_id) else {
            return false;
        };
        self.wake_task_arc(&task, true)
    }

    fn exit_current(&self, code: i32) -> ! {
        let tid = self.current_task_id();
        self.do_exit_task(tid, WaitStatus::Exited(code));
        loop {
            let cur_cpu = self.active_cpu();
            self.schedule_cpu_ex(cur_cpu, false);
            if let Some(hal) = KernelServices::hal() {
                hal.irq_enable();
                hal.halt();
            } else {
                core::hint::spin_loop();
            }
        }
    }

    fn exit_group(&self, code: i32) -> ! {
        let tid = self.current_task_id();
        self.do_exit_group(tid, WaitStatus::Exited(code));
        loop {
            let cur_cpu = self.active_cpu();
            self.schedule_cpu_ex(cur_cpu, false);
            if let Some(hal) = KernelServices::hal() {
                hal.irq_enable();
                hal.halt();
            } else {
                core::hint::spin_loop();
            }
        }
    }

    fn clone_task(&self, args: &CloneArgs, parent_regs: &TrapRegs) -> SysResult<Tid> {
        self.clone_task_for(self.current_task_id(), args, parent_regs)
    }

    fn waitpid(&self, pid: Pid, options: u32) -> SysResult<(Pid, WaitStatus)> {
        self.wait4_for(self.current_task_id(), self.active_cpu(), pid, options)
    }

    fn send_signal(&self, pid: Pid, sig: u32) -> SysResult<()> {
        self.kill_from(self.current_pid(), pid, sig)
    }

    fn send_signal_tid(&self, tid: Tid, sig: u32) -> SysResult<()> {
        self.tkill(tid, sig)
    }

    fn set_sigaction(&self, sig: u32, act: Option<SigAction>) -> SysResult<SigAction> {
        self.set_sigaction_for(self.current_task_id(), sig, act)
    }

    fn sigprocmask(&self, how: i32, set: Option<SignalSet>) -> SysResult<SignalSet> {
        self.sigprocmask_for(self.current_task_id(), how, set)
    }

    fn pending_signals(&self) -> SignalSet {
        self.pending_signals_for(self.current_task_id())
    }

    fn futex_wait(&self, uaddr: VirtAddr, expected: u32, timeout_ns: Option<u64>) -> SysResult<()> {
        self.futex_wait_for(
            self.current_task_id(),
            self.active_cpu(),
            uaddr,
            expected,
            timeout_ns,
            FUTEX_BITSET_MATCH_ANY,
            false,
            None,
        )
    }

    fn futex_wake(&self, uaddr: VirtAddr, count: u32) -> SysResult<usize> {
        self.futex_wake_for(self.current_task_id(), uaddr, count, false)
    }

    fn futex_requeue(
        &self,
        uaddr: VirtAddr,
        wake_count: u32,
        requeue_count: u32,
        uaddr2: VirtAddr,
    ) -> SysResult<usize> {
        self.futex_requeue_for(
            self.current_task_id(),
            uaddr,
            wake_count,
            requeue_count,
            uaddr2,
            None,
            false,
        )
    }

    fn set_tid_address(&self, tidptr: VirtAddr) -> Tid {
        let tid = self.current_task_id();
        if let Some(task) = self.procs.get_task(tid) {
            task.inner.lock().clear_child_tid = tidptr;
            task.tid
        } else {
            1
        }
    }

    fn set_pgid(&self, pid: Pid, pgid: Pid) -> SysResult<()> {
        self.set_pgid_for(self.current_pid(), pid, pgid)
    }

    fn setsid(&self) -> SysResult<Pid> {
        self.setsid_for(self.current_pid())
    }

    fn on_timer_tick(&self, cpu_id: usize) {
        let delta = self.tick_ns.load(Ordering::Acquire);
        self.on_timer_tick_with_delta(cpu_id, delta);
    }

    fn task_count(&self) -> usize {
        self.procs.task_count()
    }

    fn current_wake_seq(&self) -> u64 {
        self.task_wake_seq(self.current_task_id())
    }

    fn set_current_address_space(&self, aspace: Arc<dyn AddressSpaceOps>) -> SysResult<()> {
        let task = self.current_task_arc().ok_or(Errno::ESRCH)?;
        let old = {
            let mut res = task.resources.lock();
            core::mem::replace(&mut res.addr_space, Some(Arc::clone(&aspace)))
        };
        aspace.activate();
        drop(old);
        Ok(())
    }

    fn current_cwd(&self) -> String {
        let pid = self.current_pid();
        self.procs
            .get_process(pid)
            .map_or_else(|| String::from("/"), |p| p.lock().cwd.clone())
    }

    fn set_current_cwd(&self, path: &str) -> SysResult<()> {
        if path.is_empty() {
            return Err(Errno::ENOENT);
        }
        let pid = self.current_pid();
        let proc_arc = self.procs.get_process(pid).ok_or(Errno::ESRCH)?;
        proc_arc.lock().cwd = String::from(path);
        Ok(())
    }

    fn current_umask(&self) -> u32 {
        let pid = self.current_pid();
        self.procs
            .get_process(pid)
            .map_or(0o022, |p| p.lock().umask)
    }

    fn set_current_umask(&self, mask: u32) -> u32 {
        let pid = self.current_pid();
        let Some(proc_arc) = self.procs.get_process(pid) else {
            return 0o022;
        };
        let mut p = proc_arc.lock();
        let old = p.umask;
        p.umask = mask & 0o777;
        old
    }

    fn set_affinity(&self, pid: Pid, mask: u64) -> SysResult<()> {
        let tid = if pid == 0 {
            self.current_task_id()
        } else {
            self.procs
                .get_task_by_tid(pid)
                .ok_or(Errno::ESRCH)?
                .id
        };
        self.set_task_affinity(tid, CpuMask::from_bits(mask))
    }

    fn get_affinity(&self, pid: Pid) -> SysResult<u64> {
        let tid = if pid == 0 {
            self.current_task_id()
        } else {
            self.procs
                .get_task_by_tid(pid)
                .ok_or(Errno::ESRCH)?
                .id
        };
        self.get_task_affinity(tid).map(CpuMask::bits)
    }

    fn set_scheduler(&self, pid: Pid, policy: SchedPolicy, prio: i32) -> SysResult<()> {
        if !(0..=99).contains(&prio) {
            return Err(Errno::EINVAL);
        }
        let tid = if pid == 0 {
            self.current_task_id()
        } else {
            self.procs
                .get_task_by_tid(pid)
                .ok_or(Errno::ESRCH)?
                .id
        };
        self.set_task_scheduler(tid, policy, prio as u8)
    }

    fn get_scheduler(&self, pid: Pid) -> SysResult<(SchedPolicy, i32)> {
        let tid = if pid == 0 {
            self.current_task_id()
        } else {
            self.procs
                .get_task_by_tid(pid)
                .ok_or(Errno::ESRCH)?
                .id
        };
        self.get_task_scheduler(tid)
            .map(|(pol, p)| (pol, p as i32))
    }

    fn current_fd_get(&self, fd: i32) -> Option<Arc<dyn FileOps>> {
        if let Some(res) = KernelServices::fd_get(fd) {
            return res;
        }
        let task = self.current_task_arc()?;
        let files = task.files();
        let entry = files.lock().get(fd).map(|e| Arc::clone(&e.file));
        entry
    }

    fn current_fd_insert(&self, file: Arc<dyn FileOps>, cloexec: bool) -> SysResult<i32> {
        if let Some(res) = KernelServices::fd_insert(Arc::clone(&file), cloexec) {
            return res;
        }
        let task = self.current_task_arc().ok_or(Errno::ESRCH)?;
        let files = task.files();
        let fd = files.lock().alloc_fd(file, cloexec);
        Ok(fd)
    }

    fn current_fd_close(&self, fd: i32) -> SysResult<()> {
        if let Some(res) = KernelServices::fd_close(fd) {
            return res;
        }
        let task = self.current_task_arc().ok_or(Errno::ESRCH)?;
        let files = task.files();
        let removed = files.lock().remove(fd);
        removed.map(|_| ()).ok_or(Errno::EBADF)
    }

    fn set_current_tls(&self, tls: usize) {
        if let Some(task) = self.current_task_arc() {
            let mut inner = task.inner.lock();
            inner.tls = tls;
            inner.trap_regs.tls = tls;
        }
    }

    fn set_current_gs_base(&self, gs: usize) {
        if let Some(task) = self.current_task_arc() {
            task.inner.lock().gs_base = gs;
        }
    }

    fn on_execve(&self, name: &str) {
        let tid = self.current_task_id();
        let cur_aspace = self.current_address_space();
        let _ = self.execve_reset(
            tid,
            ExecveParams {
                name,
                new_addr_space: cur_aspace,
                entry_ip: 0,
                stack_sp: 0,
            },
        );
    }

    fn dequeue_pending_signal(&self, mask: SignalSet) -> SysResult<Option<u32>> {
        self.dequeue_pending_signal_for(self.current_task_id(), mask)
    }

    fn take_pending_child_tid(&self) -> Option<usize> {
        self.take_pending_child_tid_for(self.current_task_id())
            .map(|va| va.as_usize())
    }

    fn futex_wait_ex(
        &self,
        uaddr: usize,
        expected: u32,
        timeout_ns: Option<u64>,
        bitset: u32,
        private: bool,
        realtime_clock: bool,
    ) -> SysResult<()> {
        if bitset == 0 {
            return Err(Errno::EINVAL);
        }
        let abstime_clock = if realtime_clock {
            Some(ClockId::Realtime)
        } else {
            None
        };
        self.futex_wait_for(
            self.current_task_id(),
            self.active_cpu(),
            VirtAddr::new(uaddr as u64),
            expected,
            timeout_ns,
            bitset,
            private,
            abstime_clock,
        )
    }

    fn futex_wake_ex(
        &self,
        uaddr: usize,
        count: usize,
        bitset: u32,
        private: bool,
    ) -> SysResult<usize> {
        if bitset == 0 {
            return Err(Errno::EINVAL);
        }
        self.futex_wake_bitset_for(
            self.current_task_id(),
            VirtAddr::new(uaddr as u64),
            count.min(u32::MAX as usize) as u32,
            bitset,
            private,
        )
    }

    fn futex_requeue_ex(
        &self,
        uaddr: usize,
        max_wake: usize,
        max_requeue: usize,
        uaddr2: usize,
        cmp_val: Option<u32>,
        private: bool,
    ) -> SysResult<usize> {
        self.futex_requeue_for(
            self.current_task_id(),
            VirtAddr::new(uaddr as u64),
            max_wake.min(u32::MAX as usize) as u32,
            max_requeue.min(u32::MAX as usize) as u32,
            VirtAddr::new(uaddr2 as u64),
            cmp_val,
            private,
        )
    }

    fn futex_wake_op(
        &self,
        uaddr: usize,
        max_wake: usize,
        uaddr2: usize,
        max_wake2: usize,
        op: u32,
        private: bool,
    ) -> SysResult<usize> {
        self.futex_wake_op_for(
            self.current_task_id(),
            VirtAddr::new(uaddr as u64),
            max_wake.min(u32::MAX as usize) as u32,
            VirtAddr::new(uaddr2 as u64),
            max_wake2.min(u32::MAX as usize) as u32,
            op,
            private,
        )
    }

    fn send_signal_tid_info(
        &self,
        tid: Tid,
        sig: u32,
        code: i32,
        addr: u64,
    ) -> SysResult<()> {
        let sender_pid = if code <= 0 { self.current_pid() } else { 0 };
        let sender_uid = if code <= 0 { self.current_uid() } else { 0 };
        self.send_signal_tid_info_for(tid, sig, code, addr, sender_pid, sender_uid)
    }

    fn take_fault_siginfo(&self) -> Option<(u32, i32, u64, Pid, u32)> {
        self.take_fault_siginfo_for(self.current_task_id())
    }
}
