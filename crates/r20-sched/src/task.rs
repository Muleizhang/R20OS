//! Kernel/user task representation and strict CPU/runqueue ownership state machine
//! (`Unowned` <-> `OnRq(cpu)` -> `Dispatching(cpu)` -> `OnCpu(cpu)` -> `Unowned`/`OnRq`).

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::TrapRegs;
use r20_core::mm_iface::AddressSpaceOps;
use r20_core::sched_iface::{Pid, SchedPolicy, TaskId, TaskState, Tid};
use r20_core::sync::{IrqSpinLock, LockRank};
use r20_core::vfs_iface::FileOps;

use crate::eevdf::{
    calc_vslice, weight_for_nice, CpuMask, EevdfEntry, IdleEntry, RqEntry, RtEntry,
    RunningTaskMeta, BATCH_SLICE_NS, DEFAULT_SLICE_NS, MAX_RT_PRIO, MIN_RT_PRIO, NICE_0_WEIGHT,
    NICE_MAX, NICE_MIN, RR_QUANTUM_NS,
};
use crate::futex::FutexWaiterHandle;
use crate::signal::{SigHandlers, ThreadSignalState};

/// Linux `TASK_COMM_LEN` maximum task name length.
pub const TASK_COMM_LEN: usize = 16;

// ============================================================================
// Strict Task State vs. Physical CPU/Runqueue Ownership State Machine
// ============================================================================

/// Physical ownership of a [`Task`] across SMP CPUs and per-CPU runqueues.
///
/// Strictly separated from logical [`TaskState`] (`Ready`/`Running`/`Blocked`/`Stopped`/`Zombie`):
/// - `Unowned`: Not present on any runqueue and not executing on any CPU.
/// - `OnRq(cpu)`: Queued inside `cpu`'s runqueue (`RT`, `EEVDF`, or `Idle`).
/// - `Dispatching(cpu)`: Popped/stolen from a runqueue and in flight to execute on `cpu`.
/// - `OnCpu(cpu)`: Actively executing on `cpu`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CpuOwnership {
    Unowned,
    OnRq(usize),
    Dispatching(usize),
    OnCpu(usize),
}

const OWN_UNOWNED: u64 = 0;
const OWN_ON_RQ: u64 = 1;
const OWN_DISPATCHING: u64 = 2;
const OWN_ON_CPU: u64 = 3;

impl CpuOwnership {
    #[inline]
    const fn encode(self) -> u64 {
        match self {
            Self::Unowned => OWN_UNOWNED,
            Self::OnRq(cpu) => OWN_ON_RQ | ((cpu as u64) << 8),
            Self::Dispatching(cpu) => OWN_DISPATCHING | ((cpu as u64) << 8),
            Self::OnCpu(cpu) => OWN_ON_CPU | ((cpu as u64) << 8),
        }
    }

    #[inline]
    const fn decode(raw: u64) -> Self {
        let tag = raw & 0xFF;
        let cpu = (raw >> 8) as usize;
        match tag {
            OWN_ON_RQ => Self::OnRq(cpu),
            OWN_DISPATCHING => Self::Dispatching(cpu),
            OWN_ON_CPU => Self::OnCpu(cpu),
            _ => Self::Unowned,
        }
    }
}

/// Lock-free atomic wrapper enforcing valid [`CpuOwnership`] state machine transitions via CAS.
pub struct AtomicCpuOwnership {
    raw: AtomicU64,
}

impl AtomicCpuOwnership {
    #[inline]
    pub const fn new(initial: CpuOwnership) -> Self {
        Self {
            raw: AtomicU64::new(initial.encode()),
        }
    }

    #[inline]
    pub fn load(&self) -> CpuOwnership {
        CpuOwnership::decode(self.raw.load(Ordering::Acquire))
    }

    #[inline]
    fn cas(&self, expected: CpuOwnership, next: CpuOwnership) -> Result<(), CpuOwnership> {
        self.raw
            .compare_exchange(
                expected.encode(),
                next.encode(),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| ())
            .map_err(CpuOwnership::decode)
    }

    /// Bootstrap transition for the initial CPU task: `Unowned -> OnCpu(cpu)`.
    #[inline]
    pub fn bootstrap_on_cpu(&self, cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::Unowned, CpuOwnership::OnCpu(cpu))
    }

    /// Enqueue transition: `Unowned -> OnRq(cpu)`.
    #[inline]
    pub fn enqueue(&self, cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::Unowned, CpuOwnership::OnRq(cpu))
    }

    /// Pick/steal transition: `OnRq(src_cpu) -> Dispatching(dst_cpu)`.
    #[inline]
    pub fn begin_dispatch(&self, src_cpu: usize, dst_cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::OnRq(src_cpu), CpuOwnership::Dispatching(dst_cpu))
    }

    /// Context-switch entry transition: `Dispatching(cpu) -> OnCpu(cpu)`.
    #[inline]
    pub fn enter_cpu(&self, cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::Dispatching(cpu), CpuOwnership::OnCpu(cpu))
    }

    /// Preempt/yield re-enqueue transition: `OnCpu(from_cpu) -> OnRq(to_cpu)`.
    #[inline]
    pub fn requeue_from_cpu(&self, from_cpu: usize, to_cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::OnCpu(from_cpu), CpuOwnership::OnRq(to_cpu))
    }

    /// Block/stop/exit switch-off transition: `OnCpu(cpu) -> Unowned`.
    #[inline]
    pub fn leave_cpu(&self, cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::OnCpu(cpu), CpuOwnership::Unowned)
    }

    /// Forced dequeue transition (e.g., migration/stop/kill while queued): `OnRq(cpu) -> Unowned`.
    #[inline]
    pub fn dequeue_from_rq(&self, cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::OnRq(cpu), CpuOwnership::Unowned)
    }

    /// Abort dispatch transition: `Dispatching(cpu) -> Unowned`.
    #[inline]
    pub fn abort_dispatch(&self, cpu: usize) -> Result<(), CpuOwnership> {
        self.cas(CpuOwnership::Dispatching(cpu), CpuOwnership::Unowned)
    }
}

#[inline]
const fn encode_task_state(state: TaskState) -> u8 {
    match state {
        TaskState::Ready => 0,
        TaskState::Running => 1,
        TaskState::Blocked => 2,
        TaskState::Stopped => 3,
        TaskState::Zombie => 4,
    }
}

#[inline]
const fn decode_task_state(raw: u8) -> TaskState {
    match raw {
        0 => TaskState::Ready,
        1 => TaskState::Running,
        2 => TaskState::Blocked,
        3 => TaskState::Stopped,
        _ => TaskState::Zombie,
    }
}

// ============================================================================
// File Descriptor Table (supports CLONE_FILES & O_CLOEXEC reset on execve)
// ============================================================================

/// Single open file descriptor entry in a process/shared [`FdTable`].
#[derive(Clone)]
pub struct FdEntry {
    pub file: Arc<dyn FileOps>,
    pub cloexec: bool,
}

/// Minimal per-process file descriptor table shared across `CLONE_FILES` threads.
#[derive(Clone, Default)]
pub struct FdTable {
    entries: BTreeMap<i32, FdEntry>,
}

impl FdTable {
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, fd: i32, file: Arc<dyn FileOps>, cloexec: bool) {
        self.entries.insert(fd, FdEntry { file, cloexec });
    }

    pub fn alloc_fd(&mut self, file: Arc<dyn FileOps>, cloexec: bool) -> i32 {
        let mut fd = 0i32;
        while self.entries.contains_key(&fd) {
            fd += 1;
        }
        self.entries.insert(fd, FdEntry { file, cloexec });
        fd
    }

    pub fn get(&self, fd: i32) -> Option<&FdEntry> {
        self.entries.get(&fd)
    }

    pub fn remove(&mut self, fd: i32) -> Option<FdEntry> {
        self.entries.remove(&fd)
    }

    pub fn set_cloexec(&mut self, fd: i32, cloexec: bool) -> SysResult<()> {
        let entry = self.entries.get_mut(&fd).ok_or(Errno::EBADF)?;
        entry.cloexec = cloexec;
        Ok(())
    }

    /// Close all file descriptors marked `FD_CLOEXEC` (invoked during `execve`).
    pub fn close_cloexec(&mut self) -> usize {
        let to_close: alloc::vec::Vec<i32> = self
            .entries
            .iter()
            .filter_map(|(&fd, e)| if e.cloexec { Some(fd) } else { None })
            .collect();
        let n = to_close.len();
        for fd in to_close {
            self.entries.remove(&fd);
        }
        n
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ============================================================================
// Scheduling Entity & Task Control Block
// ============================================================================

/// Per-task scheduling parameters and virtual time accounting.
#[derive(Copy, Clone, Debug)]
pub struct SchedEntity {
    pub policy: SchedPolicy,
    pub rt_priority: u8,
    pub nice: i8,
    pub weight: u64,
    pub vruntime: i64,
    pub vdeadline: i64,
    pub vlag: i64,
    pub slice_ns: u64,
    pub rr_remaining_ns: u64,
    pub exec_ns: u64,
    pub affinity: CpuMask,
    pub last_cpu: usize,
}

impl SchedEntity {
    pub const fn new_normal(affinity: CpuMask, cpu: usize) -> Self {
        let vslice = calc_vslice(DEFAULT_SLICE_NS, NICE_0_WEIGHT);
        Self {
            policy: SchedPolicy::Normal,
            rt_priority: 0,
            nice: 0,
            weight: NICE_0_WEIGHT,
            vruntime: 0,
            vdeadline: vslice,
            vlag: 0,
            slice_ns: DEFAULT_SLICE_NS,
            rr_remaining_ns: RR_QUANTUM_NS,
            exec_ns: 0,
            affinity,
            last_cpu: cpu,
        }
    }

    pub fn set_nice(&mut self, nice: i8) {
        let clamped = nice.clamp(NICE_MIN, NICE_MAX);
        self.nice = clamped;
        self.weight = weight_for_nice(clamped);
        let vslice = calc_vslice(self.slice_ns, self.weight);
        self.vdeadline = self.vruntime.saturating_add(vslice);
    }

    pub fn set_policy(&mut self, policy: SchedPolicy, rt_priority: u8) -> SysResult<()> {
        match policy {
            SchedPolicy::Fifo | SchedPolicy::Rr => {
                if rt_priority < MIN_RT_PRIO || rt_priority > MAX_RT_PRIO {
                    return Err(Errno::EINVAL);
                }
                self.policy = policy;
                self.rt_priority = rt_priority;
                self.rr_remaining_ns = RR_QUANTUM_NS;
            }
            SchedPolicy::Normal | SchedPolicy::Batch | SchedPolicy::Idle => {
                if rt_priority != 0 {
                    return Err(Errno::EINVAL);
                }
                self.policy = policy;
                self.rt_priority = 0;
                self.slice_ns = if policy == SchedPolicy::Batch {
                    BATCH_SLICE_NS
                } else {
                    DEFAULT_SLICE_NS
                };
                let vslice = calc_vslice(self.slice_ns, self.weight);
                self.vdeadline = self.vruntime.saturating_add(vslice);
            }
        }
        Ok(())
    }

    pub const fn to_rq_entry(&self, task_id: TaskId) -> RqEntry {
        match self.policy {
            SchedPolicy::Fifo | SchedPolicy::Rr => RqEntry::Rt(RtEntry {
                task_id,
                policy: self.policy,
                priority: self.rt_priority,
                rr_remaining_ns: self.rr_remaining_ns,
                affinity: self.affinity,
            }),
            SchedPolicy::Normal | SchedPolicy::Batch => RqEntry::Eevdf(EevdfEntry {
                task_id,
                vruntime: self.vruntime,
                vdeadline: self.vdeadline,
                vlag: self.vlag,
                weight: self.weight,
                slice_ns: self.slice_ns,
                affinity: self.affinity,
                policy: self.policy,
            }),
            SchedPolicy::Idle => RqEntry::Idle(IdleEntry {
                task_id,
                affinity: self.affinity,
            }),
        }
    }

    pub const fn to_running_meta(&self, task_id: TaskId) -> RunningTaskMeta {
        match self.to_rq_entry(task_id) {
            RqEntry::Rt(e) => RunningTaskMeta::Rt(e),
            RqEntry::Eevdf(e) => RunningTaskMeta::Eevdf(e),
            RqEntry::Idle(e) => RunningTaskMeta::Idle(e),
        }
    }

    pub fn sync_from_rq_entry(&mut self, entry: &RqEntry) {
        match *entry {
            RqEntry::Rt(rt) => {
                self.rr_remaining_ns = rt.rr_remaining_ns;
            }
            RqEntry::Eevdf(ev) => {
                self.vruntime = ev.vruntime;
                self.vdeadline = ev.vdeadline;
                self.vlag = ev.vlag;
            }
            RqEntry::Idle(_) => {}
        }
    }

    pub fn sync_from_running_meta(&mut self, meta: &RunningTaskMeta) {
        match *meta {
            RunningTaskMeta::Rt(rt) => {
                self.rr_remaining_ns = rt.rr_remaining_ns;
            }
            RunningTaskMeta::Eevdf(ev) => {
                self.vruntime = ev.vruntime;
                self.vdeadline = ev.vdeadline;
                self.vlag = ev.vlag;
            }
            RunningTaskMeta::Idle(_) => {}
        }
    }
}

/// Process-rank resources held by a task (potentially shared via `CLONE_VM`/`FILES`/`SIGHAND`).
/// Protected at [`LockRank::Process`] so it always precedes [`LockRank::Sched`].
pub struct TaskResources {
    pub addr_space: Option<Arc<dyn AddressSpaceOps>>,
    pub sighand: Arc<IrqSpinLock<SigHandlers>>,
    /// Lazily allocated fallback FD table (production syscalls use `r20-abi`'s `ProcessContext`
    /// via `KernelServices::fd_*`, so leaving this `None` saves an `Arc`+lock+clone per fork/clone).
    pub files: Option<Arc<IrqSpinLock<FdTable>>>,
}

/// Mutable scheduling, execution context, and per-thread signal state of a [`Task`].
/// Protected at [`LockRank::Sched`].
pub struct TaskInner {
    pub state: TaskState,
    pub sched: SchedEntity,
    pub trap_regs: TrapRegs,
    pub tls: usize,
    pub gs_base: usize,
    pub clear_child_tid: VirtAddr,
    pub set_child_tid: VirtAddr,
    /// Non-null when `CLONE_CHILD_SETTID` was requested without `CLONE_VM` (`fork()`):
    /// deferred until the child activates its own address space so the parent's TLS isn't clobbered.
    pub pending_set_child_tid: VirtAddr,
    pub robust_list_head: VirtAddr,
    pub kernel_stack_top: VirtAddr,
    pub signals: ThreadSignalState,
    /// Pending `SA_SIGINFO` metadata `(sig, si_code, si_addr, si_pid, si_uid)` populated by
    /// synchronous fault signals (`send_signal_tid_info`) or directed `tkill` and consumed by
    /// arch signal-frame construction (`take_fault_siginfo`).
    pub pending_siginfo: Option<(u32, i32, u64, Pid, u32)>,
    pub comm: [u8; TASK_COMM_LEN],
    pub comm_len: u8,
}

impl TaskInner {
    pub fn set_comm(&mut self, name: &str) {
        let bytes = name.as_bytes();
        let n = bytes.len().min(TASK_COMM_LEN);
        self.comm[..n].copy_from_slice(&bytes[..n]);
        if n < TASK_COMM_LEN {
            self.comm[n..].fill(0);
        }
        self.comm_len = n as u8;
    }

    pub fn comm_str(&self) -> &str {
        let n = (self.comm_len as usize).min(TASK_COMM_LEN);
        core::str::from_utf8(&self.comm[..n]).unwrap_or("")
    }
}

/// Kernel/user thread control block (`Task`).
pub struct Task {
    pub id: TaskId,
    pub tid: Tid,
    pub tgid: Pid,
    pub is_kernel: bool,
    /// Strict atomic CPU/runqueue ownership state machine.
    pub ownership: AtomicCpuOwnership,
    /// Lock-free mirror of `inner.state` for fast inspection.
    state_atomic: AtomicU8,
    /// Pending wakeup latch preventing lost wakeups when `wake_task` races ahead of `park_task`.
    pub pending_wakeup: AtomicBool,
    /// Monotonic wakeup epoch incremented on every wakeup of this task.
    pub wake_epoch: AtomicU64,
    /// Lock-free single-slot reusable `Arc<FutexWaiterHandle>` cache (0 = empty, raw `Arc::into_raw`).
    futex_handle_cache: AtomicUsize,
    /// Shared/swappable address space, signal handlers, and FD table (`LockRank::Process`).
    pub resources: IrqSpinLock<TaskResources>,
    /// Per-thread scheduling, trap registers, and signal mask/pending state (`LockRank::Sched`).
    pub inner: IrqSpinLock<TaskInner>,
}

impl Task {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: TaskId,
        tid: Tid,
        tgid: Pid,
        is_kernel: bool,
        name: &str,
        sched: SchedEntity,
        trap_regs: TrapRegs,
        addr_space: Option<Arc<dyn AddressSpaceOps>>,
        sighand: Arc<IrqSpinLock<SigHandlers>>,
        files: Option<Arc<IrqSpinLock<FdTable>>>,
        signals: ThreadSignalState,
    ) -> Self {
        let mut inner = TaskInner {
            state: TaskState::Ready,
            sched,
            trap_regs,
            tls: trap_regs.tls,
            gs_base: 0,
            clear_child_tid: VirtAddr::ZERO,
            set_child_tid: VirtAddr::ZERO,
            pending_set_child_tid: VirtAddr::ZERO,
            robust_list_head: VirtAddr::ZERO,
            kernel_stack_top: VirtAddr::ZERO,
            signals,
            pending_siginfo: None,
            comm: [0u8; TASK_COMM_LEN],
            comm_len: 0,
        };
        inner.set_comm(name);

        Self {
            id,
            tid,
            tgid,
            is_kernel,
            ownership: AtomicCpuOwnership::new(CpuOwnership::Unowned),
            state_atomic: AtomicU8::new(encode_task_state(TaskState::Ready)),
            pending_wakeup: AtomicBool::new(false),
            wake_epoch: AtomicU64::new(1),
            futex_handle_cache: AtomicUsize::new(0),
            resources: IrqSpinLock::with_rank(
                TaskResources {
                    addr_space,
                    sighand,
                    files,
                },
                LockRank::Process,
            ),
            inner: IrqSpinLock::with_rank(inner, LockRank::Sched),
        }
    }

    #[inline]
    pub fn state(&self) -> TaskState {
        decode_task_state(self.state_atomic.load(Ordering::Acquire))
    }

    #[inline]
    pub fn set_state_locked(&self, inner: &mut TaskInner, state: TaskState) {
        inner.state = state;
        self.state_atomic
            .store(encode_task_state(state), Ordering::Release);
    }

    #[inline]
    pub fn ownership(&self) -> CpuOwnership {
        self.ownership.load()
    }

    pub fn address_space(&self) -> Option<Arc<dyn AddressSpaceOps>> {
        self.resources.lock().addr_space.clone()
    }

    pub fn sighand(&self) -> Arc<IrqSpinLock<SigHandlers>> {
        Arc::clone(&self.resources.lock().sighand)
    }

    pub fn files(&self) -> Arc<IrqSpinLock<FdTable>> {
        let mut res = self.resources.lock();
        if let Some(ref f) = res.files {
            return Arc::clone(f);
        }
        let created = Arc::new(IrqSpinLock::with_rank(FdTable::new(), LockRank::Process));
        res.files = Some(Arc::clone(&created));
        created
    }

    pub fn trap_regs(&self) -> TrapRegs {
        self.inner.lock().trap_regs
    }

    pub fn set_trap_regs(&self, regs: TrapRegs) {
        let mut g = self.inner.lock();
        g.trap_regs = regs;
        g.tls = regs.tls;
    }

    /// Lock-free take of this task's cached reusable [`FutexWaiterHandle`], if present.
    #[inline]
    pub fn take_cached_futex_handle(&self) -> Option<Arc<FutexWaiterHandle>> {
        let raw = self.futex_handle_cache.swap(0, Ordering::AcqRel);
        if raw == 0 {
            None
        } else {
            // SAFETY: Only populated by `stash_cached_futex_handle` via `Arc::into_raw`.
            Some(unsafe { Arc::from_raw(raw as *const FutexWaiterHandle) })
        }
    }

    /// Lock-free stash of a uniquely-owned (`Arc::strong_count == 1`) [`FutexWaiterHandle`]
    /// for zero-allocation reuse on the next `futex_wait`.
    #[inline]
    pub fn stash_cached_futex_handle(&self, handle: Arc<FutexWaiterHandle>) {
        if Arc::strong_count(&handle) != 1 {
            return;
        }
        let raw = Arc::into_raw(handle) as usize;
        let old = self.futex_handle_cache.swap(raw, Ordering::AcqRel);
        if old != 0 {
            // SAFETY: Previous entry was stored via `Arc::into_raw`.
            drop(unsafe { Arc::from_raw(old as *const FutexWaiterHandle) });
        }
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        let raw = *self.futex_handle_cache.get_mut();
        if raw != 0 {
            // SAFETY: Stored by `stash_cached_futex_handle` via `Arc::into_raw`.
            drop(unsafe { Arc::from_raw(raw as *const FutexWaiterHandle) });
        }
    }
}
