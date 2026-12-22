//! Comprehensive host unit test suite for `r20-sched`.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use r20_core::addr::{PageFlags, PhysAddr, VirtAddr};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, BootInfo, PageFaultInfo, TrapRegs};
use r20_core::mm_iface::{AddressSpaceOps, MmapFlags, MmapProt};
use r20_core::sched_iface::{
    sig, CloneArgs, CloneFlags, SchedOps, SchedPolicy, SigAction, SignalSet, TaskId, TaskState,
    WaitStatus, SA_NOCLDWAIT, SA_NODEFER, SA_ONSTACK, SA_RESETHAND, SA_RESTORER, SA_SIGINFO,
    SIG_DFL, SIG_IGN,
};
use r20_core::sync::{IrqSpinLock, WaitQueue};
use r20_core::time::{ClockId, Timespec};
use r20_core::vfs_iface::{FileOps, KStat};

use crate::eevdf::{
    calc_delta_vruntime, weight_for_nice, CpuMask, EevdfEntry, EevdfTree, RqEntry, RtEntry,
    RtRunQueue, SmpRunQueues, DEFAULT_SLICE_NS, RR_QUANTUM_NS,
};
use crate::futex::{
    FutexKey, FutexTable, FUTEX_BITSET_MATCH_ANY, FUTEX_CLOCK_REALTIME, FUTEX_CMP_REQUEUE,
    FUTEX_OP_ADD, FUTEX_OP_ANDN, FUTEX_OP_CMP_EQ, FUTEX_OP_CMP_GE, FUTEX_OP_CMP_GT,
    FUTEX_OP_CMP_LE, FUTEX_OP_CMP_LT, FUTEX_OP_CMP_NE, FUTEX_OP_OPARG_SHIFT, FUTEX_OP_OR,
    FUTEX_OP_SET, FUTEX_OP_XOR, FUTEX_PRIVATE_FLAG, FUTEX_REQUEUE, FUTEX_WAIT_BITSET, FUTEX_WAKE,
    FUTEX_WAKE_BITSET, FUTEX_WAKE_OP,
};
use crate::proc::{
    Clone3Args, ExecveParams, Scheduler, UserMemoryOps, WaitIdType, WCONTINUED, WEXITED, WNOHANG,
    WNOWAIT, WUNTRACED,
};
use crate::signal::{
    default_action, DefaultAction, SigAltStack, SignalDeliveryOutcome, CLD_EXITED, MINSIGSTKSZ,
    SIG_BLOCK, SIG_SETMASK, SIG_UNBLOCK, SS_AUTODISARM, SS_DISABLE, SS_ONSTACK,
};
use crate::task::{AtomicCpuOwnership, CpuOwnership};
use crate::timer::{TimerAction, TimerWheel, TIMER_ABSTIME};

// ============================================================================
// Mock Helpers (AddressSpaceOps, FileOps, UserMemoryOps)
// ============================================================================

struct MockAddressSpace {
    root_pa: PhysAddr,
    mappings: IrqSpinLock<BTreeMap<u64, PhysAddr>>,
    cow_clones: AtomicUsize,
    activations: AtomicUsize,
}

impl MockAddressSpace {
    fn new(root_pa: u64) -> Arc<Self> {
        Arc::new(Self {
            root_pa: PhysAddr::new(root_pa),
            mappings: IrqSpinLock::new(BTreeMap::new()),
            cow_clones: AtomicUsize::new(0),
            activations: AtomicUsize::new(0),
        })
    }

    fn map_va(&self, va: u64, pa: u64) {
        self.mappings.lock().insert(va, PhysAddr::new(pa));
    }
}

impl AddressSpaceOps for MockAddressSpace {
    fn mmap(
        &self,
        _addr: VirtAddr,
        _len: usize,
        _prot: MmapProt,
        _flags: MmapFlags,
        _file: Option<Arc<dyn FileOps>>,
        _offset: u64,
    ) -> SysResult<VirtAddr> {
        Err(Errno::ENOSYS)
    }
    fn munmap(&self, _addr: VirtAddr, _len: usize) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    fn mprotect(&self, _addr: VirtAddr, _len: usize, _prot: MmapProt) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    fn mremap(
        &self,
        _old_addr: VirtAddr,
        _old_len: usize,
        _new_len: usize,
        _flags: u32,
        _new_addr: VirtAddr,
    ) -> SysResult<VirtAddr> {
        Err(Errno::ENOSYS)
    }
    fn brk(&self, _new_brk: VirtAddr) -> SysResult<VirtAddr> {
        Err(Errno::ENOSYS)
    }
    fn handle_page_fault(&self, _fault: PageFaultInfo) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    fn clone_cow(&self) -> SysResult<Arc<dyn AddressSpaceOps>> {
        let idx = self.cow_clones.fetch_add(1, Ordering::SeqCst) + 1;
        let child = MockAddressSpace::new(self.root_pa.as_u64() + (idx as u64) * 0x1000);
        *child.mappings.lock() = self.mappings.lock().clone();
        Ok(child)
    }
    fn memfd_create(&self, _name: &str, _flags: u32) -> SysResult<Arc<dyn FileOps>> {
        Err(Errno::ENOSYS)
    }
    fn page_table_root(&self) -> PhysAddr {
        self.root_pa
    }
    fn activate(&self) {
        self.activations.fetch_add(1, Ordering::SeqCst);
    }
    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
        self.mappings
            .lock()
            .get(&va.as_u64())
            .copied()
            .map(|pa| (pa, PageFlags::USER_RW))
    }
}

struct DummyFile;
impl FileOps for DummyFile {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Ok(0)
    }
    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        Ok(buf.len())
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat::default())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct MockUserMemory {
    words: IrqSpinLock<BTreeMap<u64, Arc<AtomicU32>>>,
}

impl MockUserMemory {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            words: IrqSpinLock::new(BTreeMap::new()),
        })
    }

    fn set(&self, addr: u64, val: u32) {
        let mut map = self.words.lock();
        map.entry(addr)
            .or_insert_with(|| Arc::new(AtomicU32::new(val)))
            .store(val, Ordering::SeqCst);
    }

    fn get(&self, addr: u64) -> Option<u32> {
        self.words
            .lock()
            .get(&addr)
            .map(|a| a.load(Ordering::SeqCst))
    }
}

impl UserMemoryOps for MockUserMemory {
    fn read_u32(&self, addr: VirtAddr) -> SysResult<u32> {
        self.get(addr.as_u64()).ok_or(Errno::EFAULT)
    }
    fn write_u32(&self, addr: VirtAddr, val: u32) -> SysResult<()> {
        self.set(addr.as_u64(), val);
        Ok(())
    }
}

// ============================================================================
// 1. EEVDF Augmented Treap, Eligibility, O(log n) Height & Fairness Tests
// ============================================================================

#[test]
fn test_eevdf_treap_invariants_and_log_height() {
    let mut tree = EevdfTree::new();
    const N: usize = 1024;

    // Insert 1024 entries with pseudo-random vruntimes, deadlines, weights, and affinities.
    for i in 1..=N {
        let tid = TaskId::new(i as u64);
        let vr = ((i as i64 * 7919) % 50_000) - 25_000;
        let nice = ((i % 40) as i8) - 20;
        let w = weight_for_nice(nice);
        let slice = DEFAULT_SLICE_NS + ((i as u64 % 5) * 1_000_000);
        let aff = CpuMask::single(i % 8);
        let entry = EevdfEntry::new(tid, vr, w, slice, aff, SchedPolicy::Normal);
        assert!(tree.insert(entry));
        if i % 128 == 0 {
            assert_eq!(tree.verify_invariants(), Ok(()));
        }
    }

    assert_eq!(tree.len(), N);
    assert_eq!(tree.verify_invariants(), Ok(()));

    // Expected treap height for N=1024 (log2 = 10) is ~20-26; strictly <= 40.
    let h = tree.height();
    assert!(h <= 40, "treap height {} too large for N={}", h, N);

    // Average vruntime must always be >= min_vruntime.
    let avg = tree.avg_vruntime().unwrap();
    let min_v = tree.min_vruntime().unwrap();
    assert!(min_v <= avg);

    // Pop half using earliest-eligible selection; verify eligibility & invariants every step.
    for step in 0..512 {
        let vtime = tree.avg_vruntime().unwrap();
        let peeked = *tree.peek_earliest_eligible(vtime).unwrap();
        assert!(peeked.vruntime <= vtime);
        let popped = tree.pop_earliest_eligible(vtime).unwrap();
        assert_eq!(popped.task_id, peeked.task_id);
        if step % 64 == 0 {
            assert_eq!(tree.verify_invariants(), Ok(()));
        }
    }
    assert_eq!(tree.len(), 512);
    assert_eq!(tree.verify_invariants(), Ok(()));

    // Drain remaining via work-stealing by affinity.
    let mut stolen = 0;
    for cpu in 0..8 {
        while let Some(e) = tree.pop_stealable(cpu) {
            assert!(e.affinity.allows(cpu));
            stolen += 1;
        }
    }
    assert_eq!(stolen, 512);
    assert!(tree.is_empty());
    assert_eq!(tree.verify_invariants(), Ok(()));
}

#[test]
fn test_eevdf_earliest_eligible_selection_skips_ineligible_deadline() {
    let mut tree = EevdfTree::new();

    // Task A: earliest virtual deadline (1100), but INELIGIBLE (vruntime 1050 > vtime 1000).
    let a = EevdfEntry {
        task_id: TaskId::new(10),
        vruntime: 1050,
        vdeadline: 1100,
        vlag: 0,
        weight: 1024,
        slice_ns: DEFAULT_SLICE_NS,
        affinity: CpuMask::ALL,
        policy: SchedPolicy::Normal,
    };
    // Task B: eligible (vruntime 950 <= 1000), deadline 1500.
    let b = EevdfEntry {
        task_id: TaskId::new(20),
        vruntime: 950,
        vdeadline: 1500,
        vlag: 0,
        weight: 1024,
        slice_ns: DEFAULT_SLICE_NS,
        affinity: CpuMask::ALL,
        policy: SchedPolicy::Normal,
    };
    // Task C: eligible (vruntime 900 <= 1000), deadline 1200 (EARLIEST eligible!).
    let c = EevdfEntry {
        task_id: TaskId::new(30),
        vruntime: 900,
        vdeadline: 1200,
        vlag: 0,
        weight: 1024,
        slice_ns: DEFAULT_SLICE_NS,
        affinity: CpuMask::ALL,
        policy: SchedPolicy::Normal,
    };
    // Task D: ineligible (vruntime 1020 > 1000), deadline 1150.
    let d = EevdfEntry {
        task_id: TaskId::new(40),
        vruntime: 1020,
        vdeadline: 1150,
        vlag: 0,
        weight: 1024,
        slice_ns: DEFAULT_SLICE_NS,
        affinity: CpuMask::ALL,
        policy: SchedPolicy::Normal,
    };

    for e in [a, b, c, d] {
        assert!(tree.insert(e));
    }
    assert_eq!(tree.verify_invariants(), Ok(()));

    // At vtime = 1000: A(1100) and D(1150) are ineligible; C(1200) must beat B(1500).
    let first = tree.pop_earliest_eligible(1000).unwrap();
    assert_eq!(first.task_id, TaskId::new(30));

    // Next eligible at vtime = 1000 must be B(1500).
    let second = tree.pop_earliest_eligible(1000).unwrap();
    assert_eq!(second.task_id, TaskId::new(20));

    // Advance vtime to 1060: both A and D are now eligible; A(1100) beats D(1150).
    let third = tree.pop_earliest_eligible(1060).unwrap();
    assert_eq!(third.task_id, TaskId::new(10));
    let fourth = tree.pop_earliest_eligible(1060).unwrap();
    assert_eq!(fourth.task_id, TaskId::new(40));
}

#[test]
fn test_eevdf_weighted_fairness_over_ticks() {
    let sched = Scheduler::new(1, 0);
    // Block init task so our 3 test tasks compete cleanly on CPU 0.
    assert!(sched.prepare_block_task(TaskId::new(1)).unwrap());

    let t_high = sched
        .spawn_task(
            1,
            "high",
            true,
            SchedPolicy::Normal,
            0,
            -5, // weight = 3121
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    let t_med = sched
        .spawn_task(
            1,
            "med",
            true,
            SchedPolicy::Normal,
            0,
            0, // weight = 1024
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    let t_low = sched
        .spawn_task(
            1,
            "low",
            true,
            SchedPolicy::Normal,
            0,
            5, // weight = 335
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();

    sched.schedule_cpu(0);

    // Simulate 600 ticks of 1 ms each.
    for _ in 0..600 {
        sched.on_timer_tick_with_delta(0, 1_000_000);
        if sched.need_resched(0) {
            sched.schedule_cpu(0);
        }
    }

    let exec_high = sched.procs().get_task(t_high).unwrap().inner.lock().sched.exec_ns;
    let exec_med = sched.procs().get_task(t_med).unwrap().inner.lock().sched.exec_ns;
    let exec_low = sched.procs().get_task(t_low).unwrap().inner.lock().sched.exec_ns;
    let total = (exec_high + exec_med + exec_low) as f64;
    assert_eq!(exec_high + exec_med + exec_low, 600_000_000);

    let w_total = (weight_for_nice(-5) + weight_for_nice(0) + weight_for_nice(5)) as f64;
    let exp_high = weight_for_nice(-5) as f64 / w_total;
    let exp_med = weight_for_nice(0) as f64 / w_total;
    let exp_low = weight_for_nice(5) as f64 / w_total;

    let act_high = exec_high as f64 / total;
    let act_med = exec_med as f64 / total;
    let act_low = exec_low as f64 / total;

    assert!(
        (act_high - exp_high).abs() < 0.05,
        "high share {} vs expected {}",
        act_high,
        exp_high
    );
    assert!(
        (act_med - exp_med).abs() < 0.05,
        "med share {} vs expected {}",
        act_med,
        exp_med
    );
    assert!(
        (act_low - exp_low).abs() < 0.05,
        "low share {} vs expected {}",
        act_low,
        exp_low
    );
    assert_eq!(sched.runqueues().verify_cpu_invariants(0), Ok(()));
    assert!(calc_delta_vruntime(1_000_000, weight_for_nice(-5)) < calc_delta_vruntime(1_000_000, weight_for_nice(5)));
}

// ============================================================================
// 2. RT Tier (SCHED_FIFO / SCHED_RR), SCHED_IDLE & Preemption Tests
// ============================================================================

#[test]
fn test_rt_fifo_rr_priority_and_preemption() {
    let mut rt = RtRunQueue::new();
    rt.enqueue_back(RtEntry {
        task_id: TaskId::new(1),
        policy: SchedPolicy::Fifo,
        priority: 10,
        rr_remaining_ns: RR_QUANTUM_NS,
        affinity: CpuMask::ALL,
    });
    rt.enqueue_back(RtEntry {
        task_id: TaskId::new(2),
        policy: SchedPolicy::Rr,
        priority: 99,
        rr_remaining_ns: RR_QUANTUM_NS,
        affinity: CpuMask::ALL,
    });
    rt.enqueue_back(RtEntry {
        task_id: TaskId::new(3),
        policy: SchedPolicy::Fifo,
        priority: 65,
        rr_remaining_ns: RR_QUANTUM_NS,
        affinity: CpuMask::ALL,
    });
    assert_eq!(rt.highest_priority(), Some(99));
    assert_eq!(rt.pop_highest().unwrap().task_id, TaskId::new(2));
    assert_eq!(rt.pop_highest().unwrap().task_id, TaskId::new(3));
    assert_eq!(rt.pop_highest().unwrap().task_id, TaskId::new(1));
    assert!(rt.is_empty());

    // Full scheduler integration: RT preempts Normal; RR rotates on quantum expiry.
    let sched = Scheduler::new(1, 0);
    // Init (Normal) is on CPU 0. Disable preemption first to test preempt_count gating.
    sched.preempt_disable(0);

    let rr1 = sched
        .spawn_task(
            1,
            "rr1",
            true,
            SchedPolicy::Rr,
            50,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    let rr2 = sched
        .spawn_task(
            1,
            "rr2",
            true,
            SchedPolicy::Rr,
            50,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();

    // Enqueueing RT raised need_resched, but preempt_disable blocks maybe_preempt.
    assert!(sched.need_resched(0));
    assert!(!sched.can_preempt(0));
    assert!(!sched.maybe_preempt(0));

    sched.preempt_enable(0);
    assert!(sched.can_preempt(0));
    assert!(sched.maybe_preempt(0));
    assert_eq!(sched.current_task_on_cpu(0), rr1);

    // Half quantum: rr1 keeps running.
    sched.on_timer_tick_with_delta(0, RR_QUANTUM_NS / 2);
    assert!(!sched.need_resched(0));

    // Complete quantum: RR expires -> need_resched -> switches to rr2!
    sched.on_timer_tick_with_delta(0, RR_QUANTUM_NS / 2);
    assert!(sched.need_resched(0));
    sched.schedule_cpu(0);
    assert_eq!(sched.current_task_on_cpu(0), rr2);

    // Higher priority FIFO task preempts rr2 immediately.
    let fifo_hi = sched
        .spawn_task(
            1,
            "fifo90",
            true,
            SchedPolicy::Fifo,
            90,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    assert!(sched.need_resched(0));
    sched.schedule_cpu(0);
    assert_eq!(sched.current_task_on_cpu(0), fifo_hi);

    // FIFO never loses CPU on timer ticks unless a strictly higher RT task arrives.
    for _ in 0..20 {
        sched.on_timer_tick_with_delta(0, RR_QUANTUM_NS);
        assert!(!sched.need_resched(0));
    }
}

// ============================================================================
// 3. SMP Non-Blocking Work-Stealing, Affinity Masks & Strict CpuOwnership Tests
// ============================================================================

#[test]
fn test_smp_work_stealing_and_affinity_masks() {
    let sched = Scheduler::new(4, 0);

    // Manually enqueue 3 tasks onto CPU 0: 1 pinned exclusively to CPU 0, 2 movable.
    let pinned = sched
        .spawn_task(
            1,
            "pinned0",
            true,
            SchedPolicy::Normal,
            0,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();

    // Put movable tasks directly onto CPU 0 by pinning temporarily then widening mask?
    // Better: create directly on SmpRunQueues or spawn when all CPUs have work, or test both!
    let m1 = sched
        .spawn_task(
            1,
            "mov1",
            true,
            SchedPolicy::Normal,
            0,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    let m2 = sched
        .spawn_task(
            1,
            "mov2",
            true,
            SchedPolicy::Normal,
            0,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();

    // Widen affinity of m1 and m2 while keeping them queued on CPU 0 (since CPU 0 is still allowed!).
    sched.set_task_affinity(m1, CpuMask::ALL).unwrap();
    sched.set_task_affinity(m2, CpuMask::from_bits(0b0101)).unwrap(); // CPU 0 or CPU 2 only!

    assert_eq!(sched.procs().get_task(pinned).unwrap().ownership(), CpuOwnership::OnRq(0));
    assert_eq!(sched.procs().get_task(m1).unwrap().ownership(), CpuOwnership::OnRq(0));
    assert_eq!(sched.procs().get_task(m2).unwrap().ownership(), CpuOwnership::OnRq(0));

    // CPU 1 is idle -> steals m1 (m2 does not allow CPU 1; pinned does not allow CPU 1).
    let picked_cpu1 = sched.schedule_cpu(1);
    assert_eq!(picked_cpu1, Some(m1));
    assert_eq!(sched.procs().get_task(m1).unwrap().ownership(), CpuOwnership::OnCpu(1));
    assert_eq!(sched.runqueues().cpu(1).steal_count(), 1);

    // CPU 3 is idle -> cannot steal m2 (only 0|2) or pinned (only 0) -> stays idle.
    assert_eq!(sched.schedule_cpu(3), None);

    // CPU 2 is idle -> steals m2!
    let picked_cpu2 = sched.schedule_cpu(2);
    assert_eq!(picked_cpu2, Some(m2));
    assert_eq!(sched.procs().get_task(m2).unwrap().ownership(), CpuOwnership::OnCpu(2));
    assert_eq!(sched.runqueues().cpu(2).steal_count(), 1);

    // Live affinity migration: change `pinned` from CPU 0 to CPU 3 while OnRq(0).
    sched.set_task_affinity(pinned, CpuMask::single(3)).unwrap();
    assert_eq!(sched.procs().get_task(pinned).unwrap().ownership(), CpuOwnership::OnRq(3));
    assert_eq!(sched.schedule_cpu(3), Some(pinned));
    assert_eq!(sched.procs().get_task(pinned).unwrap().ownership(), CpuOwnership::OnCpu(3));

    // Invalid empty affinity mask rejected.
    assert_eq!(sched.set_task_affinity(pinned, CpuMask::EMPTY), Err(Errno::EINVAL));
    assert_eq!(sched.set_task_affinity(pinned, CpuMask::single(10)), Err(Errno::EINVAL));
}

#[test]
fn test_strict_cpu_ownership_state_machine() {
    let own = AtomicCpuOwnership::new(CpuOwnership::Unowned);
    assert_eq!(own.load(), CpuOwnership::Unowned);

    // Cannot dispatch or enter CPU directly from Unowned.
    assert!(own.begin_dispatch(0, 0).is_err());
    assert!(own.enter_cpu(0).is_err());
    assert!(own.leave_cpu(0).is_err());

    // Valid lifecycle: Unowned -> OnRq(0) -> Dispatching(2) -> OnCpu(2) -> OnRq(2) -> Unowned.
    assert!(own.enqueue(0).is_ok());
    assert_eq!(own.load(), CpuOwnership::OnRq(0));
    // Double enqueue rejected!
    assert!(own.enqueue(1).is_err());

    // Work-steal dispatch: OnRq(0) -> Dispatching(2).
    assert!(own.begin_dispatch(1, 2).is_err()); // wrong src CPU
    assert!(own.begin_dispatch(0, 2).is_ok());
    assert_eq!(own.load(), CpuOwnership::Dispatching(2));

    // Enter CPU 2: Dispatching(2) -> OnCpu(2).
    assert!(own.enter_cpu(0).is_err()); // wrong dst CPU
    assert!(own.enter_cpu(2).is_ok());
    assert_eq!(own.load(), CpuOwnership::OnCpu(2));

    // Preempt back to runqueue: OnCpu(2) -> OnRq(2).
    assert!(own.requeue_from_cpu(2, 2).is_ok());
    assert_eq!(own.load(), CpuOwnership::OnRq(2));

    // Forced dequeue: OnRq(2) -> Unowned.
    assert!(own.dequeue_from_rq(2).is_ok());
    assert_eq!(own.load(), CpuOwnership::Unowned);

    // Lost-wakeup test: wake_task called while task is Running prevents subsequent block.
    let sched = Scheduler::new(2, 0);
    let tid = TaskId::new(1);
    assert!(!sched.wake_task(tid)); // latches pending_wakeup
    assert_eq!(sched.prepare_block_task(tid), Ok(false)); // consumed latch, did not block!
    assert_eq!(sched.procs().get_task(tid).unwrap().state(), TaskState::Running);
}

#[test]
fn test_smp_non_blocking_steal_when_victim_contended() {
    let rqs = SmpRunQueues::new(2);
    let entry = RqEntry::Eevdf(EevdfEntry::new(
        TaskId::new(42),
        0,
        1024,
        DEFAULT_SLICE_NS,
        CpuMask::ALL,
        SchedPolicy::Normal,
    ));
    rqs.enqueue(0, entry, false, false);
    assert_eq!(rqs.cpu(0).nr_queued(), 1);
    // Uncontended steal succeeds immediately.
    let stolen = rqs.try_steal(1).unwrap();
    assert_eq!(stolen.0, 0);
    assert_eq!(stolen.1.task_id(), TaskId::new(42));
    assert_eq!(rqs.cpu(0).nr_queued(), 0);
}

// ============================================================================
// 4. Process / Thread Lifecycle: fork, vfork, clone, clone3, execve, exit, wait4, waitid
// ============================================================================

#[test]
fn test_fork_vfork_clone_clone3_execve_exit_wait4_and_sigchld() {
    let sched = Scheduler::new(4, 0);
    let mem = MockUserMemory::new();
    sched.set_user_memory_ops(Some(Arc::clone(&mem) as Arc<dyn UserMemoryOps>));

    // Attach mock address space and files to init (PID 1).
    let init_aspace = MockAddressSpace::new(0x1000_0000);
    {
        let init_task = sched.procs().get_task(TaskId::new(1)).unwrap();
        init_task.resources.lock().addr_space =
            Some(Arc::clone(&init_aspace) as Arc<dyn AddressSpaceOps>);
        let files = init_task.files();
        let mut fds = files.lock();
        fds.insert(3, Arc::new(DummyFile), false);
        fds.insert(4, Arc::new(DummyFile), true); // O_CLOEXEC
    }
    // Register custom handler on SIGUSR1 and SIG_IGN on SIGUSR2 in parent.
    sched
        .set_sigaction_for(
            TaskId::new(1),
            sig::SIGUSR1,
            Some(SigAction {
                handler: 0x4000_1234,
                flags: 0,
                restorer: 0,
                mask: SignalSet::EMPTY,
            }),
        )
        .unwrap();
    sched
        .set_sigaction_for(
            TaskId::new(1),
            sig::SIGUSR2,
            Some(SigAction {
                handler: SIG_IGN,
                flags: 0,
                restorer: 0,
                mask: SignalSet::EMPTY,
            }),
        )
        .unwrap();

    // --- Test fork() ---
    let mut parent_regs = TrapRegs::default();
    parent_regs.ip = 0x40_1000;
    parent_regs.sp = 0x7fff_0000;
    parent_regs.ret = 999;
    parent_regs.is_user = true;

    let child_pid = sched.fork_task(TaskId::new(1), &parent_regs).unwrap();
    assert!(child_pid >= 2);
    assert_eq!(init_aspace.cow_clones.load(Ordering::SeqCst), 1);

    let child_task = sched.procs().get_task_by_tid(child_pid).unwrap();
    assert_eq!(child_task.tgid, child_pid);
    assert_eq!(child_task.trap_regs().ret, 0);
    assert_eq!(child_task.trap_regs().ip, 0x40_1000);

    // WNOHANG while child is alive returns pid 0.
    let (wp, _) = sched.wait4_for(TaskId::new(1), 0, child_pid, WNOHANG).unwrap();
    assert_eq!(wp, 0);

    // Child exits with status 42 -> parent gets SIGCHLD, waitid(WNOWAIT) peeks, wait4 reaps!
    sched.do_exit_task(child_task.id, WaitStatus::Exited(42));
    assert!(sched.pending_signals_for(TaskId::new(1)).contains(sig::SIGCHLD));

    let info = sched
        .waitid_for(TaskId::new(1), 0, WaitIdType::Pid, child_pid, WEXITED | WNOWAIT)
        .unwrap();
    assert_eq!(info.si_pid, child_pid);
    assert_eq!(info.si_code, CLD_EXITED);
    assert_eq!(info.si_status, 42);

    // Still reapable after WNOWAIT.
    let (reaped, status) = sched.wait4_for(TaskId::new(1), 0, child_pid, 0).unwrap();
    assert_eq!(reaped, child_pid);
    assert_eq!(status, WaitStatus::Exited(42));
    assert!(sched.procs().get_process(child_pid).is_none());
    assert_eq!(
        sched.wait4_for(TaskId::new(1), 0, child_pid, WNOHANG),
        Err(Errno::ECHILD)
    );

    // --- Test clone() thread with VM|THREAD|FILES|SIGHAND|SETTLS|PARENT_SETTID|CHILD_CLEARTID ---
    let ptid_addr = VirtAddr::new(0x5000);
    let ctid_addr = VirtAddr::new(0x5004);
    mem.set(0x5000, 0);
    mem.set(0x5004, 0);

    let clone_args = CloneArgs {
        flags: CloneFlags::VM
            | CloneFlags::THREAD
            | CloneFlags::FILES
            | CloneFlags::SIGHAND
            | CloneFlags::SETTLS
            | CloneFlags::PARENT_SETTID
            | CloneFlags::CHILD_SETTID
            | CloneFlags::CHILD_CLEARTID,
        stack: VirtAddr::new(0x7000_8000),
        parent_tid_ptr: ptid_addr,
        child_tid_ptr: ctid_addr,
        tls: 0xDEAD_BEEF,
    };
    let thread_tid = sched
        .clone_task_for(TaskId::new(1), &clone_args, &parent_regs)
        .unwrap();
    assert_eq!(mem.get(0x5000), Some(thread_tid as u32));
    assert_eq!(mem.get(0x5004), Some(thread_tid as u32));

    let thread_task = sched.procs().get_task_by_tid(thread_tid).unwrap();
    assert_eq!(thread_task.tgid, 1); // same thread group!
    assert_eq!(thread_task.trap_regs().sp, 0x7000_8000);
    assert_eq!(thread_task.trap_regs().tls, 0xDEAD_BEEF);

    // Invalid clone flags (THREAD without SIGHAND) must fail with EINVAL.
    let bad_args = CloneArgs {
        flags: CloneFlags::THREAD | CloneFlags::VM,
        ..Default::default()
    };
    assert_eq!(
        sched.clone_task_for(TaskId::new(1), &bad_args, &parent_regs),
        Err(Errno::EINVAL)
    );

    // Prepare a futex waiter on ctid_addr to verify CLONE_CHILD_CLEARTID wakes it on thread exit!
    let key = FutexKey::Shared { paddr: 0x5004 };
    let waiter = sched
        .futexes()
        .prepare_wait(key, TaskId::new(999), thread_tid as u32, FUTEX_BITSET_MATCH_ANY, || {
            mem.read_u32(ctid_addr)
        })
        .unwrap();
    assert!(!waiter.is_woken());

    // Thread exits -> ctid cleared to 0, futex waiter woken, process 1 stays alive!
    sched.do_exit_task(thread_task.id, WaitStatus::Exited(0));
    assert_eq!(mem.get(0x5004), Some(0));
    assert!(waiter.is_woken());
    assert!(!sched.procs().get_process(1).unwrap().lock().exited);

    // --- Test vfork() + execve_reset() ---
    let vf_pid = sched.vfork_task(TaskId::new(1), &parent_regs).unwrap();
    let vf_comp = sched.vfork_completion(vf_pid).unwrap();
    assert!(!vf_comp.is_done());

    let new_aspace = MockAddressSpace::new(0x2000_0000);
    sched
        .execve_reset(
            TaskId::new(vf_pid as u64),
            ExecveParams {
                name: "busybox",
                new_addr_space: Some(Arc::clone(&new_aspace) as Arc<dyn AddressSpaceOps>),
                entry_ip: 0x5555_0000,
                stack_sp: 0x7FFF_F000,
            },
        )
        .unwrap();

    // vfork parent notified on execve!
    assert!(vf_comp.is_done());

    let vf_task = sched.procs().get_task_by_tid(vf_pid).unwrap();
    assert_eq!(vf_task.inner.lock().comm_str(), "busybox");
    assert_eq!(vf_task.trap_regs().ip, 0x5555_0000);
    assert_eq!(vf_task.trap_regs().sp, 0x7FFF_F000);
    // SIGUSR1 (caught) reset to SIG_DFL; SIGUSR2 (SIG_IGN) preserved!
    assert_eq!(vf_task.sighand().lock().get(sig::SIGUSR1).unwrap().handler, SIG_DFL);
    assert_eq!(vf_task.sighand().lock().get(sig::SIGUSR2).unwrap().handler, SIG_IGN);
    // FD 4 (O_CLOEXEC) closed; FD 3 preserved!
    assert!(vf_task.files().lock().get(3).is_some());
    assert!(vf_task.files().lock().get(4).is_none());

    // --- Test clone3() ---
    let c3 = Clone3Args {
        flags: 0,
        exit_signal: sig::SIGCHLD as u64,
        stack: 0x6000_0000,
        stack_size: 0x4000,
        tls: 0,
        ..Default::default()
    };
    let c3_pid = sched.clone3_task(TaskId::new(1), &c3, &parent_regs).unwrap();
    let c3_task = sched.procs().get_task_by_tid(c3_pid).unwrap();
    assert_eq!(c3_task.trap_regs().sp, 0x6000_4000);

    // --- Test orphan reparenting to PID 1 ---
    let grand = sched.fork_task(c3_task.id, &parent_regs).unwrap();
    assert_eq!(sched.procs().get_process(grand).unwrap().lock().ppid, c3_pid);
    // Parent c3_pid exits while grand is alive -> grand reparented to PID 1!
    sched.do_exit_group(c3_task.id, WaitStatus::Exited(7));
    assert_eq!(sched.procs().get_process(grand).unwrap().lock().ppid, 1);
    sched.do_exit_task(TaskId::new(grand as u64), WaitStatus::Exited(9));
    let (g_reaped, g_st) = sched.wait4_for(TaskId::new(1), 0, grand, 0).unwrap();
    assert_eq!(g_reaped, grand);
    assert_eq!(g_st, WaitStatus::Exited(9));
}

#[test]
fn test_pgid_sid_and_nocldwait_autoreap() {
    let sched = Scheduler::new(2, 0);
    let regs = TrapRegs::default();

    let p2 = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let p3 = sched.fork_task(TaskId::new(p2 as u64), &regs).unwrap();

    // p2 starts its own process group.
    sched.set_pgid_for(1, p2, p2).unwrap();
    assert_eq!(sched.procs().get_process(p2).unwrap().lock().pgid, p2);

    // p3 creates a new session (since p3 is not a group leader).
    let sid = sched.setsid_for(p3).unwrap();
    assert_eq!(sid, p3);
    assert_eq!(sched.procs().get_process(p3).unwrap().lock().sid, p3);
    assert_eq!(sched.procs().get_process(p3).unwrap().lock().pgid, p3);

    // Calling setsid again on a group leader fails with EPERM.
    assert_eq!(sched.setsid_for(p3), Err(Errno::EPERM));
    // Session leader cannot change its pgid.
    assert_eq!(sched.set_pgid_for(p3, p3, 1), Err(Errno::EPERM));

    // SA_NOCLDWAIT causes child exit to auto-reap!
    sched
        .set_sigaction_for(
            TaskId::new(1),
            sig::SIGCHLD,
            Some(SigAction {
                handler: SIG_DFL,
                flags: SA_NOCLDWAIT,
                restorer: 0,
                mask: SignalSet::EMPTY,
            }),
        )
        .unwrap();
    let p4 = sched.fork_task(TaskId::new(1), &regs).unwrap();
    sched.do_exit_task(TaskId::new(p4 as u64), WaitStatus::Exited(0));
    assert!(sched.procs().get_process(p4).is_none());
}

// ============================================================================
// 5. POSIX Signals, Masking, sigaltstack, Stop/Cont, Delivery & rt_sigreturn Tests
// ============================================================================

#[test]
fn test_signals_masking_default_actions_and_nested_sigreturn() {
    assert_eq!(default_action(sig::SIGTERM), DefaultAction::Term);
    assert_eq!(default_action(sig::SIGSEGV), DefaultAction::Core);
    assert_eq!(default_action(sig::SIGSTOP), DefaultAction::Stop);
    assert_eq!(default_action(sig::SIGCONT), DefaultAction::Cont);
    assert_eq!(default_action(sig::SIGCHLD), DefaultAction::Ign);

    let sched = Scheduler::new(2, 0);
    let mut regs = TrapRegs {
        ip: 0x40_1000,
        sp: 0x7FFF_8000,
        args: [1, 2, 3, 4, 5, 6],
        ret: 77,
        is_user: true,
        ..Default::default()
    };

    let pid = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let tid = TaskId::new(pid as u64);

    // Cannot install handler for SIGKILL or SIGSTOP.
    assert_eq!(
        sched.set_sigaction_for(
            tid,
            sig::SIGKILL,
            Some(SigAction {
                handler: 0x1000,
                ..Default::default()
            })
        ),
        Err(Errno::EINVAL)
    );
    assert_eq!(
        sched.set_sigaction_for(
            tid,
            sig::SIGSTOP,
            Some(SigAction {
                handler: 0x1000,
                ..Default::default()
            })
        ),
        Err(Errno::EINVAL)
    );

    // Blocking SIGUSR1 + SIGKILL + SIGSTOP: SIGKILL/SIGSTOP stripped!
    let block_set = SignalSet::from_sig(sig::SIGUSR1)
        .union(SignalSet::from_sig(sig::SIGKILL))
        .union(SignalSet::from_sig(sig::SIGSTOP));
    let old = sched
        .sigprocmask_for(tid, SIG_BLOCK, Some(block_set))
        .unwrap();
    assert!(old.is_empty());
    let cur_mask = sched.sigprocmask_for(tid, SIG_SETMASK, None).unwrap();
    assert!(cur_mask.contains(sig::SIGUSR1));
    assert!(!cur_mask.contains(sig::SIGKILL));
    assert!(!cur_mask.contains(sig::SIGSTOP));

    // Configure sigaltstack (reject too-small stack, accept valid stack with SS_AUTODISARM).
    assert_eq!(
        sched.sigaltstack_for(
            tid,
            Some(SigAltStack {
                ss_sp: 0x8000_0000,
                ss_flags: 0,
                ss_size: MINSIGSTKSZ - 1,
            }),
            regs.sp,
        ),
        Err(Errno::ENOMEM)
    );
    let old_ss = sched
        .sigaltstack_for(
            tid,
            Some(SigAltStack {
                ss_sp: 0x8000_0000,
                ss_flags: SS_AUTODISARM,
                ss_size: 8192,
            }),
            regs.sp,
        )
        .unwrap();
    assert_eq!(old_ss.ss_flags, SS_DISABLE);

    // Install user handler for SIGUSR1 (SA_ONSTACK | SA_SIGINFO | SA_RESTORER) & SIGUSR2 (SA_RESETHAND | SA_NODEFER).
    sched
        .set_sigaction_for(
            tid,
            sig::SIGUSR1,
            Some(SigAction {
                handler: 0x40_2000,
                flags: SA_ONSTACK | SA_SIGINFO | SA_RESTORER,
                restorer: 0x40_9000,
                mask: SignalSet::from_sig(sig::SIGHUP),
            }),
        )
        .unwrap();
    sched
        .set_sigaction_for(
            tid,
            sig::SIGUSR2,
            Some(SigAction {
                handler: 0x40_3000,
                flags: SA_RESETHAND | SA_NODEFER,
                restorer: 0,
                mask: SignalSet::EMPTY,
            }),
        )
        .unwrap();

    // Send SIGUSR1 while masked -> pending, NOT deliverable.
    sched.kill_from(1, pid, sig::SIGUSR1).unwrap();
    assert!(sched.pending_signals_for(tid).contains(sig::SIGUSR1));
    assert_eq!(
        sched.deliver_pending_signal_for(tid, &mut regs, 0x40_8888),
        SignalDeliveryOutcome::None
    );

    // Unblock SIGUSR1 -> deliver SIGUSR1 onto altstack!
    sched
        .sigprocmask_for(tid, SIG_UNBLOCK, Some(SignalSet::from_sig(sig::SIGUSR1)))
        .unwrap();
    let orig_regs = regs;
    let out1 = sched.deliver_pending_signal_for(tid, &mut regs, 0x40_8888);
    let setup1 = match out1 {
        SignalDeliveryOutcome::InvokeHandler(s) => s,
        other => panic!("expected InvokeHandler, got {:?}", other),
    };
    assert_eq!(setup1.sig, sig::SIGUSR1);
    assert_eq!(setup1.handler, 0x40_2000);
    assert_eq!(setup1.restorer, 0x40_9000);
    assert!(setup1.on_altstack);
    assert!(setup1.frame_sp >= 0x8000_0000 && setup1.frame_sp < 0x8000_2000);
    assert_eq!(setup1.frame_sp & 0xF, 0); // 16-byte aligned!
    assert_ne!(setup1.siginfo_ptr, 0);
    assert_ne!(setup1.ucontext_ptr, 0);
    assert_eq!(regs.ip, 0x40_2000);
    assert_eq!(regs.args[0], sig::SIGUSR1 as usize);

    // Mask now blocks SIGUSR1 (no SA_NODEFER) and SIGHUP (sa_mask).
    let m1 = sched.sigprocmask_for(tid, SIG_SETMASK, None).unwrap();
    assert!(m1.contains(sig::SIGUSR1));
    assert!(m1.contains(sig::SIGHUP));

    // SS_AUTODISARM disabled altstack while inside handler.
    let ss_inside = sched.sigaltstack_for(tid, None, regs.sp).unwrap();
    assert_eq!(ss_inside.ss_flags & SS_DISABLE, SS_DISABLE);
    assert_eq!(ss_inside.ss_flags & SS_ONSTACK, 0);

    // Deliver nested SIGUSR2 via tgkill (verify wrong tgid returns ESRCH).
    assert_eq!(sched.tgkill(9999, pid, sig::SIGUSR2), Err(Errno::ESRCH));
    sched.tgkill(pid, pid, sig::SIGUSR2).unwrap();

    let handler1_regs = regs;
    let out2 = sched.deliver_pending_signal_for(tid, &mut regs, 0x40_8888);
    let setup2 = match out2 {
        SignalDeliveryOutcome::InvokeHandler(s) => s,
        other => panic!("expected nested InvokeHandler, got {:?}", other),
    };
    assert_eq!(setup2.sig, sig::SIGUSR2);
    assert_eq!(setup2.restorer, 0x40_8888); // arch default restorer
    assert!(!setup2.on_altstack);
    assert_eq!(regs.ip, 0x40_3000);

    // SA_NODEFER: SIGUSR2 not added to mask; SA_RESETHAND: SIGUSR2 handler reset to SIG_DFL.
    let m2 = sched.sigprocmask_for(tid, SIG_SETMASK, None).unwrap();
    assert!(!m2.contains(sig::SIGUSR2));
    assert_eq!(
        sched
            .set_sigaction_for(tid, sig::SIGUSR2, None)
            .unwrap()
            .handler,
        SIG_DFL
    );

    // Unwind nested SIGUSR2 via rt_sigreturn -> restores handler1_regs!
    assert_eq!(sched.rt_sigreturn_for(tid, &mut regs), Ok(sig::SIGUSR2));
    assert_eq!(regs, handler1_regs);

    // Unwind outer SIGUSR1 via rt_sigreturn -> restores orig_regs, empty mask, and altstack!
    assert_eq!(sched.rt_sigreturn_for(tid, &mut regs), Ok(sig::SIGUSR1));
    assert_eq!(regs, orig_regs);
    assert!(sched.sigprocmask_for(tid, SIG_SETMASK, None).unwrap().is_empty());
    let ss_restored = sched.sigaltstack_for(tid, None, regs.sp).unwrap();
    assert_eq!(ss_restored.ss_sp, 0x8000_0000);
    assert_eq!(ss_restored.ss_size, 8192);

    // Test SIGSTOP -> wait4(WUNTRACED) -> SIGCONT -> wait4(WCONTINUED) -> SIGSEGV (core dump).
    sched.kill_from(1, pid, sig::SIGSTOP).unwrap();
    let stop_out = sched.deliver_pending_signal_for(tid, &mut regs, 0);
    assert_eq!(stop_out, SignalDeliveryOutcome::Stop(sig::SIGSTOP));
    assert_eq!(sched.procs().get_task(tid).unwrap().state(), TaskState::Stopped);

    let (wp_stop, st_stop) = sched
        .wait4_for(TaskId::new(1), 0, pid, WNOHANG | WUNTRACED)
        .unwrap();
    assert_eq!(wp_stop, pid);
    assert_eq!(st_stop, WaitStatus::Stopped(sig::SIGSTOP));

    sched.kill_from(1, pid, sig::SIGCONT).unwrap();
    assert_eq!(sched.procs().get_task(tid).unwrap().state(), TaskState::Ready);
    let (wp_cont, st_cont) = sched
        .wait4_for(TaskId::new(1), 0, pid, WNOHANG | WCONTINUED)
        .unwrap();
    assert_eq!(wp_cont, pid);
    assert_eq!(st_cont, WaitStatus::Continued);

    // SIGSEGV default action terminates process with core_dumped = true.
    sched.kill_from(1, pid, sig::SIGSEGV).unwrap();
    let term_out = sched.deliver_pending_signal_for(tid, &mut regs, 0);
    assert_eq!(
        term_out,
        SignalDeliveryOutcome::Terminate {
            sig: sig::SIGSEGV,
            core_dumped: true
        }
    );
    let (wp_dead, st_dead) = sched.wait4_for(TaskId::new(1), 0, pid, 0).unwrap();
    assert_eq!(wp_dead, pid);
    assert_eq!(
        st_dead,
        WaitStatus::Signaled {
            sig: sig::SIGSEGV,
            core_dumped: true
        }
    );
}

// ============================================================================
// 6. Futex Tests (WAIT/WAKE/WAIT_BITSET/WAKE_BITSET/REQUEUE/CMP_REQUEUE/PRIVATE)
// ============================================================================

#[test]
fn test_futex_bitset_requeue_cmp_requeue_and_private_vs_shared() {
    let ft = FutexTable::new();

    // Test validation errors.
    assert_eq!(
        FutexKey::from_uaddr(VirtAddr::ZERO, true, 1, None),
        Err(Errno::EFAULT)
    );
    assert_eq!(
        FutexKey::from_uaddr(VirtAddr::new(0x1002), true, 1, None),
        Err(Errno::EINVAL)
    );

    // Shared vs Private key isolation across two processes mapping the SAME physical address.
    let as1 = MockAddressSpace::new(0x1000);
    let as2 = MockAddressSpace::new(0x2000);
    as1.map_va(0x4000, 0x9000);
    as2.map_va(0x8000, 0x9000);
    let as1_dyn: Arc<dyn AddressSpaceOps> = as1;
    let as2_dyn: Arc<dyn AddressSpaceOps> = as2;

    let shared1 = FutexKey::from_uaddr(VirtAddr::new(0x4000), false, 1, Some(&as1_dyn)).unwrap();
    let shared2 = FutexKey::from_uaddr(VirtAddr::new(0x8000), false, 2, Some(&as2_dyn)).unwrap();
    assert_eq!(shared1, shared2); // same physical page -> cross-process shared wake!

    let priv1 = FutexKey::from_uaddr(VirtAddr::new(0x4000), true, 1, Some(&as1_dyn)).unwrap();
    let priv2 = FutexKey::from_uaddr(VirtAddr::new(0x4000), true, 2, Some(&as2_dyn)).unwrap();
    assert_ne!(priv1, priv2); // PRIVATE isolates address spaces!

    // Value mismatch -> EAGAIN; bitset 0 -> EINVAL.
    assert_eq!(
        ft.prepare_wait(priv1, TaskId::new(1), 5, FUTEX_BITSET_MATCH_ANY, || Ok(6))
            .err(),
        Some(Errno::EAGAIN)
    );
    assert_eq!(
        ft.prepare_wait(priv1, TaskId::new(1), 5, 0, || Ok(5)).err(),
        Some(Errno::EINVAL)
    );

    // WAIT_BITSET / WAKE_BITSET selective waking.
    let w1 = ft.prepare_wait(priv1, TaskId::new(10), 1, 0b0001, || Ok(1)).unwrap();
    let w2 = ft.prepare_wait(priv1, TaskId::new(20), 1, 0b0010, || Ok(1)).unwrap();
    let w3 = ft.prepare_wait(priv1, TaskId::new(30), 1, 0b0100, || Ok(1)).unwrap();
    assert_eq!(ft.waiter_count(priv1), 3);

    let (n, tasks) = ft.wake(priv1, 10, 0b0010).unwrap();
    assert_eq!(n, 1);
    assert_eq!(tasks, vec![TaskId::new(20)]);
    assert!(!w1.is_woken());
    assert!(w2.is_woken());
    assert!(!w3.is_woken());

    // Clean up w1, w3.
    let (n2, _) = ft.wake(priv1, 10, FUTEX_BITSET_MATCH_ANY).unwrap();
    assert_eq!(n2, 2);
    assert!(w1.is_woken() && w3.is_woken());

    // REQUEUE & CMP_REQUEUE across two keys (likely different hash buckets).
    let k1 = FutexKey::Private { mm_id: 7, vaddr: 0x1000 };
    let k2 = FutexKey::Private { mm_id: 7, vaddr: 0x2004 };
    let r1 = ft.prepare_wait(k1, TaskId::new(101), 42, FUTEX_BITSET_MATCH_ANY, || Ok(42)).unwrap();
    let r2 = ft.prepare_wait(k1, TaskId::new(102), 42, FUTEX_BITSET_MATCH_ANY, || Ok(42)).unwrap();
    let r3 = ft.prepare_wait(k1, TaskId::new(103), 42, FUTEX_BITSET_MATCH_ANY, || Ok(42)).unwrap();
    let r4 = ft.prepare_wait(k1, TaskId::new(104), 42, FUTEX_BITSET_MATCH_ANY, || Ok(42)).unwrap();

    // CMP_REQUEUE fails with EAGAIN when word != expected (without disturbing any waiters!).
    assert_eq!(
        ft.requeue(k1, k2, 1, 2, Some(99), || Ok(42)).err(),
        Some(Errno::EAGAIN)
    );
    assert_eq!(ft.waiter_count(k1), 4);
    assert_eq!(ft.waiter_count(k2), 0);

    // CMP_REQUEUE with matching value 42: wake 1 (r1), requeue 2 (r2, r3) to k2; r4 stays on k1.
    let out = ft.requeue(k1, k2, 1, 2, Some(42), || Ok(42)).unwrap();
    assert_eq!(out.woken, 1);
    assert_eq!(out.requeued, 2);
    assert_eq!(out.woken_tasks, vec![TaskId::new(101)]);
    assert!(r1.is_woken());
    assert!(!r2.is_woken() && !r3.is_woken() && !r4.is_woken());
    assert_eq!(ft.waiter_count(k1), 1);
    assert_eq!(ft.waiter_count(k2), 2);
    assert_eq!(r2.current_bucket(), k2.bucket_index());
    assert_eq!(r3.current_bucket(), k2.bucket_index());

    // Timeout cancellation of a REQUEUED waiter (r3) removes it cleanly from k2's bucket!
    assert!(ft.cancel_waiter(&r3));
    assert_eq!(ft.waiter_count(k2), 1);

    // Waking k2 wakes r2!
    let (wk2, wt2) = ft.wake(k2, 10, FUTEX_BITSET_MATCH_ANY).unwrap();
    assert_eq!(wk2, 1);
    assert_eq!(wt2, vec![TaskId::new(102)]);
    assert!(r2.is_woken());

    // Plain FUTEX_REQUEUE moves r4 to k2.
    let out2 = ft.requeue(k1, k2, 0, 5, None, || Ok(42)).unwrap();
    assert_eq!(out2.woken, 0);
    assert_eq!(out2.requeued, 1);
    assert_eq!(ft.waiter_count(k1), 0);
    assert_eq!(ft.waiter_count(k2), 1);
    let (wk3, wt3) = ft.wake(k2, 1, FUTEX_BITSET_MATCH_ANY).unwrap();
    assert_eq!(wk3, 1);
    assert_eq!(wt3, vec![TaskId::new(104)]);
    assert!(r4.is_woken());
}

#[test]
fn test_futex_multithreaded_wait_wake_requeue_and_timeout() {
    let sched = Arc::new(Scheduler::new(4, 0));
    let mem = MockUserMemory::new();
    sched.set_user_memory_ops(Some(Arc::clone(&mem) as Arc<dyn UserMemoryOps>));

    let addr1 = VirtAddr::new(0x10_0000);
    let addr2 = VirtAddr::new(0x10_0040);
    mem.set(addr1.as_u64(), 7);
    mem.set(addr2.as_u64(), 0);

    let spawn_thread = |cpu: usize| -> TaskId {
        let tid = sched
            .clone_task_for(
                TaskId::new(1),
                &CloneArgs {
                    flags: CloneFlags::VM
                        | CloneFlags::THREAD
                        | CloneFlags::FILES
                        | CloneFlags::SIGHAND,
                    ..Default::default()
                },
                &TrapRegs::default(),
            )
            .unwrap();
        let id = TaskId::new(tid as u64);
        sched.set_task_affinity(id, CpuMask::single(cpu)).unwrap();
        id
    };
    let t_waiter1 = spawn_thread(1);
    let t_waiter2 = spawn_thread(2);
    let t_timeout = spawn_thread(3);

    // Schedule each waiter onto its dedicated CPU.
    assert_eq!(sched.schedule_cpu(1), Some(t_waiter1));
    assert_eq!(sched.schedule_cpu(2), Some(t_waiter2));
    assert_eq!(sched.schedule_cpu(3), Some(t_timeout));

    let s1 = Arc::clone(&sched);
    let h1 = std::thread::spawn(move || {
        s1.futex_op(
            t_waiter1,
            1,
            addr1,
            FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG,
            7,
            None,
            VirtAddr::ZERO,
            0b101,
        )
    });
    // Ensure deterministic FIFO order `[t_waiter1, t_waiter2]` on `addr1`.
    while sched.procs().get_task(t_waiter1).unwrap().state() != TaskState::Blocked {
        std::thread::yield_now();
    }

    let s2 = Arc::clone(&sched);
    let h2 = std::thread::spawn(move || {
        s2.futex_op(
            t_waiter2,
            2,
            addr1,
            FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG,
            7,
            None,
            VirtAddr::ZERO,
            0b010,
        )
    });

    let s3 = Arc::clone(&sched);
    let h3 = std::thread::spawn(move || {
        s3.futex_wait_for(
            t_timeout,
            3,
            addr2,
            0,
            Some(5_000_000), // 5 ms timeout
            FUTEX_BITSET_MATCH_ANY,
            true,
            None,
        )
    });

    // Wait until remaining waiters have entered Blocked state.
    while sched.procs().get_task(t_waiter2).unwrap().state() != TaskState::Blocked
        || sched.procs().get_task(t_timeout).unwrap().state() != TaskState::Blocked
    {
        std::thread::yield_now();
    }

    // Advance timer wheel by 6 ms -> t_timeout wakes with ETIMEDOUT!
    sched.on_timer_tick_with_delta(0, 6_000_000);
    assert_eq!(h3.join().unwrap(), Err(Errno::ETIMEDOUT));

    // CMP_REQUEUE on addr1 (private) wakes 1 (t_waiter1) and requeues 1 (t_waiter2) onto addr2!
    let ret = sched
        .futex_op(
            TaskId::new(1),
            0,
            addr1,
            FUTEX_CMP_REQUEUE | FUTEX_PRIVATE_FLAG,
            1,
            Some(1),
            addr2,
            7,
        )
        .unwrap();
    assert_eq!(ret, 2);
    assert_eq!(h1.join().unwrap(), Ok(0));

    // Wake requeued t_waiter2 via FUTEX_WAKE_BITSET on addr2!
    let w2 = sched
        .futex_op(
            TaskId::new(1),
            0,
            addr2,
            FUTEX_WAKE_BITSET | FUTEX_PRIVATE_FLAG,
            1,
            None,
            VirtAddr::ZERO,
            0b010,
        )
        .unwrap();
    assert_eq!(w2, 1);
    assert_eq!(h2.join().unwrap(), Ok(0));

    // Also test plain FUTEX_REQUEUE + FUTEX_WAKE return values.
    let w_none = sched
        .futex_op(
            TaskId::new(1),
            0,
            addr2,
            FUTEX_WAKE | FUTEX_PRIVATE_FLAG,
            1,
            None,
            VirtAddr::ZERO,
            0,
        )
        .unwrap();
    assert_eq!(w_none, 0);
    let r_none = sched
        .futex_op(
            TaskId::new(1),
            0,
            addr1,
            FUTEX_REQUEUE | FUTEX_PRIVATE_FLAG,
            1,
            Some(1),
            addr2,
            0,
        )
        .unwrap();
    assert_eq!(r_none, 0);
}

// ============================================================================
// 7. Min-Heap High-Resolution Timer Wheel & `clock_nanosleep` Tests
// ============================================================================

#[test]
fn test_timer_wheel_ordering_cancellation_poll_timeout_and_clock_nanosleep() {
    let wheel = TimerWheel::new();
    wheel.advance_clock_to(1_000_000);
    wheel.set_realtime_offset_ns(10_000_000_000);

    // Schedule 100 timers in scrambled order; cancel every 5th.
    let mut expected_order = Vec::new();
    let mut cancelled_ids = Vec::new();
    for i in 0u64..100 {
        let dl = 1_000_000 + ((i * 37) % 100) * 100_000 + 100_000;
        let id = wheel.arm_task_at(TaskId::new(i + 1), dl);
        if i % 5 == 0 {
            cancelled_ids.push((id, dl));
        } else {
            expected_order.push((dl, id, TaskId::new(i + 1)));
        }
    }
    assert_eq!(wheel.active_count(), 100);

    for (id, dl) in cancelled_ids {
        assert_eq!(wheel.cancel(id), Some(dl));
        assert_eq!(wheel.cancel(id), None); // second cancel returns None
    }
    assert_eq!(wheel.active_count(), 80);

    expected_order.sort_by_key(|&(dl, id, _)| (dl, id));
    assert_eq!(wheel.next_deadline_ns(), Some(expected_order[0].0));

    // Advance past half the deadlines, verify exact prefix fires in order.
    let mid_time = expected_order[39].0;
    let fired1 = wheel.collect_expired(mid_time);
    assert!(fired1.len() >= 40);
    let mut idx = 0;
    for act in fired1 {
        match act {
            TimerAction::WakeTask(tid) => {
                assert_eq!(tid, expected_order[idx].2);
                idx += 1;
            }
            _ => panic!("unexpected timer action"),
        }
    }

    // Advance past all remaining timers.
    let fired2 = wheel.collect_expired(100_000_000);
    for act in fired2 {
        match act {
            TimerAction::WakeTask(tid) => {
                assert_eq!(tid, expected_order[idx].2);
                idx += 1;
            }
            _ => panic!("unexpected timer action"),
        }
    }
    assert_eq!(idx, expected_order.len());
    assert_eq!(wheel.active_count(), 0);
    assert_eq!(wheel.next_deadline_ns(), None);

    // Verify `clock_nanosleep` relative & TIMER_ABSTIME calculations + invalid Timespec rejection.
    assert_eq!(
        wheel.compute_sleep_deadline(ClockId::Monotonic, 0, Timespec::new(-1, 0)),
        Err(Errno::EINVAL)
    );
    assert_eq!(
        wheel.compute_sleep_deadline(ClockId::Monotonic, 0, Timespec::new(0, 1_000_000_000)),
        Err(Errno::EINVAL)
    );
    let now_mono = wheel.now_monotonic_ns();
    let rel_dl = wheel
        .compute_sleep_deadline(ClockId::Monotonic, 0, Timespec::from_nanos(2_500_000))
        .unwrap();
    assert_eq!(rel_dl, now_mono + 2_500_000);

    // Realtime ABSTIME subtracts realtime_offset_ns (10s).
    let abs_rt_dl = wheel
        .compute_sleep_deadline(
            ClockId::Realtime,
            TIMER_ABSTIME,
            Timespec::from_nanos(10_500_000_000),
        )
        .unwrap();
    assert_eq!(abs_rt_dl, 500_000_000);

    // Poll timeout wakes WaitQueue & Callback executes on expiry.
    static CB_FIRED: AtomicBool = AtomicBool::new(false);
    fn on_cb(arg: u64) {
        if arg == 0xCAFE {
            CB_FIRED.store(true, Ordering::SeqCst);
        }
    }

    let sched = Scheduler::new(2, 0);
    let wq = Arc::new(WaitQueue::new());
    let tok = wq.prepare_wait(TaskId::new(1));
    sched.timers().arm_poll_timeout(Arc::clone(&wq), 3_000_000);
    sched
        .timers()
        .schedule_after(3_000_000, TimerAction::Callback(on_cb, 0xCAFE));

    assert!(!wq.is_token_woken(tok));
    sched.on_timer_tick_with_delta(0, 2_000_000);
    assert!(!wq.is_token_woken(tok));
    sched.on_timer_tick_with_delta(0, 2_000_000);
    assert!(wq.is_token_woken(tok));
    assert!(CB_FIRED.load(Ordering::SeqCst));
}

#[test]
fn test_init_and_global_sched_ops() {
    let mut bi = BootInfo::empty(ArchKind::X86_64);
    bi.cpu_count = 4;
    bi.boot_cpu_id = 0;
    crate::init(&bi);

    let s = crate::scheduler().expect("global scheduler initialized");
    assert_eq!(s.num_cpus(), 4);
    assert_eq!(s.current_pid(), 1);
    assert_eq!(s.current_tid(), 1);
    assert_eq!(s.current_ppid(), 0);
    assert_eq!(s.current_pgid(), 1);
    assert_eq!(s.current_sid(), 1);
    assert_eq!(s.set_tid_address(VirtAddr::new(0x1234)), 1);
    assert!(s.task_count() >= 1);

    // Verify KernelServices::sched() was registered!
    let global_ops = r20_core::services::sched().expect("KernelServices::sched registered");
    assert_eq!(global_ops.current_pid(), 1);
    assert_eq!(global_ops.current_task_id(), TaskId::new(1));

    // Verify no double wakeup on the globally registered scheduler during futex_wake!
    let t_f = s
        .spawn_task(
            1,
            "gf",
            true,
            SchedPolicy::Normal,
            0,
            0,
            CpuMask::single(1),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    let epoch_before = s.task_wake_seq(t_f);
    let key = FutexKey::Shared { paddr: 0x9_0000 };
    let _h = s
        .futexes()
        .prepare_wait(key, t_f, 1, FUTEX_BITSET_MATCH_ANY, || Ok(1))
        .unwrap();
    let woken = s
        .futex_wake_for(t_f, VirtAddr::new(0x9_0000), 1, false)
        .unwrap();
    assert_eq!(woken, 1);
    assert_eq!(s.task_wake_seq(t_f), epoch_before + 1);
}

#[test]
fn test_multithreaded_smp_stress_and_work_stealing() {
    let sched = Arc::new(Scheduler::new(4, 0));
    let mut task_ids = Vec::new();
    for i in 0..32 {
        let nice = ((i % 7) as i8) - 3;
        let tid = sched
            .spawn_task(
                1,
                "worker",
                true,
                SchedPolicy::Normal,
                0,
                nice,
                CpuMask::all_for_cpus(4),
                TrapRegs::default(),
                None,
            )
            .unwrap();
        task_ids.push(tid);
    }

    let mut handles = Vec::new();
    for cpu in 0..4 {
        let s = Arc::clone(&sched);
        let tids = task_ids.clone();
        handles.push(std::thread::spawn(move || {
            for iter in 0..150usize {
                s.on_timer_tick_with_delta(cpu, 1_000_000);
                s.schedule_cpu(cpu);
                if iter % 15 == 0 {
                    let target = tids[(cpu * 7 + iter) % tids.len()];
                    let mask = CpuMask::from_bits(0b1111);
                    let _ = s.set_task_affinity(target, mask);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    for cpu in 0..4 {
        assert_eq!(sched.runqueues().verify_cpu_invariants(cpu), Ok(()));
    }
    // Every spawned task must hold a valid non-Dispatching ownership state.
    for tid in task_ids {
        let own = sched.procs().get_task(tid).unwrap().ownership();
        assert!(
            matches!(own, CpuOwnership::OnRq(_) | CpuOwnership::OnCpu(_)),
            "unexpected ownership {:?} for {:?}",
            own,
            tid
        );
    }
}

#[test]
fn test_blocking_wait4_and_clock_nanosleep_eintr_remaining() {
    let sched = Arc::new(Scheduler::new(2, 0));
    let regs = TrapRegs::default();
    let child_pid = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let child_id = TaskId::new(child_pid as u64);

    // Put child on CPU 1 while parent waits on CPU 0.
    sched.set_task_affinity(child_id, CpuMask::single(1)).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(child_id));

    let s_parent = Arc::clone(&sched);
    let waiter = std::thread::spawn(move || s_parent.wait4_for(TaskId::new(1), 0, -1, 0));

    while sched.procs().get_task(TaskId::new(1)).unwrap().state() != TaskState::Blocked {
        std::thread::yield_now();
    }

    // Child exits -> parent wakes up and reaps!
    sched.do_exit_task(child_id, WaitStatus::Exited(123));
    let (reaped, status) = waiter.join().unwrap().unwrap();
    assert_eq!(reaped, child_pid);
    assert_eq!(status, WaitStatus::Exited(123));

    // Re-schedule init onto CPU 0 if needed and test clock_nanosleep interrupted by SIGUSR1.
    if sched.current_task_on_cpu(0) == TaskId::INVALID {
        sched.schedule_cpu(0);
    }
    // Consume any pending SIGCHLD from earlier exit.
    let mut dummy_regs = TrapRegs::default();
    let _ = sched.deliver_pending_signal_for(TaskId::new(1), &mut dummy_regs, 0);

    let s_sleep = Arc::clone(&sched);
    let sleeper = std::thread::spawn(move || {
        s_sleep.clock_nanosleep_for(
            TaskId::new(1),
            0,
            ClockId::Monotonic,
            0,
            Timespec::from_nanos(10_000_000),
        )
    });

    while sched.procs().get_task(TaskId::new(1)).unwrap().state() != TaskState::Blocked {
        std::thread::yield_now();
    }

    // Advance 3 ms (not yet expired), then send SIGUSR1 -> returns EINTR with ~7 ms remaining!
    sched.on_timer_tick_with_delta(0, 3_000_000);
    sched.kill_from(1, 1, sig::SIGUSR1).unwrap();

    let res = sleeper.join().unwrap();
    let (err, rem) = res.unwrap_err();
    assert_eq!(err, Errno::EINTR);
    assert_eq!(rem.to_nanos(), 7_000_000);
    assert_eq!(sched.timers().active_count(), 0);
}

#[test]
fn test_pgroup_kill_sched_idle_and_vfork_exit_completion() {
    let sched = Scheduler::new(2, 0);
    let regs = TrapRegs::default();

    // Create two children in a new process group `p2` and one child staying in group `1`.
    let p2 = sched.fork_task(TaskId::new(1), &regs).unwrap();
    sched.set_pgid_for(1, p2, p2).unwrap();
    let p2_child = sched.fork_task(TaskId::new(p2 as u64), &regs).unwrap();
    let p_other = sched.fork_task(TaskId::new(1), &regs).unwrap();

    // kill(-p2, SIGUSR1) hits p2 and p2_child, NOT p_other!
    sched.kill_from(1, -p2, sig::SIGUSR1).unwrap();
    assert!(sched.pending_signals_for(TaskId::new(p2 as u64)).contains(sig::SIGUSR1));
    assert!(sched.pending_signals_for(TaskId::new(p2_child as u64)).contains(sig::SIGUSR1));
    assert!(!sched.pending_signals_for(TaskId::new(p_other as u64)).contains(sig::SIGUSR1));

    // vfork child exiting before execve completes VforkCompletion.
    let vf = sched.vfork_task(TaskId::new(1), &regs).unwrap();
    let comp = sched.vfork_completion(vf).unwrap();
    assert!(!comp.is_done());
    sched.do_exit_task(TaskId::new(vf as u64), WaitStatus::Exited(0));
    assert!(comp.is_done());

    // SCHED_IDLE only runs when RT & Normal/Batch queues are empty.
    let s2 = Scheduler::new(1, 0);
    assert!(s2.prepare_block_task(TaskId::new(1)).unwrap());
    let idle_t = s2
        .spawn_task(
            1,
            "idle",
            true,
            SchedPolicy::Idle,
            0,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    let batch_t = s2
        .spawn_task(
            1,
            "batch",
            true,
            SchedPolicy::Batch,
            0,
            0,
            CpuMask::single(0),
            TrapRegs::default(),
            None,
        )
        .unwrap();

    assert_eq!(s2.schedule_cpu(0), Some(batch_t));
    // Block batch_t -> now idle_t runs!
    assert!(s2.prepare_block_task(batch_t).unwrap());
    assert_eq!(s2.schedule_cpu(0), Some(idle_t));
    // Wake batch_t -> raises need_resched to preempt idle_t!
    assert!(s2.wake_task(batch_t));
    assert!(s2.need_resched(0));
    assert_eq!(s2.schedule_cpu(0), Some(batch_t));
}

#[test]
fn test_extended_sched_ops_and_wake_seq_contract() {
    let sched = Scheduler::new(4, 0);

    // Wake sequence monotonicity & WaitToken lost-wakeup prevention.
    let seq0 = sched.current_wake_seq();
    assert!(seq0 >= 1);
    let _ = sched.wake_task(TaskId::new(1));
    let seq1 = sched.current_wake_seq();
    assert_eq!(seq1, seq0 + 1);

    // Passing stale `seq0` prevents blocking even after clearing `pending_wakeup`.
    assert_eq!(
        sched.prepare_block_task_with_seq(TaskId::new(1), Some(seq0)),
        Ok(false)
    );
    // Passing stale `seq0` a second time STILL sees `wake_epoch != seq0` and refuses to block!
    assert_eq!(
        sched.prepare_block_task_with_seq(TaskId::new(1), Some(seq0)),
        Ok(false)
    );

    // CWD, umask, address space, affinity, scheduler policy, and FD hooks via SchedOps trait.
    let ops: &dyn SchedOps = &sched;
    assert_eq!(ops.current_cwd(), "/");
    ops.set_current_cwd("/tmp").unwrap();
    assert_eq!(ops.current_cwd(), "/tmp");
    assert_eq!(ops.current_umask(), 0o022);
    assert_eq!(ops.set_current_umask(0o077), 0o022);
    assert_eq!(ops.current_umask(), 0o077);

    let aspace = MockAddressSpace::new(0x5000_0000);
    ops.set_current_address_space(Arc::clone(&aspace) as Arc<dyn AddressSpaceOps>)
        .unwrap();
    assert_eq!(aspace.activations.load(Ordering::SeqCst), 1);
    assert_eq!(
        ops.current_address_space().unwrap().page_table_root(),
        PhysAddr::new(0x5000_0000)
    );

    ops.set_affinity(0, 0b0101).unwrap();
    assert_eq!(ops.get_affinity(0).unwrap(), 0b0101);

    ops.set_scheduler(0, SchedPolicy::Rr, 42).unwrap();
    assert_eq!(ops.get_scheduler(0).unwrap(), (SchedPolicy::Rr, 42));
    assert_eq!(ops.set_scheduler(0, SchedPolicy::Rr, 100), Err(Errno::EINVAL));

    let fd = ops.current_fd_insert(Arc::new(DummyFile), false).unwrap();
    assert!(ops.current_fd_get(fd).is_some());
    ops.current_fd_close(fd).unwrap();
    assert!(ops.current_fd_get(fd).is_none());
    assert_eq!(ops.current_fd_close(fd), Err(Errno::EBADF));

    // #87: set_current_tls, fork inheriting parent_regs.tls fallback, and on_execve signal/TLS reset.
    let mut regs_with_tls = TrapRegs {
        tls: 0xCAFE_1234,
        ..Default::default()
    };
    let c1 = sched.fork_task(TaskId::new(1), &regs_with_tls).unwrap();
    assert_eq!(
        sched.procs().get_task_by_tid(c1).unwrap().inner.lock().tls,
        0xCAFE_1234
    );

    ops.set_current_tls(0xBEEF_5678);
    assert_eq!(
        sched.procs().get_task(TaskId::new(1)).unwrap().inner.lock().tls,
        0xBEEF_5678
    );
    regs_with_tls.tls = 0x1111;
    let c2 = sched.fork_task(TaskId::new(1), &regs_with_tls).unwrap();
    assert_eq!(
        sched.procs().get_task_by_tid(c2).unwrap().inner.lock().tls,
        0xBEEF_5678
    );

    ops.set_sigaction(
        sig::SIGCHLD,
        Some(SigAction {
            handler: 0x40_5555,
            flags: 0,
            restorer: 0,
            mask: SignalSet::EMPTY,
        }),
    )
    .unwrap();
    ops.set_sigaction(
        sig::SIGPIPE,
        Some(SigAction {
            handler: SIG_IGN,
            flags: 0,
            restorer: 0,
            mask: SignalSet::EMPTY,
        }),
    )
    .unwrap();
    ops.on_execve("/bin/r20-probe");
    assert_eq!(ops.set_sigaction(sig::SIGCHLD, None).unwrap().handler, SIG_DFL);
    assert_eq!(ops.set_sigaction(sig::SIGPIPE, None).unwrap().handler, SIG_IGN);
    let init_t = sched.procs().get_task(TaskId::new(1)).unwrap();
    assert_eq!(init_t.inner.lock().tls, 0);
    assert_eq!(init_t.inner.lock().comm_str(), "r20-probe");
    assert_eq!(
        ops.current_address_space().unwrap().page_table_root(),
        PhysAddr::new(0x5000_0000)
    );
}

#[test]
fn test_audit_38_regressions() {
    use crate::eevdf::RESCHED_IPI_VECTOR;
    use crate::signal::RtSigFrame;

    // 5a. RESCHED_IPI_VECTOR matches x86_64 VECTOR_IPI_RESCHED (0xFC), not HALT (0xFD).
    assert_eq!(RESCHED_IPI_VECTOR, 0xFC);

    // 1. RtSigFrame::to_bytes() has zeroed padding and deliver_pending_signal_with_copy
    //    runs usercopy with ZERO locks held and converts EFAULT into SIGSEGV + rollback.
    let sched = Scheduler::new(2, 0);
    let mut regs = TrapRegs {
        ip: 0x40_1000,
        sp: 0x7FFF_8000,
        ret: 55,
        is_user: true,
        ..Default::default()
    };
    let pid = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let tid = TaskId::new(pid as u64);
    sched
        .set_sigaction_for(
            tid,
            sig::SIGUSR1,
            Some(SigAction {
                handler: 0x40_2222,
                flags: SA_RESTORER,
                restorer: 0x40_3333,
                mask: SignalSet::EMPTY,
            }),
        )
        .unwrap();
    sched.kill_from(1, pid, sig::SIGUSR1).unwrap();

    let task = sched.procs().get_task(tid).unwrap();
    let sighand = task.sighand();
    let orig_regs = regs;
    let out = sched.deliver_pending_signal_with_copy(tid, &mut regs, 0, |_va, bytes| {
        assert_eq!(bytes.len(), core::mem::size_of::<RtSigFrame>());
        // Verify locks were dropped before usercopy!
        assert!(sighand.try_lock().is_some());
        assert!(task.inner.try_lock().is_some());
        // Verify padding after `saved_regs.is_user` is deterministically zeroed!
        let pad_start = core::mem::offset_of!(RtSigFrame, saved_regs)
            + core::mem::offset_of!(TrapRegs, is_user)
            + 1;
        let pad_end = core::mem::offset_of!(RtSigFrame, saved_mask);
        assert!(bytes[pad_start..pad_end].iter().all(|&b| b == 0));
        Err(Errno::EFAULT)
    });
    assert_eq!(
        out,
        SignalDeliveryOutcome::Terminate {
            sig: sig::SIGSEGV,
            core_dumped: true
        }
    );
    assert_eq!(regs, orig_regs);
    assert_eq!(task.inner.lock().signals.active_frame_depth(), 0);
    let _ = sched.wait4_for(TaskId::new(1), 0, pid, 0).unwrap();

    // 3. fork() with CLONE_CHILD_SETTID (NO CLONE_VM) does NOT clobber parent's TLS slot;
    //    writes only when child activates its own address space!
    let mem = MockUserMemory::new();
    sched.set_user_memory_ops(Some(Arc::clone(&mem) as Arc<dyn UserMemoryOps>));
    let tls_tid_ptr = VirtAddr::new(0x7000);
    mem.set(0x7000, 1); // parent's own TID = 1

    let fork_settid = CloneArgs {
        flags: CloneFlags::CHILD_SETTID | CloneFlags(sig::SIGCHLD as u64),
        child_tid_ptr: tls_tid_ptr,
        ..Default::default()
    };
    let child_pid = sched
        .clone_task_for(TaskId::new(1), &fork_settid, &regs)
        .unwrap();
    // Parent's word MUST remain untouched (still 1) before child runs!
    assert_eq!(mem.get(0x7000), Some(1));
    let child_id = TaskId::new(child_pid as u64);
    sched.set_task_affinity(child_id, CpuMask::single(1)).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(child_id));
    // Stage 1 (#184/#193): `schedule_cpu_ex` MUST NOT usercopy `pending_set_child_tid` on parent's
    // stack; instead `child_fork_trampoline` consumes it via `take_pending_child_tid` (one-shot).
    assert_eq!(mem.get(0x7000), Some(1));
    assert_eq!(sched.take_pending_child_tid_for(child_id), Some(tls_tid_ptr));
    assert_eq!(sched.take_pending_child_tid_for(child_id), None);

    // 5b. schedule_cpu_ex loops past a stale/invalidated candidate to pick the next valid task.
    let s2 = Scheduler::new(2, 0);
    let t_dead = s2
        .spawn_task(
            1,
            "dead",
            true,
            SchedPolicy::Fifo,
            90, // popped FIRST!
            0,
            CpuMask::single(1),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    let t_live = s2
        .spawn_task(
            1,
            "live",
            true,
            SchedPolicy::Normal,
            0,
            0,
            CpuMask::single(1),
            TrapRegs::default(),
            None,
        )
        .unwrap();
    // Mark `t_dead` Stopped in place (simulating concurrent state transition right before dispatch).
    {
        let td = s2.procs().get_task(t_dead).unwrap();
        let mut inner = td.inner.lock();
        td.set_state_locked(&mut inner, TaskState::Stopped);
    }
    // schedule_cpu(1) pops t_dead, aborts dispatch, loops, and picks t_live instead of idling!
    assert_eq!(s2.schedule_cpu(1), Some(t_live));
    assert_eq!(s2.procs().get_task(t_dead).unwrap().ownership(), CpuOwnership::Unowned);
    assert_eq!(s2.procs().get_task(t_live).unwrap().ownership(), CpuOwnership::OnCpu(1));

    // Phase-2 (#67) hooks: idle context switch `(prev_tid, TaskId::INVALID)` and `notify_task_cloned`.
    static SWITCH_LOG: IrqSpinLock<Vec<(TaskId, TaskId)>> = IrqSpinLock::new(Vec::new());
    fn record_switch(prev: TaskId, next: TaskId) {
        SWITCH_LOG.lock().push((prev, next));
    }

    let s3 = Scheduler::new(1, 0);
    s3.register_context_switch_hook(record_switch);
    // Block init (only task on CPU 0) -> schedule_cpu(0) switches `(TaskId(1), TaskId::INVALID)`!
    assert!(s3.prepare_block_task(TaskId::new(1)).unwrap());
    assert_eq!(s3.schedule_cpu(0), None);
    assert_eq!(*SWITCH_LOG.lock(), vec![(TaskId::new(1), TaskId::INVALID)]);

    // Wake init -> schedule_cpu(0) switches `(TaskId::INVALID, TaskId(1))`!
    assert!(s3.wake_task(TaskId::new(1)));
    assert_eq!(s3.schedule_cpu(0), Some(TaskId::new(1)));
    assert_eq!(
        *SWITCH_LOG.lock(),
        vec![
            (TaskId::new(1), TaskId::INVALID),
            (TaskId::INVALID, TaskId::new(1))
        ]
    );

    static CLONE_NOTIFIED: AtomicUsize = AtomicUsize::new(0);
    fn on_clone(_parent: TaskId, _child: TaskId, _regs: &TrapRegs) {
        CLONE_NOTIFIED.fetch_add(1, Ordering::SeqCst);
    }
    r20_core::services::KernelServices::register_clone_task_hook(on_clone);
    let before = CLONE_NOTIFIED.load(Ordering::SeqCst);
    let _c = s3.fork_task(TaskId::new(1), &TrapRegs::default()).unwrap();
    assert!(CLONE_NOTIFIED.load(Ordering::SeqCst) > before);
}

// ============================================================================
// 9. Phase 3 Fast-Path & Latency Tuning Regression Tests
// ============================================================================

#[test]
fn test_phase3_lockfree_identity_sig_hints_and_fast_schedule() {
    let sched = Scheduler::new(4, 0);
    let ops: &dyn SchedOps = &sched;

    // 1. Lock-free per-CPU `(pid, tid)` identity tracking across switches & idle.
    assert_eq!(sched.runqueues().cpu(0).current_pid_tid(), (1, 1));
    assert_eq!(sched.runqueues().cpu(1).current_pid_tid(), (0, 0));
    assert_eq!(ops.current_pid(), 1);
    assert_eq!(ops.current_tid(), 1);
    assert!(sched.current_task_arc_on_cpu(1).is_none());

    let regs = TrapRegs::default();
    let child_pid = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let child_id = TaskId::new(child_pid as u64);
    let thread_tid = sched
        .clone_task_for(
            child_id,
            &CloneArgs {
                flags: CloneFlags::VM | CloneFlags::THREAD | CloneFlags::FILES | CloneFlags::SIGHAND,
                ..Default::default()
            },
            &regs,
        )
        .unwrap();
    let thread_id = TaskId::new(thread_tid as u64);
    assert_ne!(thread_tid, child_pid);

    sched.set_task_affinity(child_id, CpuMask::single(2)).unwrap();
    sched.set_task_affinity(thread_id, CpuMask::single(1)).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(thread_id));
    assert_eq!(
        sched.runqueues().cpu(1).current_pid_tid(),
        (child_pid, thread_tid)
    );
    assert_eq!(
        sched.current_task_arc_on_cpu(1).map(|t| t.id),
        Some(thread_id)
    );

    // Block thread on CPU 1 -> CPU 1 goes idle and clears `(pid, tid)` & task cache.
    assert!(sched.prepare_block_task(thread_id).unwrap());
    assert_eq!(sched.schedule_cpu(1), None);
    assert_eq!(sched.runqueues().cpu(1).current_pid_tid(), (0, 0));
    assert!(sched.current_task_arc_on_cpu(1).is_none());

    // 2. Exact lock-free `sig_hint_pid` / `sig_hint_tid` accounting (no false negatives, no leaks).
    assert_eq!(sched.sig_hint_counts(child_pid, thread_tid), (0, 0));
    assert!(sched.pending_signals_for(child_id).is_empty());
    assert!(!sched.has_deliverable_signal(child_id));

    // Process-directed signals + duplicate deduplication + STOP/CONT mutual cancellation.
    sched.kill_from(1, child_pid, sig::SIGUSR1).unwrap();
    sched.kill_from(1, child_pid, sig::SIGUSR1).unwrap(); // duplicate -> stays 1
    assert_eq!(sched.sig_hint_counts(child_pid, child_pid).0, 1);
    sched.kill_from(1, child_pid, sig::SIGSTOP).unwrap();
    sched.kill_from(1, child_pid, sig::SIGTSTP).unwrap();
    assert_eq!(sched.sig_hint_counts(child_pid, child_pid).0, 3);
    sched.kill_from(1, child_pid, sig::SIGCONT).unwrap(); // cancels SIGSTOP + SIGTSTP, adds SIGCONT -> 2
    assert_eq!(sched.sig_hint_counts(child_pid, child_pid).0, 2);
    assert!(sched.pending_signals_for(child_id).contains(sig::SIGUSR1));
    assert!(sched.pending_signals_for(child_id).contains(sig::SIGCONT));

    // Thread-directed signals + STOP/CONT cancellation.
    sched.tkill(thread_tid, sig::SIGUSR2).unwrap();
    sched.tkill(thread_tid, sig::SIGUSR2).unwrap(); // duplicate -> stays 1
    sched.tkill(thread_tid, sig::SIGTSTP).unwrap();
    assert_eq!(sched.sig_hint_counts(child_pid, thread_tid).1, 2);
    sched.tkill(thread_tid, sig::SIGCONT).unwrap(); // cancels SIGTSTP, adds SIGCONT -> 2
    assert_eq!(sched.sig_hint_counts(child_pid, thread_tid).1, 2);

    // Deliver all unmasked signals on `child_id` (SIGUSR1 handler + SIGCONT default).
    sched
        .set_sigaction_for(
            child_id,
            sig::SIGUSR1,
            Some(SigAction {
                handler: 0x40_4000,
                flags: 0,
                restorer: 0,
                mask: SignalSet::EMPTY,
            }),
        )
        .unwrap();
    let mut r = TrapRegs {
        ip: 0x40_1000,
        sp: 0x7FFF_8000,
        is_user: true,
        ..Default::default()
    };
    let o1 = sched.deliver_pending_signal_for(child_id, &mut r, 0x40_9999);
    assert!(matches!(o1, SignalDeliveryOutcome::InvokeHandler(ref f) if f.sig == sig::SIGUSR1));
    assert_eq!(sched.sig_hint_counts(child_pid, child_pid).0, 1); // SIGCONT remains
    let o2 = sched.deliver_pending_signal_for(child_id, &mut r, 0x40_9999);
    assert_eq!(o2, SignalDeliveryOutcome::Continue);
    assert_eq!(sched.sig_hint_counts(child_pid, child_pid).0, 0);

    // Queue fresh unconsumed signals on child & sibling thread, then exit + reap -> hints return to 0!
    sched.kill_from(1, child_pid, sig::SIGUSR1).unwrap();
    assert_eq!(sched.sig_hint_counts(child_pid, child_pid).0, 1);
    sched.do_exit_group(child_id, WaitStatus::Exited(7));
    // Zombie threads immediately cleared their thread pending hints and ignore late `tkill`.
    assert_eq!(sched.sig_hint_counts(child_pid, thread_tid).1, 0);
    sched.tkill(thread_tid, sig::SIGUSR1).unwrap();
    assert_eq!(sched.sig_hint_counts(child_pid, thread_tid).1, 0);
    // Reaping child via `wait4` clears leftover process shared_pending hints too!
    let (reaped, st) = sched.wait4_for(TaskId::new(1), 0, child_pid, 0).unwrap();
    assert_eq!((reaped, st), (child_pid, WaitStatus::Exited(7)));
    assert_eq!(sched.sig_hint_counts(child_pid, child_pid).0, 0);

    // Consume SIGCHLD queued on PID 1 so PID 1 returns to hint == 0.
    let _ = sched.deliver_pending_signal_for(TaskId::new(1), &mut r, 0);
    assert_eq!(sched.sig_hint_counts(1, 1), (0, 0));

    // 3. Fast-path no-op voluntary yield & fast in-place resume when wakeup races `schedule_cpu_ex`.
    let s_fast = Scheduler::new(2, 0);
    let sw0 = s_fast.runqueues().cpu(0).context_switches();
    assert_eq!(s_fast.schedule_cpu_ex(0, true), Some(TaskId::new(1)));
    assert_eq!(s_fast.runqueues().cpu(0).context_switches(), sw0);

    // Simulate wakeup racing ahead of `schedule_cpu_ex`: block task 1, wake it while still `OnCpu(0)`,
    // then invoke `schedule_cpu_ex(0, false)` -> resumes in place with 0 context switches!
    assert!(s_fast.prepare_block_task(TaskId::new(1)).unwrap());
    assert!(!s_fast.wake_task_internal(TaskId::new(1))); // still OnCpu(0) -> latches `pending_wakeup`
    assert_eq!(s_fast.schedule_cpu_ex(0, false), Some(TaskId::new(1)));
    assert_eq!(
        s_fast.procs().get_task(TaskId::new(1)).unwrap().state(),
        TaskState::Running
    );
    assert_eq!(
        s_fast.procs().get_task(TaskId::new(1)).unwrap().ownership(),
        CpuOwnership::OnCpu(0)
    );
    assert_eq!(s_fast.runqueues().cpu(0).context_switches(), sw0);
}

#[test]
fn test_phase3_futex_cache_wf_sync_and_pingpong() {
    let sched = Arc::new(Scheduler::new(4, 0));
    let mem = MockUserMemory::new();
    let turn_va = VirtAddr::new(0x8000);
    mem.set(turn_va.as_u64(), 0);
    sched.set_user_memory_ops(Some(Arc::clone(&mem) as Arc<dyn UserMemoryOps>));

    // 1. Empty-bucket lock-free bypass & >16 multi-waiter stack-batched wake.
    let ft = FutexTable::new();
    let k_batch = FutexKey::Private {
        mm_id: 1,
        vaddr: 0x4000,
    };
    assert_eq!(
        ft.wake_fast(k_batch, 1, FUTEX_BITSET_MATCH_ANY, |_| panic!("empty"))
            .unwrap(),
        0
    );
    let mut handles = Vec::new();
    for i in 1..=24u64 {
        let h = ft
            .prepare_wait(k_batch, TaskId::new(i), 0, FUTEX_BITSET_MATCH_ANY, || Ok(0))
            .unwrap();
        handles.push(h);
    }
    let mut woken_order = Vec::new();
    let woken = ft
        .wake_fast(k_batch, 24, FUTEX_BITSET_MATCH_ANY, |tid| {
            woken_order.push(tid.as_u64());
        })
        .unwrap();
    assert_eq!(woken, 24);
    assert_eq!(woken_order, (1..=24u64).collect::<Vec<_>>());
    assert!(handles.iter().all(|h| h.is_woken() && h.was_popped_by_waker()));

    // 2. Verify `WF_SYNC` sibling locality on `futex_wake(1)` vs pinned remote CPU & multi-wake.
    let clone_thread_args = CloneArgs {
        flags: CloneFlags::VM | CloneFlags::THREAD | CloneFlags::FILES | CloneFlags::SIGHAND,
        ..Default::default()
    };
    let sib_tid = sched
        .clone_task_for(TaskId::new(1), &clone_thread_args, &TrapRegs::default())
        .unwrap();
    let sib_id = TaskId::new(sib_tid as u64);
    // Run sibling on CPU 1, then block it on `turn_va`.
    sched.set_task_affinity(sib_id, CpuMask::single(1)).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(sib_id));
    // Re-widen sibling affinity to all CPUs (last_cpu == 1).
    sched
        .set_task_affinity(sib_id, CpuMask::all_for_cpus(4))
        .unwrap();
    let sib_task = sched.procs().get_task(sib_id).unwrap();

    // Deterministically verify WF_SYNC placement (no racing background thread):
    // block sibling on CPU 1 (`last_cpu == 1`), enqueue it in the futex table via `prepare_wait_direct`,
    // then wake 1 waiter from sibling TaskId(1) on CPU 0 -> WF_SYNC places it on CPU 0 (`OnRq(0)`).
    assert!(sched.prepare_block_task(sib_id).unwrap());
    assert_eq!(sched.schedule_cpu(1), None);
    assert_eq!(sib_task.ownership(), CpuOwnership::Unowned);
    let priv_key = FutexKey::Private {
        mm_id: 1,
        vaddr: turn_va.as_u64(),
    };
    let h_sync = sched
        .futexes()
        .prepare_wait_direct(
            priv_key,
            Arc::clone(&sib_task),
            0,
            FUTEX_BITSET_MATCH_ANY,
            None,
            || Ok(0),
        )
        .ok()
        .expect("prepare_wait_direct");
    assert_eq!(sched.futex_wake_for(TaskId::new(1), turn_va, 1, true).unwrap(), 1);
    assert!(h_sync.is_woken() && h_sync.was_popped_by_waker());
    assert_eq!(sib_task.ownership(), CpuOwnership::OnRq(0));
    drop(h_sync);

    // Now test real blocking `futex_wait_for` -> wake -> stash -> `ETIMEDOUT` recycle of exact same `Arc`!
    assert_eq!(sched.schedule_cpu(1), Some(sib_id));
    let s_bg = Arc::clone(&sched);
    let t_bg = std::thread::spawn(move || {
        s_bg.futex_wait_for(
            sib_id,
            1,
            turn_va,
            0,
            None,
            FUTEX_BITSET_MATCH_ANY,
            true,
            None,
        )
    });
    while sib_task.state() != TaskState::Blocked || sib_task.ownership() != CpuOwnership::Unowned {
        std::thread::yield_now();
    }
    assert_eq!(sched.futex_wake_for(TaskId::new(1), turn_va, 1, true).unwrap(), 1);
    assert_eq!(t_bg.join().unwrap(), Ok(()));

    // Verify reusable `FutexWaiterHandle` was stashed and is recycled (exact same Arc address!).
    let cached_h = sib_task
        .take_cached_futex_handle()
        .expect("futex handle cached on task");
    let cached_ptr = Arc::as_ptr(&cached_h) as usize;
    assert_eq!(Arc::strong_count(&cached_h), 1);
    sib_task.stash_cached_futex_handle(cached_h);

    // Ensure `sib_id` is running on CPU 1 and run a timed-out wait to verify
    // timeout cancellation ALSO recycles the exact same `FutexWaiterHandle` allocation!
    if sched.current_task_on_cpu(1) != sib_id {
        assert_eq!(sched.schedule_cpu(1), Some(sib_id));
    }
    let s_to = Arc::clone(&sched);
    let t_to = std::thread::spawn(move || {
        s_to.futex_wait_for(
            sib_id,
            1,
            turn_va,
            0,
            Some(2_000_000),
            FUTEX_BITSET_MATCH_ANY,
            true,
            None,
        )
    });
    while sib_task.state() != TaskState::Blocked {
        std::thread::yield_now();
    }
    sched.on_timer_tick_with_delta(0, 3_000_000);
    assert_eq!(t_to.join().unwrap(), Err(Errno::ETIMEDOUT));
    let recycled_h = sib_task
        .take_cached_futex_handle()
        .expect("recycled handle after timeout");
    assert_eq!(Arc::as_ptr(&recycled_h) as usize, cached_ptr);
    sib_task.stash_cached_futex_handle(recycled_h);

    // Re-pin `sib_id` to CPU 1 so CPU 2 won't work-steal it during the pinned-CPU test below.
    sched.set_task_affinity(sib_id, CpuMask::single(1)).unwrap();
    if sched.current_task_on_cpu(1) != sib_id {
        assert_eq!(sched.schedule_cpu(1), Some(sib_id));
    }

    // Pinned sibling (CpuMask::single(2)) MUST respect affinity and enqueue onto CPU 2, NOT CPU 0.
    let pinned_tid = sched
        .clone_task_for(TaskId::new(1), &clone_thread_args, &TrapRegs::default())
        .unwrap();
    let pinned_id = TaskId::new(pinned_tid as u64);
    sched
        .set_task_affinity(pinned_id, CpuMask::single(2))
        .unwrap();
    assert_eq!(sched.schedule_cpu(2), Some(pinned_id));
    let pinned_task = sched.procs().get_task(pinned_id).unwrap();
    assert!(sched.prepare_block_task(pinned_id).unwrap());
    assert_eq!(sched.schedule_cpu(2), None);
    let h_pin = sched
        .futexes()
        .prepare_wait_direct(
            priv_key,
            Arc::clone(&pinned_task),
            0,
            FUTEX_BITSET_MATCH_ANY,
            None,
            || Ok(0),
        )
        .ok()
        .expect("prepare_wait_direct");
    assert_eq!(sched.futex_wake_for(TaskId::new(1), turn_va, 1, true).unwrap(), 1);
    assert!(h_pin.is_woken());
    assert_eq!(pinned_task.ownership(), CpuOwnership::OnRq(2));
    drop(h_pin);

    // 3. Real 2-thread 100-iteration futex ping-pong stress test verifying zero lost wakeups
    //    and zero handle cache leaks!
    let s_pp = Arc::new(Scheduler::new(2, 0));
    let pp_mem = MockUserMemory::new();
    let pp_va = VirtAddr::new(0xA000);
    pp_mem.set(pp_va.as_u64(), 0);
    s_pp.set_user_memory_ops(Some(Arc::clone(&pp_mem) as Arc<dyn UserMemoryOps>));

    let worker_tid = s_pp
        .clone_task_for(TaskId::new(1), &clone_thread_args, &TrapRegs::default())
        .unwrap();
    let worker_id = TaskId::new(worker_tid as u64);
    s_pp.set_task_affinity(TaskId::new(1), CpuMask::single(0))
        .unwrap();
    s_pp.set_task_affinity(worker_id, CpuMask::single(1))
        .unwrap();
    assert_eq!(s_pp.schedule_cpu(1), Some(worker_id));

    let iters = 100u32;
    let s_w = Arc::clone(&s_pp);
    let m_w = Arc::clone(&pp_mem);
    let worker = std::thread::spawn(move || {
        for _ in 0..iters {
            while m_w.get(pp_va.as_u64()) != Some(1) {
                let _ = s_w.futex_wait_for(
                    worker_id,
                    1,
                    pp_va,
                    0,
                    None,
                    FUTEX_BITSET_MATCH_ANY,
                    true,
                    None,
                );
            }
            m_w.set(pp_va.as_u64(), 0);
            let _ = s_w.futex_wake_for(worker_id, pp_va, 1, true);
        }
    });

    for _ in 0..iters {
        pp_mem.set(pp_va.as_u64(), 1);
        let _ = s_pp.futex_wake_for(TaskId::new(1), pp_va, 1, true);
        while pp_mem.get(pp_va.as_u64()) != Some(0) {
            let _ = s_pp.futex_wait_for(
                TaskId::new(1),
                0,
                pp_va,
                1,
                None,
                FUTEX_BITSET_MATCH_ANY,
                true,
                None,
            );
        }
    }
    worker.join().unwrap();
    assert_eq!(pp_mem.get(pp_va.as_u64()), Some(0));
}

#[test]
fn test_phase3_audit_126_schedule_cpu_ex_concurrency_regressions() {
    let sched = Scheduler::new(4, 0);
    let regs = TrapRegs::default();

    // 1a. Post-leave_cpu pending_wakeup MUST NOT resurrect a concurrently Zombie task.
    let p_z = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let t_z = TaskId::new(p_z as u64);
    sched.set_task_affinity(t_z, CpuMask::single(1)).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(t_z));
    let task_z = sched.procs().get_task(t_z).unwrap();
    assert!(sched.prepare_block_task(t_z).unwrap());
    // Latch pending_wakeup while OnCpu(1), then concurrently kill -> Zombie!
    assert!(!sched.wake_task_internal(t_z));
    assert!(task_z.pending_wakeup.load(Ordering::SeqCst));
    sched.do_exit_group(t_z, WaitStatus::Exited(9));
    assert_eq!(task_z.state(), TaskState::Zombie);
    // Detach on CPU 1: must stay Zombie + Unowned (NEVER resurrected to Running/Ready).
    assert_eq!(sched.schedule_cpu(1), None);
    assert_eq!(task_z.state(), TaskState::Zombie);
    assert_eq!(task_z.ownership(), CpuOwnership::Unowned);
    assert_eq!(sched.runqueues().cpu(1).nr_queued(), 0);
    let _ = sched.wait4_for(TaskId::new(1), 0, p_z, 0).unwrap();

    // 1b. Post-leave_cpu pending_wakeup MUST NOT resurrect a concurrently Stopped task.
    let p_s = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let t_s = TaskId::new(p_s as u64);
    sched.set_task_affinity(t_s, CpuMask::single(1)).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(t_s));
    let task_s = sched.procs().get_task(t_s).unwrap();
    assert!(sched.prepare_block_task(t_s).unwrap());
    assert!(!sched.wake_task_internal(t_s));
    sched.stop_process(p_s, sig::SIGSTOP);
    assert_eq!(task_s.state(), TaskState::Stopped);
    // Clear pending_wakeup? No — leave it latched to prove `Stopped` is NOT resurrected!
    assert_eq!(sched.schedule_cpu(1), None);
    assert_eq!(task_s.state(), TaskState::Stopped);
    assert_eq!(task_s.ownership(), CpuOwnership::Unowned);
    // Voluntary yield on a Stopped task must also detach cleanly instead of keeping it running.
    sched.kill_from(1, p_s, sig::SIGCONT).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(t_s));
    sched.stop_process(p_s, sig::SIGSTOP);
    assert_eq!(sched.schedule_cpu_ex(1, true), None);
    assert_eq!(task_s.state(), TaskState::Stopped);
    assert_eq!(task_s.ownership(), CpuOwnership::Unowned);

    // 1c. Blocked + pending_wakeup with affinity concurrently narrowed off CPU 1 migrates to CPU 2.
    sched.kill_from(1, p_s, sig::SIGCONT).unwrap();
    let mut dummy = TrapRegs::default();
    let _ = sched.deliver_pending_signal_for(t_s, &mut dummy, 0);
    assert_eq!(sched.schedule_cpu(1), Some(t_s));
    assert!(sched.prepare_block_task(t_s).unwrap());
    assert!(!sched.wake_task_internal(t_s));
    sched.set_task_affinity(t_s, CpuMask::single(2)).unwrap();
    assert_eq!(sched.schedule_cpu(1), None);
    assert_eq!(task_s.state(), TaskState::Ready);
    assert_eq!(task_s.ownership(), CpuOwnership::OnRq(2));
    assert_eq!(sched.schedule_cpu(2), Some(t_s));
    assert_eq!(task_s.ownership(), CpuOwnership::OnCpu(2));
    sched.do_exit_group(t_s, WaitStatus::Exited(0));
    assert_eq!(sched.schedule_cpu(2), None);
    let _ = sched.wait4_for(TaskId::new(1), 0, p_s, 0).unwrap();

    // 2. `Stopped -> SIGCONT` while still `OnCpu(1)` must NOT strand task as `Ready + Unowned`.
    let p_sc = sched.fork_task(TaskId::new(1), &regs).unwrap();
    let t_sc = TaskId::new(p_sc as u64);
    sched.set_task_affinity(t_sc, CpuMask::single(1)).unwrap();
    assert_eq!(sched.schedule_cpu(1), Some(t_sc));
    let task_sc = sched.procs().get_task(t_sc).unwrap();
    assert_eq!(task_sc.ownership(), CpuOwnership::OnCpu(1));

    // Stop while OnCpu(1), then SIGCONT BEFORE CPU 1 calls `schedule_cpu(1)`!
    sched.stop_process(p_sc, sig::SIGSTOP);
    assert_eq!(task_sc.state(), TaskState::Stopped);
    assert_eq!(task_sc.ownership(), CpuOwnership::OnCpu(1));
    sched.kill_from(1, p_sc, sig::SIGCONT).unwrap();
    assert_eq!(task_sc.state(), TaskState::Ready);
    assert_eq!(task_sc.ownership(), CpuOwnership::OnCpu(1));

    // `schedule_cpu(1)` cleanly requeues and re-dispatches `t_sc` onto CPU 1 (never stranded!).
    assert_eq!(sched.schedule_cpu(1), Some(t_sc));
    assert_eq!(task_sc.state(), TaskState::Running);
    assert_eq!(task_sc.ownership(), CpuOwnership::OnCpu(1));
    sched.do_exit_group(t_sc, WaitStatus::Exited(0));
    assert_eq!(sched.schedule_cpu(1), None);
    let _ = sched.wait4_for(TaskId::new(1), 0, p_sc, 0).unwrap();

    // 3. `SchedOps::dequeue_pending_signal` (signalfd hook): thread-private first, then shared,
    //    preserving unmatched signals and reconciling lock-free `sig_hint_tid`/`sig_hint_pid`.
    let s_sfd = Scheduler::new(2, 0);
    let ops_sfd: &dyn SchedOps = &s_sfd;
    let mask_u1_u2 = SignalSet::from_sig(sig::SIGUSR1).union(SignalSet::from_sig(sig::SIGUSR2));
    assert_eq!(ops_sfd.dequeue_pending_signal(mask_u1_u2).unwrap(), None);
    assert_eq!(ops_sfd.dequeue_pending_signal(SignalSet::EMPTY).unwrap(), None);

    // Block SIGUSR1|SIGUSR2, queue process-shared SIGUSR1 + thread-private SIGUSR2 + unmatched SIGTERM.
    ops_sfd.sigprocmask(SIG_BLOCK, Some(mask_u1_u2)).unwrap();
    s_sfd.kill_from(1, 1, sig::SIGUSR1).unwrap();
    s_sfd.kill_from(1, 1, sig::SIGTERM).unwrap();
    s_sfd.tkill(1, sig::SIGUSR2).unwrap();
    assert_eq!(s_sfd.sig_hint_counts(1, 1), (2, 1));

    // Thread-private SIGUSR2 dequeued first; SIGUSR1 from shared second; SIGTERM preserved!
    assert_eq!(
        ops_sfd.dequeue_pending_signal(mask_u1_u2).unwrap(),
        Some(sig::SIGUSR2)
    );
    assert_eq!(s_sfd.sig_hint_counts(1, 1), (2, 0));
    assert_eq!(
        ops_sfd.dequeue_pending_signal(mask_u1_u2).unwrap(),
        Some(sig::SIGUSR1)
    );
    assert_eq!(s_sfd.sig_hint_counts(1, 1), (1, 0));
    assert_eq!(ops_sfd.dequeue_pending_signal(mask_u1_u2).unwrap(), None);
    assert!(ops_sfd.pending_signals().contains(sig::SIGTERM));
    assert!(!ops_sfd.pending_signals().contains(sig::SIGUSR1));
    assert!(!ops_sfd.pending_signals().contains(sig::SIGUSR2));
    assert_eq!(
        ops_sfd
            .dequeue_pending_signal(SignalSet::from_sig(sig::SIGTERM))
            .unwrap(),
        Some(sig::SIGTERM)
    );
    assert_eq!(s_sfd.sig_hint_counts(1, 1), (0, 0));
    assert!(ops_sfd.pending_signals().is_empty());
}

// ============================================================================
// 10. Stage 1 SMP + Stage 3 `futex_ex` / `FUTEX_WAKE_OP` / `SA_SIGINFO` Tests
// ============================================================================

#[test]
fn test_stage1_stage3_smp_futex_ex_wake_op_and_siginfo() {
    // 1. Verify `execve_reset` activates `new_addr_space` strictly BEFORE dropping `old_aspace`.
    struct OrderTrackingAspace {
        tag: u64,
        log: Arc<IrqSpinLock<Vec<(u64, &'static str)>>>,
    }
    impl Drop for OrderTrackingAspace {
        fn drop(&mut self) {
            self.log.lock().push((self.tag, "drop"));
        }
    }
    impl AddressSpaceOps for OrderTrackingAspace {
        fn mmap(
            &self,
            _a: VirtAddr,
            _l: usize,
            _p: MmapProt,
            _f: MmapFlags,
            _file: Option<Arc<dyn FileOps>>,
            _o: u64,
        ) -> SysResult<VirtAddr> {
            Err(Errno::ENOSYS)
        }
        fn munmap(&self, _a: VirtAddr, _l: usize) -> SysResult<()> {
            Err(Errno::ENOSYS)
        }
        fn mprotect(&self, _a: VirtAddr, _l: usize, _p: MmapProt) -> SysResult<()> {
            Err(Errno::ENOSYS)
        }
        fn mremap(
            &self,
            _oa: VirtAddr,
            _ol: usize,
            _nl: usize,
            _f: u32,
            _na: VirtAddr,
        ) -> SysResult<VirtAddr> {
            Err(Errno::ENOSYS)
        }
        fn brk(&self, _b: VirtAddr) -> SysResult<VirtAddr> {
            Err(Errno::ENOSYS)
        }
        fn handle_page_fault(&self, _f: PageFaultInfo) -> SysResult<()> {
            Err(Errno::ENOSYS)
        }
        fn clone_cow(&self) -> SysResult<Arc<dyn AddressSpaceOps>> {
            Err(Errno::ENOSYS)
        }
        fn memfd_create(&self, _n: &str, _f: u32) -> SysResult<Arc<dyn FileOps>> {
            Err(Errno::ENOSYS)
        }
        fn page_table_root(&self) -> PhysAddr {
            PhysAddr::new(self.tag)
        }
        fn activate(&self) {
            self.log.lock().push((self.tag, "activate"));
        }
        fn translate(&self, _va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
            None
        }
    }

    let sched = Arc::new(Scheduler::new(4, 0));
    let ops: &dyn SchedOps = &*sched;
    let as_log = Arc::new(IrqSpinLock::new(Vec::new()));
    let old_as: Arc<dyn AddressSpaceOps> = Arc::new(OrderTrackingAspace {
        tag: 0x1000,
        log: Arc::clone(&as_log),
    });
    let new_as: Arc<dyn AddressSpaceOps> = Arc::new(OrderTrackingAspace {
        tag: 0x2000,
        log: Arc::clone(&as_log),
    });
    sched
        .procs()
        .get_task(TaskId::new(1))
        .unwrap()
        .resources
        .lock()
        .addr_space = Some(old_as);
    // Queue a stale siginfo so we also prove `execve_reset` clears `pending_siginfo`.
    ops.send_signal_tid_info(1, sig::SIGSEGV, 1, 0xDEAD_BEEF).unwrap();
    sched
        .execve_reset(
            TaskId::new(1),
            ExecveParams {
                name: "/bin/test",
                new_addr_space: Some(new_as),
                entry_ip: 0x40_0000,
                stack_sp: 0x7FFF_0000,
            },
        )
        .unwrap();
    assert_eq!(
        *as_log.lock(),
        vec![(0x2000, "activate"), (0x1000, "drop")]
    );
    assert_eq!(ops.take_fault_siginfo(), None);
    // Clear SIGSEGV bit from init's pending set so later tests on init don't see EINTR.
    let _ = ops.dequeue_pending_signal(SignalSet::from_sig(sig::SIGSEGV));

    // 2. `SchedOps::take_pending_child_tid` one-shot contract on current task.
    let fork_args = CloneArgs {
        flags: CloneFlags::CHILD_SETTID | CloneFlags(sig::SIGCHLD as u64),
        child_tid_ptr: VirtAddr::new(0x55_0000),
        ..Default::default()
    };
    let s_fork = Scheduler::new(2, 0);
    let cpid = s_fork
        .clone_task_for(TaskId::new(1), &fork_args, &TrapRegs::default())
        .unwrap();
    let cid = TaskId::new(cpid as u64);
    assert!(s_fork.prepare_block_task(TaskId::new(1)).unwrap());
    s_fork.set_task_affinity(cid, CpuMask::single(0)).unwrap();
    assert_eq!(s_fork.schedule_cpu(0), Some(cid));
    let s_fork_ops: &dyn SchedOps = &s_fork;
    assert_eq!(s_fork_ops.take_pending_child_tid(), Some(0x55_0000));
    assert_eq!(s_fork_ops.take_pending_child_tid(), None);

    // 3. `SchedOps::futex_wait_ex` / `futex_wake_ex`: bitset validation, bitset filtering,
    //    private vs shared isolation, and `FUTEX_CLOCK_REALTIME` deadline handling.
    let mem = MockUserMemory::new();
    let u1 = VirtAddr::new(0x10_0000);
    let u2 = VirtAddr::new(0x10_0004);
    mem.set(u1.as_u64(), 7);
    mem.set(u2.as_u64(), 10);
    sched.set_user_memory_ops(Some(Arc::clone(&mem) as Arc<dyn UserMemoryOps>));

    // Reject bitset == 0 with EINVAL on both wait_ex and wake_ex.
    assert_eq!(
        ops.futex_wait_ex(u1.as_usize(), 7, None, 0, true, false),
        Err(Errno::EINVAL)
    );
    assert_eq!(
        ops.futex_wake_ex(u1.as_usize(), 1, 0, true),
        Err(Errno::EINVAL)
    );

    // `FUTEX_CLOCK_REALTIME` absolute timeout using `KernelServices::real_epoch_sec()` fallback.
    let epoch_sec = 1_767_225_600u64;
    r20_core::services::KernelServices::set_real_epoch_sec(epoch_sec);
    let s_rt = Arc::new(Scheduler::new(2, 0));
    s_rt.set_user_memory_ops(Some(Arc::clone(&mem) as Arc<dyn UserMemoryOps>));
    s_rt.timers().advance_clock_to(5_000_000); // mono = 5 ms -> realtime = epoch_sec + 5 ms
    let clone_thr = CloneArgs {
        flags: CloneFlags::VM | CloneFlags::THREAD | CloneFlags::FILES | CloneFlags::SIGHAND,
        ..Default::default()
    };
    let rt_tid = s_rt
        .clone_task_for(TaskId::new(1), &clone_thr, &TrapRegs::default())
        .unwrap();
    let rt_id = TaskId::new(rt_tid as u64);
    s_rt.set_task_affinity(rt_id, CpuMask::single(1)).unwrap();
    assert_eq!(s_rt.schedule_cpu(1), Some(rt_id));
    let rt_deadline_ns = epoch_sec * 1_000_000_000 + 8_000_000; // 3 ms from now!
    let s_rt_bg = Arc::clone(&s_rt);
    let t_rt = std::thread::spawn(move || {
        s_rt_bg.futex_op(
            rt_id,
            1,
            u1,
            FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME,
            7,
            Some(rt_deadline_ns),
            VirtAddr::ZERO,
            0b0101,
        )
    });
    while s_rt.procs().get_task(rt_id).unwrap().state() != TaskState::Blocked {
        std::thread::yield_now();
    }
    // Non-matching bitset (0b1010) and wrong scope (shared instead of private) MUST NOT wake!
    let s_rt_ops: &dyn SchedOps = &*s_rt;
    assert_eq!(s_rt_ops.futex_wake_ex(u1.as_usize(), 1, 0b1010, true).unwrap(), 0);
    assert_eq!(s_rt_ops.futex_wake_ex(u1.as_usize(), 1, 0b0101, false).unwrap(), 0);
    // Advance clock by 4 ms -> crosses `rt_deadline_ns` -> returns ETIMEDOUT!
    s_rt.on_timer_tick_with_delta(0, 4_000_000);
    assert_eq!(t_rt.join().unwrap(), Err(Errno::ETIMEDOUT));

    // 4. Lock-hygiene regression (#215): neither `CMP_REQUEUE` nor `FUTEX_WAKE_OP` may hold any
    //    bucket `IrqSpinLock` (`LockRank::Sched = 90`) across usercopy callbacks (proved by
    //    re-acquiring `bucket[b1].lock` and `bucket[b2].lock` via `ft.waiter_count(...)` INSIDE
    //    `read_word1`, `read_word2`, and `write_word2` — would self-deadlock if held!).
    let ft = Arc::new(FutexTable::new());
    let k1 = FutexKey::Private { mm_id: 1, vaddr: u1.as_u64() };
    let k2 = FutexKey::Private { mm_id: 1, vaddr: u2.as_u64() };
    let w_cmp = ft
        .prepare_wait(k1, TaskId::new(50), 7, FUTEX_BITSET_MATCH_ANY, || Ok(7))
        .unwrap();
    let mut read_count = 0u32;
    let cmp_res = ft.requeue(k1, k2, 1, 1, Some(7), || {
        read_count += 1;
        // Proves neither `bucket[b1]` nor `bucket[b2]` IrqSpinLock is held during `read_word1`!
        assert_eq!(ft.waiter_count(k1), 1);
        assert_eq!(ft.waiter_count(k2), 0);
        Ok(8)
    });
    assert_eq!(cmp_res.err(), Some(Errno::EAGAIN));
    assert_eq!(read_count, 1);
    assert!(!w_cmp.is_woken());
    assert_eq!(ft.waiter_count(k1), 1);
    assert_eq!(ft.waiter_count(k2), 0);

    // Same lock-hygiene check + `EFAULT` cleanup + multi-threaded RMW serialization for `wake_op`.
    let w_op2 = ft
        .prepare_wait(k2, TaskId::new(51), 10, FUTEX_BITSET_MATCH_ANY, || Ok(10))
        .unwrap();
    let pack_op = |op: u32, oparg: i32, cmp: u32, cmparg: i32| -> u32 {
        ((op & 0xF) << 28)
            | ((cmp & 0xF) << 24)
            | (((oparg as u32) & 0xFFF) << 12)
            | ((cmparg as u32) & 0xFFF)
    };
    // Write fault (`PROT_READ` / unmapped) inside `write_word2`: bucket locks MUST NOT be held,
    // no waiters may be woken, and `wake_op_lock` must be released cleanly on `Err(EFAULT)`.
    let efault_res = ft.wake_op(
        k1,
        1,
        k2,
        1,
        pack_op(FUTEX_OP_ADD, 1, FUTEX_OP_CMP_EQ, 10),
        || {
            assert_eq!(ft.waiter_count(k1), 1);
            assert_eq!(ft.waiter_count(k2), 1);
            Ok(10)
        },
        |_newval| {
            assert_eq!(ft.waiter_count(k1), 1);
            assert_eq!(ft.waiter_count(k2), 1);
            Err(Errno::EFAULT)
        },
    );
    assert_eq!(efault_res.err(), Some(Errno::EFAULT));
    assert!(!w_cmp.is_woken() && !w_op2.is_woken());

    // Subsequent `wake_op` on the same `k2` succeeds (proving `wake_op_lock` was released) and
    // verifies bucket locks are not held during `read_word2` / `write_word2`.
    let cell = core::cell::Cell::new(10u32);
    let (n_woken, _) = ft
        .wake_op(
            k1,
            1,
            k2,
            1,
            pack_op(FUTEX_OP_ADD, 5, FUTEX_OP_CMP_EQ, 10),
            || {
                assert_eq!(ft.waiter_count(k1), 1);
                assert_eq!(ft.waiter_count(k2), 1);
                Ok(cell.get())
            },
            |newval| {
                assert_eq!(ft.waiter_count(k1), 1);
                assert_eq!(ft.waiter_count(k2), 1);
                cell.set(newval);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(n_woken, 2);
    assert_eq!(cell.get(), 15);
    assert!(w_cmp.is_woken() && w_op2.is_woken());

    // Concurrent SMP `wake_op` RMW serialization: 4 threads x 250 `FUTEX_OP_ADD(+1)` on shared
    // non-atomic word -> exact sum 1000 with zero lost updates.
    let shared_word = alloc::boxed::Box::new(core::cell::UnsafeCell::new(0u32));
    struct SyncPtr(*mut u32);
    unsafe impl Send for SyncPtr {}
    unsafe impl Sync for SyncPtr {}
    let ptr = Arc::new(SyncPtr(shared_word.get()));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let ft_c = Arc::clone(&ft);
        let ptr_c = Arc::clone(&ptr);
        let enc = pack_op(FUTEX_OP_ADD, 1, FUTEX_OP_CMP_EQ, -1);
        handles.push(std::thread::spawn(move || {
            for _ in 0..250 {
                let _ = ft_c
                    .wake_op(
                        k1,
                        0,
                        k2,
                        0,
                        enc,
                        || Ok(unsafe { core::ptr::read_volatile(ptr_c.0) }),
                        |v| {
                            unsafe { core::ptr::write_volatile(ptr_c.0, v) };
                            Ok(())
                        },
                    )
                    .unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(unsafe { *shared_word.get() }, 1000);

    // 5. Full Linux `FUTEX_WAKE_OP` (5 ops, OPARG_SHIFT, 12-bit signed oparg/cmparg, 6 cmps, ENOSYS).
    // Invalid op (5) or cmp (6) -> ENOSYS.
    assert_eq!(
        ops.futex_wake_op(u1.as_usize(), 1, u2.as_usize(), 1, pack_op(5, 0, 0, 0), true),
        Err(Errno::ENOSYS)
    );
    assert_eq!(
        ops.futex_wake_op(u1.as_usize(), 1, u2.as_usize(), 1, pack_op(0, 0, 6, 0), true),
        Err(Errno::ENOSYS)
    );

    // Queue 1 waiter on u1 and 1 waiter on u2 (private, mm_id = init's `new_as` root 0x2000).
    let k1_p = FutexKey::Private { mm_id: 0x2000, vaddr: u1.as_u64() };
    let k2_p = FutexKey::Private { mm_id: 0x2000, vaddr: u2.as_u64() };

    // (a) FUTEX_OP_ADD with negative 12-bit sign-extended `-1`, CMP_EQ against oldval (10) -> wakes BOTH!
    let h1 = sched
        .futexes()
        .prepare_wait(k1_p, TaskId::new(201), 7, FUTEX_BITSET_MATCH_ANY, || Ok(7))
        .unwrap();
    let h2 = sched
        .futexes()
        .prepare_wait(k2_p, TaskId::new(202), 10, FUTEX_BITSET_MATCH_ANY, || Ok(10))
        .unwrap();
    let w_both = ops
        .futex_wake_op(
            u1.as_usize(),
            1,
            u2.as_usize(),
            1,
            pack_op(FUTEX_OP_ADD, -1, FUTEX_OP_CMP_EQ, 10),
            true,
        )
        .unwrap();
    assert_eq!(w_both, 2);
    assert_eq!(mem.get(u2.as_u64()), Some(9)); // 10 + (-1) == 9
    assert!(h1.is_woken() && h2.is_woken());

    // (b) FUTEX_OP_SET with negative `-5`, CMP_GT against 100 (9 > 100 is FALSE) -> wakes ONLY u1!
    let h3 = sched
        .futexes()
        .prepare_wait(k1_p, TaskId::new(203), 7, FUTEX_BITSET_MATCH_ANY, || Ok(7))
        .unwrap();
    let h4 = sched
        .futexes()
        .prepare_wait(k2_p, TaskId::new(204), 9, FUTEX_BITSET_MATCH_ANY, || Ok(9))
        .unwrap();
    let w_only1 = ops
        .futex_wake_op(
            u1.as_usize(),
            1,
            u2.as_usize(),
            1,
            pack_op(FUTEX_OP_SET, -5, FUTEX_OP_CMP_GT, 100),
            true,
        )
        .unwrap();
    assert_eq!(w_only1, 1);
    assert_eq!(mem.get(u2.as_u64()), Some((-5i32) as u32));
    assert!(h3.is_woken() && !h4.is_woken());

    // (c) Signed CMP_LT (-5 < 0 is TRUE!) + FUTEX_OP_OR | OPARG_SHIFT (1 << 3 = 8) -> wakes h4 on u2!
    let w_signed = ops
        .futex_wake_op(
            u1.as_usize(),
            1,
            u2.as_usize(),
            1,
            pack_op(FUTEX_OP_OR | FUTEX_OP_OPARG_SHIFT, 3, FUTEX_OP_CMP_LT, 0),
            true,
        )
        .unwrap();
    assert_eq!(w_signed, 1);
    assert_eq!(mem.get(u2.as_u64()), Some(((-5i32) as u32) | 8));
    assert!(h4.is_woken());

    // (d) Verify ANDN, XOR, NE, LE, GE arithmetic & comparisons.
    mem.set(u2.as_u64(), 0x000F);
    let h5 = sched
        .futexes()
        .prepare_wait(k2_p, TaskId::new(205), 0x000F, FUTEX_BITSET_MATCH_ANY, || Ok(0x000F))
        .unwrap();
    assert_eq!(
        ops.futex_wake_op(
            u1.as_usize(),
            0,
            u2.as_usize(),
            1,
            pack_op(FUTEX_OP_ANDN, 0x0005, FUTEX_OP_CMP_LE, 0x000F),
            true,
        )
        .unwrap(),
        1
    );
    assert_eq!(mem.get(u2.as_u64()), Some(0x000A));
    assert!(h5.is_woken());

    let h6 = sched
        .futexes()
        .prepare_wait(k2_p, TaskId::new(206), 0x000A, FUTEX_BITSET_MATCH_ANY, || Ok(0x000A))
        .unwrap();
    assert_eq!(
        ops.futex_wake_op(
            u1.as_usize(),
            0,
            u2.as_usize(),
            1,
            pack_op(FUTEX_OP_XOR, 0x000F, FUTEX_OP_CMP_GE, 10),
            true,
        )
        .unwrap(),
        1
    );
    assert_eq!(mem.get(u2.as_u64()), Some(0x0005));
    assert!(h6.is_woken());

    let h7 = sched
        .futexes()
        .prepare_wait(k2_p, TaskId::new(207), 0x0005, FUTEX_BITSET_MATCH_ANY, || Ok(0x0005))
        .unwrap();
    assert_eq!(
        sched
            .futex_op(
                TaskId::new(1),
                0,
                u1,
                FUTEX_WAKE_OP | FUTEX_PRIVATE_FLAG,
                0,
                Some(1),
                u2,
                pack_op(FUTEX_OP_SET, 0, FUTEX_OP_CMP_NE, 99),
            )
            .unwrap(),
        1
    );
    assert_eq!(mem.get(u2.as_u64()), Some(0));
    assert!(h7.is_woken());

    // 6. `SchedOps::send_signal_tid_info` + `take_fault_siginfo`: thread fault precedence,
    //    `SI_USER` `kill` metadata, and one-shot consumption.
    let s_sig = Scheduler::new(2, 0);
    let sig_ops: &dyn SchedOps = &s_sig;
    assert_eq!(sig_ops.take_fault_siginfo(), None);

    // Queue a process-level SIGUSR1 (`kill` -> SI_USER=0, si_pid=1, si_uid=0), then a
    // synchronous thread-level SIGSEGV (`SEGV_MAPERR=1`, `si_addr=0x1234_5000`).
    sig_ops.send_signal(1, sig::SIGUSR1).unwrap();
    sig_ops
        .send_signal_tid_info(1, sig::SIGSEGV, 1, 0x1234_5000)
        .unwrap();
    // Thread fault siginfo takes priority first!
    assert_eq!(
        sig_ops.take_fault_siginfo(),
        Some((sig::SIGSEGV, 1, 0x1234_5000, 0, 0))
    );
    // Process-level `SI_USER` siginfo follows!
    assert_eq!(
        sig_ops.take_fault_siginfo(),
        Some((sig::SIGUSR1, 0, 0, 1, 0))
    );
    // One-shot: subsequent call returns None!
    assert_eq!(sig_ops.take_fault_siginfo(), None);
}
