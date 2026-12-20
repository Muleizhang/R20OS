//! Min-heap high-resolution timer wheel for `nanosleep`, `clock_nanosleep`,
//! futex timeouts, and `poll`/`epoll` timeouts.

use alloc::collections::{BTreeMap, BinaryHeap};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::{Ordering as CmpOrdering, Reverse};
use core::sync::atomic::{AtomicU64, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::sched_iface::TaskId;
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, WaitQueue};
use r20_core::time::{ClockId, Timespec, NSEC_PER_SEC};

/// `clock_nanosleep` flag indicating an absolute deadline rather than a relative duration.
pub const TIMER_ABSTIME: u32 = 1;

/// Default tick period in nanoseconds (1 ms = 1000 Hz) when advancing virtual/fallback clocks.
pub const DEFAULT_TICK_NS: u64 = 1_000_000;

/// Minimum hardware one-shot timer programming interval (1 us) to avoid timer storms.
const MIN_HW_TIMER_DELTA_NS: u64 = 1_000;

/// Unique monotonic identifier for a scheduled timer entry.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TimerId(pub u64);

impl TimerId {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Action executed after a timer deadline expires (always invoked outside timer wheel locks).
#[derive(Clone)]
pub enum TimerAction {
    /// Wake a sleeping or timed-out task.
    WakeTask(TaskId),
    /// Wake all waiters on a [`WaitQueue`] (e.g., `poll`/`epoll`/timerfd).
    WakeQueue(Arc<WaitQueue>),
    /// Invoke a lightweight kernel callback with an opaque argument.
    Callback(fn(u64), u64),
}

impl core::fmt::Debug for TimerAction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WakeTask(tid) => f.debug_tuple("WakeTask").field(tid).finish(),
            Self::WakeQueue(_) => f.write_str("WakeQueue(..)"),
            Self::Callback(_, arg) => f.debug_tuple("Callback").field(arg).finish(),
        }
    }
}

struct TimerNode {
    deadline_ns: u64,
    id: TimerId,
    action: TimerAction,
}

impl Eq for TimerNode {}

impl PartialEq for TimerNode {
    fn eq(&self, other: &Self) -> bool {
        self.deadline_ns == other.deadline_ns && self.id == other.id
    }
}

impl Ord for TimerNode {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.deadline_ns
            .cmp(&other.deadline_ns)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for TimerNode {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

struct TimerWheelInner {
    heap: BinaryHeap<Reverse<TimerNode>>,
    /// Active (non-cancelled, non-expired) timers mapped to their expiration deadlines.
    active: BTreeMap<TimerId, u64>,
}

impl TimerWheelInner {
    const fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            active: BTreeMap::new(),
        }
    }

    fn discard_cancelled_top(&mut self) {
        while let Some(Reverse(top)) = self.heap.peek() {
            if self.active.contains_key(&top.id) {
                break;
            }
            self.heap.pop();
        }
    }

    fn maybe_compact(&mut self) {
        if self.heap.len() > self.active.len().saturating_mul(4).saturating_add(64) {
            let old = core::mem::take(&mut self.heap);
            for item in old.into_vec() {
                if self.active.contains_key(&item.0.id) {
                    self.heap.push(item);
                }
            }
        }
    }
}

/// High-resolution min-heap timer wheel supporting `O(log n)` scheduling, cancellation,
/// deadline peeking, and lock-free monotonic clock queries.
pub struct TimerWheel {
    next_id: AtomicU64,
    mono_ns: AtomicU64,
    realtime_offset_ns: AtomicU64,
    max_hw_tick_ns: AtomicU64,
    inner: IrqSpinLock<TimerWheelInner>,
}

impl Default for TimerWheel {
    fn default() -> Self {
        Self::new()
    }
}

impl TimerWheel {
    pub const fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            mono_ns: AtomicU64::new(0),
            realtime_offset_ns: AtomicU64::new(0),
            max_hw_tick_ns: AtomicU64::new(2_000_000),
            inner: IrqSpinLock::with_rank(TimerWheelInner::new(), LockRank::Sched),
        }
    }

    /// Configure the upper bound for hardware one-shot timer programming so long
    /// timer-wheel deadlines never lengthen the OS scheduler tick interval.
    #[inline]
    pub fn set_max_hw_tick_ns(&self, ns: u64) {
        self.max_hw_tick_ns
            .store(ns.max(MIN_HW_TIMER_DELTA_NS), Ordering::Release);
    }

    /// Set the offset between `CLOCK_MONOTONIC` and `CLOCK_REALTIME` (nanoseconds since epoch).
    #[inline]
    pub fn set_realtime_offset_ns(&self, offset_ns: u64) {
        self.realtime_offset_ns.store(offset_ns, Ordering::Release);
    }

    /// Explicitly advance the monotonic clock to at least `new_now_ns` (useful for ticks & tests).
    #[inline]
    pub fn advance_clock_to(&self, new_now_ns: u64) -> u64 {
        let mut cur = self.mono_ns.load(Ordering::Acquire);
        loop {
            if new_now_ns <= cur {
                return cur;
            }
            match self.mono_ns.compare_exchange_weak(
                cur,
                new_now_ns,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return new_now_ns,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Advance the monotonic clock by `delta_ns` nanoseconds and return the new timestamp.
    #[inline]
    pub fn advance_clock_by(&self, delta_ns: u64) -> u64 {
        let prev = self.mono_ns.fetch_add(delta_ns, Ordering::AcqRel);
        prev.saturating_add(delta_ns)
    }

    /// Return the current monotonic time in nanoseconds.
    /// Reads the hardware HAL counter when registered while guaranteeing monotonicity.
    pub fn now_monotonic_ns(&self) -> u64 {
        let cached = self.mono_ns.load(Ordering::Acquire);
        if let Some(hal) = KernelServices::hal() {
            let freq = hal.ticks_per_sec();
            if freq > 0 {
                let ticks = hal.ticks();
                let hw_ns = (((ticks as u128) * (NSEC_PER_SEC as u128)) / (freq as u128)) as u64;
                if hw_ns > cached {
                    return self.advance_clock_to(hw_ns);
                }
            }
        }
        cached
    }

    /// Effective realtime-to-monotonic offset in nanoseconds: prefers an explicitly configured
    /// local offset (used in unit tests), otherwise uses `KernelServices::real_epoch_sec()`.
    #[inline]
    fn effective_realtime_offset_ns(&self) -> u64 {
        let local = self.realtime_offset_ns.load(Ordering::Acquire);
        if local != 0 {
            local
        } else {
            KernelServices::real_epoch_sec().saturating_mul(NSEC_PER_SEC)
        }
    }

    /// Return the current realtime wall-clock time in nanoseconds.
    #[inline]
    pub fn now_realtime_ns(&self) -> u64 {
        self.now_monotonic_ns()
            .saturating_add(self.effective_realtime_offset_ns())
    }

    /// Return current time as a [`Timespec`] for the requested [`ClockId`].
    pub fn clock_gettime(&self, clock: ClockId) -> Timespec {
        match clock {
            ClockId::Realtime | ClockId::RealtimeCoarse => {
                Timespec::from_nanos(self.now_realtime_ns())
            }
            ClockId::Monotonic
            | ClockId::MonotonicRaw
            | ClockId::MonotonicCoarse
            | ClockId::Boottime
            | ClockId::ProcessCputimeId
            | ClockId::ThreadCputimeId => Timespec::from_nanos(self.now_monotonic_ns()),
        }
    }

    /// Translate a `nanosleep` / `clock_nanosleep` request into an absolute monotonic deadline.
    pub fn compute_sleep_deadline(
        &self,
        clock: ClockId,
        flags: u32,
        req: Timespec,
    ) -> SysResult<u64> {
        if !req.is_valid() {
            return Err(Errno::EINVAL);
        }
        let req_ns = req.to_nanos();
        let now_mono = self.now_monotonic_ns();

        if (flags & TIMER_ABSTIME) != 0 {
            match clock {
                ClockId::Realtime | ClockId::RealtimeCoarse => {
                    let offset = self.effective_realtime_offset_ns();
                    Ok(req_ns.saturating_sub(offset))
                }
                ClockId::Monotonic
                | ClockId::MonotonicRaw
                | ClockId::MonotonicCoarse
                | ClockId::Boottime => Ok(req_ns),
                ClockId::ProcessCputimeId | ClockId::ThreadCputimeId => Err(Errno::EOPNOTSUPP),
            }
        } else {
            match clock {
                ClockId::Realtime
                | ClockId::RealtimeCoarse
                | ClockId::Monotonic
                | ClockId::MonotonicRaw
                | ClockId::MonotonicCoarse
                | ClockId::Boottime => Ok(now_mono.saturating_add(req_ns)),
                ClockId::ProcessCputimeId | ClockId::ThreadCputimeId => Err(Errno::EOPNOTSUPP),
            }
        }
    }

    /// Schedule a timer to fire at absolute monotonic timestamp `deadline_ns`.
    pub fn schedule_at(&self, deadline_ns: u64, action: TimerAction) -> TimerId {
        let id = TimerId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let mut inner = self.inner.lock();
        inner.active.insert(id, deadline_ns);
        inner.heap.push(Reverse(TimerNode {
            deadline_ns,
            id,
            action,
        }));
        let earliest = inner.heap.peek().map(|r| r.0.deadline_ns);
        drop(inner);

        if earliest == Some(deadline_ns) {
            self.program_hw_timer_for(deadline_ns);
        }
        id
    }

    /// Schedule a timer to fire `delta_ns` nanoseconds after the current monotonic time.
    #[inline]
    pub fn schedule_after(&self, delta_ns: u64, action: TimerAction) -> TimerId {
        let deadline = self.now_monotonic_ns().saturating_add(delta_ns);
        self.schedule_at(deadline, action)
    }

    /// Arm a sleep / poll / futex timeout waking `task_id` at `deadline_ns`.
    #[inline]
    pub fn arm_task_at(&self, task_id: TaskId, deadline_ns: u64) -> TimerId {
        self.schedule_at(deadline_ns, TimerAction::WakeTask(task_id))
    }

    /// Arm a relative timeout waking `task_id` after `delta_ns` nanoseconds.
    #[inline]
    pub fn arm_task_after(&self, task_id: TaskId, delta_ns: u64) -> TimerId {
        self.schedule_after(delta_ns, TimerAction::WakeTask(task_id))
    }

    /// Arm a poll/epoll timeout waking `waitq` after `delta_ns` nanoseconds.
    #[inline]
    pub fn arm_poll_timeout(&self, waitq: Arc<WaitQueue>, delta_ns: u64) -> TimerId {
        self.schedule_after(delta_ns, TimerAction::WakeQueue(waitq))
    }

    /// Cancel an active timer in `O(log n)`.
    /// Returns `Some(deadline_ns)` if the timer was still active, or `None` if already fired/cancelled.
    pub fn cancel(&self, id: TimerId) -> Option<u64> {
        let mut inner = self.inner.lock();
        let removed = inner.active.remove(&id);
        inner.maybe_compact();
        removed
    }

    /// Remaining nanoseconds until timer `id` fires (0 if expired or cancelled).
    pub fn remaining_ns(&self, id: TimerId, now_ns: u64) -> u64 {
        let inner = self.inner.lock();
        match inner.active.get(&id) {
            Some(&deadline) => deadline.saturating_sub(now_ns),
            None => 0,
        }
    }

    /// Return the earliest active timer deadline in `O(1)` amortized.
    pub fn next_deadline_ns(&self) -> Option<u64> {
        let mut inner = self.inner.lock();
        inner.discard_cancelled_top();
        inner.heap.peek().map(|r| r.0.deadline_ns)
    }

    /// Number of currently active (non-cancelled, non-expired) timers.
    pub fn active_count(&self) -> usize {
        self.inner.lock().active.len()
    }

    /// Pop and return all active timers with `deadline_ns <= now_ns` in expiration order.
    /// Callers MUST execute the returned [`TimerAction`]s AFTER this call returns (lock-free).
    pub fn collect_expired(&self, now_ns: u64) -> Vec<TimerAction> {
        self.advance_clock_to(now_ns);
        let mut expired = Vec::new();
        let next_deadline = {
            let mut inner = self.inner.lock();
            loop {
                inner.discard_cancelled_top();
                let should_pop = match inner.heap.peek() {
                    Some(Reverse(top)) => top.deadline_ns <= now_ns,
                    None => false,
                };
                if !should_pop {
                    break;
                }
                if let Some(Reverse(node)) = inner.heap.pop() {
                    if inner.active.remove(&node.id).is_some() {
                        expired.push(node.action);
                    }
                }
            }
            inner.discard_cancelled_top();
            inner.heap.peek().map(|r| r.0.deadline_ns)
        };

        if let Some(dl) = next_deadline {
            self.program_hw_timer_for(dl);
        }
        expired
    }

    fn program_hw_timer_for(&self, deadline_ns: u64) {
        if let Some(hal) = KernelServices::hal() {
            let now = self.now_monotonic_ns();
            let delta = deadline_ns.saturating_sub(now).max(MIN_HW_TIMER_DELTA_NS);
            let max_tick = self.max_hw_tick_ns.load(Ordering::Acquire);
            if delta < max_tick {
                hal.set_timer_ns(delta);
            }
        }
    }
}
