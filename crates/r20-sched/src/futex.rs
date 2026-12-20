//! Hashed Futex wait buckets supporting `WAIT`, `WAKE`, `WAIT_BITSET`, `WAKE_BITSET`,
//! `REQUEUE`, `CMP_REQUEUE`, and `PRIVATE` with tokenized [`WaitQueue`] wakeup safety.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::AddressSpaceOps;
use r20_core::sched_iface::TaskId;
use r20_core::sync::{
    CachePadded, IrqSpinLock, LockRank, SpinLock, SpinLockGuard, WaitQueue, WaitToken,
};

use crate::task::Task;

/// Standard Linux `futex(2)` operations.
pub const FUTEX_WAIT: u32 = 0;
pub const FUTEX_WAKE: u32 = 1;
pub const FUTEX_FD: u32 = 2;
pub const FUTEX_REQUEUE: u32 = 3;
pub const FUTEX_CMP_REQUEUE: u32 = 4;
pub const FUTEX_WAKE_OP: u32 = 5;
pub const FUTEX_WAIT_BITSET: u32 = 9;
pub const FUTEX_WAKE_BITSET: u32 = 10;

/// Modifier flags OR'd into the futex `op` argument.
pub const FUTEX_PRIVATE_FLAG: u32 = 128;
pub const FUTEX_CLOCK_REALTIME: u32 = 256;
pub const FUTEX_CMD_MASK: u32 = !(FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME);

/// Wildcard bitset matching any waiter/waker in `FUTEX_WAIT_BITSET` / `FUTEX_WAKE_BITSET`.
pub const FUTEX_BITSET_MATCH_ANY: u32 = 0xFFFF_FFFF;

/// Linux `FUTEX_WAKE_OP` operation codes (`(val3 >> 28) & 0x7`).
pub const FUTEX_OP_SET: u32 = 0;
pub const FUTEX_OP_ADD: u32 = 1;
pub const FUTEX_OP_OR: u32 = 2;
pub const FUTEX_OP_ANDN: u32 = 3;
pub const FUTEX_OP_XOR: u32 = 4;
/// Modifier bit in `(val3 >> 28) & 0x8`: interpret `oparg` as `1 << (oparg & 31)`.
pub const FUTEX_OP_OPARG_SHIFT: u32 = 8;

/// Linux `FUTEX_WAKE_OP` comparison codes (`(val3 >> 24) & 0xf`).
pub const FUTEX_OP_CMP_EQ: u32 = 0;
pub const FUTEX_OP_CMP_NE: u32 = 1;
pub const FUTEX_OP_CMP_LT: u32 = 2;
pub const FUTEX_OP_CMP_LE: u32 = 3;
pub const FUTEX_OP_CMP_GT: u32 = 4;
pub const FUTEX_OP_CMP_GE: u32 = 5;

/// Decode a Linux `FUTEX_OP(op, oparg, cmp, cmparg)` packed `u32`, validating `op` and `cmp`
/// and performing exact 12-bit two's-complement sign extension on `oparg` and `cmparg`.
#[inline]
pub fn decode_futex_wake_op(encoded: u32) -> SysResult<(u32, i32, u32, i32)> {
    let raw_op = (encoded >> 28) & 0xF;
    let op = raw_op & 0x7;
    let cmp = (encoded >> 24) & 0xF;
    if op > FUTEX_OP_XOR || cmp > FUTEX_OP_CMP_GE {
        return Err(Errno::ENOSYS);
    }
    let mut oparg = (((encoded >> 12) & 0xFFF) as i32) << 20 >> 20;
    let cmparg = ((encoded & 0xFFF) as i32) << 20 >> 20;
    if (raw_op & FUTEX_OP_OPARG_SHIFT) != 0 {
        oparg = 1i32.wrapping_shl((oparg as u32) & 31);
    }
    Ok((op, oparg, cmp, cmparg))
}

#[inline]
fn apply_futex_op(op: u32, oldval: u32, oparg: i32) -> u32 {
    let arg = oparg as u32;
    match op {
        FUTEX_OP_SET => arg,
        FUTEX_OP_ADD => oldval.wrapping_add(arg),
        FUTEX_OP_OR => oldval | arg,
        FUTEX_OP_ANDN => oldval & !arg,
        FUTEX_OP_XOR => oldval ^ arg,
        _ => oldval,
    }
}

#[inline]
fn eval_futex_cmp(cmp: u32, oldval: u32, cmparg: i32) -> bool {
    let old = oldval as i32;
    match cmp {
        FUTEX_OP_CMP_EQ => old == cmparg,
        FUTEX_OP_CMP_NE => old != cmparg,
        FUTEX_OP_CMP_LT => old < cmparg,
        FUTEX_OP_CMP_LE => old <= cmparg,
        FUTEX_OP_CMP_GT => old > cmparg,
        FUTEX_OP_CMP_GE => old >= cmparg,
        _ => false,
    }
}

/// Number of cache-line-padded hash buckets (power of two).
pub const FUTEX_HASH_BUCKETS: usize = 256;

/// Canonical futex lookup key distinguishing process-private and process-shared futexes.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum FutexKey {
    /// Process-private futex (`FUTEX_PRIVATE_FLAG`): scoped to a single address space / TGID.
    Private { mm_id: u64, vaddr: u64 },
    /// Process-shared futex: resolved to physical address when mapped, enabling cross-process wake.
    Shared { paddr: u64 },
}

impl FutexKey {
    /// Build a validated [`FutexKey`] from user virtual address `uaddr`.
    /// Rejects null or non-4-byte-aligned addresses with `EINVAL` / `EFAULT`.
    pub fn from_uaddr(
        uaddr: VirtAddr,
        private: bool,
        mm_id: u64,
        addr_space: Option<&Arc<dyn AddressSpaceOps>>,
    ) -> SysResult<Self> {
        let va = uaddr.as_u64();
        if va == 0 {
            return Err(Errno::EFAULT);
        }
        if (va & 0x3) != 0 {
            return Err(Errno::EINVAL);
        }
        if private {
            Ok(Self::Private { mm_id, vaddr: va })
        } else if let Some(aspace) = addr_space {
            if let Some((pa, _flags)) = aspace.translate(uaddr) {
                Ok(Self::Shared { paddr: pa.as_u64() })
            } else {
                // Unmapped or mock address space without translation: fall back to virtual key.
                Ok(Self::Shared { paddr: va })
            }
        } else {
            Ok(Self::Shared { paddr: va })
        }
    }

    /// Hash key into `[0, FUTEX_HASH_BUCKETS)`.
    #[inline]
    pub fn bucket_index(&self) -> usize {
        let mut h: u64 = match *self {
            Self::Private { mm_id, vaddr } => {
                (mm_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ vaddr.rotate_left(13) ^ 1
            }
            Self::Shared { paddr } => paddr.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 2,
        };
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        (h as usize) & (FUTEX_HASH_BUCKETS - 1)
    }
}

/// Shared handle linking a sleeping task with its futex bucket entry and tokenized [`WaitQueue`].
///
/// Embeds [`WaitQueue`] inline (single `Arc`, reusable across waits when `Arc::strong_count == 1`)
/// and tracks `bucket` atomically so cleanup on timeout or signal (`EINTR`) remains safe even if
/// another CPU concurrently moved this waiter via `FUTEX_REQUEUE` / `FUTEX_CMP_REQUEUE`.
pub struct FutexWaiterHandle {
    waiter_id: AtomicU64,
    pub task_id: TaskId,
    pub wq: WaitQueue,
    token_seq: AtomicU64,
    bucket: AtomicUsize,
    woken: AtomicBool,
    uses_wq: AtomicBool,
}

impl FutexWaiterHandle {
    #[inline]
    pub fn waiter_id(&self) -> u64 {
        self.waiter_id.load(Ordering::Acquire)
    }

    #[inline]
    pub fn current_bucket(&self) -> usize {
        self.bucket.load(Ordering::Acquire)
    }

    /// True if a waker already popped this waiter from its bucket (so `cancel_waiter` is unnecessary).
    #[inline]
    pub fn was_popped_by_waker(&self) -> bool {
        self.woken.load(Ordering::Acquire)
    }

    /// True if this waiter registered an entry on its inline [`WaitQueue`].
    #[inline]
    pub fn uses_wq(&self) -> bool {
        self.uses_wq.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_woken(&self) -> bool {
        if self.woken.load(Ordering::Acquire) {
            return true;
        }
        self.uses_wq.load(Ordering::Acquire) && self.wq.is_token_woken(self.token())
    }

    #[inline]
    pub fn token(&self) -> WaitToken {
        WaitToken {
            task_id: self.task_id,
            wait_seq: self.token_seq.load(Ordering::Acquire),
        }
    }
}

struct FutexWaiter {
    key: FutexKey,
    bitset: u32,
    handle: Arc<FutexWaiterHandle>,
    task: Option<Arc<Task>>,
}

struct FutexBucketInner {
    waiters: Vec<FutexWaiter>,
}

impl FutexBucketInner {
    const fn new() -> Self {
        Self {
            waiters: Vec::new(),
        }
    }
}

struct FutexBucket {
    waiter_count: AtomicUsize,
    /// IRQ-enabled per-bucket serializer for `FUTEX_WAKE_OP` usercopy RMW on `uaddr2`.
    /// Never nested with `lock` (`IrqSpinLock`, `LockRank::Sched = 90`): acquired and released
    /// strictly before `lock`, at `LockRank::Vfs (10) < Inode (30) < File (40) < AddressSpace (60)`
    /// so demand/COW/file-backed `#PF` and SMP TLB shootdown IPIs execute safely with IRQs enabled.
    wake_op_lock: SpinLock<()>,
    lock: IrqSpinLock<FutexBucketInner>,
}

impl FutexBucket {
    const fn new() -> Self {
        Self {
            waiter_count: AtomicUsize::new(0),
            wake_op_lock: SpinLock::with_rank((), LockRank::Vfs),
            lock: IrqSpinLock::with_rank(FutexBucketInner::new(), LockRank::Sched),
        }
    }
}

/// Result of a `FUTEX_REQUEUE` / `FUTEX_CMP_REQUEUE` operation.
#[derive(Clone, Debug, Default)]
pub struct RequeueOutcome {
    pub woken: usize,
    pub requeued: usize,
    pub woken_tasks: Vec<TaskId>,
}

/// Hashed futex table with 256 cache-line-isolated wait buckets.
///
/// Multi-bucket operations (`REQUEUE`/`CMP_REQUEUE`) strictly lock buckets in ascending index
/// order to guarantee deadlock freedom across SMP cores.
pub struct FutexTable {
    next_waiter_id: AtomicU64,
    buckets: Vec<CachePadded<FutexBucket>>,
}

impl Default for FutexTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FutexTable {
    pub fn new() -> Self {
        let mut buckets = Vec::with_capacity(FUTEX_HASH_BUCKETS);
        for _ in 0..FUTEX_HASH_BUCKETS {
            buckets.push(CachePadded::new(FutexBucket::new()));
        }
        Self {
            next_waiter_id: AtomicU64::new(1),
            buckets,
        }
    }

    /// Verify `*uaddr == expected` and enqueue a tokenized waiter without holding any bucket
    /// `IrqSpinLock` across user memory reads (preventing `#PF` -> `AddressSpace(60)` inversion).
    pub fn prepare_wait<F>(
        &self,
        key: FutexKey,
        task_id: TaskId,
        expected: u32,
        bitset: u32,
        read_word: F,
    ) -> SysResult<Arc<FutexWaiterHandle>>
    where
        F: FnMut() -> SysResult<u32>,
    {
        self.prepare_wait_with_cache(key, task_id, expected, bitset, None, read_word)
    }

    /// Zero-steady-state-allocation variant of [`Self::prepare_wait`] reusing a uniquely-owned
    /// cached [`FutexWaiterHandle`] (with its pre-allocated inline [`WaitQueue`]) when supplied.
    pub fn prepare_wait_with_cache<F>(
        &self,
        key: FutexKey,
        task_id: TaskId,
        expected: u32,
        bitset: u32,
        cached: Option<Arc<FutexWaiterHandle>>,
        mut read_word: F,
    ) -> SysResult<Arc<FutexWaiterHandle>>
    where
        F: FnMut() -> SysResult<u32>,
    {
        if bitset == 0 {
            return Err(Errno::EINVAL);
        }

        // 1. Pre-fault / fast-check outside bucket lock (IRQs enabled, zero locks held).
        if read_word()? != expected {
            return Err(Errno::EAGAIN);
        }

        // 2. Prepare or reuse uniquely-owned tokenized waiter handle (0 allocs on cache hit).
        let bidx = key.bucket_index();
        let waiter_id = self.next_waiter_id.fetch_add(1, Ordering::Relaxed);
        let handle = match cached {
            Some(h) if Arc::strong_count(&h) == 1 && h.task_id == task_id => {
                h.woken.store(false, Ordering::Relaxed);
                h.uses_wq.store(true, Ordering::Relaxed);
                h.bucket.store(bidx, Ordering::Relaxed);
                h.waiter_id.store(waiter_id, Ordering::Relaxed);
                let token = h.wq.prepare_wait(task_id);
                h.token_seq.store(token.wait_seq, Ordering::Release);
                h
            }
            _ => {
                let wq = WaitQueue::new();
                let token = wq.prepare_wait(task_id);
                Arc::new(FutexWaiterHandle {
                    waiter_id: AtomicU64::new(waiter_id),
                    task_id,
                    wq,
                    token_seq: AtomicU64::new(token.wait_seq),
                    bucket: AtomicUsize::new(bidx),
                    woken: AtomicBool::new(false),
                    uses_wq: AtomicBool::new(true),
                })
            }
        };

        {
            let mut bucket = self.buckets[bidx].lock.lock();
            bucket.waiters.push(FutexWaiter {
                key,
                bitset,
                handle: Arc::clone(&handle),
                task: None,
            });
            self.buckets[bidx]
                .waiter_count
                .store(bucket.waiters.len(), Ordering::Release);
        }

        // 3. SeqCst barrier + re-check user word outside bucket lock (eliminates lost wakeups
        //    and avoids holding `Sched=90` IrqSpinLock during potential demand-page `#PF`).
        core::sync::atomic::fence(Ordering::SeqCst);
        match read_word() {
            Ok(val) if val == expected => Ok(handle),
            other => {
                if self.cancel_waiter(&handle) {
                    match other {
                        Ok(_) => Err(Errno::EAGAIN),
                        Err(e) => Err(e),
                    }
                } else if handle.is_woken() {
                    // Concurrent waker already popped and woke this waiter.
                    Ok(handle)
                } else {
                    match other {
                        Ok(_) => Err(Errno::EAGAIN),
                        Err(e) => Err(e),
                    }
                }
            }
        }
    }

    /// Direct scheduler fast path: zero-allocation reuse of `cached` handle, skips redundant
    /// `WaitQueue` locking (relying on `Task::wake_epoch` tokenized wakeup + direct `Arc<Task>`
    /// handoff), and returns the handle on mismatch so the caller can re-stash it.
    pub(crate) fn prepare_wait_direct<F>(
        &self,
        key: FutexKey,
        task: Arc<Task>,
        expected: u32,
        bitset: u32,
        cached: Option<Arc<FutexWaiterHandle>>,
        mut read_word: F,
    ) -> Result<Arc<FutexWaiterHandle>, (Errno, Option<Arc<FutexWaiterHandle>>)>
    where
        F: FnMut() -> SysResult<u32>,
    {
        if bitset == 0 {
            return Err((Errno::EINVAL, cached));
        }
        let task_id = task.id;
        let bidx = key.bucket_index();
        let waiter_id = self.next_waiter_id.fetch_add(1, Ordering::Relaxed);
        let handle = match cached {
            Some(h) if Arc::strong_count(&h) == 1 && h.task_id == task_id => {
                h.woken.store(false, Ordering::Relaxed);
                h.uses_wq.store(false, Ordering::Relaxed);
                h.bucket.store(bidx, Ordering::Relaxed);
                h.waiter_id.store(waiter_id, Ordering::Release);
                h
            }
            _ => Arc::new(FutexWaiterHandle {
                waiter_id: AtomicU64::new(waiter_id),
                task_id,
                wq: WaitQueue::new(),
                token_seq: AtomicU64::new(0),
                bucket: AtomicUsize::new(bidx),
                woken: AtomicBool::new(false),
                uses_wq: AtomicBool::new(false),
            }),
        };

        {
            let mut bucket = self.buckets[bidx].lock.lock();
            bucket.waiters.push(FutexWaiter {
                key,
                bitset,
                handle: Arc::clone(&handle),
                task: Some(task),
            });
            self.buckets[bidx]
                .waiter_count
                .store(bucket.waiters.len(), Ordering::Release);
        }

        // SeqCst barrier + re-check user word outside bucket lock (eliminates lost wakeups
        // and avoids holding `Sched=90` IrqSpinLock during potential demand-page `#PF`).
        core::sync::atomic::fence(Ordering::SeqCst);
        match read_word() {
            Ok(val) if val == expected => Ok(handle),
            other => {
                if self.cancel_waiter(&handle) {
                    let err = match other {
                        Ok(_) => Errno::EAGAIN,
                        Err(e) => e,
                    };
                    Err((err, Some(handle)))
                } else if handle.is_woken() {
                    Ok(handle)
                } else {
                    let err = match other {
                        Ok(_) => Errno::EAGAIN,
                        Err(e) => e,
                    };
                    Err((err, Some(handle)))
                }
            }
        }
    }

    /// Remove an unwoken waiter from whichever bucket currently holds it (safe across requeues).
    /// Returns `true` if removed (waiter had not yet been woken by a waker).
    pub fn cancel_waiter(&self, handle: &FutexWaiterHandle) -> bool {
        if handle.was_popped_by_waker() {
            return false;
        }
        let target_id = handle.waiter_id();
        loop {
            let bidx = handle.bucket.load(Ordering::Acquire);
            let removed = {
                let mut bucket = self.buckets[bidx].lock.lock();
                if handle.bucket.load(Ordering::Acquire) != bidx {
                    // Concurrently moved by REQUEUE; retry on the new bucket.
                    continue;
                }
                if let Some(pos) = bucket
                    .waiters
                    .iter()
                    .position(|w| w.handle.waiter_id() == target_id)
                {
                    let w = bucket.waiters.remove(pos);
                    self.buckets[bidx]
                        .waiter_count
                        .store(bucket.waiters.len(), Ordering::Release);
                    Some(w)
                } else {
                    None
                }
            };
            // Drop `removed` (including any `Arc<Task>`) strictly outside `bucket.lock`.
            if let Some(_w) = removed {
                if handle.uses_wq() {
                    handle.wq.finish_wait(handle.token());
                }
                return true;
            }
            return false;
        }
    }

    /// Zero-allocation futex wake fast path: wakes up to `max_wake` matching waiters using a
    /// stack batch (with a direct 1-waiter fast path and lock-free empty-bucket bypass),
    /// invoking `on_woken(task_id)` for each woken task after releasing the bucket lock.
    pub fn wake_fast<F>(
        &self,
        key: FutexKey,
        max_wake: u32,
        bitset: u32,
        mut on_woken: F,
    ) -> SysResult<usize>
    where
        F: FnMut(TaskId),
    {
        self.wake_fast_with_task(key, max_wake, bitset, |tid, _task, _used_wq| {
            on_woken(tid);
        })
    }

    /// Internal direct-task wake fast path passing `(task_id, Option<Arc<Task>>, woken_by_wq)`
    /// to `on_woken` after releasing the bucket lock (zero heap allocations, zero `ProcessTable`
    /// locks and zero `WaitQueue` locks on the scheduler fast path).
    pub(crate) fn wake_fast_with_task<F>(
        &self,
        key: FutexKey,
        max_wake: u32,
        bitset: u32,
        mut on_woken: F,
    ) -> SysResult<usize>
    where
        F: FnMut(TaskId, Option<Arc<Task>>, bool),
    {
        if bitset == 0 {
            return Err(Errno::EINVAL);
        }
        if max_wake == 0 {
            return Ok(0);
        }

        let bidx = key.bucket_index();
        // SeqCst fence pairs with `prepare_wait`'s `store(len)` + `fence(SeqCst)` + `read_word()`
        // so an uncontended `futex_wake` on an empty bucket never acquires the bucket lock.
        core::sync::atomic::fence(Ordering::SeqCst);
        if self.buckets[bidx].waiter_count.load(Ordering::Acquire) == 0 {
            return Ok(0);
        }

        // Common `max_wake == 1` fast path: zero heap allocations, single pop.
        if max_wake == 1 {
            let popped = {
                let mut bucket = self.buckets[bidx].lock.lock();
                if let Some(pos) = bucket
                    .waiters
                    .iter()
                    .position(|w| w.key == key && (w.bitset & bitset) != 0)
                {
                    let w = bucket.waiters.remove(pos);
                    self.buckets[bidx]
                        .waiter_count
                        .store(bucket.waiters.len(), Ordering::Release);
                    w.handle.woken.store(true, Ordering::Release);
                    Some((w.handle, w.task))
                } else {
                    None
                }
            };
            if let Some((handle, task)) = popped {
                let tid = handle.task_id;
                let used_wq = handle.uses_wq();
                if used_wq {
                    handle.wq.wake_one();
                }
                // Drop `handle` BEFORE waking `task` so the woken waiter sees `strong_count == 1`
                // and recycles the cached handle with zero heap allocations.
                drop(handle);
                on_woken(tid, task, used_wq);
                return Ok(1);
            }
            return Ok(0);
        }

        // Multi-wake stack-batched drain (zero heap allocations for any `max_wake`).
        const BATCH: usize = 16;
        let mut total = 0usize;
        let mut remaining = max_wake as usize;
        while remaining > 0 {
            let mut batch: [Option<(Arc<FutexWaiterHandle>, Option<Arc<Task>>)>; BATCH] =
                [const { None }; BATCH];
            let mut count = 0usize;
            {
                let mut bucket = self.buckets[bidx].lock.lock();
                let mut i = 0;
                let limit = remaining.min(BATCH);
                while i < bucket.waiters.len() && count < limit {
                    if bucket.waiters[i].key == key && (bucket.waiters[i].bitset & bitset) != 0 {
                        let w = bucket.waiters.remove(i);
                        w.handle.woken.store(true, Ordering::Release);
                        batch[count] = Some((w.handle, w.task));
                        count += 1;
                    } else {
                        i += 1;
                    }
                }
                if count > 0 {
                    self.buckets[bidx]
                        .waiter_count
                        .store(bucket.waiters.len(), Ordering::Release);
                }
            }
            if count == 0 {
                break;
            }
            for slot in batch.iter_mut().take(count) {
                if let Some((handle, task)) = slot.take() {
                    let tid = handle.task_id;
                    let used_wq = handle.uses_wq();
                    if used_wq {
                        handle.wq.wake_one();
                    }
                    drop(handle);
                    on_woken(tid, task, used_wq);
                }
            }
            total += count;
            remaining -= count;
            if count < BATCH {
                break;
            }
        }
        Ok(total)
    }

    /// Wake up to `max_wake` waiters matching `key` and `(waiter.bitset & bitset) != 0`.
    ///
    /// Pops waiters under the bucket lock, releases the lock, and triggers tokenized `WaitQueue`
    /// wakeups (returning `(count, woken_tasks)`).
    pub fn wake(
        &self,
        key: FutexKey,
        max_wake: u32,
        bitset: u32,
    ) -> SysResult<(usize, Vec<TaskId>)> {
        let mut woken_tasks = Vec::new();
        let n = self.wake_fast(key, max_wake, bitset, |tid| woken_tasks.push(tid))?;
        Ok((n, woken_tasks))
    }

    /// Perform `FUTEX_REQUEUE` (`cmp_val == None`) or `FUTEX_CMP_REQUEUE` (`cmp_val == Some(v)`).
    ///
    /// Validates `cmp_val` outside bucket locks (preventing `#PF` -> `AddressSpace(60)` inversion),
    /// wakes up to `wake_count` waiters on `key1`, then atomically moves up to `requeue_count`
    /// remaining waiters from `key1` to `key2` (acquiring buckets in canonical ascending index order).
    pub fn requeue<F>(
        &self,
        key1: FutexKey,
        key2: FutexKey,
        wake_count: u32,
        requeue_count: u32,
        cmp_val: Option<u32>,
        read_word1: F,
    ) -> SysResult<RequeueOutcome>
    where
        F: FnMut() -> SysResult<u32>,
    {
        let mut woken_tasks = Vec::new();
        let (woken, requeued) = self.requeue_with_callback(
            key1,
            key2,
            wake_count,
            requeue_count,
            cmp_val,
            read_word1,
            |tid, _task, _used_wq| woken_tasks.push(tid),
        )?;
        Ok(RequeueOutcome {
            woken,
            requeued,
            woken_tasks,
        })
    }

    /// Internal callback variant of [`Self::requeue`] passing `(task_id, Option<Arc<Task>>, woken_by_wq)`
    /// for each woken waiter strictly after releasing bucket locks.
    ///
    /// Never invokes `read_word1` while holding any bucket `IrqSpinLock` (`LockRank::Sched = 90`),
    /// avoiding `#PF -> AddressSpace(60)` rank inversion and IRQ-off SMP TLB shootdown deadlocks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn requeue_with_callback<F, W>(
        &self,
        key1: FutexKey,
        key2: FutexKey,
        wake_count: u32,
        requeue_count: u32,
        cmp_val: Option<u32>,
        mut read_word1: F,
        mut on_woken: W,
    ) -> SysResult<(usize, usize)>
    where
        F: FnMut() -> SysResult<u32>,
        W: FnMut(TaskId, Option<Arc<Task>>, bool),
    {
        // Validate `cmp_val` strictly outside bucket `IrqSpinLock`s (IRQs enabled, zero locks held).
        if let Some(expected) = cmp_val {
            if read_word1()? != expected {
                return Err(Errno::EAGAIN);
            }
        }
        // SeqCst barrier pairs with `prepare_wait` / `prepare_wait_direct`'s
        // `bucket.push -> waiter_count.store(Release) -> fence(SeqCst) -> read_word()`.
        core::sync::atomic::fence(Ordering::SeqCst);

        let b1 = key1.bucket_index();
        let b2 = key2.bucket_index();

        let mut to_wake: Vec<(Arc<FutexWaiterHandle>, Option<Arc<Task>>)> = Vec::new();
        let mut requeued = 0usize;

        if b1 == b2 {
            let mut bucket = self.buckets[b1].lock.lock();
            let mut moved = Vec::new();
            let mut i = 0;
            while i < bucket.waiters.len() {
                if bucket.waiters[i].key == key1 {
                    if (to_wake.len() as u32) < wake_count {
                        let w = bucket.waiters.remove(i);
                        w.handle.woken.store(true, Ordering::Release);
                        to_wake.push((w.handle, w.task));
                        continue;
                    } else if (requeued as u32) < requeue_count {
                        let mut w = bucket.waiters.remove(i);
                        w.key = key2;
                        requeued += 1;
                        moved.push(w);
                        continue;
                    }
                }
                i += 1;
            }
            bucket.waiters.extend(moved);
            self.buckets[b1]
                .waiter_count
                .store(bucket.waiters.len(), Ordering::Release);
        } else {
            // Canonical ascending lock order prevents ABBA deadlock across SMP CPUs.
            let (first_idx, second_idx) = if b1 < b2 { (b1, b2) } else { (b2, b1) };
            let mut g_first = self.buckets[first_idx].lock.lock();
            let mut g_second = self.buckets[second_idx].lock.lock();
            let (src, dst) = if b1 < b2 {
                (&mut *g_first, &mut *g_second)
            } else {
                (&mut *g_second, &mut *g_first)
            };

            let mut i = 0;
            while i < src.waiters.len() {
                if src.waiters[i].key == key1 {
                    if (to_wake.len() as u32) < wake_count {
                        let w = src.waiters.remove(i);
                        w.handle.woken.store(true, Ordering::Release);
                        to_wake.push((w.handle, w.task));
                        continue;
                    } else if (requeued as u32) < requeue_count {
                        let mut w = src.waiters.remove(i);
                        w.key = key2;
                        w.handle.bucket.store(b2, Ordering::Release);
                        dst.waiters.push(w);
                        requeued += 1;
                        continue;
                    }
                }
                i += 1;
            }
            self.buckets[b1]
                .waiter_count
                .store(src.waiters.len(), Ordering::Release);
            self.buckets[b2]
                .waiter_count
                .store(dst.waiters.len(), Ordering::Release);
        }

        let woken = to_wake.len();
        for (handle, task) in to_wake {
            let tid = handle.task_id;
            let used_wq = handle.uses_wq();
            if used_wq {
                handle.wq.wake_one();
            }
            drop(handle);
            on_woken(tid, task, used_wq);
        }
        Ok((woken, requeued))
    }

    /// Perform Linux `FUTEX_WAKE_OP`: atomically execute `op` on `*uaddr2`, always wake up to
    /// `max_wake1` waiters on `key1`, and if `cmp(oldval, cmparg)` holds also wake up to
    /// `max_wake2` waiters on `key2`.
    #[allow(clippy::too_many_arguments)]
    pub fn wake_op<R, W>(
        &self,
        key1: FutexKey,
        max_wake1: u32,
        key2: FutexKey,
        max_wake2: u32,
        encoded_op: u32,
        read_word2: R,
        write_word2: W,
    ) -> SysResult<(usize, Vec<TaskId>)>
    where
        R: FnMut() -> SysResult<u32>,
        W: FnMut(u32) -> SysResult<()>,
    {
        let mut woken_tasks = Vec::new();
        let n = self.wake_op_with_callback(
            key1,
            max_wake1,
            key2,
            max_wake2,
            encoded_op,
            read_word2,
            write_word2,
            |tid, _task, _used_wq| woken_tasks.push(tid),
        )?;
        Ok((n, woken_tasks))
    }

    /// Acquire per-bucket IRQ-enabled `wake_op_lock` with cooperative yield fallback so even
    /// a sleeping file-backed `#PF` inside a concurrent `FUTEX_WAKE_OP` cannot deadlock a caller.
    #[inline]
    fn lock_wake_op_bucket(&self, bidx: usize) -> SpinLockGuard<'_, ()> {
        let lock = &self.buckets[bidx].wake_op_lock;
        let mut spins = 0u32;
        loop {
            if let Some(guard) = lock.try_lock() {
                return guard;
            }
            spins = spins.wrapping_add(1);
            if (spins & 0x3F) == 0 && r20_core::services::KernelServices::hal().is_some() {
                if let Some(sched) = r20_core::services::KernelServices::sched() {
                    sched.yield_now();
                    continue;
                }
            }
            core::hint::spin_loop();
        }
    }

    /// Internal callback variant of [`Self::wake_op`]: executes the `uaddr2` read-modify-write
    /// strictly outside bucket `IrqSpinLock`s (IRQs enabled, serialized per-`b2` via an IRQ-enabled
    /// `SpinLock` with `LockRank::Vfs (10) < AddressSpace (60)` so demand/COW/file-backed `#PF`
    /// and SMP TLB shootdown IPIs are 100% legal), issues a `SeqCst` Dekker fence paired with
    /// `prepare_wait*`, then acquires `bucket[b1]` / `bucket[b2]` in canonical ascending index
    /// order and wakes popped tasks after unlock.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wake_op_with_callback<R, W, F>(
        &self,
        key1: FutexKey,
        max_wake1: u32,
        key2: FutexKey,
        max_wake2: u32,
        encoded_op: u32,
        mut read_word2: R,
        mut write_word2: W,
        mut on_woken: F,
    ) -> SysResult<usize>
    where
        R: FnMut() -> SysResult<u32>,
        W: FnMut(u32) -> SysResult<()>,
        F: FnMut(TaskId, Option<Arc<Task>>, bool),
    {
        let (op, oparg, cmp, cmparg) = decode_futex_wake_op(encoded_op)?;

        let b1 = key1.bucket_index();
        let b2 = key2.bucket_index();

        // Execute `uaddr2` RMW strictly outside `IrqSpinLock` (IRQs enabled; zero lock nesting
        // with `bucket.lock` so COW / demand / file-backed `#PF` and TLB shootdowns never deadlock).
        let cond = {
            let _rmw_guard = self.lock_wake_op_bucket(b2);
            let oldval = read_word2()?;
            let newval = apply_futex_op(op, oldval, oparg);
            write_word2(newval)?;
            eval_futex_cmp(cmp, oldval, cmparg)
        };

        // SeqCst barrier pairs with `prepare_wait` / `prepare_wait_direct`'s
        // `bucket.push -> waiter_count.store(Release) -> fence(SeqCst) -> read_word()`,
        // guaranteeing zero lost wakeups on `key1` or `key2`.
        core::sync::atomic::fence(Ordering::SeqCst);

        if max_wake1 == 0 && (!cond || max_wake2 == 0) {
            return Ok(0);
        }

        let mut to_wake: Vec<(Arc<FutexWaiterHandle>, Option<Arc<Task>>)> = Vec::new();

        if b1 == b2 {
            let mut bucket = self.buckets[b1].lock.lock();
            let mut woken1 = 0u32;
            let mut woken2 = 0u32;
            let mut i = 0;
            while i < bucket.waiters.len() {
                if bucket.waiters[i].key == key1 && woken1 < max_wake1 {
                    let w = bucket.waiters.remove(i);
                    w.handle.woken.store(true, Ordering::Release);
                    to_wake.push((w.handle, w.task));
                    woken1 += 1;
                    continue;
                }
                i += 1;
            }
            if cond && max_wake2 > 0 {
                let mut j = 0;
                while j < bucket.waiters.len() && woken2 < max_wake2 {
                    if bucket.waiters[j].key == key2 {
                        let w = bucket.waiters.remove(j);
                        w.handle.woken.store(true, Ordering::Release);
                        to_wake.push((w.handle, w.task));
                        woken2 += 1;
                        continue;
                    }
                    j += 1;
                }
            }
            self.buckets[b1]
                .waiter_count
                .store(bucket.waiters.len(), Ordering::Release);
        } else {
            // Canonical ascending lock order prevents ABBA deadlock across SMP CPUs.
            let (first_idx, second_idx) = if b1 < b2 { (b1, b2) } else { (b2, b1) };
            let mut g_first = self.buckets[first_idx].lock.lock();
            let mut g_second = self.buckets[second_idx].lock.lock();
            let (bk1, bk2) = if b1 < b2 {
                (&mut *g_first, &mut *g_second)
            } else {
                (&mut *g_second, &mut *g_first)
            };

            let mut woken1 = 0u32;
            let mut i = 0;
            while i < bk1.waiters.len() && woken1 < max_wake1 {
                if bk1.waiters[i].key == key1 {
                    let w = bk1.waiters.remove(i);
                    w.handle.woken.store(true, Ordering::Release);
                    to_wake.push((w.handle, w.task));
                    woken1 += 1;
                    continue;
                }
                i += 1;
            }

            if cond && max_wake2 > 0 {
                let mut woken2 = 0u32;
                let mut j = 0;
                while j < bk2.waiters.len() && woken2 < max_wake2 {
                    if bk2.waiters[j].key == key2 {
                        let w = bk2.waiters.remove(j);
                        w.handle.woken.store(true, Ordering::Release);
                        to_wake.push((w.handle, w.task));
                        woken2 += 1;
                        continue;
                    }
                    j += 1;
                }
            }

            self.buckets[b1]
                .waiter_count
                .store(bk1.waiters.len(), Ordering::Release);
            self.buckets[b2]
                .waiter_count
                .store(bk2.waiters.len(), Ordering::Release);
        }

        let woken = to_wake.len();
        for (handle, task) in to_wake {
            let tid = handle.task_id;
            let used_wq = handle.uses_wq();
            if used_wq {
                handle.wq.wake_one();
            }
            drop(handle);
            on_woken(tid, task, used_wq);
        }
        Ok(woken)
    }

    /// Count waiters currently queued on `key` (diagnostic / testing helper).
    pub fn waiter_count(&self, key: FutexKey) -> usize {
        let bidx = key.bucket_index();
        let bucket = self.buckets[bidx].lock.lock();
        bucket.waiters.iter().filter(|w| w.key == key).count()
    }
}
