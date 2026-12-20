//! Per-CPU SMP runqueues with RT tier (`SCHED_FIFO`/`SCHED_RR`, priority 1..=99)
//! and EEVDF (Earliest Eligible Virtual Deadline First) augmented treap scheduler,
//! non-blocking cross-CPU work-stealing, CPU affinity masks, and `need_resched`.

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use r20_core::sched_iface::{Pid, SchedPolicy, TaskId, Tid};
use r20_core::sync::{CachePadded, IrqSpinLock, LockRank, MAX_CPUS};

/// Minimum and maximum POSIX nice values.
pub const NICE_MIN: i8 = -20;
pub const NICE_MAX: i8 = 19;

/// Weight corresponding to nice value 0 (`NICE_0_LOAD`).
pub const NICE_0_WEIGHT: u64 = 1024;

/// Default EEVDF request slice length (4 ms).
pub const DEFAULT_SLICE_NS: u64 = 4_000_000;
/// Longer default slice for `SCHED_BATCH` workloads (12 ms).
pub const BATCH_SLICE_NS: u64 = 12_000_000;
/// Minimum allowed EEVDF slice (100 us).
pub const MIN_SLICE_NS: u64 = 100_000;
/// Maximum allowed EEVDF slice (100 ms).
pub const MAX_SLICE_NS: u64 = 100_000_000;
/// Fixed time quantum for `SCHED_RR` tasks (10 ms).
pub const RR_QUANTUM_NS: u64 = 10_000_000;

/// Minimum and maximum POSIX real-time priorities (`1..=99`).
pub const MIN_RT_PRIO: u8 = 1;
pub const MAX_RT_PRIO: u8 = 99;
pub const NUM_RT_PRIOS: usize = 99;

/// IPI vector used for cross-CPU reschedule notifications (matches arch `VECTOR_IPI_RESCHED = 0xFC`).
pub const RESCHED_IPI_VECTOR: u32 = 0xFC;

/// Standard Linux `sched_prio_to_weight` table indexed by `(nice + 20) as usize`.
pub const PRIO_TO_WEIGHT: [u64; 40] = [
    /* -20 */ 88761, 71755, 56483, 46273, 36291,
    /* -15 */ 29154, 23254, 18705, 14949, 11916,
    /* -10 */ 9548, 7620, 6100, 4904, 3906,
    /*  -5 */ 3121, 2501, 1991, 1586, 1277,
    /*   0 */ 1024, 820, 655, 526, 423,
    /*   5 */ 335, 272, 215, 172, 137,
    /*  10 */ 110, 87, 70, 56, 45,
    /*  15 */ 36, 29, 23, 18, 15,
];

/// Map a POSIX nice value (`-20..=+19`) to its EEVDF scheduling weight.
#[inline]
pub const fn weight_for_nice(nice: i8) -> u64 {
    let clamped = if nice < NICE_MIN {
        NICE_MIN
    } else if nice > NICE_MAX {
        NICE_MAX
    } else {
        nice
    };
    PRIO_TO_WEIGHT[(clamped - NICE_MIN) as usize]
}

/// Convert wall execution nanoseconds into virtual runtime delta for `weight`.
#[inline]
pub const fn calc_delta_vruntime(delta_ns: u64, weight: u64) -> i64 {
    if delta_ns == 0 {
        return 0;
    }
    let w = if weight == 0 { 1 } else { weight };
    let v = ((delta_ns as u128) * (NICE_0_WEIGHT as u128)) / (w as u128);
    if v == 0 {
        1
    } else if v > i64::MAX as u128 {
        i64::MAX
    } else {
        v as i64
    }
}

/// Compute virtual slice duration `vslice = slice_ns * NICE_0_WEIGHT / weight`.
#[inline]
pub const fn calc_vslice(slice_ns: u64, weight: u64) -> i64 {
    let clamped = if slice_ns < MIN_SLICE_NS {
        MIN_SLICE_NS
    } else if slice_ns > MAX_SLICE_NS {
        MAX_SLICE_NS
    } else {
        slice_ns
    };
    calc_delta_vruntime(clamped, weight)
}

/// 64-CPU affinity bitmask (matching [`MAX_CPUS`] = 64).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct CpuMask(pub u64);

impl Default for CpuMask {
    #[inline]
    fn default() -> Self {
        Self::ALL
    }
}

impl CpuMask {
    pub const EMPTY: Self = Self(0);
    pub const ALL: Self = Self(u64::MAX);

    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn single(cpu: usize) -> Self {
        if cpu < MAX_CPUS {
            Self(1u64 << cpu)
        } else {
            Self::EMPTY
        }
    }

    #[inline]
    pub const fn all_for_cpus(num_cpus: usize) -> Self {
        if num_cpus == 0 {
            Self::EMPTY
        } else if num_cpus >= MAX_CPUS {
            Self::ALL
        } else {
            Self((1u64 << num_cpus) - 1)
        }
    }

    #[inline]
    pub const fn allows(self, cpu: usize) -> bool {
        cpu < MAX_CPUS && (self.0 & (1u64 << cpu)) != 0
    }

    #[inline]
    pub fn set(&mut self, cpu: usize) {
        if cpu < MAX_CPUS {
            self.0 |= 1u64 << cpu;
        }
    }

    #[inline]
    pub fn clear(&mut self, cpu: usize) {
        if cpu < MAX_CPUS {
            self.0 &= !(1u64 << cpu);
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn first_allowed(self, num_cpus: usize) -> Option<usize> {
        let valid = self.intersect(Self::all_for_cpus(num_cpus));
        if valid.0 == 0 {
            None
        } else {
            Some(valid.0.trailing_zeros() as usize)
        }
    }

    #[inline]
    pub const fn count_allowed(self, num_cpus: usize) -> u32 {
        self.intersect(Self::all_for_cpus(num_cpus)).0.count_ones()
    }
}

/// Entry stored in the EEVDF augmented treap (`SCHED_NORMAL` / `SCHED_BATCH`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct EevdfEntry {
    pub task_id: TaskId,
    /// Virtual eligible time (`ve` / `vruntime`).
    pub vruntime: i64,
    /// Virtual deadline (`vd = ve + vslice`).
    pub vdeadline: i64,
    /// Task lag saved across sleep/migration (`V - ve`).
    pub vlag: i64,
    pub weight: u64,
    pub slice_ns: u64,
    pub affinity: CpuMask,
    pub policy: SchedPolicy,
}

impl EevdfEntry {
    #[inline]
    pub const fn new(
        task_id: TaskId,
        vruntime: i64,
        weight: u64,
        slice_ns: u64,
        affinity: CpuMask,
        policy: SchedPolicy,
    ) -> Self {
        let vslice = calc_vslice(slice_ns, weight);
        Self {
            task_id,
            vruntime,
            vdeadline: vruntime.saturating_add(vslice),
            vlag: 0,
            weight,
            slice_ns,
            affinity,
            policy,
        }
    }

    #[inline]
    pub const fn key(&self) -> (i64, TaskId) {
        (self.vdeadline, self.task_id)
    }

    #[inline]
    pub const fn vslice(&self) -> i64 {
        calc_vslice(self.slice_ns, self.weight)
    }

    #[inline]
    pub const fn is_eligible(&self, vtime: i64) -> bool {
        self.vruntime <= vtime
    }
}

/// Entry stored in the real-time tier (`SCHED_FIFO` / `SCHED_RR`, priority `1..=99`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RtEntry {
    pub task_id: TaskId,
    pub policy: SchedPolicy,
    pub priority: u8,
    pub rr_remaining_ns: u64,
    pub affinity: CpuMask,
}

/// Entry stored in the `SCHED_IDLE` tier.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct IdleEntry {
    pub task_id: TaskId,
    pub affinity: CpuMask,
}

/// Unified runqueue entry across all scheduling classes.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RqEntry {
    Rt(RtEntry),
    Eevdf(EevdfEntry),
    Idle(IdleEntry),
}

impl RqEntry {
    #[inline]
    pub const fn task_id(&self) -> TaskId {
        match self {
            Self::Rt(e) => e.task_id,
            Self::Eevdf(e) => e.task_id,
            Self::Idle(e) => e.task_id,
        }
    }

    #[inline]
    pub const fn affinity(&self) -> CpuMask {
        match self {
            Self::Rt(e) => e.affinity,
            Self::Eevdf(e) => e.affinity,
            Self::Idle(e) => e.affinity,
        }
    }

    #[inline]
    pub const fn is_rt(&self) -> bool {
        matches!(self, Self::Rt(_))
    }
}

// ============================================================================
// Augmented EEVDF Treap (iterative, arena-backed, O(log n) earliest-eligible)
// ============================================================================

const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
struct TreapNode {
    entry: EevdfEntry,
    /// Randomized heap priority (max-heap: parent.prio >= child.prio).
    prio: u64,
    left: u32,
    right: u32,
    /// Augmented minimum `vruntime` in this subtree.
    min_vruntime: i64,
    /// Augmented bitwise OR of `affinity` masks in this subtree (for O(log n) stealing).
    affinity_union: u64,
    /// Subtree node count.
    size: u32,
    /// Whether this arena slot is currently occupied.
    alive: bool,
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Arena-backed augmented Treap implementing EEVDF task selection in `O(log n)`.
///
/// Ordered by `(vdeadline, task_id)` (BST invariant) and balanced by randomized
/// `prio` (max-heap invariant). Each node maintains:
/// - `min_vruntime`: minimum `vruntime` in its subtree (enables `O(log n)` earliest-eligible pick)
/// - `affinity_union`: bitwise OR of CPU affinity masks in its subtree (enables `O(log n)` work-stealing)
/// - `size`: subtree cardinality
pub struct EevdfTree {
    nodes: Vec<TreapNode>,
    free_list: Vec<u32>,
    root: u32,
    len: usize,
    total_weight: i128,
    weighted_vruntime_sum: i128,
    rng_state: u64,
}

impl Default for EevdfTree {
    fn default() -> Self {
        Self::new()
    }
}

impl EevdfTree {
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_list: Vec::new(),
            root: NONE,
            len: 0,
            total_weight: 0,
            weighted_vruntime_sum: 0,
            rng_state: 0x243F_6A88_85A3_08D3,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            free_list: Vec::with_capacity(cap),
            root: NONE,
            len: 0,
            total_weight: 0,
            weighted_vruntime_sum: 0,
            rng_state: 0x243F_6A88_85A3_08D3,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn total_weight(&self) -> i128 {
        self.total_weight
    }

    #[inline]
    pub fn weighted_vruntime_sum(&self) -> i128 {
        self.weighted_vruntime_sum
    }

    /// Weighted mean `vruntime` of all queued EEVDF tasks.
    /// Mathematically guaranteed to satisfy `min_vruntime <= avg_vruntime` whenever non-empty.
    #[inline]
    pub fn avg_vruntime(&self) -> Option<i64> {
        if self.total_weight <= 0 {
            None
        } else {
            Some((self.weighted_vruntime_sum / self.total_weight) as i64)
        }
    }

    /// Minimum `vruntime` among all queued tasks in `O(1)`.
    #[inline]
    pub fn min_vruntime(&self) -> Option<i64> {
        if self.root == NONE {
            None
        } else {
            Some(self.nodes[self.root as usize].min_vruntime)
        }
    }

    /// Bitwise union of CPU affinity masks across all queued tasks in `O(1)`.
    #[inline]
    pub fn affinity_union(&self) -> CpuMask {
        if self.root == NONE {
            CpuMask::EMPTY
        } else {
            CpuMask(self.nodes[self.root as usize].affinity_union)
        }
    }

    #[inline]
    fn next_prio(&mut self, task_id: TaskId, vdeadline: i64) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(
            self.rng_state
                ^ task_id.as_u64().wrapping_mul(0x517C_C1B7_2722_0A95)
                ^ (vdeadline as u64).rotate_left(17),
        )
    }

    fn alloc_node(&mut self, entry: EevdfEntry) -> u32 {
        let prio = self.next_prio(entry.task_id, entry.vdeadline);
        let node = TreapNode {
            min_vruntime: entry.vruntime,
            affinity_union: entry.affinity.bits(),
            entry,
            prio,
            left: NONE,
            right: NONE,
            size: 1,
            alive: true,
        };
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    #[inline]
    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize].alive = false;
        self.nodes[idx as usize].left = NONE;
        self.nodes[idx as usize].right = NONE;
        self.free_list.push(idx);
    }

    /// Recompute augmented fields (`min_vruntime`, `affinity_union`, `size`) for `idx` in `O(1)`.
    #[inline]
    fn pull_up(&mut self, idx: u32) {
        if idx == NONE {
            return;
        }
        let n = &self.nodes[idx as usize];
        let mut min_v = n.entry.vruntime;
        let mut aff = n.entry.affinity.bits();
        let mut sz = 1u32;
        let left = n.left;
        let right = n.right;
        if left != NONE {
            let l = &self.nodes[left as usize];
            if l.min_vruntime < min_v {
                min_v = l.min_vruntime;
            }
            aff |= l.affinity_union;
            sz += l.size;
        }
        if right != NONE {
            let r = &self.nodes[right as usize];
            if r.min_vruntime < min_v {
                min_v = r.min_vruntime;
            }
            aff |= r.affinity_union;
            sz += r.size;
        }
        let n_mut = &mut self.nodes[idx as usize];
        n_mut.min_vruntime = min_v;
        n_mut.affinity_union = aff;
        n_mut.size = sz;
    }

    #[inline]
    fn set_child(&mut self, parent: u32, is_right: bool, child: u32) {
        if parent == NONE {
            self.root = child;
        } else if is_right {
            self.nodes[parent as usize].right = child;
        } else {
            self.nodes[parent as usize].left = child;
        }
    }

    /// Rotate `p`'s left child `l` up above `p`. Returns `l`.
    #[inline]
    fn rotate_right(&mut self, p: u32) -> u32 {
        let l = self.nodes[p as usize].left;
        let lr = self.nodes[l as usize].right;
        self.nodes[p as usize].left = lr;
        self.nodes[l as usize].right = p;
        self.pull_up(p);
        self.pull_up(l);
        l
    }

    /// Rotate `p`'s right child `r` up above `p`. Returns `r`.
    #[inline]
    fn rotate_left(&mut self, p: u32) -> u32 {
        let r = self.nodes[p as usize].right;
        let rl = self.nodes[r as usize].left;
        self.nodes[p as usize].right = rl;
        self.nodes[r as usize].left = p;
        self.pull_up(p);
        self.pull_up(r);
        r
    }

    /// Insert an `EevdfEntry` in `O(log n)` without heap-allocating the traversal path.
    /// Returns `false` if an identical key already exists.
    pub fn insert(&mut self, entry: EevdfEntry) -> bool {
        let key = entry.key();
        let mut path_buf = [(0u32, false); 128];
        let mut path_len = 0usize;
        let mut overflow: Vec<(u32, bool)> = Vec::new();
        let mut cur = self.root;
        while cur != NONE {
            let cur_key = self.nodes[cur as usize].entry.key();
            if key == cur_key {
                return false;
            }
            let went_right = key > cur_key;
            if path_len < path_buf.len() {
                path_buf[path_len] = (cur, went_right);
                path_len += 1;
            } else {
                overflow.push((cur, went_right));
            }
            cur = if went_right {
                self.nodes[cur as usize].right
            } else {
                self.nodes[cur as usize].left
            };
        }

        let total_len = path_len + overflow.len();
        let get_step = |idx: usize| -> (u32, bool) {
            if idx < path_buf.len() {
                path_buf[idx]
            } else {
                overflow[idx - path_buf.len()]
            }
        };

        let new_idx = self.alloc_node(entry);
        let new_prio = self.nodes[new_idx as usize].prio;

        if total_len > 0 {
            let (parent, is_right) = get_step(total_len - 1);
            self.set_child(parent, is_right, new_idx);
        } else {
            self.root = new_idx;
        }

        // Bubble new_idx up via rotations while its priority exceeds its parent's.
        let mut i = total_len;
        while i > 0 {
            i -= 1;
            let (parent, went_right) = get_step(i);
            if new_prio > self.nodes[parent as usize].prio {
                let promoted = if went_right {
                    self.rotate_left(parent)
                } else {
                    self.rotate_right(parent)
                };
                if i > 0 {
                    let (gp, gp_right) = get_step(i - 1);
                    self.set_child(gp, gp_right, promoted);
                } else {
                    self.root = promoted;
                }
            } else {
                self.pull_up(parent);
                while i > 0 {
                    i -= 1;
                    let (anc, _) = get_step(i);
                    self.pull_up(anc);
                }
                break;
            }
        }

        self.len += 1;
        let w = entry.weight.max(1) as i128;
        self.total_weight += w;
        self.weighted_vruntime_sum += w * (entry.vruntime as i128);
        true
    }

    /// Remove an entry by its exact key `(vdeadline, task_id)` in `O(log n)` without
    /// heap-allocating the traversal path in steady state.
    pub fn remove(&mut self, vdeadline: i64, task_id: TaskId) -> Option<EevdfEntry> {
        let key = (vdeadline, task_id);
        let mut path_buf = [(0u32, false); 128];
        let mut path_len = 0usize;
        let mut overflow: Vec<(u32, bool)> = Vec::new();
        let mut cur = self.root;
        while cur != NONE {
            let cur_key = self.nodes[cur as usize].entry.key();
            if key == cur_key {
                break;
            }
            let went_right = key > cur_key;
            if path_len < path_buf.len() {
                path_buf[path_len] = (cur, went_right);
                path_len += 1;
            } else {
                overflow.push((cur, went_right));
            }
            cur = if went_right {
                self.nodes[cur as usize].right
            } else {
                self.nodes[cur as usize].left
            };
        }
        if cur == NONE {
            return None;
        }

        let target = cur;
        // Rotate target down until it has at most one child, preserving max-heap order.
        loop {
            let left = self.nodes[target as usize].left;
            let right = self.nodes[target as usize].right;
            let (parent, went_right) = if !overflow.is_empty() {
                *overflow.last().unwrap()
            } else if path_len > 0 {
                path_buf[path_len - 1]
            } else {
                (NONE, false)
            };

            if left == NONE {
                self.set_child(parent, went_right, right);
                break;
            } else if right == NONE {
                self.set_child(parent, went_right, left);
                break;
            } else if self.nodes[left as usize].prio >= self.nodes[right as usize].prio {
                let promoted = self.rotate_right(target);
                self.set_child(parent, went_right, promoted);
                // After rotate_right, `target` is now the right child of `promoted`.
                if path_len < path_buf.len() && overflow.is_empty() {
                    path_buf[path_len] = (promoted, true);
                    path_len += 1;
                } else {
                    overflow.push((promoted, true));
                }
            } else {
                let promoted = self.rotate_left(target);
                self.set_child(parent, went_right, promoted);
                // After rotate_left, `target` is now the left child of `promoted`.
                if path_len < path_buf.len() && overflow.is_empty() {
                    path_buf[path_len] = (promoted, false);
                    path_len += 1;
                } else {
                    overflow.push((promoted, false));
                }
            }
        }

        let removed = self.nodes[target as usize].entry;
        self.free_node(target);

        for &(anc, _) in overflow.iter().rev() {
            self.pull_up(anc);
        }
        for i in (0..path_len).rev() {
            self.pull_up(path_buf[i].0);
        }

        self.len -= 1;
        let w = removed.weight.max(1) as i128;
        self.total_weight -= w;
        self.weighted_vruntime_sum -= w * (removed.vruntime as i128);
        Some(removed)
    }

    /// Locate and remove an entry by `task_id` alone (fallback when `vdeadline` is unknown).
    pub fn remove_by_task_id(&mut self, task_id: TaskId) -> Option<EevdfEntry> {
        let mut found_deadline = None;
        for node in &self.nodes {
            if node.alive && node.entry.task_id == task_id {
                found_deadline = Some(node.entry.vdeadline);
                break;
            }
        }
        found_deadline.and_then(|vd| self.remove(vd, task_id))
    }

    /// Find the index of the node with smallest `(vdeadline, task_id)` satisfying
    /// `node.vruntime <= vtime` in `O(log n)` using subtree `min_vruntime`.
    fn find_earliest_eligible_idx(&self, vtime: i64) -> Option<u32> {
        let mut cur = self.root;
        while cur != NONE {
            let n = &self.nodes[cur as usize];
            if n.left != NONE && self.nodes[n.left as usize].min_vruntime <= vtime {
                cur = n.left;
                continue;
            }
            if n.entry.vruntime <= vtime {
                return Some(cur);
            }
            if n.right != NONE && self.nodes[n.right as usize].min_vruntime <= vtime {
                cur = n.right;
                continue;
            }
            return None;
        }
        None
    }

    /// Find the leftmost (earliest virtual deadline overall) node index in `O(log n)`.
    fn find_leftmost_idx(&self) -> Option<u32> {
        let mut cur = self.root;
        if cur == NONE {
            return None;
        }
        while self.nodes[cur as usize].left != NONE {
            cur = self.nodes[cur as usize].left;
        }
        Some(cur)
    }

    /// Peek the earliest-deadline eligible task (`vruntime <= vtime`) in `O(log n)`.
    pub fn peek_earliest_eligible(&self, vtime: i64) -> Option<&EevdfEntry> {
        self.find_earliest_eligible_idx(vtime)
            .map(|idx| &self.nodes[idx as usize].entry)
    }

    /// Pop the earliest-deadline eligible task (`vruntime <= vtime`) in `O(log n)`.
    /// Falls back to the earliest-deadline task if `vtime` lags behind `min_vruntime`.
    pub fn pop_earliest_eligible(&mut self, vtime: i64) -> Option<EevdfEntry> {
        let idx = self
            .find_earliest_eligible_idx(vtime)
            .or_else(|| self.find_leftmost_idx())?;
        let key = self.nodes[idx as usize].entry.key();
        self.remove(key.0, key.1)
    }

    /// Pop a task allowed to run on `target_cpu` in `O(log n)` using `affinity_union`.
    /// Prefers the latest-deadline matching task so the source CPU keeps its most urgent work.
    pub fn pop_stealable(&mut self, target_cpu: usize) -> Option<EevdfEntry> {
        if self.root == NONE || target_cpu >= MAX_CPUS {
            return None;
        }
        let cpu_bit = 1u64 << target_cpu;
        if (self.nodes[self.root as usize].affinity_union & cpu_bit) == 0 {
            return None;
        }
        let mut cur = self.root;
        while cur != NONE {
            let n = &self.nodes[cur as usize];
            if n.right != NONE && (self.nodes[n.right as usize].affinity_union & cpu_bit) != 0 {
                cur = n.right;
                continue;
            }
            if (n.entry.affinity.bits() & cpu_bit) != 0 {
                let key = n.entry.key();
                return self.remove(key.0, key.1);
            }
            if n.left != NONE && (self.nodes[n.left as usize].affinity_union & cpu_bit) != 0 {
                cur = n.left;
                continue;
            }
            return None;
        }
        None
    }

    /// Return the current height of the treap (diagnostic / invariant testing).
    pub fn height(&self) -> usize {
        fn rec(nodes: &[TreapNode], idx: u32) -> usize {
            if idx == NONE {
                0
            } else {
                let n = &nodes[idx as usize];
                1 + rec(nodes, n.left).max(rec(nodes, n.right))
            }
        }
        rec(&self.nodes, self.root)
    }

    /// Exhaustively verify all BST, max-heap, and augmented invariants.
    pub fn verify_invariants(&self) -> Result<(), &'static str> {
        fn check(
            nodes: &[TreapNode],
            idx: u32,
            min_key: Option<(i64, TaskId)>,
            max_key: Option<(i64, TaskId)>,
        ) -> Result<(u32, i64, u64, i128, i128), &'static str> {
            if idx == NONE {
                return Ok((0, i64::MAX, 0, 0, 0));
            }
            let n = &nodes[idx as usize];
            if !n.alive {
                return Err("dead node reachable from root");
            }
            let k = n.entry.key();
            if let Some(lo) = min_key {
                if k <= lo {
                    return Err("BST lower bound violated");
                }
            }
            if let Some(hi) = max_key {
                if k >= hi {
                    return Err("BST upper bound violated");
                }
            }
            if n.left != NONE && nodes[n.left as usize].prio > n.prio {
                return Err("treap heap invariant violated on left child");
            }
            if n.right != NONE && nodes[n.right as usize].prio > n.prio {
                return Err("treap heap invariant violated on right child");
            }
            let (lsz, lmin, laff, lw, lvsum) = check(nodes, n.left, min_key, Some(k))?;
            let (rsz, rmin, raff, rw, rvsum) = check(nodes, n.right, Some(k), max_key)?;

            let exp_sz = 1 + lsz + rsz;
            let exp_min = n.entry.vruntime.min(lmin).min(rmin);
            let exp_aff = n.entry.affinity.bits() | laff | raff;
            if n.size != exp_sz {
                return Err("augmented size mismatch");
            }
            if n.min_vruntime != exp_min {
                return Err("augmented min_vruntime mismatch");
            }
            if n.affinity_union != exp_aff {
                return Err("augmented affinity_union mismatch");
            }
            let w = n.entry.weight.max(1) as i128;
            Ok((
                exp_sz,
                exp_min,
                exp_aff,
                lw + rw + w,
                lvsum + rvsum + w * (n.entry.vruntime as i128),
            ))
        }

        let (sz, _, _, tw, vsum) = check(&self.nodes, self.root, None, None)?;
        if sz as usize != self.len {
            return Err("tree len mismatch");
        }
        if tw != self.total_weight {
            return Err("total_weight mismatch");
        }
        if vsum != self.weighted_vruntime_sum {
            return Err("weighted_vruntime_sum mismatch");
        }
        Ok(())
    }
}

// ============================================================================
// Real-Time Tier (SCHED_FIFO / SCHED_RR, priority 1..=99, O(1) bitmap dispatch)
// ============================================================================

/// Fixed-priority real-time runqueue supporting POSIX priorities `1..=99`.
pub struct RtRunQueue {
    /// Two 64-bit bitmasks indexing priorities `1..=99` (`bit = prio - 1`).
    bitmap: [u64; 2],
    queues: Vec<VecDeque<RtEntry>>,
    len: usize,
}

impl Default for RtRunQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl RtRunQueue {
    pub fn new() -> Self {
        let mut queues = Vec::with_capacity(NUM_RT_PRIOS);
        for _ in 0..NUM_RT_PRIOS {
            queues.push(VecDeque::new());
        }
        Self {
            bitmap: [0; 2],
            queues,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn clamp_prio(prio: u8) -> usize {
        (prio.clamp(MIN_RT_PRIO, MAX_RT_PRIO) - 1) as usize
    }

    #[inline]
    fn set_bit(&mut self, idx: usize) {
        self.bitmap[idx / 64] |= 1u64 << (idx % 64);
    }

    #[inline]
    fn clear_bit(&mut self, idx: usize) {
        self.bitmap[idx / 64] &= !(1u64 << (idx % 64));
    }

    /// Return the highest active priority (`1..=99`) in `O(1)`.
    #[inline]
    pub fn highest_priority(&self) -> Option<u8> {
        if self.bitmap[1] != 0 {
            let bit = 63 - self.bitmap[1].leading_zeros() as usize;
            Some((64 + bit + 1) as u8)
        } else if self.bitmap[0] != 0 {
            let bit = 63 - self.bitmap[0].leading_zeros() as usize;
            Some((bit + 1) as u8)
        } else {
            None
        }
    }

    /// Enqueue an RT entry at the tail of its priority level.
    pub fn enqueue_back(&mut self, mut entry: RtEntry) {
        entry.priority = entry.priority.clamp(MIN_RT_PRIO, MAX_RT_PRIO);
        let idx = Self::clamp_prio(entry.priority);
        self.queues[idx].push_back(entry);
        self.set_bit(idx);
        self.len += 1;
    }

    /// Enqueue a preempted `SCHED_FIFO` entry at the head of its priority level.
    pub fn enqueue_front(&mut self, mut entry: RtEntry) {
        entry.priority = entry.priority.clamp(MIN_RT_PRIO, MAX_RT_PRIO);
        let idx = Self::clamp_prio(entry.priority);
        self.queues[idx].push_front(entry);
        self.set_bit(idx);
        self.len += 1;
    }

    /// Pop the highest-priority runnable RT entry in `O(1)`.
    pub fn pop_highest(&mut self) -> Option<RtEntry> {
        let prio = self.highest_priority()?;
        let idx = (prio - 1) as usize;
        let entry = self.queues[idx].pop_front()?;
        if self.queues[idx].is_empty() {
            self.clear_bit(idx);
        }
        self.len -= 1;
        Some(entry)
    }

    /// Remove a specific task from the RT queues if present.
    pub fn remove_task(&mut self, task_id: TaskId) -> Option<RtEntry> {
        if self.len == 0 {
            return None;
        }
        for word_idx in 0..2 {
            let mut bits = self.bitmap[word_idx];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = word_idx * 64 + tz;
                if idx < NUM_RT_PRIOS {
                    if let Some(pos) = self.queues[idx]
                        .iter()
                        .position(|e| e.task_id == task_id)
                    {
                        let entry = self.queues[idx].remove(pos)?;
                        if self.queues[idx].is_empty() {
                            self.clear_bit(idx);
                        }
                        self.len -= 1;
                        return Some(entry);
                    }
                }
            }
        }
        None
    }

    /// Pop a queued RT task whose affinity permits `target_cpu` (prefers highest priority).
    pub fn pop_stealable(&mut self, target_cpu: usize) -> Option<RtEntry> {
        if self.len == 0 || target_cpu >= MAX_CPUS {
            return None;
        }
        for word_idx in (0..2).rev() {
            let mut bits = self.bitmap[word_idx];
            while bits != 0 {
                let bit = 63 - bits.leading_zeros() as usize;
                bits &= !(1u64 << bit);
                let idx = word_idx * 64 + bit;
                if idx < NUM_RT_PRIOS {
                    if let Some(pos) = self.queues[idx]
                        .iter()
                        .position(|e| e.affinity.allows(target_cpu))
                    {
                        let entry = self.queues[idx].remove(pos)?;
                        if self.queues[idx].is_empty() {
                            self.clear_bit(idx);
                        }
                        self.len -= 1;
                        return Some(entry);
                    }
                }
            }
        }
        None
    }
}

// ============================================================================
// Per-CPU RunQueue & SMP Work-Stealing Scheduler Core
// ============================================================================

/// Snapshot of the currently executing task on a CPU for preemption decisions.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RunningTaskMeta {
    Rt(RtEntry),
    Eevdf(EevdfEntry),
    Idle(IdleEntry),
}

/// Outcome returned by [`SmpRunQueues::on_tick`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TickOutcome {
    pub need_resched: bool,
    pub updated_vruntime: Option<i64>,
    pub updated_vdeadline: Option<i64>,
    pub updated_rr_remaining_ns: Option<u64>,
}

struct CpuRqInner {
    rt: RtRunQueue,
    eevdf: EevdfTree,
    idle: VecDeque<IdleEntry>,
    vtime: i64,
    clock_ns: u64,
    running: Option<RunningTaskMeta>,
}

impl CpuRqInner {
    fn new() -> Self {
        Self {
            rt: RtRunQueue::new(),
            eevdf: EevdfTree::with_capacity(64),
            idle: VecDeque::new(),
            vtime: 0,
            clock_ns: 0,
            running: None,
        }
    }

    #[inline]
    fn queued_count(&self) -> usize {
        self.rt.len() + self.eevdf.len() + self.idle.len()
    }

    /// Recompute `vtime` using queued EEVDF tasks (plus any running EEVDF task).
    fn sync_vtime(&mut self, include_running: bool) -> i64 {
        let mut tw = self.eevdf.total_weight();
        let mut vsum = self.eevdf.weighted_vruntime_sum();
        if include_running {
            if let Some(RunningTaskMeta::Eevdf(ref cur)) = self.running {
                let w = cur.weight.max(1) as i128;
                tw += w;
                vsum += w * (cur.vruntime as i128);
            }
        }
        if tw > 0 {
            self.vtime = (vsum / tw) as i64;
        }
        self.vtime
    }

    /// Compute whether newly enqueued `entry` should preempt the currently executing task.
    fn should_preempt_running(&self, entry: &RqEntry) -> bool {
        let Some(ref cur) = self.running else {
            return true;
        };
        match (entry, cur) {
            (RqEntry::Rt(new_rt), RunningTaskMeta::Rt(cur_rt)) => {
                new_rt.priority > cur_rt.priority
            }
            (RqEntry::Rt(_), _) => true,
            (RqEntry::Eevdf(_), RunningTaskMeta::Rt(_)) => false,
            (RqEntry::Eevdf(new_e), RunningTaskMeta::Eevdf(cur_e)) => {
                new_e.is_eligible(self.vtime) && new_e.vdeadline < cur_e.vdeadline
            }
            (RqEntry::Eevdf(_), RunningTaskMeta::Idle(_)) => true,
            (RqEntry::Idle(_), _) => false,
        }
    }
}

/// Cache-line-isolated per-CPU runqueue.
pub struct CpuRunQueue {
    cpu_id: usize,
    nr_queued: AtomicUsize,
    has_running: AtomicBool,
    need_resched: AtomicBool,
    preempt_count: AtomicU32,
    current_task: AtomicU64,
    /// Packed `(pid << 32) | tid` for single-instruction tear-free identity reads (`0` if idle).
    current_pid_tid: AtomicU64,
    tick_count: AtomicU64,
    steal_count: AtomicU64,
    context_switches: AtomicU64,
    inner: IrqSpinLock<CpuRqInner>,
}

impl CpuRunQueue {
    pub fn new(cpu_id: usize) -> Self {
        Self {
            cpu_id,
            nr_queued: AtomicUsize::new(0),
            has_running: AtomicBool::new(false),
            need_resched: AtomicBool::new(false),
            preempt_count: AtomicU32::new(0),
            current_task: AtomicU64::new(TaskId::INVALID.as_u64()),
            current_pid_tid: AtomicU64::new(0),
            tick_count: AtomicU64::new(0),
            steal_count: AtomicU64::new(0),
            context_switches: AtomicU64::new(0),
            inner: IrqSpinLock::with_rank(CpuRqInner::new(), LockRank::Sched),
        }
    }

    #[inline]
    pub fn cpu_id(&self) -> usize {
        self.cpu_id
    }

    #[inline]
    pub fn nr_queued(&self) -> usize {
        self.nr_queued.load(Ordering::Acquire)
    }

    #[inline]
    pub fn total_load(&self) -> usize {
        self.nr_queued.load(Ordering::Acquire)
            + usize::from(self.has_running.load(Ordering::Acquire))
    }

    #[inline]
    pub fn current_task_id(&self) -> TaskId {
        TaskId::new(self.current_task.load(Ordering::Acquire))
    }

    /// Lock-free tear-free `(pid, tid)` of the task currently running on this CPU (`(0, 0)` if idle).
    #[inline]
    pub fn current_pid_tid(&self) -> (Pid, Tid) {
        let packed = self.current_pid_tid.load(Ordering::Acquire);
        ((packed >> 32) as Pid, (packed & 0xFFFF_FFFF) as Tid)
    }

    /// Lock-free cached `tgid` (`PID`) of the task currently running on this CPU (`0` if idle).
    #[inline]
    pub fn current_pid(&self) -> Pid {
        (self.current_pid_tid.load(Ordering::Acquire) >> 32) as Pid
    }

    /// Lock-free cached `tid` of the task currently running on this CPU (`0` if idle).
    #[inline]
    pub fn current_tid(&self) -> Tid {
        (self.current_pid_tid.load(Ordering::Acquire) & 0xFFFF_FFFF) as Tid
    }

    #[inline]
    pub fn set_current_task_id(&self, tid: TaskId) {
        self.current_task.store(tid.as_u64(), Ordering::Release);
        self.has_running
            .store(tid != TaskId::INVALID, Ordering::Release);
    }

    #[inline]
    pub fn set_current_identity(&self, task_id: TaskId, pid: Pid, tid: Tid) {
        let packed = (((pid as u32) as u64) << 32) | ((tid as u32) as u64);
        self.current_pid_tid.store(packed, Ordering::Release);
        self.current_task.store(task_id.as_u64(), Ordering::Release);
        self.has_running
            .store(task_id != TaskId::INVALID, Ordering::Release);
    }

    #[inline]
    pub fn set_need_resched(&self) {
        self.need_resched.store(true, Ordering::Release);
    }

    #[inline]
    pub fn clear_need_resched(&self) {
        self.need_resched.store(false, Ordering::Release);
    }

    #[inline]
    pub fn need_resched(&self) -> bool {
        self.need_resched.load(Ordering::Acquire)
    }

    #[inline]
    pub fn take_need_resched(&self) -> bool {
        self.need_resched.swap(false, Ordering::AcqRel)
    }

    #[inline]
    pub fn preempt_disable(&self) {
        self.preempt_count.fetch_add(1, Ordering::Acquire);
    }

    #[inline]
    pub fn preempt_enable(&self) {
        let prev = self.preempt_count.fetch_sub(1, Ordering::Release);
        debug_assert!(prev > 0, "preempt_enable underflow");
    }

    #[inline]
    pub fn preempt_count(&self) -> u32 {
        self.preempt_count.load(Ordering::Acquire)
    }

    #[inline]
    pub fn can_preempt(&self) -> bool {
        self.preempt_count.load(Ordering::Acquire) == 0 && self.need_resched.load(Ordering::Acquire)
    }

    #[inline]
    pub fn tick_count(&self) -> u64 {
        self.tick_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn steal_count(&self) -> u64 {
        self.steal_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn context_switches(&self) -> u64 {
        self.context_switches.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn record_context_switch(&self) {
        self.context_switches.fetch_add(1, Ordering::Relaxed);
    }

    pub fn vtime(&self) -> i64 {
        self.inner.lock().vtime
    }
}

/// SMP array of cache-line-isolated per-CPU runqueues with non-blocking work-stealing.
pub struct SmpRunQueues {
    cpus: Vec<CachePadded<CpuRunQueue>>,
}

impl SmpRunQueues {
    pub fn new(num_cpus: usize) -> Self {
        let count = num_cpus.clamp(1, MAX_CPUS);
        let mut cpus = Vec::with_capacity(count);
        for id in 0..count {
            cpus.push(CachePadded::new(CpuRunQueue::new(id)));
        }
        Self { cpus }
    }

    #[inline]
    pub fn num_cpus(&self) -> usize {
        self.cpus.len()
    }

    #[inline]
    pub fn cpu(&self, cpu_id: usize) -> &CpuRunQueue {
        &self.cpus[cpu_id % self.cpus.len()]
    }

    /// Choose the best target CPU permitted by `affinity`, balancing cache warmth and load.
    pub fn select_target_cpu(&self, affinity: CpuMask, preferred_cpu: usize) -> usize {
        let n = self.cpus.len();
        let pref = preferred_cpu % n;
        let mut best_cpu = None;
        let mut best_load = usize::MAX;

        for c in 0..n {
            if !affinity.allows(c) {
                continue;
            }
            let load = self.cpus[c].total_load();
            if load < best_load {
                best_load = load;
                best_cpu = Some(c);
            }
        }

        if affinity.allows(pref) {
            let pref_load = self.cpus[pref].total_load();
            // Keep cache locality unless another allowed CPU is strictly less loaded by >= 1 (when idle) or >= 2.
            if pref_load == 0 || (pref_load <= best_load.saturating_add(1) && best_load > 0) {
                return pref;
            }
        }

        best_cpu.unwrap_or(0)
    }

    /// Place an EEVDF task onto CPU `cpu`'s virtual clock using its saved `vlag` (clamped).
    pub fn place_eevdf_entity(&self, cpu: usize, entry: &mut EevdfEntry) {
        let rq = self.cpu(cpu);
        let inner = rq.inner.lock();
        let max_lag = entry.vslice().saturating_mul(2);
        let lag = entry.vlag.clamp(-max_lag, max_lag);
        entry.vruntime = inner.vtime.saturating_sub(lag);
        entry.vdeadline = entry.vruntime.saturating_add(entry.vslice());
        entry.vlag = lag;
    }

    /// Enqueue `entry` onto CPU `cpu`'s runqueue.
    ///
    /// If `place_on_vtime` is true for an EEVDF task (wakeup or fresh migration), its
    /// `vruntime` is placed relative to `cpu`'s `vtime` using its clamped `vlag`.
    /// Returns `true` if `need_resched` was raised on `cpu`.
    pub fn enqueue(
        &self,
        cpu: usize,
        mut entry: RqEntry,
        place_on_vtime: bool,
        front_if_fifo: bool,
    ) -> bool {
        let rq = self.cpu(cpu);
        let mut inner = rq.inner.lock();

        match &mut entry {
            RqEntry::Rt(rt) => {
                if front_if_fifo && rt.policy == SchedPolicy::Fifo {
                    inner.rt.enqueue_front(*rt);
                } else {
                    inner.rt.enqueue_back(*rt);
                }
            }
            RqEntry::Eevdf(ev) => {
                if place_on_vtime {
                    let max_lag = ev.vslice().saturating_mul(2);
                    let lag = ev.vlag.clamp(-max_lag, max_lag);
                    ev.vruntime = inner.vtime.saturating_sub(lag);
                    ev.vdeadline = ev.vruntime.saturating_add(ev.vslice());
                    ev.vlag = lag;
                }
                inner.eevdf.insert(*ev);
                inner.sync_vtime(true);
            }
            RqEntry::Idle(id) => {
                inner.idle.push_back(*id);
            }
        }

        rq.nr_queued.store(inner.queued_count(), Ordering::Release);
        let preempt = inner.should_preempt_running(&entry);
        if preempt {
            rq.set_need_resched();
        }
        preempt
    }

    /// Remove a specific task from CPU `cpu`'s runqueue if queued there.
    pub fn remove_from_cpu(&self, cpu: usize, task_id: TaskId, hint_vdeadline: Option<i64>) -> Option<RqEntry> {
        let rq = self.cpu(cpu);
        if rq.nr_queued() == 0 {
            return None;
        }
        let mut inner = rq.inner.lock();

        if let Some(rt) = inner.rt.remove_task(task_id) {
            rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            return Some(RqEntry::Rt(rt));
        }

        let ev_removed = match hint_vdeadline {
            Some(vd) => inner
                .eevdf
                .remove(vd, task_id)
                .or_else(|| inner.eevdf.remove_by_task_id(task_id)),
            None => inner.eevdf.remove_by_task_id(task_id),
        };
        if let Some(mut ev) = ev_removed {
            let max_lag = ev.vslice().saturating_mul(2);
            ev.vlag = inner.vtime.saturating_sub(ev.vruntime).clamp(-max_lag, max_lag);
            inner.sync_vtime(true);
            rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            return Some(RqEntry::Eevdf(ev));
        }

        if let Some(pos) = inner.idle.iter().position(|e| e.task_id == task_id) {
            let id = inner.idle.remove(pos)?;
            rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            return Some(RqEntry::Idle(id));
        }

        None
    }

    /// Record what task metadata is currently running on `cpu` (or `None` if idle),
    /// preserving any already-cached `(pid, tid)` when updating metadata in place.
    pub fn set_running(&self, cpu: usize, running: Option<RunningTaskMeta>) {
        let rq = self.cpu(cpu);
        let mut inner = rq.inner.lock();
        let tid = match running {
            Some(RunningTaskMeta::Rt(ref e)) => e.task_id,
            Some(RunningTaskMeta::Eevdf(ref e)) => e.task_id,
            Some(RunningTaskMeta::Idle(ref e)) => e.task_id,
            None => TaskId::INVALID,
        };
        inner.running = running;
        inner.sync_vtime(true);
        if tid == TaskId::INVALID {
            rq.set_current_identity(TaskId::INVALID, 0, 0);
        } else {
            rq.set_current_task_id(tid);
        }
    }

    /// Record what task metadata and `(pid, tid)` identity are currently running on `cpu`.
    pub fn set_running_with_ids(
        &self,
        cpu: usize,
        running: Option<RunningTaskMeta>,
        pid: Pid,
        tid: Tid,
    ) {
        let rq = self.cpu(cpu);
        let mut inner = rq.inner.lock();
        let task_id = match running {
            Some(RunningTaskMeta::Rt(ref e)) => e.task_id,
            Some(RunningTaskMeta::Eevdf(ref e)) => e.task_id,
            Some(RunningTaskMeta::Idle(ref e)) => e.task_id,
            None => TaskId::INVALID,
        };
        inner.running = running;
        inner.sync_vtime(true);
        if task_id == TaskId::INVALID {
            rq.set_current_identity(TaskId::INVALID, 0, 0);
        } else {
            rq.set_current_identity(task_id, pid, tid);
        }
    }

    /// Clear `running` on `cpu` and return its up-to-date metadata (including lag for EEVDF).
    pub fn take_running(&self, cpu: usize) -> Option<RunningTaskMeta> {
        let rq = self.cpu(cpu);
        let mut inner = rq.inner.lock();
        let mut prev = inner.running.take();
        if let Some(RunningTaskMeta::Eevdf(ref mut ev)) = prev {
            let max_lag = ev.vslice().saturating_mul(2);
            ev.vlag = inner.vtime.saturating_sub(ev.vruntime).clamp(-max_lag, max_lag);
        }
        inner.sync_vtime(false);
        rq.set_current_identity(TaskId::INVALID, 0, 0);
        prev
    }

    /// Atomically clear `running` on `cpu` AND pop the next local runnable task in a SINGLE
    /// runqueue lock acquisition (fast path for blocking / exiting context switches).
    pub fn take_running_and_pick_local(
        &self,
        cpu: usize,
    ) -> (Option<RunningTaskMeta>, Option<RqEntry>) {
        let rq = self.cpu(cpu);
        let mut inner = rq.inner.lock();
        let mut prev = inner.running.take();
        if let Some(RunningTaskMeta::Eevdf(ref mut ev)) = prev {
            let max_lag = ev.vslice().saturating_mul(2);
            ev.vlag = inner.vtime.saturating_sub(ev.vruntime).clamp(-max_lag, max_lag);
        }
        let vtime = inner.sync_vtime(false);
        rq.set_current_identity(TaskId::INVALID, 0, 0);

        let next = if let Some(rt) = inner.rt.pop_highest() {
            rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            Some(RqEntry::Rt(rt))
        } else if !inner.eevdf.is_empty() {
            let ev = inner.eevdf.pop_earliest_eligible(vtime);
            if ev.is_some() {
                rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            }
            ev.map(RqEntry::Eevdf)
        } else if let Some(id) = inner.idle.pop_front() {
            rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            Some(RqEntry::Idle(id))
        } else {
            None
        };

        (prev, next)
    }

    /// Pick the next runnable task from `cpu`'s local runqueue (RT > EEVDF > Idle).
    pub fn pick_next_local(&self, cpu: usize) -> Option<RqEntry> {
        let rq = self.cpu(cpu);
        if rq.nr_queued() == 0 {
            return None;
        }
        let mut inner = rq.inner.lock();

        if let Some(rt) = inner.rt.pop_highest() {
            rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            return Some(RqEntry::Rt(rt));
        }

        if !inner.eevdf.is_empty() {
            let vtime = inner.sync_vtime(false);
            if let Some(ev) = inner.eevdf.pop_earliest_eligible(vtime) {
                rq.nr_queued.store(inner.queued_count(), Ordering::Release);
                return Some(RqEntry::Eevdf(ev));
            }
        }

        if let Some(id) = inner.idle.pop_front() {
            rq.nr_queued.store(inner.queued_count(), Ordering::Release);
            return Some(RqEntry::Idle(id));
        }

        None
    }

    /// Non-blocking cross-CPU work-stealing for idle CPU `dst_cpu`.
    ///
    /// Scans busy remote CPUs in descending load order and acquires each victim's lock via
    /// `try_lock()` (never spinning on a contended remote runqueue). Returns `(victim_cpu, entry)`.
    pub fn try_steal(&self, dst_cpu: usize) -> Option<(usize, RqEntry)> {
        let n = self.cpus.len();
        if n <= 1 || dst_cpu >= n {
            return None;
        }

        // Collect candidate victims with queued runnable tasks, busiest first.
        let mut candidates: [(usize, usize); MAX_CPUS] = [(0, 0); MAX_CPUS];
        let mut cand_len = 0usize;
        for offset in 1..n {
            let c = (dst_cpu + offset) % n;
            let q = self.cpus[c].nr_queued();
            if q > 0 {
                candidates[cand_len] = (c, q);
                cand_len += 1;
            }
        }
        if cand_len == 0 {
            return None;
        }

        // Insertion sort small candidate slice (<= 63) by descending queued load.
        for i in 1..cand_len {
            let key = candidates[i];
            let mut j = i;
            while j > 0 && candidates[j - 1].1 < key.1 {
                candidates[j] = candidates[j - 1];
                j -= 1;
            }
            candidates[j] = key;
        }

        for &(victim_cpu, _) in &candidates[..cand_len] {
            let victim = &self.cpus[victim_cpu];
            let Some(mut v_inner) = victim.inner.try_lock() else {
                // Non-blocking: skip contended victim immediately.
                continue;
            };

            let stolen = if let Some(rt) = v_inner.rt.pop_stealable(dst_cpu) {
                Some(RqEntry::Rt(rt))
            } else if let Some(mut ev) = v_inner.eevdf.pop_stealable(dst_cpu) {
                let max_lag = ev.vslice().saturating_mul(2);
                ev.vlag = v_inner
                    .vtime
                    .saturating_sub(ev.vruntime)
                    .clamp(-max_lag, max_lag);
                v_inner.sync_vtime(true);
                Some(RqEntry::Eevdf(ev))
            } else if let Some(pos) = v_inner
                .idle
                .iter()
                .position(|e| e.affinity.allows(dst_cpu))
            {
                v_inner.idle.remove(pos).map(RqEntry::Idle)
            } else {
                None
            };

            if let Some(mut entry) = stolen {
                victim
                    .nr_queued
                    .store(v_inner.queued_count(), Ordering::Release);
                drop(v_inner);

                // Normalize stolen EEVDF task onto destination CPU's virtual clock.
                if let RqEntry::Eevdf(ref mut ev) = entry {
                    self.place_eevdf_entity(dst_cpu, ev);
                }
                self.cpus[dst_cpu]
                    .steal_count
                    .fetch_add(1, Ordering::Relaxed);
                return Some((victim_cpu, entry));
            }
        }

        None
    }

    /// Advance accounting on CPU `cpu` by `delta_ns` and evaluate preemption (`need_resched`).
    pub fn on_tick(&self, cpu: usize, delta_ns: u64) -> TickOutcome {
        let rq = self.cpu(cpu);
        rq.tick_count.fetch_add(1, Ordering::Relaxed);

        let mut inner = rq.inner.lock();
        inner.clock_ns = inner.clock_ns.saturating_add(delta_ns);

        let mut out = TickOutcome::default();

        match inner.running {
            Some(RunningTaskMeta::Rt(mut cur_rt)) => {
                let higher_rt_waiting = inner
                    .rt
                    .highest_priority()
                    .map_or(false, |p| p > cur_rt.priority);
                let same_or_higher_waiting = inner
                    .rt
                    .highest_priority()
                    .map_or(false, |p| p >= cur_rt.priority);

                if cur_rt.policy == SchedPolicy::Rr {
                    if delta_ns >= cur_rt.rr_remaining_ns {
                        cur_rt.rr_remaining_ns = RR_QUANTUM_NS;
                        if same_or_higher_waiting {
                            out.need_resched = true;
                        }
                    } else {
                        cur_rt.rr_remaining_ns -= delta_ns;
                        if higher_rt_waiting {
                            out.need_resched = true;
                        }
                    }
                    out.updated_rr_remaining_ns = Some(cur_rt.rr_remaining_ns);
                } else if higher_rt_waiting {
                    // SCHED_FIFO: only preempted by strictly higher priority RT task.
                    out.need_resched = true;
                }
                inner.running = Some(RunningTaskMeta::Rt(cur_rt));
            }
            Some(RunningTaskMeta::Eevdf(mut cur_ev)) => {
                let dv = calc_delta_vruntime(delta_ns, cur_ev.weight);
                cur_ev.vruntime = cur_ev.vruntime.saturating_add(dv);

                let slice_expired = cur_ev.vruntime >= cur_ev.vdeadline;
                if slice_expired {
                    cur_ev.vdeadline = cur_ev.vruntime.saturating_add(cur_ev.vslice());
                }

                inner.running = Some(RunningTaskMeta::Eevdf(cur_ev));
                let vtime = inner.sync_vtime(true);

                if !inner.rt.is_empty() {
                    out.need_resched = true;
                } else if slice_expired && !inner.eevdf.is_empty() {
                    out.need_resched = true;
                } else if let Some(best) = inner.eevdf.peek_earliest_eligible(vtime) {
                    if best.vdeadline < cur_ev.vdeadline {
                        out.need_resched = true;
                    }
                }

                out.updated_vruntime = Some(cur_ev.vruntime);
                out.updated_vdeadline = Some(cur_ev.vdeadline);
            }
            Some(RunningTaskMeta::Idle(_)) => {
                if !inner.rt.is_empty() || !inner.eevdf.is_empty() {
                    out.need_resched = true;
                }
            }
            None => {
                if inner.queued_count() > 0 {
                    out.need_resched = true;
                }
            }
        }

        if out.need_resched {
            rq.set_need_resched();
        }
        out
    }

    /// Inspect EEVDF tree invariant health on `cpu` (for unit/stress tests).
    pub fn verify_cpu_invariants(&self, cpu: usize) -> Result<(), &'static str> {
        self.cpu(cpu).inner.lock().eevdf.verify_invariants()
    }
}
