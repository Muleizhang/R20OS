//! Per-process virtual [`AddressSpace`] implementing [`AddressSpaceOps`]:
//! - `mmap` / `munmap` / `mprotect` / `mremap` / `brk` / `madvise`
//! - Demand paging (anonymous & file-backed)
//! - 2 MiB Transparent Huge Pages (THP) with automatic split/demote on partial `munmap`,
//!   partial `mprotect`, `mremap` misalignment, and shared COW write faults
//! - Copy-on-Write `fork` (`clone_cow`) for both 4 KiB and 2 MiB mappings
//! - Batched local + remote SMP TLB shootdown tracking ([`TlbBatch`])

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, PageFaultInfo, PageTableOps};
use r20_core::mm_iface::{
    AddressSpaceOps, FrameAllocatorOps, FrameOrder, FrameRef, MmapFlags, MmapProt, VmaKind,
};
use r20_core::services::KernelServices;
use r20_core::sync::{current_cpu_id, CachePadded, LockRank, PerCpu, SpinLock, MAX_CPUS};
use r20_core::vfs_iface::FileOps;

use crate::buddy::{global_buddy, is_2m_frame_exclusive, split_2m_frame_ref, PAGES_PER_2M};
use crate::memfd::MemfdFile;
use crate::vma::{madv, AccessAdvice, HugePageAdvice, Vma, VmaAdvice, VmaTree};

/// Linux `mremap(2)` flags.
pub const MREMAP_MAYMOVE: u32 = 1;
pub const MREMAP_FIXED: u32 = 2;
pub const MREMAP_DONTUNMAP: u32 = 4;
const KNOWN_MREMAP_FLAGS: u32 = MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP;

/// User virtual address bounds:
/// - 48-bit paging (`x86_64`, `aarch64`): `USER_VA_MAX_48BIT = 0x0000_7FFF_FFFF_F000`
/// - 39-bit / Sv39-safe (`riscv64`, `loongarch64`): `USER_VA_MAX_39BIT = 0x0000_003F_FFFF_F000`
pub const USER_VA_MIN: VirtAddr = VirtAddr::new(0x0001_0000);
pub const USER_VA_MAX_48BIT: VirtAddr = VirtAddr::new(0x0000_7FFF_FFFF_F000);
pub const USER_VA_MAX_39BIT: VirtAddr = VirtAddr::new(0x0000_003F_FFFF_F000);
pub const USER_VA_MAX: VirtAddr = user_va_max_for_arch(ArchKind::current());
pub const DEFAULT_MMAP_BASE: VirtAddr = default_mmap_base_for_arch(ArchKind::current());
pub const DEFAULT_BRK_BASE: VirtAddr = VirtAddr::new(0x0000_0000_1000_0000);

/// Return the upper user virtual address limit for `arch`.
#[inline]
pub const fn user_va_max_for_arch(arch: ArchKind) -> VirtAddr {
    match arch {
        ArchKind::X86_64 | ArchKind::Aarch64 => USER_VA_MAX_48BIT,
        ArchKind::Riscv64 | ArchKind::Loongarch64 => USER_VA_MAX_39BIT,
    }
}

/// Return the default top-down `mmap` ceiling for `arch` (below dynamic linker & stack).
#[inline]
pub const fn default_mmap_base_for_arch(arch: ArchKind) -> VirtAddr {
    match arch {
        ArchKind::X86_64 | ArchKind::Aarch64 => VirtAddr::new(0x0000_7E00_0000_0000),
        ArchKind::Riscv64 | ArchKind::Loongarch64 => VirtAddr::new(0x0000_0038_0000_0000),
    }
}

/// Maximum disjoint ranges accumulated in a [`TlbBatch`] before escalating to a full flush.
pub const TLB_BATCH_LIMIT: usize = 32;
/// Maximum total pages in a [`TlbBatch`] before escalating to a full flush.
const TLB_BATCH_PAGE_THRESHOLD: usize = 64;

/// Monotonic unique AddressSpace ID generator (0 = none/kernel).
static NEXT_ASPACE_ID: AtomicUsize = AtomicUsize::new(1);

/// Cache-line-isolated per-CPU TLB coherence state: tracks which `AddressSpace::id` is currently
/// loaded on each CPU and which `tlb_gen` that CPU's TLB is up-to-date with.
///
/// Used jointly by `TlbBatch::flush` (to prune stale remote CPUs that have switched away, skipping
/// wasted SMP IPIs) and `AddressSpace::activate` (to perform a local `flush_tlb_all()` if a
/// single-threaded process returns to a prior CPU whose hardware PT root did not change across a
/// skipped shootdown).
struct CpuTlbState {
    aspace_id: AtomicUsize,
    tlb_gen: AtomicU64,
}

impl CpuTlbState {
    const fn new() -> Self {
        Self {
            aspace_id: AtomicUsize::new(0),
            tlb_gen: AtomicU64::new(0),
        }
    }
}

const EMPTY_CPU_TLB: CachePadded<CpuTlbState> = CachePadded::new(CpuTlbState::new());
static CPU_TLB_STATE: PerCpu<CpuTlbState> = PerCpu::from_array([EMPTY_CPU_TLB; MAX_CPUS]);

#[cfg(test)]
pub(crate) fn rewind_cpu_tlb_gen_for_test(cpu: usize) {
    CPU_TLB_STATE
        .get_cpu(cpu % MAX_CPUS)
        .tlb_gen
        .store(0, Ordering::SeqCst);
}

/// Policy controlling automatic 2 MiB Transparent Huge Page allocation on anonymous faults.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ThpPolicy {
    /// Allocate 2 MiB THP whenever an anonymous private fault lies inside a 2 MiB-aligned VMA
    /// window without `MADV_NOHUGEPAGE` (default).
    #[default]
    Always,
    /// Allocate 2 MiB THP only on VMAs with `MADV_HUGEPAGE` or `MAP_HUGETLB`.
    Madvise,
    /// Disable automatic THP (only explicit `MAP_HUGETLB` allocates 2 MiB).
    Never,
}

/// Diagnostic counters for Transparent Huge Page operations.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ThpStats {
    pub thp_allocs: u64,
    pub thp_splits: u64,
    pub thp_cow_promotes: u64,
    pub cow_copies_4k: u64,
    pub cow_promotes_4k: u64,
}

/// Diagnostic counters for batched TLB invalidations and remote SMP shootdowns.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TlbStats {
    pub batches_flushed: u64,
    pub local_page_flushes: u64,
    pub local_full_flushes: u64,
    pub remote_shootdowns: u64,
}

/// Factory callback creating a fresh hardware page table for [`AddressSpace::clone_cow`].
pub type PageTableFactory = Arc<dyn Fn() -> SysResult<Box<dyn PageTableOps>> + Send + Sync>;

/// Optional callback observing remote TLB shootdowns (defaults to `KernelServices::hal()`).
pub type RemoteTlbFlushFn = Arc<dyn Fn(u64, VirtAddr, usize) + Send + Sync>;

/// Batched TLB invalidation tracker that coalesces adjacent VA ranges and escalates to a full
/// flush when exceeding [`TLB_BATCH_LIMIT`] ranges or [`TLB_BATCH_PAGE_THRESHOLD`] pages.
pub struct TlbBatch {
    ranges: [(VirtAddr, usize); TLB_BATCH_LIMIT],
    count: usize,
    total_pages: usize,
    flush_all: bool,
    remote_needed: bool,
}

impl TlbBatch {
    pub const fn new() -> Self {
        Self {
            ranges: [(VirtAddr::ZERO, 0); TLB_BATCH_LIMIT],
            count: 0,
            total_pages: 0,
            flush_all: false,
            remote_needed: false,
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        !self.flush_all && self.count == 0
    }

    #[inline]
    pub const fn is_full_flush(&self) -> bool {
        self.flush_all
    }

    #[inline]
    pub const fn range_count(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn add_page(&mut self, va: VirtAddr) {
        self.add_range(va.page_align_down(), PAGE_SIZE);
    }

    /// Add `[va, va + len)` for local + remote SMP TLB invalidation, coalescing contiguous ranges.
    pub fn add_range(&mut self, va: VirtAddr, len: usize) {
        self.remote_needed = true;
        self.add_range_inner(va, len);
    }

    /// Add `[va, va + len)` for local TLB invalidation ONLY (strict permission upgrades such as
    /// `RO -> RW` or sole-owner COW promote where remote CPUs safely reload the upgraded PTE).
    #[inline]
    pub fn add_range_local_only(&mut self, va: VirtAddr, len: usize) {
        self.add_range_inner(va, len);
    }

    fn add_range_inner(&mut self, va: VirtAddr, len: usize) {
        if len == 0 || self.flush_all {
            return;
        }
        let pages = if len == HUGE_PAGE_SIZE {
            // A single 2 MiB huge page invalidation is 1 TLB entry locally, not 512 4K entries.
            1
        } else {
            (len + PAGE_SIZE - 1) / PAGE_SIZE
        };
        self.total_pages = self.total_pages.saturating_add(pages);
        if self.total_pages > TLB_BATCH_PAGE_THRESHOLD {
            self.flush_all = true;
            return;
        }

        // Coalesce with the immediately preceding range when contiguous.
        if self.count > 0 {
            let (prev_va, prev_len) = self.ranges[self.count - 1];
            if prev_va.as_u64().saturating_add(prev_len as u64) == va.as_u64() {
                if let Some(merged) = prev_len.checked_add(len) {
                    self.ranges[self.count - 1].1 = merged;
                    return;
                }
            }
        }

        if self.count < TLB_BATCH_LIMIT {
            self.ranges[self.count] = (va, len);
            self.count += 1;
        } else {
            self.flush_all = true;
        }
    }

    /// Force a full TLB invalidation (local + remote) for this batch.
    #[inline]
    pub fn mark_flush_all(&mut self) {
        self.flush_all = true;
        self.remote_needed = true;
    }

    /// Execute the batched invalidations on `pt` (local CPU) and issue remote SMP TLB shootdowns
    /// ONLY to remote CPUs that still have `aspace_id` loaded (pruning stale migrated CPUs).
    ///
    /// Caller MUST hold `AddressSpace::inner` so pruning `active_cpus` is strictly serialized with
    /// concurrent `AddressSpace::activate()` calls on remote CPUs.
    fn flush(
        &mut self,
        pt: &dyn PageTableOps,
        aspace_id: usize,
        tlb_gen: &AtomicU64,
        active_cpus: &AtomicU64,
        remote_cb: Option<&RemoteTlbFlushFn>,
        counters: &TlbCounters,
    ) {
        if self.is_empty() {
            return;
        }

        counters.batches_flushed.fetch_add(1, Ordering::Relaxed);
        let new_gen = tlb_gen.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        let cur_cpu = current_cpu_id() % MAX_CPUS;
        let cur_cpu_bit = 1u64 << cur_cpu;

        // Fast path: skip remote SMP shootdowns completely on local-only permission upgrades
        // OR when only the local CPU (or no CPU) has ever activated this address space.
        let mut remote_mask = if self.remote_needed {
            active_cpus.load(Ordering::SeqCst) & !cur_cpu_bit
        } else {
            0
        };
        if remote_mask != 0 {
            let candidates = remote_mask;
            let mut live_remote = 0u64;
            let mut stale_bits = 0u64;
            let mut rem = candidates;
            while rem != 0 {
                let cpu = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                if cpu < MAX_CPUS
                    && CPU_TLB_STATE.get_cpu(cpu).aspace_id.load(Ordering::SeqCst) == aspace_id
                {
                    live_remote |= 1u64 << cpu;
                } else {
                    stale_bits |= 1u64 << cpu;
                }
            }
            // Only prune remote stale bits in host/unit-test mode where `activate()` holds
            // `AddressSpace::inner`. On live SMP hardware `activate()` is lock-free and each CPU
            // clears its own bit via `deactivate_on_cpu()`, preventing remote bit-wipe races.
            if stale_bits != 0 && (remote_cb.is_some() || KernelServices::hal().is_none()) {
                active_cpus.fetch_and(!stale_bits, Ordering::Relaxed);
            }
            remote_mask = live_remote;
        }

        if self.flush_all {
            pt.flush_tlb_all();
            counters.local_full_flushes.fetch_add(1, Ordering::Relaxed);
            if remote_mask != 0 {
                Self::send_remote(remote_cb, remote_mask, VirtAddr::ZERO, usize::MAX);
                counters.remote_shootdowns.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            let mut local_flushes = 0u64;
            for i in 0..self.count {
                let (va, len) = self.ranges[i];
                if len == HUGE_PAGE_SIZE && va.is_aligned(HUGE_PAGE_SIZE as u64) {
                    pt.flush_tlb_page(va);
                    local_flushes += 1;
                } else {
                    let mut off = 0usize;
                    while off < len {
                        pt.flush_tlb_page(VirtAddr::new(va.as_u64() + off as u64));
                        local_flushes += 1;
                        off += PAGE_SIZE;
                    }
                }
            }
            if remote_mask != 0 {
                // Issue at most ONE remote LAPIC IPI per batch: ranged shootdown for a single
                // contiguous range, or one full remote flush when multiple discontiguous ranges exist.
                if self.count == 1 {
                    let (va, len) = self.ranges[0];
                    Self::send_remote(remote_cb, remote_mask, va, len);
                } else {
                    Self::send_remote(remote_cb, remote_mask, VirtAddr::ZERO, usize::MAX);
                }
                counters.remote_shootdowns.fetch_add(1, Ordering::Relaxed);
            }
            counters
                .local_page_flushes
                .fetch_add(local_flushes, Ordering::Relaxed);
        }

        // Advance this CPU's recorded `tlb_gen` when `self` is currently active here so a
        // subsequent `activate()` on this CPU recognizes our TLB is already coherent.
        let local_state = CPU_TLB_STATE.get_cpu(cur_cpu);
        if local_state.aspace_id.load(Ordering::Relaxed) == aspace_id {
            local_state.tlb_gen.store(new_gen, Ordering::Release);
        }

        self.count = 0;
        self.total_pages = 0;
        self.flush_all = false;
        self.remote_needed = false;
    }

    #[inline]
    fn send_remote(cb: Option<&RemoteTlbFlushFn>, cpu_mask: u64, va: VirtAddr, len: usize) {
        let t0 = r20_core::perf::ticks_if_enabled();
        if let Some(f) = cb {
            f(cpu_mask, va, len);
        } else if let Some(hal) = KernelServices::hal() {
            hal.remote_tlb_flush(cpu_mask, va, len);
        }
        r20_core::perf::inc(&r20_core::perf::PERF.tlb_shootdowns);
        r20_core::perf::add_ticks(&r20_core::perf::PERF.tlb_shootdown_ticks, t0);
    }
}

impl Default for TlbBatch {
    fn default() -> Self {
        Self::new()
    }
}

struct TlbCounters {
    batches_flushed: AtomicU64,
    local_page_flushes: AtomicU64,
    local_full_flushes: AtomicU64,
    remote_shootdowns: AtomicU64,
}

impl TlbCounters {
    const fn new() -> Self {
        Self {
            batches_flushed: AtomicU64::new(0),
            local_page_flushes: AtomicU64::new(0),
            local_full_flushes: AtomicU64::new(0),
            remote_shootdowns: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> TlbStats {
        TlbStats {
            batches_flushed: self.batches_flushed.load(Ordering::Relaxed),
            local_page_flushes: self.local_page_flushes.load(Ordering::Relaxed),
            local_full_flushes: self.local_full_flushes.load(Ordering::Relaxed),
            remote_shootdowns: self.remote_shootdowns.load(Ordering::Relaxed),
        }
    }
}

struct ThpCounters {
    thp_allocs: AtomicU64,
    thp_splits: AtomicU64,
    thp_cow_promotes: AtomicU64,
    cow_copies_4k: AtomicU64,
    cow_promotes_4k: AtomicU64,
}

impl ThpCounters {
    const fn new() -> Self {
        Self {
            thp_allocs: AtomicU64::new(0),
            thp_splits: AtomicU64::new(0),
            thp_cow_promotes: AtomicU64::new(0),
            cow_copies_4k: AtomicU64::new(0),
            cow_promotes_4k: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> ThpStats {
        ThpStats {
            thp_allocs: self.thp_allocs.load(Ordering::Relaxed),
            thp_splits: self.thp_splits.load(Ordering::Relaxed),
            thp_cow_promotes: self.thp_cow_promotes.load(Ordering::Relaxed),
            cow_copies_4k: self.cow_copies_4k.load(Ordering::Relaxed),
            cow_promotes_4k: self.cow_promotes_4k.load(Ordering::Relaxed),
        }
    }
}

struct MappedEntry {
    frame: FrameRef,
    flags: PageFlags,
}

impl MappedEntry {
    #[inline]
    fn size(&self) -> usize {
        self.frame.size()
    }

    #[inline]
    fn is_huge(&self) -> bool {
        self.frame.is_huge()
    }
}

struct AddressSpaceInner {
    vmas: VmaTree,
    /// SAFETY / DROP ORDER: `pt` MUST be declared BEFORE `mappings` so that when an
    /// `AddressSpace` drops, the hardware page table switches off `root_pa`, issues a single
    /// whole-table TLB invalidation, and frees intermediate PT pages BEFORE `mappings` drops
    /// the leaf `FrameRef`s (zero per-page `unmap_4k`/`tlbi` overhead, zero leaf use-after-free).
    pt: Box<dyn PageTableOps>,
    mappings: BTreeMap<u64, MappedEntry>,
    /// Exact count of active 2 MiB THP entries in `mappings` (enables O(1) fast paths when 0).
    huge_count: usize,
    brk_start: VirtAddr,
    brk_current: VirtAddr,
    mmap_base: VirtAddr,
    user_va_min: VirtAddr,
    user_va_max: VirtAddr,
    thp_policy: ThpPolicy,
}

impl AddressSpaceInner {
    #[inline]
    fn insert_mapping(&mut self, key: u64, entry: MappedEntry) -> Option<MappedEntry> {
        if entry.is_huge() {
            self.huge_count += 1;
        }
        let old = self.mappings.insert(key, entry);
        if let Some(ref prev) = old {
            if prev.is_huge() {
                self.huge_count -= 1;
            }
        }
        old
    }

    #[inline]
    fn remove_mapping(&mut self, key: u64) -> Option<MappedEntry> {
        let old = self.mappings.remove(&key);
        if let Some(ref prev) = old {
            if prev.is_huge() {
                self.huge_count -= 1;
            }
        }
        old
    }

    /// Find an active mapping covering `va` (handles both 4 KiB and 2 MiB entries) in O(log N).
    #[inline]
    fn find_mapping_key(&self, va: VirtAddr) -> Option<u64> {
        if self.huge_count == 0 {
            let page_va = va.page_align_down().as_u64();
            return self.mappings.contains_key(&page_va).then_some(page_va);
        }
        let (&start, entry) = self.mappings.range(..=va.as_u64()).next_back()?;
        let end = start.saturating_add(entry.size() as u64);
        if va.as_u64() < end {
            Some(start)
        } else {
            None
        }
    }

    /// Return `true` if no active mapping overlaps `[start, end)`.
    #[inline]
    fn mappings_empty_in(&self, start: VirtAddr, end: VirtAddr) -> bool {
        if self.huge_count > 0 {
            if let Some((&prev_start, prev_entry)) = self.mappings.range(..start.as_u64()).next_back() {
                if prev_start.saturating_add(prev_entry.size() as u64) > start.as_u64() {
                    return false;
                }
            }
        }
        self.mappings
            .range(start.as_u64()..end.as_u64())
            .next()
            .is_none()
    }

    /// Collect keys of all active mappings overlapping `[start, end)`.
    fn overlapping_mapping_keys(&self, start: VirtAddr, end: VirtAddr) -> Vec<u64> {
        let mut keys = Vec::new();
        if start >= end {
            return keys;
        }
        if self.huge_count > 0 {
            if let Some((&prev_start, prev_entry)) = self.mappings.range(..start.as_u64()).next_back() {
                if prev_start.saturating_add(prev_entry.size() as u64) > start.as_u64() {
                    keys.push(prev_start);
                }
            }
        }
        for (&k, _) in self.mappings.range(start.as_u64()..end.as_u64()) {
            keys.push(k);
        }
        keys
    }

    /// Split a 2 MiB THP mapping at `huge_va` into 512 x 4 KiB mappings in both `self.pt` and
    /// `self.mappings`, preserving exact refcounts and PTE protection/COW flags.
    fn split_huge_mapping(
        &mut self,
        huge_va: u64,
        tlb: &mut TlbBatch,
        thp_counters: &ThpCounters,
    ) -> SysResult<()> {
        let is_huge = self
            .mappings
            .get(&huge_va)
            .map_or(false, |e| e.is_huge());
        if !is_huge {
            return Ok(());
        }

        // Split the hardware 2 MiB page table entry into 512 x 4 KiB PTEs first.
        self.pt.split_2m(VirtAddr::new(huge_va))?;

        let entry = self.remove_mapping(huge_va).unwrap();
        let sub_flags = entry.flags.difference(PageFlags::HUGE);
        let sub_frames = split_2m_frame_ref(entry.frame);
        debug_assert_eq!(sub_frames.len(), PAGES_PER_2M);

        for (i, sub_frame) in sub_frames.into_iter().enumerate() {
            let sub_va = huge_va + (i * PAGE_SIZE) as u64;
            self.mappings.insert(
                sub_va,
                MappedEntry {
                    frame: sub_frame,
                    flags: sub_flags,
                },
            );
        }

        tlb.add_range(VirtAddr::new(huge_va), HUGE_PAGE_SIZE);
        thp_counters.thp_splits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Ensure any 2 MiB THP mapping that PARTIALLY overlaps `[start, end)` is split/demoted to
    /// 512 x 4 KiB mappings before performing a partial unmap, protect, or remap.
    fn split_partial_huge_overlaps(
        &mut self,
        start: VirtAddr,
        end: VirtAddr,
        tlb: &mut TlbBatch,
        thp_counters: &ThpCounters,
    ) -> SysResult<()> {
        if self.huge_count == 0 {
            return Ok(());
        }
        let mut to_split = Vec::new();
        for key in self.overlapping_mapping_keys(start, end) {
            if let Some(entry) = self.mappings.get(&key) {
                if entry.is_huge() {
                    let map_start = VirtAddr::new(key);
                    let map_end = VirtAddr::new(key + HUGE_PAGE_SIZE as u64);
                    // Split if [map_start, map_end) is NOT completely inside [start, end).
                    if map_start < start || map_end > end {
                        to_split.push(key);
                    }
                }
            }
        }
        for key in to_split {
            self.split_huge_mapping(key, tlb, thp_counters)?;
        }
        Ok(())
    }

    /// Unmap all hardware mappings in `[start, end)`, splitting partial 2 MiB THPs automatically.
    /// Uses stack-chunked extraction + batched leaf-PT `unmap_4k_range_no_tlb` so `madvise` /
    /// `munmap` avoid temporary key `Vec`s, redundant 4-level PT walks, and per-page `invlpg`.
    /// Returns the removed `FrameRef`s so callers can drop them outside locks if desired.
    fn unmap_mappings_in_range(
        &mut self,
        start: VirtAddr,
        end: VirtAddr,
        tlb: &mut TlbBatch,
        thp_counters: &ThpCounters,
    ) -> SysResult<Vec<FrameRef>> {
        if self.mappings_empty_in(start, end) {
            return Ok(Vec::new());
        }
        self.split_partial_huge_overlaps(start, end, tlb, thp_counters)?;

        let mut dropped_frames = Vec::new();
        let mut cursor = start.as_u64();
        let end_u64 = end.as_u64();
        let mut chunk_keys = [0u64; 64];

        while cursor < end_u64 {
            let mut count = 0usize;
            for (&k, _) in self.mappings.range(cursor..end_u64) {
                chunk_keys[count] = k;
                count += 1;
                if count == chunk_keys.len() {
                    break;
                }
            }
            if count == 0 {
                break;
            }
            cursor = chunk_keys[count - 1].saturating_add(PAGE_SIZE as u64);

            let mut run_start = 0u64;
            let mut run_len = 0usize;
            for &key in &chunk_keys[..count] {
                if let Some(entry) = self.remove_mapping(key) {
                    if entry.is_huge() {
                        if run_len > 0 {
                            let rva = VirtAddr::new(run_start);
                            self.pt.unmap_4k_range_no_tlb(rva, run_len);
                            tlb.add_range(rva, run_len * PAGE_SIZE);
                            run_len = 0;
                        }
                        let va = VirtAddr::new(key);
                        let _ = self.pt.unmap_2m(va);
                        tlb.add_range(va, HUGE_PAGE_SIZE);
                    } else {
                        if run_len > 0 && key == run_start + (run_len * PAGE_SIZE) as u64 {
                            run_len += 1;
                        } else {
                            if run_len > 0 {
                                let rva = VirtAddr::new(run_start);
                                self.pt.unmap_4k_range_no_tlb(rva, run_len);
                                tlb.add_range(rva, run_len * PAGE_SIZE);
                            }
                            run_start = key;
                            run_len = 1;
                        }
                    }
                    dropped_frames.push(entry.frame);
                }
            }
            if run_len > 0 {
                let rva = VirtAddr::new(run_start);
                self.pt.unmap_4k_range_no_tlb(rva, run_len);
                tlb.add_range(rva, run_len * PAGE_SIZE);
            }
        }
        Ok(dropped_frames)
    }

    /// Update hardware PTE flags across all active mappings in `[start, end)`, splitting any
    /// partial 2 MiB THP mappings automatically and preserving `PageFlags::COW` safety!
    fn protect_mappings_in_range(
        &mut self,
        start: VirtAddr,
        end: VirtAddr,
        new_prot: MmapProt,
        tlb: &mut TlbBatch,
        thp_counters: &ThpCounters,
    ) -> SysResult<()> {
        if self.mappings_empty_in(start, end) {
            return Ok(());
        }
        self.split_partial_huge_overlaps(start, end, tlb, thp_counters)?;

        // After splitting partial huge overlaps, every overlapping mapping starts inside `[start, end)`.
        // Iterate `range_mut` directly with ZERO `Vec` allocation and ZERO extra tree lookups!
        let base_flags = new_prot.to_page_flags();
        for (&key, entry) in self.mappings.range_mut(start.as_u64()..end.as_u64()) {
            let va = VirtAddr::new(key);
            let size = entry.size();
            let mut new_flags = base_flags;
            if entry.is_huge() {
                new_flags.insert(PageFlags::HUGE);
            }
            // CRITICAL COW SAFETY: never grant hardware WRITE while a mapping is still COW!
            // Preserve the COW bit even across `PROT_READ` -> `PROT_READ|PROT_WRITE` transitions
            // so a subsequent write still takes a COW fault instead of corrupting shared memory.
            if entry.flags.contains(PageFlags::COW) {
                new_flags.insert(PageFlags::COW);
                new_flags.remove(PageFlags::WRITE);
            }
            let old_flags = entry.flags;
            if new_flags == old_flags {
                continue;
            }
            self.pt.protect(va, size, new_flags)?;
            entry.flags = new_flags;
            // Strict permission upgrades (only adding bits to an already-present PTE) never
            // require a remote SMP TLB shootdown: remote CPUs safely reload the upgraded PTE.
            let is_strict_upgrade = old_flags.contains(PageFlags::PRESENT)
                && old_flags.difference(new_flags).is_empty();
            if is_strict_upgrade {
                tlb.add_range_local_only(va, size);
            } else {
                tlb.add_range(va, size);
            }
        }
        Ok(())
    }
}

/// Per-process virtual address space implementing [`AddressSpaceOps`].
pub struct AddressSpace {
    id: usize,
    root_pa: PhysAddr,
    self_weak: Weak<AddressSpace>,
    inner: SpinLock<AddressSpaceInner>,
    active_cpus: AtomicU64,
    tlb_gen: AtomicU64,
    tlb_counters: TlbCounters,
    thp_counters: ThpCounters,
    custom_alloc: Option<Arc<dyn FrameAllocatorOps>>,
    pt_factory: Option<PageTableFactory>,
    remote_tlb_cb: Option<RemoteTlbFlushFn>,
    hhdm_offset: u64,
}

// SAFETY: Synchronized via `SpinLock` and atomics; backends are `Send + Sync`.
unsafe impl Send for AddressSpace {}
unsafe impl Sync for AddressSpace {}

impl AddressSpace {
    /// Allocate a brand-new user [`AddressSpace`] using the registered `ArchHalOps` page table
    /// factory and global Buddy frame allocator.
    pub fn new() -> SysResult<Arc<Self>> {
        let hal = KernelServices::hal().ok_or(Errno::ENOSYS)?;
        let pt = hal.new_user_page_table()?;
        let hhdm = hal.hhdm_offset();
        Ok(Self::from_page_table(pt, hhdm))
    }

    /// Construct an [`AddressSpace`] around an existing [`PageTableOps`] using global services.
    pub fn from_page_table(pt: Box<dyn PageTableOps>, hhdm_offset: u64) -> Arc<Self> {
        Self::new_raw(pt, None, None, None, hhdm_offset)
    }

    /// Construct an isolated [`AddressSpace`] with explicit frame allocator, page table factory,
    /// and optional remote TLB shootdown observer (ideal for unit tests).
    pub fn with_backends(
        pt: Box<dyn PageTableOps>,
        frame_alloc: Arc<dyn FrameAllocatorOps>,
        pt_factory: PageTableFactory,
        remote_tlb_cb: Option<RemoteTlbFlushFn>,
        hhdm_offset: u64,
    ) -> Arc<Self> {
        Self::new_raw(
            pt,
            Some(frame_alloc),
            Some(pt_factory),
            remote_tlb_cb,
            hhdm_offset,
        )
    }

    fn new_raw(
        pt: Box<dyn PageTableOps>,
        custom_alloc: Option<Arc<dyn FrameAllocatorOps>>,
        pt_factory: Option<PageTableFactory>,
        remote_tlb_cb: Option<RemoteTlbFlushFn>,
        hhdm_offset: u64,
    ) -> Arc<Self> {
        let arch = KernelServices::hal()
            .map(|h| h.arch())
            .unwrap_or_else(ArchKind::current);
        let user_va_max = user_va_max_for_arch(arch);
        let mmap_base = default_mmap_base_for_arch(arch);
        let id = NEXT_ASPACE_ID.fetch_add(1, Ordering::Relaxed);
        let root_pa = pt.root_pa();
        Arc::new_cyclic(|weak| Self {
            id,
            root_pa,
            self_weak: weak.clone(),
            inner: SpinLock::with_rank(
                AddressSpaceInner {
                    vmas: VmaTree::new(),
                    pt,
                    mappings: BTreeMap::new(),
                    huge_count: 0,
                    brk_start: DEFAULT_BRK_BASE,
                    brk_current: DEFAULT_BRK_BASE,
                    mmap_base,
                    user_va_min: USER_VA_MIN,
                    user_va_max,
                    thp_policy: ThpPolicy::Always,
                },
                LockRank::AddressSpace,
            ),
            active_cpus: AtomicU64::new(0),
            tlb_gen: AtomicU64::new(1),
            tlb_counters: TlbCounters::new(),
            thp_counters: ThpCounters::new(),
            custom_alloc,
            pt_factory,
            remote_tlb_cb,
            hhdm_offset,
        })
    }

    #[inline]
    fn flush_tlb_batch(&self, tlb: &mut TlbBatch, pt: &dyn PageTableOps) {
        tlb.flush(
            pt,
            self.id,
            &self.tlb_gen,
            &self.active_cpus,
            self.remote_tlb_cb.as_ref(),
            &self.tlb_counters,
        );
    }

    #[inline]
    fn frame_alloc(&self) -> &dyn FrameAllocatorOps {
        if let Some(ref fa) = self.custom_alloc {
            fa.as_ref()
        } else if let Some(fa) = KernelServices::frame_alloc() {
            fa
        } else {
            global_buddy()
        }
    }

    #[inline]
    fn hhdm(&self) -> u64 {
        if self.custom_alloc.is_some() || self.hhdm_offset != 0 {
            self.hhdm_offset
        } else {
            global_buddy().hhdm_offset()
        }
    }

    fn new_child_page_table(&self) -> SysResult<Box<dyn PageTableOps>> {
        if let Some(ref factory) = self.pt_factory {
            factory()
        } else {
            let hal = KernelServices::hal().ok_or(Errno::ENOSYS)?;
            hal.new_user_page_table()
        }
    }

    /// Configure the initial heap base (`brk_start` / `brk_current`), e.g. after ELF loading.
    pub fn set_brk_start(&self, brk_start: VirtAddr) {
        let aligned = brk_start.page_align_up();
        let mut inner = self.inner.lock();
        inner.brk_start = aligned;
        inner.brk_current = aligned;
    }

    /// Configure the Transparent Huge Page allocation policy for this address space.
    pub fn set_thp_policy(&self, policy: ThpPolicy) {
        self.inner.lock().thp_policy = policy;
    }

    pub fn thp_policy(&self) -> ThpPolicy {
        self.inner.lock().thp_policy
    }

    /// Mark CPU `cpu_id` as no longer executing in this address space (for SMP TLB tracking).
    ///
    /// Strictly lock-free (safe to invoke with IRQs disabled inside `context_switch_hook` after
    /// switching hardware page tables off `self`).
    pub fn deactivate_on_cpu(&self, cpu_id: usize) {
        let cpu = cpu_id % MAX_CPUS;
        let bit = 1u64 << cpu;
        let _ = CPU_TLB_STATE.get_cpu(cpu).aspace_id.compare_exchange(
            self.id,
            0,
            Ordering::SeqCst,
            Ordering::Relaxed,
        );
        self.active_cpus.fetch_and(!bit, Ordering::SeqCst);
    }

    /// Mark CPU `cpu_id` as active in this address space (useful for SMP TLB shootdown tests).
    pub fn mark_active_on_cpu(&self, cpu_id: usize) {
        let cpu = cpu_id % MAX_CPUS;
        let bit = 1u64 << cpu;
        let state = CPU_TLB_STATE.get_cpu(cpu);
        state
            .tlb_gen
            .store(self.tlb_gen.load(Ordering::Acquire), Ordering::Release);
        state.aspace_id.store(self.id, Ordering::SeqCst);
        self.active_cpus.fetch_or(bit, Ordering::SeqCst);
    }

    pub fn active_cpu_mask(&self) -> u64 {
        self.active_cpus.load(Ordering::Acquire)
    }

    /// Monotonic TLB invalidation generation for this address space (incremented on every flush).
    pub fn tlb_generation(&self) -> u64 {
        self.tlb_gen.load(Ordering::Acquire)
    }

    pub fn thp_stats(&self) -> ThpStats {
        self.thp_counters.snapshot()
    }

    pub fn tlb_stats(&self) -> TlbStats {
        self.tlb_counters.snapshot()
    }

    /// Snapshot of all VMAs (for `/proc/<pid>/maps` and diagnostics).
    pub fn vma_snapshot(&self) -> Vec<Vma> {
        self.inner.lock().vmas.iter().cloned().collect()
    }

    /// Format this address space's VMAs in Linux `/proc/<pid>/maps` format.
    pub fn format_maps(&self) -> String {
        self.inner.lock().vmas.format_maps()
    }

    /// Number of currently mapped page entries (4 KiB + 2 MiB).
    pub fn mapped_entry_count(&self) -> usize {
        self.inner.lock().mappings.len()
    }

    /// Number of currently mapped 2 MiB THP entries (O(1)).
    pub fn mapped_huge_count(&self) -> usize {
        self.inner.lock().huge_count
    }

    /// Map a pre-allocated refcounted frame directly at `va` (e.g. for ELF segments or vDSO).
    pub fn map_fixed_frame(
        &self,
        va: VirtAddr,
        frame: FrameRef,
        prot: MmapProt,
        kind: VmaKind,
    ) -> SysResult<()> {
        if !va.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        let size = frame.size();
        if frame.is_huge() && !va.is_aligned(HUGE_PAGE_SIZE as u64) {
            return Err(Errno::EINVAL);
        }
        let end = va.checked_add(size as u64).ok_or(Errno::EINVAL)?;
        let mut flags = prot.to_page_flags();
        if frame.is_huge() {
            flags.insert(PageFlags::HUGE);
        }

        let mut tlb = TlbBatch::new();
        let (old_frames, removed_memfds) = {
            let mut inner = self.inner.lock();
            let mut removed_memfds = Vec::new();
            if !inner.vmas.covers_range(va, end) {
                let vma = Vma {
                    start: va,
                    end,
                    prot,
                    flags: if kind == VmaKind::Shared || kind == VmaKind::Vdso {
                        MmapFlags::SHARED
                    } else {
                        MmapFlags::PRIVATE | MmapFlags::ANONYMOUS
                    },
                    kind,
                    file: None,
                    file_offset: 0,
                    advice: VmaAdvice::default(),
                };
                let removed = inner.vmas.remove_range(va, end);
                removed_memfds = Self::collect_memfd_writable_pages(&removed);
                inner.vmas.insert(vma)?;
            }

            let old = inner.unmap_mappings_in_range(va, end, &mut tlb, &self.thp_counters)?;
            if frame.is_huge() {
                inner.pt.map_2m(va, frame.pa(), flags)?;
            } else {
                inner.pt.map_4k(va, frame.pa(), flags)?;
            }
            inner.insert_mapping(va.as_u64(), MappedEntry { frame, flags });
            self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            (old, removed_memfds)
        };
        drop(old_frames);
        Self::release_memfd_list(&removed_memfds);
        Ok(())
    }

    /// Linux `madvise(addr, len, advice)` supporting `MADV_NORMAL`, `MADV_RANDOM`,
    /// `MADV_SEQUENTIAL`, `MADV_WILLNEED`, `MADV_DONTNEED`, `MADV_FREE`, `MADV_DONTFORK`,
    /// `MADV_DOFORK`, `MADV_HUGEPAGE`, and `MADV_NOHUGEPAGE`.
    pub fn madvise(&self, addr: VirtAddr, len: usize, advice: i32) -> SysResult<()> {
        if !addr.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        if len == 0 {
            return Ok(());
        }
        let aligned_len = checked_page_align_up(len)?;
        let end = addr
            .checked_add(aligned_len as u64)
            .ok_or(Errno::EINVAL)?;

        match advice {
            madv::MADV_NORMAL
            | madv::MADV_RANDOM
            | madv::MADV_SEQUENTIAL
            | madv::MADV_HUGEPAGE
            | madv::MADV_NOHUGEPAGE
            | madv::MADV_DONTFORK
            | madv::MADV_DOFORK => {
                let mut inner = self.inner.lock();
                if !inner.vmas.covers_range(addr, end) {
                    return Err(Errno::ENOMEM);
                }
                // Split any 2 MiB THP straddling `[addr, end)` before `advise_range` splits VMAs
                // so no 2 MiB mapping ever straddles a VMA boundary (critical for `clone_cow`
                // walking `mappings.range_mut(vma.start..vma.end)` around `MADV_DONTFORK` gaps!).
                if inner.huge_count > 0 {
                    let mut tlb = TlbBatch::new();
                    let split_res = inner.split_partial_huge_overlaps(
                        addr,
                        end,
                        &mut tlb,
                        &self.thp_counters,
                    );
                    if !tlb.is_empty() {
                        self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                    }
                    split_res?;
                }
                inner.vmas.advise_range(addr, end, |a| match advice {
                    madv::MADV_NORMAL => a.access = AccessAdvice::Normal,
                    madv::MADV_RANDOM => a.access = AccessAdvice::Random,
                    madv::MADV_SEQUENTIAL => a.access = AccessAdvice::Sequential,
                    madv::MADV_HUGEPAGE => a.hugepage = HugePageAdvice::HugePage,
                    madv::MADV_NOHUGEPAGE => a.hugepage = HugePageAdvice::NoHugePage,
                    madv::MADV_DONTFORK => a.dontfork = true,
                    madv::MADV_DOFORK => a.dontfork = false,
                    _ => {}
                })
            }
            madv::MADV_DONTNEED | madv::MADV_FREE => {
                let mut tlb = TlbBatch::new();
                let (res, dropped) = {
                    let mut inner = self.inner.lock();
                    if !inner.vmas.covers_range(addr, end) {
                        return Err(Errno::ENOMEM);
                    }
                    // Discard resident pages in private/anonymous VMAs so future accesses zero-fill.
                    let mut all_dropped = Vec::new();
                    let overlaps = inner.vmas.overlapping(addr, end);
                    let mut err = Ok(());
                    for vma in overlaps {
                        if vma.is_private() {
                            let s = vma.start.max(addr);
                            let e = vma.end.min(end);
                            match inner.unmap_mappings_in_range(
                                s,
                                e,
                                &mut tlb,
                                &self.thp_counters,
                            ) {
                                Ok(d) => all_dropped.extend(d),
                                Err(e) => {
                                    err = Err(e);
                                    break;
                                }
                            }
                        }
                    }
                    if !tlb.is_empty() {
                        self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                    }
                    (err, all_dropped)
                };
                drop(dropped);
                res
            }
            madv::MADV_WILLNEED => {
                // Best-effort prefault across `[addr, end)`.
                let mut cur = addr.as_u64();
                let end_u = end.as_u64();
                while cur < end_u {
                    let step = {
                        let inner = self.inner.lock();
                        if let Some(k) = inner.find_mapping_key(VirtAddr::new(cur)) {
                            let sz = inner.mappings[&k].size() as u64;
                            (k + sz).saturating_sub(cur).max(PAGE_SIZE as u64)
                        } else {
                            0
                        }
                    };
                    if step > 0 {
                        cur = cur.saturating_add(step);
                        continue;
                    }
                    let _ = self.handle_page_fault(PageFaultInfo {
                        fault_addr: VirtAddr::new(cur),
                        is_write: false,
                        is_exec: false,
                        is_user: true,
                        is_present: false,
                    });
                    cur = cur.saturating_add(PAGE_SIZE as u64);
                }
                Ok(())
            }
            _ => Err(Errno::EINVAL),
        }
    }

    fn collect_memfd_writable_pages(vmas: &[Vma]) -> Vec<(Arc<dyn FileOps>, usize)> {
        let mut out = Vec::new();
        for vma in vmas {
            if vma.is_shared() && vma.prot.contains(MmapProt::WRITE) {
                if let Some(ref f) = vma.file {
                    if f.as_any().is::<MemfdFile>() {
                        let pages = (vma.len() / PAGE_SIZE as u64) as usize;
                        if pages > 0 {
                            out.push((Arc::clone(f), pages));
                        }
                    }
                }
            }
        }
        out
    }

    fn release_memfd_list(list: &[(Arc<dyn FileOps>, usize)]) {
        for (f, pages) in list {
            if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                mfd.release_writable_shared_pages(*pages);
            }
        }
    }

    #[inline]
    fn copy_phys_page(&self, dst_pa: PhysAddr, src_pa: PhysAddr) {
        let hhdm = self.hhdm();
        let src = src_pa.to_virt(hhdm).as_ptr::<u8>();
        let dst = dst_pa.to_virt(hhdm).as_mut_ptr::<u8>();
        // SAFETY: Both physical frames are distinct live managed 4 KiB pages accessible via HHDM.
        unsafe {
            core::ptr::copy_nonoverlapping(src, dst, PAGE_SIZE);
        }
    }

    /// Resolve a COW write fault on an already-present 4 KiB mapping at `page_va`.
    /// Takes `old_pa` already fetched by the caller to avoid redundant `BTreeMap` lookups.
    /// Returns `(old_frame_to_drop, needs_remote_tlb_flush)`.
    fn resolve_cow_4k_locked(
        &self,
        inner: &mut AddressSpaceInner,
        page_va: VirtAddr,
        old_pa: PhysAddr,
        vma_prot: MmapProt,
        tlb: Option<&mut TlbBatch>,
    ) -> SysResult<(Option<FrameRef>, bool)> {
        let key = page_va.as_u64();
        let new_flags = (vma_prot.to_page_flags() | PageFlags::WRITE).difference(PageFlags::COW);
        let rc = self.frame_alloc().ref_count(old_pa);

        if rc == 1 {
            // Sole owner fast path (strictly `== 1`, never `0`/unmanaged): promote in-place!
            // Strict RO -> RW upgrade on the same frame never requires a remote SMP shootdown.
            inner.pt.protect(page_va, PAGE_SIZE, new_flags)?;
            if let Some(entry) = inner.mappings.get_mut(&key) {
                entry.flags = new_flags;
            }
            if let Some(t) = tlb {
                t.add_range_local_only(page_va, PAGE_SIZE);
            }
            self.thp_counters
                .cow_promotes_4k
                .fetch_add(1, Ordering::Relaxed);
            Ok((None, false))
        } else {
            // Shared page: allocate fresh 4 KiB frame, copy contents, and overwrite PTE in-place
            // (all 4 arch `map_4k` impls atomically replace an existing 4 KiB PTE in one walk).
            let new_frame = self.frame_alloc().alloc_4k()?;
            self.copy_phys_page(new_frame.pa(), old_pa);

            inner.pt.map_4k(page_va, new_frame.pa(), new_flags)?;
            let old_frame = if let Some(entry) = inner.mappings.get_mut(&key) {
                let prev = core::mem::replace(&mut entry.frame, new_frame);
                entry.flags = new_flags;
                Some(prev)
            } else {
                inner
                    .insert_mapping(
                        key,
                        MappedEntry {
                            frame: new_frame,
                            flags: new_flags,
                        },
                    )
                    .map(|e| e.frame)
            };
            if let Some(t) = tlb {
                t.add_page(page_va);
            }
            self.thp_counters
                .cow_copies_4k
                .fetch_add(1, Ordering::Relaxed);
            Ok((old_frame, true))
        }
    }
}

impl AddressSpaceOps for AddressSpace {
    fn mmap(
        &self,
        addr: VirtAddr,
        len: usize,
        prot: MmapProt,
        flags: MmapFlags,
        file: Option<Arc<dyn FileOps>>,
        offset: u64,
    ) -> SysResult<VirtAddr> {
        if len == 0 {
            return Err(Errno::EINVAL);
        }
        // Linux `MAP_TYPE = 0x0f`: accept `MAP_SHARED (0x01)`, `MAP_PRIVATE (0x02)`, and
        // `MAP_SHARED_VALIDATE (0x03)` (treated as `MAP_SHARED` per Linux ABI).
        const MAP_TYPE_MASK: u32 = 0x0f;
        const MAP_SHARED_VALIDATE_BITS: u32 = 0x03;
        let map_type = flags.bits() & MAP_TYPE_MASK;
        let (is_shared, norm_flags) = match map_type {
            0x01 => (true, flags),
            0x02 => (false, flags),
            MAP_SHARED_VALIDATE_BITS => (
                true,
                MmapFlags((flags.bits() & !MAP_TYPE_MASK) | MmapFlags::SHARED.bits()),
            ),
            _ => return Err(Errno::EINVAL),
        };
        let is_anon = norm_flags.contains(MmapFlags::ANONYMOUS);
        if !is_anon && file.is_none() {
            return Err(Errno::EBADF);
        }
        if !is_anon && (offset & (PAGE_SIZE as u64 - 1)) != 0 {
            return Err(Errno::EINVAL);
        }

        let aligned_len = checked_page_align_up(len)?;
        let num_pages = aligned_len / PAGE_SIZE;

        // Enforce `F_SEAL_WRITE` / `F_SEAL_FUTURE_WRITE` BEFORE acquiring `AddressSpace` lock
        // so `LockRank::File (40) < LockRank::AddressSpace (60)` is never violated!
        let mut acquired_memfd: Option<(Arc<dyn FileOps>, usize)> = None;
        if !is_anon && is_shared && prot.contains(MmapProt::WRITE) {
            if let Some(ref f) = file {
                if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                    mfd.acquire_writable_shared_pages(num_pages)?;
                    acquired_memfd = Some((Arc::clone(f), num_pages));
                }
            }
        }

        let is_fixed_noreplace = flags.contains(MmapFlags::FIXED_NOREPLACE);
        let is_fixed = flags.contains(MmapFlags::FIXED) || is_fixed_noreplace;

        let res: SysResult<(VirtAddr, Vec<FrameRef>, Vec<(Arc<dyn FileOps>, usize)>)> = (|| {
            let mut inner = self.inner.lock();
            let va = if is_fixed {
                if addr.is_null() || !addr.is_page_aligned() {
                    return Err(Errno::EINVAL);
                }
                let end = addr
                    .checked_add(aligned_len as u64)
                    .ok_or(Errno::EINVAL)?;
                if addr < inner.user_va_min || end > inner.user_va_max {
                    return Err(Errno::ENOMEM);
                }
                if is_fixed_noreplace && inner.vmas.has_overlap(addr, end) {
                    return Err(Errno::EEXIST);
                }
                addr
            } else {
                // Prefer 2 MiB alignment for >= 2 MiB mappings so THP activates automatically.
                let prefer_huge = aligned_len >= HUGE_PAGE_SIZE || flags.contains(MmapFlags::HUGETLB);
                let found = if prefer_huge {
                    inner
                        .vmas
                        .find_free_range(
                            addr,
                            aligned_len,
                            HUGE_PAGE_SIZE,
                            inner.user_va_min,
                            inner.mmap_base,
                        )
                        .or_else(|| {
                            inner.vmas.find_free_range(
                                addr,
                                aligned_len,
                                PAGE_SIZE,
                                inner.user_va_min,
                                inner.mmap_base,
                            )
                        })
                } else {
                    inner.vmas.find_free_range(
                        addr,
                        aligned_len,
                        PAGE_SIZE,
                        inner.user_va_min,
                        inner.mmap_base,
                    )
                };
                found.ok_or(Errno::ENOMEM)?
            };

            let end = va.checked_add(aligned_len as u64).ok_or(Errno::ENOMEM)?;
            let mut dropped_frames = Vec::new();
            let mut removed_memfds = Vec::new();

            if is_fixed && !is_fixed_noreplace && inner.vmas.has_overlap(va, end) {
                let mut tlb = TlbBatch::new();
                dropped_frames =
                    inner.unmap_mappings_in_range(va, end, &mut tlb, &self.thp_counters)?;
                let removed = inner.vmas.remove_range(va, end);
                removed_memfds = Self::collect_memfd_writable_pages(&removed);
                self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            }

            let kind = if flags.contains(MmapFlags::STACK) {
                VmaKind::Stack
            } else if is_shared {
                VmaKind::Shared
            } else if is_anon {
                VmaKind::Anonymous
            } else {
                VmaKind::FileBacked
            };

            let advice = VmaAdvice {
                hugepage: if flags.contains(MmapFlags::HUGETLB) {
                    HugePageAdvice::HugePage
                } else {
                    HugePageAdvice::Default
                },
                access: AccessAdvice::Normal,
                dontfork: false,
            };

            let vma = Vma {
                start: va,
                end,
                prot,
                flags: norm_flags,
                kind,
                file: if is_anon { None } else { file },
                file_offset: if is_anon { 0 } else { offset },
                advice,
            };
            inner.vmas.insert(vma)?;
            Ok((va, dropped_frames, removed_memfds))
        })();

        match res {
            Ok((va, dropped_frames, removed_memfds)) => {
                drop(dropped_frames);
                Self::release_memfd_list(&removed_memfds);

                if flags.contains(MmapFlags::POPULATE) && prot != MmapProt::NONE {
                    let mut cur = va.as_u64();
                    let end = cur + aligned_len as u64;
                    while cur < end {
                        let _ = self.handle_page_fault(PageFaultInfo {
                            fault_addr: VirtAddr::new(cur),
                            is_write: false,
                            is_exec: false,
                            is_user: true,
                            is_present: false,
                        });
                        let step = {
                            let inner = self.inner.lock();
                            inner
                                .find_mapping_key(VirtAddr::new(cur))
                                .map_or(PAGE_SIZE as u64, |k| {
                                    (k + inner.mappings[&k].size() as u64)
                                        .saturating_sub(cur)
                                        .max(PAGE_SIZE as u64)
                                })
                        };
                        cur = cur.saturating_add(step);
                    }
                }
                Ok(va)
            }
            Err(e) => {
                if let Some((f, pages)) = acquired_memfd {
                    if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                        mfd.release_writable_shared_pages(pages);
                    }
                }
                Err(e)
            }
        }
    }

    fn munmap(&self, addr: VirtAddr, len: usize) -> SysResult<()> {
        if !addr.is_page_aligned() || len == 0 {
            return Err(Errno::EINVAL);
        }
        let aligned_len = checked_page_align_up(len)?;
        let end = addr
            .checked_add(aligned_len as u64)
            .ok_or(Errno::EINVAL)?;

        let mut tlb = TlbBatch::new();
        let (dropped_frames, removed_memfds) = {
            let mut inner = self.inner.lock();
            let dropped = inner.unmap_mappings_in_range(addr, end, &mut tlb, &self.thp_counters)?;
            let removed = inner.vmas.remove_range(addr, end);
            let memfds = Self::collect_memfd_writable_pages(&removed);
            self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            (dropped, memfds)
        };

        drop(dropped_frames);
        Self::release_memfd_list(&removed_memfds);
        Ok(())
    }

    fn mprotect(&self, addr: VirtAddr, len: usize, prot: MmapProt) -> SysResult<()> {
        if !addr.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        if len == 0 {
            return Ok(());
        }
        let aligned_len = checked_page_align_up(len)?;
        let end = addr
            .checked_add(aligned_len as u64)
            .ok_or(Errno::EINVAL)?;

        let mut tlb = TlbBatch::new();
        let mut inner = self.inner.lock();
        if !inner.vmas.covers_range(addr, end) {
            return Err(Errno::ENOMEM);
        }

        // Atomically check write seals & increment writable shared page counts while holding
        // `self.inner` (lock-free CAS on `MemfdFile::seal_map_state` -> zero TOCTOU, zero lock inversion!).
        let mut acquired: Vec<(Arc<dyn FileOps>, usize)> = Vec::new();
        if prot.contains(MmapProt::WRITE) {
            for vma in inner.vmas.overlapping(addr, end) {
                if vma.is_shared() && !vma.prot.contains(MmapProt::WRITE) {
                    if let Some(ref f) = vma.file {
                        if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                            let s = vma.start.max(addr);
                            let e = vma.end.min(end);
                            let pages = ((e - s) / PAGE_SIZE as u64) as usize;
                            if pages > 0 {
                                if let Err(err) = mfd.acquire_writable_shared_pages(pages) {
                                    Self::release_memfd_list(&acquired);
                                    return Err(err);
                                }
                                acquired.push((Arc::clone(f), pages));
                            }
                        }
                    }
                }
            }
        }

        let affected = match inner.vmas.protect_range(addr, end, prot) {
            Ok(a) => a,
            Err(err) => {
                Self::release_memfd_list(&acquired);
                return Err(err);
            }
        };
        if let Err(err) = inner.protect_mappings_in_range(addr, end, prot, &mut tlb, &self.thp_counters) {
            self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            Self::release_memfd_list(&acquired);
            return Err(err);
        }
        self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());

        // Release writable shared memfd pages downgraded from writable to non-writable.
        if !prot.contains(MmapProt::WRITE) {
            for (vma, old_prot) in affected {
                if vma.is_shared() && old_prot.contains(MmapProt::WRITE) {
                    if let Some(ref f) = vma.file {
                        if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                            let pages = (vma.len() / PAGE_SIZE as u64) as usize;
                            mfd.release_writable_shared_pages(pages);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn mremap(
        &self,
        old_addr: VirtAddr,
        old_len: usize,
        new_len: usize,
        flags: u32,
        new_addr: VirtAddr,
    ) -> SysResult<VirtAddr> {
        if !old_addr.is_page_aligned() || new_len == 0 || (flags & !KNOWN_MREMAP_FLAGS) != 0 {
            return Err(Errno::EINVAL);
        }
        let may_move = (flags & MREMAP_MAYMOVE) != 0;
        let is_fixed = (flags & MREMAP_FIXED) != 0;
        let dont_unmap = (flags & MREMAP_DONTUNMAP) != 0;
        if is_fixed && !may_move {
            return Err(Errno::EINVAL);
        }
        if dont_unmap && (!may_move || old_len != new_len) {
            return Err(Errno::EINVAL);
        }

        let old_aligned = if old_len == 0 {
            0
        } else {
            checked_page_align_up(old_len)?
        };
        let new_aligned = checked_page_align_up(new_len)?;
        let old_end = old_addr
            .checked_add(old_aligned as u64)
            .ok_or(Errno::EINVAL)?;

        // Check simple shrink in place without relocation.
        if !is_fixed && !dont_unmap && new_aligned <= old_aligned {
            if new_aligned < old_aligned {
                let shrink_start = VirtAddr::new(old_addr.as_u64() + new_aligned as u64);
                self.munmap(shrink_start, old_aligned - new_aligned)?;
            } else {
                let inner = self.inner.lock();
                if !inner.vmas.covers_range(old_addr, old_end) {
                    return Err(Errno::EFAULT);
                }
            }
            return Ok(old_addr);
        }

        let grow_pages = new_aligned.saturating_sub(old_aligned) / PAGE_SIZE;

        let mut tlb = TlbBatch::new();
        let res: SysResult<(VirtAddr, Vec<FrameRef>)> = (|| {
            let mut inner = self.inner.lock();
            let base_vma = inner.vmas.find(old_addr).cloned().ok_or(Errno::EFAULT)?;
            if old_aligned > 0 && base_vma.end < old_end {
                return Err(Errno::EFAULT);
            }
            if dont_unmap && (!base_vma.is_private() || !base_vma.is_anonymous()) {
                return Err(Errno::EINVAL);
            }

            // Atomically acquire memfd writable growth pages INSIDE `self.inner` lock
            // (lock-free CAS on `MemfdFile::seal_map_state` -> zero TOCTOU).
            let mut acquired_grow: Option<(Arc<dyn FileOps>, usize)> = None;
            if grow_pages > 0 && base_vma.is_shared() && base_vma.prot.contains(MmapProt::WRITE) {
                if let Some(ref f) = base_vma.file {
                    if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                        mfd.acquire_writable_shared_pages(grow_pages)?;
                        acquired_grow = Some((Arc::clone(f), grow_pages));
                    }
                }
            }
            let rollback_grow = |acq: Option<(Arc<dyn FileOps>, usize)>| {
                if let Some((f, pages)) = acq {
                    if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                        mfd.release_writable_shared_pages(pages);
                    }
                }
            };

            // 1. In-place expansion if not MREMAP_FIXED/DONTUNMAP and space immediately after is free.
            if !is_fixed && !dont_unmap {
                let target_end = match old_addr.checked_add(new_aligned as u64) {
                    Some(v) => v,
                    None => {
                        rollback_grow(acquired_grow);
                        return Err(Errno::ENOMEM);
                    }
                };
                if target_end <= inner.user_va_max && !inner.vmas.has_overlap(old_end, target_end) {
                    let ext_offset = if base_vma.file.is_some() {
                        base_vma
                            .file_offset
                            .saturating_add(old_end.as_u64() - base_vma.start.as_u64())
                    } else {
                        0
                    };
                    let ext_vma = Vma {
                        start: old_end,
                        end: target_end,
                        prot: base_vma.prot,
                        flags: base_vma.flags,
                        kind: base_vma.kind,
                        file: base_vma.file.clone(),
                        file_offset: ext_offset,
                        advice: base_vma.advice,
                    };
                    if let Err(e) = inner.vmas.insert(ext_vma) {
                        rollback_grow(acquired_grow);
                        return Err(e);
                    }
                    return Ok((old_addr, Vec::new()));
                }
            }

            // 2. Relocation path requires `MREMAP_MAYMOVE`.
            if !may_move {
                rollback_grow(acquired_grow);
                return Err(Errno::ENOMEM);
            }

            let dst_va = if is_fixed {
                if new_addr.is_null() || !new_addr.is_page_aligned() {
                    rollback_grow(acquired_grow);
                    return Err(Errno::EINVAL);
                }
                let Some(dst_end) = new_addr.checked_add(new_aligned as u64) else {
                    rollback_grow(acquired_grow);
                    return Err(Errno::EINVAL);
                };
                if new_addr < inner.user_va_min || dst_end > inner.user_va_max {
                    rollback_grow(acquired_grow);
                    return Err(Errno::ENOMEM);
                }
                // Reject overlap between source and destination ranges.
                if old_aligned > 0 && new_addr < old_end && old_addr < dst_end {
                    rollback_grow(acquired_grow);
                    return Err(Errno::EINVAL);
                }
                new_addr
            } else {
                let align = if new_aligned >= HUGE_PAGE_SIZE {
                    HUGE_PAGE_SIZE
                } else {
                    PAGE_SIZE
                };
                let found = inner
                    .vmas
                    .find_free_range(
                        VirtAddr::ZERO,
                        new_aligned,
                        align,
                        inner.user_va_min,
                        inner.mmap_base,
                    )
                    .or_else(|| {
                        inner.vmas.find_free_range(
                            VirtAddr::ZERO,
                            new_aligned,
                            PAGE_SIZE,
                            inner.user_va_min,
                            inner.mmap_base,
                        )
                    });
                match found {
                    Some(v) => v,
                    None => {
                        rollback_grow(acquired_grow);
                        return Err(Errno::ENOMEM);
                    }
                }
            };
            let dst_end = match dst_va.checked_add(new_aligned as u64) {
                Some(v) => v,
                None => {
                    rollback_grow(acquired_grow);
                    return Err(Errno::ENOMEM);
                }
            };

            let mut dropped_frames = Vec::new();
            let mut removed_memfds = Vec::new();

            // Unmap any pre-existing destination region on `MREMAP_FIXED`.
            if is_fixed && inner.vmas.has_overlap(dst_va, dst_end) {
                match inner.unmap_mappings_in_range(dst_va, dst_end, &mut tlb, &self.thp_counters) {
                    Ok(d) => dropped_frames.extend(d),
                    Err(e) => {
                        self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                        rollback_grow(acquired_grow);
                        return Err(e);
                    }
                }
                let rem = inner.vmas.remove_range(dst_va, dst_end);
                removed_memfds.extend(Self::collect_memfd_writable_pages(&rem));
            }

            // Migrate resident mappings in `[old_addr, old_addr + copy_len)` to `dst_va`.
            let copy_len = old_aligned.min(new_aligned);
            let copy_end = VirtAddr::new(old_addr.as_u64() + copy_len as u64);

            if copy_len > 0 {
                // Split any partial huge page at the source boundary first.
                if let Err(e) =
                    inner.split_partial_huge_overlaps(old_addr, copy_end, &mut tlb, &self.thp_counters)
                {
                    self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                    Self::release_memfd_list(&removed_memfds);
                    rollback_grow(acquired_grow);
                    return Err(e);
                }

                // Also split any 2 MiB THP whose destination address is NOT 2 MiB aligned!
                if inner.huge_count > 0 {
                    let mut misalign_splits = Vec::new();
                    for key in inner.overlapping_mapping_keys(old_addr, copy_end) {
                        if let Some(entry) = inner.mappings.get(&key) {
                            if entry.is_huge() {
                                let new_pos = dst_va.as_u64() + (key - old_addr.as_u64());
                                if (new_pos & (HUGE_PAGE_SIZE as u64 - 1)) != 0 {
                                    misalign_splits.push(key);
                                }
                            }
                        }
                    }
                    for key in misalign_splits {
                        if let Err(e) = inner.split_huge_mapping(key, &mut tlb, &self.thp_counters) {
                            self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                            Self::release_memfd_list(&removed_memfds);
                            rollback_grow(acquired_grow);
                            return Err(e);
                        }
                    }
                }

                let move_keys = inner.overlapping_mapping_keys(old_addr, copy_end);
                for key in move_keys {
                    if let Some(entry) = inner.remove_mapping(key) {
                        let src_va = VirtAddr::new(key);
                        let rel = key - old_addr.as_u64();
                        let new_pos = VirtAddr::new(dst_va.as_u64() + rel);
                        let map_res = if entry.is_huge() {
                            let _ = inner.pt.unmap_2m(src_va);
                            tlb.add_range(src_va, HUGE_PAGE_SIZE);
                            inner.pt.map_2m(new_pos, entry.frame.pa(), entry.flags)
                        } else {
                            let _ = inner.pt.unmap_4k(src_va);
                            tlb.add_page(src_va);
                            inner.pt.map_4k(new_pos, entry.frame.pa(), entry.flags)
                        };
                        if let Err(e) = map_res {
                            // Flush TLB before unwinding so no stale entries remain for unmapped pages!
                            self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                            Self::release_memfd_list(&removed_memfds);
                            rollback_grow(acquired_grow);
                            return Err(e);
                        }
                        inner.insert_mapping(new_pos.as_u64(), entry);
                    }
                }
            }

            // Drop any tail mappings if `new_aligned < old_aligned` (possible with MREMAP_FIXED).
            if new_aligned < old_aligned {
                if let Ok(d) =
                    inner.unmap_mappings_in_range(copy_end, old_end, &mut tlb, &self.thp_counters)
                {
                    dropped_frames.extend(d);
                }
            }

            let new_file_offset = if base_vma.file.is_some() {
                base_vma
                    .file_offset
                    .saturating_add(old_addr.as_u64() - base_vma.start.as_u64())
            } else {
                0
            };

            if !dont_unmap && old_aligned > 0 {
                let removed = inner.vmas.remove_range(old_addr, old_end);
                // If shrinking during fixed mremap, release the shrunk memfd pages.
                if new_aligned < old_aligned {
                    for v in removed {
                        if v.is_shared() && v.prot.contains(MmapProt::WRITE) {
                            if let Some(ref f) = v.file {
                                if f.as_any().is::<MemfdFile>() {
                                    let shrink_pages = (old_aligned - new_aligned) / PAGE_SIZE;
                                    removed_memfds.push((Arc::clone(f), shrink_pages));
                                }
                            }
                        }
                    }
                }
            }

            let new_vma = Vma {
                start: dst_va,
                end: dst_end,
                prot: base_vma.prot,
                flags: base_vma.flags,
                kind: base_vma.kind,
                file: base_vma.file,
                file_offset: new_file_offset,
                advice: base_vma.advice,
            };
            if let Err(e) = inner.vmas.insert(new_vma) {
                self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                Self::release_memfd_list(&removed_memfds);
                rollback_grow(acquired_grow);
                return Err(e);
            }

            Self::release_memfd_list(&removed_memfds);
            self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            Ok((dst_va, dropped_frames))
        })();

        let (dst_va, dropped) = res?;
        drop(dropped);
        Ok(dst_va)
    }

    fn brk(&self, new_brk: VirtAddr) -> SysResult<VirtAddr> {
        let (result_brk, dropped_frames) = {
            let mut inner = self.inner.lock();
            if new_brk.is_null() || new_brk < inner.brk_start {
                return Ok(inner.brk_current);
            }
            if new_brk > inner.user_va_max {
                return Err(Errno::ENOMEM);
            }

            let cur_page_end = inner.brk_current.page_align_up();
            let new_page_end = new_brk.page_align_up();
            let mut dropped = Vec::new();

            if new_page_end > cur_page_end {
                if inner.vmas.has_overlap(cur_page_end, new_page_end) {
                    return Err(Errno::ENOMEM);
                }
                let heap_vma = Vma {
                    start: cur_page_end,
                    end: new_page_end,
                    prot: MmapProt::READ | MmapProt::WRITE,
                    flags: MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
                    kind: VmaKind::Heap,
                    file: None,
                    file_offset: 0,
                    advice: VmaAdvice::default(),
                };
                inner.vmas.insert(heap_vma)?;
            } else if new_page_end < cur_page_end {
                let mut tlb = TlbBatch::new();
                dropped = inner.unmap_mappings_in_range(
                    new_page_end,
                    cur_page_end,
                    &mut tlb,
                    &self.thp_counters,
                )?;
                let _ = inner.vmas.remove_range(new_page_end, cur_page_end);
                self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            }

            inner.brk_current = new_brk;
            (inner.brk_current, dropped)
        };
        drop(dropped_frames);
        Ok(result_brk)
    }

    fn handle_page_fault(&self, fault: PageFaultInfo) -> SysResult<()> {
        struct PfPerfGuard(u64);
        impl Drop for PfPerfGuard {
            #[inline]
            fn drop(&mut self) {
                if r20_core::perf::is_enabled() {
                    r20_core::perf::PERF.pf_total.fetch_add(1, Ordering::Relaxed);
                    r20_core::perf::PERF
                        .pf_ticks
                        .fetch_add(r20_core::perf::ticks_now().wrapping_sub(self.0), Ordering::Relaxed);
                }
            }
        }
        let _pf_guard = PfPerfGuard(r20_core::perf::ticks_if_enabled());
        let fault_va = fault.fault_addr;
        let page_va = fault_va.page_align_down();

        for _attempt in 0..8 {
            // Phase 1: check VMA permissions, COW faults, and anonymous demand allocation.
            // Avoid cloning `Vma` or zero-initializing `TlbBatch` (536 B) on the hot 4 KiB demand path!
            let file_fetch: Option<(Arc<dyn FileOps>, u64, bool, VirtAddr)> = {
                let mut inner = self.inner.lock();
                let (vma_prot, vma_advice, vma_is_shared, vma_start, vma_end, vma_flags, vma_has_file) = {
                    let vma = inner.vmas.find(fault_va).ok_or(Errno::EFAULT)?;
                    (
                        vma.prot,
                        vma.advice,
                        vma.is_shared(),
                        vma.start,
                        vma.end,
                        vma.flags,
                        vma.file.is_some(),
                    )
                };

                // Permission verification against VMA.
                if vma_prot == MmapProt::NONE {
                    return Err(Errno::EACCES);
                }
                if fault.is_write && !vma_prot.contains(MmapProt::WRITE) {
                    return Err(Errno::EACCES);
                }
                if fault.is_exec && !vma_prot.contains(MmapProt::EXEC) {
                    return Err(Errno::EACCES);
                }
                if !fault.is_write && !fault.is_exec && !vma_prot.contains(MmapProt::READ) {
                    return Err(Errno::EACCES);
                }

                // Check if a mapping already exists covering `fault_va`.
                if let Some(map_key) = inner.find_mapping_key(fault_va) {
                    let (is_huge, cur_flags, cur_pa) = {
                        let e = &inner.mappings[&map_key];
                        (e.is_huge(), e.flags, e.frame.pa())
                    };

                    // Case A: Write fault on a COW mapping.
                    if fault.is_write && cur_flags.contains(PageFlags::COW) {
                        r20_core::perf::inc(&r20_core::perf::PERF.pf_cow);
                        if is_huge {
                            let mut tlb = TlbBatch::new();
                            if is_2m_frame_exclusive(self.frame_alloc(), cur_pa)
                                && vma_advice.hugepage != HugePageAdvice::NoHugePage
                            {
                                // All 512 subpages exclusively owned -> promote 2 MiB in place!
                                let new_flags = (vma_prot.to_page_flags()
                                    | PageFlags::WRITE
                                    | PageFlags::HUGE)
                                    .difference(PageFlags::COW);
                                inner
                                    .pt
                                    .protect(VirtAddr::new(map_key), HUGE_PAGE_SIZE, new_flags)?;
                                if let Some(e) = inner.mappings.get_mut(&map_key) {
                                    e.flags = new_flags;
                                }
                                tlb.add_range_local_only(VirtAddr::new(map_key), HUGE_PAGE_SIZE);
                                self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                                self.thp_counters
                                    .thp_cow_promotes
                                    .fetch_add(1, Ordering::Relaxed);
                                return Ok(());
                            } else {
                                // Shared 2 MiB THP -> automatic split/demote into 512 x 4 KiB COW pages,
                                // then resolve COW ONLY on the faulted 4 KiB page!
                                inner.split_huge_mapping(map_key, &mut tlb, &self.thp_counters)?;
                                let split_pa = inner
                                    .mappings
                                    .get(&page_va.as_u64())
                                    .ok_or(Errno::EFAULT)?
                                    .frame
                                    .pa();
                                let (dropped, _) = self.resolve_cow_4k_locked(
                                    &mut inner,
                                    page_va,
                                    split_pa,
                                    vma_prot,
                                    Some(&mut tlb),
                                )?;
                                self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                                drop(inner);
                                drop(dropped);
                                return Ok(());
                            }
                        } else {
                            // Fast 4 KiB COW path: avoids zeroing 536-byte `TlbBatch` and duplicate
                            // local `invlpg` when no remote CPU shares this address space!
                            let (dropped, needs_remote) = self.resolve_cow_4k_locked(
                                &mut inner,
                                page_va,
                                cur_pa,
                                vma_prot,
                                None,
                            )?;
                            if needs_remote {
                                let cur_cpu = current_cpu_id() % MAX_CPUS;
                                let remote_active =
                                    (self.active_cpus.load(Ordering::SeqCst) & !(1u64 << cur_cpu))
                                        != 0;
                                if remote_active {
                                    let mut tlb = TlbBatch::new();
                                    tlb.add_page(page_va);
                                    self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
                                }
                            }
                            drop(inner);
                            drop(dropped);
                            return Ok(());
                        }
                    }

                    // Case B: Present mapping already satisfies the access (spurious SMP race).
                    let ok_write = !fault.is_write || cur_flags.contains(PageFlags::WRITE);
                    let ok_exec = !fault.is_exec || cur_flags.contains(PageFlags::EXEC);
                    let ok_read =
                        fault.is_write || fault.is_exec || cur_flags.contains(PageFlags::READ);
                    if cur_flags.contains(PageFlags::PRESENT) && ok_write && ok_exec && ok_read {
                        inner.pt.flush_tlb_page(page_va);
                        return Ok(());
                    }

                    return Err(Errno::EACCES);
                }

                // Not yet mapped -> demand allocation!
                if vma_has_file {
                    let vma = inner.vmas.find(fault_va).ok_or(Errno::EFAULT)?;
                    let file_byte_off = vma
                        .file_offset
                        .saturating_add(page_va.as_u64() - vma_start.as_u64());
                    Some((
                        Arc::clone(vma.file.as_ref().unwrap()),
                        file_byte_off,
                        vma_is_shared,
                        vma_end,
                    ))
                } else {
                    // Anonymous demand paging: try 2 MiB THP first when eligible!
                    r20_core::perf::inc(&r20_core::perf::PERF.pf_anon);
                    let thp_eligible = if vma_is_shared
                        || vma_advice.hugepage == HugePageAdvice::NoHugePage
                        || (vma_end.as_u64() - vma_start.as_u64()) < HUGE_PAGE_SIZE as u64
                    {
                        false
                    } else {
                        let huge_va = fault_va.align_down(HUGE_PAGE_SIZE as u64);
                        if let Some(huge_end) = huge_va.checked_add(HUGE_PAGE_SIZE as u64) {
                            let policy_allows = match inner.thp_policy {
                                ThpPolicy::Always => true,
                                ThpPolicy::Madvise => {
                                    vma_advice.hugepage == HugePageAdvice::HugePage
                                        || vma_flags.contains(MmapFlags::HUGETLB)
                                }
                                ThpPolicy::Never => vma_flags.contains(MmapFlags::HUGETLB),
                            };
                            policy_allows
                                && vma_start <= huge_va
                                && huge_end <= vma_end
                                && inner.mappings_empty_in(huge_va, huge_end)
                        } else {
                            false
                        }
                    };
                    if thp_eligible {
                        let huge_va = fault_va.align_down(HUGE_PAGE_SIZE as u64);
                        if let Ok(huge_frame) = self.frame_alloc().alloc_2m_zeroed() {
                            let flags = vma_prot.to_page_flags() | PageFlags::HUGE;
                            if inner.pt.map_2m(huge_va, huge_frame.pa(), flags).is_ok() {
                                inner.insert_mapping(
                                    huge_va.as_u64(),
                                    MappedEntry {
                                        frame: huge_frame,
                                        flags,
                                    },
                                );
                                self.thp_counters.thp_allocs.fetch_add(1, Ordering::Relaxed);
                                return Ok(());
                            }
                            // If hardware PT rejected 2M mapping, drop `huge_frame` and fall back to 4K.
                        }
                    }

                    // 4 KiB zero-fill anonymous page fast path (hits Per-CPU Buddy magazine!).
                    let frame = self.frame_alloc().alloc_4k_zeroed()?;
                    let flags = vma_prot.to_page_flags();
                    inner.pt.map_4k(page_va, frame.pa(), flags)?;
                    inner.insert_mapping(page_va.as_u64(), MappedEntry { frame, flags });
                    return Ok(());
                }
            };

            // Phase 2: File-backed demand paging performed OUTSIDE `AddressSpace` lock
            // (preserving `LockRank::File (40) < LockRank::AddressSpace (60)`).
            r20_core::perf::inc(&r20_core::perf::PERF.pf_file);
            let (file, file_byte_off, is_shared, snap_vma_end) = file_fetch.unwrap();
            let file_page_idx = file_byte_off / PAGE_SIZE as u64;

            let mut fault_around: [Option<FrameRef>; 255] = [const { None }; 255];
            let mut fault_around_len = 0usize;

            let (frame, is_private_owned_copy) = match file.mmap_frame(file_page_idx) {
                Ok(file_frame) => {
                    if !fault.is_write || is_shared {
                        let max_extra = (((snap_vma_end
                            .as_u64()
                            .saturating_sub(page_va.as_u64()))
                            / PAGE_SIZE as u64)
                            .saturating_sub(1))
                        .min(fault_around.len() as u64) as usize;
                        if max_extra > 0 {
                            fault_around_len = file.try_cached_mmap_frames(
                                file_page_idx + 1,
                                &mut fault_around[..max_extra],
                            );
                        }
                    }
                    if is_shared {
                        // Zero-copy shared file mapping (memfd / page cache / DRM dumb buffer).
                        (file_frame, false)
                    } else if fault.is_write {
                        // Private writable fault: materialize a private copy immediately.
                        let priv_frame = self.frame_alloc().alloc_4k()?;
                        self.copy_phys_page(priv_frame.pa(), file_frame.pa());
                        (priv_frame, true)
                    } else {
                        // Zero-copy shared file frame in a `MAP_PRIVATE` VMA (must be tagged COW).
                        (file_frame, false)
                    }
                }
                Err(Errno::ENODEV) => {
                    // File does not expose direct frames: fall back to `pread` into a zeroed 4 KiB frame.
                    let frame = self.frame_alloc().alloc_4k_zeroed()?;
                    let ptr = frame.pa().to_virt(self.hhdm()).as_mut_ptr::<u8>();
                    // SAFETY: `frame` is freshly allocated and exclusively owned here.
                    let slice = unsafe { core::slice::from_raw_parts_mut(ptr, PAGE_SIZE) };
                    let _ = file.pread(file_byte_off, slice)?;
                    (frame, true)
                }
                Err(e) => return Err(e),
            };

            // Re-acquire `AddressSpace` lock and strictly re-verify VMA identity, offset, sharedness,
            // AND permissions (closing any TOCTOU window with concurrent `mprotect`/`munmap`/`mmap`).
            let mut frame_opt = Some(frame);
            let map_result: SysResult<bool> = {
                let mut inner = self.inner.lock();
                let cur_vma = inner.vmas.find(fault_va).ok_or(Errno::EFAULT)?;
                if cur_vma.prot == MmapProt::NONE {
                    return Err(Errno::EACCES);
                }
                if fault.is_write && !cur_vma.prot.contains(MmapProt::WRITE) {
                    return Err(Errno::EACCES);
                }
                if fault.is_exec && !cur_vma.prot.contains(MmapProt::EXEC) {
                    return Err(Errno::EACCES);
                }
                if !fault.is_write && !fault.is_exec && !cur_vma.prot.contains(MmapProt::READ) {
                    return Err(Errno::EACCES);
                }

                let cur_vma_end = cur_vma.end;
                let cur_vma_prot = cur_vma.prot;
                let same_file = matches!(&cur_vma.file, Some(f) if Arc::ptr_eq(f, &file));
                let same_off = cur_vma
                    .file_offset
                    .saturating_add(page_va.as_u64() - cur_vma.start.as_u64())
                    == file_byte_off;
                let same_shared = cur_vma.is_shared() == is_shared;
                if !same_file || !same_off || !same_shared {
                    // VMA was replaced while I/O was in flight -> retry Phase 1 outside lock.
                    Ok(false)
                } else if inner.find_mapping_key(fault_va).is_some() {
                    // Another CPU raced and mapped it while we fetched from the file.
                    Ok(true)
                } else {
                    // Recompute PTE flags from the CURRENT `cur_vma.prot` under lock!
                    let flags = if is_shared || is_private_owned_copy {
                        cur_vma_prot.to_page_flags()
                    } else {
                        // Always tag shared `MAP_PRIVATE` file frames with `COW` so a later
                        // `mprotect(PROT_WRITE)` triggers COW instead of mutating the shared file frame.
                        cur_vma_prot.to_page_flags().difference(PageFlags::WRITE) | PageFlags::COW
                    };

                    // Batch-map faulted page + contiguous unmapped fault-around pages (up to 256
                    // pages = 1 MiB) in ONE leaf-PT walk via `map_4k_batch`!
                    let mut batch_pas = [PhysAddr::ZERO; 256];
                    let mut batch_len = 1usize;
                    let primary_frame = frame_opt.take().unwrap();
                    batch_pas[0] = primary_frame.pa();

                    let max_prefix = (((cur_vma_end
                        .as_u64()
                        .saturating_sub(page_va.as_u64()))
                        / PAGE_SIZE as u64)
                        .saturating_sub(1) as usize)
                        .min(fault_around_len);
                    let fast_empty = max_prefix > 0
                        && inner.mappings_empty_in(
                            VirtAddr::new(page_va.as_u64() + PAGE_SIZE as u64),
                            VirtAddr::new(
                                page_va.as_u64() + ((max_prefix + 1) * PAGE_SIZE) as u64,
                            ),
                        );

                    let mut prefix_end = 0usize;
                    while prefix_end < max_prefix {
                        let next_va =
                            VirtAddr::new(page_va.as_u64() + ((prefix_end + 1) * PAGE_SIZE) as u64);
                        if !fast_empty && inner.find_mapping_key(next_va).is_some() {
                            break;
                        }
                        if let Some(ref extra) = fault_around[prefix_end] {
                            batch_pas[batch_len] = extra.pa();
                            batch_len += 1;
                            prefix_end += 1;
                        } else {
                            break;
                        }
                    }

                    inner.pt.map_4k_batch(page_va, &batch_pas[..batch_len], flags)?;
                    inner.insert_mapping(
                        page_va.as_u64(),
                        MappedEntry {
                            frame: primary_frame,
                            flags,
                        },
                    );
                    for i in 0..prefix_end {
                        if let Some(extra_frame) = fault_around[i].take() {
                            let next_va = page_va.as_u64() + ((i + 1) * PAGE_SIZE) as u64;
                            inner.insert_mapping(
                                next_va,
                                MappedEntry {
                                    frame: extra_frame,
                                    flags,
                                },
                            );
                        }
                    }

                    // Map any remaining non-contiguous cached fault-around pages cleanly.
                    for (i, slot) in fault_around[prefix_end..fault_around_len]
                        .iter_mut()
                        .enumerate()
                    {
                        let idx = prefix_end + i;
                        let Some(next_va) = page_va.checked_add(((idx + 1) * PAGE_SIZE) as u64)
                        else {
                            break;
                        };
                        if next_va >= cur_vma_end {
                            break;
                        }
                        if inner.find_mapping_key(next_va).is_some() {
                            continue;
                        }
                        if let Some(extra_frame) = slot.take() {
                            if inner.pt.map_4k(next_va, extra_frame.pa(), flags).is_ok() {
                                inner.insert_mapping(
                                    next_va.as_u64(),
                                    MappedEntry {
                                        frame: extra_frame,
                                        flags,
                                    },
                                );
                            } else {
                                *slot = Some(extra_frame);
                                break;
                            }
                        }
                    }
                    Ok(true)
                }
            };
            // Drop any unused frames cleanly outside `self.inner` lock!
            drop(frame_opt);
            drop(fault_around);
            if map_result? {
                return Ok(());
            }
            continue;
        }

        Err(Errno::EAGAIN)
    }

    fn clone_cow(&self) -> SysResult<Arc<dyn AddressSpaceOps>> {
        let mut child_pt = self.new_child_page_table()?;
        let mut child_vmas = VmaTree::new();
        let mut child_mappings: BTreeMap<u64, MappedEntry> = BTreeMap::new();
        let mut child_huge_count = 0usize;
        let mut tlb = TlbBatch::new();

        let (brk_start, brk_current, mmap_base, user_va_min, user_va_max, thp_policy) = {
            let mut guard = self.inner.lock();
            // Disjoint field borrow: iterate `vmas` & `mappings.range_mut` in a single pass with
            // ZERO temporary `Vec<Vma>` / `Vec<u64>` allocations and ZERO per-page VMA lookups!
            let inner: &mut AddressSpaceInner = &mut *guard;
            let mut shared_memfds: Vec<(Arc<dyn FileOps>, usize)> = Vec::new();

            let clone_res: SysResult<()> = (|| {
                for vma in inner.vmas.iter() {
                    if vma.advice.dontfork {
                        continue;
                    }
                    child_vmas.insert_prevalidated(vma.clone());

                    if vma.is_shared() && vma.prot.contains(MmapProt::WRITE) {
                        if let Some(ref f) = vma.file {
                            if f.as_any().is::<MemfdFile>() {
                                let pages = (vma.len() / PAGE_SIZE as u64) as usize;
                                if pages > 0 {
                                    shared_memfds.push((Arc::clone(f), pages));
                                }
                            }
                        }
                    }

                    let keep_shared = vma.is_shared()
                        || vma.kind == VmaKind::Vdso
                        || vma.kind == VmaKind::DeviceMmio;

                    // Walk ONLY populated pages belonging to this VMA directly in O(k), batching
                    // contiguous 4 KiB child mappings with matching flags via `map_4k_batch`.
                    let mut run_start = 0u64;
                    let mut run_flags = PageFlags::empty();
                    let mut run_pas = [PhysAddr::ZERO; 64];
                    let mut run_len = 0usize;

                    for (&key, entry) in inner
                        .mappings
                        .range_mut(vma.start.as_u64()..vma.end.as_u64())
                    {
                        let va = VirtAddr::new(key);
                        let is_huge = entry.is_huge();
                        let pa = entry.frame.pa();
                        let size = entry.size();
                        let cur_flags = entry.flags;
                        let cloned_frame = entry.frame.clone();

                        let child_flags = if keep_shared {
                            cur_flags
                        } else {
                            // Mark ALL private mappings COW (and non-writable) in both parent & child,
                            // even if currently RO, so a post-fork `mprotect(PROT_WRITE)` triggers COW.
                            let cow_flags = cur_flags.difference(PageFlags::WRITE) | PageFlags::COW;
                            if cow_flags != cur_flags {
                                let had_write = cur_flags.contains(PageFlags::WRITE);
                                inner.pt.protect(va, size, cow_flags)?;
                                entry.flags = cow_flags;
                                if had_write {
                                    tlb.add_range(va, size);
                                }
                            }
                            cow_flags
                        };

                        if is_huge {
                            if run_len > 0 {
                                child_pt.map_4k_batch(
                                    VirtAddr::new(run_start),
                                    &run_pas[..run_len],
                                    run_flags,
                                )?;
                                run_len = 0;
                            }
                            child_pt.map_2m(va, pa, child_flags)?;
                            child_huge_count += 1;
                        } else {
                            let extends = run_len > 0
                                && run_len < run_pas.len()
                                && child_flags == run_flags
                                && key == run_start + (run_len * PAGE_SIZE) as u64;
                            if extends {
                                run_pas[run_len] = pa;
                                run_len += 1;
                            } else {
                                if run_len > 0 {
                                    child_pt.map_4k_batch(
                                        VirtAddr::new(run_start),
                                        &run_pas[..run_len],
                                        run_flags,
                                    )?;
                                }
                                run_start = key;
                                run_flags = child_flags;
                                run_pas[0] = pa;
                                run_len = 1;
                            }
                        }
                        child_mappings.insert(
                            key,
                            MappedEntry {
                                frame: cloned_frame,
                                flags: child_flags,
                            },
                        );
                    }
                    if run_len > 0 {
                        child_pt.map_4k_batch(
                            VirtAddr::new(run_start),
                            &run_pas[..run_len],
                            run_flags,
                        )?;
                    }
                }
                Ok(())
            })();

            // Flush parent TLB unconditionally (including on mid-clone error unwind!) so parent
            // CPUs never retain stale writable TLB entries for pages already marked COW.
            if !tlb.is_empty() {
                self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            }
            clone_res?;

            // Atomically increment child's inherited writable shared memfd page counts BEFORE
            // releasing `self.inner` (lock-free CAS -> zero lock inversion, and blocks any
            // concurrent parent `munmap` + `F_SEAL_WRITE` race!).
            for (f, pages) in shared_memfds {
                if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                    mfd.clone_writable_shared_pages(pages);
                }
            }

            (
                inner.brk_start,
                inner.brk_current,
                inner.mmap_base,
                inner.user_va_min,
                inner.user_va_max,
                inner.thp_policy,
            )
        };

        let child_id = NEXT_ASPACE_ID.fetch_add(1, Ordering::Relaxed);
        let child_root_pa = child_pt.root_pa();
        let child = Arc::new_cyclic(|weak| AddressSpace {
            id: child_id,
            root_pa: child_root_pa,
            self_weak: weak.clone(),
            inner: SpinLock::with_rank(
                AddressSpaceInner {
                    vmas: child_vmas,
                    pt: child_pt,
                    mappings: child_mappings,
                    huge_count: child_huge_count,
                    brk_start,
                    brk_current,
                    mmap_base,
                    user_va_min,
                    user_va_max,
                    thp_policy,
                },
                LockRank::AddressSpace,
            ),
            active_cpus: AtomicU64::new(0),
            tlb_gen: AtomicU64::new(1),
            tlb_counters: TlbCounters::new(),
            thp_counters: ThpCounters::new(),
            custom_alloc: self.custom_alloc.clone(),
            pt_factory: self.pt_factory.clone(),
            remote_tlb_cb: self.remote_tlb_cb.clone(),
            hhdm_offset: self.hhdm_offset,
        });

        Ok(child)
    }

    fn memfd_create(&self, name: &str, flags: u32) -> SysResult<Arc<dyn FileOps>> {
        if let Some(ref fa) = self.custom_alloc {
            Ok(MemfdFile::with_backend(
                name,
                flags,
                Arc::clone(fa),
                self.hhdm(),
            )?)
        } else {
            Ok(MemfdFile::new(name, flags)?)
        }
    }

    #[inline]
    fn page_table_root(&self) -> PhysAddr {
        self.root_pa
    }

    fn activate(&self) {
        // Lock-free SMP hardware fast path: switches CR3/TTBR0/SATP/PGDL WITHOUT acquiring
        // `self.inner` so context switches can NEVER form an AB-BA / 3-CPU deadlock with a
        // remote CPU holding `self.inner` while waiting on a TLB shootdown IPI.
        if self.custom_alloc.is_none() && self.remote_tlb_cb.is_none() {
            if let Some(hal) = KernelServices::hal() {
                let irq_flags = hal.irq_save_disable();
                let cpu = current_cpu_id() % MAX_CPUS;
                let bit = 1u64 << cpu;
                let state = CPU_TLB_STATE.get_cpu(cpu);
                let prev_id = state.aspace_id.load(Ordering::Relaxed);
                let prev_gen = state.tlb_gen.load(Ordering::Relaxed);
                let g_before = self.tlb_gen.load(Ordering::Acquire);

                // Dekker SeqCst publication BEFORE hardware PT load & `g_after` sample:
                // either a concurrent `TlbBatch::flush` sees `(active_cpus & bit) && aspace_id == self.id`
                // and shoots down our TLB, OR we see `g_after != g_before` below and flush locally.
                state.aspace_id.store(self.id, Ordering::SeqCst);
                if (self.active_cpus.load(Ordering::Relaxed) & bit) == 0 {
                    self.active_cpus.fetch_or(bit, Ordering::SeqCst);
                }
                fence(Ordering::SeqCst);

                if hal.activate_page_table_root(self.root_pa) {
                    let g_after = self.tlb_gen.load(Ordering::SeqCst);
                    if prev_id == 0
                        || g_after != g_before
                        || (prev_id == self.id && prev_gen != g_after)
                    {
                        hal.flush_local_tlb_all();
                    }
                    state.tlb_gen.store(g_after, Ordering::Release);
                    hal.irq_restore(irq_flags);
                    return;
                }
                hal.irq_restore(irq_flags);
            }
        }

        let cpu = current_cpu_id() % MAX_CPUS;
        let bit = 1u64 << cpu;
        let inner = self.inner.lock();

        let cur_gen = self.tlb_gen.load(Ordering::Acquire);
        let state = CPU_TLB_STATE.get_cpu(cpu);
        let prev_id = state.aspace_id.load(Ordering::Relaxed);
        let prev_gen = state.tlb_gen.load(Ordering::Relaxed);

        inner.pt.activate();

        // If this CPU already had this AddressSpace (or a cleared/recycled slot `prev_id == 0`)
        // loaded in hardware (`x86_64` CR3 / `loongarch64` PGDL elide flushes when `root_pa` is
        // unchanged), flush the local TLB whenever `tlb_gen` advanced while this CPU was skipped.
        if prev_id == 0 || (prev_id == self.id && prev_gen != cur_gen) {
            inner.pt.flush_tlb_all();
        }

        // Publish `(self.id, cur_gen)` with SeqCst AFTER `pt.activate()` so any remote
        // `TlbBatch::flush` sees our switch-in (and the previous AddressSpace's flush sees our
        // switch-away only after hardware MMU has already moved off it).
        state.tlb_gen.store(cur_gen, Ordering::Release);
        state.aspace_id.store(self.id, Ordering::SeqCst);

        // Active-CPU mask maintenance (strictly serialized under `self.inner` with `TlbBatch::flush`):
        // - Sole owner (`sc <= 1`): mathematically no other thread/CPU can reference `self`, so
        //   reset `active_cpus` directly to `bit` (prior CPUs' `CPU_TLB_STATE[r].tlb_gen` is kept
        //   so migrating back after a flush triggers the local `flush_tlb_all()` check above).
        // - Shared (`sc >= 2`): NEVER wipe a live remote CPU! Prune ONLY remote CPU bits `r` whose
        //   `CPU_TLB_STATE[r].aspace_id != self.id` (proven switched away after `pt.activate()`).
        let sc = self.self_weak.strong_count();
        if sc <= 1 {
            self.active_cpus.store(bit, Ordering::SeqCst);
        } else {
            let cur_mask = self.active_cpus.load(Ordering::Acquire);
            let mut rem = cur_mask & !bit;
            let mut stale_bits = 0u64;
            while rem != 0 {
                let r = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                if r >= MAX_CPUS
                    || CPU_TLB_STATE.get_cpu(r).aspace_id.load(Ordering::Acquire) != self.id
                {
                    stale_bits |= 1u64 << r;
                }
            }
            if stale_bits != 0 {
                self.active_cpus.fetch_and(!stale_bits, Ordering::Relaxed);
            }
            if (cur_mask & bit) == 0 {
                self.active_cpus.fetch_or(bit, Ordering::SeqCst);
            }
        }
    }

    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
        self.inner.lock().pt.translate(va)
    }

    fn madvise(&self, addr: VirtAddr, len: usize, advice: i32) -> SysResult<()> {
        AddressSpace::madvise(self, addr, len, advice)
    }

    fn set_brk_base(&self, base: VirtAddr) -> SysResult<()> {
        self.set_brk_start(base);
        Ok(())
    }

    fn map_frame(&self, va: VirtAddr, frame: FrameRef, flags: PageFlags) -> SysResult<()> {
        if !va.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        let size = frame.size();
        if frame.is_huge() && !va.is_aligned(HUGE_PAGE_SIZE as u64) {
            return Err(Errno::EINVAL);
        }
        let end = va.checked_add(size as u64).ok_or(Errno::EINVAL)?;
        let mut eff_flags = flags | PageFlags::PRESENT;
        if frame.is_huge() {
            eff_flags.insert(PageFlags::HUGE);
        }

        let mut prot = MmapProt::NONE;
        if eff_flags.contains(PageFlags::READ) {
            prot |= MmapProt::READ;
        }
        if eff_flags.contains(PageFlags::WRITE) {
            prot |= MmapProt::WRITE;
        }
        if eff_flags.contains(PageFlags::EXEC) {
            prot |= MmapProt::EXEC;
        }

        let mut tlb = TlbBatch::new();
        let (old_frames, removed_memfds) = {
            let mut inner = self.inner.lock();
            let mut removed_memfds = Vec::new();
            if !inner.vmas.covers_range(va, end) {
                let vma = Vma {
                    start: va,
                    end,
                    prot,
                    flags: MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
                    kind: VmaKind::Anonymous,
                    file: None,
                    file_offset: 0,
                    advice: VmaAdvice::default(),
                };
                let removed = inner.vmas.remove_range(va, end);
                removed_memfds = Self::collect_memfd_writable_pages(&removed);
                inner.vmas.insert(vma)?;
            }

            let old = inner.unmap_mappings_in_range(va, end, &mut tlb, &self.thp_counters)?;
            if frame.is_huge() {
                inner.pt.map_2m(va, frame.pa(), eff_flags)?;
            } else {
                inner.pt.map_4k(va, frame.pa(), eff_flags)?;
            }
            inner.insert_mapping(
                va.as_u64(),
                MappedEntry {
                    frame,
                    flags: eff_flags,
                },
            );
            self.flush_tlb_batch(&mut tlb, inner.pt.as_ref());
            (old, removed_memfds)
        };
        drop(old_frames);
        Self::release_memfd_list(&removed_memfds);
        Ok(())
    }

    fn map_vdso(&self, vdso_code: &[u8], vdso_data_pa: PhysAddr) -> SysResult<VirtAddr> {
        if vdso_code.is_empty() || !vdso_data_pa.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        let code_pages = (vdso_code.len() + PAGE_SIZE - 1) / PAGE_SIZE;
        let total_pages = 1 + code_pages;
        let total_bytes = total_pages
            .checked_mul(PAGE_SIZE)
            .ok_or(Errno::ENOMEM)?;

        // Allocate code frames and copy the vDSO ELF image BEFORE locking `self.inner`.
        let hhdm = self.hhdm();
        let mut code_frames = Vec::with_capacity(code_pages);
        for i in 0..code_pages {
            let frame = self.frame_alloc().alloc_4k_zeroed()?;
            let src_start = i * PAGE_SIZE;
            let copy_len = (vdso_code.len() - src_start).min(PAGE_SIZE);
            let dst = frame.pa().to_virt(hhdm).as_mut_ptr::<u8>();
            // SAFETY: `frame` is freshly allocated and exclusively owned here.
            unsafe {
                core::ptr::copy_nonoverlapping(vdso_code.as_ptr().add(src_start), dst, copy_len);
            }
            code_frames.push(frame);
        }

        // Standard Linux vDSO/vvar layout:
        // - `vvar` (`VdsoPage`) RO at `vdso_base - PAGE_SIZE`
        // - `vdso` ELF RX at `vdso_base` (`AT_SYSINFO_EHDR`)
        let mut inner = self.inner.lock();
        let base = inner
            .vmas
            .find_free_range(
                VirtAddr::ZERO,
                total_bytes,
                PAGE_SIZE,
                inner.user_va_min,
                inner.user_va_max,
            )
            .ok_or(Errno::ENOMEM)?;
        let vvar_va = base;
        let vdso_va = VirtAddr::new(base.as_u64() + PAGE_SIZE as u64);
        let vdso_end = VirtAddr::new(vdso_va.as_u64() + (code_pages * PAGE_SIZE) as u64);

        let vvar_vma = Vma {
            start: vvar_va,
            end: vdso_va,
            prot: MmapProt::READ,
            flags: MmapFlags::SHARED,
            kind: VmaKind::Vdso,
            file: None,
            file_offset: 0,
            advice: VmaAdvice::default(),
        };
        let vdso_vma = Vma {
            start: vdso_va,
            end: vdso_end,
            prot: MmapProt::READ | MmapProt::EXEC,
            flags: MmapFlags::SHARED,
            kind: VmaKind::Vdso,
            file: None,
            file_offset: 0,
            advice: VmaAdvice::default(),
        };
        inner.vmas.insert(vvar_vma)?;
        inner.vmas.insert(vdso_vma)?;

        // Map `vvar` as an unmanaged read-only user frame (backs kernel static `VdsoPage`).
        let vvar_frame = FrameRef::from_raw_unmanaged(vdso_data_pa, FrameOrder::Page4K);
        inner.pt.map_4k(vvar_va, vdso_data_pa, PageFlags::USER_RO)?;
        inner.insert_mapping(
            vvar_va.as_u64(),
            MappedEntry {
                frame: vvar_frame,
                flags: PageFlags::USER_RO,
            },
        );

        // Map vDSO ELF code pages as RX user frames.
        for (i, frame) in code_frames.into_iter().enumerate() {
            let va = VirtAddr::new(vdso_va.as_u64() + (i * PAGE_SIZE) as u64);
            inner.pt.map_4k(va, frame.pa(), PageFlags::USER_RX)?;
            inner.insert_mapping(
                va.as_u64(),
                MappedEntry {
                    frame,
                    flags: PageFlags::USER_RX,
                },
            );
        }

        Ok(vdso_va)
    }

    fn deactivate_on_cpu(&self, cpu_id: usize) {
        AddressSpace::deactivate_on_cpu(self, cpu_id);
    }

    fn format_maps(&self) -> String {
        AddressSpace::format_maps(self)
    }
}

impl Drop for AddressSpace {
    fn drop(&mut self) {
        // Clear any stale per-CPU active markers referencing this dying AddressSpace.
        let mut mask = self.active_cpus.swap(0, Ordering::Relaxed);
        while mask != 0 {
            let cpu = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if cpu < MAX_CPUS {
                let _ = CPU_TLB_STATE.get_cpu(cpu).aspace_id.compare_exchange(
                    self.id,
                    0,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
        }

        // Release writable shared memfd page counts directly without allocating temporary `Vec`s.
        // Note: `AddressSpaceInner` declares `pt` BEFORE `mappings`, so Rust automatically drops
        // the hardware page table (issuing a single whole-table TLB invalidation and reclaiming
        // intermediate PT pages) BEFORE `mappings` releases leaf `FrameRef`s — avoiding N per-page
        // `unmap_4k` + `tlbi`/`sfence.vma` flushes on every process exit!
        let inner = self.inner.get_mut();
        for vma in inner.vmas.iter() {
            if vma.is_shared() && vma.prot.contains(MmapProt::WRITE) {
                if let Some(ref f) = vma.file {
                    if let Some(mfd) = f.as_any().downcast_ref::<MemfdFile>() {
                        let pages = (vma.len() / PAGE_SIZE as u64) as usize;
                        mfd.release_writable_shared_pages(pages);
                    }
                }
            }
        }
    }
}

#[inline]
fn checked_page_align_up(len: usize) -> SysResult<usize> {
    let up = len
        .checked_add(PAGE_SIZE - 1)
        .ok_or(Errno::ENOMEM)?;
    let aligned = up & !(PAGE_SIZE - 1);
    if aligned == 0 {
        Err(Errno::EINVAL)
    } else {
        Ok(aligned)
    }
}
