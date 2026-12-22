//! Multi-order Buddy physical frame allocator (orders 0..=10) with Per-CPU order-0
//! magazine caches (64-frame refill/drain, lock-free local hot path) and an atomic
//! per-page refcount table backing [`r20_core::mm_iface::FrameRef`].

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use r20_core::addr::{align_down_u64, align_up, align_up_u64, PhysAddr, HUGE_PAGE_SIZE, PAGE_SHIFT, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{BootInfo, MemRegionKind};
use r20_core::mm_iface::{AddressSpaceOps, FrameAllocatorOps, FrameOrder, FrameRef, FrameStats};
use r20_core::sync::{irq_restore, irq_save_disable, CachePadded, IrqSpinLock, LockRank, PerCpu, MAX_CPUS};

/// Maximum supported buddy order (`order 10 = 1024 pages = 4 MiB`).
pub const MAX_ORDER: usize = 10;
/// Total number of buddy orders (`0..=10`).
pub const NUM_ORDERS: usize = MAX_ORDER + 1;
/// Buddy order corresponding to a 2 MiB transparent huge page (`512 x 4 KiB`).
pub const ORDER_2M: usize = 9;
/// Number of 4 KiB subpages in a 2 MiB huge page.
pub const PAGES_PER_2M: usize = 1 << ORDER_2M;

/// Batch size for Per-CPU order-0 magazine refill and drain.
pub const MAGAZINE_BATCH: usize = 64;
/// Maximum capacity of a Per-CPU order-0 magazine (2x batch hysteresis).
pub const MAGAZINE_CAP: usize = MAGAZINE_BATCH * 2;

const MAX_ZONES: usize = 16;
const MAX_RANGES: usize = 128;
const MAX_ZONE_GAP_PAGES: u64 = (64 * 1024 * 1024) / PAGE_SIZE as u64;

const NO_PFN: u64 = u64::MAX;
const FREE_NODE_MAGIC: u64 = 0x4255_4444_5946_5245; // "BUDDYFRE"

// Packed frame state byte: high 4 bits = state, low 4 bits = order.
const STATE_RESERVED: u8 = 0;
const STATE_FREE_HEAD: u8 = 1;
const STATE_FREE_TAIL: u8 = 2;
const STATE_ALLOC: u8 = 3;
const STATE_MAGAZINE: u8 = 4;

#[inline]
const fn pack_state(state: u8, order: usize) -> u8 {
    (state << 4) | ((order as u8) & 0x0f)
}

// Zero-initialized zone metadata must represent `STATE_RESERVED`.
const _: () = assert!(pack_state(STATE_RESERVED, 0) == 0);

#[repr(C)]
struct FreeNode {
    prev_pfn: u64,
    next_pfn: u64,
    magic: u64,
    order: u64,
}

const _: () = assert!(size_of::<FreeNode>() <= PAGE_SIZE);

#[derive(Copy, Clone)]
struct PhysZone {
    base_pfn: u64,
    page_count: usize,
    refcounts: *mut AtomicU32,
    states: *mut AtomicU8,
}

// SAFETY: Zones point to static/owned physical metadata arrays accessed exclusively via atomics
// or under `BuddyCore`'s `IrqSpinLock`.
unsafe impl Send for PhysZone {}
unsafe impl Sync for PhysZone {}

impl PhysZone {
    const fn empty() -> Self {
        Self {
            base_pfn: 0,
            page_count: 0,
            refcounts: core::ptr::null_mut(),
            states: core::ptr::null_mut(),
        }
    }

    #[inline]
    fn contains_pfn(&self, pfn: u64) -> bool {
        pfn >= self.base_pfn && (pfn - self.base_pfn) < self.page_count as u64
    }

    #[inline]
    fn refcount_at(&self, pfn: u64) -> &AtomicU32 {
        let idx = (pfn - self.base_pfn) as usize;
        debug_assert!(idx < self.page_count);
        // SAFETY: `idx < self.page_count` and `refcounts` is valid for `page_count` entries.
        unsafe { &*self.refcounts.add(idx) }
    }

    #[inline]
    fn state_at(&self, pfn: u64) -> &AtomicU8 {
        let idx = (pfn - self.base_pfn) as usize;
        debug_assert!(idx < self.page_count);
        // SAFETY: `idx < self.page_count` and `states` is valid for `page_count` entries.
        unsafe { &*self.states.add(idx) }
    }
}

struct ZoneTable {
    zones: [PhysZone; MAX_ZONES],
    count: usize,
    hhdm_offset: u64,
}

impl ZoneTable {
    const fn empty() -> Self {
        Self {
            zones: [PhysZone::empty(); MAX_ZONES],
            count: 0,
            hhdm_offset: 0,
        }
    }

    #[inline(always)]
    fn find_zone(&self, pfn: u64) -> Option<&PhysZone> {
        if self.count == 0 {
            return None;
        }
        // Fast path for the common single-RAM-zone layout (zero loop overhead).
        if self.zones[0].contains_pfn(pfn) {
            return Some(&self.zones[0]);
        }
        let mut i = 1;
        while i < self.count {
            if self.zones[i].contains_pfn(pfn) {
                return Some(&self.zones[i]);
            }
            i += 1;
        }
        None
    }

    #[inline(always)]
    fn find_zone_idx(&self, pfn: u64) -> Option<usize> {
        if self.count == 0 {
            return None;
        }
        if self.zones[0].contains_pfn(pfn) {
            return Some(0);
        }
        let mut i = 1;
        while i < self.count {
            if self.zones[i].contains_pfn(pfn) {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

struct BuddyCore {
    free_heads: [u64; NUM_ORDERS],
    order_counts: [usize; NUM_ORDERS],
    /// Untouched `MAX_ORDER` (4 MiB) naturally-aligned physical spans seeded lazily at boot
    /// so we never fault/dirty gigabytes of free guest RAM before allocation.
    raw_order10: [PfnRange; MAX_RANGES],
    raw_order10_len: usize,
    free_pages: usize,
    total_pages: usize,
}

impl BuddyCore {
    const fn new() -> Self {
        Self {
            free_heads: [NO_PFN; NUM_ORDERS],
            order_counts: [0; NUM_ORDERS],
            raw_order10: [PfnRange { start: 0, end: 0 }; MAX_RANGES],
            raw_order10_len: 0,
            free_pages: 0,
            total_pages: 0,
        }
    }

    fn pop_raw_order10(&mut self) -> Option<u64> {
        let block_pages = 1u64 << MAX_ORDER;
        while self.raw_order10_len > 0 {
            let idx = self.raw_order10_len - 1;
            let span = &mut self.raw_order10[idx];
            if span.end >= span.start + block_pages {
                span.end -= block_pages;
                let pfn = span.end;
                if span.start >= span.end {
                    self.raw_order10_len -= 1;
                }
                self.order_counts[MAX_ORDER] -= 1;
                return Some(pfn);
            }
            self.raw_order10_len -= 1;
        }
        None
    }

    #[inline]
    unsafe fn node_ptr(hhdm_offset: u64, pfn: u64) -> *mut FreeNode {
        PhysAddr::from_pfn(pfn).to_virt(hhdm_offset).as_mut_ptr::<FreeNode>()
    }

    fn push_free_block(&mut self, zt: &ZoneTable, zone_idx: usize, pfn: u64, order: usize) {
        debug_assert!(order <= MAX_ORDER);
        debug_assert!((pfn & ((1u64 << order) - 1)) == 0);
        let old_head = self.free_heads[order];
        // SAFETY: `pfn` is a valid free block in `zones[zone_idx]` and BuddyCore lock is held.
        unsafe {
            let ptr = Self::node_ptr(zt.hhdm_offset, pfn);
            ptr.write(FreeNode {
                prev_pfn: NO_PFN,
                next_pfn: old_head,
                magic: FREE_NODE_MAGIC,
                order: order as u64,
            });
            if old_head != NO_PFN {
                let head_ptr = Self::node_ptr(zt.hhdm_offset, old_head);
                (*head_ptr).prev_pfn = pfn;
            }
        }
        self.free_heads[order] = pfn;
        self.order_counts[order] += 1;
        zt.zones[zone_idx]
            .state_at(pfn)
            .store(pack_state(STATE_FREE_HEAD, order), Ordering::Release);
    }

    fn pop_free_block(&mut self, zt: &ZoneTable, order: usize) -> Option<u64> {
        let head = self.free_heads[order];
        if head == NO_PFN {
            return None;
        }
        // SAFETY: `head` is the head of `free_heads[order]` and BuddyCore lock is held.
        let next = unsafe {
            let ptr = Self::node_ptr(zt.hhdm_offset, head);
            let node = ptr.read();
            debug_assert_eq!(node.magic, FREE_NODE_MAGIC);
            debug_assert_eq!(node.order, order as u64);
            let next = node.next_pfn;
            if next != NO_PFN {
                let next_ptr = Self::node_ptr(zt.hhdm_offset, next);
                (*next_ptr).prev_pfn = NO_PFN;
            }
            (*ptr).magic = 0;
            next
        };
        self.free_heads[order] = next;
        self.order_counts[order] -= 1;
        Some(head)
    }

    fn remove_free_block(&mut self, zt: &ZoneTable, pfn: u64, order: usize) {
        // SAFETY: `pfn` is verified to be `STATE_FREE_HEAD` of `order` under BuddyCore lock.
        unsafe {
            let ptr = Self::node_ptr(zt.hhdm_offset, pfn);
            let node = ptr.read();
            debug_assert_eq!(node.magic, FREE_NODE_MAGIC);
            debug_assert_eq!(node.order, order as u64);
            if node.prev_pfn != NO_PFN {
                let prev_ptr = Self::node_ptr(zt.hhdm_offset, node.prev_pfn);
                (*prev_ptr).next_pfn = node.next_pfn;
            } else {
                self.free_heads[order] = node.next_pfn;
            }
            if node.next_pfn != NO_PFN {
                let next_ptr = Self::node_ptr(zt.hhdm_offset, node.next_pfn);
                (*next_ptr).prev_pfn = node.prev_pfn;
            }
            (*ptr).magic = 0;
        }
        self.order_counts[order] -= 1;
    }

    fn alloc_order(&mut self, zt: &ZoneTable, order: usize) -> Option<u64> {
        if order > MAX_ORDER {
            return None;
        }
        let mut found = None;
        for o in order..=MAX_ORDER {
            if self.free_heads[o] != NO_PFN {
                found = Some(o);
                break;
            }
        }
        let (mut cur_order, pfn) = match found {
            Some(o) => (o, self.pop_free_block(zt, o)?),
            None => (MAX_ORDER, self.pop_raw_order10()?),
        };
        let zone_idx = zt.find_zone_idx(pfn)?;

        while cur_order > order {
            cur_order -= 1;
            let buddy_pfn = pfn + (1u64 << cur_order);
            self.push_free_block(zt, zone_idx, buddy_pfn, cur_order);
        }

        let pages = 1usize << order;
        self.free_pages -= pages;
        let zone = &zt.zones[zone_idx];
        for i in 0..pages {
            zone.state_at(pfn + i as u64)
                .store(pack_state(STATE_ALLOC, 0), Ordering::Release);
        }
        Some(pfn)
    }

    /// Pop up to `out.len()` order-0 pages in a single Buddy lock acquisition,
    /// grabbing whole higher-order blocks when available to avoid redundant splits.
    fn alloc_order0_batch(&mut self, zt: &ZoneTable, out: &mut [u64]) -> usize {
        let mut got = 0usize;
        while got < out.len() {
            let rem = out.len() - got;
            // Choose the largest order whose block fits entirely within `rem`.
            let max_fit_order = (usize::BITS - 1 - rem.leading_zeros()) as usize;
            let max_fit_order = max_fit_order.min(MAX_ORDER);

            let mut popped: Option<(u64, usize)> = None;
            for o in (0..=max_fit_order).rev() {
                if self.free_heads[o] != NO_PFN {
                    if let Some(pfn) = self.pop_free_block(zt, o) {
                        popped = Some((pfn, o));
                        break;
                    }
                }
            }

            if let Some((pfn, o)) = popped {
                let count = 1usize << o;
                self.free_pages -= count;
                if let Some(zone) = zt.find_zone(pfn) {
                    for i in 0..count {
                        let sub = pfn + i as u64;
                        zone.state_at(sub)
                            .store(pack_state(STATE_MAGAZINE, 0), Ordering::Release);
                        out[got] = sub;
                        got += 1;
                    }
                }
            } else {
                // Only blocks larger than `rem` exist: split down to order 0.
                if let Some(pfn) = self.alloc_order(zt, 0) {
                    if let Some(zone) = zt.find_zone(pfn) {
                        zone.state_at(pfn)
                            .store(pack_state(STATE_MAGAZINE, 0), Ordering::Release);
                    }
                    out[got] = pfn;
                    got += 1;
                } else {
                    break;
                }
            }
        }
        got
    }

    fn free_order(&mut self, zt: &ZoneTable, mut pfn: u64, mut order: usize) {
        debug_assert!(order <= MAX_ORDER);
        debug_assert!((pfn & ((1u64 << order) - 1)) == 0);
        let Some(zone_idx) = zt.find_zone_idx(pfn) else {
            return;
        };
        let zone = &zt.zones[zone_idx];
        let pages = 1usize << order;
        if pages > 1 {
            // SAFETY: `[pfn + 1, pfn + pages)` lies inside `zone` and `BuddyCore` lock is held.
            unsafe {
                let tail_ptr = zone.state_at(pfn + 1) as *const AtomicU8 as *mut u8;
                core::ptr::write_bytes(tail_ptr, pack_state(STATE_FREE_TAIL, 0), pages - 1);
            }
        }
        self.free_pages += pages;

        while order < MAX_ORDER {
            let buddy_pfn = pfn ^ (1u64 << order);
            if !zone.contains_pfn(buddy_pfn) {
                break;
            }
            let expected = pack_state(STATE_FREE_HEAD, order);
            if zone.state_at(buddy_pfn).load(Ordering::Acquire) != expected {
                break;
            }
            self.remove_free_block(zt, buddy_pfn, order);
            let upper = pfn.max(buddy_pfn);
            zone.state_at(upper)
                .store(pack_state(STATE_FREE_TAIL, 0), Ordering::Release);
            pfn = pfn.min(buddy_pfn);
            order += 1;
        }

        self.push_free_block(zt, zone_idx, pfn, order);
    }

    /// Free an arbitrary contiguous range `[start_pfn, start_pfn + count)` by decomposing
    /// it into maximal naturally-aligned buddy blocks. Contiguous `MAX_ORDER` (4 MiB) runs
    /// are recorded in `raw_order10` lazily without writing intrusive `FreeNode` headers into
    /// untouched RAM pages (eliminates multi-second boot page-fault storms on multi-GiB guests).
    fn free_range(&mut self, zt: &ZoneTable, start_pfn: u64, count: usize) {
        let mut pfn = start_pfn;
        let end_pfn = start_pfn + count as u64;
        while pfn < end_pfn {
            let rem = end_pfn - pfn;
            let align_order = if pfn == 0 {
                MAX_ORDER
            } else {
                (pfn.trailing_zeros() as usize).min(MAX_ORDER)
            };
            let size_order = (u64::BITS - 1 - rem.leading_zeros()) as usize;
            let order = align_order.min(size_order).min(MAX_ORDER);
            if order == MAX_ORDER && self.raw_order10_len < MAX_RANGES {
                let blocks = rem >> MAX_ORDER;
                let run_pages = blocks << MAX_ORDER;
                let run_end = pfn + run_pages;
                self.raw_order10[self.raw_order10_len] = PfnRange {
                    start: pfn,
                    end: run_end,
                };
                self.raw_order10_len += 1;
                self.order_counts[MAX_ORDER] += blocks as usize;
                self.free_pages += run_pages as usize;
                pfn = run_end;
            } else {
                self.free_order(zt, pfn, order);
                pfn += 1u64 << order;
            }
        }
    }
}

struct MagazineData {
    count: usize,
    pfns: [u64; MAGAZINE_CAP],
}

impl MagazineData {
    const fn new() -> Self {
        Self {
            count: 0,
            pfns: [0; MAGAZINE_CAP],
        }
    }
}

/// Lock-free local Per-CPU order-0 magazine slot.
///
/// Uses IRQ disable + single uncontended atomic try-claim (`busy`) so:
/// - On bare-metal SMP, each CPU exclusively hits its own cache-line-isolated slot with zero
///   global lock traffic on 63/64 ops and zero risk of IRQ deadlock.
/// - On multi-threaded host tests where multiple OS threads may share `cpu_id == 0`, contention
///   never causes UB and falls back cleanly to the Buddy depot.
struct CpuMagazine {
    busy: AtomicBool,
    cached_count: AtomicUsize,
    // Per-CPU stats inside the CPU's own cache-line-isolated slot: updated via plain
    // non-RMW load+store while `busy` is held, eliminating global atomic cache-line bouncing.
    alloc_hits: AtomicU64,
    free_hits: AtomicU64,
    refills: AtomicU64,
    drains: AtomicU64,
    data: UnsafeCell<MagazineData>,
}

// SAFETY: Access to `data` is serialized by the `busy` atomic claim (Acquire/Release).
unsafe impl Send for CpuMagazine {}
unsafe impl Sync for CpuMagazine {}

impl CpuMagazine {
    const fn new() -> Self {
        Self {
            busy: AtomicBool::new(false),
            cached_count: AtomicUsize::new(0),
            alloc_hits: AtomicU64::new(0),
            free_hits: AtomicU64::new(0),
            refills: AtomicU64::new(0),
            drains: AtomicU64::new(0),
            data: UnsafeCell::new(MagazineData::new()),
        }
    }

    #[inline]
    fn try_claim(&self) -> Option<MagazineGuard<'_>> {
        let irq_flags = irq_save_disable();
        if self
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(MagazineGuard {
                mag: self,
                irq_flags,
            })
        } else {
            irq_restore(irq_flags);
            None
        }
    }
}

struct MagazineGuard<'a> {
    mag: &'a CpuMagazine,
    irq_flags: usize,
}

impl MagazineGuard<'_> {
    #[inline]
    fn data_mut(&mut self) -> &mut MagazineData {
        // SAFETY: `busy` was exclusively acquired via CAS(false -> true, Acquire).
        unsafe { &mut *self.mag.data.get() }
    }
}

impl Drop for MagazineGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: We hold exclusive ownership of `data` until `busy.store(false, Release)`.
        let cnt = unsafe { (*self.mag.data.get()).count };
        self.mag.cached_count.store(cnt, Ordering::Relaxed);
        self.mag.busy.store(false, Ordering::Release);
        irq_restore(self.irq_flags);
    }
}

#[derive(Copy, Clone, Default)]
struct PfnRange {
    start: u64,
    end: u64,
}

/// Multi-order Buddy physical frame allocator with Per-CPU order-0 magazines and atomic refcounts.
pub struct BuddyAllocator {
    initialized: AtomicBool,
    zones: UnsafeCell<ZoneTable>,
    core: IrqSpinLock<BuddyCore>,
    magazines: PerCpu<CpuMagazine>,
}

// SAFETY: `zones` is written once before `initialized` is stored with `Ordering::Release` and
// only read afterwards; mutable state is protected by `core` (`IrqSpinLock`) or `CpuMagazine`.
unsafe impl Send for BuddyAllocator {}
unsafe impl Sync for BuddyAllocator {}

/// Diagnostic counters for the Per-CPU magazine cache.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct MagazineStats {
    pub alloc_hits: u64,
    pub free_hits: u64,
    pub refills: u64,
    pub drains: u64,
    pub cached_frames: usize,
}

const EMPTY_MAG: CachePadded<CpuMagazine> = CachePadded::new(CpuMagazine::new());

impl BuddyAllocator {
    /// Create an uninitialized `BuddyAllocator` suitable for `static` storage.
    pub const fn new_uninit() -> Self {
        Self {
            initialized: AtomicBool::new(false),
            zones: UnsafeCell::new(ZoneTable::empty()),
            core: IrqSpinLock::with_rank(BuddyCore::new(), LockRank::FrameAlloc),
            magazines: PerCpu::from_array([EMPTY_MAG; MAX_CPUS]),
        }
    }

    /// Initialize from architecture-neutral [`BootInfo`] (zero heap allocations).
    pub fn init_from_boot_info(&self, boot_info: &BootInfo) -> SysResult<()> {
        if self.initialized.load(Ordering::Acquire) {
            return Ok(());
        }

        let mut usable = [PfnRange::default(); MAX_RANGES];
        let mut usable_n = 0usize;

        for region in boot_info.regions() {
            if region.kind != MemRegionKind::Usable || region.len == 0 {
                continue;
            }
            // Never manage physical page 0 so `PhysAddr::ZERO` stays a sentinel.
            let raw_start = region.base.as_u64().max(PAGE_SIZE as u64);
            let raw_end = region.end().as_u64();
            let start = align_up_u64(raw_start, PAGE_SIZE as u64) >> PAGE_SHIFT;
            let end = align_down_u64(raw_end, PAGE_SIZE as u64) >> PAGE_SHIFT;
            if start < end && usable_n < MAX_RANGES {
                usable[usable_n] = PfnRange { start, end };
                usable_n += 1;
            }
        }

        let mut reserved = [PfnRange::default(); MAX_RANGES];
        let mut reserved_n = 0usize;
        let mut add_reserved_bytes = |pa: PhysAddr, len: u64| {
            if len == 0 || reserved_n >= MAX_RANGES {
                return;
            }
            let start = align_down_u64(pa.as_u64(), PAGE_SIZE as u64) >> PAGE_SHIFT;
            let end = align_up_u64(pa.as_u64().saturating_add(len), PAGE_SIZE as u64) >> PAGE_SHIFT;
            if start < end {
                reserved[reserved_n] = PfnRange { start, end };
                reserved_n += 1;
            }
        };

        for region in boot_info.regions() {
            if region.kind != MemRegionKind::Usable && region.len > 0 {
                add_reserved_bytes(region.base, region.len);
            }
        }
        if boot_info.kernel_pa_end > boot_info.kernel_pa_start {
            add_reserved_bytes(
                boot_info.kernel_pa_start,
                boot_info.kernel_pa_end - boot_info.kernel_pa_start,
            );
        }
        if boot_info.has_initramfs() {
            add_reserved_bytes(boot_info.initramfs_pa, boot_info.initramfs_len);
        }
        if !boot_info.dtb_pa.is_null() {
            let mut dtb_len = 64 * 1024u64;
            // Read the actual FDT `totalsize` when `dtb_pa` falls within a declared memory region
            // so larger QEMU DTBs (> 64 KiB) are fully reserved and never handed out by Buddy.
            let dtb_in_ram = boot_info.regions().iter().any(|r| {
                boot_info.dtb_pa.as_u64() >= r.base.as_u64()
                    && boot_info.dtb_pa.as_u64().saturating_add(40) <= r.end().as_u64()
            });
            if dtb_in_ram {
                let ptr = boot_info.dtb_pa.to_virt(boot_info.hhdm_offset).as_ptr::<u8>();
                // SAFETY: `dtb_pa` falls inside a declared boot memory region accessible via HHDM.
                if let Ok(fdt) = unsafe { r20_core::fdt::Fdt::from_ptr(ptr) } {
                    dtb_len = (fdt.totalsize() as u64).max(dtb_len);
                }
            }
            add_reserved_bytes(boot_info.dtb_pa, dtb_len);
        }
        if !boot_info.acpi_rsdp_pa.is_null() {
            add_reserved_bytes(boot_info.acpi_rsdp_pa, PAGE_SIZE as u64);
        }

        // Subtract reserved ranges from usable ranges.
        for r_idx in 0..reserved_n {
            let res = reserved[r_idx];
            let mut next_usable = [PfnRange::default(); MAX_RANGES];
            let mut next_n = 0usize;
            for u_idx in 0..usable_n {
                let u = usable[u_idx];
                if res.end <= u.start || res.start >= u.end {
                    if next_n < MAX_RANGES {
                        next_usable[next_n] = u;
                        next_n += 1;
                    }
                } else {
                    if u.start < res.start && next_n < MAX_RANGES {
                        next_usable[next_n] = PfnRange {
                            start: u.start,
                            end: res.start,
                        };
                        next_n += 1;
                    }
                    if res.end < u.end && next_n < MAX_RANGES {
                        next_usable[next_n] = PfnRange {
                            start: res.end,
                            end: u.end,
                        };
                        next_n += 1;
                    }
                }
            }
            usable = next_usable;
            usable_n = next_n;
        }

        self.init_from_pfn_ranges(&mut usable[..usable_n], boot_info.hhdm_offset)
    }

    /// Initialize from a single contiguous physical memory region `[base_pa, base_pa + len_bytes)`.
    pub fn init_from_memory(
        &self,
        base_pa: PhysAddr,
        len_bytes: usize,
        hhdm_offset: u64,
    ) -> SysResult<()> {
        if self.initialized.load(Ordering::Acquire) {
            return Ok(());
        }
        let raw_start = base_pa.as_u64().max(PAGE_SIZE as u64);
        let raw_end = base_pa.as_u64().saturating_add(len_bytes as u64);
        let start = align_up_u64(raw_start, PAGE_SIZE as u64) >> PAGE_SHIFT;
        let end = align_down_u64(raw_end, PAGE_SIZE as u64) >> PAGE_SHIFT;
        if start >= end {
            return Err(Errno::EINVAL);
        }
        let mut ranges = [PfnRange { start, end }];
        self.init_from_pfn_ranges(&mut ranges, hhdm_offset)
    }

    fn init_from_pfn_ranges(&self, ranges: &mut [PfnRange], hhdm_offset: u64) -> SysResult<()> {
        if ranges.is_empty() {
            return Err(Errno::ENOMEM);
        }

        // Insertion sort by start PFN.
        for i in 1..ranges.len() {
            let mut j = i;
            while j > 0 && ranges[j - 1].start > ranges[j].start {
                ranges.swap(j - 1, j);
                j -= 1;
            }
        }

        // Merge overlapping/adjacent ranges.
        let mut merged = [PfnRange::default(); MAX_RANGES];
        let mut merged_n = 0usize;
        for &r in ranges.iter() {
            if r.start >= r.end {
                continue;
            }
            if merged_n > 0 && r.start <= merged[merged_n - 1].end {
                merged[merged_n - 1].end = merged[merged_n - 1].end.max(r.end);
            } else if merged_n < MAX_RANGES {
                merged[merged_n] = r;
                merged_n += 1;
            }
        }
        if merged_n == 0 {
            return Err(Errno::ENOMEM);
        }

        // Group ranges into physical zones separated by large MMIO holes.
        let mut zone_spans = [PfnRange::default(); MAX_ZONES];
        let mut zone_n = 0usize;
        for i in 0..merged_n {
            let r = merged[i];
            if zone_n > 0 && r.start.saturating_sub(zone_spans[zone_n - 1].end) <= MAX_ZONE_GAP_PAGES
            {
                zone_spans[zone_n - 1].end = r.end;
            } else if zone_n < MAX_ZONES {
                zone_spans[zone_n] = r;
                zone_n += 1;
            }
        }

        let mut zt = ZoneTable::empty();
        zt.hhdm_offset = hhdm_offset;

        // Carve metadata pages for each zone from the high end of the largest usable range
        // so low-end 2 MiB alignment is preserved.
        for z in 0..zone_n {
            let span = zone_spans[z];
            let page_count = (span.end - span.start) as usize;
            let ref_bytes = align_up(page_count * size_of::<AtomicU32>(), 64);
            let state_bytes = page_count * size_of::<AtomicU8>();
            let total_meta_bytes = align_up(ref_bytes + state_bytes, PAGE_SIZE);
            let meta_pages = (total_meta_bytes / PAGE_SIZE) as u64;

            // Find the largest usable range that can hold `meta_pages`.
            let mut best_idx = None;
            let mut best_len = 0u64;
            for i in 0..merged_n {
                let len = merged[i].end - merged[i].start;
                if len >= meta_pages && len > best_len {
                    best_len = len;
                    best_idx = Some(i);
                }
            }
            let idx = best_idx.ok_or(Errno::ENOMEM)?;
            let meta_start_pfn = merged[idx].end - meta_pages;
            merged[idx].end = meta_start_pfn;

            let meta_va = PhysAddr::from_pfn(meta_start_pfn)
                .to_virt(hhdm_offset)
                .as_mut_ptr::<u8>();
            // SAFETY: `[meta_start_pfn, meta_start_pfn + meta_pages)` is exclusively carved usable RAM.
            unsafe {
                core::ptr::write_bytes(meta_va, 0, total_meta_bytes);
            }

            let refcounts = meta_va as *mut AtomicU32;
            // SAFETY: `ref_bytes` is 64-byte aligned and fits inside `total_meta_bytes`.
            let states = unsafe { meta_va.add(ref_bytes) as *mut AtomicU8 };

            zt.zones[zt.count] = PhysZone {
                base_pfn: span.start,
                page_count,
                refcounts,
                states,
            };
            zt.count += 1;
        }

        let mut core = self.core.lock();
        // SAFETY: We hold `self.core` and `self.initialized` is still `false`.
        unsafe {
            *self.zones.get() = zt;
        }
        let zt_ref = unsafe { &*self.zones.get() };

        // Seed all remaining usable ranges into the buddy allocator.
        let mut total_pages = 0usize;
        for i in 0..merged_n {
            let r = merged[i];
            if r.start < r.end {
                let count = (r.end - r.start) as usize;
                core.free_range(zt_ref, r.start, count);
                total_pages += count;
            }
        }
        core.total_pages = total_pages;
        drop(core);

        self.initialized.store(true, Ordering::Release);
        Ok(())
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Acquire)
    }

    #[inline]
    pub fn hhdm_offset(&self) -> u64 {
        if !self.is_initialized() {
            return 0;
        }
        // SAFETY: `zones` is immutable after `initialized == true` (Acquire load).
        unsafe { (*self.zones.get()).hhdm_offset }
    }

    #[inline]
    fn zone_table(&self) -> Option<&ZoneTable> {
        if !self.is_initialized() {
            return None;
        }
        // SAFETY: `zones` is initialized before `initialized` Release store.
        Some(unsafe { &*self.zones.get() })
    }

    /// Return `true` if `pa` belongs to one of this allocator's managed physical zones.
    #[inline]
    pub fn owns_pa(&self, pa: PhysAddr) -> bool {
        let Some(zt) = self.zone_table() else {
            return false;
        };
        zt.find_zone(pa.frame_number()).is_some()
    }

    /// Allocate a raw power-of-two buddy block of `order` (`0..=MAX_ORDER`), returning its
    /// physical address with refcount initialized to 1 on all subpages.
    pub fn alloc_order_raw(&self, order: usize) -> SysResult<PhysAddr> {
        if order > MAX_ORDER {
            return Err(Errno::EINVAL);
        }
        if order == 0 {
            let pfn = self.alloc_order0_pfn().ok_or(Errno::ENOMEM)?;
            return Ok(PhysAddr::from_pfn(pfn));
        }

        let zt = self.zone_table().ok_or(Errno::ENOMEM)?;
        let pfn = {
            let mut core = self.core.lock();
            core.alloc_order(zt, order)
        };
        let pfn = match pfn {
            Some(p) => p,
            None => {
                // Reclaim order-0 pages sitting in Per-CPU magazines so they can coalesce.
                self.drain_all_magazines();
                let mut core = self.core.lock();
                core.alloc_order(zt, order).ok_or(Errno::ENOMEM)?
            }
        };

        if let Some(zone) = zt.find_zone(pfn) {
            let pages = 1usize << order;
            for i in 0..pages {
                let sub = pfn + i as u64;
                let prev = zone.refcount_at(sub).swap(1, Ordering::Release);
                debug_assert_eq!(prev, 0, "freshly allocated buddy frame had non-zero refcount");
            }
        }
        Ok(PhysAddr::from_pfn(pfn))
    }

    /// Free a raw power-of-two buddy block allocated by [`Self::alloc_order_raw`].
    pub fn free_order_raw(&self, pa: PhysAddr, order: usize) {
        if order > MAX_ORDER || !pa.is_aligned((PAGE_SIZE as u64) << order) {
            return;
        }
        let pfn = pa.frame_number();
        let Some(zt) = self.zone_table() else {
            return;
        };
        let Some(zone) = zt.find_zone(pfn) else {
            return;
        };
        if order == 0 {
            let prev = zone.refcount_at(pfn).fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev >= 1, "double free detected in free_order_raw(order=0)");
            if prev == 1 {
                self.free_order0_pfn(pfn);
            }
            return;
        }

        let pages = 1usize << order;
        let mut zero_mask = [0u64; 16]; // up to 1024 pages (MAX_ORDER = 10)
        let mut all_zero = true;
        let mut any_zero = false;
        for i in 0..pages {
            let prev = zone.refcount_at(pfn + i as u64).fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev >= 1, "double free detected in free_order_raw");
            if prev == 1 {
                zero_mask[i / 64] |= 1u64 << (i % 64);
                any_zero = true;
            } else {
                all_zero = false;
            }
        }
        if all_zero {
            let mut core = self.core.lock();
            core.free_order(zt, pfn, order);
        } else if any_zero {
            let mut core = self.core.lock();
            let mut i = 0usize;
            while i < pages {
                if ((zero_mask[i / 64] >> (i % 64)) & 1) == 0 {
                    i += 1;
                    continue;
                }
                let run_start = i;
                while i < pages && ((zero_mask[i / 64] >> (i % 64)) & 1) == 1 {
                    i += 1;
                }
                core.free_range(zt, pfn + run_start as u64, i - run_start);
            }
        }
    }

    /// Fast Per-CPU order-0 allocation path (lock-free local hot path).
    fn alloc_order0_pfn(&self) -> Option<u64> {
        let zt = self.zone_table()?;
        let mag = self.magazines.get();

        // 1. Hot path: try-claim local CPU magazine with IRQs disabled.
        let mut need_refill = false;
        if let Some(mut guard) = mag.try_claim() {
            let data = guard.data_mut();
            if data.count > 0 {
                data.count -= 1;
                let pfn = data.pfns[data.count];
                // Non-RMW store on CPU-private cache line (no global atomic contention).
                let h = mag.alloc_hits.load(Ordering::Relaxed).wrapping_add(1);
                mag.alloc_hits.store(h, Ordering::Relaxed);
                drop(guard);

                self.mark_order0_allocated(zt, pfn);
                return Some(pfn);
            }
            need_refill = true;
        }

        // 2. Magazine empty -> batch-refill 64 frames from Buddy depot (no magazine lock held).
        if need_refill {
            let mut batch = [0u64; MAGAZINE_BATCH];
            let mut n = {
                let mut core = self.core.lock();
                core.alloc_order0_batch(zt, &mut batch)
            };
            if n == 0 {
                self.drain_all_magazines();
                let mut core = self.core.lock();
                n = core.alloc_order0_batch(zt, &mut batch);
            }
            if n == 0 {
                return None;
            }
            mag.refills.fetch_add(1, Ordering::Relaxed);
            let ret_pfn = batch[0];

            // Push remaining `batch[1..n]` into local magazine if possible.
            let mut leftover_start = 1usize;
            if n > 1 {
                if let Some(mut guard) = mag.try_claim() {
                    let data = guard.data_mut();
                    while leftover_start < n && data.count < MAGAZINE_CAP {
                        data.pfns[data.count] = batch[leftover_start];
                        data.count += 1;
                        leftover_start += 1;
                    }
                }
            }
            if leftover_start < n {
                let mut core = self.core.lock();
                for &pfn in &batch[leftover_start..n] {
                    core.free_order(zt, pfn, 0);
                }
            }

            self.mark_order0_allocated(zt, ret_pfn);
            return Some(ret_pfn);
        }

        // 3. Contended host-thread fallback (only if two threads share `cpu_id` simultaneously).
        let pfn = {
            let mut core = self.core.lock();
            core.alloc_order(zt, 0)
        }
        .or_else(|| {
            self.drain_all_magazines();
            let mut core = self.core.lock();
            core.alloc_order(zt, 0)
        })?;
        self.mark_order0_allocated(zt, pfn);
        Some(pfn)
    }

    #[inline(always)]
    fn mark_order0_allocated(&self, zt: &ZoneTable, pfn: u64) {
        if let Some(zone) = zt.find_zone(pfn) {
            zone.state_at(pfn)
                .store(pack_state(STATE_ALLOC, 0), Ordering::Relaxed);
            debug_assert_eq!(
                zone.refcount_at(pfn).load(Ordering::Relaxed),
                0,
                "order-0 frame allocated with non-zero refcount"
            );
            // Store directly without an atomic RMW (`swap`): `pfn` is exclusively owned here.
            zone.refcount_at(pfn).store(1, Ordering::Release);
        }
    }

    /// Fast Per-CPU order-0 free path (lock-free local hot path).
    fn free_order0_pfn(&self, pfn: u64) {
        let Some(zt) = self.zone_table() else {
            return;
        };
        if let Some(zone) = zt.find_zone(pfn) {
            zone.state_at(pfn)
                .store(pack_state(STATE_MAGAZINE, 0), Ordering::Relaxed);
        }

        let mag = self.magazines.get();
        if let Some(mut guard) = mag.try_claim() {
            let data = guard.data_mut();
            if data.count < MAGAZINE_CAP {
                data.pfns[data.count] = pfn;
                data.count += 1;
                let h = mag.free_hits.load(Ordering::Relaxed).wrapping_add(1);
                mag.free_hits.store(h, Ordering::Relaxed);
                drop(guard);
                return;
            }

            // Magazine full (128): drain 64 frames into local stack buffer, keep `pfn`.
            let mut drain = [0u64; MAGAZINE_BATCH];
            let start = data.count - MAGAZINE_BATCH;
            drain.copy_from_slice(&data.pfns[start..data.count]);
            data.count = start;
            data.pfns[data.count] = pfn;
            data.count += 1;
            let d = mag.drains.load(Ordering::Relaxed).wrapping_add(1);
            mag.drains.store(d, Ordering::Relaxed);
            drop(guard);

            let mut core = self.core.lock();
            for &dpfn in &drain {
                core.free_order(zt, dpfn, 0);
            }
            return;
        }

        // Contended fallback: return directly to Buddy depot.
        let mut core = self.core.lock();
        core.free_order(zt, pfn, 0);
    }

    /// Drain all Per-CPU order-0 magazines back into the central Buddy allocator so fragmented
    /// order-0 frames coalesce back into higher-order (including 2 MiB) blocks.
    pub fn drain_all_magazines(&self) {
        let Some(zt) = self.zone_table() else {
            return;
        };
        let mut buf = [0u64; MAGAZINE_CAP];
        for cpu in 0..MAX_CPUS {
            let mag = self.magazines.get_cpu(cpu);
            let count = if let Some(mut guard) = mag.try_claim() {
                let data = guard.data_mut();
                let n = data.count;
                if n > 0 {
                    buf[..n].copy_from_slice(&data.pfns[..n]);
                    data.count = 0;
                }
                n
            } else {
                0
            };
            if count > 0 {
                let mut core = self.core.lock();
                for &pfn in &buf[..count] {
                    core.free_order(zt, pfn, 0);
                }
            }
        }
    }

    /// Return Per-CPU magazine cache diagnostic counters.
    pub fn magazine_stats(&self) -> MagazineStats {
        let mut alloc_hits = 0u64;
        let mut free_hits = 0u64;
        let mut refills = 0u64;
        let mut drains = 0u64;
        let mut cached = 0usize;
        for cpu in 0..MAX_CPUS {
            let mag = self.magazines.get_cpu(cpu);
            alloc_hits = alloc_hits.wrapping_add(mag.alloc_hits.load(Ordering::Relaxed));
            free_hits = free_hits.wrapping_add(mag.free_hits.load(Ordering::Relaxed));
            refills = refills.wrapping_add(mag.refills.load(Ordering::Relaxed));
            drains = drains.wrapping_add(mag.drains.load(Ordering::Relaxed));
            cached += mag.cached_count.load(Ordering::Relaxed);
        }
        MagazineStats {
            alloc_hits,
            free_hits,
            refills,
            drains,
            cached_frames: cached,
        }
    }

    /// Check whether all 512 subpages of a 2 MiB frame have `ref_count == 1` (sole ownership).
    pub fn is_2m_exclusive(&self, pa: PhysAddr) -> bool {
        if !pa.is_aligned(HUGE_PAGE_SIZE as u64) {
            return false;
        }
        let Some(zt) = self.zone_table() else {
            return false;
        };
        let base_pfn = pa.frame_number();
        let Some(zone) = zt.find_zone(base_pfn) else {
            return false;
        };
        if !zone.contains_pfn(base_pfn + (PAGES_PER_2M - 1) as u64) {
            return false;
        }
        for i in 0..PAGES_PER_2M {
            if zone.refcount_at(base_pfn + i as u64).load(Ordering::Acquire) != 1 {
                return false;
            }
        }
        true
    }

    /// Increment refcount for a managed `FrameRef` (`Page4K` or `Page2M`).
    pub(crate) fn clone_frame_inner(&self, pa: PhysAddr, order: FrameOrder) {
        let Some(zt) = self.zone_table() else {
            return;
        };
        let base_pfn = pa.frame_number();
        let Some(zone) = zt.find_zone(base_pfn) else {
            return;
        };
        match order {
            FrameOrder::Page4K => {
                let prev = zone.refcount_at(base_pfn).fetch_add(1, Ordering::Relaxed);
                debug_assert!(prev >= 1, "cloning a frame with refcount 0");
            }
            FrameOrder::Page2M => {
                debug_assert!(pa.is_aligned(HUGE_PAGE_SIZE as u64));
                for i in 0..PAGES_PER_2M {
                    let prev = zone
                        .refcount_at(base_pfn + i as u64)
                        .fetch_add(1, Ordering::Relaxed);
                    debug_assert!(prev >= 1, "cloning a 2M frame subpage with refcount 0");
                }
            }
        }
    }

    /// Decrement refcount for a managed `FrameRef` and return zero-refcount frames to Buddy.
    pub(crate) fn drop_frame_inner(&self, pa: PhysAddr, order: FrameOrder) {
        let Some(zt) = self.zone_table() else {
            return;
        };
        let base_pfn = pa.frame_number();
        let Some(zone) = zt.find_zone(base_pfn) else {
            return;
        };
        match order {
            FrameOrder::Page4K => {
                let prev = zone.refcount_at(base_pfn).fetch_sub(1, Ordering::AcqRel);
                debug_assert!(prev >= 1, "double drop on 4K FrameRef");
                if prev == 1 {
                    self.free_order0_pfn(base_pfn);
                }
            }
            FrameOrder::Page2M => {
                debug_assert!(pa.is_aligned(HUGE_PAGE_SIZE as u64));
                let mut zero_mask = [0u64; 8];
                let mut all_zero = true;
                let mut any_zero = false;
                for i in 0..PAGES_PER_2M {
                    let prev = zone
                        .refcount_at(base_pfn + i as u64)
                        .fetch_sub(1, Ordering::AcqRel);
                    debug_assert!(prev >= 1, "double drop on 2M FrameRef subpage");
                    if prev == 1 {
                        zero_mask[i / 64] |= 1u64 << (i % 64);
                        any_zero = true;
                    } else {
                        all_zero = false;
                    }
                }
                if all_zero {
                    // Fast path: whole unsplit 2 MiB block returns directly as order 9.
                    let mut core = self.core.lock();
                    core.free_order(zt, base_pfn, ORDER_2M);
                } else if any_zero {
                    // Partial path: some subpages were shared after another process split its 2M PTE.
                    // Free each maximal contiguous run of newly zeroed subpages under one lock.
                    let mut core = self.core.lock();
                    let mut i = 0usize;
                    while i < PAGES_PER_2M {
                        let bit = (zero_mask[i / 64] >> (i % 64)) & 1;
                        if bit == 0 {
                            i += 1;
                            continue;
                        }
                        let run_start = i;
                        while i < PAGES_PER_2M && ((zero_mask[i / 64] >> (i % 64)) & 1) == 1 {
                            i += 1;
                        }
                        core.free_range(zt, base_pfn + run_start as u64, i - run_start);
                    }
                }
            }
        }
    }

    /// Zero a page-aligned physical range `[pa, pa + len)` through this allocator's HHDM offset
    /// using an 8x-unrolled 64-bit word loop (avoids unoptimized `memset` calls on `-neon`/`-sse2`
    /// bare-metal targets and dramatically cuts 4 KiB demand-fault latency under QEMU TCG).
    #[inline]
    fn zero_phys(&self, pa: PhysAddr, len: usize) {
        let ptr = pa.to_virt(self.hhdm_offset()).as_mut_ptr::<u64>();
        debug_assert!((ptr as usize) & 7 == 0 && len % 64 == 0);
        let words = len / 8;
        // SAFETY: `pa` is a freshly exclusively allocated page-aligned frame of `len` bytes.
        unsafe {
            let mut p = ptr;
            let end = ptr.add(words);
            while p < end {
                p.write(0);
                p.add(1).write(0);
                p.add(2).write(0);
                p.add(3).write(0);
                p.add(4).write(0);
                p.add(5).write(0);
                p.add(6).write(0);
                p.add(7).write(0);
                p = p.add(8);
            }
        }
    }
}

impl FrameAllocatorOps for BuddyAllocator {
    fn alloc_4k(&self) -> SysResult<FrameRef> {
        let pfn = self.alloc_order0_pfn().ok_or(Errno::ENOMEM)?;
        Ok(FrameRef::new(
            PhysAddr::from_pfn(pfn),
            FrameOrder::Page4K,
            frame_clone_hook,
            frame_drop_hook,
        ))
    }

    fn alloc_4k_zeroed(&self) -> SysResult<FrameRef> {
        let frame = self.alloc_4k()?;
        self.zero_phys(frame.pa(), PAGE_SIZE);
        Ok(frame)
    }

    fn alloc_2m(&self) -> SysResult<FrameRef> {
        let pa = self.alloc_order_raw(ORDER_2M)?;
        Ok(FrameRef::new(
            pa,
            FrameOrder::Page2M,
            frame_clone_hook,
            frame_drop_hook,
        ))
    }

    fn alloc_2m_zeroed(&self) -> SysResult<FrameRef> {
        let frame = self.alloc_2m()?;
        self.zero_phys(frame.pa(), HUGE_PAGE_SIZE);
        Ok(frame)
    }

    fn alloc_contiguous(&self, pages: usize) -> SysResult<PhysAddr> {
        if pages == 0 {
            return Err(Errno::EINVAL);
        }
        if pages == 1 {
            let pfn = self.alloc_order0_pfn().ok_or(Errno::ENOMEM)?;
            return Ok(PhysAddr::from_pfn(pfn));
        }

        let pow2 = pages.checked_next_power_of_two().ok_or(Errno::ENOMEM)?;
        let order = pow2.trailing_zeros() as usize;
        if order > MAX_ORDER {
            return Err(Errno::ENOMEM);
        }

        let zt = self.zone_table().ok_or(Errno::ENOMEM)?;
        let pfn = {
            let mut core = self.core.lock();
            core.alloc_order(zt, order)
        };
        let pfn = match pfn {
            Some(p) => p,
            None => {
                self.drain_all_magazines();
                let mut core = self.core.lock();
                core.alloc_order(zt, order).ok_or(Errno::ENOMEM)?
            }
        };

        let excess = (1usize << order) - pages;
        if excess > 0 {
            let mut core = self.core.lock();
            core.free_range(zt, pfn + pages as u64, excess);
        }

        if let Some(zone) = zt.find_zone(pfn) {
            for i in 0..pages {
                let prev = zone.refcount_at(pfn + i as u64).swap(1, Ordering::Release);
                debug_assert_eq!(prev, 0, "contiguous alloc page had non-zero refcount");
            }
        }
        Ok(PhysAddr::from_pfn(pfn))
    }

    fn free_contiguous(&self, pa: PhysAddr, pages: usize) {
        if pages == 0 || !pa.is_page_aligned() {
            return;
        }
        if pages == 1 {
            let _ = self.dec_ref(pa);
            return;
        }

        let Some(zt) = self.zone_table() else {
            return;
        };
        let base_pfn = pa.frame_number();
        let Some(zone) = zt.find_zone(base_pfn) else {
            return;
        };

        let mut core = self.core.lock();
        let mut run_start: Option<usize> = None;
        for i in 0..pages {
            let prev = zone
                .refcount_at(base_pfn + i as u64)
                .fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev >= 1, "double free in free_contiguous");
            if prev == 1 {
                if run_start.is_none() {
                    run_start = Some(i);
                }
            } else if let Some(rs) = run_start.take() {
                core.free_range(zt, base_pfn + rs as u64, i - rs);
            }
        }
        if let Some(rs) = run_start {
            core.free_range(zt, base_pfn + rs as u64, pages - rs);
        }
    }

    fn inc_ref(&self, pa: PhysAddr) {
        let Some(zt) = self.zone_table() else {
            return;
        };
        let pfn = pa.frame_number();
        if let Some(zone) = zt.find_zone(pfn) {
            zone.refcount_at(pfn).fetch_add(1, Ordering::Relaxed);
        }
    }

    fn dec_ref(&self, pa: PhysAddr) -> usize {
        let Some(zt) = self.zone_table() else {
            return 0;
        };
        let pfn = pa.frame_number();
        let Some(zone) = zt.find_zone(pfn) else {
            return 0;
        };
        let prev = zone.refcount_at(pfn).fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev >= 1, "refcount underflow in BuddyAllocator::dec_ref");
        if prev == 0 {
            zone.refcount_at(pfn).store(0, Ordering::Release);
            return 0;
        }
        let new_count = (prev - 1) as usize;
        if new_count == 0 {
            self.free_order0_pfn(pfn);
        }
        new_count
    }

    fn ref_count(&self, pa: PhysAddr) -> usize {
        let Some(zt) = self.zone_table() else {
            return 0;
        };
        let pfn = pa.frame_number();
        match zt.find_zone(pfn) {
            Some(zone) => zone.refcount_at(pfn).load(Ordering::Acquire) as usize,
            None => 0,
        }
    }

    fn stats(&self) -> FrameStats {
        let (total_4k, free_in_buddy, free_2m) = {
            let core = self.core.lock();
            let free_2m = core.order_counts[ORDER_2M] + core.order_counts[MAX_ORDER] * 2;
            (core.total_pages, core.free_pages, free_2m)
        };
        let mut mag_free = 0usize;
        for cpu in 0..MAX_CPUS {
            mag_free += self.magazines.get_cpu(cpu).cached_count.load(Ordering::Relaxed);
        }
        let free_4k = (free_in_buddy + mag_free).min(total_4k);
        let used_4k = total_4k.saturating_sub(free_4k);
        FrameStats {
            total_4k,
            free_4k,
            used_4k,
            free_2m,
            allocated_bytes: (used_4k as u64) * PAGE_SIZE as u64,
            free_bytes: (free_4k as u64) * PAGE_SIZE as u64,
        }
    }

    fn new_address_space(&self) -> SysResult<Arc<dyn AddressSpaceOps>> {
        Ok(crate::aspace::AddressSpace::new()?)
    }
}

/// Convert a Buddy-managed 2 MiB `FrameRef` into 512 individual 4 KiB `FrameRef`s with zero
/// refcount churn and zero memory copying.
///
/// Works safely regardless of whether the 2 MiB frame is exclusively owned (`refcount == 1`) or
/// shared across multiple address spaces (`refcount > 1`) via COW fork.
pub fn split_2m_frame_ref(frame: FrameRef) -> Vec<FrameRef> {
    assert_eq!(frame.order(), FrameOrder::Page2M);
    let base_pa = frame.into_raw();
    let mut out = Vec::with_capacity(PAGES_PER_2M);
    for i in 0..PAGES_PER_2M {
        let sub_pa = PhysAddr::new(base_pa.as_u64() + (i * PAGE_SIZE) as u64);
        out.push(FrameRef::new(
            sub_pa,
            FrameOrder::Page4K,
            frame_clone_hook,
            frame_drop_hook,
        ));
    }
    out
}

/// Check whether all 512 subpages of a 2 MiB frame have `ref_count == 1`.
pub fn is_2m_frame_exclusive(frame_alloc: &dyn FrameAllocatorOps, pa: PhysAddr) -> bool {
    if !pa.is_aligned(HUGE_PAGE_SIZE as u64) {
        return false;
    }
    for i in 0..PAGES_PER_2M {
        let sub_pa = PhysAddr::new(pa.as_u64() + (i * PAGE_SIZE) as u64);
        if frame_alloc.ref_count(sub_pa) != 1 {
            return false;
        }
    }
    true
}

// --- Global Buddy singleton & FrameRef hook dispatch ---

static GLOBAL_BUDDY: BuddyAllocator = BuddyAllocator::new_uninit();

/// Access the global physical Buddy frame allocator.
#[inline]
pub fn global_buddy() -> &'static BuddyAllocator {
    &GLOBAL_BUDDY
}

/// Initialize the global Buddy frame allocator from [`BootInfo`].
pub fn init_global(boot_info: &BootInfo) -> SysResult<()> {
    GLOBAL_BUDDY.init_from_boot_info(boot_info)
}

#[cfg(not(test))]
fn frame_clone_hook(pa: PhysAddr, order: FrameOrder) {
    GLOBAL_BUDDY.clone_frame_inner(pa, order);
}

#[cfg(not(test))]
fn frame_drop_hook(pa: PhysAddr, order: FrameOrder) {
    GLOBAL_BUDDY.drop_frame_inner(pa, order);
}

// --- Test-only isolated multi-arena support so parallel unit tests never interfere ---

#[cfg(test)]
mod test_registry {
    use alloc::alloc::{alloc_zeroed, dealloc, Layout};
    use alloc::sync::Arc;
    use alloc::vec::Vec;

    use super::*;

    struct TestBacking {
        ptr: *mut u8,
        layout: Layout,
    }

    unsafe impl Send for TestBacking {}
    unsafe impl Sync for TestBacking {}

    impl Drop for TestBacking {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated with `self.layout` via `alloc_zeroed`.
            unsafe {
                dealloc(self.ptr, self.layout);
            }
        }
    }

    pub struct TestArenaEntry {
        pub base_pa: u64,
        pub end_pa: u64,
        pub buddy: Arc<BuddyAllocator>,
        _backing: Arc<TestBacking>,
    }

    static TEST_ARENAS: IrqSpinLock<Vec<TestArenaEntry>> =
        IrqSpinLock::with_rank(Vec::new(), LockRank::None);

    /// Isolated host-test physical memory arena backed by a 2 MiB-aligned host allocation.
    pub struct TestBuddyArena {
        pub buddy: Arc<BuddyAllocator>,
        pub base_pa: PhysAddr,
        pub len_bytes: usize,
        pub hhdm_offset: u64,
        _backing: Arc<TestBacking>,
    }

    impl TestBuddyArena {
        /// Create an isolated test arena of `size_bytes` (rounded up to a multiple of 2 MiB)
        /// mapped at a unique 2 MiB-aligned synthetic physical base address.
        pub fn new(size_bytes: usize) -> Self {
            static NEXT_SYNTH_PA: AtomicU64 = AtomicU64::new(0x0010_0000_0000);
            let aligned_size = align_up(size_bytes.max(4 * HUGE_PAGE_SIZE), HUGE_PAGE_SIZE);
            let layout = Layout::from_size_align(aligned_size, HUGE_PAGE_SIZE).expect("layout");
            // SAFETY: non-zero size, valid power-of-two alignment.
            let ptr = unsafe { alloc_zeroed(layout) };
            assert!(!ptr.is_null(), "host allocation for TestBuddyArena failed");

            let base_pa_raw = NEXT_SYNTH_PA.fetch_add(aligned_size as u64 + HUGE_PAGE_SIZE as u64, Ordering::Relaxed);
            let base_pa = PhysAddr::new(base_pa_raw);
            let hhdm_offset = (ptr as u64).wrapping_sub(base_pa_raw);

            let backing = Arc::new(TestBacking { ptr, layout });
            let buddy = Arc::new(BuddyAllocator::new_uninit());
            buddy
                .init_from_memory(base_pa, aligned_size, hhdm_offset)
                .expect("init test buddy");

            let entry = TestArenaEntry {
                base_pa: base_pa_raw,
                end_pa: base_pa_raw + aligned_size as u64,
                buddy: Arc::clone(&buddy),
                _backing: Arc::clone(&backing),
            };
            TEST_ARENAS.lock().push(entry);

            Self {
                buddy,
                base_pa,
                len_bytes: aligned_size,
                hhdm_offset,
                _backing: backing,
            }
        }
    }

    impl Drop for TestBuddyArena {
        fn drop(&mut self) {
            let base = self.base_pa.as_u64();
            let mut list = TEST_ARENAS.lock();
            if let Some(pos) = list.iter().position(|e| e.base_pa == base) {
                list.swap_remove(pos);
            }
        }
    }

    pub fn lookup_test_buddy(pa: PhysAddr) -> Option<Arc<BuddyAllocator>> {
        let addr = pa.as_u64();
        let list = TEST_ARENAS.lock();
        for entry in list.iter() {
            if addr >= entry.base_pa && addr < entry.end_pa {
                return Some(Arc::clone(&entry.buddy));
            }
        }
        None
    }
}

#[cfg(test)]
pub use test_registry::TestBuddyArena;

#[cfg(test)]
fn frame_clone_hook(pa: PhysAddr, order: FrameOrder) {
    if GLOBAL_BUDDY.owns_pa(pa) {
        GLOBAL_BUDDY.clone_frame_inner(pa, order);
    } else if let Some(b) = test_registry::lookup_test_buddy(pa) {
        b.clone_frame_inner(pa, order);
    }
}

#[cfg(test)]
fn frame_drop_hook(pa: PhysAddr, order: FrameOrder) {
    if GLOBAL_BUDDY.owns_pa(pa) {
        GLOBAL_BUDDY.drop_frame_inner(pa, order);
    } else if let Some(b) = test_registry::lookup_test_buddy(pa) {
        b.drop_frame_inner(pa, order);
    }
}
