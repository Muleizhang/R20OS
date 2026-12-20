//! Per-CPU magazine Slab allocator (16 B .. 8 KiB size classes, large allocations falling back
//! to [`crate::buddy::BuddyAllocator`]) and `GlobalAlloc`-compatible [`R20Allocator`].

use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::mem::size_of;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{align_up, VirtAddr, PAGE_SIZE};
use r20_core::mm_iface::FrameAllocatorOps;
use r20_core::sync::{irq_restore, irq_save_disable, CachePadded, IrqSpinLock, LockRank, PerCpu, MAX_CPUS};

use crate::buddy::BuddyAllocator;

/// Number of slab size classes: 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192 bytes.
pub const NUM_SIZE_CLASSES: usize = 10;
/// Number of sub-page slab classes backed by `SlabHeader` slabs (`16 B .. 2048 B`).
const NUM_SUBPAGE_CLASSES: usize = 8;

/// Object sizes for each size class (bytes).
pub const SIZE_CLASSES: [usize; NUM_SIZE_CLASSES] = [
    16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
];

/// Buddy order of the backing slab block for each size class.
/// Classes 8 (4 KiB) and 9 (8 KiB) are direct page/2-page objects with no in-page header.
const SLAB_ORDERS: [usize; NUM_SIZE_CLASSES] = [
    0, // 16 B   -> 4 KiB slab
    0, // 32 B   -> 4 KiB slab
    0, // 64 B   -> 4 KiB slab
    0, // 128 B  -> 4 KiB slab
    0, // 256 B  -> 4 KiB slab
    0, // 512 B  -> 4 KiB slab
    1, // 1024 B -> 8 KiB slab
    2, // 2048 B -> 16 KiB slab
    0, // 4096 B -> direct order-0 page
    1, // 8192 B -> direct order-1 block
];

/// Per-CPU object magazine capacity per size class.
const SLAB_MAG_CAP: usize = 32;
/// Refill/drain batch count for small object classes (`16 B .. 2048 B`).
const SMALL_BATCH: usize = 16;
/// Refill/drain batch count for direct page classes (`4096 B`, `8192 B`).
const PAGE_BATCH: usize = 8;

const SLAB_MAGIC: u64 = 0x5232_3053_4C41_4200; // "R20SLAB\0"

/// Map an allocation `Layout` to its size class index (`0..NUM_SIZE_CLASSES`), or `None` if it
/// exceeds 8 KiB and should fall back directly to the Buddy allocator.
#[inline]
pub const fn size_class_for_layout(layout: Layout) -> Option<usize> {
    let eff = if layout.size() > layout.align() {
        layout.size()
    } else {
        layout.align()
    };
    if eff <= 16 {
        Some(0)
    } else if eff <= 32 {
        Some(1)
    } else if eff <= 64 {
        Some(2)
    } else if eff <= 128 {
        Some(3)
    } else if eff <= 256 {
        Some(4)
    } else if eff <= 512 {
        Some(5)
    } else if eff <= 1024 {
        Some(6)
    } else if eff <= 2048 {
        Some(7)
    } else if eff <= 4096 {
        Some(8)
    } else if eff <= 8192 {
        Some(9)
    } else {
        None
    }
}

#[inline]
const fn batch_size_for_class(class_idx: usize) -> usize {
    if class_idx < NUM_SUBPAGE_CLASSES {
        SMALL_BATCH
    } else {
        PAGE_BATCH
    }
}

#[repr(C, align(64))]
struct SlabHeader {
    magic: u64,
    next: *mut SlabHeader,
    prev: *mut SlabHeader,
    free_head: *mut u8,
    in_use: u16,
    capacity: u16,
    class_idx: u8,
    in_partial: u8,
    _pad: [u8; 2],
}

const _: () = assert!(size_of::<SlabHeader>() <= 64);

#[inline]
const fn slab_first_offset(class_idx: usize) -> usize {
    let obj_size = SIZE_CLASSES[class_idx];
    align_up(size_of::<SlabHeader>(), obj_size)
}

#[inline]
const fn slab_capacity(class_idx: usize) -> usize {
    let slab_bytes = PAGE_SIZE << SLAB_ORDERS[class_idx];
    let first = slab_first_offset(class_idx);
    (slab_bytes - first) / SIZE_CLASSES[class_idx]
}

struct ClassDepot {
    partial_head: *mut SlabHeader,
}

// SAFETY: `ClassDepot` is only accessed while holding its `IrqSpinLock`.
unsafe impl Send for ClassDepot {}

impl ClassDepot {
    const fn new() -> Self {
        Self {
            partial_head: ptr::null_mut(),
        }
    }

    unsafe fn link_partial(&mut self, hdr: *mut SlabHeader) {
        debug_assert_eq!((*hdr).in_partial, 0);
        let old = self.partial_head;
        (*hdr).prev = ptr::null_mut();
        (*hdr).next = old;
        if !old.is_null() {
            (*old).prev = hdr;
        }
        self.partial_head = hdr;
        (*hdr).in_partial = 1;
    }

    unsafe fn unlink_partial(&mut self, hdr: *mut SlabHeader) {
        debug_assert_eq!((*hdr).in_partial, 1);
        let prev = (*hdr).prev;
        let next = (*hdr).next;
        if !prev.is_null() {
            (*prev).next = next;
        } else {
            self.partial_head = next;
        }
        if !next.is_null() {
            (*next).prev = prev;
        }
        (*hdr).prev = ptr::null_mut();
        (*hdr).next = ptr::null_mut();
        (*hdr).in_partial = 0;
    }

    /// Pop up to `out.len()` objects from existing partial slabs.
    unsafe fn pop_batch(&mut self, out: &mut [*mut u8]) -> usize {
        let mut got = 0usize;
        while got < out.len() && !self.partial_head.is_null() {
            let hdr = self.partial_head;
            debug_assert_eq!((*hdr).magic, SLAB_MAGIC);
            while got < out.len() && !(*hdr).free_head.is_null() {
                let obj = (*hdr).free_head;
                let next_free = *(obj as *const *mut u8);
                (*hdr).free_head = next_free;
                (*hdr).in_use += 1;
                out[got] = obj;
                got += 1;
            }
            if (*hdr).free_head.is_null() {
                self.unlink_partial(hdr);
            }
        }
        got
    }

    /// Return `objs` to their owning slabs, collecting any slabs that became completely empty
    /// into `empty_out` so the caller can return them to Buddy AFTER unlocking this depot
    /// (avoiding any lock nesting between `LockRank::Heap` and `LockRank::FrameAlloc`).
    unsafe fn push_batch(
        &mut self,
        class_idx: usize,
        objs: &[*mut u8],
        empty_out: &mut [*mut SlabHeader],
    ) -> usize {
        let slab_bytes = PAGE_SIZE << SLAB_ORDERS[class_idx];
        let slab_mask = !(slab_bytes - 1);
        let mut empty_n = 0usize;

        for &obj in objs {
            let hdr = ((obj as usize) & slab_mask) as *mut SlabHeader;
            debug_assert_eq!((*hdr).magic, SLAB_MAGIC);
            debug_assert_eq!((*hdr).class_idx as usize, class_idx);
            debug_assert!((*hdr).in_use > 0);

            *(obj as *mut *mut u8) = (*hdr).free_head;
            (*hdr).free_head = obj;
            (*hdr).in_use -= 1;

            if (*hdr).in_use == 0 {
                if (*hdr).in_partial != 0 {
                    self.unlink_partial(hdr);
                }
                if empty_n < empty_out.len() {
                    empty_out[empty_n] = hdr;
                    empty_n += 1;
                } else {
                    // Fallback if caller buffer is full: keep in partial list.
                    self.link_partial(hdr);
                }
            } else if (*hdr).in_partial == 0 {
                self.link_partial(hdr);
            }
        }
        empty_n
    }
}

#[derive(Copy, Clone)]
struct ObjectMagazine {
    count: usize,
    objs: [*mut u8; SLAB_MAG_CAP],
}

impl ObjectMagazine {
    const fn new() -> Self {
        Self {
            count: 0,
            objs: [ptr::null_mut(); SLAB_MAG_CAP],
        }
    }
}

struct CpuSlabCache {
    busy: AtomicBool,
    // CPU-private stats updated via non-RMW load+store inside `CpuSlabGuard` (zero global contention).
    fast_allocs: AtomicU64,
    fast_frees: AtomicU64,
    mags: UnsafeCell<[ObjectMagazine; NUM_SIZE_CLASSES]>,
}

// SAFETY: Access to `mags` is serialized by `busy` atomic claim (Acquire/Release).
unsafe impl Send for CpuSlabCache {}
unsafe impl Sync for CpuSlabCache {}

impl CpuSlabCache {
    const fn new() -> Self {
        Self {
            busy: AtomicBool::new(false),
            fast_allocs: AtomicU64::new(0),
            fast_frees: AtomicU64::new(0),
            mags: UnsafeCell::new([ObjectMagazine::new(); NUM_SIZE_CLASSES]),
        }
    }

    #[inline]
    fn try_claim(&self) -> Option<CpuSlabGuard<'_>> {
        let irq_flags = irq_save_disable();
        if self
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(CpuSlabGuard {
                cache: self,
                irq_flags,
            })
        } else {
            irq_restore(irq_flags);
            None
        }
    }
}

struct CpuSlabGuard<'a> {
    cache: &'a CpuSlabCache,
    irq_flags: usize,
}

impl CpuSlabGuard<'_> {
    #[inline]
    fn mags_mut(&mut self) -> &mut [ObjectMagazine; NUM_SIZE_CLASSES] {
        // SAFETY: `busy` CAS acquired exclusive access.
        unsafe { &mut *self.cache.mags.get() }
    }
}

impl Drop for CpuSlabGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.cache.busy.store(false, Ordering::Release);
        irq_restore(self.irq_flags);
    }
}

/// Diagnostic statistics for the Slab allocator.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SlabStats {
    pub fast_allocs: u64,
    pub fast_frees: u64,
    pub depot_refills: u64,
    pub depot_drains: u64,
    pub large_allocs: u64,
    pub large_frees: u64,
    pub active_slabs: usize,
}

const EMPTY_CPU_SLAB: CachePadded<CpuSlabCache> = CachePadded::new(CpuSlabCache::new());
const EMPTY_DEPOT: IrqSpinLock<ClassDepot> = IrqSpinLock::with_rank(ClassDepot::new(), LockRank::Heap);

/// Per-CPU magazine Slab allocator backed by a [`BuddyAllocator`].
pub struct SlabAllocator {
    buddy: AtomicPtr<BuddyAllocator>,
    per_cpu: PerCpu<CpuSlabCache>,
    depots: [IrqSpinLock<ClassDepot>; NUM_SUBPAGE_CLASSES],
    active_slabs: AtomicUsize,
    depot_refills: AtomicU64,
    depot_drains: AtomicU64,
    large_allocs: AtomicU64,
    large_frees: AtomicU64,
}

// SAFETY: `buddy` points to a `'static` or long-lived `BuddyAllocator` with thread-safe ops;
// per-CPU caches and class depots are properly synchronized.
unsafe impl Send for SlabAllocator {}
unsafe impl Sync for SlabAllocator {}

impl SlabAllocator {
    /// Create an uninitialized `SlabAllocator` suitable for `static` storage.
    pub const fn new_uninit() -> Self {
        Self {
            buddy: AtomicPtr::new(ptr::null_mut()),
            per_cpu: PerCpu::from_array([EMPTY_CPU_SLAB; MAX_CPUS]),
            depots: [EMPTY_DEPOT; NUM_SUBPAGE_CLASSES],
            active_slabs: AtomicUsize::new(0),
            depot_refills: AtomicU64::new(0),
            depot_drains: AtomicU64::new(0),
            large_allocs: AtomicU64::new(0),
            large_frees: AtomicU64::new(0),
        }
    }

    /// Attach a [`BuddyAllocator`] backend to this slab allocator.
    ///
    /// # Safety
    /// The caller must guarantee `buddy` outlives all allocations and operations on `self`.
    pub unsafe fn init_with_buddy_ptr(&self, buddy: *const BuddyAllocator) {
        self.buddy.store(buddy as *mut BuddyAllocator, Ordering::Release);
    }

    /// Attach a `'static` [`BuddyAllocator`] backend safely.
    pub fn init(&self, buddy: &'static BuddyAllocator) {
        // SAFETY: `buddy` has `'static` lifetime.
        unsafe {
            self.init_with_buddy_ptr(buddy as *const BuddyAllocator);
        }
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        !self.buddy.load(Ordering::Acquire).is_null()
    }

    #[inline]
    fn buddy(&self) -> Option<&BuddyAllocator> {
        let ptr = self.buddy.load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Validated by `init` / `init_with_buddy_ptr`.
            Some(unsafe { &*ptr })
        }
    }

    /// Allocate a block matching `layout`, returning `None` on OOM.
    pub fn allocate(&self, layout: Layout) -> Option<NonNull<u8>> {
        if layout.size() == 0 {
            return NonNull::new(layout.align() as *mut u8);
        }
        match size_class_for_layout(layout) {
            Some(class_idx) => NonNull::new(self.alloc_class(class_idx)),
            None => NonNull::new(self.alloc_large(layout)),
        }
    }

    /// Free a block previously allocated with `layout`.
    ///
    /// # Safety
    /// `ptr` must have been allocated from `self` with the same `layout` and not yet freed.
    pub unsafe fn deallocate(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 || ptr.is_null() {
            return;
        }
        match size_class_for_layout(layout) {
            Some(class_idx) => self.free_class(class_idx, ptr),
            None => self.free_large(ptr, layout),
        }
    }

    fn alloc_class(&self, class_idx: usize) -> *mut u8 {
        let cpu_cache = self.per_cpu.get();

        // 1. Lock-free local Per-CPU hot path.
        let mut need_refill = false;
        if let Some(mut guard) = cpu_cache.try_claim() {
            let mag = &mut guard.mags_mut()[class_idx];
            if mag.count > 0 {
                mag.count -= 1;
                let obj = mag.objs[mag.count];
                let a = cpu_cache.fast_allocs.load(Ordering::Relaxed).wrapping_add(1);
                cpu_cache.fast_allocs.store(a, Ordering::Relaxed);
                drop(guard);
                return obj;
            }
            need_refill = true;
        }

        // 2. Magazine empty -> refill a batch from the class depot / Buddy (magazine not held).
        let batch_target = batch_size_for_class(class_idx);
        let mut batch = [ptr::null_mut::<u8>(); SLAB_MAG_CAP];
        let got = self.refill_class_batch(class_idx, &mut batch[..batch_target]);
        if got == 0 {
            return ptr::null_mut();
        }
        if need_refill {
            self.depot_refills.fetch_add(1, Ordering::Relaxed);
        }

        let ret = batch[0];
        let mut leftover = 1usize;
        if got > 1 {
            if let Some(mut guard) = cpu_cache.try_claim() {
                let mag = &mut guard.mags_mut()[class_idx];
                while leftover < got && mag.count < SLAB_MAG_CAP {
                    mag.objs[mag.count] = batch[leftover];
                    mag.count += 1;
                    leftover += 1;
                }
            }
        }
        if leftover < got {
            self.drain_class_batch(class_idx, &batch[leftover..got]);
        }
        ret
    }

    fn free_class(&self, class_idx: usize, obj: *mut u8) {
        let cpu_cache = self.per_cpu.get();

        // 1. Lock-free local Per-CPU hot path.
        if let Some(mut guard) = cpu_cache.try_claim() {
            let mag = &mut guard.mags_mut()[class_idx];
            if mag.count < SLAB_MAG_CAP {
                mag.objs[mag.count] = obj;
                mag.count += 1;
                let f = cpu_cache.fast_frees.load(Ordering::Relaxed).wrapping_add(1);
                cpu_cache.fast_frees.store(f, Ordering::Relaxed);
                drop(guard);
                return;
            }

            // Magazine full -> drain half (`batch`) into stack array, keep `obj`.
            let batch_n = batch_size_for_class(class_idx);
            let mut drain = [ptr::null_mut::<u8>(); SLAB_MAG_CAP];
            let start = mag.count - batch_n;
            drain[..batch_n].copy_from_slice(&mag.objs[start..mag.count]);
            mag.count = start;
            mag.objs[mag.count] = obj;
            mag.count += 1;
            drop(guard);

            self.depot_drains.fetch_add(1, Ordering::Relaxed);
            self.drain_class_batch(class_idx, &drain[..batch_n]);
            return;
        }

        // Contended fallback (multi-threaded host tests sharing `cpu_id`).
        let single = [obj];
        self.drain_class_batch(class_idx, &single);
    }

    fn refill_class_batch(&self, class_idx: usize, out: &mut [*mut u8]) -> usize {
        let Some(buddy) = self.buddy() else {
            return 0;
        };
        let hhdm = buddy.hhdm_offset();

        // Classes 8 (4 KiB) and 9 (8 KiB): direct Buddy order-0 / order-1 blocks.
        if class_idx >= NUM_SUBPAGE_CLASSES {
            let order = SLAB_ORDERS[class_idx];
            let mut got = 0usize;
            while got < out.len() {
                match buddy.alloc_order_raw(order) {
                    Ok(pa) => {
                        out[got] = pa.to_virt(hhdm).as_mut_ptr::<u8>();
                        got += 1;
                    }
                    Err(_) => break,
                }
            }
            return got;
        }

        // Sub-page classes 0..=7: try existing partial slabs first.
        let mut got = {
            let mut depot = self.depots[class_idx].lock();
            // SAFETY: depot lock held.
            unsafe { depot.pop_batch(out) }
        };
        if got > 0 {
            return got;
        }

        // No partial slab available -> allocate a new slab from Buddy WITHOUT holding `depots[c]`
        // so `LockRank::Heap` and `LockRank::FrameAlloc` never nest!
        let order = SLAB_ORDERS[class_idx];
        let Ok(pa) = buddy.alloc_order_raw(order) else {
            return 0;
        };
        let slab_va = pa.to_virt(hhdm).as_mut_ptr::<u8>();
        let hdr = slab_va as *mut SlabHeader;
        let obj_size = SIZE_CLASSES[class_idx];
        let first_off = slab_first_offset(class_idx);
        let cap = slab_capacity(class_idx);

        // SAFETY: `slab_va` points to a freshly exclusively allocated aligned slab block.
        unsafe {
            // Link objects in reverse so pop returns ascending addresses (good cache locality).
            let mut free_head: *mut u8 = ptr::null_mut();
            for i in (0..cap).rev() {
                let obj = slab_va.add(first_off + i * obj_size);
                *(obj as *mut *mut u8) = free_head;
                free_head = obj;
            }

            hdr.write(SlabHeader {
                magic: SLAB_MAGIC,
                next: ptr::null_mut(),
                prev: ptr::null_mut(),
                free_head,
                in_use: 0,
                capacity: cap as u16,
                class_idx: class_idx as u8,
                in_partial: 0,
                _pad: [0; 2],
            });

            // Pop up to `out.len()` objects directly before publishing the slab.
            while got < out.len() && !(*hdr).free_head.is_null() {
                let obj = (*hdr).free_head;
                (*hdr).free_head = *(obj as *const *mut u8);
                (*hdr).in_use += 1;
                out[got] = obj;
                got += 1;
            }
        }
        self.active_slabs.fetch_add(1, Ordering::Relaxed);

        // Publish into partial list only if free objects remain.
        let has_remaining = unsafe { !(*hdr).free_head.is_null() };
        if has_remaining {
            let mut depot = self.depots[class_idx].lock();
            unsafe {
                depot.link_partial(hdr);
            }
        }
        got
    }

    fn drain_class_batch(&self, class_idx: usize, objs: &[*mut u8]) {
        if objs.is_empty() {
            return;
        }
        let Some(buddy) = self.buddy() else {
            return;
        };
        let hhdm = buddy.hhdm_offset();
        let order = SLAB_ORDERS[class_idx];

        // Direct 4 KiB / 8 KiB classes return straight to Buddy.
        if class_idx >= NUM_SUBPAGE_CLASSES {
            for &obj in objs {
                let pa = VirtAddr::from_ptr(obj).to_phys(hhdm);
                buddy.free_order_raw(pa, order);
            }
            return;
        }

        // Sub-page classes: push back into owning slabs under depot lock, then free empty slabs
        // AFTER dropping the depot lock (strict LockRank compliance).
        let mut empty_slabs = [ptr::null_mut::<SlabHeader>(); SLAB_MAG_CAP];
        let empty_n = {
            let mut depot = self.depots[class_idx].lock();
            // SAFETY: depot lock held, all pointers came from `class_idx`.
            unsafe { depot.push_batch(class_idx, objs, &mut empty_slabs) }
        };

        for &hdr in &empty_slabs[..empty_n] {
            // SAFETY: `hdr` has `in_use == 0` and has been unlinked from `partial_head`.
            unsafe {
                (*hdr).magic = 0;
            }
            self.active_slabs.fetch_sub(1, Ordering::Relaxed);
            let pa = VirtAddr::from_ptr(hdr).to_phys(hhdm);
            buddy.free_order_raw(pa, order);
        }
    }

    fn alloc_large(&self, layout: Layout) -> *mut u8 {
        let Some(buddy) = self.buddy() else {
            return ptr::null_mut();
        };
        let alloc_bytes = layout.size().max(layout.align());
        let Some(aligned) = alloc_bytes.checked_add(PAGE_SIZE - 1) else {
            return ptr::null_mut();
        };
        let pages = (aligned & !(PAGE_SIZE - 1)) / PAGE_SIZE;
        match buddy.alloc_contiguous(pages) {
            Ok(pa) => {
                self.large_allocs.fetch_add(1, Ordering::Relaxed);
                pa.to_virt(buddy.hhdm_offset()).as_mut_ptr::<u8>()
            }
            Err(_) => ptr::null_mut(),
        }
    }

    fn free_large(&self, ptr: *mut u8, layout: Layout) {
        let Some(buddy) = self.buddy() else {
            return;
        };
        let alloc_bytes = layout.size().max(layout.align());
        let Some(aligned) = alloc_bytes.checked_add(PAGE_SIZE - 1) else {
            return;
        };
        let pages = (aligned & !(PAGE_SIZE - 1)) / PAGE_SIZE;
        let pa = VirtAddr::from_ptr(ptr).to_phys(buddy.hhdm_offset());
        buddy.free_contiguous(pa, pages);
        self.large_frees.fetch_add(1, Ordering::Relaxed);
    }

    /// Flush every CPU's slab magazines back to the class depots and return empty slabs to Buddy.
    pub fn drain_all_magazines(&self) {
        let mut buf = [ptr::null_mut::<u8>(); SLAB_MAG_CAP];
        for cpu in 0..MAX_CPUS {
            let cache = self.per_cpu.get_cpu(cpu);
            for class_idx in 0..NUM_SIZE_CLASSES {
                let n = if let Some(mut guard) = cache.try_claim() {
                    let mag = &mut guard.mags_mut()[class_idx];
                    let cnt = mag.count;
                    if cnt > 0 {
                        buf[..cnt].copy_from_slice(&mag.objs[..cnt]);
                        mag.count = 0;
                    }
                    cnt
                } else {
                    0
                };
                if n > 0 {
                    self.drain_class_batch(class_idx, &buf[..n]);
                }
            }
        }
    }

    /// Return diagnostic statistics for this slab allocator.
    pub fn stats(&self) -> SlabStats {
        let mut fast_allocs = 0u64;
        let mut fast_frees = 0u64;
        for cpu in 0..MAX_CPUS {
            let c = self.per_cpu.get_cpu(cpu);
            fast_allocs = fast_allocs.wrapping_add(c.fast_allocs.load(Ordering::Relaxed));
            fast_frees = fast_frees.wrapping_add(c.fast_frees.load(Ordering::Relaxed));
        }
        SlabStats {
            fast_allocs,
            fast_frees,
            depot_refills: self.depot_refills.load(Ordering::Relaxed),
            depot_drains: self.depot_drains.load(Ordering::Relaxed),
            large_allocs: self.large_allocs.load(Ordering::Relaxed),
            large_frees: self.large_frees.load(Ordering::Relaxed),
            active_slabs: self.active_slabs.load(Ordering::Relaxed),
        }
    }
}

// --- Bootstrap bump pool + GlobalAlloc-compatible R20Allocator ---

const BOOT_HEAP_SIZE: usize = 256 * 1024;

#[repr(align(4096))]
struct BootHeapBuf(UnsafeCell<[u8; BOOT_HEAP_SIZE]>);

// SAFETY: Concurrent allocations are carved atomically via `BootBumpPool::pos` CAS.
unsafe impl Sync for BootHeapBuf {}

struct BootBumpPool {
    buf: BootHeapBuf,
    pos: AtomicUsize,
}

impl BootBumpPool {
    const fn new() -> Self {
        Self {
            buf: BootHeapBuf(UnsafeCell::new([0u8; BOOT_HEAP_SIZE])),
            pos: AtomicUsize::new(0),
        }
    }

    fn alloc(&self, layout: Layout) -> *mut u8 {
        let align = layout.align().max(1);
        let size = layout.size();
        let base = self.buf.0.get() as usize;
        let mut pos = self.pos.load(Ordering::Relaxed);
        loop {
            let Some(up) = pos.checked_add(align - 1) else {
                return ptr::null_mut();
            };
            let aligned = up & !(align - 1);
            let next = match aligned.checked_add(size) {
                Some(v) if v <= BOOT_HEAP_SIZE => v,
                _ => return ptr::null_mut(),
            };
            match self
                .pos
                .compare_exchange_weak(pos, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return (base + aligned) as *mut u8,
                Err(cur) => pos = cur,
            }
        }
    }

    #[inline]
    fn contains(&self, ptr: *mut u8) -> bool {
        let addr = ptr as usize;
        let base = self.buf.0.get() as usize;
        addr >= base && addr < base + BOOT_HEAP_SIZE
    }
}

/// Global kernel heap allocator (`GlobalAlloc`) combining an early-boot lock-free bump pool
/// with the high-performance Per-CPU magazine [`SlabAllocator`] + [`BuddyAllocator`] backend.
pub struct R20Allocator {
    active: AtomicBool,
    boot: BootBumpPool,
    slab: SlabAllocator,
}

// SAFETY: Both `BootBumpPool` and `SlabAllocator` are thread-safe.
unsafe impl Send for R20Allocator {}
unsafe impl Sync for R20Allocator {}

impl R20Allocator {
    /// Construct a new `R20Allocator` in bootstrap mode (ready for `#[global_allocator]`).
    pub const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            boot: BootBumpPool::new(),
            slab: SlabAllocator::new_uninit(),
        }
    }

    /// Transition from early bootstrap bump allocation to full Per-CPU Slab + Buddy allocation.
    pub fn init(&self, buddy: &'static BuddyAllocator) {
        self.slab.init(buddy);
        self.active.store(true, Ordering::Release);
    }

    /// Transition using a raw `BuddyAllocator` pointer (for isolated tests).
    ///
    /// # Safety
    /// `buddy` must outlive all allocations made through `self`.
    pub unsafe fn init_with_buddy_ptr(&self, buddy: *const BuddyAllocator) {
        self.slab.init_with_buddy_ptr(buddy);
        self.active.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_slab_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn slab(&self) -> &SlabAllocator {
        &self.slab
    }

    pub fn stats(&self) -> SlabStats {
        self.slab.stats()
    }

    pub fn drain_all_magazines(&self) {
        if self.active.load(Ordering::Acquire) {
            self.slab.drain_all_magazines();
        }
    }
}

unsafe impl GlobalAlloc for R20Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return layout.align() as *mut u8;
        }
        if self.active.load(Ordering::Acquire) {
            self.slab
                .allocate(layout)
                .map_or(ptr::null_mut(), NonNull::as_ptr)
        } else {
            self.boot.alloc(layout)
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 || ptr.is_null() || self.boot.contains(ptr) {
            return;
        }
        if self.active.load(Ordering::Acquire) {
            self.slab.deallocate(ptr, layout);
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = self.alloc(layout);
        if !ptr.is_null() && layout.size() > 0 {
            ptr::write_bytes(ptr, 0, layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size == 0 {
            if layout.size() > 0 {
                self.dealloc(ptr, layout);
            }
            return layout.align() as *mut u8;
        }
        let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return ptr::null_mut();
        };
        if layout.size() == 0 {
            // `ptr` is a dangling ZST sentinel (e.g. `layout.align()`): must allocate fresh storage
            // without entering the same-class fast path, reading from `ptr`, or freeing `ptr`!
            return self.alloc(new_layout);
        }

        // Fast path: if both old and new are non-zero and fit in the exact same slab class,
        // keep pointer in-place.
        if self.active.load(Ordering::Acquire) && !ptr.is_null() && !self.boot.contains(ptr) {
            if let (Some(old_c), Some(new_c)) = (
                size_class_for_layout(layout),
                size_class_for_layout(new_layout),
            ) {
                if old_c == new_c {
                    return ptr;
                }
            }
        }

        let new_ptr = self.alloc(new_layout);
        if !new_ptr.is_null() {
            ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
            self.dealloc(ptr, layout);
        }
        new_ptr
    }
}

static GLOBAL_ALLOCATOR: R20Allocator = R20Allocator::new();

/// Access the global `R20Allocator` instance (for kernel `#[global_allocator]` forwarding or stats).
#[inline]
pub fn global_allocator() -> &'static R20Allocator {
    &GLOBAL_ALLOCATOR
}

/// Initialize the global `R20Allocator` against the given `BuddyAllocator`.
pub fn init_global(buddy: &'static BuddyAllocator) {
    GLOBAL_ALLOCATOR.init(buddy);
}
