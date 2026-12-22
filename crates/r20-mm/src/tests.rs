//! Comprehensive host unit tests for `r20-mm`:
//! - Buddy multi-order alloc/coalesce, BootInfo carving, Per-CPU 64-frame magazines,
//!   atomic refcounts, 2 MiB compound splitting, and multi-threaded stress/no-leak
//! - Slab Per-CPU magazines (`16 B .. 8 KiB`), Buddy large fallback, `R20Allocator`
//!   bootstrap->slab transition, `realloc`, and heavy Buddy+Slab stress/no-leak
//! - VMA interval-tree overlap, split, trim, merge, `file_offset` preservation, gap search
//! - AddressSpace 2 MiB THP alloc + split/demote on partial `munmap`/`mprotect`/COW fault,
//!   COW `fork` (4 KiB & 2 MiB), post-fork `mprotect` COW safety, `mremap`, `brk`, `madvise`,
//!   and batched local + remote SMP TLB shootdown coalescing/escalation
//! - Sharded unified `PageCache` zero-copy `FrameRef`s, dirty writeback, truncation, LRU eviction
//! - Linux `memfd_create` + `F_ADD_SEALS`/`F_GET_SEALS` (`SEAL|SHRINK|GROW|WRITE`) + shared `mmap`

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, BootInfo, MemRegionKind, PageFaultInfo, PageTableOps};
use r20_core::mm_iface::{AddressSpaceOps, FrameAllocatorOps, MmapFlags, MmapProt, VmaKind};
use r20_core::sync::SpinLock;
use r20_core::vfs_iface::{FileOps, SeekFrom};

use crate::aspace::*;
use crate::buddy::{
    split_2m_frame_ref, BuddyAllocator, TestBuddyArena, MAX_ORDER, PAGES_PER_2M,
};
use crate::memfd::*;
use crate::page_cache::PageCache;
use crate::slab::{size_class_for_layout, R20Allocator, SlabAllocator, SIZE_CLASSES};
use crate::vma::{madv, HugePageAdvice, Vma, VmaAdvice, VmaTree};

// --- Helper: Software MockPageTable implementing PageTableOps ---

#[derive(Clone, Debug)]
struct MockPte {
    pa: PhysAddr,
    flags: PageFlags,
    is_huge: bool,
}

struct MockPageTable {
    root_pa: PhysAddr,
    entries: BTreeMap<u64, MockPte>,
    page_flushes: AtomicUsize,
    full_flushes: AtomicUsize,
    splits: AtomicUsize,
}

impl MockPageTable {
    fn new(id: u64) -> Self {
        Self {
            root_pa: PhysAddr::new(0x0001_0000 + id * PAGE_SIZE as u64),
            entries: BTreeMap::new(),
            page_flushes: AtomicUsize::new(0),
            full_flushes: AtomicUsize::new(0),
            splits: AtomicUsize::new(0),
        }
    }
}

impl PageTableOps for MockPageTable {
    fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        if !va.is_page_aligned() || !pa.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        // Reject mapping a 4 KiB page directly over an unsplit 2 MiB huge mapping.
        // Overwriting an existing 4 KiB PTE in-place is permitted (matches all 4 arch HALs,
        // enabling single-walk in-place COW PTE replacement).
        let huge_base = va.align_down(HUGE_PAGE_SIZE as u64).as_u64();
        if let Some(e) = self.entries.get(&huge_base) {
            if e.is_huge {
                return Err(Errno::EEXIST);
            }
        }
        self.entries.insert(
            va.as_u64(),
            MockPte {
                pa,
                flags: flags.difference(PageFlags::HUGE),
                is_huge: false,
            },
        );
        Ok(())
    }

    fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        if !va.is_aligned(HUGE_PAGE_SIZE as u64) || !pa.is_aligned(HUGE_PAGE_SIZE as u64) {
            return Err(Errno::EINVAL);
        }
        let start = va.as_u64();
        let end = start + HUGE_PAGE_SIZE as u64;
        if self.entries.range(start..end).next().is_some() {
            return Err(Errno::EEXIST);
        }
        self.entries.insert(
            start,
            MockPte {
                pa,
                flags: flags | PageFlags::HUGE,
                is_huge: true,
            },
        );
        Ok(())
    }

    fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        let Some(pte) = self.entries.remove(&va.as_u64()) else {
            return Err(Errno::ENOENT);
        };
        if pte.is_huge {
            self.entries.insert(va.as_u64(), pte);
            return Err(Errno::EINVAL);
        }
        Ok(pte.pa)
    }

    fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        let Some(pte) = self.entries.remove(&va.as_u64()) else {
            return Err(Errno::ENOENT);
        };
        if !pte.is_huge {
            self.entries.insert(va.as_u64(), pte);
            return Err(Errno::EINVAL);
        }
        Ok(pte.pa)
    }

    fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
        let huge_base = va.align_down(HUGE_PAGE_SIZE as u64).as_u64();
        let Some(pte) = self.entries.remove(&huge_base) else {
            return Err(Errno::ENOENT);
        };
        if !pte.is_huge {
            self.entries.insert(huge_base, pte);
            return Err(Errno::EINVAL);
        }
        let sub_flags = pte.flags.difference(PageFlags::HUGE);
        for i in 0..PAGES_PER_2M {
            let sub_va = huge_base + (i * PAGE_SIZE) as u64;
            let sub_pa = PhysAddr::new(pte.pa.as_u64() + (i * PAGE_SIZE) as u64);
            self.entries.insert(
                sub_va,
                MockPte {
                    pa: sub_pa,
                    flags: sub_flags,
                    is_huge: false,
                },
            );
        }
        self.splits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
        if !va.is_page_aligned() || len == 0 {
            return Err(Errno::EINVAL);
        }
        if len == HUGE_PAGE_SIZE && va.is_aligned(HUGE_PAGE_SIZE as u64) {
            if let Some(pte) = self.entries.get_mut(&va.as_u64()) {
                if pte.is_huge {
                    pte.flags = flags | PageFlags::HUGE;
                    return Ok(());
                }
            }
        }
        let mut cur = va.as_u64();
        let end = cur + len as u64;
        while cur < end {
            if let Some(pte) = self.entries.get_mut(&cur) {
                if pte.is_huge {
                    return Err(Errno::EINVAL);
                }
                pte.flags = flags.difference(PageFlags::HUGE);
            }
            cur += PAGE_SIZE as u64;
        }
        Ok(())
    }

    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
        let huge_base = va.align_down(HUGE_PAGE_SIZE as u64).as_u64();
        if let Some(pte) = self.entries.get(&huge_base) {
            if pte.is_huge {
                let off = va.as_u64() - huge_base;
                return Some((PhysAddr::new(pte.pa.as_u64() + off), pte.flags));
            }
        }
        let page_base = va.page_align_down().as_u64();
        let pte = self.entries.get(&page_base)?;
        let off = va.page_offset() as u64;
        Some((PhysAddr::new(pte.pa.as_u64() + off), pte.flags))
    }

    fn root_pa(&self) -> PhysAddr {
        self.root_pa
    }

    fn activate(&self) {}

    fn flush_tlb_page(&self, _va: VirtAddr) {
        self.page_flushes.fetch_add(1, Ordering::Relaxed);
    }

    fn flush_tlb_all(&self) {
        self.full_flushes.fetch_add(1, Ordering::Relaxed);
    }
}

fn make_test_aspace(
    arena: &TestBuddyArena,
    remote_cb: Option<RemoteTlbFlushFn>,
) -> Arc<AddressSpace> {
    static NEXT_PT_ID: AtomicU64 = AtomicU64::new(1);
    let factory: PageTableFactory = Arc::new(|| {
        let id = NEXT_PT_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(MockPageTable::new(id)))
    });
    let pt = factory().unwrap();
    AddressSpace::with_backends(
        pt,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        factory,
        remote_cb,
        arena.hhdm_offset,
    )
}

unsafe fn phys_read_u64(pa: PhysAddr, hhdm: u64) -> u64 {
    *(pa.to_virt(hhdm).as_ptr::<u64>())
}

unsafe fn phys_write_u64(pa: PhysAddr, hhdm: u64, val: u64) {
    *(pa.to_virt(hhdm).as_mut_ptr::<u64>()) = val;
}

// =========================================================================
// 1. Buddy Allocator Tests
// =========================================================================

#[test]
fn test_buddy_multi_order_alloc_coalesce_and_no_leak() {
    let arena = TestBuddyArena::new(16 * 1024 * 1024); // 16 MiB
    let b = &arena.buddy;
    let init_stats = b.stats();
    assert!(init_stats.total_4k > 3500);
    assert_eq!(init_stats.used_4k, 0);
    assert!(init_stats.free_2m >= 7);

    // Allocate one block of every order 0..=10 and verify exact natural alignment.
    let mut blocks = Vec::new();
    for order in 0..=MAX_ORDER {
        let pa = b.alloc_order_raw(order).expect("alloc order");
        let align = (PAGE_SIZE as u64) << order;
        assert!(
            pa.is_aligned(align),
            "order {} block {:?} not aligned to {:#x}",
            order,
            pa,
            align
        );
        // Write sentinel at first and last byte of the block.
        unsafe {
            let ptr = pa.to_virt(arena.hhdm_offset).as_mut_ptr::<u8>();
            *ptr = 0xA5;
            *ptr.add((PAGE_SIZE << order) - 1) = 0x5A;
        }
        blocks.push((pa, order));
    }

    assert!(b.stats().used_4k >= (1usize << (MAX_ORDER + 1)) - 1);

    // Free in reverse order and drain magazines -> all blocks must coalesce cleanly!
    for (pa, order) in blocks.into_iter().rev() {
        b.free_order_raw(pa, order);
    }
    b.drain_all_magazines();

    let final_stats = b.stats();
    assert_eq!(final_stats.used_4k, 0);
    assert_eq!(final_stats.free_4k, init_stats.free_4k);
    assert_eq!(final_stats.free_2m, init_stats.free_2m);
}

#[test]
fn test_buddy_bootinfo_carves_reserved_regions() {
    // Allocate a 16 MiB aligned host buffer and feed a complex BootInfo with kernel/initrd/dtb.
    let layout = Layout::from_size_align(16 * 1024 * 1024, HUGE_PAGE_SIZE).unwrap();
    let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) };
    assert!(!ptr.is_null());

    let base_pa = 0x8000_0000u64;
    let hhdm = (ptr as u64).wrapping_sub(base_pa);

    let mut bi = BootInfo::empty(ArchKind::Riscv64);
    bi.hhdm_offset = hhdm;
    bi.add_region(PhysAddr::new(base_pa), 16 * 1024 * 1024, MemRegionKind::Usable);
    bi.kernel_pa_start = PhysAddr::new(base_pa + 0x0020_0000);
    bi.kernel_pa_end = PhysAddr::new(base_pa + 0x0040_0000);
    bi.initramfs_pa = PhysAddr::new(base_pa + 0x0060_0000);
    bi.initramfs_len = 0x0010_0000;
    bi.add_region(
        PhysAddr::new(base_pa + 0x0080_0000),
        0x0002_0000,
        MemRegionKind::Reserved,
    );

    let buddy = BuddyAllocator::new_uninit();
    buddy.init_from_boot_info(&bi).expect("init_from_boot_info");

    // Exhaust all order-0 frames and verify none ever overlap any reserved range!
    let mut all = Vec::new();
    while let Ok(pa) = buddy.alloc_order_raw(0) {
        let p = pa.as_u64();
        assert!(p < base_pa + 0x0020_0000 || p >= base_pa + 0x0040_0000, "kernel overlap");
        assert!(p < base_pa + 0x0060_0000 || p >= base_pa + 0x0070_0000, "initrd overlap");
        assert!(p < base_pa + 0x0080_0000 || p >= base_pa + 0x0082_0000, "reserved overlap");
        all.push(pa);
    }
    assert!(all.len() > 2500);

    for pa in all {
        buddy.free_order_raw(pa, 0);
    }
    buddy.drain_all_magazines();
    assert_eq!(buddy.stats().used_4k, 0);

    unsafe {
        alloc::alloc::dealloc(ptr, layout);
    }
}

#[test]
fn test_buddy_percpu_magazine_refill_drain_and_reclaim() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let b = &arena.buddy;
    let init_2m = b.stats().free_2m;

    // Allocate 200 order-0 frames -> must trigger magazine refills (64/batch) and local hits.
    let mut frames = Vec::new();
    for _ in 0..200 {
        frames.push(b.alloc_4k_zeroed().unwrap());
    }
    let ms1 = b.magazine_stats();
    assert!(ms1.refills >= 3, "expected >= 3 64-frame refills, got {:?}", ms1);
    assert!(ms1.alloc_hits >= 190, "expected hot-path magazine hits, got {:?}", ms1);

    // Free all 200 frames -> hits 128 capacity and triggers 64-frame magazine drains!
    frames.clear();
    let ms2 = b.magazine_stats();
    assert!(ms2.drains >= 1, "expected magazine drain on >128 frees, got {:?}", ms2);
    assert!(ms2.free_hits >= 128);

    // Requesting all `init_2m` 2 MiB blocks must automatically reclaim magazines & coalesce!
    let mut huges = Vec::new();
    for _ in 0..init_2m {
        huges.push(b.alloc_2m().expect("2M alloc should reclaim magazines"));
    }
    assert_eq!(huges.len(), init_2m);
    drop(huges);

    b.drain_all_magazines();
    assert_eq!(b.stats().used_4k, 0);
    assert_eq!(b.stats().free_2m, init_2m);
}

#[test]
fn test_buddy_2m_refcount_and_partial_split_coalesce() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let b = &arena.buddy;
    let init_stats = b.stats();

    let f_parent = b.alloc_2m_zeroed().unwrap();
    let base_pa = f_parent.pa();
    assert!(base_pa.is_aligned(HUGE_PAGE_SIZE as u64));
    assert_eq!(b.ref_count(base_pa), 1);
    assert_eq!(b.ref_count(base_pa + (511 * PAGE_SIZE) as u64), 1);
    assert!(b.is_2m_exclusive(base_pa));

    // Clone 2 MiB ref (simulating COW fork).
    let f_child = f_parent.clone();
    assert_eq!(b.ref_count(base_pa), 2);
    assert_eq!(b.ref_count(base_pa + (123 * PAGE_SIZE) as u64), 2);
    assert!(!b.is_2m_exclusive(base_pa));

    // Split ONLY child's 2 MiB FrameRef into 512 x 4 KiB FrameRefs (zero refcount churn!).
    let mut child_subs = split_2m_frame_ref(f_child);
    assert_eq!(child_subs.len(), PAGES_PER_2M);
    assert_eq!(b.ref_count(base_pa + (7 * PAGE_SIZE) as u64), 2);

    // Drop subpage #7 in child -> subpage #7 drops 2 -> 1, others stay 2!
    let sub7_pa = child_subs[7].pa();
    let _ = child_subs.remove(7);
    assert_eq!(b.ref_count(sub7_pa), 1);
    assert_eq!(b.ref_count(base_pa + (8 * PAGE_SIZE) as u64), 2);

    // Now drop parent's UNSPLIT 2 MiB FrameRef -> subpage #7 drops 1 -> 0 (freed!),
    // while the other 511 subpages drop 2 -> 1 (still kept alive by child!).
    drop(f_parent);
    assert_eq!(b.ref_count(sub7_pa), 0);
    assert_eq!(b.ref_count(base_pa + (8 * PAGE_SIZE) as u64), 1);
    assert_eq!(b.stats().used_4k, 511);

    // Drop child's remaining 511 subpages -> ALL 512 pages coalesce back into the original 2M block!
    drop(child_subs);
    b.drain_all_magazines();
    assert_eq!(b.stats().used_4k, 0);
    assert_eq!(b.stats().free_2m, init_stats.free_2m);
}

#[test]
fn test_buddy_contiguous_non_power_of_two() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let b = &arena.buddy;
    let init_free = b.stats().free_4k;

    let sizes = [1usize, 3, 5, 7, 17, 65, 130, 512];
    let mut allocs = Vec::new();
    for &pages in &sizes {
        let pa = b.alloc_contiguous(pages).expect("alloc_contiguous");
        assert!(pa.is_page_aligned());
        allocs.push((pa, pages));
    }
    let expected_used: usize = sizes.iter().sum();
    assert_eq!(b.stats().used_4k, expected_used);

    for (pa, pages) in allocs {
        b.free_contiguous(pa, pages);
    }
    b.drain_all_magazines();
    assert_eq!(b.stats().free_4k, init_free);
    assert_eq!(b.stats().used_4k, 0);
}

// =========================================================================
// 2. Slab Allocator & Buddy+Slab Stress / No-Leak Tests
// =========================================================================

#[test]
fn test_slab_all_size_classes_large_fallback_and_r20_allocator() {
    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let alloc = R20Allocator::new();

    // 1. Test early bootstrap bump mode BEFORE slab init.
    let boot_layout = Layout::from_size_align(64, 64).unwrap();
    let boot_ptr = unsafe { alloc.alloc(boot_layout) };
    assert!(!boot_ptr.is_null());
    assert_eq!(boot_ptr as usize % 64, 0);
    unsafe {
        boot_ptr.write_bytes(0xCC, 64);
    }

    // 2. Activate Slab + Buddy mode.
    unsafe {
        alloc.init_with_buddy_ptr(Arc::as_ptr(&arena.buddy));
    }
    assert!(alloc.is_slab_active());

    // Freeing the earlier bootstrap pointer must be a safe no-op!
    unsafe {
        alloc.dealloc(boot_ptr, boot_layout);
    }

    // 3. Test every size class 16 B .. 8 KiB + large Buddy fallbacks + over-aligned layouts.
    let test_layouts = [
        Layout::from_size_align(1, 1).unwrap(),
        Layout::from_size_align(16, 16).unwrap(),
        Layout::from_size_align(32, 32).unwrap(),
        Layout::from_size_align(64, 64).unwrap(),
        Layout::from_size_align(100, 8).unwrap(),
        Layout::from_size_align(128, 128).unwrap(),
        Layout::from_size_align(256, 256).unwrap(),
        Layout::from_size_align(512, 512).unwrap(),
        Layout::from_size_align(1024, 1024).unwrap(),
        Layout::from_size_align(2048, 2048).unwrap(),
        Layout::from_size_align(4096, 4096).unwrap(),
        Layout::from_size_align(8192, 8192).unwrap(),
        Layout::from_size_align(12 * 1024, 4096).unwrap(),
        Layout::from_size_align(32 * 1024, 32 * 1024).unwrap(),
        Layout::from_size_align(64 * 1024, 64 * 1024).unwrap(),
    ];

    let mut live = Vec::new();
    for (idx, &layout) in test_layouts.iter().enumerate() {
        let p = unsafe { alloc.alloc_zeroed(layout) };
        assert!(!p.is_null(), "alloc failed for {:?}", layout);
        assert_eq!(p as usize % layout.align(), 0, "misaligned for {:?}", layout);
        // Verify zeroed then stamp unique byte pattern.
        let slice = unsafe { core::slice::from_raw_parts_mut(p, layout.size()) };
        assert!(slice.iter().all(|&b| b == 0), "alloc_zeroed not zeroed");
        let tag = (idx as u8).wrapping_add(1);
        slice.fill(tag);
        live.push((p, layout, tag));
    }

    // Verify no allocations overlapped or corrupted one another.
    for &(p, layout, tag) in &live {
        let slice = unsafe { core::slice::from_raw_parts(p, layout.size()) };
        assert!(slice.iter().all(|&b| b == tag), "slab corruption detected!");
    }

    // Test realloc: same-class in-place (20 B -> 30 B, both class 1 = 32 B) and cross-class.
    let l1 = Layout::from_size_align(20, 8).unwrap();
    let p1 = unsafe { alloc.alloc(l1) };
    unsafe {
        core::ptr::copy_nonoverlapping(b"hello-r20-slab-test!".as_ptr(), p1, 20);
    }
    let p2 = unsafe { alloc.realloc(p1, l1, 30) };
    assert_eq!(p1, p2, "same-class realloc should remain in-place");
    let p3 = unsafe { alloc.realloc(p2, Layout::from_size_align(30, 8).unwrap(), 16 * 1024) };
    assert!(!p3.is_null());
    assert_eq!(
        unsafe { core::slice::from_raw_parts(p3, 20) },
        b"hello-r20-slab-test!"
    );
    unsafe {
        alloc.dealloc(p3, Layout::from_size_align(16 * 1024, 8).unwrap());
    }

    // Verify zero-sized allocation safety.
    let zst = Layout::from_size_align(0, 64).unwrap();
    let zp = unsafe { alloc.alloc(zst) };
    assert!(!zp.is_null());
    assert_eq!(zp as usize % 64, 0);
    unsafe {
        alloc.dealloc(zp, zst);
    }

    // Free everything and verify EXACT zero leaks!
    for (p, layout, _) in live {
        unsafe {
            alloc.dealloc(p, layout);
        }
    }
    alloc.drain_all_magazines();
    arena.buddy.drain_all_magazines();

    assert_eq!(alloc.stats().active_slabs, 0);
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_buddy_and_slab_multithreaded_stress_no_leak() {
    let arena = Arc::new(TestBuddyArena::new(32 * 1024 * 1024));
    let slab = Arc::new(SlabAllocator::new_uninit());
    unsafe {
        slab.init_with_buddy_ptr(Arc::as_ptr(&arena.buddy));
    }

    // Verify size class boundaries.
    for (i, &sz) in SIZE_CLASSES.iter().enumerate() {
        assert_eq!(
            size_class_for_layout(Layout::from_size_align(sz, 1).unwrap()),
            Some(i)
        );
    }
    assert_eq!(
        size_class_for_layout(Layout::from_size_align(8193, 1).unwrap()),
        None
    );

    let mut handles = Vec::new();
    for tid in 0..4usize {
        let arena_c = Arc::clone(&arena);
        let slab_c = Arc::clone(&slab);
        handles.push(std::thread::spawn(move || {
            let mut held_objs: Vec<(*mut u8, Layout, u8)> = Vec::new();
            let mut held_frames = Vec::new();
            let mut seed = (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);

            for step in 0..800usize {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let sz_idx = (seed >> 32) as usize % (SIZE_CLASSES.len() + 2);
                let size = if sz_idx < SIZE_CLASSES.len() {
                    SIZE_CLASSES[sz_idx]
                } else {
                    12 * 1024 + ((sz_idx - SIZE_CLASSES.len()) * PAGE_SIZE)
                };
                let layout = Layout::from_size_align(size, size.min(4096)).unwrap();
                if let Some(nn) = slab_c.allocate(layout) {
                    let tag = ((tid * 31 + step) & 0xff) as u8;
                    unsafe {
                        nn.as_ptr().write_bytes(tag, size.min(64));
                    }
                    held_objs.push((nn.as_ptr(), layout, tag));
                }

                if step % 11 == 0 {
                    if let Ok(f) = arena_c.buddy.alloc_4k() {
                        held_frames.push(f);
                    }
                }

                // Periodically free half to exercise slab reuse, magazine drains, and coalescing.
                if held_objs.len() >= 48 {
                    for _ in 0..24 {
                        let (ptr, layout, tag) = held_objs.swap_remove(0);
                        let check_len = layout.size().min(64);
                        let slice = unsafe { core::slice::from_raw_parts(ptr, check_len) };
                        assert!(slice.iter().all(|&b| b == tag), "multithreaded slab corruption");
                        unsafe {
                            slab_c.deallocate(ptr, layout);
                        }
                    }
                }
                if held_frames.len() >= 16 {
                    held_frames.drain(..8);
                }
            }

            for (ptr, layout, tag) in held_objs {
                let slice = unsafe { core::slice::from_raw_parts(ptr, layout.size().min(64)) };
                assert!(slice.iter().all(|&b| b == tag));
                unsafe {
                    slab_c.deallocate(ptr, layout);
                }
            }
            drop(held_frames);
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    slab.drain_all_magazines();
    arena.buddy.drain_all_magazines();

    let slab_stats = slab.stats();
    assert!(slab_stats.fast_allocs > 0 || slab_stats.depot_refills > 0);
    assert_eq!(slab_stats.active_slabs, 0, "leaked slabs: {:?}", slab_stats);
    assert_eq!(arena.buddy.stats().used_4k, 0, "leaked physical frames!");
}

// =========================================================================
// 3. VMA Interval-Tree Overlap / Split / Trim / Merge Tests
// =========================================================================

#[test]
fn test_vma_overlap_split_trim_merge_and_file_offsets() {
    let arena = TestBuddyArena::new(4 * 1024 * 1024);
    let mfd = MemfdFile::with_backend(
        "vma-test",
        MFD_ALLOW_SEALING,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    let file_arc: Arc<dyn FileOps> = mfd;

    let mut tree = VmaTree::new();

    // Insert a 10-page file-backed VMA at [0x10000, 0x1A000) with file_offset 0x2000.
    let base_vma = Vma {
        start: VirtAddr::new(0x10000),
        end: VirtAddr::new(0x1A000),
        prot: MmapProt::READ | MmapProt::WRITE,
        flags: MmapFlags::PRIVATE,
        kind: VmaKind::FileBacked,
        file: Some(Arc::clone(&file_arc)),
        file_offset: 0x2000,
        advice: VmaAdvice::default(),
    };
    tree.insert(base_vma).unwrap();
    assert!(tree.verify_invariants());
    assert!(tree.has_overlap(VirtAddr::new(0x15000), VirtAddr::new(0x20000)));
    assert!(!tree.has_overlap(VirtAddr::new(0x1A000), VirtAddr::new(0x20000)));
    assert!(tree.covers_range(VirtAddr::new(0x10000), VirtAddr::new(0x1A000)));

    // Overlap insertion must fail with EEXIST.
    let overlap_vma = Vma {
        start: VirtAddr::new(0x19000),
        end: VirtAddr::new(0x1B000),
        prot: MmapProt::READ,
        flags: MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
        kind: VmaKind::Anonymous,
        file: None,
        file_offset: 0,
        advice: VmaAdvice::default(),
    };
    assert_eq!(tree.insert(overlap_vma), Err(Errno::EEXIST));

    // Punch a 2-page hole in the middle [0x13000, 0x15000) -> splits into 2 VMAs with exact file_offset!
    let removed = tree.remove_range(VirtAddr::new(0x13000), VirtAddr::new(0x15000));
    assert_eq!(removed.len(), 1);
    assert_eq!(removed[0].start, VirtAddr::new(0x13000));
    assert_eq!(removed[0].end, VirtAddr::new(0x15000));
    assert_eq!(removed[0].file_offset, 0x5000);
    assert_eq!(tree.len(), 2);
    assert!(tree.verify_invariants());

    let right = tree.find(VirtAddr::new(0x15000)).unwrap();
    assert_eq!(right.start, VirtAddr::new(0x15000));
    assert_eq!(right.end, VirtAddr::new(0x1A000));
    assert_eq!(right.file_offset, 0x7000);

    // protect_range across the gap must fail atomically with ENOMEM without altering the tree!
    assert_eq!(
        tree.protect_range(VirtAddr::new(0x12000), VirtAddr::new(0x16000), MmapProt::READ)
            .unwrap_err(),
        Errno::ENOMEM
    );
    assert_eq!(tree.len(), 2);

    // Re-insert the hole with identical file_offset -> MUST automatically coalesce all 3 back into 1 VMA!
    tree.insert(removed[0].clone()).unwrap();
    assert_eq!(tree.len(), 1);
    let merged = tree.find(VirtAddr::new(0x10000)).unwrap();
    assert_eq!(merged.start, VirtAddr::new(0x10000));
    assert_eq!(merged.end, VirtAddr::new(0x1A000));
    assert_eq!(merged.file_offset, 0x2000);

    // Protect middle [0x12000, 0x16000) to READ -> splits into 3 VMAs (RW, R, RW).
    tree.protect_range(VirtAddr::new(0x12000), VirtAddr::new(0x16000), MmapProt::READ)
        .unwrap();
    assert_eq!(tree.len(), 3);
    assert!(tree.verify_invariants());

    // Restore middle back to RW -> MUST coalesce all 3 back into 1 single VMA!
    tree.protect_range(
        VirtAddr::new(0x12000),
        VirtAddr::new(0x16000),
        MmapProt::READ | MmapProt::WRITE,
    )
    .unwrap();
    assert_eq!(tree.len(), 1);

    // Trim left head [0x10000, 0x11000) and right tail [0x19000, 0x1A000).
    tree.remove_range(VirtAddr::new(0x10000), VirtAddr::new(0x11000));
    tree.remove_range(VirtAddr::new(0x19000), VirtAddr::new(0x1A000));
    assert_eq!(tree.len(), 1);
    let trimmed = tree.find(VirtAddr::new(0x11000)).unwrap();
    assert_eq!(trimmed.start, VirtAddr::new(0x11000));
    assert_eq!(trimmed.end, VirtAddr::new(0x19000));
    assert_eq!(trimmed.file_offset, 0x3000);
    assert!(tree.verify_invariants());
}

// =========================================================================
// 4. AddressSpace: 2 MiB THP Alloc + Split/Demote + COW Fork + mremap/brk/madvise + TLB Batch
// =========================================================================

#[test]
fn test_thp_2m_alloc_and_split_on_partial_munmap_and_mprotect() {
    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let aspace = make_test_aspace(&arena, None);

    // mmap 2 MiB anonymous private -> automatically receives a 2 MiB-aligned VA!
    let base = aspace
        .mmap(
            VirtAddr::ZERO,
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
            None,
            0,
        )
        .unwrap();
    assert!(base.is_aligned(HUGE_PAGE_SIZE as u64));

    // Demand fault inside the 2 MiB VMA -> allocates a 2 MiB THP!
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: base + 0x3456,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();

    assert_eq!(aspace.mapped_huge_count(), 1);
    assert_eq!(aspace.thp_stats().thp_allocs, 1);
    let (pa0, flags0) = aspace.translate(base).unwrap();
    assert!(flags0.contains(PageFlags::HUGE));
    assert!(flags0.contains(PageFlags::WRITE));

    // Stamp unique per-subpage values across the 2 MiB THP.
    for i in 0..PAGES_PER_2M {
        let va = base + (i * PAGE_SIZE) as u64;
        let (pa, _) = aspace.translate(va).unwrap();
        assert_eq!(pa, pa0 + (i * PAGE_SIZE) as u64);
        unsafe {
            phys_write_u64(pa, arena.hhdm_offset, 0xDEAD_0000 + i as u64);
        }
    }

    // 1. Partial mprotect on pages [10..12) -> MUST automatically split/demote 2 MiB THP!
    aspace
        .mprotect(
            base + (10 * PAGE_SIZE) as u64,
            2 * PAGE_SIZE,
            MmapProt::READ,
        )
        .unwrap();
    assert_eq!(aspace.thp_stats().thp_splits, 1);
    assert_eq!(aspace.mapped_huge_count(), 0);
    assert_eq!(aspace.mapped_entry_count(), PAGES_PER_2M);

    let (pa10, f10) = aspace.translate(base + (10 * PAGE_SIZE) as u64).unwrap();
    assert!(!f10.contains(PageFlags::HUGE));
    assert!(!f10.contains(PageFlags::WRITE));
    assert!(f10.contains(PageFlags::READ));
    assert_eq!(unsafe { phys_read_u64(pa10, arena.hhdm_offset) }, 0xDEAD_000A);

    // Write fault on page 10 must now be rejected with EACCES.
    assert_eq!(
        aspace.handle_page_fault(PageFaultInfo {
            fault_addr: base + (10 * PAGE_SIZE) as u64,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: true,
        }),
        Err(Errno::EACCES)
    );

    // Neighbor page 9 must still be writable with intact data.
    let (pa9, f9) = aspace.translate(base + (9 * PAGE_SIZE) as u64).unwrap();
    assert!(f9.contains(PageFlags::WRITE));
    assert_eq!(unsafe { phys_read_u64(pa9, arena.hhdm_offset) }, 0xDEAD_0009);

    // 2. Allocate a second 2 MiB THP and test automatic split/demote on partial munmap!
    let base2 = aspace
        .mmap(
            VirtAddr::ZERO,
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
            None,
            0,
        )
        .unwrap();
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: base2,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 1);
    let (h2_pa, _) = aspace.translate(base2).unwrap();
    unsafe {
        phys_write_u64(h2_pa + (4 * PAGE_SIZE) as u64, arena.hhdm_offset, 0xCAFE_0004);
        phys_write_u64(h2_pa + (6 * PAGE_SIZE) as u64, arena.hhdm_offset, 0xCAFE_0006);
    }

    // Punch a 1-page hole at page #5 of the 2 MiB THP!
    aspace
        .munmap(base2 + (5 * PAGE_SIZE) as u64, PAGE_SIZE)
        .unwrap();
    assert_eq!(aspace.thp_stats().thp_splits, 2);
    assert_eq!(aspace.mapped_huge_count(), 0);
    assert!(aspace.translate(base2 + (5 * PAGE_SIZE) as u64).is_none());
    assert_eq!(arena.buddy.ref_count(h2_pa + (5 * PAGE_SIZE) as u64), 0);

    // Adjacent pages #4 and #6 remain mapped and preserve their data!
    let (p4, _) = aspace.translate(base2 + (4 * PAGE_SIZE) as u64).unwrap();
    let (p6, _) = aspace.translate(base2 + (6 * PAGE_SIZE) as u64).unwrap();
    assert_eq!(unsafe { phys_read_u64(p4, arena.hhdm_offset) }, 0xCAFE_0004);
    assert_eq!(unsafe { phys_read_u64(p6, arena.hhdm_offset) }, 0xCAFE_0006);

    drop(aspace);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_thp_2m_cow_fork_split_and_exclusive_promote() {
    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let parent = make_test_aspace(&arena, None);

    let base = parent
        .mmap(
            VirtAddr::ZERO,
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
            None,
            0,
        )
        .unwrap();

    parent
        .handle_page_fault(PageFaultInfo {
            fault_addr: base,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(parent.mapped_huge_count(), 1);
    let (orig_pa, _) = parent.translate(base).unwrap();

    // Write unique values into subpages 0 and 42.
    unsafe {
        phys_write_u64(orig_pa, arena.hhdm_offset, 0x1111_2222);
        phys_write_u64(orig_pa + (42 * PAGE_SIZE) as u64, arena.hhdm_offset, 0x4242_4242);
    }

    // Fork parent -> child: BOTH share the single 2 MiB THP as COW!
    let child_dyn = parent.clone_cow().unwrap();
    let (p_pa, p_flags) = parent.translate(base).unwrap();
    let (c_pa, c_flags) = child_dyn.translate(base).unwrap();
    assert_eq!(p_pa, orig_pa);
    assert_eq!(c_pa, orig_pa);
    assert!(p_flags.contains(PageFlags::HUGE | PageFlags::COW));
    assert!(!p_flags.contains(PageFlags::WRITE));
    assert!(c_flags.contains(PageFlags::HUGE | PageFlags::COW));
    assert!(!c_flags.contains(PageFlags::WRITE));
    assert_eq!(arena.buddy.ref_count(orig_pa + (42 * PAGE_SIZE) as u64), 2);

    // Child writes to subpage #42 -> child automatically splits 2 MiB THP and COW-copies ONLY page #42!
    let va42 = base + (42 * PAGE_SIZE) as u64;
    child_dyn
        .handle_page_fault(PageFaultInfo {
            fault_addr: va42,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: true,
        })
        .unwrap();

    let (c_pa42, c_f42) = child_dyn.translate(va42).unwrap();
    assert_ne!(c_pa42, orig_pa + (42 * PAGE_SIZE) as u64);
    assert!(c_f42.contains(PageFlags::WRITE));
    assert!(!c_f42.contains(PageFlags::COW));
    assert!(!c_f42.contains(PageFlags::HUGE));
    // Copied bytes match original before child mutates!
    assert_eq!(unsafe { phys_read_u64(c_pa42, arena.hhdm_offset) }, 0x4242_4242);
    unsafe {
        phys_write_u64(c_pa42, arena.hhdm_offset, 0x9999_9999);
    }

    // Parent STILL holds its unsplit 2 MiB THP with original unmodified data!
    assert_eq!(parent.mapped_huge_count(), 1);
    let (p_pa42, p_f42) = parent.translate(va42).unwrap();
    assert_eq!(p_pa42, orig_pa + (42 * PAGE_SIZE) as u64);
    assert!(p_f42.contains(PageFlags::HUGE));
    assert_eq!(unsafe { phys_read_u64(p_pa42, arena.hhdm_offset) }, 0x4242_4242);
    // Old subpage #42 now has refcount == 1 (only parent!), while subpage #0 still has refcount == 2!
    assert_eq!(arena.buddy.ref_count(orig_pa + (42 * PAGE_SIZE) as u64), 1);
    assert_eq!(arena.buddy.ref_count(orig_pa), 2);

    // Parent writes to subpage #42 -> splits parent's 2 MiB, sees rc == 1 on page #42 -> promotes IN-PLACE (zero copy)!
    parent
        .handle_page_fault(PageFaultInfo {
            fault_addr: va42,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: true,
        })
        .unwrap();
    let (p_pa42_after, p_f42_after) = parent.translate(va42).unwrap();
    assert_eq!(p_pa42_after, orig_pa + (42 * PAGE_SIZE) as u64, "rc==1 should promote in place");
    assert!(p_f42_after.contains(PageFlags::WRITE));
    assert_eq!(parent.thp_stats().cow_promotes_4k, 1);

    drop(child_dyn);
    drop(parent);

    // Also verify exclusive 2 MiB COW promote WITHOUT split when child exits first!
    let p2 = make_test_aspace(&arena, None);
    let b2 = p2
        .mmap(
            VirtAddr::ZERO,
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
            None,
            0,
        )
        .unwrap();
    p2.handle_page_fault(PageFaultInfo {
        fault_addr: b2,
        is_write: true,
        is_exec: false,
        is_user: true,
        is_present: false,
    })
    .unwrap();
    let c2 = p2.clone_cow().unwrap();
    drop(c2); // Child exits -> parent is once again exclusive owner of all 512 subpages!
    p2.handle_page_fault(PageFaultInfo {
        fault_addr: b2 + 0x1000,
        is_write: true,
        is_exec: false,
        is_user: true,
        is_present: true,
    })
    .unwrap();
    assert_eq!(p2.mapped_huge_count(), 1, "exclusive 2M COW should promote in place without split");
    assert_eq!(p2.thp_stats().thp_cow_promotes, 1);
    assert_eq!(p2.thp_stats().thp_splits, 0);

    drop(p2);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_cow_mprotect_ro_to_rw_cannot_bypass_cow() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let parent = make_test_aspace(&arena, None);

    let va = parent
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
            None,
            0,
        )
        .unwrap();
    parent
        .handle_page_fault(PageFaultInfo {
            fault_addr: va,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (orig_pa, _) = parent.translate(va).unwrap();
    unsafe {
        phys_write_u64(orig_pa, arena.hhdm_offset, 0xAABB_CCDD);
    }

    let child = parent.clone_cow().unwrap();
    // Child downgrades to PROT_READ and upgrades back to PROT_READ | PROT_WRITE.
    child.mprotect(va, PAGE_SIZE, MmapProt::READ).unwrap();
    child
        .mprotect(va, PAGE_SIZE, MmapProt::READ | MmapProt::WRITE)
        .unwrap();

    // PTE must STILL withhold WRITE and keep COW set!
    let (_, c_flags) = child.translate(va).unwrap();
    assert!(c_flags.contains(PageFlags::COW));
    assert!(!c_flags.contains(PageFlags::WRITE));

    // Write fault in child must COW-copy rather than corrupting parent!
    child
        .handle_page_fault(PageFaultInfo {
            fault_addr: va,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: true,
        })
        .unwrap();
    let (child_pa, _) = child.translate(va).unwrap();
    assert_ne!(child_pa, orig_pa);
    unsafe {
        phys_write_u64(child_pa, arena.hhdm_offset, 0x5555_6666);
    }
    assert_eq!(unsafe { phys_read_u64(orig_pa, arena.hhdm_offset) }, 0xAABB_CCDD);

    drop(child);
    drop(parent);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

/// Serializes host tests that mutate the global `CPU_TLB_STATE` array across parallel test threads.
static CPU_TLB_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_aspace_brk_mremap_madvise_and_batched_tlb_shootdown() {
    let _tlb_guard = CPU_TLB_TEST_LOCK.lock().unwrap();
    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let shootdowns: Arc<SpinLock<Vec<(u64, VirtAddr, usize)>>> = Arc::new(SpinLock::new(Vec::new()));
    let sd_clone = Arc::clone(&shootdowns);
    let remote_cb: RemoteTlbFlushFn = Arc::new(move |mask, va, len| {
        sd_clone.lock().push((mask, va, len));
    });

    let aspace = make_test_aspace(&arena, Some(remote_cb));
    // Simulate address space active on CPUs 0, 1, 2 (current_cpu_id() == 0 on host).
    aspace.mark_active_on_cpu(0);
    aspace.mark_active_on_cpu(1);
    aspace.mark_active_on_cpu(2);

    // 1. brk grow -> fault -> shrink -> verify frames freed & remote shootdown coalesced!
    let brk0 = aspace.brk(VirtAddr::ZERO).unwrap();
    assert_eq!(brk0, DEFAULT_BRK_BASE);
    let brk1 = aspace.brk(brk0 + (8 * PAGE_SIZE) as u64).unwrap();
    assert_eq!(brk1, brk0 + (8 * PAGE_SIZE) as u64);
    for i in 0..8 {
        aspace
            .handle_page_fault(PageFaultInfo {
                fault_addr: brk0 + (i * PAGE_SIZE) as u64,
                is_write: true,
                is_exec: false,
                is_user: true,
                is_present: false,
            })
            .unwrap();
    }
    shootdowns.lock().clear();
    let brk2 = aspace.brk(brk0).unwrap();
    assert_eq!(brk2, brk0);

    // All 8 contiguous pages MUST coalesce into a SINGLE remote TLB shootdown call to CPUs 1|2 (0b110)!
    {
        let log = shootdowns.lock();
        assert_eq!(log.len(), 1, "expected 1 coalesced remote shootdown, got {:?}", *log);
        assert_eq!(log[0], (0b110, brk0, 8 * PAGE_SIZE));
    }

    // 2. Test full-flush escalation when unmapping > 64 pages.
    let big_va = aspace
        .mmap(
            VirtAddr::ZERO,
            80 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::POPULATE,
            None,
            0,
        )
        .unwrap();
    shootdowns.lock().clear();
    aspace.munmap(big_va, 80 * PAGE_SIZE).unwrap();
    {
        let log = shootdowns.lock();
        assert_eq!(log.len(), 1, "expected 1 full shootdown, got {:?}", *log);
        assert_eq!(log[0], (0b110, VirtAddr::ZERO, usize::MAX));
    }
    assert!(aspace.tlb_stats().local_full_flushes >= 1);

    // 3. Test madvise(MADV_NOHUGEPAGE), MADV_DONTNEED, and MADV_DONTFORK.
    let va_nohp = aspace
        .mmap(
            VirtAddr::ZERO,
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
            None,
            0,
        )
        .unwrap();
    aspace
        .madvise(va_nohp, HUGE_PAGE_SIZE, madv::MADV_NOHUGEPAGE)
        .unwrap();
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_nohp,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (pa_4k, f_4k) = aspace.translate(va_nohp).unwrap();
    assert!(!f_4k.contains(PageFlags::HUGE), "MADV_NOHUGEPAGE must disable THP");
    unsafe {
        phys_write_u64(pa_4k, arena.hhdm_offset, 0xBEEF_CAFE);
    }

    // MADV_DONTNEED discards the resident page -> next fault yields a fresh zeroed page!
    aspace.madvise(va_nohp, PAGE_SIZE, madv::MADV_DONTNEED).unwrap();
    assert!(aspace.translate(va_nohp).is_none());
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_nohp,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (pa_zero, _) = aspace.translate(va_nohp).unwrap();
    assert_eq!(unsafe { phys_read_u64(pa_zero, arena.hhdm_offset) }, 0);

    // MADV_DONTFORK omits VMA in child.
    aspace
        .madvise(va_nohp, HUGE_PAGE_SIZE, madv::MADV_DONTFORK)
        .unwrap();
    let child = aspace.clone_cow().unwrap();
    assert!(child.translate(va_nohp).is_none());
    drop(child);

    // 4. Test mremap: in-place grow, shrink, and MREMAP_FIXED relocation of a 2 MiB THP to
    // an unaligned address (forcing automatic THP split!).
    let m1 = aspace
        .mmap(
            VirtAddr::new(0x0040_0000),
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: m1,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 1);
    let (m1_pa, _) = aspace.translate(m1).unwrap();
    unsafe {
        phys_write_u64(m1_pa + 0x2000, arena.hhdm_offset, 0x7777_8888);
    }

    // Relocate 2 MiB THP to 4 KiB-aligned (non-2MiB-aligned) fixed address 0x0080_1000!
    let dst = aspace
        .mremap(
            m1,
            HUGE_PAGE_SIZE,
            HUGE_PAGE_SIZE + PAGE_SIZE,
            MREMAP_MAYMOVE | MREMAP_FIXED,
            VirtAddr::new(0x0080_1000),
        )
        .unwrap();
    assert_eq!(dst, VirtAddr::new(0x0080_1000));
    assert!(aspace.translate(m1).is_none());
    let (moved_pa, moved_flags) = aspace.translate(dst + 0x2000).unwrap();
    assert!(!moved_flags.contains(PageFlags::HUGE));
    assert_eq!(unsafe { phys_read_u64(moved_pa, arena.hhdm_offset) }, 0x7777_8888);

    // Verify HugePageAdvice check via VMA snapshot.
    let snap = aspace.vma_snapshot();
    assert!(snap.iter().any(|v| v.advice.hugepage == HugePageAdvice::NoHugePage));

    drop(aspace);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

// =========================================================================
// 5. Sharded Unified PageCache Tests
// =========================================================================

#[test]
fn test_page_cache_zero_copy_dirty_writeback_and_lru_eviction() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let cache = PageCache::with_backend(
        4, // small cap of 4 pages to exercise automatic clean eviction
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    );

    let load_calls = AtomicUsize::new(0);
    let f0 = cache
        .get_or_load(10, 0, |buf| {
            load_calls.fetch_add(1, Ordering::Relaxed);
            buf[..12].copy_from_slice(b"hello-cache!");
            Ok(12)
        })
        .unwrap();
    assert_eq!(load_calls.load(Ordering::Relaxed), 1);

    // Second lookup MUST hit cache with zero loader calls and return the EXACT same physical frame!
    let f0_hit = cache
        .get_or_load(10, 0, |_| {
            load_calls.fetch_add(1, Ordering::Relaxed);
            Ok(0)
        })
        .unwrap();
    assert_eq!(load_calls.load(Ordering::Relaxed), 1);
    assert_eq!(f0.pa(), f0_hit.pa());
    // Refcount == 3 (1 in cache + f0 + f0_hit).
    assert_eq!(arena.buddy.ref_count(f0.pa()), 3);

    // Write across a page boundary via `write_at` and flush via `writeback_inode`.
    let mut payload = vec![0u8; 6000];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    cache
        .write_at(20, 100, &payload, |_pg, _buf| Ok(0))
        .unwrap();
    assert!(cache.is_dirty(20, 0));
    assert!(cache.is_dirty(20, 1));
    assert_eq!(cache.stats().dirty_pages, 2);

    let mut readback = vec![0u8; 6000];
    cache
        .read_at(20, 100, &mut readback, |_pg, _buf| Ok(0))
        .unwrap();
    assert_eq!(readback, payload);

    let mut flushed_pages = Vec::new();
    let flushed = cache
        .writeback_inode(20, |pg, data| {
            flushed_pages.push((pg, data[0]));
            Ok(PAGE_SIZE)
        })
        .unwrap();
    assert_eq!(flushed, 2);
    assert_eq!(flushed_pages.len(), 2);
    assert_eq!(flushed_pages[0].0, 0);
    assert_eq!(flushed_pages[1].0, 1);
    assert_eq!(cache.stats().dirty_pages, 0);

    // Pin f0 (refcount > 1) and insert more clean unpinned pages -> eviction must NEVER evict f0!
    for pg in 0..8u64 {
        let _ = cache.get_or_load(99, pg, |buf| {
            buf[0] = pg as u8;
            Ok(1)
        });
    }
    assert!(cache.get(10, 0).is_some(), "pinned page (refcount > 1) must never be evicted");
    assert!(cache.stats().evictions > 0);

    // Drop external refs and invalidate all inodes -> zero leaked frames!
    drop(f0);
    drop(f0_hit);
    cache.invalidate_inode(10);
    cache.invalidate_inode(20);
    cache.invalidate_inode(99);
    assert_eq!(cache.stats().cached_pages, 0);

    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

// =========================================================================
// 6. Memfd + Linux Seals + Shared Zero-Copy mmap Tests
// =========================================================================

#[test]
fn test_memfd_seals_rw_truncate_and_shared_mmap_coherence() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);

    // 1. Without MFD_ALLOW_SEALING, F_SEAL_SEAL is implicitly set and sealing fails with EPERM.
    let unsealable = MemfdFile::with_backend(
        "no-seal",
        MFD_CLOEXEC,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    assert_eq!(unsealable.get_seals(), F_SEAL_SEAL);
    assert_eq!(unsealable.add_seals(F_SEAL_WRITE), Err(Errno::EPERM));
    assert_eq!(unsealable.ioctl(F_GET_SEALS, 0), Ok(F_SEAL_SEAL as usize));
    assert_eq!(unsealable.ioctl(F_ADD_SEALS, F_SEAL_GROW as usize), Err(Errno::EPERM));

    // 2. With MFD_ALLOW_SEALING: test rw, sparse holes, truncate, and every seal flag!
    let mfd = MemfdFile::with_backend(
        "wayland-shm",
        MFD_CLOEXEC | MFD_ALLOW_SEALING,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    assert_eq!(mfd.get_seals(), 0);

    // Write across 2 pages and verify read/seek/stat.
    assert_eq!(mfd.pwrite(0, b"R20-MEMFD").unwrap(), 9);
    mfd.truncate(2 * PAGE_SIZE as u64).unwrap();
    assert_eq!(mfd.stat().unwrap().st_size, (2 * PAGE_SIZE) as i64);

    // Sparse second page reads as zeros.
    let mut zbuf = [0xFFu8; 16];
    assert_eq!(mfd.pread(PAGE_SIZE as u64, &mut zbuf).unwrap(), 16);
    assert_eq!(zbuf, [0u8; 16]);

    // Seek + read from start.
    assert_eq!(mfd.seek(SeekFrom::Start(0)).unwrap(), 0);
    let mut head = [0u8; 9];
    assert_eq!(mfd.read(&mut head).unwrap(), 9);
    assert_eq!(&head, b"R20-MEMFD");

    // 3. Map the memfd `MAP_SHARED | PROT_READ | PROT_WRITE` into two processes (A & B)!
    let proc_a = make_test_aspace(&arena, None);
    let proc_b = make_test_aspace(&arena, None);
    let file_arc: Arc<dyn FileOps> = Arc::clone(&mfd) as Arc<dyn FileOps>;

    let va_a = proc_a
        .mmap(
            VirtAddr::ZERO,
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::SHARED,
            Some(Arc::clone(&file_arc)),
            0,
        )
        .unwrap();
    let va_b = proc_b
        .mmap(
            VirtAddr::ZERO,
            2 * PAGE_SIZE,
            MmapProt::READ,
            MmapFlags::SHARED,
            Some(Arc::clone(&file_arc)),
            0,
        )
        .unwrap();

    // Fault page 0 in both A and B -> ZERO-COPY exact same physical frame!
    proc_a
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_a,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    proc_b
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_b,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (pa_a, _) = proc_a.translate(va_a).unwrap();
    let (pa_b, _) = proc_b.translate(va_b).unwrap();
    assert_eq!(pa_a, pa_b, "shared memfd mmap must be zero-copy");

    // Write via process A's mapped frame -> immediately visible to `mfd.pread` and process B!
    unsafe {
        let p = pa_a.to_virt(arena.hhdm_offset).as_mut_ptr::<u8>();
        core::ptr::copy_nonoverlapping(b"ZERO-COPY".as_ptr(), p, 9);
    }
    let mut check = [0u8; 9];
    assert_eq!(mfd.pread(0, &mut check).unwrap(), 9);
    assert_eq!(&check, b"ZERO-COPY");

    // 4. Test F_SEAL_WRITE rejection while writable shared mapping exists (even after partial unmap!).
    assert_eq!(mfd.writable_shared_pages(), 2);
    assert_eq!(mfd.add_seals(F_SEAL_WRITE), Err(Errno::EBUSY));

    // Partial munmap of 1 page still leaves 1 writable shared page -> MUST still return EBUSY!
    proc_a.munmap(va_a, PAGE_SIZE).unwrap();
    assert_eq!(mfd.writable_shared_pages(), 1);
    assert_eq!(mfd.add_seals(F_SEAL_WRITE), Err(Errno::EBUSY));

    // Downgrade the last writable page in proc_a to PROT_READ -> count reaches 0 -> F_SEAL_WRITE succeeds!
    proc_a
        .mprotect(va_a + PAGE_SIZE as u64, PAGE_SIZE, MmapProt::READ)
        .unwrap();
    assert_eq!(mfd.writable_shared_pages(), 0);

    // Add F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE!
    mfd.add_seals(F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE)
        .unwrap();
    assert_eq!(
        mfd.get_seals(),
        F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE
    );

    // Verify seal enforcement!
    assert_eq!(mfd.truncate(PAGE_SIZE as u64), Err(Errno::EPERM)); // F_SEAL_SHRINK
    assert_eq!(mfd.truncate(4 * PAGE_SIZE as u64), Err(Errno::EPERM)); // F_SEAL_GROW
    assert_eq!(mfd.pwrite(0, b"nope"), Err(Errno::EPERM)); // F_SEAL_WRITE
    assert_eq!(mfd.write(b"nope"), Err(Errno::EPERM));

    // New writable shared mmap MUST fail with EPERM, while MAP_PRIVATE RW (COW) still succeeds!
    assert_eq!(
        proc_b.mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::SHARED,
            Some(Arc::clone(&file_arc)),
            0,
        ),
        Err(Errno::EPERM)
    );
    assert_eq!(
        proc_b.mprotect(va_b, PAGE_SIZE, MmapProt::READ | MmapProt::WRITE),
        Err(Errno::EPERM)
    );
    let va_priv = proc_b
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE,
            Some(Arc::clone(&file_arc)),
            0,
        )
        .unwrap();
    proc_b
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_priv,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (pa_priv, _) = proc_b.translate(va_priv).unwrap();
    assert_ne!(pa_priv, pa_b, "MAP_PRIVATE write on sealed memfd must COW-copy");

    // Finally lock seals permanently with F_SEAL_SEAL!
    mfd.ioctl(F_ADD_SEALS, F_SEAL_SEAL as usize).unwrap();
    assert_eq!(
        mfd.get_seals(),
        F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE
    );
    assert_eq!(mfd.add_seals(F_SEAL_FUTURE_WRITE), Err(Errno::EPERM));

    drop(proc_a);
    drop(proc_b);
    drop(file_arc);
    drop(mfd);
    drop(unsealable);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_mmap_fixed_noreplace_overwrite_thp_and_mremap_modes() {
    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let aspace = make_test_aspace(&arena, None);

    let base = aspace
        .mmap(
            VirtAddr::new(0x0040_0000),
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: base,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 1);

    // MAP_FIXED_NOREPLACE overlapping the 2 MiB THP must fail with EEXIST without splitting it!
    assert_eq!(
        aspace.mmap(
            base + PAGE_SIZE as u64,
            PAGE_SIZE,
            MmapProt::READ,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED_NOREPLACE,
            None,
            0,
        ),
        Err(Errno::EEXIST)
    );
    assert_eq!(aspace.mapped_huge_count(), 1);

    // MAP_FIXED overwriting 1 page inside the 2 MiB THP must split it and replace that page!
    let repl = aspace
        .mmap(
            base + (2 * PAGE_SIZE) as u64,
            PAGE_SIZE,
            MmapProt::READ,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    assert_eq!(repl, base + (2 * PAGE_SIZE) as u64);
    assert_eq!(aspace.mapped_huge_count(), 0);
    assert!(aspace.translate(repl).is_none());

    // mremap in-place grow, shrink, and MREMAP_DONTUNMAP on a private anon mapping.
    let va = aspace
        .mmap(
            VirtAddr::new(0x0100_0000),
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (pa_orig, _) = aspace.translate(va).unwrap();
    unsafe {
        phys_write_u64(pa_orig, arena.hhdm_offset, 0x1234_5678);
    }

    // In-place grow 2 -> 4 pages.
    let grown = aspace.mremap(va, 2 * PAGE_SIZE, 4 * PAGE_SIZE, 0, VirtAddr::ZERO).unwrap();
    assert_eq!(grown, va);

    // Shrink 4 -> 1 page.
    let shrunk = aspace.mremap(va, 4 * PAGE_SIZE, PAGE_SIZE, 0, VirtAddr::ZERO).unwrap();
    assert_eq!(shrunk, va);

    // MREMAP_DONTUNMAP moves page to new VA while keeping old VMA (now zero-fill on next fault).
    let moved = aspace
        .mremap(
            va,
            PAGE_SIZE,
            PAGE_SIZE,
            MREMAP_MAYMOVE | MREMAP_DONTUNMAP,
            VirtAddr::ZERO,
        )
        .unwrap();
    assert_ne!(moved, va);
    assert!(aspace.translate(va).is_none());
    let (pa_moved, _) = aspace.translate(moved).unwrap();
    assert_eq!(pa_moved, pa_orig);
    assert_eq!(unsafe { phys_read_u64(pa_moved, arena.hhdm_offset) }, 0x1234_5678);

    // Old VMA still exists and faults in a fresh zeroed page!
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (pa_fresh, _) = aspace.translate(va).unwrap();
    assert_ne!(pa_fresh, pa_orig);
    assert_eq!(unsafe { phys_read_u64(pa_fresh, arena.hhdm_offset) }, 0);

    drop(aspace);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_memfd_future_write_seal_and_fork_accounting() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let mfd = MemfdFile::with_backend(
        "future-write",
        MFD_ALLOW_SEALING,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    mfd.truncate(2 * PAGE_SIZE as u64).unwrap();
    let file_arc: Arc<dyn FileOps> = Arc::clone(&mfd) as Arc<dyn FileOps>;

    let parent = make_test_aspace(&arena, None);
    let va = parent
        .mmap(
            VirtAddr::ZERO,
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::SHARED,
            Some(Arc::clone(&file_arc)),
            0,
        )
        .unwrap();
    assert_eq!(mfd.writable_shared_pages(), 2);

    // F_SEAL_FUTURE_WRITE is allowed even while writable shared mappings exist!
    mfd.add_seals(F_SEAL_FUTURE_WRITE).unwrap();
    assert_eq!(mfd.pwrite(0, b"blocked"), Err(Errno::EPERM));
    // New writable shared mmap is blocked.
    assert_eq!(
        parent.mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::SHARED,
            Some(Arc::clone(&file_arc)),
            0,
        ),
        Err(Errno::EPERM)
    );

    // Fork preserves the pre-existing writable shared mapping and doubles tracked page count (2 -> 4).
    let child = parent.clone_cow().unwrap();
    assert_eq!(mfd.writable_shared_pages(), 4);

    // Unmapping in child decrements back to 2, dropping parent decrements to 0 -> F_SEAL_WRITE now succeeds!
    child.munmap(va, 2 * PAGE_SIZE).unwrap();
    assert_eq!(mfd.writable_shared_pages(), 2);
    drop(child);
    drop(parent);
    assert_eq!(mfd.writable_shared_pages(), 0);
    mfd.add_seals(F_SEAL_WRITE).unwrap();

    drop(file_arc);
    drop(mfd);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_page_cache_concurrent_sharded_stress() {
    let arena = Arc::new(TestBuddyArena::new(16 * 1024 * 1024));
    let cache = Arc::new(PageCache::with_backend(
        128,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    ));

    let mut threads = Vec::new();
    for t in 0..4u64 {
        let c = Arc::clone(&cache);
        threads.push(std::thread::spawn(move || {
            let mut buf = [0u8; 64];
            for iter in 0..200u64 {
                let ino = (iter % 16) + 1;
                let pg = iter % 8;
                let frame = c
                    .get_or_load(ino, pg, |page| {
                        page[0] = (ino as u8) ^ (pg as u8);
                        Ok(PAGE_SIZE)
                    })
                    .unwrap();
                let _ = frame.pa();
                if iter % 5 == 0 {
                    buf.fill((t as u8) ^ (iter as u8));
                    let _ = c.write_at(ino + 100, (pg * PAGE_SIZE as u64) + 16, &buf, |_, _| Ok(0));
                }
                if iter % 13 == 0 {
                    let mut out = [0u8; 64];
                    let _ = c.read_at(ino + 100, (pg * PAGE_SIZE as u64) + 16, &mut out, |_, _| Ok(0));
                }
            }
        }));
    }
    for th in threads {
        th.join().expect("page cache thread panicked");
    }

    for ino in 1..=120 {
        cache.invalidate_inode(ino);
    }
    assert_eq!(cache.stats().cached_pages, 0);
    assert_eq!(cache.stats().dirty_pages, 0);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_trait_hooks_map_vdso_map_frame_set_brk_and_memfd_seals() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let aspace_arc = make_test_aspace(&arena, None);
    let aspace_dyn: &dyn AddressSpaceOps = aspace_arc.as_ref();

    // 1. set_brk_base via dyn AddressSpaceOps
    aspace_dyn.set_brk_base(VirtAddr::new(0x0050_0000)).unwrap();
    assert_eq!(aspace_dyn.brk(VirtAddr::ZERO).unwrap(), VirtAddr::new(0x0050_0000));

    // 2. map_frame via dyn AddressSpaceOps
    let f = arena.buddy.alloc_4k_zeroed().unwrap();
    let f_pa = f.pa();
    unsafe {
        phys_write_u64(f_pa, arena.hhdm_offset, 0x0102_0304_0506_0708);
    }
    aspace_dyn
        .map_frame(VirtAddr::new(0x0040_0000), f, PageFlags::USER_RX)
        .unwrap();
    let (tr_pa, tr_flags) = aspace_dyn.translate(VirtAddr::new(0x0040_0000)).unwrap();
    assert_eq!(tr_pa, f_pa);
    assert!(tr_flags.contains(PageFlags::USER_RX));

    // 3. map_vdso via dyn AddressSpaceOps: verify `vvar` at `vdso_base - 0x1000` (RO) and
    //    `vdso` code at `vdso_base` (RX), plus clean fork (`clone_cow`) & drop with 0 leaks!
    let mut fake_vdso_elf = vec![0u8; PAGE_SIZE];
    fake_vdso_elf[0..4].copy_from_slice(b"\x7fELF");
    fake_vdso_elf[4092..4096].copy_from_slice(b"VDSO");
    let fake_vvar_pa = PhysAddr::new(0x0000_0000_0090_0000);

    let vdso_base = aspace_dyn.map_vdso(&fake_vdso_elf, fake_vvar_pa).unwrap();
    let vvar_va = VirtAddr::new(vdso_base.as_u64() - PAGE_SIZE as u64);

    let (vvar_pa, vvar_flags) = aspace_dyn.translate(vvar_va).unwrap();
    assert_eq!(vvar_pa, fake_vvar_pa);
    assert!(vvar_flags.contains(PageFlags::USER_RO));
    assert!(!vvar_flags.contains(PageFlags::WRITE));
    assert!(!vvar_flags.contains(PageFlags::EXEC));

    let (code_pa, code_flags) = aspace_dyn.translate(vdso_base).unwrap();
    assert!(code_flags.contains(PageFlags::USER_RX));
    assert!(!code_flags.contains(PageFlags::WRITE));
    let mapped_bytes = unsafe {
        core::slice::from_raw_parts(code_pa.to_virt(arena.hhdm_offset).as_ptr::<u8>(), PAGE_SIZE)
    };
    assert_eq!(&mapped_bytes[0..4], b"\x7fELF");
    assert_eq!(&mapped_bytes[4092..4096], b"VDSO");

    // Fork preserves both vvar & vdso cleanly.
    let child = aspace_dyn.clone_cow().unwrap();
    assert_eq!(child.translate(vvar_va).unwrap().0, fake_vvar_pa);
    assert_eq!(child.translate(vdso_base).unwrap().0, code_pa);
    assert_eq!(arena.buddy.ref_count(code_pa), 2);
    drop(child);
    assert_eq!(arena.buddy.ref_count(code_pa), 1);

    // 4. memfd_add_seals / memfd_get_seals directly via `dyn FileOps` (used by r20-abi `fcntl`).
    let mfd_dyn = aspace_dyn
        .memfd_create("abi-seals", MFD_CLOEXEC | MFD_ALLOW_SEALING)
        .unwrap();
    assert_eq!(mfd_dyn.memfd_get_seals().unwrap(), 0);
    mfd_dyn.memfd_add_seals(F_SEAL_GROW | F_SEAL_SHRINK).unwrap();
    assert_eq!(mfd_dyn.memfd_get_seals().unwrap(), F_SEAL_GROW | F_SEAL_SHRINK);

    // 5. madvise via dyn AddressSpaceOps
    let va = aspace_dyn
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS,
            None,
            0,
        )
        .unwrap();
    aspace_dyn
        .madvise(va, PAGE_SIZE, madv::MADV_SEQUENTIAL)
        .unwrap();

    drop(mfd_dyn);
    drop(aspace_arc);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

// =========================================================================
// 7. Audit #53 Regression Tests (ZST realloc, fault TOCTOU, atomic memfd seals,
//    writeback dirty-race, >64 KiB FDT DTB reservation, mremap unwind TLB flush)
// =========================================================================

#[test]
fn test_audit_53_realloc_zst_pointer_safety() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let alloc = R20Allocator::new();
    unsafe {
        alloc.init_with_buddy_ptr(Arc::as_ptr(&arena.buddy));
    }

    // ZST with align 16 -> size_class_for_layout(Layout(0, 16)) == Some(0) == Layout(8, 16).
    let zst_layout = Layout::from_size_align(0, 16).unwrap();
    let dangling = unsafe { alloc.alloc(zst_layout) };
    assert_eq!(dangling as usize, 16);

    let grown = unsafe { alloc.realloc(dangling, zst_layout, 8) };
    assert!(!grown.is_null());
    assert_ne!(
        grown as usize, 16,
        "realloc from ZST must allocate real memory, never return dangling sentinel!"
    );
    assert_eq!(grown as usize % 16, 0);
    unsafe {
        core::ptr::copy_nonoverlapping(b"R20_ZST!".as_ptr(), grown, 8);
        assert_eq!(core::slice::from_raw_parts(grown, 8), b"R20_ZST!");
    }

    // Shrinking back to size 0 must free `grown` cleanly and return sentinel `16`.
    let shrunk = unsafe { alloc.realloc(grown, Layout::from_size_align(8, 16).unwrap(), 0) };
    assert_eq!(shrunk as usize, 16);

    alloc.drain_all_magazines();
    arena.buddy.drain_all_magazines();
    assert_eq!(alloc.stats().active_slabs, 0);
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_audit_53_file_page_fault_toctou_and_retry() {
    use core::any::Any;
    use r20_core::vfs_iface::KStat;

    struct HookFile {
        inner: Arc<MemfdFile>,
        on_mmap: SpinLock<Option<Box<dyn FnOnce() + Send>>>,
    }

    impl FileOps for HookFile {
        fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
            self.inner.read(buf)
        }
        fn write(&self, buf: &[u8]) -> SysResult<usize> {
            self.inner.write(buf)
        }
        fn mmap_frame(&self, page_offset: u64) -> SysResult<r20_core::mm_iface::FrameRef> {
            let f = self.inner.mmap_frame(page_offset)?;
            if let Some(cb) = self.on_mmap.lock().take() {
                cb();
            }
            Ok(f)
        }
        fn stat(&self) -> SysResult<KStat> {
            self.inner.stat()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let aspace = make_test_aspace(&arena, None);

    // Case 1: Concurrent `mprotect(PROT_READ)` during write fault I/O must be rejected (EACCES)
    // and leave no stale writable PTE installed!
    let mfd1 = MemfdFile::with_backend(
        "toctou-1",
        0,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    mfd1.pwrite(0, b"FILE_ONE").unwrap();

    let aspace_c = Arc::clone(&aspace);
    let va_slot = Arc::new(AtomicU64::new(0));
    let va_slot_c = Arc::clone(&va_slot);
    let hook1 = Arc::new(HookFile {
        inner: mfd1,
        on_mmap: SpinLock::new(Some(Box::new(move || {
            let va = VirtAddr::new(va_slot_c.load(Ordering::Acquire));
            aspace_c.mprotect(va, PAGE_SIZE, MmapProt::READ).unwrap();
        }))),
    });

    let va1 = aspace
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::SHARED,
            Some(hook1 as Arc<dyn FileOps>),
            0,
        )
        .unwrap();
    va_slot.store(va1.as_u64(), Ordering::Release);

    let err = aspace.handle_page_fault(PageFaultInfo {
        fault_addr: va1,
        is_write: true,
        is_exec: false,
        is_user: true,
        is_present: false,
    });
    assert_eq!(err, Err(Errno::EACCES));
    assert!(aspace.translate(va1).is_none(), "stale PTE must not be installed after TOCTOU");

    // Case 2: Concurrent `munmap` + `mmap(MAP_FIXED)` swapping to a different file during read I/O
    // must discard file 1's frame and cleanly retry against file 2!
    let mfd_a = MemfdFile::with_backend(
        "swap-a",
        0,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    mfd_a.pwrite(0, b"AAAAAAAA").unwrap();
    let mfd_b = MemfdFile::with_backend(
        "swap-b",
        0,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    mfd_b.pwrite(0, b"BBBBBBBB").unwrap();

    let va2_slot = Arc::new(AtomicU64::new(0));
    let va2_slot_c = Arc::clone(&va2_slot);
    let aspace_c2 = Arc::clone(&aspace);
    let file_b: Arc<dyn FileOps> = Arc::clone(&mfd_b) as Arc<dyn FileOps>;
    let hook2 = Arc::new(HookFile {
        inner: mfd_a,
        on_mmap: SpinLock::new(Some(Box::new(move || {
            let va = VirtAddr::new(va2_slot_c.load(Ordering::Acquire));
            aspace_c2
                .mmap(
                    va,
                    PAGE_SIZE,
                    MmapProt::READ,
                    MmapFlags::SHARED | MmapFlags::FIXED,
                    Some(file_b),
                    0,
                )
                .unwrap();
        }))),
    });

    let va2 = aspace
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ,
            MmapFlags::SHARED,
            Some(hook2 as Arc<dyn FileOps>),
            0,
        )
        .unwrap();
    va2_slot.store(va2.as_u64(), Ordering::Release);

    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va2,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();

    let (pa2, _) = aspace.translate(va2).unwrap();
    let got = unsafe { core::slice::from_raw_parts(pa2.to_virt(arena.hhdm_offset).as_ptr::<u8>(), 8) };
    assert_eq!(got, b"BBBBBBBB", "fault retry must map replacement file's frame, not stale file A");

    drop(aspace);
    drop(mfd_b);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_audit_53_memfd_atomic_concurrent_mprotect_fork_and_seal() {
    let arena = Arc::new(TestBuddyArena::new(16 * 1024 * 1024));
    let mfd = MemfdFile::with_backend(
        "race-seal",
        MFD_ALLOW_SEALING,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    mfd.truncate(2 * PAGE_SIZE as u64).unwrap();
    let file_arc: Arc<dyn FileOps> = Arc::clone(&mfd) as Arc<dyn FileOps>;

    let aspace = make_test_aspace(&arena, None);
    let va = aspace
        .mmap(
            VirtAddr::ZERO,
            2 * PAGE_SIZE,
            MmapProt::READ,
            MmapFlags::SHARED,
            Some(Arc::clone(&file_arc)),
            0,
        )
        .unwrap();

    // Race 4 threads doing `mprotect(RW)` <-> `mprotect(RO)` and `clone_cow()` concurrently.
    let mut threads = Vec::new();
    for _ in 0..4 {
        let a = Arc::clone(&aspace);
        threads.push(std::thread::spawn(move || {
            for _ in 0..100 {
                let _ = a.mprotect(va, 2 * PAGE_SIZE, MmapProt::READ | MmapProt::WRITE);
                let c = a.clone_cow().unwrap();
                drop(c);
                let _ = a.mprotect(va, 2 * PAGE_SIZE, MmapProt::READ);
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }

    // Ensure exact 0 drift after all concurrent upgrades/downgrades/forks!
    aspace.mprotect(va, 2 * PAGE_SIZE, MmapProt::READ).unwrap();
    assert_eq!(
        mfd.writable_shared_pages(),
        0,
        "writable_shared_pages drifted under concurrent mprotect/fork!"
    );
    mfd.add_seals(F_SEAL_WRITE).unwrap();
    assert_eq!(
        aspace.mprotect(va, 2 * PAGE_SIZE, MmapProt::READ | MmapProt::WRITE),
        Err(Errno::EPERM)
    );

    drop(aspace);
    drop(file_arc);
    drop(mfd);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_audit_53_page_cache_writeback_dirty_race_and_error() {
    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let cache = Arc::new(PageCache::with_backend(
        16,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    ));

    cache.write_at(77, 0, b"v1-data", |_, _| Ok(0)).unwrap();
    assert!(cache.is_dirty(77, 0));

    // Simulate concurrent write arriving WHILE `writer` is flushing page 0!
    let cache_c = Arc::clone(&cache);
    let flushed = cache
        .writeback_inode(77, move |_pg, data| {
            assert_eq!(&data[..7], b"v1-data");
            cache_c.write_at(77, 0, b"v2-race", |_, _| Ok(0))?;
            Ok(PAGE_SIZE)
        })
        .unwrap();
    assert_eq!(flushed, 1);
    assert!(
        cache.is_dirty(77, 0),
        "dirty mark from concurrent write during writeback must NOT be lost!"
    );

    // Failed writeback must restore dirty bit!
    let io_err = cache.writeback_inode(77, |_pg, _data| Err(Errno::EIO));
    assert_eq!(io_err, Err(Errno::EIO));
    assert!(cache.is_dirty(77, 0), "dirty mark must be restored on writeback error");

    // Subsequent successful writeback clears dirty cleanly.
    assert_eq!(cache.writeback_inode(77, |_pg, _| Ok(PAGE_SIZE)).unwrap(), 1);
    assert!(!cache.is_dirty(77, 0));

    cache.invalidate_inode(77);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_audit_53_buddy_reserves_full_fdt_totalsize_and_mremap_unwind_flushes_tlb() {
    // 1. Place a valid synthetic FDT header with totalsize = 256 KiB (> 64 KiB!) in usable RAM.
    let mem_len = 8 * 1024 * 1024;
    let layout = Layout::from_size_align(mem_len, HUGE_PAGE_SIZE).unwrap();
    let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) };
    assert!(!ptr.is_null());

    let base_pa = 0x4000_0000u64;
    let hhdm = (ptr as u64).wrapping_sub(base_pa);
    let dtb_off = 0x0010_0000usize; // 1 MiB into RAM
    let dtb_size = 256 * 1024u32; // 256 KiB > 64 KiB!

    // Write valid 40-byte FDT header at `ptr + dtb_off`.
    unsafe {
        let hdr = core::slice::from_raw_parts_mut(ptr.add(dtb_off), 40);
        hdr[0..4].copy_from_slice(&r20_core::fdt::FDT_MAGIC.to_be_bytes());
        hdr[4..8].copy_from_slice(&dtb_size.to_be_bytes()); // totalsize = 256 KiB
        hdr[8..12].copy_from_slice(&40u32.to_be_bytes()); // off_dt_struct
        hdr[12..16].copy_from_slice(&44u32.to_be_bytes()); // off_dt_strings
        hdr[32..36].copy_from_slice(&0u32.to_be_bytes()); // size_dt_strings
        hdr[36..40].copy_from_slice(&4u32.to_be_bytes()); // size_dt_struct
    }

    let mut bi = BootInfo::empty(ArchKind::Aarch64);
    bi.hhdm_offset = hhdm;
    bi.add_region(PhysAddr::new(base_pa), mem_len as u64, MemRegionKind::Usable);
    bi.dtb_pa = PhysAddr::new(base_pa + dtb_off as u64);

    let buddy = BuddyAllocator::new_uninit();
    buddy.init_from_boot_info(&bi).unwrap();

    let dtb_start = base_pa + dtb_off as u64;
    let dtb_end = dtb_start + dtb_size as u64;
    let mut allocs = Vec::new();
    while let Ok(pa) = buddy.alloc_order_raw(0) {
        let p = pa.as_u64();
        assert!(
            p < dtb_start || p >= dtb_end,
            "Buddy handed out frame {:#x} inside 256 KiB DTB [{:#x}, {:#x})",
            p,
            dtb_start,
            dtb_end
        );
        allocs.push(pa);
    }
    for pa in allocs {
        buddy.free_order_raw(pa, 0);
    }
    buddy.drain_all_magazines();
    assert_eq!(buddy.stats().used_4k, 0);
    unsafe {
        alloc::alloc::dealloc(ptr, layout);
    }

    // 2. Verify `mremap` flushes `TlbBatch` if `pt.map_4k` errors mid-move!
    struct FailMapAtPt {
        inner: MockPageTable,
        fail_va: u64,
    }
    impl PageTableOps for FailMapAtPt {
        fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
            if va.as_u64() == self.fail_va {
                return Err(Errno::ENOMEM);
            }
            self.inner.map_4k(va, pa, flags)
        }
        fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
            self.inner.map_2m(va, pa, flags)
        }
        fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
            self.inner.unmap_4k(va)
        }
        fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
            self.inner.unmap_2m(va)
        }
        fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
            self.inner.split_2m(va)
        }
        fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
            self.inner.protect(va, len, flags)
        }
        fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
            self.inner.translate(va)
        }
        fn root_pa(&self) -> PhysAddr {
            self.inner.root_pa()
        }
        fn activate(&self) {
            self.inner.activate()
        }
        fn flush_tlb_page(&self, va: VirtAddr) {
            self.inner.flush_tlb_page(va)
        }
        fn flush_tlb_all(&self) {
            self.inner.flush_tlb_all()
        }
    }

    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let fail_dst = 0x0060_0000u64;
    let pt = Box::new(FailMapAtPt {
        inner: MockPageTable::new(999),
        fail_va: fail_dst + PAGE_SIZE as u64, // fail on 2nd moved page!
    });
    let factory: PageTableFactory = Arc::new(|| Ok(Box::new(MockPageTable::new(1000))));
    let aspace = AddressSpace::with_backends(
        pt,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        factory,
        None,
        arena.hhdm_offset,
    );

    let src = aspace
        .mmap(
            VirtAddr::new(0x0040_0000),
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED | MmapFlags::POPULATE,
            None,
            0,
        )
        .unwrap();
    let before_batches = aspace.tlb_stats().batches_flushed;
    let res = aspace.mremap(
        src,
        2 * PAGE_SIZE,
        2 * PAGE_SIZE,
        MREMAP_MAYMOVE | MREMAP_FIXED,
        VirtAddr::new(fail_dst),
    );
    assert_eq!(res, Err(Errno::ENOMEM));
    assert!(
        aspace.tlb_stats().batches_flushed > before_batches,
        "mremap error unwind must flush TLB batch!"
    );

    drop(aspace);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_arch_aware_user_va_max_supports_elf_stack_and_vdso_ranges() {
    assert_eq!(
        user_va_max_for_arch(ArchKind::X86_64),
        VirtAddr::new(0x0000_7FFF_FFFF_F000)
    );
    assert_eq!(
        user_va_max_for_arch(ArchKind::Aarch64),
        VirtAddr::new(0x0000_7FFF_FFFF_F000)
    );
    assert_eq!(
        user_va_max_for_arch(ArchKind::Riscv64),
        VirtAddr::new(0x0000_003F_FFFF_F000)
    );
    assert_eq!(
        user_va_max_for_arch(ArchKind::Loongarch64),
        VirtAddr::new(0x0000_003F_FFFF_F000)
    );

    let arena = TestBuddyArena::new(8 * 1024 * 1024);
    let aspace = make_test_aspace(&arena, None);
    // On 48-bit host (x86_64/aarch64), stack/pie/vdso addresses up to 0x7FFF_FFE0_0000 must succeed!
    let stack_base = VirtAddr::new(0x0000_7FFF_FFC0_0000);
    let mapped = aspace
        .mmap(
            stack_base,
            2 * 1024 * 1024,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED | MmapFlags::STACK,
            None,
            0,
        )
        .unwrap();
    assert_eq!(mapped, stack_base);

    // Above `user_va_max` must still be rejected with ENOMEM.
    assert_eq!(
        aspace.mmap(
            VirtAddr::new(0x0000_8000_0000_0000),
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        ),
        Err(Errno::ENOMEM)
    );

    drop(aspace);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

// =========================================================================
// 9. Phase 3 Fast-Path Tuning & SMP TLB Coherence Tests
// =========================================================================

#[test]
fn test_phase3_tlb_shootdown_elision_stale_cpu_pruning_and_tlb_gen_coherence() {
    let _tlb_guard = CPU_TLB_TEST_LOCK.lock().unwrap();
    struct CountingPt {
        inner: MockPageTable,
        full_flushes: Arc<AtomicUsize>,
        page_flushes: Arc<AtomicUsize>,
        unmaps: Arc<AtomicUsize>,
    }

    impl PageTableOps for CountingPt {
        fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
            self.inner.map_4k(va, pa, flags)
        }
        fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
            self.inner.map_2m(va, pa, flags)
        }
        fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
            self.unmaps.fetch_add(1, Ordering::Relaxed);
            self.inner.unmap_4k(va)
        }
        fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
            self.unmaps.fetch_add(1, Ordering::Relaxed);
            self.inner.unmap_2m(va)
        }
        fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
            self.inner.split_2m(va)
        }
        fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
            self.inner.protect(va, len, flags)
        }
        fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
            self.inner.translate(va)
        }
        fn root_pa(&self) -> PhysAddr {
            self.inner.root_pa()
        }
        fn activate(&self) {
            self.inner.activate()
        }
        fn flush_tlb_page(&self, va: VirtAddr) {
            self.page_flushes.fetch_add(1, Ordering::Relaxed);
            self.inner.flush_tlb_page(va)
        }
        fn flush_tlb_all(&self) {
            self.full_flushes.fetch_add(1, Ordering::Relaxed);
            self.inner.flush_tlb_all()
        }
    }

    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let shootdowns: Arc<SpinLock<Vec<(u64, VirtAddr, usize)>>> = Arc::new(SpinLock::new(Vec::new()));
    let sd_clone = Arc::clone(&shootdowns);
    let remote_cb: RemoteTlbFlushFn = Arc::new(move |mask, va, len| {
        sd_clone.lock().push((mask, va, len));
    });

    let full_flushes = Arc::new(AtomicUsize::new(0));
    let page_flushes = Arc::new(AtomicUsize::new(0));
    let unmaps = Arc::new(AtomicUsize::new(0));
    let pt = Box::new(CountingPt {
        inner: MockPageTable::new(5001),
        full_flushes: Arc::clone(&full_flushes),
        page_flushes: Arc::clone(&page_flushes),
        unmaps: Arc::clone(&unmaps),
    });
    let factory: PageTableFactory = Arc::new(|| Ok(Box::new(MockPageTable::new(5002))));
    let aspace = AddressSpace::with_backends(
        pt,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        factory,
        Some(remote_cb),
        arena.hhdm_offset,
    );
    let other = make_test_aspace(&arena, None);

    // Verify lock-free cached `page_table_root()`.
    assert_eq!(
        aspace.page_table_root(),
        PhysAddr::new(0x0001_0000 + 5001 * PAGE_SIZE as u64)
    );

    // 1. Single-threaded migration (`strong_count == 1`): was on CPU 1, migrates to CPU 0.
    aspace.mark_active_on_cpu(1);
    assert_eq!(aspace.active_cpu_mask(), 0b10);
    aspace.activate(); // current_cpu_id() == 0 on host, strong_count == 1 -> resets mask to 0b01!
    assert_eq!(aspace.active_cpu_mask(), 0b01);

    let va = aspace
        .mmap(
            VirtAddr::ZERO,
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::POPULATE,
            None,
            0,
        )
        .unwrap();
    let gen_before = aspace.tlb_generation();
    shootdowns.lock().clear();
    aspace.munmap(va, PAGE_SIZE).unwrap();
    assert_eq!(
        aspace.tlb_generation(),
        gen_before + 1,
        "TLB flush must advance tlb_generation"
    );
    assert!(
        shootdowns.lock().is_empty(),
        "single-threaded migrated AddressSpace must fire ZERO remote TLB shootdowns"
    );

    // Re-activating `aspace` on the SAME CPU 0 after a local flush (whose `tlb_gen` already
    // advanced on CPU 0) must NOT trigger a redundant `flush_tlb_all()`!
    let full_before_reactivate = full_flushes.load(Ordering::Relaxed);
    aspace.activate();
    assert_eq!(
        full_flushes.load(Ordering::Relaxed),
        full_before_reactivate,
        "re-activating up-to-date AddressSpace on same CPU must not double-flush TLB"
    );

    // 2. Stale `tlb_gen` coherence on return to prior CPU (`prev_id == self.id && prev_gen != cur_gen`):
    // Even if hardware CR3/PGDL still holds `aspace.root_pa` (no-op `pt.activate()`), `activate()`
    // MUST issue a local `flush_tlb_all()` because `tlb_gen` advanced while this CPU was skipped!
    crate::aspace::rewind_cpu_tlb_gen_for_test(0);
    let full_before_stale_return = full_flushes.load(Ordering::Relaxed);
    aspace.activate();
    assert_eq!(
        full_flushes.load(Ordering::Relaxed),
        full_before_stale_return + 1,
        "returning to a CPU with stale tlb_gen MUST flush local TLB"
    );

    // 3. Stale remote CPU pruning (`CPU_TLB_STATE` switch-away):
    // Even when multi-threaded (`strong_count == 2`), if CPU 1 has already switched to `other`,
    // `TlbBatch::flush` must prune CPU 1 and fire ZERO remote shootdowns!
    let extra_ref = Arc::clone(&aspace);
    aspace.mark_active_on_cpu(0);
    aspace.mark_active_on_cpu(1);
    other.mark_active_on_cpu(1); // CPU 1 switched away to `other`!
    shootdowns.lock().clear();
    let va2 = aspace
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::POPULATE,
            None,
            0,
        )
        .unwrap();
    aspace.munmap(va2, PAGE_SIZE).unwrap();
    assert!(
        shootdowns.lock().is_empty(),
        "stale remote CPU that switched to `other` must be pruned with ZERO shootdowns"
    );
    assert_eq!(
        aspace.active_cpu_mask() & (1 << 1),
        0,
        "stale remote CPU bit must be cleared from active_cpu_mask"
    );

    // 4. Genuine multi-threaded (`strong_count == 2`) with CPU 1 STILL running `aspace` and
    // CPU 2 switched away to `other`: `activate()` on CPU 0 must prune ONLY stale CPU 2 while
    // preserving live CPU 1, and `munmap` MUST send a remote shootdown strictly to CPU 1 (`0b10`)!
    aspace.mark_active_on_cpu(1);
    aspace.mark_active_on_cpu(2);
    other.mark_active_on_cpu(2); // CPU 2 switched away to `other`; CPU 1 stays live!
    aspace.activate();
    assert_eq!(
        aspace.active_cpu_mask(),
        0b011,
        "activate(sc>=2) must prune stale CPU 2 while keeping live CPU 1 and local CPU 0"
    );
    shootdowns.lock().clear();
    let va3 = aspace
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::POPULATE,
            None,
            0,
        )
        .unwrap();
    aspace.munmap(va3, PAGE_SIZE).unwrap();
    {
        let log = shootdowns.lock();
        assert_eq!(log.len(), 1, "live multi-threaded remote CPU MUST receive shootdown");
        assert_eq!(log[0].0, 0b10);
    }

    // 5. Activating into a cleared CPU TLB slot (`prev_id == 0`) must flush local TLB.
    aspace.deactivate_on_cpu(0);
    let full_before_cold = full_flushes.load(Ordering::Relaxed);
    aspace.activate();
    assert_eq!(
        full_flushes.load(Ordering::Relaxed),
        full_before_cold + 1,
        "activating into a cleared CPU TLB slot must flush local TLB"
    );

    drop(extra_ref);
    drop(other);
    drop(aspace);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_phase3_fast_drop_zero_leak_4k_demand_fault_and_clone_cow_error_unwind() {
    struct TrackUnmapsPt {
        inner: MockPageTable,
        unmap_calls: Arc<AtomicUsize>,
        page_flushes: Arc<AtomicUsize>,
        full_flushes: Arc<AtomicUsize>,
        fail_map_va: Option<u64>,
    }

    impl PageTableOps for TrackUnmapsPt {
        fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
            if self.fail_map_va == Some(va.as_u64()) {
                return Err(Errno::ENOMEM);
            }
            self.inner.map_4k(va, pa, flags)
        }
        fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
            self.inner.map_2m(va, pa, flags)
        }
        fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
            self.unmap_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.unmap_4k(va)
        }
        fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
            self.unmap_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.unmap_2m(va)
        }
        fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
            self.inner.split_2m(va)
        }
        fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
            self.inner.protect(va, len, flags)
        }
        fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
            self.inner.translate(va)
        }
        fn root_pa(&self) -> PhysAddr {
            self.inner.root_pa()
        }
        fn activate(&self) {}
        fn flush_tlb_page(&self, va: VirtAddr) {
            self.page_flushes.fetch_add(1, Ordering::Relaxed);
            self.inner.flush_tlb_page(va)
        }
        fn flush_tlb_all(&self) {
            self.full_flushes.fetch_add(1, Ordering::Relaxed);
            self.inner.flush_tlb_all()
        }
    }

    let arena = TestBuddyArena::new(32 * 1024 * 1024);

    // 1. Verify 4 KiB demand fault hits Buddy Per-CPU magazine with ZERO TLB flushes,
    //    and 8x-unrolled `zero_phys` + `copy_phys_page` preserve all 4096 bytes accurately!
    let unmap_calls = Arc::new(AtomicUsize::new(0));
    let page_flushes = Arc::new(AtomicUsize::new(0));
    let full_flushes = Arc::new(AtomicUsize::new(0));
    let parent_pt = Box::new(TrackUnmapsPt {
        inner: MockPageTable::new(6001),
        unmap_calls: Arc::clone(&unmap_calls),
        page_flushes: Arc::clone(&page_flushes),
        full_flushes: Arc::clone(&full_flushes),
        fail_map_va: None,
    });
    let factory: PageTableFactory = Arc::new(|| Ok(Box::new(MockPageTable::new(6002))));
    let parent = AddressSpace::with_backends(
        parent_pt,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        factory,
        None,
        arena.hhdm_offset,
    );

    // Warm Per-CPU magazine via one alloc+free so subsequent faults hit magazine cleanly.
    {
        let warm = arena.buddy.alloc_4k().unwrap();
        drop(warm);
    }
    let mag_hits_before = arena.buddy.magazine_stats().alloc_hits;

    let va_4k = parent
        .mmap(
            VirtAddr::new(0x0020_0000),
            4 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    for i in 0..4u64 {
        let pva = va_4k + i * PAGE_SIZE as u64;
        parent
            .handle_page_fault(PageFaultInfo {
                fault_addr: pva,
                is_write: true,
                is_exec: false,
                is_user: true,
                is_present: false,
            })
            .unwrap();
        let (pa, _) = parent.translate(pva).unwrap();
        let slice = unsafe {
            core::slice::from_raw_parts_mut(pa.to_virt(arena.hhdm_offset).as_mut_ptr::<u8>(), PAGE_SIZE)
        };
        assert!(
            slice.iter().all(|&b| b == 0),
            "8x-unrolled zero_phys must zero every byte of 4 KiB frame"
        );
        // Write recognizable pattern across full 4096 bytes including byte 0 and byte 4095!
        for (idx, b) in slice.iter_mut().enumerate() {
            *b = ((idx as u64).wrapping_add(i * 37) & 0xFF) as u8;
        }
    }
    assert!(
        arena.buddy.magazine_stats().alloc_hits >= mag_hits_before + 4,
        "4 KiB demand faults must hit Per-CPU Buddy magazine"
    );
    assert_eq!(parent.tlb_stats().batches_flushed, 0);
    assert_eq!(page_flushes.load(Ordering::Relaxed), 0);
    assert_eq!(full_flushes.load(Ordering::Relaxed), 0);

    // Also populate a 2 MiB THP, a MADV_DONTFORK VMA, and a writable shared MemfdFile!
    let va_2m = parent
        .mmap(
            VirtAddr::new(0x0040_0000),
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    parent
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_2m,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(parent.mapped_huge_count(), 1);
    let (pa_2m, _) = parent.translate(va_2m).unwrap();
    unsafe {
        assert_eq!(phys_read_u64(pa_2m, arena.hhdm_offset), 0);
        assert_eq!(
            phys_read_u64(pa_2m + (HUGE_PAGE_SIZE - 8) as u64, arena.hhdm_offset),
            0
        );
    }

    let va_df = parent
        .mmap(
            VirtAddr::new(0x0080_0000),
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED | MmapFlags::POPULATE,
            None,
            0,
        )
        .unwrap();
    parent.madvise(va_df, PAGE_SIZE, madv::MADV_DONTFORK).unwrap();

    let mfd = MemfdFile::with_backend(
        "p3-drop",
        MFD_ALLOW_SEALING,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    mfd.truncate(2 * PAGE_SIZE as u64).unwrap();
    let va_mfd = parent
        .mmap(
            VirtAddr::new(0x00A0_0000),
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::SHARED | MmapFlags::FIXED,
            Some(Arc::clone(&mfd) as Arc<dyn FileOps>),
            0,
        )
        .unwrap();
    assert_eq!(mfd.writable_shared_pages(), 2);

    // Fork parent -> child: verify single-pass `clone_cow` copies all populated VMAs, skips
    // DONTFORK, clones memfd writable count, and 8x-unrolled `copy_phys_page` copies all 4096 bytes!
    let child = parent.clone_cow().unwrap();
    assert_eq!(mfd.writable_shared_pages(), 4);
    assert!(child.translate(va_df).is_none());
    assert!(child.translate(va_2m).is_some());
    assert_eq!(child.translate(va_mfd), None); // demand-paged shared memfd

    // Trigger COW write fault in child on page 0 -> verify every single byte of 4096 B copy!
    child
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_4k,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: true,
        })
        .unwrap();
    let (child_pa0, _) = child.translate(va_4k).unwrap();
    let child_slice = unsafe {
        core::slice::from_raw_parts(child_pa0.to_virt(arena.hhdm_offset).as_ptr::<u8>(), PAGE_SIZE)
    };
    for (idx, &b) in child_slice.iter().enumerate() {
        assert_eq!(
            b,
            (idx & 0xFF) as u8,
            "8x-unrolled copy_phys_page mismatch at byte {}",
            idx
        );
    }

    // Drop child + parent: `AddressSpace::drop` must NOT invoke per-page `unmap_4k`/`unmap_2m`
    // and must cleanly release all Buddy frames and all `MemfdFile` writable shared pages!
    drop(child);
    assert_eq!(mfd.writable_shared_pages(), 2);
    let unmaps_before_drop = unmap_calls.load(Ordering::Relaxed);
    drop(parent);
    assert_eq!(
        unmap_calls.load(Ordering::Relaxed),
        unmaps_before_drop,
        "AddressSpace::drop must rely on PageTableOps::drop without N per-page unmap calls"
    );
    assert_eq!(mfd.writable_shared_pages(), 0);
    drop(mfd);

    // 2. Verify `clone_cow` flushes parent's `TlbBatch` even if child PT mapping errors mid-clone!
    let fail_va = 0x0020_1000u64;
    let fail_factory: PageTableFactory = Arc::new(move || {
        Ok(Box::new(TrackUnmapsPt {
            inner: MockPageTable::new(6010),
            unmap_calls: Arc::new(AtomicUsize::new(0)),
            page_flushes: Arc::new(AtomicUsize::new(0)),
            full_flushes: Arc::new(AtomicUsize::new(0)),
            fail_map_va: Some(fail_va),
        }))
    });
    let parent2 = AddressSpace::with_backends(
        Box::new(MockPageTable::new(6009)),
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        fail_factory,
        None,
        arena.hhdm_offset,
    );
    parent2
        .mmap(
            VirtAddr::new(0x0020_0000),
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED | MmapFlags::POPULATE,
            None,
            0,
        )
        .unwrap();
    let batches_before = parent2.tlb_stats().batches_flushed;
    assert_eq!(parent2.clone_cow().err(), Some(Errno::ENOMEM));
    assert!(
        parent2.tlb_stats().batches_flushed > batches_before,
        "clone_cow mid-loop error unwind MUST flush parent's TlbBatch!"
    );

    drop(parent2);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_phase3_per_cpu_buddy_and_slab_stats_aggregation() {
    let arena = TestBuddyArena::new(16 * 1024 * 1024);

    // Exercise Buddy Per-CPU magazine refill, alloc hits, free hits, and drain.
    let mut frames = Vec::new();
    for _ in 0..160 {
        frames.push(arena.buddy.alloc_4k().unwrap());
    }
    let st_mid = arena.buddy.magazine_stats();
    assert!(st_mid.refills >= 2);
    assert!(st_mid.alloc_hits >= 150);

    frames.clear();
    let st_after = arena.buddy.magazine_stats();
    assert!(st_after.free_hits >= 120);
    assert!(st_after.drains >= 1);

    // Exercise Slab Per-CPU fast-path stats aggregation with zero leaks.
    let slab = SlabAllocator::new_uninit();
    unsafe {
        slab.init_with_buddy_ptr(Arc::as_ptr(&arena.buddy));
    }
    let mut ptrs = Vec::new();
    let layout = Layout::from_size_align(64, 8).unwrap();
    for _ in 0..80 {
        let p = slab.allocate(layout).expect("slab allocate 64B").as_ptr();
        ptrs.push(p);
    }
    for p in ptrs {
        unsafe {
            slab.deallocate(p, layout);
        }
    }
    let slab_st = slab.stats();
    assert!(slab_st.fast_allocs >= 60);
    assert!(slab_st.fast_frees >= 60);

    slab.drain_all_magazines();
    assert_eq!(slab.stats().active_slabs, 0);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_phase3_audit_121_partial_thp_madvise_dontfork_and_clone_cow() {
    let arena = TestBuddyArena::new(32 * 1024 * 1024);
    let parent = make_test_aspace(&arena, None);

    // Map three separate 2 MiB THPs to test head, interior, and tail partial `MADV_DONTFORK`!
    let base_head = VirtAddr::new(0x0020_0000);
    let base_mid = VirtAddr::new(0x0060_0000);
    let base_tail = VirtAddr::new(0x00A0_0000);

    for &base in &[base_head, base_mid, base_tail] {
        parent
            .mmap(
                base,
                HUGE_PAGE_SIZE,
                MmapProt::READ | MmapProt::WRITE,
                MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
                None,
                0,
            )
            .unwrap();
        parent
            .handle_page_fault(PageFaultInfo {
                fault_addr: base,
                is_write: true,
                is_exec: false,
                is_user: true,
                is_present: false,
            })
            .unwrap();
    }
    assert_eq!(parent.mapped_huge_count(), 3);

    // Stamp distinct markers on key subpages of all 3 THPs.
    let (pa_h, _) = parent.translate(base_head).unwrap();
    let (pa_m, _) = parent.translate(base_mid).unwrap();
    let (pa_t, _) = parent.translate(base_tail).unwrap();
    unsafe {
        phys_write_u64(pa_h, arena.hhdm_offset, 0xAAAA_0000);
        phys_write_u64(pa_h + PAGE_SIZE as u64, arena.hhdm_offset, 0xAAAA_0001);
        phys_write_u64(
            pa_h + (HUGE_PAGE_SIZE - PAGE_SIZE) as u64,
            arena.hhdm_offset,
            0xAAAA_01FF,
        );

        phys_write_u64(pa_m, arena.hhdm_offset, 0xBBBB_0000);
        phys_write_u64(pa_m + PAGE_SIZE as u64, arena.hhdm_offset, 0xBBBB_0001);
        phys_write_u64(pa_m + (2 * PAGE_SIZE) as u64, arena.hhdm_offset, 0xBBBB_0002);

        phys_write_u64(pa_t, arena.hhdm_offset, 0xCCCC_0000);
        phys_write_u64(
            pa_t + (HUGE_PAGE_SIZE - 2 * PAGE_SIZE) as u64,
            arena.hhdm_offset,
            0xCCCC_01FE,
        );
        phys_write_u64(
            pa_t + (HUGE_PAGE_SIZE - PAGE_SIZE) as u64,
            arena.hhdm_offset,
            0xCCCC_01FF,
        );
    }

    // Apply partial 4 KiB `MADV_DONTFORK` at head, interior, and tail of the 3 THPs!
    parent
        .madvise(base_head, PAGE_SIZE, madv::MADV_DONTFORK)
        .unwrap();
    parent
        .madvise(base_mid + PAGE_SIZE as u64, PAGE_SIZE, madv::MADV_DONTFORK)
        .unwrap();
    parent
        .madvise(
            base_tail + (HUGE_PAGE_SIZE - PAGE_SIZE) as u64,
            PAGE_SIZE,
            madv::MADV_DONTFORK,
        )
        .unwrap();

    // All 3 straddling 2 MiB THPs MUST have split cleanly to 4 KiB pages!
    assert_eq!(parent.mapped_huge_count(), 0);
    assert_eq!(parent.thp_stats().thp_splits, 3);

    // Fork parent -> child and verify EVERY single boundary!
    let child = parent.clone_cow().unwrap();

    // Case A (head 4 KiB `MADV_DONTFORK`): page 0 absent, pages 1..512 present with exact data!
    assert!(
        child.translate(base_head).is_none(),
        "head MADV_DONTFORK page must NOT be mapped in child"
    );
    let (ch_h1, ch_h1_f) = child
        .translate(base_head + PAGE_SIZE as u64)
        .expect("remaining [0x201000, 0x400000) MUST NOT be dropped on head MADV_DONTFORK");
    assert!(ch_h1_f.contains(PageFlags::COW) && !ch_h1_f.contains(PageFlags::HUGE));
    assert_eq!(unsafe { phys_read_u64(ch_h1, arena.hhdm_offset) }, 0xAAAA_0001);
    let (ch_h511, _) = child
        .translate(base_head + (HUGE_PAGE_SIZE - PAGE_SIZE) as u64)
        .unwrap();
    assert_eq!(unsafe { phys_read_u64(ch_h511, arena.hhdm_offset) }, 0xAAAA_01FF);

    // Case B (interior 4 KiB `MADV_DONTFORK`): page 0 & 2..512 present, page 1 strictly absent!
    let (ch_m0, ch_m0_f) = child.translate(base_mid).unwrap();
    assert!(!ch_m0_f.contains(PageFlags::HUGE));
    assert_eq!(unsafe { phys_read_u64(ch_m0, arena.hhdm_offset) }, 0xBBBB_0000);
    assert!(
        child.translate(base_mid + PAGE_SIZE as u64).is_none(),
        "interior MADV_DONTFORK page must NOT leak into child via unsplit 2 MiB THP!"
    );
    let (ch_m2, _) = child.translate(base_mid + (2 * PAGE_SIZE) as u64).unwrap();
    assert_eq!(unsafe { phys_read_u64(ch_m2, arena.hhdm_offset) }, 0xBBBB_0002);

    // Case C (tail 4 KiB `MADV_DONTFORK`): pages 0..511 present, page 511 strictly absent!
    let (ch_t0, _) = child.translate(base_tail).unwrap();
    assert_eq!(unsafe { phys_read_u64(ch_t0, arena.hhdm_offset) }, 0xCCCC_0000);
    let (ch_t510, _) = child
        .translate(base_tail + (HUGE_PAGE_SIZE - 2 * PAGE_SIZE) as u64)
        .unwrap();
    assert_eq!(unsafe { phys_read_u64(ch_t510, arena.hhdm_offset) }, 0xCCCC_01FE);
    assert!(
        child
            .translate(base_tail + (HUGE_PAGE_SIZE - PAGE_SIZE) as u64)
            .is_none(),
        "tail MADV_DONTFORK page must NOT be mapped in child"
    );

    // Verify COW write on surviving child page isolates parent data cleanly.
    child
        .handle_page_fault(PageFaultInfo {
            fault_addr: base_head + PAGE_SIZE as u64,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: true,
        })
        .unwrap();
    let (ch_h1_cow, _) = child.translate(base_head + PAGE_SIZE as u64).unwrap();
    assert_ne!(ch_h1_cow, ch_h1);
    unsafe {
        phys_write_u64(ch_h1_cow, arena.hhdm_offset, 0xDEAD_BEEF);
    }
    let (p_h1, _) = parent.translate(base_head + PAGE_SIZE as u64).unwrap();
    assert_eq!(unsafe { phys_read_u64(p_h1, arena.hhdm_offset) }, 0xAAAA_0001);

    drop(child);
    drop(parent);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

// =========================================================================
// 10. Stage 3 Desktop/Musl MM Parity Tests (MAP_SHARED_VALIDATE, MADV_DONTNEED,
//     PageCache Shared Private-mmap COW, and /proc/<pid>/maps Formatting)
// =========================================================================

#[test]
fn test_stage3_map_shared_validate_and_invalid_map_type() {
    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let proc_a = make_test_aspace(&arena, None);
    let proc_b = make_test_aspace(&arena, None);

    const MAP_SHARED_VALIDATE: MmapFlags = MmapFlags(0x03);

    // Invalid MAP_TYPE values (0x00, 0x04, 0x0f) must fail with EINVAL.
    for bad in [0x00u32, 0x04, 0x0f] {
        assert_eq!(
            proc_a.mmap(
                VirtAddr::ZERO,
                PAGE_SIZE,
                MmapProt::READ | MmapProt::WRITE,
                MmapFlags(bad | MmapFlags::ANONYMOUS.bits()),
                None,
                0,
            ),
            Err(Errno::EINVAL),
            "invalid MAP_TYPE {:#x} must fail with EINVAL",
            bad
        );
    }

    // `MAP_SHARED_VALIDATE | MAP_ANONYMOUS` must succeed and produce a shared VMA.
    let va_anon = proc_a
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags(MAP_SHARED_VALIDATE.bits() | MmapFlags::ANONYMOUS.bits()),
            None,
            0,
        )
        .unwrap();
    let vma_anon = proc_a
        .vma_snapshot()
        .into_iter()
        .find(|v| v.start == va_anon)
        .unwrap();
    assert!(vma_anon.is_shared());
    assert!(!vma_anon.is_private());
    assert!(vma_anon.flags.contains(MmapFlags::SHARED));
    assert!(!vma_anon.flags.contains(MmapFlags::PRIVATE));

    // `MAP_SHARED_VALIDATE` on a `MemfdFile`: shares physical frame across processes AND
    // enforces `F_SEAL_WRITE` accounting accurately!
    let mfd = MemfdFile::with_backend(
        "shared-validate",
        MFD_ALLOW_SEALING,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    )
    .unwrap();
    mfd.pwrite(0, b"VALIDATE").unwrap();
    let file_arc: Arc<dyn FileOps> = Arc::clone(&mfd) as Arc<dyn FileOps>;

    let va_a = proc_a
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MAP_SHARED_VALIDATE,
            Some(Arc::clone(&file_arc)),
            0,
        )
        .unwrap();
    assert_eq!(mfd.writable_shared_pages(), 1);
    assert_eq!(mfd.add_seals(F_SEAL_WRITE), Err(Errno::EBUSY));

    let va_b = proc_b
        .mmap(
            VirtAddr::ZERO,
            PAGE_SIZE,
            MmapProt::READ,
            MAP_SHARED_VALIDATE,
            Some(Arc::clone(&file_arc)),
            0,
        )
        .unwrap();
    for (p, va) in [(&proc_a, va_a), (&proc_b, va_b)] {
        p.handle_page_fault(PageFaultInfo {
            fault_addr: va,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    }
    let (pa_a, _) = proc_a.translate(va_a).unwrap();
    let (pa_b, _) = proc_b.translate(va_b).unwrap();
    assert_eq!(pa_a, pa_b, "MAP_SHARED_VALIDATE must share the exact physical frame");

    drop(proc_a);
    drop(proc_b);
    assert_eq!(mfd.writable_shared_pages(), 0);
    mfd.add_seals(F_SEAL_WRITE).unwrap();
    drop(file_arc);
    drop(mfd);

    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_stage3_madv_dontneed_zero_refault_4k_and_2m_thp() {
    let arena = TestBuddyArena::new(32 * 1024 * 1024);
    let aspace = make_test_aspace(&arena, None);

    // 1. 4 KiB anonymous VMA: write non-zero pattern across entire page -> MADV_DONTNEED ->
    //    verify immediately unmapped & frame reclaimed -> re-fault returns strictly all zeros!
    let va_4k = aspace
        .mmap(
            VirtAddr::new(0x0010_0000),
            2 * PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    for i in 0..2u64 {
        let pva = va_4k + i * PAGE_SIZE as u64;
        aspace
            .handle_page_fault(PageFaultInfo {
                fault_addr: pva,
                is_write: true,
                is_exec: false,
                is_user: true,
                is_present: false,
            })
            .unwrap();
        let (pa, _) = aspace.translate(pva).unwrap();
        let slice = unsafe {
            core::slice::from_raw_parts_mut(pa.to_virt(arena.hhdm_offset).as_mut_ptr::<u8>(), PAGE_SIZE)
        };
        slice.fill(0xA5 + i as u8);
    }

    aspace.madvise(va_4k, PAGE_SIZE, madv::MADV_DONTNEED).unwrap();
    assert!(aspace.translate(va_4k).is_none(), "page 0 must be unmapped immediately");
    assert!(aspace.translate(va_4k + PAGE_SIZE as u64).is_some(), "page 1 must stay mapped");

    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_4k,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (pa0_new, _) = aspace.translate(va_4k).unwrap();
    let slice0 = unsafe {
        core::slice::from_raw_parts(pa0_new.to_virt(arena.hhdm_offset).as_ptr::<u8>(), PAGE_SIZE)
    };
    assert!(
        slice0.iter().all(|&b| b == 0),
        "re-fault after MADV_DONTNEED on 4 KiB anon VMA must return all-zero page"
    );
    let (pa1, _) = aspace.translate(va_4k + PAGE_SIZE as u64).unwrap();
    let slice1 = unsafe {
        core::slice::from_raw_parts(pa1.to_virt(arena.hhdm_offset).as_ptr::<u8>(), PAGE_SIZE)
    };
    assert!(slice1.iter().all(|&b| b == 0xA6), "adjacent page 1 must remain untouched");

    // 2. 2 MiB THP anonymous VMA — partial 4 KiB MADV_DONTNEED (musl mallocng hot pattern):
    //    THP splits cleanly, target 4 KiB page discards & zero-refaults, neighbors stay intact!
    let va_thp_partial = aspace
        .mmap(
            VirtAddr::new(0x0040_0000),
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_thp_partial,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 1);
    let (thp_pa, _) = aspace.translate(va_thp_partial).unwrap();
    unsafe {
        phys_write_u64(thp_pa, arena.hhdm_offset, 0x1111_1111);
        let p1_slice = core::slice::from_raw_parts_mut(
            (thp_pa + PAGE_SIZE as u64)
                .to_virt(arena.hhdm_offset)
                .as_mut_ptr::<u8>(),
            PAGE_SIZE,
        );
        p1_slice.fill(0xCC);
        phys_write_u64(thp_pa + (2 * PAGE_SIZE) as u64, arena.hhdm_offset, 0x2222_2222);
    }

    aspace
        .madvise(va_thp_partial + PAGE_SIZE as u64, PAGE_SIZE, madv::MADV_DONTNEED)
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 0);
    assert!(aspace.translate(va_thp_partial + PAGE_SIZE as u64).is_none());
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_thp_partial + PAGE_SIZE as u64,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    let (p1_zero_pa, _) = aspace.translate(va_thp_partial + PAGE_SIZE as u64).unwrap();
    let p1_zero_slice = unsafe {
        core::slice::from_raw_parts(p1_zero_pa.to_virt(arena.hhdm_offset).as_ptr::<u8>(), PAGE_SIZE)
    };
    assert!(
        p1_zero_slice.iter().all(|&b| b == 0),
        "partial THP MADV_DONTNEED page must re-fault strictly zeroed"
    );
    let (p0_keep, _) = aspace.translate(va_thp_partial).unwrap();
    let (p2_keep, _) = aspace.translate(va_thp_partial + (2 * PAGE_SIZE) as u64).unwrap();
    assert_eq!(unsafe { phys_read_u64(p0_keep, arena.hhdm_offset) }, 0x1111_1111);
    assert_eq!(unsafe { phys_read_u64(p2_keep, arena.hhdm_offset) }, 0x2222_2222);

    // 3. 2 MiB THP anonymous VMA — full 2 MiB MADV_DONTNEED discards whole huge page &
    //    re-faults a fresh zeroed 2 MiB THP!
    let va_thp_full = aspace
        .mmap(
            VirtAddr::new(0x0080_0000),
            HUGE_PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
            None,
            0,
        )
        .unwrap();
    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_thp_full,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 1);
    let (full_pa, _) = aspace.translate(va_thp_full).unwrap();
    unsafe {
        phys_write_u64(full_pa, arena.hhdm_offset, 0xDEAD_C0DE);
        phys_write_u64(
            full_pa + (HUGE_PAGE_SIZE - 8) as u64,
            arena.hhdm_offset,
            0xCAFE_BABE,
        );
    }

    aspace
        .madvise(va_thp_full, HUGE_PAGE_SIZE, madv::MADV_DONTNEED)
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 0);
    assert!(aspace.translate(va_thp_full).is_none());

    aspace
        .handle_page_fault(PageFaultInfo {
            fault_addr: va_thp_full,
            is_write: false,
            is_exec: false,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    assert_eq!(aspace.mapped_huge_count(), 1);
    let (full_pa_zero, full_flags) = aspace.translate(va_thp_full).unwrap();
    assert!(full_flags.contains(PageFlags::HUGE));
    unsafe {
        assert_eq!(phys_read_u64(full_pa_zero, arena.hhdm_offset), 0);
        assert_eq!(
            phys_read_u64(full_pa_zero + (HUGE_PAGE_SIZE - 8) as u64, arena.hhdm_offset),
            0
        );
    }

    drop(aspace);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}

#[test]
fn test_stage3_shared_page_cache_private_file_mmap_cow_and_format_maps() {
    struct CachedSharedLibFile {
        inode: u64,
        cache: Arc<PageCache>,
    }

    impl FileOps for CachedSharedLibFile {
        fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
            Err(Errno::ENOSYS)
        }
        fn write(&self, _buf: &[u8]) -> SysResult<usize> {
            Err(Errno::EACCES)
        }
        fn stat(&self) -> SysResult<r20_core::vfs_iface::KStat> {
            let mut st = r20_core::vfs_iface::KStat::default();
            st.st_ino = self.inode;
            st.st_size = (2 * PAGE_SIZE) as i64;
            Ok(st)
        }
        fn mmap_frame(&self, page_index: u64) -> SysResult<r20_core::mm_iface::FrameRef> {
            self.cache.get_or_load(self.inode, page_index, |buf| {
                let tag = (0x50u8).wrapping_add(page_index as u8);
                buf.fill(tag);
                buf[0..8].copy_from_slice(&(0x1122_3344_0000_0000u64 | page_index).to_le_bytes());
                Ok(PAGE_SIZE)
            })
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    let arena = TestBuddyArena::new(16 * 1024 * 1024);
    let cache = Arc::new(PageCache::with_backend(
        16,
        Arc::clone(&arena.buddy) as Arc<dyn FrameAllocatorOps>,
        arena.hhdm_offset,
    ));
    let shlib: Arc<dyn FileOps> = Arc::new(CachedSharedLibFile {
        inode: 4242,
        cache: Arc::clone(&cache),
    });

    let proc_a = make_test_aspace(&arena, None);
    let proc_b = make_test_aspace(&arena, None);

    // Map shared library `.text` (RX, MAP_PRIVATE) and `.data` (RW, MAP_PRIVATE) into 2 processes.
    let a_text = proc_a
        .mmap(
            VirtAddr::new(0x0040_0000),
            PAGE_SIZE,
            MmapProt::READ | MmapProt::EXEC,
            MmapFlags::PRIVATE | MmapFlags::FIXED,
            Some(Arc::clone(&shlib)),
            0,
        )
        .unwrap();
    let a_data = proc_a
        .mmap(
            VirtAddr::new(0x0040_1000),
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::FIXED,
            Some(Arc::clone(&shlib)),
            PAGE_SIZE as u64,
        )
        .unwrap();
    let b_text = proc_b
        .mmap(
            VirtAddr::new(0x0050_0000),
            PAGE_SIZE,
            MmapProt::READ | MmapProt::EXEC,
            MmapFlags::PRIVATE | MmapFlags::FIXED,
            Some(Arc::clone(&shlib)),
            0,
        )
        .unwrap();
    let b_data = proc_b
        .mmap(
            VirtAddr::new(0x0050_1000),
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::FIXED,
            Some(Arc::clone(&shlib)),
            PAGE_SIZE as u64,
        )
        .unwrap();

    // Fault `.text` (exec) and `.data` (read) in BOTH processes -> ZERO duplicate physical frames!
    for (p, va, is_exec) in [
        (&proc_a, a_text, true),
        (&proc_a, a_data, false),
        (&proc_b, b_text, true),
        (&proc_b, b_data, false),
    ] {
        p.handle_page_fault(PageFaultInfo {
            fault_addr: va,
            is_write: false,
            is_exec,
            is_user: true,
            is_present: false,
        })
        .unwrap();
    }

    let (pa_a_text, f_a_text) = proc_a.translate(a_text).unwrap();
    let (pa_b_text, f_b_text) = proc_b.translate(b_text).unwrap();
    assert_eq!(pa_a_text, pa_b_text, "MAP_PRIVATE .text MUST share PageCache frame across processes");
    assert!(f_a_text.contains(PageFlags::EXEC | PageFlags::COW) && !f_a_text.contains(PageFlags::WRITE));
    assert!(f_b_text.contains(PageFlags::EXEC | PageFlags::COW) && !f_b_text.contains(PageFlags::WRITE));
    assert_eq!(arena.buddy.ref_count(pa_a_text), 3); // PageCache + proc_a + proc_b

    let (pa_a_data, f_a_data) = proc_a.translate(a_data).unwrap();
    let (pa_b_data, f_b_data) = proc_b.translate(b_data).unwrap();
    assert_eq!(pa_a_data, pa_b_data, "MAP_PRIVATE .data read-fault MUST share PageCache frame as COW");
    assert!(f_a_data.contains(PageFlags::COW) && !f_a_data.contains(PageFlags::WRITE));
    assert!(f_b_data.contains(PageFlags::COW) && !f_b_data.contains(PageFlags::WRITE));
    assert_eq!(arena.buddy.ref_count(pa_a_data), 3);

    // Fork `proc_a` -> `child_a` continues sharing the exact same cached frames (refcount == 4)!
    let child_a = proc_a.clone_cow().unwrap();
    let (pa_ca_text, _) = child_a.translate(a_text).unwrap();
    let (pa_ca_data, _) = child_a.translate(a_data).unwrap();
    assert_eq!(pa_ca_text, pa_a_text);
    assert_eq!(pa_ca_data, pa_a_data);
    assert_eq!(arena.buddy.ref_count(pa_a_text), 4);
    assert_eq!(arena.buddy.ref_count(pa_a_data), 4);

    // `proc_b` writes to `.data` -> triggers COW copy; PageCache, `proc_a`, and `child_a` stay intact!
    proc_b
        .handle_page_fault(PageFaultInfo {
            fault_addr: b_data,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: true,
        })
        .unwrap();
    let (pa_b_data_cow, f_b_data_cow) = proc_b.translate(b_data).unwrap();
    assert_ne!(pa_b_data_cow, pa_a_data);
    assert!(f_b_data_cow.contains(PageFlags::WRITE) && !f_b_data_cow.contains(PageFlags::COW));
    assert_eq!(
        unsafe { phys_read_u64(pa_b_data_cow, arena.hhdm_offset) },
        0x1122_3344_0000_0001
    );
    unsafe {
        phys_write_u64(pa_b_data_cow, arena.hhdm_offset, 0x9988_7766_5544_3322);
    }
    assert_eq!(
        unsafe { phys_read_u64(pa_a_data, arena.hhdm_offset) },
        0x1122_3344_0000_0001,
        "COW write in proc_b must NOT corrupt PageCache or proc_a"
    );
    assert_eq!(arena.buddy.ref_count(pa_a_data), 3); // PageCache + proc_a + child_a

    // Verify `AddressSpace::format_maps()` / `VmaTree::format_maps()` Linux `/proc/<pid>/maps` text!
    let brk0 = proc_a.brk(VirtAddr::ZERO).unwrap();
    let _ = proc_a.brk(brk0 + PAGE_SIZE as u64).unwrap();
    let _ = proc_a
        .mmap(
            VirtAddr::new(0x0080_0000),
            PAGE_SIZE,
            MmapProt::READ | MmapProt::WRITE,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED | MmapFlags::STACK,
            None,
            0,
        )
        .unwrap();
    let _ = proc_a.map_vdso(&[0x90u8; 64], PhysAddr::new(0x0002_0000)).unwrap();

    let maps = proc_a.format_maps();
    let proc_a_dyn: Arc<dyn AddressSpaceOps> = Arc::clone(&proc_a) as Arc<dyn AddressSpaceOps>;
    assert_eq!(proc_a_dyn.format_maps(), maps);
    proc_a.mark_active_on_cpu(3);
    assert_ne!(proc_a.active_cpu_mask() & (1 << 3), 0);
    proc_a_dyn.deactivate_on_cpu(3);
    assert_eq!(proc_a.active_cpu_mask() & (1 << 3), 0);
    drop(proc_a_dyn);

    assert!(maps.contains("00400000-00401000 r-xp 00000000 00:00 0\n"), "maps:\n{}", maps);
    assert!(maps.contains("00401000-00402000 rw-p 00001000 00:00 0\n"), "maps:\n{}", maps);
    assert!(maps.contains("[stack]\n"), "maps:\n{}", maps);
    assert!(maps.contains("[heap]\n"), "maps:\n{}", maps);
    assert!(maps.contains("[vvar]\n"), "maps:\n{}", maps);
    assert!(maps.contains("[vdso]\n"), "maps:\n{}", maps);

    drop(child_a);
    drop(proc_a);
    drop(proc_b);
    drop(shlib);
    cache.invalidate_inode(4242);
    drop(cache);
    arena.buddy.drain_all_magazines();
    assert_eq!(arena.buddy.stats().used_4k, 0);
}
