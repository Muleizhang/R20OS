//! R20 memory management subsystem:
//! - Multi-order Buddy physical frame allocator (`0..=10`, 4 KiB & 2 MiB THP) with Per-CPU
//!   order-0 magazine caches and atomic refcounts ([`buddy`])
//! - Per-CPU magazine Slab allocator (`16 B .. 8 KiB`) and `GlobalAlloc`-compatible
//!   [`R20Allocator`] ([`slab`])
//! - `BTreeMap`-backed interval-tree VMA manager ([`vma`])
//! - Per-process [`AddressSpace`] with demand paging, 2 MiB THP + automatic split/demote,
//!   COW `fork`, `mremap`/`brk`/`madvise`, and batched SMP TLB shootdown ([`aspace`])
//! - Sharded `(InodeId, page_idx)` unified Page Cache returning zero-copy `FrameRef`s ([`page_cache`])
//! - Linux `memfd_create` with `F_ADD_SEALS` / `F_GET_SEALS` enforcement ([`memfd`])

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod aspace;
pub mod buddy;
pub mod memfd;
pub mod page_cache;
pub mod slab;
pub mod vma;

#[cfg(test)]
mod tests;

use alloc::sync::Arc;

use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{BootInfo, PageFaultInfo};
use r20_core::mm_iface::{AddressSpaceOps, FrameAllocatorOps};
use r20_core::services::KernelServices;

pub use aspace::{
    default_mmap_base_for_arch, user_va_max_for_arch, AddressSpace, PageTableFactory,
    RemoteTlbFlushFn, ThpPolicy, ThpStats, TlbBatch, TlbStats, DEFAULT_BRK_BASE, DEFAULT_MMAP_BASE,
    MREMAP_DONTUNMAP, MREMAP_FIXED, MREMAP_MAYMOVE, USER_VA_MAX, USER_VA_MAX_39BIT,
    USER_VA_MAX_48BIT, USER_VA_MIN,
};
pub use buddy::{
    global_buddy, is_2m_frame_exclusive, split_2m_frame_ref, BuddyAllocator, MagazineStats,
    MAGAZINE_BATCH, MAGAZINE_CAP, MAX_ORDER, ORDER_2M,
};
pub use memfd::{
    memfd_create, MemfdFile, F_ADD_SEALS, F_GET_SEALS, F_SEAL_FUTURE_WRITE, F_SEAL_GROW,
    F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_WRITE, MFD_ALLOW_SEALING, MFD_CLOEXEC, MFD_HUGETLB,
};
pub use page_cache::{
    global_page_cache, PageCache, PageCacheStats, DEFAULT_PAGE_CACHE_MAX_PAGES, PAGE_CACHE_SHARDS,
};
pub use slab::{
    global_allocator, size_class_for_layout, R20Allocator, SlabAllocator, SlabStats,
    NUM_SIZE_CLASSES, SIZE_CLASSES,
};
pub use vma::{madv, AccessAdvice, HugePageAdvice, Vma, VmaAdvice, VmaTree};

/// Global page fault trampoline registered with `KernelServices::register_page_fault_handler`.
/// Forwards architecture page faults directly to the currently scheduled task's [`AddressSpace`].
fn dispatch_page_fault(info: PageFaultInfo) -> SysResult<()> {
    let sched = KernelServices::sched().ok_or(Errno::EFAULT)?;
    let aspace = sched.current_address_space().ok_or(Errno::EFAULT)?;
    aspace.handle_page_fault(info)
}

/// Factory function registered with `KernelServices::register_address_space_factory`.
fn create_address_space() -> SysResult<Arc<dyn AddressSpaceOps>> {
    Ok(AddressSpace::new()?)
}

/// Initialize the physical frame allocator, kernel slab heap, unified page cache, and global
/// page fault handler from architecture boot metadata.
pub fn init(boot_info: &BootInfo) {
    match buddy::init_global(boot_info) {
        Ok(()) => {
            let buddy = buddy::global_buddy();
            KernelServices::register_frame_alloc(buddy);
            KernelServices::register_address_space_factory(create_address_space);
            slab::init_global(buddy);
            page_cache::init_global(boot_info.hhdm_offset);
            KernelServices::register_page_fault_handler(dispatch_page_fault);

            let stats = buddy.stats();
            r20_core::kinfo!(
                "r20-mm: Buddy+Slab initialized: {} MiB usable ({} x 4K, {} x 2M huge, hhdm={:#x})",
                (stats.total_4k * r20_core::addr::PAGE_SIZE) / (1024 * 1024),
                stats.total_4k,
                stats.free_2m,
                boot_info.hhdm_offset,
            );
        }
        Err(e) => {
            r20_core::kerror!("r20-mm: failed to initialize Buddy allocator: {}", e);
        }
    }
}
