//! Refcounted 4 KiB physical/virtual page backing for zero-copy `tmpfs`, `mmap`, and `Pipe`/`splice`.
//!
//! When running in the kernel with a registered [`FrameAllocatorOps`] and HAL HHDM mapping, pages
//! are allocated directly from the physical buddy allocator as [`FrameRef`] handles and accessed
//! through `hhdm_offset`. When running in standalone host unit tests without a live physical HHDM,
//! pages are backed by 4 KiB-aligned heap allocations wrapped in genuine refcounted [`FrameRef`]
//! handles so `mmap_frame`, `Pipe`, `splice`, and `sendfile` execute the exact same zero-copy paths.

use alloc::alloc::{alloc_zeroed, dealloc, Layout};
use alloc::collections::BTreeMap;
use core::slice;

use r20_core::addr::{PhysAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{FrameOrder, FrameRef};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, SpinLock};

/// Refcount table for heap-allocated fallback `FrameRef`s (only used when no live HHDM physical
/// frame allocator is active, e.g. standalone host tests).
static HEAP_FRAME_REFS: SpinLock<BTreeMap<u64, usize>> =
    SpinLock::with_rank(BTreeMap::new(), LockRank::FrameAlloc);

const PAGE_LAYOUT: Layout = match Layout::from_size_align(PAGE_SIZE, PAGE_SIZE) {
    Ok(l) => l,
    Err(_) => panic!("invalid PAGE_SIZE layout"),
};

fn heap_frame_clone(pa: PhysAddr, _order: FrameOrder) {
    let mut map = HEAP_FRAME_REFS.lock();
    if let Some(rc) = map.get_mut(&pa.as_u64()) {
        *rc = rc.saturating_add(1);
    }
}

fn heap_frame_drop(pa: PhysAddr, _order: FrameOrder) {
    let should_free = {
        let mut map = HEAP_FRAME_REFS.lock();
        match map.get_mut(&pa.as_u64()) {
            Some(rc) if *rc > 1 => {
                *rc -= 1;
                false
            }
            Some(_) => {
                map.remove(&pa.as_u64());
                true
            }
            None => false,
        }
    };
    if should_free {
        // SAFETY: `pa` was allocated by `alloc_zeroed(PAGE_LAYOUT)` in `alloc_heap_frame`.
        unsafe {
            dealloc(pa.as_u64() as *mut u8, PAGE_LAYOUT);
        }
    }
}

/// Allocate a zeroed 4 KiB heap-backed `FrameRef` (used when `FrameAllocatorOps` is unavailable).
fn alloc_heap_frame() -> SysResult<FrameRef> {
    // SAFETY: `PAGE_LAYOUT` has non-zero size (4096) and power-of-two alignment (4096).
    let ptr = unsafe { alloc_zeroed(PAGE_LAYOUT) };
    if ptr.is_null() {
        return Err(Errno::ENOMEM);
    }
    let addr = ptr as usize as u64;
    HEAP_FRAME_REFS.lock().insert(addr, 1);
    Ok(FrameRef::new(
        PhysAddr::new(addr),
        FrameOrder::Page4K,
        heap_frame_clone,
        heap_frame_drop,
    ))
}

#[cfg(not(target_os = "none"))]
#[inline]
fn is_heap_frame(pa: PhysAddr) -> bool {
    HEAP_FRAME_REFS.lock().contains_key(&pa.as_u64())
}

#[inline]
fn use_kernel_frame_alloc() -> bool {
    if KernelServices::frame_alloc().is_none() {
        return false;
    }
    // On bare-metal targets, physical frames are always directly reachable via HHDM.
    // On host tests, only dereference external `FrameAllocatorOps` frames when a HAL is also
    // registered with a real mapping; otherwise use our host-dereferenceable heap frames.
    cfg!(target_os = "none") || KernelServices::hal().is_some()
}

/// Allocate a zeroed 4 KiB refcounted [`FrameRef`].
pub fn alloc_page_frame() -> SysResult<FrameRef> {
    if use_kernel_frame_alloc() {
        if let Some(fa) = KernelServices::frame_alloc() {
            return fa.alloc_4k_zeroed();
        }
    }
    alloc_heap_frame()
}

/// Allocate an unzeroed 4 KiB refcounted [`FrameRef`] when the caller immediately overwrites all
/// `PAGE_SIZE` bytes (eliminates redundant 4 KiB `memset(0)` on full-page ext4/mmap loads).
pub fn alloc_page_frame_unzeroed() -> SysResult<FrameRef> {
    if use_kernel_frame_alloc() {
        if let Some(fa) = KernelServices::frame_alloc() {
            return fa.alloc_4k();
        }
    }
    alloc_heap_frame()
}

/// Return the kernel virtual pointer corresponding to a 4 KiB [`FrameRef`].
///
/// Returns `None` if the frame is unmanaged/invalid or cannot be safely mapped on this target.
#[inline]
pub fn frame_virt_ptr(frame: &FrameRef) -> Option<*mut u8> {
    let pa = frame.pa();
    if pa.is_null() {
        return None;
    }
    // On bare-metal kernel targets (`target_os = "none"`), physical frames are always backed by
    // the kernel buddy allocator via HHDM — skip `HEAP_FRAME_REFS.lock()` completely!
    #[cfg(target_os = "none")]
    {
        let hhdm = KernelServices::hal()
            .map(|h| h.hhdm_offset())
            .or_else(|| KernelServices::boot_info().map(|b| b.hhdm_offset))
            .unwrap_or(0);
        return Some(pa.to_virt(hhdm).as_u64() as usize as *mut u8);
    }
    #[cfg(not(target_os = "none"))]
    {
        if is_heap_frame(pa) {
            return Some(pa.as_u64() as usize as *mut u8);
        }
        if let Some(hal) = KernelServices::hal() {
            return Some(pa.to_virt(hal.hhdm_offset()).as_u64() as usize as *mut u8);
        }
        None
    }
}

/// Read bytes from `frame` at `[offset..offset + dst.len()]`.
pub fn read_frame_bytes(frame: &FrameRef, offset: usize, dst: &mut [u8]) -> SysResult<usize> {
    if offset >= PAGE_SIZE {
        return Ok(0);
    }
    let ptr = frame_virt_ptr(frame).ok_or(Errno::EIO)?;
    let n = dst.len().min(PAGE_SIZE - offset);
    // SAFETY: `frame` is a live 4 KiB allocation held by `&FrameRef`, and `offset + n <= PAGE_SIZE`.
    let src = unsafe { slice::from_raw_parts(ptr.add(offset), n) };
    dst[..n].copy_from_slice(src);
    Ok(n)
}

/// Write bytes into `frame` at `[offset..offset + src.len()]`.
///
/// Caller must ensure exclusive write access (e.g. holding the owning inode or pipe lock).
pub fn write_frame_bytes(frame: &FrameRef, offset: usize, src: &[u8]) -> SysResult<usize> {
    if offset >= PAGE_SIZE {
        return Ok(0);
    }
    let ptr = frame_virt_ptr(frame).ok_or(Errno::EIO)?;
    let n = src.len().min(PAGE_SIZE - offset);
    // SAFETY: `frame` is a live 4 KiB allocation and caller synchronizes mutation.
    let dst = unsafe { slice::from_raw_parts_mut(ptr.add(offset), n) };
    dst.copy_from_slice(&src[..n]);
    Ok(n)
}

/// Zero bytes in `frame` at `[offset..offset + len]`.
pub fn zero_frame_bytes(frame: &FrameRef, offset: usize, len: usize) -> SysResult<()> {
    if offset >= PAGE_SIZE || len == 0 {
        return Ok(());
    }
    let ptr = frame_virt_ptr(frame).ok_or(Errno::EIO)?;
    let n = len.min(PAGE_SIZE - offset);
    // SAFETY: `frame` is a live 4 KiB allocation and caller synchronizes mutation.
    let dst = unsafe { slice::from_raw_parts_mut(ptr.add(offset), n) };
    dst.fill(0);
    Ok(())
}

/// Current number of live heap-backed fallback frames (useful for leak checks in unit tests).
pub fn heap_frame_count() -> usize {
    HEAP_FRAME_REFS.lock().len()
}

/// Return true if heap-backed fallback frame `pa` still has a positive refcount.
pub fn is_heap_frame_live(pa: PhysAddr) -> bool {
    HEAP_FRAME_REFS.lock().contains_key(&pa.as_u64())
}
