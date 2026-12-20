//! DMA memory allocation and physical-to-virtual translation helpers.
//!
//! Uses `KernelServices::frame_alloc()` + `hhdm_offset` when running inside the
//! kernel, and falls back to page-aligned heap allocations (`PA == VA`) when
//! running standalone host unit tests without a registered frame allocator.

use alloc::alloc::{alloc_zeroed, dealloc, Layout};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr::NonNull;

use r20_core::addr::{checked_align_up, PhysAddr, VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{FrameOrder, FrameRef};
use r20_core::services::KernelServices;

/// Return the current higher-half direct-map offset (0 in identity-mapped/host test mode).
#[inline]
pub fn hhdm_offset() -> u64 {
    if let Some(hal) = KernelServices::hal() {
        let off = hal.hhdm_offset();
        if off != 0 {
            return off;
        }
    }
    if let Some(bi) = KernelServices::boot_info() {
        return bi.hhdm_offset;
    }
    0
}

/// Translate a physical RAM address to a kernel-accessible virtual address.
#[inline]
pub fn phys_to_virt(pa: PhysAddr) -> VirtAddr {
    pa.to_virt(hhdm_offset())
}

/// Translate a physical MMIO address to an uncached kernel-accessible virtual address.
///
/// On LoongArch64 with DMW1 cached HHDM (`0x9000_0000_0000_0000`), device MMIO registers
/// (PCIe ECAM, VirtIO-PCI BARs) must be accessed via uncached DMW0 (`0x8000_0000_0000_0000`).
#[inline]
pub fn mmio_phys_to_virt(pa: PhysAddr) -> VirtAddr {
    let hhdm = hhdm_offset();
    #[cfg(target_arch = "loongarch64")]
    if hhdm == 0x9000_0000_0000_0000 {
        return VirtAddr::new(0x8000_0000_0000_0000 | (pa.as_u64() & 0x0000_FFFF_FFFF_FFFF));
    }
    pa.to_virt(hhdm)
}

/// Translate a kernel direct-map virtual address to a physical address.
#[inline]
pub fn virt_to_phys(va: VirtAddr) -> PhysAddr {
    va.to_phys(hhdm_offset())
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DmaBacking {
    FrameAlloc,
    HeapFallback,
}

/// Physically contiguous, page-aligned DMA buffer suitable for VirtIO rings and device I/O.
pub struct DmaBuffer {
    ptr: NonNull<u8>,
    pa: PhysAddr,
    len: usize,
    pages: usize,
    backing: DmaBacking,
}

// SAFETY: DmaBuffer owns its backing physical/heap allocation exclusively until dropped.
unsafe impl Send for DmaBuffer {}
unsafe impl Sync for DmaBuffer {}

impl DmaBuffer {
    /// Allocate a zero-initialized, page-aligned, physically contiguous DMA buffer
    /// covering at least `len` bytes.
    pub fn alloc_zeroed(len: usize) -> SysResult<Self> {
        let aligned_len = checked_align_up(len.max(1), PAGE_SIZE).ok_or(Errno::ENOMEM)?;
        let pages = aligned_len / PAGE_SIZE;

        if let Some(fa) = KernelServices::frame_alloc() {
            let pa = fa.alloc_contiguous(pages)?;
            let va = phys_to_virt(pa);
            let ptr = NonNull::new(va.as_mut_ptr::<u8>()).ok_or(Errno::ENOMEM)?;
            // SAFETY: `alloc_contiguous(pages)` returned `pages * PAGE_SIZE` valid mapped bytes.
            unsafe {
                core::ptr::write_bytes(ptr.as_ptr(), 0, aligned_len);
            }
            return Ok(Self {
                ptr,
                pa,
                len: aligned_len,
                pages,
                backing: DmaBacking::FrameAlloc,
            });
        }

        // Host unit test or early-boot heap fallback.
        let layout = Layout::from_size_align(aligned_len, PAGE_SIZE).map_err(|_| Errno::EINVAL)?;
        // SAFETY: `aligned_len > 0` and `PAGE_SIZE` is a valid power-of-two alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(Errno::ENOMEM)?;
        let pa = virt_to_phys(VirtAddr::from_ptr(ptr.as_ptr()));
        Ok(Self {
            ptr,
            pa,
            len: aligned_len,
            pages,
            backing: DmaBacking::HeapFallback,
        })
    }

    #[inline]
    pub fn pa(&self) -> PhysAddr {
        self.pa
    }

    #[inline]
    pub fn pa_at(&self, offset: usize) -> PhysAddr {
        debug_assert!(offset <= self.len);
        self.pa.offset(offset as u64)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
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
    pub fn pages(&self) -> usize {
        self.pages
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` initialized bytes for lifetime of `&self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to the buffer.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Return a mutable slice over `[offset..offset + size]` using interior pointer access.
    ///
    /// # Safety
    /// Caller must ensure no overlapping references exist to `[offset..offset + size]`.
    #[inline]
    pub unsafe fn subslice_mut_unchecked(&self, offset: usize, size: usize) -> &mut [u8] {
        debug_assert!(offset.saturating_add(size) <= self.len);
        core::slice::from_raw_parts_mut(self.ptr.as_ptr().add(offset), size)
    }
}

impl Drop for DmaBuffer {
    fn drop(&mut self) {
        match self.backing {
            DmaBacking::FrameAlloc => {
                if let Some(fa) = KernelServices::frame_alloc() {
                    fa.free_contiguous(self.pa, self.pages);
                }
            }
            DmaBacking::HeapFallback => {
                if let Ok(layout) = Layout::from_size_align(self.len, PAGE_SIZE) {
                    // SAFETY: Allocated by `alloc_zeroed` with the same layout.
                    unsafe { dealloc(self.ptr.as_ptr(), layout) };
                }
            }
        }
    }
}

/// Page-aligned 4 KiB heap page used as host-test fallback for `BackingPage`.
#[repr(align(4096))]
struct HeapPage([u8; PAGE_SIZE]);

/// A single 4 KiB zero-initialized physical page suitable for both `FileOps::mmap_frame`
/// and scatter-gather DMA (e.g., VirtIO-GPU `RESOURCE_ATTACH_BACKING`).
#[derive(Clone)]
pub struct BackingPage {
    frame: FrameRef,
    va: VirtAddr,
    // Keeps heap fallback alive as long as the page or its clones exist.
    _heap_keepalive: Option<Arc<HeapPage>>,
}

// SAFETY: BackingPage holds a thread-safe refcounted frame or Arc<HeapPage>.
unsafe impl Send for BackingPage {}
unsafe impl Sync for BackingPage {}

impl BackingPage {
    pub fn alloc_zeroed() -> SysResult<Self> {
        if let Some(fa) = KernelServices::frame_alloc() {
            let frame = fa.alloc_4k_zeroed()?;
            let va = phys_to_virt(frame.pa());
            return Ok(Self {
                frame,
                va,
                _heap_keepalive: None,
            });
        }

        // Heap-backed page-aligned fallback for host unit tests.
        let layout = Layout::from_size_align(PAGE_SIZE, PAGE_SIZE).map_err(|_| Errno::EINVAL)?;
        // Allocate directly on the heap via `Box` inside `Arc` without blowing stack.
        let raw = unsafe { alloc_zeroed(layout) as *mut HeapPage };
        if raw.is_null() {
            return Err(Errno::ENOMEM);
        }
        let boxed = unsafe { alloc::boxed::Box::from_raw(raw) };
        let arc: Arc<HeapPage> = Arc::from(boxed);
        let ptr = arc.0.as_ptr() as *mut u8;
        let va = VirtAddr::from_ptr(ptr);
        let pa = virt_to_phys(va);
        let frame = FrameRef::from_raw_unmanaged(pa, FrameOrder::Page4K);
        Ok(Self {
            frame,
            va,
            _heap_keepalive: Some(arc),
        })
    }

    #[inline]
    pub fn pa(&self) -> PhysAddr {
        self.frame.pa()
    }

    #[inline]
    pub fn va(&self) -> VirtAddr {
        self.va
    }

    #[inline]
    pub fn frame_ref(&self) -> FrameRef {
        self.frame.clone()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.va.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.va.as_mut_ptr()
    }

    /// Copy bytes out of this page starting at `offset`.
    pub fn read_at(&self, offset: usize, dst: &mut [u8]) -> usize {
        if offset >= PAGE_SIZE {
            return 0;
        }
        let n = dst.len().min(PAGE_SIZE - offset);
        unsafe {
            core::ptr::copy_nonoverlapping(self.as_ptr().add(offset), dst.as_mut_ptr(), n);
        }
        n
    }

    /// Copy bytes into this page starting at `offset`.
    pub fn write_at(&self, offset: usize, src: &[u8]) -> usize {
        if offset >= PAGE_SIZE {
            return 0;
        }
        let n = src.len().min(PAGE_SIZE - offset);
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), self.as_mut_ptr().add(offset), n);
        }
        n
    }
}

/// Allocate `num_pages` zero-initialized 4 KiB [`BackingPage`]s.
pub fn alloc_backing_pages(num_pages: usize) -> SysResult<Vec<BackingPage>> {
    let mut pages = Vec::with_capacity(num_pages);
    for _ in 0..num_pages {
        pages.push(BackingPage::alloc_zeroed()?);
    }
    Ok(pages)
}
