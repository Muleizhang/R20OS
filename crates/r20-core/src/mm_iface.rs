//! Memory management interface traits and refcounted physical frame handles.

use alloc::sync::Arc;
use core::mem::ManuallyDrop;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use crate::addr::{PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE};
use crate::errno::{Errno, SysResult};
use crate::hal::PageFaultInfo;
use crate::vfs_iface::FileOps;

/// Physical frame granularity supported by the buddy/frame allocator.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum FrameOrder {
    /// Standard 4 KiB page (order 0).
    Page4K = 0,
    /// 2 MiB huge page (order 9 = 512 x 4 KiB).
    Page2M = 9,
}

impl FrameOrder {
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::Page4K => PAGE_SIZE,
            Self::Page2M => HUGE_PAGE_SIZE,
        }
    }

    #[inline]
    pub const fn page_count_4k(self) -> usize {
        match self {
            Self::Page4K => 1,
            Self::Page2M => 512,
        }
    }
}

/// Refcounted physical frame handle (4 KiB or 2 MiB) with zero heap overhead.
///
/// Cloning invokes `clone_fn` to increment the physical frame's reference count; dropping
/// invokes `drop_fn` to decrement the reference count and return the frame to the allocator
/// when the count reaches zero.
pub struct FrameRef {
    pa: PhysAddr,
    order: FrameOrder,
    clone_fn: Option<fn(PhysAddr, FrameOrder)>,
    drop_fn: Option<fn(PhysAddr, FrameOrder)>,
}

// SAFETY: Physical frame handles refer to globally managed physical pages via atomic refcounts.
unsafe impl Send for FrameRef {}
unsafe impl Sync for FrameRef {}

impl FrameRef {
    /// Create a refcounted frame handle managed by custom `clone_fn` / `drop_fn` hooks.
    #[inline]
    pub const fn new(
        pa: PhysAddr,
        order: FrameOrder,
        clone_fn: fn(PhysAddr, FrameOrder),
        drop_fn: fn(PhysAddr, FrameOrder),
    ) -> Self {
        Self {
            pa,
            order,
            clone_fn: Some(clone_fn),
            drop_fn: Some(drop_fn),
        }
    }

    /// Create a non-owning/unmanaged frame handle (for tests or statically reserved frames).
    #[inline]
    pub const fn from_raw_unmanaged(pa: PhysAddr, order: FrameOrder) -> Self {
        Self {
            pa,
            order,
            clone_fn: None,
            drop_fn: None,
        }
    }

    #[inline]
    pub const fn pa(&self) -> PhysAddr {
        self.pa
    }

    #[inline]
    pub const fn order(&self) -> FrameOrder {
        self.order
    }

    #[inline]
    pub const fn size(&self) -> usize {
        self.order.size_bytes()
    }

    #[inline]
    pub const fn is_huge(&self) -> bool {
        matches!(self.order, FrameOrder::Page2M)
    }

    /// Consume the handle without decrementing the reference count, returning its physical address.
    #[inline]
    pub fn into_raw(self) -> PhysAddr {
        let me = ManuallyDrop::new(self);
        me.pa
    }
}

impl Clone for FrameRef {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(f) = self.clone_fn {
            f(self.pa, self.order);
        }
        Self {
            pa: self.pa,
            order: self.order,
            clone_fn: self.clone_fn,
            drop_fn: self.drop_fn,
        }
    }
}

impl Drop for FrameRef {
    #[inline]
    fn drop(&mut self) {
        if let Some(f) = self.drop_fn {
            f(self.pa, self.order);
        }
    }
}

impl core::fmt::Debug for FrameRef {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FrameRef")
            .field("pa", &self.pa)
            .field("order", &self.order)
            .finish()
    }
}

/// Physical frame allocator statistics (exposed via `/proc/meminfo` and diagnostics).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct FrameStats {
    pub total_4k: usize,
    pub free_4k: usize,
    pub used_4k: usize,
    pub free_2m: usize,
    pub allocated_bytes: u64,
    pub free_bytes: u64,
}

/// Physical frame allocator service trait implemented by `r20-mm`.
pub trait FrameAllocatorOps: Send + Sync {
    fn alloc_4k(&self) -> SysResult<FrameRef>;
    fn alloc_4k_zeroed(&self) -> SysResult<FrameRef>;
    fn alloc_2m(&self) -> SysResult<FrameRef>;
    fn alloc_2m_zeroed(&self) -> SysResult<FrameRef>;
    /// Allocate `pages` physically contiguous 4 KiB pages (e.g. for DMA / VirtIO rings).
    fn alloc_contiguous(&self, pages: usize) -> SysResult<PhysAddr>;
    /// Release `pages` physically contiguous 4 KiB pages allocated by [`Self::alloc_contiguous`].
    fn free_contiguous(&self, pa: PhysAddr, pages: usize);
    fn inc_ref(&self, pa: PhysAddr);
    fn dec_ref(&self, pa: PhysAddr) -> usize;
    fn ref_count(&self, pa: PhysAddr) -> usize;
    fn stats(&self) -> FrameStats;
    /// Optional factory hook to create a fresh user address space.
    fn new_address_space(&self) -> SysResult<Arc<dyn AddressSpaceOps>> {
        Err(Errno::ENOSYS)
    }
}

/// POSIX `mmap` protection flags (`PROT_*`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct MmapProt(pub u32);

impl MmapProt {
    pub const NONE: Self = Self(0);
    pub const READ: Self = Self(0x1);
    pub const WRITE: Self = Self(0x2);
    pub const EXEC: Self = Self(0x4);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Convert POSIX `PROT_*` flags to user [`PageFlags`].
    #[inline]
    pub const fn to_page_flags(self) -> PageFlags {
        let mut f = PageFlags::USER;
        if (self.0 & 0x7) != 0 {
            f = PageFlags::from_bits_truncate(f.bits() | PageFlags::PRESENT.bits());
        }
        if self.contains(Self::READ) {
            f = PageFlags::from_bits_truncate(f.bits() | PageFlags::READ.bits());
        }
        if self.contains(Self::WRITE) {
            f = PageFlags::from_bits_truncate(f.bits() | PageFlags::WRITE.bits());
        }
        if self.contains(Self::EXEC) {
            f = PageFlags::from_bits_truncate(f.bits() | PageFlags::EXEC.bits());
        }
        f
    }
}

impl BitOr for MmapProt {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for MmapProt {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for MmapProt {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for MmapProt {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Linux `mmap` flags (`MAP_*`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct MmapFlags(pub u32);

impl MmapFlags {
    pub const SHARED: Self = Self(0x01);
    pub const PRIVATE: Self = Self(0x02);
    pub const FIXED: Self = Self(0x10);
    pub const ANONYMOUS: Self = Self(0x20);
    pub const POPULATE: Self = Self(0x008000);
    pub const STACK: Self = Self(0x020000);
    pub const HUGETLB: Self = Self(0x040000);
    pub const FIXED_NOREPLACE: Self = Self(0x100000);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl BitOr for MmapFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for MmapFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Classification of a Virtual Memory Area (VMA).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VmaKind {
    Anonymous,
    FileBacked,
    Shared,
    Stack,
    Heap,
    Vdso,
    DeviceMmio,
}

/// Per-process virtual address space operations implemented by `r20-mm`.
pub trait AddressSpaceOps: Send + Sync {
    fn mmap(
        &self,
        addr: VirtAddr,
        len: usize,
        prot: MmapProt,
        flags: MmapFlags,
        file: Option<Arc<dyn FileOps>>,
        offset: u64,
    ) -> SysResult<VirtAddr>;
    fn munmap(&self, addr: VirtAddr, len: usize) -> SysResult<()>;
    fn mprotect(&self, addr: VirtAddr, len: usize, prot: MmapProt) -> SysResult<()>;
    fn mremap(
        &self,
        old_addr: VirtAddr,
        old_len: usize,
        new_len: usize,
        flags: u32,
        new_addr: VirtAddr,
    ) -> SysResult<VirtAddr>;
    fn brk(&self, new_brk: VirtAddr) -> SysResult<VirtAddr>;
    fn handle_page_fault(&self, fault: PageFaultInfo) -> SysResult<()>;
    /// Fork address space using copy-on-write page table cloning.
    fn clone_cow(&self) -> SysResult<Arc<dyn AddressSpaceOps>>;
    /// Create an anonymous in-memory file suitable for shared memory / FD passing.
    fn memfd_create(&self, name: &str, flags: u32) -> SysResult<Arc<dyn FileOps>>;
    fn page_table_root(&self) -> PhysAddr;
    fn activate(&self);
    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)>;
    /// Apply memory advice (`MADV_HUGEPAGE`, `MADV_NOHUGEPAGE`, `MADV_DONTNEED`, etc.).
    fn madvise(&self, _addr: VirtAddr, _len: usize, _advice: i32) -> SysResult<()> {
        Ok(())
    }
    /// Set initial program break base after loading an ELF executable.
    fn set_brk_base(&self, _base: VirtAddr) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    /// Map an existing refcounted physical frame directly at `va` with `flags` (for ELF/vDSO).
    fn map_frame(&self, _va: VirtAddr, _frame: FrameRef, _flags: PageFlags) -> SysResult<()> {
        Err(Errno::ENOSYS)
    }
    /// Map the embedded arch vDSO ELF image + shared `VdsoPage` into user space, returning its base VA.
    fn map_vdso(&self, _vdso_code: &[u8], _vdso_data_pa: PhysAddr) -> SysResult<VirtAddr> {
        Err(Errno::ENOSYS)
    }
    /// Mark CPU `cpu_id` as no longer actively executing in this address space (SMP TLB tracking).
    fn deactivate_on_cpu(&self, _cpu_id: usize) {}
    /// Format VMA layout as Linux `/proc/<pid>/maps` text.
    fn format_maps(&self) -> alloc::string::String {
        alloc::string::String::new()
    }
}
