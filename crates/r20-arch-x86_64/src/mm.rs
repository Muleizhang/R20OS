//! x86_64 4-level hardware page table implementation (`PageTableOps`) with 4 KiB and 2 MiB
//! huge pages, `split_2m`, `invlpg`, and deadlock-free LAPIC IPI batched TLB shootdown.

use alloc::boxed::Box;
use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};

use r20_core::addr::{
    align_down_u64, checked_align_up_u64, PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SIZE, PAGE_SIZE,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::PageTableOps;
use r20_core::services::KernelServices;

use crate::cpu::{invlpg, read_cr3, write_cr3, HHDM_BASE, KERNEL_LOAD_DELTA, USER_ADDR_LIMIT};
use crate::smp::{self, VECTOR_IPI_TLB};

// Architectural x86_64 PTE bit definitions.
pub const PTE_PRESENT: u64 = 1 << 0;
pub const PTE_WRITABLE: u64 = 1 << 1;
pub const PTE_USER: u64 = 1 << 2;
pub const PTE_PWT: u64 = 1 << 3;
pub const PTE_PCD: u64 = 1 << 4;
pub const PTE_ACCESSED: u64 = 1 << 5;
pub const PTE_DIRTY: u64 = 1 << 6;
pub const PTE_HUGE: u64 = 1 << 7; // PS bit (2 MiB PDE or 1 GiB PDPTE)
pub const PTE_GLOBAL: u64 = 1 << 8;
// Software-available bits [11:9] ignored by x86_64 MMU.
pub const PTE_COW: u64 = 1 << 9;
pub const PTE_DEVICE: u64 = 1 << 10;
pub const PTE_SW_MAPPED: u64 = 1 << 11; // Marks PROT_NONE mappings whose frame is still present
pub const PTE_NO_EXEC: u64 = 1 << 63;

pub const PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
pub const PTE_2M_ADDR_MASK: u64 = 0x000F_FFFF_FFE0_0000;
pub const PTE_1G_ADDR_MASK: u64 = 0x000F_FFFF_C000_0000;

/// Threshold above which local/remote TLB shootdown performs a full CR3 flush instead of per-page `invlpg`.
const TLB_FULL_FLUSH_THRESHOLD: usize = 32 * PAGE_SIZE;

/// Convert architecture-neutral [`PageFlags`] to an x86_64 leaf PTE bitmask.
#[inline]
pub const fn flags_to_pte(flags: PageFlags, huge: bool) -> u64 {
    let mut pte = PTE_SW_MAPPED;
    if flags.contains(PageFlags::PRESENT) {
        pte |= PTE_PRESENT;
    }
    if flags.contains(PageFlags::WRITE) {
        pte |= PTE_WRITABLE;
    }
    if flags.contains(PageFlags::USER) {
        pte |= PTE_USER;
    }
    if flags.contains(PageFlags::GLOBAL) {
        pte |= PTE_GLOBAL;
    }
    if flags.contains(PageFlags::ACCESSED) {
        pte |= PTE_ACCESSED;
    }
    if flags.contains(PageFlags::DIRTY) {
        pte |= PTE_DIRTY;
    }
    if flags.contains(PageFlags::COW) {
        pte |= PTE_COW;
    }
    if flags.contains(PageFlags::DEVICE) {
        pte |= PTE_PCD | PTE_PWT | PTE_DEVICE;
    } else if flags.contains(PageFlags::NO_CACHE) {
        pte |= PTE_PCD | PTE_PWT;
    } else if flags.contains(PageFlags::WRITE_COMBINE) {
        pte |= PTE_PWT;
    }
    if huge || flags.contains(PageFlags::HUGE) {
        pte |= PTE_HUGE;
    }
    if !flags.contains(PageFlags::EXEC) {
        pte |= PTE_NO_EXEC;
    }
    pte
}

/// Convert an x86_64 leaf PTE bitmask back to architecture-neutral [`PageFlags`].
#[inline]
pub const fn pte_to_flags(pte: u64, is_huge: bool) -> PageFlags {
    let mut bits = 0u64;
    if (pte & PTE_PRESENT) != 0 {
        bits |= PageFlags::PRESENT.bits() | PageFlags::READ.bits();
    }
    if (pte & PTE_WRITABLE) != 0 {
        bits |= PageFlags::WRITE.bits();
    }
    if (pte & PTE_NO_EXEC) == 0 && (pte & PTE_PRESENT) != 0 {
        bits |= PageFlags::EXEC.bits();
    }
    if (pte & PTE_USER) != 0 {
        bits |= PageFlags::USER.bits();
    }
    if (pte & PTE_GLOBAL) != 0 {
        bits |= PageFlags::GLOBAL.bits();
    }
    if is_huge || (pte & PTE_HUGE) != 0 {
        bits |= PageFlags::HUGE.bits();
    }
    if (pte & PTE_COW) != 0 {
        bits |= PageFlags::COW.bits();
    }
    if (pte & PTE_ACCESSED) != 0 {
        bits |= PageFlags::ACCESSED.bits();
    }
    if (pte & PTE_DIRTY) != 0 {
        bits |= PageFlags::DIRTY.bits();
    }
    if (pte & PTE_DEVICE) != 0 {
        bits |= PageFlags::DEVICE.bits();
    } else if (pte & (PTE_PCD | PTE_PWT)) == (PTE_PCD | PTE_PWT) {
        bits |= PageFlags::NO_CACHE.bits();
    } else if (pte & PTE_PWT) != 0 {
        bits |= PageFlags::WRITE_COMBINE.bits();
    }
    PageFlags::from_bits_truncate(bits)
}

#[inline]
const fn pml4_index(va: u64) -> usize {
    ((va >> 39) & 0x1FF) as usize
}
#[inline]
const fn pdpt_index(va: u64) -> usize {
    ((va >> 30) & 0x1FF) as usize
}
#[inline]
const fn pd_index(va: u64) -> usize {
    ((va >> 21) & 0x1FF) as usize
}
#[inline]
const fn pt_index(va: u64) -> usize {
    ((va >> 12) & 0x1FF) as usize
}

// --- Fallback early-boot static page-table pool (used only before r20-mm registers FrameAllocator) ---

const EARLY_PT_POOL_PAGES: usize = 32;

#[repr(C, align(4096))]
struct EarlyPtPool(UnsafeCell<[[u64; 512]; EARLY_PT_POOL_PAGES]>);
unsafe impl Sync for EarlyPtPool {}

static EARLY_PT_POOL: EarlyPtPool = EarlyPtPool(UnsafeCell::new([[0u64; 512]; EARLY_PT_POOL_PAGES]));
static EARLY_PT_NEXT: AtomicUsize = AtomicUsize::new(0);

fn is_early_pool_pa(pa: u64) -> bool {
    let base_va = EARLY_PT_POOL.0.get() as u64;
    let base_pa = base_va.wrapping_sub(KERNEL_LOAD_DELTA);
    let end_pa = base_pa + (EARLY_PT_POOL_PAGES * PAGE_SIZE) as u64;
    pa >= base_pa && pa < end_pa
}

fn alloc_pt_frame(use_host_heap: bool) -> SysResult<PhysAddr> {
    if let Some(fa) = KernelServices::frame_alloc() {
        let frame = fa.alloc_4k_zeroed()?;
        return Ok(frame.into_raw());
    }

    if use_host_heap {
        let layout = core::alloc::Layout::from_size_align(PAGE_SIZE, PAGE_SIZE)
            .map_err(|_| Errno::ENOMEM)?;
        // SAFETY: Valid 4 KiB aligned layout.
        let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(Errno::ENOMEM);
        }
        return Ok(PhysAddr::new(ptr as usize as u64));
    }

    let idx = EARLY_PT_NEXT.fetch_add(1, Ordering::AcqRel);
    if idx >= EARLY_PT_POOL_PAGES {
        return Err(Errno::ENOMEM);
    }
    let page_va = unsafe { (*EARLY_PT_POOL.0.get()).as_mut_ptr().add(idx) as u64 };
    unsafe {
        core::ptr::write_bytes(page_va as *mut u8, 0, PAGE_SIZE);
    }
    Ok(PhysAddr::new(page_va.wrapping_sub(KERNEL_LOAD_DELTA)))
}

fn free_pt_frame(pa: PhysAddr, use_host_heap: bool) {
    if pa.is_null() {
        return;
    }
    if use_host_heap {
        if let Ok(layout) = core::alloc::Layout::from_size_align(PAGE_SIZE, PAGE_SIZE) {
            unsafe {
                alloc::alloc::dealloc(pa.as_u64() as usize as *mut u8, layout);
            }
        }
        return;
    }
    if is_early_pool_pa(pa.as_u64()) {
        return;
    }
    if let Some(fa) = KernelServices::frame_alloc() {
        fa.dec_ref(pa);
    }
}

/// 4-level x86_64 hardware page table implementing [`PageTableOps`].
pub struct X86PageTable {
    root: PhysAddr,
    hhdm_offset: u64,
    owns_root: bool,
    host_heap_frames: bool,
}

// SAFETY: Access to a given `X86PageTable` is synchronized by callers (`&mut self` for mutations).
unsafe impl Send for X86PageTable {}
unsafe impl Sync for X86PageTable {}

impl X86PageTable {
    /// Wrap an existing PML4 physical address without taking ownership (e.g. boot kernel page table).
    pub const fn from_raw(root: PhysAddr) -> Self {
        Self {
            root,
            hhdm_offset: HHDM_BASE,
            owns_root: false,
            host_heap_frames: false,
        }
    }

    /// Allocate a brand-new user PML4 cloning the upper kernel half (`PML4[256..512]`)
    /// from the currently active (or boot) kernel PML4.
    pub fn new_user() -> SysResult<Self> {
        let root = alloc_pt_frame(false)?;
        let kernel_root = {
            let bp = smp::boot_pml4_pa();
            if bp != 0 {
                bp
            } else {
                read_cr3() & PTE_ADDR_MASK
            }
        };

        unsafe {
            let dst = Self::table_mut_with_offset(root, HHDM_BASE);
            let src = Self::table_ref_with_offset(PhysAddr::new(kernel_root), HHDM_BASE);
            // Zero user half (0..256), copy shared kernel half (256..512).
            for entry in dst[..256].iter_mut() {
                *entry = 0;
            }
            dst[256..512].copy_from_slice(&src[256..512]);
        }

        Ok(Self {
            root,
            hhdm_offset: HHDM_BASE,
            owns_root: true,
            host_heap_frames: false,
        })
    }

    /// Allocate a boxed user `PageTableOps` (used by `ArchHalOps::new_user_page_table`).
    pub fn new_user_boxed() -> SysResult<Box<dyn PageTableOps>> {
        Ok(Box::new(Self::new_user()?))
    }

    /// Create an isolated heap-backed 4-level page table for host unit testing.
    #[cfg(test)]
    pub fn new_for_host_test() -> SysResult<Self> {
        let root = alloc_pt_frame(true)?;
        Ok(Self {
            root,
            hhdm_offset: 0,
            owns_root: true,
            host_heap_frames: true,
        })
    }

    #[inline]
    unsafe fn table_ref_with_offset(pa: PhysAddr, hhdm: u64) -> &'static [u64; 512] {
        &*(pa.as_u64().wrapping_add(hhdm) as usize as *const [u64; 512])
    }

    #[inline]
    unsafe fn table_mut_with_offset(pa: PhysAddr, hhdm: u64) -> &'static mut [u64; 512] {
        &mut *(pa.as_u64().wrapping_add(hhdm) as usize as *mut [u64; 512])
    }

    #[inline]
    unsafe fn table_ref(&self, pa: PhysAddr) -> &[u64; 512] {
        Self::table_ref_with_offset(pa, self.hhdm_offset)
    }

    #[inline]
    unsafe fn table_mut(&self, pa: PhysAddr) -> &mut [u64; 512] {
        Self::table_mut_with_offset(pa, self.hhdm_offset)
    }

    /// Walk or allocate an intermediate page table entry at `table[idx]`.
    fn ensure_next_table(
        &mut self,
        table_pa: PhysAddr,
        idx: usize,
        allow_user: bool,
    ) -> SysResult<PhysAddr> {
        let entry = unsafe { self.table_ref(table_pa)[idx] };
        if (entry & PTE_PRESENT) != 0 {
            if (entry & PTE_HUGE) != 0 {
                return Err(Errno::EEXIST);
            }
            if allow_user && (entry & PTE_USER) == 0 {
                unsafe {
                    self.table_mut(table_pa)[idx] = entry | PTE_USER;
                }
            }
            return Ok(PhysAddr::new(entry & PTE_ADDR_MASK));
        }

        let child_pa = alloc_pt_frame(self.host_heap_frames)?;
        let mut inter_flags = PTE_PRESENT | PTE_WRITABLE;
        if allow_user {
            inter_flags |= PTE_USER;
        }
        fence(Ordering::Release);
        unsafe {
            self.table_mut(table_pa)[idx] = (child_pa.as_u64() & PTE_ADDR_MASK) | inter_flags;
        }
        Ok(child_pa)
    }

    #[inline]
    fn is_active(&self) -> bool {
        if self.host_heap_frames {
            return false;
        }
        (read_cr3() & PTE_ADDR_MASK) == (self.root.as_u64() & PTE_ADDR_MASK)
    }
}

impl Drop for X86PageTable {
    fn drop(&mut self) {
        if !self.owns_root || self.root.is_null() {
            return;
        }
        // Never free the currently loaded CR3 root; switch back to boot PML4 first.
        if !self.host_heap_frames && self.is_active() {
            let safe_root = smp::boot_pml4_pa();
            if safe_root != 0 && safe_root != (self.root.as_u64() & PTE_ADDR_MASK) {
                unsafe {
                    write_cr3(safe_root);
                }
            }
        }
        // Free user-half intermediate tables (PML4[0..256]). Leaf physical frames are owned by r20-mm.
        unsafe {
            let pml4 = Self::table_ref_with_offset(self.root, self.hhdm_offset);
            for i in 0..256usize {
                let pml4e = pml4[i];
                if (pml4e & PTE_PRESENT) == 0 {
                    continue;
                }
                let pdpt_pa = PhysAddr::new(pml4e & PTE_ADDR_MASK);
                let pdpt = Self::table_ref_with_offset(pdpt_pa, self.hhdm_offset);
                for &pdpte in pdpt.iter() {
                    if (pdpte & PTE_PRESENT) == 0 || (pdpte & PTE_HUGE) != 0 {
                        continue;
                    }
                    let pd_pa = PhysAddr::new(pdpte & PTE_ADDR_MASK);
                    let pd = Self::table_ref_with_offset(pd_pa, self.hhdm_offset);
                    for &pde in pd.iter() {
                        if (pde & PTE_PRESENT) == 0 || (pde & PTE_HUGE) != 0 {
                            continue;
                        }
                        let pt_pa = PhysAddr::new(pde & PTE_ADDR_MASK);
                        free_pt_frame(pt_pa, self.host_heap_frames);
                    }
                    free_pt_frame(pd_pa, self.host_heap_frames);
                }
                free_pt_frame(pdpt_pa, self.host_heap_frames);
            }
        }
        free_pt_frame(self.root, self.host_heap_frames);
    }
}

impl PageTableOps for X86PageTable {
    fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        if !va.is_page_aligned() || !pa.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        let v = va.as_u64();
        let allow_user = flags.contains(PageFlags::USER) || v < USER_ADDR_LIMIT;

        let pdpt_pa = self.ensure_next_table(self.root, pml4_index(v), allow_user)?;
        let pd_pa = self.ensure_next_table(pdpt_pa, pdpt_index(v), allow_user)?;
        let pde = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
        if (pde & (PTE_PRESENT | PTE_SW_MAPPED)) != 0 && (pde & PTE_HUGE) != 0 {
            self.split_2m(va)?;
        }
        let pt_pa = self.ensure_next_table(pd_pa, pd_index(v), allow_user)?;

        let pte = (pa.as_u64() & PTE_ADDR_MASK) | flags_to_pte(flags, false);
        let old_pte = unsafe {
            let slot = &mut self.table_mut(pt_pa)[pt_index(v)];
            let prev = *slot;
            *slot = pte;
            prev
        };
        // Per Intel SDM, non-present PTEs are never cached in the TLB; skip `read_cr3()` +
        // `invlpg` on fresh 0 -> present demand mappings (only invalidate when replacing a live PTE).
        if (old_pte & PTE_PRESENT) != 0 && self.is_active() {
            self.flush_tlb_page(va);
        }
        Ok(())
    }

    fn map_4k_batch(
        &mut self,
        start_va: VirtAddr,
        pas: &[PhysAddr],
        flags: PageFlags,
    ) -> SysResult<()> {
        if pas.is_empty() {
            return Ok(());
        }
        if !start_va.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        let pte_flags = flags_to_pte(flags, false);
        let mut idx = 0usize;
        let mut active_checked: Option<bool> = None;

        while idx < pas.len() {
            let v = start_va.as_u64() + (idx * PAGE_SIZE) as u64;
            let allow_user = flags.contains(PageFlags::USER) || v < USER_ADDR_LIMIT;

            let pdpt_pa = self.ensure_next_table(self.root, pml4_index(v), allow_user)?;
            let pd_pa = self.ensure_next_table(pdpt_pa, pdpt_index(v), allow_user)?;
            let pde = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
            if (pde & (PTE_PRESENT | PTE_SW_MAPPED)) != 0 && (pde & PTE_HUGE) != 0 {
                self.split_2m(VirtAddr::new(v))?;
            }
            let pt_pa = self.ensure_next_table(pd_pa, pd_index(v), allow_user)?;

            let start_pti = pt_index(v);
            let run = (512 - start_pti).min(pas.len() - idx);
            let pt = unsafe { self.table_mut(pt_pa) };
            for k in 0..run {
                let pa = pas[idx + k];
                if !pa.is_page_aligned() {
                    return Err(Errno::EINVAL);
                }
                let pte = (pa.as_u64() & PTE_ADDR_MASK) | pte_flags;
                let slot = &mut pt[start_pti + k];
                let old_pte = *slot;
                *slot = pte;
                if (old_pte & PTE_PRESENT) != 0 {
                    let is_act = *active_checked.get_or_insert_with(|| self.is_active());
                    if is_act {
                        self.flush_tlb_page(VirtAddr::new(v + (k * PAGE_SIZE) as u64));
                    }
                }
            }
            idx += run;
        }
        Ok(())
    }

    fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        let align = HUGE_PAGE_SIZE as u64;
        if !va.is_aligned(align) || !pa.is_aligned(align) {
            return Err(Errno::EINVAL);
        }
        let v = va.as_u64();
        let allow_user = flags.contains(PageFlags::USER) || v < USER_ADDR_LIMIT;

        let pdpt_pa = self.ensure_next_table(self.root, pml4_index(v), allow_user)?;
        let pd_pa = self.ensure_next_table(pdpt_pa, pdpt_index(v), allow_user)?;

        let existing = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
        let mut reclaim_pt: Option<PhysAddr> = None;
        if (existing & PTE_PRESENT) != 0 && (existing & PTE_HUGE) == 0 {
            // Reclaim an empty leftover 4 KiB page table (e.g. after `unmap_4k` / `mremap`),
            // while rejecting live 4 KiB mappings with `EEXIST`.
            let pt_pa = PhysAddr::new(existing & PTE_ADDR_MASK);
            let has_live = unsafe { self.table_ref(pt_pa) }.iter().any(|&e| e != 0);
            if has_live {
                return Err(Errno::EEXIST);
            }
            reclaim_pt = Some(pt_pa);
        }

        let pde = (pa.as_u64() & PTE_2M_ADDR_MASK) | flags_to_pte(flags | PageFlags::HUGE, true);
        unsafe {
            self.table_mut(pd_pa)[pd_index(v)] = pde;
        }
        if (existing & PTE_PRESENT) != 0 && self.is_active() {
            self.flush_tlb_page(va);
        }
        if let Some(pt_pa) = reclaim_pt {
            free_pt_frame(pt_pa, self.host_heap_frames);
        }
        Ok(())
    }

    fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        if !va.is_page_aligned() {
            return Err(Errno::EINVAL);
        }
        let v = va.as_u64();
        let pml4e = unsafe { self.table_ref(self.root)[pml4_index(v)] };
        if (pml4e & PTE_PRESENT) == 0 {
            return Err(Errno::ENOENT);
        }
        let pdpt_pa = PhysAddr::new(pml4e & PTE_ADDR_MASK);
        let pdpte = unsafe { self.table_ref(pdpt_pa)[pdpt_index(v)] };
        if (pdpte & PTE_PRESENT) == 0 || (pdpte & PTE_HUGE) != 0 {
            return Err(Errno::ENOENT);
        }
        let pd_pa = PhysAddr::new(pdpte & PTE_ADDR_MASK);
        let pde = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
        if (pde & (PTE_PRESENT | PTE_SW_MAPPED)) == 0 {
            return Err(Errno::ENOENT);
        }
        if (pde & PTE_HUGE) != 0 {
            // Automatically split 2 MiB huge page (including PROT_NONE) on partial 4 KiB unmap.
            self.split_2m(va)?;
        }
        let pde_after = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
        let pt_pa = PhysAddr::new(pde_after & PTE_ADDR_MASK);
        let pte = unsafe { self.table_ref(pt_pa)[pt_index(v)] };
        if (pte & (PTE_PRESENT | PTE_SW_MAPPED)) == 0 {
            return Err(Errno::ENOENT);
        }

        unsafe {
            self.table_mut(pt_pa)[pt_index(v)] = 0;
        }
        if self.is_active() {
            self.flush_tlb_page(va);
        }
        Ok(PhysAddr::new(pte & PTE_ADDR_MASK))
    }

    fn unmap_4k_range_no_tlb(&mut self, start_va: VirtAddr, num_pages: usize) {
        if num_pages == 0 || !start_va.is_page_aligned() {
            return;
        }
        let mut idx = 0usize;
        while idx < num_pages {
            let v = start_va.as_u64() + (idx * PAGE_SIZE) as u64;
            let start_pti = pt_index(v);
            let run = (512 - start_pti).min(num_pages - idx);

            let pml4e = unsafe { self.table_ref(self.root)[pml4_index(v)] };
            if (pml4e & PTE_PRESENT) == 0 {
                idx += run;
                continue;
            }
            let pdpt_pa = PhysAddr::new(pml4e & PTE_ADDR_MASK);
            let pdpte = unsafe { self.table_ref(pdpt_pa)[pdpt_index(v)] };
            if (pdpte & PTE_PRESENT) == 0 || (pdpte & PTE_HUGE) != 0 {
                idx += run;
                continue;
            }
            let pd_pa = PhysAddr::new(pdpte & PTE_ADDR_MASK);
            let pde = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
            if (pde & (PTE_PRESENT | PTE_SW_MAPPED)) == 0 {
                idx += run;
                continue;
            }
            if (pde & PTE_HUGE) != 0 {
                if self.split_2m(VirtAddr::new(v)).is_err() {
                    idx += run;
                    continue;
                }
            }
            let pde_after = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
            let pt_pa = PhysAddr::new(pde_after & PTE_ADDR_MASK);
            let pt = unsafe { self.table_mut(pt_pa) };
            for slot in &mut pt[start_pti..start_pti + run] {
                *slot = 0;
            }
            idx += run;
        }
    }

    fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        if !va.is_aligned(HUGE_PAGE_SIZE as u64) {
            return Err(Errno::EINVAL);
        }
        let v = va.as_u64();
        let pml4e = unsafe { self.table_ref(self.root)[pml4_index(v)] };
        if (pml4e & PTE_PRESENT) == 0 {
            return Err(Errno::ENOENT);
        }
        let pdpt_pa = PhysAddr::new(pml4e & PTE_ADDR_MASK);
        let pdpte = unsafe { self.table_ref(pdpt_pa)[pdpt_index(v)] };
        if (pdpte & PTE_PRESENT) == 0 || (pdpte & PTE_HUGE) != 0 {
            return Err(Errno::ENOENT);
        }
        let pd_pa = PhysAddr::new(pdpte & PTE_ADDR_MASK);
        let pde = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
        if (pde & (PTE_PRESENT | PTE_SW_MAPPED)) == 0 || (pde & PTE_HUGE) == 0 {
            return Err(Errno::ENOENT);
        }

        unsafe {
            self.table_mut(pd_pa)[pd_index(v)] = 0;
        }
        if self.is_active() {
            self.flush_tlb_page(va);
        }
        Ok(PhysAddr::new(pde & PTE_2M_ADDR_MASK))
    }

    fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
        let base_va = align_down_u64(va.as_u64(), HUGE_PAGE_SIZE as u64);
        let pml4e = unsafe { self.table_ref(self.root)[pml4_index(base_va)] };
        if (pml4e & PTE_PRESENT) == 0 {
            return Err(Errno::ENOENT);
        }
        let pdpt_pa = PhysAddr::new(pml4e & PTE_ADDR_MASK);
        let pdpte = unsafe { self.table_ref(pdpt_pa)[pdpt_index(base_va)] };
        if (pdpte & PTE_PRESENT) == 0 || (pdpte & PTE_HUGE) != 0 {
            return Err(Errno::ENOENT);
        }
        let pd_pa = PhysAddr::new(pdpte & PTE_ADDR_MASK);
        let pde = unsafe { self.table_ref(pd_pa)[pd_index(base_va)] };
        if (pde & (PTE_PRESENT | PTE_SW_MAPPED)) == 0 {
            return Err(Errno::ENOENT);
        }
        if (pde & PTE_HUGE) == 0 {
            // Already backed by a 4 KiB page table.
            return Ok(());
        }

        let pt_pa = alloc_pt_frame(self.host_heap_frames)?;
        let base_pa = pde & PTE_2M_ADDR_MASK;
        let leaf_flags = pde & !PTE_ADDR_MASK & !PTE_HUGE;

        unsafe {
            let pt = self.table_mut(pt_pa);
            for (i, slot) in pt.iter_mut().enumerate() {
                let page_pa = base_pa + (i as u64) * (PAGE_SIZE as u64);
                *slot = (page_pa & PTE_ADDR_MASK) | leaf_flags;
            }
        }

        fence(Ordering::Release);

        let mut inter_flags = PTE_PRESENT | PTE_WRITABLE;
        if (pde & PTE_USER) != 0 || base_va < USER_ADDR_LIMIT {
            inter_flags |= PTE_USER;
        }
        unsafe {
            self.table_mut(pd_pa)[pd_index(base_va)] = (pt_pa.as_u64() & PTE_ADDR_MASK) | inter_flags;
        }

        if self.is_active() {
            // Invalidate the replaced 2 MiB TLB entry.
            self.flush_tlb_page(VirtAddr::new(base_va));
        }
        Ok(())
    }

    fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
        if len == 0 {
            return Ok(());
        }
        let mut cur = align_down_u64(va.as_u64(), PAGE_SIZE as u64);
        let raw_end = va.as_u64().checked_add(len as u64).ok_or(Errno::EINVAL)?;
        let end = raw_end
            .checked_add((PAGE_SIZE - 1) as u64)
            .ok_or(Errno::EINVAL)?
            & !((PAGE_SIZE - 1) as u64);
        let huge = HUGE_PAGE_SIZE as u64;

        let active = self.is_active();
        let advance_step = |addr: u64, step: u64, limit: u64| -> u64 {
            (addr & !(step - 1))
                .checked_add(step)
                .map_or(limit, |n| n.min(limit))
        };

        while cur < end {
            let pml4e = unsafe { self.table_ref(self.root)[pml4_index(cur)] };
            if (pml4e & PTE_PRESENT) == 0 {
                cur = advance_step(cur, 1u64 << 39, end);
                continue;
            }
            let pdpt_pa = PhysAddr::new(pml4e & PTE_ADDR_MASK);
            let pdpte = unsafe { self.table_ref(pdpt_pa)[pdpt_index(cur)] };
            if (pdpte & PTE_PRESENT) == 0 || (pdpte & PTE_HUGE) != 0 {
                cur = advance_step(cur, 1u64 << 30, end);
                continue;
            }
            let pd_pa = PhysAddr::new(pdpte & PTE_ADDR_MASK);
            let pde = unsafe { self.table_ref(pd_pa)[pd_index(cur)] };
            if (pde & (PTE_PRESENT | PTE_SW_MAPPED)) == 0 {
                cur = advance_step(cur, huge, end);
                continue;
            }

            if (pde & PTE_HUGE) != 0 {
                if (cur & (huge - 1)) == 0 && end - cur >= huge {
                    let pa = pde & PTE_2M_ADDR_MASK;
                    let new_pde = pa | flags_to_pte(flags | PageFlags::HUGE, true);
                    if new_pde != pde {
                        unsafe {
                            self.table_mut(pd_pa)[pd_index(cur)] = new_pde;
                        }
                        if active {
                            self.flush_tlb_page(VirtAddr::new(cur));
                        }
                    }
                    cur += huge;
                    continue;
                } else {
                    self.split_2m(VirtAddr::new(cur))?;
                }
            }

            let pde_now = unsafe { self.table_ref(pd_pa)[pd_index(cur)] };
            let pt_pa = PhysAddr::new(pde_now & PTE_ADDR_MASK);
            let pte = unsafe { self.table_ref(pt_pa)[pt_index(cur)] };
            if (pte & (PTE_PRESENT | PTE_SW_MAPPED)) != 0 {
                let pa = pte & PTE_ADDR_MASK;
                let new_pte = pa | flags_to_pte(flags, false);
                if new_pte != pte {
                    unsafe {
                        self.table_mut(pt_pa)[pt_index(cur)] = new_pte;
                    }
                    if active {
                        self.flush_tlb_page(VirtAddr::new(cur));
                    }
                }
            }
            cur += PAGE_SIZE as u64;
        }
        Ok(())
    }

    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
        let v = va.as_u64();
        let pml4e = unsafe { self.table_ref(self.root)[pml4_index(v)] };
        if (pml4e & PTE_PRESENT) == 0 {
            return None;
        }
        let pdpt_pa = PhysAddr::new(pml4e & PTE_ADDR_MASK);
        let pdpte = unsafe { self.table_ref(pdpt_pa)[pdpt_index(v)] };
        if (pdpte & PTE_PRESENT) == 0 {
            return None;
        }
        if (pdpte & PTE_HUGE) != 0 {
            let pa = (pdpte & PTE_1G_ADDR_MASK) | (v & ((1u64 << 30) - 1));
            return Some((PhysAddr::new(pa), pte_to_flags(pdpte, true)));
        }
        let pd_pa = PhysAddr::new(pdpte & PTE_ADDR_MASK);
        let pde = unsafe { self.table_ref(pd_pa)[pd_index(v)] };
        if (pde & PTE_PRESENT) == 0 {
            return None;
        }
        if (pde & PTE_HUGE) != 0 {
            let pa = (pde & PTE_2M_ADDR_MASK) | (v & ((HUGE_PAGE_SIZE as u64) - 1));
            return Some((PhysAddr::new(pa), pte_to_flags(pde, true)));
        }
        let pt_pa = PhysAddr::new(pde & PTE_ADDR_MASK);
        let pte = unsafe { self.table_ref(pt_pa)[pt_index(v)] };
        if (pte & PTE_PRESENT) == 0 {
            return None;
        }
        let pa = (pte & PTE_ADDR_MASK) | (v & ((PAGE_SIZE as u64) - 1));
        Some((PhysAddr::new(pa), pte_to_flags(pte, false)))
    }

    #[inline]
    fn root_pa(&self) -> PhysAddr {
        self.root
    }

    #[inline]
    fn activate(&self) {
        if self.host_heap_frames {
            return;
        }
        let target = self.root.as_u64() & PTE_ADDR_MASK;
        if (read_cr3() & PTE_ADDR_MASK) != target {
            unsafe {
                write_cr3(target);
            }
        }
    }

    #[inline]
    fn flush_tlb_page(&self, va: VirtAddr) {
        if !self.host_heap_frames {
            flush_local_tlb_page(va);
        }
    }

    #[inline]
    fn flush_tlb_all(&self) {
        if !self.host_heap_frames {
            flush_local_tlb_all();
        }
    }
}

// --- Local & Remote Batched LAPIC IPI TLB Shootdown ---

#[inline]
pub fn flush_local_tlb_page(va: VirtAddr) {
    unsafe {
        invlpg(va.as_u64());
    }
}

#[inline]
pub fn flush_local_tlb_all() {
    let cr3 = read_cr3();
    unsafe {
        write_cr3(cr3);
    }
}

#[inline]
fn flush_local_range(va: VirtAddr, len: usize) {
    if len == 0 || len > TLB_FULL_FLUSH_THRESHOLD {
        flush_local_tlb_all();
        return;
    }
    let start = align_down_u64(va.as_u64(), PAGE_SIZE as u64);
    let end = match va
        .as_u64()
        .checked_add(len as u64)
        .and_then(|e| checked_align_up_u64(e, PAGE_SIZE as u64))
    {
        Some(e) => e,
        None => {
            flush_local_tlb_all();
            return;
        }
    };
    let mut cur = start;
    while cur < end {
        flush_local_tlb_page(VirtAddr::new(cur));
        match cur.checked_add(PAGE_SIZE as u64) {
            Some(next) => cur = next,
            None => break,
        }
    }
}

struct TlbShootdownMailbox {
    lock: AtomicBool,
    va: AtomicU64,
    len: AtomicUsize,
    pending_mask: AtomicU64,
}

impl TlbShootdownMailbox {
    const fn new() -> Self {
        Self {
            lock: AtomicBool::new(false),
            va: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            pending_mask: AtomicU64::new(0),
        }
    }
}

static TLB_SHOOTDOWN: TlbShootdownMailbox = TlbShootdownMailbox::new();

/// Service any pending remote TLB shootdown request addressed to the current CPU.
/// Safe to invoke both from `VECTOR_IPI_TLB` and while polling for the shootdown lock.
pub fn handle_tlb_shootdown_ipi() {
    let cpu = smp::current_cpu_id();
    let bit = 1u64 << (cpu & 63);
    if (TLB_SHOOTDOWN.pending_mask.load(Ordering::Acquire) & bit) != 0 {
        let va = VirtAddr::new(TLB_SHOOTDOWN.va.load(Ordering::Relaxed));
        let len = TLB_SHOOTDOWN.len.load(Ordering::Relaxed);
        flush_local_range(va, len);
        TLB_SHOOTDOWN.pending_mask.fetch_and(!bit, Ordering::Release);
    }
}

/// Perform a batched local + LAPIC IPI remote TLB shootdown across all CPUs in `cpu_mask`.
/// Deadlock-free even when multiple CPUs invoke `remote_tlb_flush` concurrently with IRQs masked.
pub fn remote_tlb_flush(cpu_mask: u64, va: VirtAddr, len: usize) {
    let online = smp::online_cpu_mask();
    let effective = cpu_mask & online;
    let self_cpu = smp::current_cpu_id();
    let self_bit = 1u64 << (self_cpu & 63);

    if (effective & self_bit) != 0 {
        flush_local_range(va, len);
    }

    let others = effective & !self_bit;
    if others == 0 {
        return;
    }

    // Acquire shootdown mailbox while servicing any incoming shootdown for our own CPU.
    while TLB_SHOOTDOWN
        .lock
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        handle_tlb_shootdown_ipi();
        core::hint::spin_loop();
    }

    TLB_SHOOTDOWN.va.store(va.as_u64(), Ordering::Relaxed);
    TLB_SHOOTDOWN.len.store(len, Ordering::Relaxed);
    TLB_SHOOTDOWN.pending_mask.store(others, Ordering::Release);
    fence(Ordering::SeqCst);

    let all_others = online & !self_bit;
    if others == all_others && others.count_ones() > 1 {
        smp::send_ipi_all_others(VECTOR_IPI_TLB as u32);
    } else {
        let mut m = others;
        while m != 0 {
            let target = m.trailing_zeros() as usize;
            smp::send_ipi(target, VECTOR_IPI_TLB as u32);
            m &= m - 1;
        }
    }

    // Wall-clock >= 5s deadline via calibrated TSC (immune to fast KVM spin exhaustion).
    // Never silently drop the lock while a remote CPU may still hold stale TLB translations.
    let start_tsc = crate::cpu::rdtsc();
    let tsc_hz = smp::tsc_freq_hz().max(100_000_000);
    let deadline_ticks = tsc_hz.saturating_mul(5);
    while TLB_SHOOTDOWN.pending_mask.load(Ordering::Acquire) != 0 {
        handle_tlb_shootdown_ipi();
        core::hint::spin_loop();
        if crate::cpu::rdtsc().wrapping_sub(start_tsc) >= deadline_ticks {
            let remaining = TLB_SHOOTDOWN.pending_mask.load(Ordering::Acquire);
            panic!(
                "x86_64 TLB shootdown hard timeout (>5s): self_cpu={} remaining_mask={:#x} va={:#x} len={:#x}",
                self_cpu,
                remaining,
                va.as_u64(),
                len
            );
        }
    }

    TLB_SHOOTDOWN.lock.store(false, Ordering::Release);
}
