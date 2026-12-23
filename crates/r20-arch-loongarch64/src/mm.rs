//! LoongArch64 4-level (48-bit VA) page tables (`PageTableOps`) with 4 KiB and
//! 2 MiB huge-leaf PTEs, fast assembly `TLBRENTRY` refill handler, and `invtlb`
//! local/remote TLB invalidation.

use alloc::vec::Vec;

use r20_core::addr::{
    PageFlags, PhysAddr, VirtAddr, HUGE_PAGE_SHIFT, HUGE_PAGE_SIZE, PAGE_SHIFT, PAGE_SIZE,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::PageTableOps;
use r20_core::mm_iface::{FrameAllocatorOps, FrameRef};
use r20_core::services::KernelServices;

use crate::csr::{self, dbar_full, dbar_release, HHDM_OFFSET};

// ---------------------------------------------------------------------------
// LoongArch64 Hardware & Software PTE Bit Layout
// ---------------------------------------------------------------------------

/// Hardware Valid bit (bit 0).
pub const PTE_V: u64 = 1 << 0;
/// Hardware Dirty / Writable bit (bit 1; clear for RO or COW so writes trap PME).
pub const PTE_D: u64 = 1 << 1;
/// Privilege Level field (bits [3:2]): 0 = PLV0 (kernel), 3 = PLV3 (user).
pub const PTE_PLV_SHIFT: u32 = 2;
pub const PTE_PLV_MASK: u64 = 0x3 << PTE_PLV_SHIFT;
pub const PTE_PLV0: u64 = 0 << PTE_PLV_SHIFT;
pub const PTE_PLV3: u64 = 3 << PTE_PLV_SHIFT;

/// Memory Access Type field (bits [5:4]): 0 = SUC, 1 = CC, 2 = WUC.
pub const PTE_MAT_SHIFT: u32 = 4;
pub const PTE_MAT_MASK: u64 = 0x3 << PTE_MAT_SHIFT;
pub const PTE_MAT_SUC: u64 = 0 << PTE_MAT_SHIFT;
pub const PTE_MAT_CC: u64 = 1 << PTE_MAT_SHIFT;
pub const PTE_MAT_WUC: u64 = 2 << PTE_MAT_SHIFT;

/// Global bit for 4 KiB leaf PTEs (bit 6).
pub const PTE_G: u64 = 1 << 6;
/// Huge Page leaf marker for PMD (Dir1) 2 MiB entries (bit 6).
pub const PTE_HUGE: u64 = 1 << 6;

/// Software bits [11:7] (ignored by hardware TLB fill).
pub const PTE_SW_MAPPED: u64 = 1 << 7;
pub const PTE_SW_WRITE: u64 = 1 << 8;
pub const PTE_SW_COW: u64 = 1 << 9;
pub const PTE_SW_ACCESSED: u64 = 1 << 10;
pub const PTE_SW_DIRTY: u64 = 1 << 11;

/// Global bit for Huge Page leaf PTEs (bit 12 -> loaded into TLBRELO.G by `ldpte`).
pub const PTE_HGLOBAL: u64 = 1 << 12;

/// Hardware Not-Readable bit (bit 61).
pub const PTE_NR: u64 = 1 << 61;
/// Hardware Not-Executable bit (bit 62).
pub const PTE_NX: u64 = 1 << 62;
/// Hardware Restricted PLV bit (bit 63; always 0 so PLV0 usercopy can access PLV3 pages).
pub const PTE_RPLV: u64 = 1 << 63;

/// Physical address mask for 4 KiB leaf & directory entries (bits [47:12]).
pub const PTE_PA_4K_MASK: u64 = 0x0000_FFFF_FFFF_F000;
/// Physical address mask for 2 MiB huge leaf entries (bits [47:21]).
pub const PTE_PA_2M_MASK: u64 = 0x0000_FFFF_FFE0_0000;

/// Maximum canonical 48-bit user/lower-half virtual address (exclusive).
pub const USER_VA_END: u64 = 1u64 << 47;

/// Number of entries per 4 KiB page table level (`512`).
pub const PT_ENTRIES: usize = 512;

/// Extract 9-bit page table index at `level` (`0`=PT, `1`=PMD, `2`=PUD, `3`=PGD).
#[inline]
pub const fn vpn_index(va: VirtAddr, level: usize) -> usize {
    ((va.as_u64() >> (PAGE_SHIFT + level * 9)) & 0x1FF) as usize
}

/// Encode a 4 KiB leaf PTE from physical address `pa` and portable [`PageFlags`].
pub const fn encode_pte_4k(pa: PhysAddr, flags: PageFlags) -> u64 {
    let mut pte = (pa.as_u64() & PTE_PA_4K_MASK) | PTE_SW_MAPPED;

    if flags.contains(PageFlags::PRESENT) {
        pte |= PTE_V;
    }
    if flags.contains(PageFlags::WRITE) {
        pte |= PTE_SW_WRITE;
        if !flags.contains(PageFlags::COW) {
            pte |= PTE_D;
        }
    }
    if flags.contains(PageFlags::USER) {
        pte |= PTE_PLV3;
    }
    if flags.contains(PageFlags::DEVICE) || flags.contains(PageFlags::NO_CACHE) {
        pte |= PTE_MAT_SUC;
    } else if flags.contains(PageFlags::WRITE_COMBINE) {
        pte |= PTE_MAT_WUC;
    } else {
        pte |= PTE_MAT_CC;
    }
    if flags.contains(PageFlags::GLOBAL) {
        pte |= PTE_G;
    }
    if flags.contains(PageFlags::COW) {
        pte |= PTE_SW_COW;
    }
    if flags.contains(PageFlags::ACCESSED) {
        pte |= PTE_SW_ACCESSED;
    }
    if flags.contains(PageFlags::DIRTY) {
        pte |= PTE_SW_DIRTY;
    }
    if !flags.contains(PageFlags::READ) {
        pte |= PTE_NR;
    }
    if !flags.contains(PageFlags::EXEC) {
        pte |= PTE_NX;
    }
    pte
}

/// Decode a 4 KiB leaf PTE back into `(PhysAddr, PageFlags)`.
pub const fn decode_pte_4k(pte: u64) -> (PhysAddr, PageFlags) {
    let pa = PhysAddr::new(pte & PTE_PA_4K_MASK);
    let mut bits = 0u64;

    if (pte & PTE_V) != 0 {
        bits |= PageFlags::PRESENT.bits();
    }
    if (pte & PTE_NR) == 0 {
        bits |= PageFlags::READ.bits();
    }
    if (pte & PTE_D) != 0 {
        bits |= PageFlags::WRITE.bits();
    }
    if (pte & PTE_NX) == 0 {
        bits |= PageFlags::EXEC.bits();
    }
    if (pte & PTE_PLV_MASK) == PTE_PLV3 {
        bits |= PageFlags::USER.bits();
    }
    if (pte & PTE_G) != 0 {
        bits |= PageFlags::GLOBAL.bits();
    }
    match pte & PTE_MAT_MASK {
        PTE_MAT_SUC => bits |= PageFlags::DEVICE.bits(),
        PTE_MAT_WUC => bits |= PageFlags::WRITE_COMBINE.bits(),
        _ => {}
    }
    if (pte & PTE_SW_COW) != 0 {
        bits |= PageFlags::COW.bits();
    }
    if (pte & PTE_SW_ACCESSED) != 0 {
        bits |= PageFlags::ACCESSED.bits();
    }
    if (pte & PTE_SW_DIRTY) != 0 {
        bits |= PageFlags::DIRTY.bits();
    }

    (pa, PageFlags::from_bits_truncate(bits))
}

/// Encode a 2 MiB PMD huge-leaf PTE from 2 MiB-aligned `pa` and portable [`PageFlags`].
pub const fn encode_pte_2m(pa: PhysAddr, flags: PageFlags) -> u64 {
    let mut pte = (pa.as_u64() & PTE_PA_2M_MASK) | PTE_HUGE | PTE_SW_MAPPED;

    if flags.contains(PageFlags::PRESENT) {
        pte |= PTE_V;
    }
    if flags.contains(PageFlags::WRITE) {
        pte |= PTE_SW_WRITE;
        if !flags.contains(PageFlags::COW) {
            pte |= PTE_D;
        }
    }
    if flags.contains(PageFlags::USER) {
        pte |= PTE_PLV3;
    }
    if flags.contains(PageFlags::DEVICE) || flags.contains(PageFlags::NO_CACHE) {
        pte |= PTE_MAT_SUC;
    } else if flags.contains(PageFlags::WRITE_COMBINE) {
        pte |= PTE_MAT_WUC;
    } else {
        pte |= PTE_MAT_CC;
    }
    if flags.contains(PageFlags::GLOBAL) {
        pte |= PTE_HGLOBAL;
    }
    if flags.contains(PageFlags::COW) {
        pte |= PTE_SW_COW;
    }
    if flags.contains(PageFlags::ACCESSED) {
        pte |= PTE_SW_ACCESSED;
    }
    if flags.contains(PageFlags::DIRTY) {
        pte |= PTE_SW_DIRTY;
    }
    if !flags.contains(PageFlags::READ) {
        pte |= PTE_NR;
    }
    if !flags.contains(PageFlags::EXEC) {
        pte |= PTE_NX;
    }
    pte
}

/// Decode a 2 MiB PMD huge-leaf PTE back into `(PhysAddr, PageFlags)`.
pub const fn decode_pte_2m(pte: u64) -> (PhysAddr, PageFlags) {
    let pa = PhysAddr::new(pte & PTE_PA_2M_MASK);
    let mut bits = PageFlags::HUGE.bits();

    if (pte & PTE_V) != 0 {
        bits |= PageFlags::PRESENT.bits();
    }
    if (pte & PTE_NR) == 0 {
        bits |= PageFlags::READ.bits();
    }
    if (pte & PTE_D) != 0 {
        bits |= PageFlags::WRITE.bits();
    }
    if (pte & PTE_NX) == 0 {
        bits |= PageFlags::EXEC.bits();
    }
    if (pte & PTE_PLV_MASK) == PTE_PLV3 {
        bits |= PageFlags::USER.bits();
    }
    if (pte & PTE_HGLOBAL) != 0 {
        bits |= PageFlags::GLOBAL.bits();
    }
    match pte & PTE_MAT_MASK {
        PTE_MAT_SUC => bits |= PageFlags::DEVICE.bits(),
        PTE_MAT_WUC => bits |= PageFlags::WRITE_COMBINE.bits(),
        _ => {}
    }
    if (pte & PTE_SW_COW) != 0 {
        bits |= PageFlags::COW.bits();
    }
    if (pte & PTE_SW_ACCESSED) != 0 {
        bits |= PageFlags::ACCESSED.bits();
    }
    if (pte & PTE_SW_DIRTY) != 0 {
        bits |= PageFlags::DIRTY.bits();
    }

    (pa, PageFlags::from_bits_truncate(bits))
}

#[inline]
const fn is_entry_present(entry: u64) -> bool {
    entry != 0
}

#[inline]
const fn is_pmd_huge(entry: u64) -> bool {
    entry != 0 && (entry & PTE_HUGE) != 0
}

#[inline]
const fn is_leaf_mapped(entry: u64) -> bool {
    (entry & (PTE_V | PTE_SW_MAPPED)) != 0
}

// ---------------------------------------------------------------------------
// LoongArch64 4-Level Page Table (`PageTableOps`)
// ---------------------------------------------------------------------------

/// Hardware 4-level LoongArch64 page table (PGD -> PUD -> PMD -> PT) implementing
/// [`PageTableOps`] with 4 KiB and 2 MiB huge-leaf PTE support.
pub struct LoongArchPageTable {
    root_pa: PhysAddr,
    hhdm_offset: u64,
    frame_alloc: Option<&'static dyn FrameAllocatorOps>,
    owned_tables: Vec<FrameRef>,
}

// SAFETY: Page table mutations require `&mut self`; physical frames are globally valid
// and accessed via the invariant HHDM direct map.
unsafe impl Send for LoongArchPageTable {}
unsafe impl Sync for LoongArchPageTable {}

impl LoongArchPageTable {
    /// Allocate a brand-new user page table using the registered global frame allocator.
    pub fn new() -> SysResult<Self> {
        let fa = KernelServices::frame_alloc().ok_or(Errno::ENOMEM)?;
        Self::new_with_allocator(fa, HHDM_OFFSET)
    }

    /// Allocate a brand-new page table backed by a specific [`FrameAllocatorOps`] and HHDM offset.
    pub fn new_with_allocator(
        fa: &'static dyn FrameAllocatorOps,
        hhdm_offset: u64,
    ) -> SysResult<Self> {
        let root_frame = fa.alloc_4k_zeroed()?;
        let root_pa = root_frame.pa();
        let mut owned_tables = Vec::new();
        owned_tables.push(root_frame);
        Ok(Self {
            root_pa,
            hhdm_offset,
            frame_alloc: Some(fa),
            owned_tables,
        })
    }

    /// Wrap an existing non-owned root PGD physical address (e.g., `BOOT_PGD`).
    pub fn from_raw(root_pa: PhysAddr, hhdm_offset: u64) -> Self {
        Self {
            root_pa,
            hhdm_offset,
            frame_alloc: None,
            owned_tables: Vec::new(),
        }
    }

    #[inline]
    fn allocator(&self) -> SysResult<&'static dyn FrameAllocatorOps> {
        self.frame_alloc
            .or_else(KernelServices::frame_alloc)
            .ok_or(Errno::ENOMEM)
    }

    #[inline]
    fn table_ptr(&self, table_pa: PhysAddr) -> *const [u64; PT_ENTRIES] {
        table_pa.to_virt(self.hhdm_offset).as_ptr()
    }

    #[inline]
    fn table_mut_ptr(&self, table_pa: PhysAddr) -> *mut [u64; PT_ENTRIES] {
        table_pa.to_virt(self.hhdm_offset).as_mut_ptr()
    }

    #[inline]
    fn read_entry(&self, table_pa: PhysAddr, idx: usize) -> u64 {
        // SAFETY: `table_pa` is a valid 4 KiB-aligned page table mapped in HHDM.
        unsafe { core::ptr::read_volatile(&(*self.table_ptr(table_pa))[idx]) }
    }

    #[inline]
    fn write_entry(&mut self, table_pa: PhysAddr, idx: usize, val: u64) {
        // SAFETY: `&mut self` grants exclusive access; `table_pa` is a valid 4 KiB table.
        unsafe {
            core::ptr::write_volatile(&mut (*self.table_mut_ptr(table_pa))[idx], val);
        }
    }

    /// Allocate a zeroed 4 KiB child table frame, track ownership, and install it at `parent[idx]`.
    fn alloc_child_table(&mut self, parent_pa: PhysAddr, idx: usize) -> SysResult<PhysAddr> {
        let fa = self.allocator()?;
        let frame = fa.alloc_4k_zeroed()?;
        let child_pa = frame.pa();
        if !child_pa.is_page_aligned() || child_pa.is_null() {
            return Err(Errno::ENOMEM);
        }
        // Order the zeroing of the new child table before publishing its PA into parent[idx].
        dbar_release();
        self.write_entry(parent_pa, idx, child_pa.as_u64() & PTE_PA_4K_MASK);
        self.owned_tables.push(frame);
        Ok(child_pa)
    }

    /// Walk (or allocate) PGD -> PUD -> PMD table physical address for `va`.
    fn ensure_pmd_table(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        let pgd_idx = vpn_index(va, 3);
        let pgd_ent = self.read_entry(self.root_pa, pgd_idx);
        let pud_pa = if is_entry_present(pgd_ent) {
            PhysAddr::new(pgd_ent & PTE_PA_4K_MASK)
        } else {
            self.alloc_child_table(self.root_pa, pgd_idx)?
        };

        let pud_idx = vpn_index(va, 2);
        let pud_ent = self.read_entry(pud_pa, pud_idx);
        let pmd_pa = if is_entry_present(pud_ent) {
            PhysAddr::new(pud_ent & PTE_PA_4K_MASK)
        } else {
            self.alloc_child_table(pud_pa, pud_idx)?
        };

        Ok(pmd_pa)
    }

    /// Read-only walk PGD -> PUD -> PMD table physical address for `va`.
    fn walk_pmd_table(&self, va: VirtAddr) -> Option<PhysAddr> {
        let pgd_ent = self.read_entry(self.root_pa, vpn_index(va, 3));
        if !is_entry_present(pgd_ent) {
            return None;
        }
        let pud_pa = PhysAddr::new(pgd_ent & PTE_PA_4K_MASK);

        let pud_ent = self.read_entry(pud_pa, vpn_index(va, 2));
        if !is_entry_present(pud_ent) {
            return None;
        }
        Some(PhysAddr::new(pud_ent & PTE_PA_4K_MASK))
    }

    /// Split a 2 MiB huge leaf at `pmd_pa[pmd_idx]` into 512 4 KiB leaf PTEs.
    fn split_pmd_entry(&mut self, pmd_pa: PhysAddr, pmd_idx: usize, _base_va: VirtAddr) -> SysResult<PhysAddr> {
        let pmd_ent = self.read_entry(pmd_pa, pmd_idx);
        if !is_pmd_huge(pmd_ent) {
            if is_entry_present(pmd_ent) {
                return Ok(PhysAddr::new(pmd_ent & PTE_PA_4K_MASK));
            }
            return Err(Errno::ENOENT);
        }

        let (base_pa, mut flags) = decode_pte_2m(pmd_ent);
        flags.remove(PageFlags::HUGE);

        let fa = self.allocator()?;
        let pt_frame = fa.alloc_4k_zeroed()?;
        let pt_pa = pt_frame.pa();

        for i in 0..PT_ENTRIES {
            let page_pa = PhysAddr::new(base_pa.as_u64() + (i * PAGE_SIZE) as u64);
            let pte = encode_pte_4k(page_pa, flags);
            self.write_entry(pt_pa, i, pte);
        }

        // Publish all 512 4 KiB PTEs before switching the PMD entry from huge leaf to PT pointer.
        dbar_release();
        self.write_entry(pmd_pa, pmd_idx, pt_pa.as_u64() & PTE_PA_4K_MASK);
        self.owned_tables.push(pt_frame);
        dbar_full();

        // Invalidate the replaced 2 MiB huge TLB entry (and any 4 KiB entries) locally.
        self.flush_tlb_all();
        Ok(pt_pa)
    }
}

impl Drop for LoongArchPageTable {
    fn drop(&mut self) {
        if !self.owned_tables.is_empty() {
            let cur_pgdl = csr::read_pgdl() & PTE_PA_4K_MASK;
            let my_root = self.root_pa.as_u64() & PTE_PA_4K_MASK;
            if my_root != 0 && cur_pgdl == my_root {
                // Switch CSR_PGDL away to the safe static empty BOOT_PGD before freeing tables.
                let safe_pgd = crate::boot::boot_pgd_pa().as_u64() & PTE_PA_4K_MASK;
                csr::write_pgdl(safe_pgd);
                csr::invtlb_all_nonglobal();
                dbar_full();
            }
        }
    }
}

impl PageTableOps for LoongArchPageTable {
    fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        if !va.is_page_aligned() || !pa.is_page_aligned() || va.as_u64() >= USER_VA_END {
            return Err(Errno::EINVAL);
        }

        let pmd_pa = self.ensure_pmd_table(va)?;
        let pmd_idx = vpn_index(va, 1);
        let pmd_ent = self.read_entry(pmd_pa, pmd_idx);

        let pt_pa = if is_pmd_huge(pmd_ent) {
            let huge_base = VirtAddr::new(va.as_u64() & !(HUGE_PAGE_SIZE as u64 - 1));
            self.split_pmd_entry(pmd_pa, pmd_idx, huge_base)?
        } else if is_entry_present(pmd_ent) {
            PhysAddr::new(pmd_ent & PTE_PA_4K_MASK)
        } else {
            self.alloc_child_table(pmd_pa, pmd_idx)?
        };

        let pt_idx = vpn_index(va, 0);
        let pte = encode_pte_4k(pa, flags.difference(PageFlags::HUGE));
        self.write_entry(pt_pa, pt_idx, pte);
        dbar_release();
        self.flush_tlb_page(va);
        Ok(())
    }

    fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        let mask = (HUGE_PAGE_SIZE as u64) - 1;
        if (va.as_u64() & mask) != 0 || (pa.as_u64() & mask) != 0 || va.as_u64() >= USER_VA_END {
            return Err(Errno::EINVAL);
        }

        let pmd_pa = self.ensure_pmd_table(va)?;
        let pmd_idx = vpn_index(va, 1);
        let pmd_ent = self.read_entry(pmd_pa, pmd_idx);
        let mut reclaim_pt: Option<PhysAddr> = None;
        if is_entry_present(pmd_ent) && !is_pmd_huge(pmd_ent) {
            // Reclaim an empty leftover 4 KiB page table (e.g. after `unmap_4k` / `mremap`),
            // while rejecting active 4 KiB mappings with `EEXIST`.
            let pt_pa = PhysAddr::new(pmd_ent & PTE_PA_4K_MASK);
            let has_live = (0..PT_ENTRIES).any(|i| self.read_entry(pt_pa, i) != 0);
            if has_live {
                return Err(Errno::EEXIST);
            }
            reclaim_pt = Some(pt_pa);
        }

        let pte = encode_pte_2m(pa, flags | PageFlags::HUGE);
        self.write_entry(pmd_pa, pmd_idx, pte);
        dbar_release();
        // Flush all non-global TLB entries so any stale 4 KiB V=0 miss entry placed at
        // `huge_base + off` by `.Ltlb_refill_miss` is evicted before returning to user.
        self.flush_tlb_all();
        if let Some(pt_pa) = reclaim_pt {
            if let Some(pos) = self.owned_tables.iter().position(|f| f.pa() == pt_pa) {
                self.owned_tables.swap_remove(pos);
            }
        }
        Ok(())
    }

    fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        if !va.is_page_aligned() || va.as_u64() >= USER_VA_END {
            return Err(Errno::EINVAL);
        }
        let pmd_pa = self.walk_pmd_table(va).ok_or(Errno::ENOENT)?;
        let pmd_idx = vpn_index(va, 1);
        let pmd_ent = self.read_entry(pmd_pa, pmd_idx);
        if !is_entry_present(pmd_ent) {
            return Err(Errno::ENOENT);
        }

        let pt_pa = if is_pmd_huge(pmd_ent) {
            let huge_base = VirtAddr::new(va.as_u64() & !(HUGE_PAGE_SIZE as u64 - 1));
            self.split_pmd_entry(pmd_pa, pmd_idx, huge_base)?
        } else {
            PhysAddr::new(pmd_ent & PTE_PA_4K_MASK)
        };

        let pt_idx = vpn_index(va, 0);
        let pte = self.read_entry(pt_pa, pt_idx);
        if !is_leaf_mapped(pte) {
            return Err(Errno::ENOENT);
        }
        let (pa, _) = decode_pte_4k(pte);
        self.write_entry(pt_pa, pt_idx, 0);
        dbar_full();
        self.flush_tlb_page(va);
        Ok(pa)
    }

    fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        let mask = (HUGE_PAGE_SIZE as u64) - 1;
        if (va.as_u64() & mask) != 0 || va.as_u64() >= USER_VA_END {
            return Err(Errno::EINVAL);
        }
        let pmd_pa = self.walk_pmd_table(va).ok_or(Errno::ENOENT)?;
        let pmd_idx = vpn_index(va, 1);
        let pmd_ent = self.read_entry(pmd_pa, pmd_idx);
        if !is_pmd_huge(pmd_ent) {
            return Err(Errno::ENOENT);
        }

        let (pa, _) = decode_pte_2m(pmd_ent);
        self.write_entry(pmd_pa, pmd_idx, 0);
        dbar_full();
        self.flush_tlb_all();
        Ok(pa)
    }

    fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
        if va.as_u64() >= USER_VA_END {
            return Err(Errno::EINVAL);
        }
        let huge_base = VirtAddr::new(va.as_u64() & !((HUGE_PAGE_SIZE as u64) - 1));
        let pmd_pa = self.walk_pmd_table(huge_base).ok_or(Errno::ENOENT)?;
        let pmd_idx = vpn_index(huge_base, 1);
        let _ = self.split_pmd_entry(pmd_pa, pmd_idx, huge_base)?;
        Ok(())
    }

    fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
        if !va.is_page_aligned() || (len & (PAGE_SIZE - 1)) != 0 || va.as_u64() >= USER_VA_END {
            return Err(Errno::EINVAL);
        }
        if len == 0 {
            return Ok(());
        }

        let mut cur = va.as_u64();
        let end = cur.checked_add(len as u64).ok_or(Errno::EINVAL)?;
        if end > USER_VA_END {
            return Err(Errno::EINVAL);
        }
        let huge_mask = (HUGE_PAGE_SIZE as u64) - 1;

        while cur < end {
            let cur_va = VirtAddr::new(cur);
            let Some(pmd_pa) = self.walk_pmd_table(cur_va) else {
                // Skip entire unmapped 2 MiB PMD region.
                cur = (cur & !huge_mask).saturating_add(HUGE_PAGE_SIZE as u64);
                continue;
            };
            let pmd_idx = vpn_index(cur_va, 1);
            let pmd_ent = self.read_entry(pmd_pa, pmd_idx);
            if !is_entry_present(pmd_ent) {
                cur = (cur & !huge_mask).saturating_add(HUGE_PAGE_SIZE as u64);
                continue;
            }

            if is_pmd_huge(pmd_ent) {
                if (cur & huge_mask) == 0 && (end - cur) >= HUGE_PAGE_SIZE as u64 {
                    // Full 2 MiB huge page covered: update huge PTE in place.
                    let (pa, _) = decode_pte_2m(pmd_ent);
                    let new_pte = encode_pte_2m(pa, flags | PageFlags::HUGE);
                    self.write_entry(pmd_pa, pmd_idx, new_pte);
                    dbar_release();
                    self.flush_tlb_all();
                    cur += HUGE_PAGE_SIZE as u64;
                    continue;
                }
                // Partial 2 MiB range: split huge page into 4 KiB pages first.
                let huge_base = VirtAddr::new(cur & !huge_mask);
                let _ = self.split_pmd_entry(pmd_pa, pmd_idx, huge_base)?;
            }

            // Re-read PMD (now guaranteed non-huge PT pointer) and protect 4 KiB entry.
            let pmd_now = self.read_entry(pmd_pa, pmd_idx);
            let pt_pa = PhysAddr::new(pmd_now & PTE_PA_4K_MASK);
            let pt_idx = vpn_index(cur_va, 0);
            let pte = self.read_entry(pt_pa, pt_idx);
            if is_leaf_mapped(pte) {
                let (pa, _) = decode_pte_4k(pte);
                let new_pte = encode_pte_4k(pa, flags.difference(PageFlags::HUGE));
                self.write_entry(pt_pa, pt_idx, new_pte);
                dbar_release();
                self.flush_tlb_page(cur_va);
            }
            cur += PAGE_SIZE as u64;
        }
        Ok(())
    }

    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
        if va.as_u64() >= USER_VA_END {
            return None;
        }
        let pmd_pa = self.walk_pmd_table(va)?;
        let pmd_ent = self.read_entry(pmd_pa, vpn_index(va, 1));
        if !is_entry_present(pmd_ent) {
            return None;
        }
        if is_pmd_huge(pmd_ent) {
            let (base_pa, flags) = decode_pte_2m(pmd_ent);
            let off = va.as_u64() & ((1u64 << HUGE_PAGE_SHIFT) - 1);
            return Some((PhysAddr::new(base_pa.as_u64() + off), flags));
        }

        let pt_pa = PhysAddr::new(pmd_ent & PTE_PA_4K_MASK);
        let pte = self.read_entry(pt_pa, vpn_index(va, 0));
        if !is_leaf_mapped(pte) {
            return None;
        }
        let (base_pa, flags) = decode_pte_4k(pte);
        let off = va.as_u64() & ((1u64 << PAGE_SHIFT) - 1);
        Some((PhysAddr::new(base_pa.as_u64() + off), flags))
    }

    #[inline]
    fn root_pa(&self) -> PhysAddr {
        self.root_pa
    }

    fn activate(&self) {
        let new_pgdl = self.root_pa.as_u64() & PTE_PA_4K_MASK;
        let old_pgdl = csr::read_pgdl();
        if new_pgdl != old_pgdl {
            csr::write_pgdl(new_pgdl);
            csr::invtlb_all_nonglobal();
            dbar_full();
        }
    }

    #[inline]
    fn flush_tlb_page(&self, va: VirtAddr) {
        let asid = csr::read_asid();
        csr::invtlb_va_all(asid, va.as_u64() & !(PAGE_SIZE as u64 - 1));
        dbar_full();
    }

    #[inline]
    fn flush_tlb_all(&self) {
        csr::invtlb_all_nonglobal();
        dbar_full();
    }
}

// ---------------------------------------------------------------------------
// Local + Remote TLB flush convenience helpers
// ---------------------------------------------------------------------------

/// Invalidate one virtual page locally on the current CPU.
#[inline]
pub fn flush_tlb_local_page(va: VirtAddr) {
    let asid = csr::read_asid();
    csr::invtlb_va_all(asid, va.as_u64() & !(PAGE_SIZE as u64 - 1));
    dbar_full();
}

/// Invalidate all non-global TLB entries locally on the current CPU.
#[inline]
pub fn flush_tlb_local_all() {
    csr::invtlb_all_nonglobal();
    dbar_full();
}

/// Flush TLB entries locally and across all online CPUs in `cpu_mask`.
pub fn flush_tlb_shootdown(cpu_mask: u64, va: VirtAddr, len: usize) {
    match crate::smp::tlb_page_span(va, len) {
        Some((start, pages)) if pages <= 16 => {
            let asid = csr::read_asid();
            for i in 0..pages {
                csr::invtlb_va_all(asid, start.wrapping_add((i * PAGE_SIZE) as u64));
            }
            dbar_full();
        }
        _ => {
            flush_tlb_local_all();
        }
    }
    crate::smp::remote_tlb_flush(cpu_mask, va, len);
}

// ---------------------------------------------------------------------------
// Fast Assembly TLB Refill Handler (`CSR_TLBRENTRY`, 4 KiB aligned)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
core::arch::global_asm!(
    r#"
    .section .text.tlb_refill, "ax"
    .globl tlb_refill_entry_la64
    .p2align 12
tlb_refill_entry_la64:
    // Hardware enters TLB refill in DA mode (physical addressing).
    // Only $t0 is used; saved & restored through CSR_TLBRSAVE (0x8B).
    csrwr   $t0, 0x8b
    csrrd   $t0, 0x1b              // CSR_PGD selects PGDL or PGDH from TLBRBADV[63]
    beqz    $t0, .Ltlb_refill_miss

    lddir   $t0, $t0, 3            // Level 3: PGD (bits [47:39])
    beqz    $t0, .Ltlb_refill_miss

    lddir   $t0, $t0, 2            // Level 2: PUD (bits [38:30])
    beqz    $t0, .Ltlb_refill_miss

    lddir   $t0, $t0, 1            // Level 1: PMD (bits [29:21]); H bit 6 => 2 MiB huge leaf!
    beqz    $t0, .Ltlb_refill_miss

    // Hardware ldpte transparently fills both 4 KiB pairs (PS=12) and
    // 2 MiB huge-leaf pairs (PS=20, 1 MiB even + 1 MiB odd).
    ldpte   $t0, 0
    ldpte   $t0, 1
    tlbfill
    csrrd   $t0, 0x8b
    ertn

.Ltlb_refill_miss:
    // Missing intermediate directory: install an invalid (V=0) 4 KiB TLB entry
    // preserving TLBREHI.VPPN so the CPU re-executes and traps PIL/PIS/PIF to EENTRY.
    csrrd   $t0, 0x8e              // TLBREHI
    srli.d  $t0, $t0, 6
    slli.d  $t0, $t0, 6            // clear PS[5:0], keep VPPN
    ori     $t0, $t0, 12           // PS = 12 (4 KiB)
    csrwr   $t0, 0x8e              // TLBREHI
    csrwr   $zero, 0x8c            // TLBRELO0 = 0 (invalid)
    csrwr   $zero, 0x8d            // TLBRELO1 = 0 (invalid)
    tlbfill
    csrrd   $t0, 0x8b
    ertn
    "#
);
