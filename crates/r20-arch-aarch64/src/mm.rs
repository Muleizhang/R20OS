//! AArch64 4-level 48-bit VMSAv8-64 page table management (`PageTableOps`) with 4 KiB pages,
//! 2 MiB L2 block mappings, Break-Before-Make `split_2m`, and inner-shareable `tlbi vae1is`.

use alloc::alloc::{alloc_zeroed, dealloc, Layout};
use alloc::boxed::Box;

use r20_core::addr::{
    checked_align_up_u64, PageFlags, PhysAddr, VirtAddr, GIGA_PAGE_SIZE, HUGE_PAGE_SIZE, PAGE_SIZE,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::PageTableOps;
use r20_core::services::KernelServices;

#[cfg(all(target_arch = "aarch64", target_os = "none"))]
use crate::HHDM_OFFSET;

// =============================================================================
// Architectural Memory Attribute & Translation Control Constants
// =============================================================================

/// MAIR_EL1 attribute indices.
pub const MAIR_IDX_DEVICE: u64 = 0; // 0x00: Device-nGnRnE
pub const MAIR_IDX_NORMAL: u64 = 1; // 0xFF: Normal Outer/Inner WB RWA
pub const MAIR_IDX_NORMAL_NC: u64 = 2; // 0x44: Normal Outer/Inner Non-Cacheable / Write-Combine
pub const MAIR_IDX_DEVICE_GRE: u64 = 3; // 0x0C: Device-GRE

/// Full `MAIR_EL1` register encoding matching indices 0..=3 above.
pub const MAIR_EL1_VALUE: u64 =
    (0x00 << 0) | (0xFF << 8) | (0x44 << 16) | (0x0C << 24);

/// Base `TCR_EL1` value for 48-bit VA (`T0SZ=16`, `T1SZ=16`), 4 KiB granule (`TG0=0`, `TG1=2`),
/// Inner Shareable WBWA walks. `IPS` (`[34:32]`) is filled dynamically from `ID_AA64MMFR0_EL1`.
pub const TCR_EL1_BASE: u64 = 16 // T0SZ = 16 (48-bit TTBR0)
    | (1 << 8) // IRGN0 = WB RWA
    | (1 << 10) // ORGN0 = WB RWA
    | (3 << 12) // SH0 = Inner Shareable
    | (0 << 14) // TG0 = 4 KiB
    | (16 << 16) // T1SZ = 16 (48-bit TTBR1)
    | (1 << 24) // IRGN1 = WB RWA
    | (1 << 26) // ORGN1 = WB RWA
    | (3 << 28) // SH1 = Inner Shareable
    | (2 << 30); // TG1 = 4 KiB

const _: () = assert!(TCR_EL1_BASE == 0xB510_3510);

// =============================================================================
// VMSAv8-64 Descriptor Bit Definitions (4 KiB Granule)
// =============================================================================

pub const PTE_VALID: u64 = 1 << 0;
pub const PTE_TABLE_OR_PAGE: u64 = 1 << 1;

/// L0/L1/L2 Table descriptor type (`0b11`).
pub const PTE_TYPE_TABLE: u64 = PTE_VALID | PTE_TABLE_OR_PAGE;
/// L1/L2 Block descriptor type (`0b01`).
pub const PTE_TYPE_BLOCK: u64 = PTE_VALID;
/// L3 Page descriptor type (`0b11`).
pub const PTE_TYPE_PAGE: u64 = PTE_VALID | PTE_TABLE_OR_PAGE;
/// Descriptor type mask (`[1:0]`).
pub const PTE_TYPE_MASK: u64 = 0b11;

pub const PTE_ATTR_SHIFT: u64 = 2;
pub const PTE_ATTR_MASK: u64 = 0b111 << PTE_ATTR_SHIFT;

/// Access permissions (`AP[2:1]` at bits `[7:6]`).
pub const PTE_AP_RW_EL1: u64 = 0b00 << 6;
pub const PTE_AP_RW_ALL: u64 = 0b01 << 6;
pub const PTE_AP_RO_EL1: u64 = 0b10 << 6;
pub const PTE_AP_RO_ALL: u64 = 0b11 << 6;
pub const PTE_AP_MASK: u64 = 0b11 << 6;

/// Shareability (`SH[1:0]` at bits `[9:8]`).
pub const PTE_SH_NONE: u64 = 0b00 << 8;
pub const PTE_SH_OSH: u64 = 0b10 << 8;
pub const PTE_SH_ISH: u64 = 0b11 << 8;

/// Access flag (`AF`, bit 10) — required for valid mappings without AF faults.
pub const PTE_AF: u64 = 1 << 10;
/// Not Global (`nG`, bit 11) — set on per-process user mappings.
pub const PTE_NG: u64 = 1 << 11;

/// Physical address field masks for 48-bit output addresses (`[47:12]`).
pub const PTE_ADDR_MASK_4K: u64 = 0x0000_FFFF_FFFF_F000;
pub const PTE_ADDR_MASK_2M: u64 = 0x0000_FFFF_FFE0_0000;
pub const PTE_ADDR_MASK_1G: u64 = 0x0000_FFFF_C000_0000;

/// Execute-Never bits.
pub const PTE_PXN: u64 = 1 << 53;
pub const PTE_UXN: u64 = 1 << 54;

/// Software-defined PTE bits `[58:55]`.
pub const PTE_SW_COW: u64 = 1 << 55;
pub const PTE_SW_DIRTY: u64 = 1 << 56;
pub const PTE_SW_ACCESSED: u64 = 1 << 57;
/// Marks a `PROT_NONE` mapping whose PA is preserved while `PTE_VALID == 0`.
pub const PTE_SW_PROT_NONE: u64 = 1 << 58;

const ENTRIES_PER_TABLE: usize = 512;
const USER_VA_LIMIT: u64 = 0x0001_0000_0000_0000;

/// Permanently zeroed 4 KiB-aligned empty L0 table used as a safe fallback for `TTBR0_EL1`
/// when an active user `Aarch64PageTable` is dropped.
#[repr(C, align(4096))]
struct EmptyL0Table([u64; ENTRIES_PER_TABLE]);

static EMPTY_TTBR0_L0: EmptyL0Table = EmptyL0Table([0; ENTRIES_PER_TABLE]);

/// Return the physical address of [`EMPTY_TTBR0_L0`].
#[inline]
pub fn empty_ttbr0_pa() -> PhysAddr {
    let va = core::ptr::addr_of!(EMPTY_TTBR0_L0) as u64;
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        PhysAddr::new(va.saturating_sub(HHDM_OFFSET))
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        PhysAddr::new(va)
    }
}

// =============================================================================
// Descriptor Encoding & Decoding
// =============================================================================

#[inline]
pub const fn l0_index(va: u64) -> usize {
    ((va >> 39) & 0x1FF) as usize
}

#[inline]
pub const fn l1_index(va: u64) -> usize {
    ((va >> 30) & 0x1FF) as usize
}

#[inline]
pub const fn l2_index(va: u64) -> usize {
    ((va >> 21) & 0x1FF) as usize
}

#[inline]
pub const fn l3_index(va: u64) -> usize {
    ((va >> 12) & 0x1FF) as usize
}

/// Encode architecture-neutral [`PageFlags`] into AArch64 PTE attribute bits (excluding type `[1:0]` and PA).
pub const fn encode_pte_attrs(flags: PageFlags) -> u64 {
    let mut attr: u64 = PTE_AF;

    // Memory type & shareability.
    if flags.contains(PageFlags::DEVICE) {
        attr |= (MAIR_IDX_DEVICE << PTE_ATTR_SHIFT) | PTE_SH_NONE;
    } else if flags.contains(PageFlags::NO_CACHE) || flags.contains(PageFlags::WRITE_COMBINE) {
        attr |= (MAIR_IDX_NORMAL_NC << PTE_ATTR_SHIFT) | PTE_SH_ISH;
    } else {
        attr |= (MAIR_IDX_NORMAL << PTE_ATTR_SHIFT) | PTE_SH_ISH;
    }

    // Access permissions & Execute-Never (strict W^X / PXN enforcement).
    let is_user = flags.contains(PageFlags::USER);
    let is_write = flags.contains(PageFlags::WRITE);
    let is_exec = flags.contains(PageFlags::EXEC);

    if is_user {
        attr |= if is_write { PTE_AP_RW_ALL } else { PTE_AP_RO_ALL };
        // Kernel must never execute user mappings (hardware PXN).
        attr |= PTE_PXN;
        if !is_exec {
            attr |= PTE_UXN;
        }
    } else {
        attr |= if is_write { PTE_AP_RW_EL1 } else { PTE_AP_RO_EL1 };
        // Userspace must never execute kernel mappings.
        attr |= PTE_UXN;
        if !is_exec {
            attr |= PTE_PXN;
        }
    }

    if !flags.contains(PageFlags::GLOBAL) {
        attr |= PTE_NG;
    }

    if flags.contains(PageFlags::COW) {
        attr |= PTE_SW_COW;
    }
    if flags.contains(PageFlags::DIRTY) {
        attr |= PTE_SW_DIRTY;
    }
    if flags.contains(PageFlags::ACCESSED) {
        attr |= PTE_SW_ACCESSED;
    }

    attr
}

/// Encode a 4 KiB L3 page descriptor. If `PRESENT` is cleared (e.g. `PROT_NONE`), clears `PTE_VALID`
/// while marking `PTE_SW_PROT_NONE` so the physical address is retained for future `protect`/`unmap`.
pub const fn encode_pte_4k(pa: PhysAddr, flags: PageFlags) -> u64 {
    let addr = pa.as_u64() & PTE_ADDR_MASK_4K;
    let attrs = encode_pte_attrs(flags);
    if flags.contains(PageFlags::PRESENT) {
        addr | attrs | PTE_TYPE_PAGE
    } else {
        addr | attrs | PTE_SW_PROT_NONE
    }
}

/// Encode a 2 MiB L2 block descriptor.
pub const fn encode_pte_2m(pa: PhysAddr, flags: PageFlags) -> u64 {
    let addr = pa.as_u64() & PTE_ADDR_MASK_2M;
    let attrs = encode_pte_attrs(flags);
    if flags.contains(PageFlags::PRESENT) {
        addr | attrs | PTE_TYPE_BLOCK
    } else {
        addr | attrs | PTE_SW_PROT_NONE
    }
}

/// Decode an AArch64 leaf descriptor (4 KiB page or 2 MiB/1 GiB block) back into [`PageFlags`].
pub const fn decode_pte_flags(entry: u64, is_huge: bool) -> PageFlags {
    let mut bits: u64 = 0;

    if (entry & PTE_VALID) != 0 {
        bits |= PageFlags::PRESENT.bits() | PageFlags::READ.bits();
    }

    let ap = entry & PTE_AP_MASK;
    match ap {
        PTE_AP_RW_ALL => {
            bits |= PageFlags::USER.bits() | PageFlags::WRITE.bits();
        }
        PTE_AP_RO_ALL => {
            bits |= PageFlags::USER.bits();
        }
        PTE_AP_RW_EL1 => {
            bits |= PageFlags::WRITE.bits();
        }
        PTE_AP_RO_EL1 => {}
        _ => {}
    }

    let is_user = (bits & PageFlags::USER.bits()) != 0;
    if is_user {
        if (entry & PTE_UXN) == 0 {
            bits |= PageFlags::EXEC.bits();
        }
    } else if (entry & PTE_PXN) == 0 {
        bits |= PageFlags::EXEC.bits();
    }

    if (entry & PTE_NG) == 0 {
        bits |= PageFlags::GLOBAL.bits();
    }

    if is_huge {
        bits |= PageFlags::HUGE.bits();
    }

    let attr_idx = (entry & PTE_ATTR_MASK) >> PTE_ATTR_SHIFT;
    match attr_idx {
        MAIR_IDX_DEVICE | MAIR_IDX_DEVICE_GRE => {
            bits |= PageFlags::DEVICE.bits();
        }
        MAIR_IDX_NORMAL_NC => {
            bits |= PageFlags::NO_CACHE.bits();
        }
        _ => {}
    }

    if (entry & PTE_SW_COW) != 0 {
        bits |= PageFlags::COW.bits();
    }
    if (entry & PTE_SW_DIRTY) != 0 {
        bits |= PageFlags::DIRTY.bits();
    }
    if (entry & PTE_SW_ACCESSED) != 0 || (entry & PTE_AF) != 0 {
        bits |= PageFlags::ACCESSED.bits();
    }

    PageFlags::from_bits_truncate(bits)
}

// =============================================================================
// Hardware TLB Invalidation & Barriers
// =============================================================================

/// Broadcast inner-shareable TLB invalidation for a single 4 KiB/2 MiB virtual address (`tlbi vae1is`).
#[inline]
pub fn tlbi_vae1is(va: VirtAddr) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        // VA[55:12] in bits [43:0], ASID = 0 in bits [63:48].
        let operand = (va.as_u64() >> 12) & 0x0000_0FFF_FFFF_FFFF;
        core::arch::asm!(
            "dsb ishst",
            "tlbi vae1is, {op}",
            "dsb ish",
            "isb",
            op = in(reg) operand,
            options(nostack, preserves_flags)
        );
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = va;
    }
}

/// Broadcast inner-shareable full EL1 TLB invalidation (`tlbi vmalle1is`).
#[inline]
pub fn tlbi_vmalle1is() {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!(
            "dsb ishst",
            "tlbi vmalle1is",
            "dsb ish",
            "isb",
            options(nostack, preserves_flags)
        );
    }
}

/// Local-CPU EL1 TLB invalidation (`tlbi vmalle1`).
#[inline]
pub fn tlbi_vmalle1_local() {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!(
            "dsb nshst",
            "tlbi vmalle1",
            "dsb nsh",
            "isb",
            options(nostack, preserves_flags)
        );
    }
}

/// Inner-shareable hardware-broadcast remote TLB flush over `[va, va + len)`.
///
/// On ARMv8-A, `tlbi vae1is` / `tlbi vmalle1is` broadcasts TLB invalidations across all CPUs
/// in the Inner Shareable domain in hardware, avoiding cross-CPU IPI storms.
pub fn remote_tlb_flush(_cpu_mask: u64, va: VirtAddr, len: usize) {
    if len == 0 || len > 64 * PAGE_SIZE {
        tlbi_vmalle1is();
        return;
    }
    let start = va.page_align_down().as_u64();
    let Some(end_raw) = va.as_u64().checked_add(len as u64) else {
        tlbi_vmalle1is();
        return;
    };
    let Some(end) = checked_align_up_u64(end_raw, PAGE_SIZE as u64) else {
        tlbi_vmalle1is();
        return;
    };

    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!("dsb ishst", options(nostack, preserves_flags));
        let mut cur = start;
        while cur < end {
            let operand = (cur >> 12) & 0x0000_0FFF_FFFF_FFFF;
            core::arch::asm!("tlbi vae1is, {}", in(reg) operand, options(nostack, preserves_flags));
            cur += PAGE_SIZE as u64;
        }
        core::arch::asm!("dsb ish; isb", options(nostack, preserves_flags));
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = (start, end);
    }
}

#[inline]
fn dsb_ishst() {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!("dsb ishst", options(nostack, preserves_flags));
    }
}

/// Write `TTBR0_EL1` and invalidate local EL1 TLB (`tlbi vmalle1` + `dsb ish` + `isb`) so no
/// stale ASID=0 entries linger across address-space switches or idle kernel transitions.
#[inline]
pub fn write_ttbr0(root_pa: PhysAddr) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        core::arch::asm!(
            "msr ttbr0_el1, {pa}",
            "isb",
            "tlbi vmalle1",
            "dsb ish",
            "isb",
            pa = in(reg) root_pa.as_u64() & PTE_ADDR_MASK_4K,
            options(nostack, preserves_flags)
        );
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = root_pa;
    }
}

/// Switch `TTBR0_EL1` to the permanently zeroed empty L0 table with full local TLB invalidation
/// (`tlbi vmalle1` + `dsb ish` + `isb`). Intended for `r20-kernel`'s `activate_kernel_page_table`.
#[inline]
pub fn activate_empty_ttbr0() {
    write_ttbr0(empty_ttbr0_pa());
}

/// Read current `TTBR0_EL1` physical root address.
#[inline]
pub fn read_ttbr0() -> PhysAddr {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    unsafe {
        let val: u64;
        core::arch::asm!("mrs {}, ttbr0_el1", out(reg) val, options(nomem, nostack, preserves_flags));
        PhysAddr::new(val & PTE_ADDR_MASK_4K)
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        PhysAddr::ZERO
    }
}

// =============================================================================
// 4-Level 48-Bit Page Table Implementation (`PageTableOps`)
// =============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum TableAllocMode {
    /// Allocate 4 KiB table frames via `KernelServices::frame_alloc()`, accessed via `hhdm_offset`.
    FrameAlloc,
    /// Allocate 4 KiB-aligned table pages via global `alloc` (host tests or pre-MM bootstrap).
    HeapFallback,
}

/// 4-level 48-bit AArch64 page table (`TTBR0` user space or `TTBR1` kernel space).
pub struct Aarch64PageTable {
    root_pa: PhysAddr,
    hhdm_offset: u64,
    alloc_mode: TableAllocMode,
    owned_root: bool,
    is_kernel: bool,
}

// SAFETY: Page table mutation is synchronized by the owning `AddressSpace` / caller (`&mut self`).
unsafe impl Send for Aarch64PageTable {}
unsafe impl Sync for Aarch64PageTable {}

impl Aarch64PageTable {
    /// Allocate a fresh zeroed 4-level user (`TTBR0_EL1`) page table.
    ///
    /// Note: Because R20 keeps the kernel permanently mapped in `TTBR1_EL1`, user `TTBR0_EL1`
    /// roots start completely empty — zero kernel-half copying needed!
    pub fn new_user() -> SysResult<Self> {
        let alloc_mode = if KernelServices::frame_alloc().is_some() {
            TableAllocMode::FrameAlloc
        } else {
            TableAllocMode::HeapFallback
        };
        #[cfg(all(target_arch = "aarch64", target_os = "none"))]
        let hhdm_offset = HHDM_OFFSET;
        #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
        let hhdm_offset = 0;

        let root_pa = Self::alloc_table_raw(alloc_mode, hhdm_offset)?;
        Ok(Self {
            root_pa,
            hhdm_offset,
            alloc_mode,
            owned_root: true,
            is_kernel: false,
        })
    }

    /// Allocate a boxed `dyn PageTableOps` for `ArchHalOps::new_user_page_table`.
    pub fn new_user_boxed() -> SysResult<Box<dyn PageTableOps>> {
        Ok(Box::new(Self::new_user()?))
    }

    /// Wrap an existing physical L0 root (e.g. `BOOT_TTBR1_L0`) without taking ownership.
    ///
    /// # Safety
    /// `root_pa` must point to a valid 4 KiB-aligned L0 page table accessible via `hhdm_offset`.
    pub unsafe fn from_existing(root_pa: PhysAddr, hhdm_offset: u64, is_kernel: bool) -> Self {
        let alloc_mode = if KernelServices::frame_alloc().is_some() {
            TableAllocMode::FrameAlloc
        } else {
            TableAllocMode::HeapFallback
        };
        Self {
            root_pa,
            hhdm_offset,
            alloc_mode,
            owned_root: false,
            is_kernel,
        }
    }

    fn alloc_table_raw(mode: TableAllocMode, hhdm_offset: u64) -> SysResult<PhysAddr> {
        match mode {
            TableAllocMode::FrameAlloc => {
                let fa = KernelServices::frame_alloc().ok_or(Errno::ENOMEM)?;
                let frame = fa.alloc_4k_zeroed()?;
                Ok(frame.into_raw())
            }
            TableAllocMode::HeapFallback => {
                let layout = Layout::from_size_align(PAGE_SIZE, PAGE_SIZE)
                    .map_err(|_| Errno::EINVAL)?;
                // SAFETY: layout has non-zero 4 KiB size and 4 KiB alignment.
                let ptr = unsafe { alloc_zeroed(layout) };
                if ptr.is_null() {
                    return Err(Errno::ENOMEM);
                }
                Ok(PhysAddr::new((ptr as usize as u64).wrapping_sub(hhdm_offset)))
            }
        }
    }

    fn free_table_raw(mode: TableAllocMode, hhdm_offset: u64, pa: PhysAddr) {
        if pa.is_null() {
            return;
        }
        match mode {
            TableAllocMode::FrameAlloc => {
                if let Some(fa) = KernelServices::frame_alloc() {
                    let _ = fa.dec_ref(pa);
                }
            }
            TableAllocMode::HeapFallback => {
                if let Ok(layout) = Layout::from_size_align(PAGE_SIZE, PAGE_SIZE) {
                    // SAFETY: `pa` was allocated by `alloc_zeroed(layout)` in `HeapFallback` mode.
                    unsafe {
                        dealloc(pa.to_virt(hhdm_offset).as_usize() as *mut u8, layout);
                    }
                }
            }
        }
    }

    #[inline]
    fn table_ptr(&self, table_pa: PhysAddr) -> *const [u64; ENTRIES_PER_TABLE] {
        table_pa.to_virt(self.hhdm_offset).as_ptr()
    }

    #[inline]
    fn table_ptr_mut(&mut self, table_pa: PhysAddr) -> *mut [u64; ENTRIES_PER_TABLE] {
        table_pa.to_virt(self.hhdm_offset).as_mut_ptr()
    }

    #[inline]
    fn read_entry(&self, table_pa: PhysAddr, idx: usize) -> u64 {
        // SAFETY: `table_pa` is a valid 4 KiB page table mapped in HHDM/identity memory and `idx < 512`.
        unsafe { core::ptr::read_volatile(&(*self.table_ptr(table_pa))[idx]) }
    }

    #[inline]
    fn write_entry(&mut self, table_pa: PhysAddr, idx: usize, val: u64) {
        // SAFETY: `&mut self` grants exclusive access; volatile write ensures visibility to MMU walker.
        unsafe {
            core::ptr::write_volatile(&mut (*self.table_ptr_mut(table_pa))[idx], val);
        }
    }

    #[inline]
    fn validate_va(&self, va: VirtAddr) -> SysResult<()> {
        let raw = va.as_u64();
        if self.is_kernel {
            if (raw >> 48) != 0xFFFF {
                return Err(Errno::EINVAL);
            }
        } else if raw >= USER_VA_LIMIT {
            return Err(Errno::EINVAL);
        }
        Ok(())
    }

    /// Walk to the next table level, allocating a zeroed table if the entry is completely empty (`0`).
    /// Returns `Err(Errno::EEXIST)` if the slot holds any block or `PROT_NONE` descriptor.
    fn get_or_create_next_table(&mut self, table_pa: PhysAddr, idx: usize) -> SysResult<PhysAddr> {
        let entry = self.read_entry(table_pa, idx);
        if entry == 0 {
            let child_pa = Self::alloc_table_raw(self.alloc_mode, self.hhdm_offset)?;
            dsb_ishst();
            self.write_entry(
                table_pa,
                idx,
                (child_pa.as_u64() & PTE_ADDR_MASK_4K) | PTE_TYPE_TABLE,
            );
            dsb_ishst();
            Ok(child_pa)
        } else if (entry & PTE_TYPE_MASK) == PTE_TYPE_TABLE {
            Ok(PhysAddr::new(entry & PTE_ADDR_MASK_4K))
        } else {
            Err(Errno::EEXIST)
        }
    }

    /// Walk to the next table level without allocating.
    fn get_next_table(&self, table_pa: PhysAddr, idx: usize) -> Option<PhysAddr> {
        let entry = self.read_entry(table_pa, idx);
        if (entry & PTE_TYPE_MASK) == PTE_TYPE_TABLE {
            Some(PhysAddr::new(entry & PTE_ADDR_MASK_4K))
        } else {
            None
        }
    }

    /// Recursively free intermediate page tables below `table_pa` (at `level` in `0..3`),
    /// never freeing mapped leaf physical frames.
    fn free_subtree(mode: TableAllocMode, hhdm_offset: u64, table_pa: PhysAddr, level: usize) {
        if level < 3 {
            let ptr = table_pa.to_virt(hhdm_offset).as_ptr::<[u64; ENTRIES_PER_TABLE]>();
            for idx in 0..ENTRIES_PER_TABLE {
                // SAFETY: `table_pa` is a valid page table owned by this `Aarch64PageTable`.
                let entry = unsafe { core::ptr::read_volatile(&(*ptr)[idx]) };
                if (entry & PTE_TYPE_MASK) == PTE_TYPE_TABLE {
                    let child_pa = PhysAddr::new(entry & PTE_ADDR_MASK_4K);
                    Self::free_subtree(mode, hhdm_offset, child_pa, level + 1);
                }
            }
        }
        Self::free_table_raw(mode, hhdm_offset, table_pa);
    }
}

impl Drop for Aarch64PageTable {
    fn drop(&mut self) {
        if self.owned_root && !self.root_pa.is_null() {
            // Never free a user L0 root while it is active in `TTBR0_EL1` on the current CPU.
            if !self.is_kernel && read_ttbr0() == self.root_pa {
                write_ttbr0(empty_ttbr0_pa());
            }
            // Broadcast TLB invalidation before reclaiming page-table pages.
            tlbi_vmalle1is();
            Self::free_subtree(self.alloc_mode, self.hhdm_offset, self.root_pa, 0);
            self.root_pa = PhysAddr::ZERO;
        }
    }
}

impl PageTableOps for Aarch64PageTable {
    fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        self.validate_va(va)?;
        if !va.is_page_aligned() || !pa.is_page_aligned() {
            return Err(Errno::EINVAL);
        }

        let raw = va.as_u64();
        let l1 = self.get_or_create_next_table(self.root_pa, l0_index(raw))?;
        let l2 = self.get_or_create_next_table(l1, l1_index(raw))?;

        // If an existing 2 MiB block (present OR PROT_NONE) covers this VA, split it into 4 KiB pages.
        let l2e = self.read_entry(l2, l2_index(raw));
        if (l2e & PTE_TYPE_MASK) == PTE_TYPE_BLOCK
            || ((l2e & PTE_VALID) == 0 && (l2e & PTE_SW_PROT_NONE) != 0)
        {
            self.split_2m(va)?;
        }

        let l3 = self.get_or_create_next_table(l2, l2_index(raw))?;
        let idx = l3_index(raw);
        let old = self.read_entry(l3, idx);
        let pte = encode_pte_4k(pa, flags);
        if (old & PTE_VALID) != 0 {
            // ARMv8-A Break-Before-Make when replacing the output address of a valid 4 KiB PTE.
            if (old & PTE_ADDR_MASK_4K) != (pte & PTE_ADDR_MASK_4K) {
                self.write_entry(l3, idx, 0);
                tlbi_vae1is(va);
            }
            self.write_entry(l3, idx, pte);
            tlbi_vae1is(va);
        } else {
            // Fresh translation from invalid/non-present PTE: ARMv8-A never caches invalid PTEs.
            self.write_entry(l3, idx, pte);
            dsb_ishst();
        }
        Ok(())
    }

    fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        self.validate_va(va)?;
        if !va.is_aligned(HUGE_PAGE_SIZE as u64) || !pa.is_aligned(HUGE_PAGE_SIZE as u64) {
            return Err(Errno::EINVAL);
        }

        let raw = va.as_u64();
        let l1 = self.get_or_create_next_table(self.root_pa, l0_index(raw))?;
        let l2 = self.get_or_create_next_table(l1, l1_index(raw))?;
        let idx = l2_index(raw);

        let existing = self.read_entry(l2, idx);
        let mut reclaim_l3: Option<PhysAddr> = None;
        if (existing & PTE_TYPE_MASK) == PTE_TYPE_TABLE {
            // Reclaim an empty leftover L3 table (e.g. after `unmap_4k` / `mremap`),
            // while rejecting live 4 KiB mappings with `EEXIST`.
            let l3_pa = PhysAddr::new(existing & PTE_ADDR_MASK_4K);
            let has_live = (0..ENTRIES_PER_TABLE).any(|i| self.read_entry(l3_pa, i) != 0);
            if has_live {
                return Err(Errno::EEXIST);
            }
            reclaim_l3 = Some(l3_pa);
        }

        // Break-Before-Make if overwriting an existing 2 MiB block or empty L3 table pointer.
        // ARMv8-A D5.10.2: a 2 MiB block may be cached as smaller 4 KiB TLB entries across the
        // entire 2 MiB range, so use `tlbi_vmalle1is()` rather than a single 4 KiB `tlbi vae1is`.
        if (existing & PTE_VALID) != 0 {
            self.write_entry(l2, idx, 0);
            tlbi_vmalle1is();
        }
        if let Some(l3_pa) = reclaim_l3 {
            Self::free_table_raw(self.alloc_mode, self.hhdm_offset, l3_pa);
        }

        let pte = encode_pte_2m(pa, flags | PageFlags::HUGE);
        self.write_entry(l2, idx, pte);
        tlbi_vmalle1is();
        Ok(())
    }

    fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        self.validate_va(va)?;
        if !va.is_page_aligned() {
            return Err(Errno::EINVAL);
        }

        let raw = va.as_u64();
        let l1 = self.get_next_table(self.root_pa, l0_index(raw)).ok_or(Errno::ENOENT)?;
        let l2 = self.get_next_table(l1, l1_index(raw)).ok_or(Errno::ENOENT)?;

        let l2e = self.read_entry(l2, l2_index(raw));
        if (l2e & PTE_TYPE_MASK) == PTE_TYPE_BLOCK
            || ((l2e & PTE_VALID) == 0 && (l2e & PTE_SW_PROT_NONE) != 0)
        {
            return Err(Errno::EINVAL);
        }
        let l3 = self.get_next_table(l2, l2_index(raw)).ok_or(Errno::ENOENT)?;
        let idx = l3_index(raw);
        let entry = self.read_entry(l3, idx);
        if (entry & PTE_VALID) == 0 && (entry & PTE_SW_PROT_NONE) == 0 {
            return Err(Errno::ENOENT);
        }

        let old_pa = PhysAddr::new(entry & PTE_ADDR_MASK_4K);
        self.write_entry(l3, idx, 0);
        tlbi_vae1is(va);
        Ok(old_pa)
    }

    fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        self.validate_va(va)?;
        if !va.is_aligned(HUGE_PAGE_SIZE as u64) {
            return Err(Errno::EINVAL);
        }

        let raw = va.as_u64();
        let l1 = self.get_next_table(self.root_pa, l0_index(raw)).ok_or(Errno::ENOENT)?;
        let l2 = self.get_next_table(l1, l1_index(raw)).ok_or(Errno::ENOENT)?;
        let idx = l2_index(raw);
        let entry = self.read_entry(l2, idx);
        let is_block = (entry & PTE_TYPE_MASK) == PTE_TYPE_BLOCK;
        let is_prot_none_block = (entry & PTE_VALID) == 0 && (entry & PTE_SW_PROT_NONE) != 0;
        if !is_block && !is_prot_none_block {
            return Err(Errno::ENOENT);
        }

        let old_pa = PhysAddr::new(entry & PTE_ADDR_MASK_2M);
        self.write_entry(l2, idx, 0);
        // Full inner-shareable TLBI covers all 512 4 KiB sub-pages of the unmapped 2 MiB block.
        tlbi_vmalle1is();
        Ok(old_pa)
    }

    fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
        self.validate_va(va)?;
        let va_2m = va.align_down(HUGE_PAGE_SIZE as u64);
        let raw = va_2m.as_u64();

        let l1 = self.get_next_table(self.root_pa, l0_index(raw)).ok_or(Errno::ENOENT)?;
        let l2 = self.get_next_table(l1, l1_index(raw)).ok_or(Errno::ENOENT)?;
        let idx = l2_index(raw);
        let entry = self.read_entry(l2, idx);

        match entry & PTE_TYPE_MASK {
            PTE_TYPE_TABLE => return Ok(()),
            PTE_TYPE_BLOCK => {}
            _ if (entry & PTE_SW_PROT_NONE) != 0 => {}
            _ => return Err(Errno::ENOENT),
        }

        let base_pa = entry & PTE_ADDR_MASK_2M;
        let is_valid = (entry & PTE_VALID) != 0;
        // Preserve all lower attribute bits [11:2] and upper bits [63:48].
        let attr_bits = entry & !PTE_ADDR_MASK_4K & !PTE_TYPE_MASK;
        let leaf_type = if is_valid { PTE_TYPE_PAGE } else { 0 };

        let l3_pa = Self::alloc_table_raw(self.alloc_mode, self.hhdm_offset)?;
        for i in 0..ENTRIES_PER_TABLE {
            let page_pa = base_pa + (i as u64) * (PAGE_SIZE as u64);
            self.write_entry(l3_pa, i, page_pa | attr_bits | leaf_type);
        }

        // Ensure all 512 L3 entries are visible before installing L2 table pointer (ARMv8 BBM,
        // D5.10.2: flush full EL1 ISH TLB so no sub-page retains a cached 2 MiB block entry).
        dsb_ishst();
        self.write_entry(l2, idx, 0);
        tlbi_vmalle1is();
        self.write_entry(l2, idx, (l3_pa.as_u64() & PTE_ADDR_MASK_4K) | PTE_TYPE_TABLE);
        dsb_ishst();
        tlbi_vmalle1is();
        Ok(())
    }

    fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
        if len == 0 {
            return Ok(());
        }
        self.validate_va(va)?;
        let start = va.page_align_down().as_u64();
        let end_raw = va.as_u64().checked_add(len as u64).ok_or(Errno::EINVAL)?;
        let end = checked_align_up_u64(end_raw, PAGE_SIZE as u64).ok_or(Errno::EINVAL)?;
        if !self.is_kernel && end > USER_VA_LIMIT {
            return Err(Errno::EINVAL);
        }

        let mut cur = start;
        while cur < end {
            let Some(l1) = self.get_next_table(self.root_pa, l0_index(cur)) else {
                // Skip to next 512 GiB boundary.
                let next = (cur & !((1u64 << 39) - 1)).saturating_add(1u64 << 39);
                cur = next.min(end);
                continue;
            };
            let Some(l2) = self.get_next_table(l1, l1_index(cur)) else {
                // Skip to next 1 GiB boundary.
                let next = (cur & !((GIGA_PAGE_SIZE as u64) - 1))
                    .saturating_add(GIGA_PAGE_SIZE as u64);
                cur = next.min(end);
                continue;
            };

            let idx2 = l2_index(cur);
            let l2e = self.read_entry(l2, idx2);
            let is_2m_block = (l2e & PTE_TYPE_MASK) == PTE_TYPE_BLOCK
                || ((l2e & PTE_VALID) == 0 && (l2e & PTE_SW_PROT_NONE) != 0);

            if is_2m_block {
                let remaining = end - cur;
                if (cur & (HUGE_PAGE_SIZE as u64 - 1)) == 0 && remaining >= HUGE_PAGE_SIZE as u64 {
                    let pa = PhysAddr::new(l2e & PTE_ADDR_MASK_2M);
                    let new_pte = encode_pte_2m(pa, flags | PageFlags::HUGE);
                    self.write_entry(l2, idx2, new_pte);
                    tlbi_vmalle1is();
                    cur += HUGE_PAGE_SIZE as u64;
                    continue;
                }
                // Partial protection change inside a 2 MiB block: demote to 4 KiB first.
                self.split_2m(VirtAddr::new(cur))?;
            }

            let Some(l3) = self.get_next_table(l2, idx2) else {
                let next = (cur & !((HUGE_PAGE_SIZE as u64) - 1))
                    .saturating_add(HUGE_PAGE_SIZE as u64);
                cur = next.min(end);
                continue;
            };

            let idx3 = l3_index(cur);
            let l3e = self.read_entry(l3, idx3);
            if (l3e & PTE_VALID) != 0 || (l3e & PTE_SW_PROT_NONE) != 0 {
                let pa = PhysAddr::new(l3e & PTE_ADDR_MASK_4K);
                let new_pte = encode_pte_4k(pa, flags);
                self.write_entry(l3, idx3, new_pte);
                tlbi_vae1is(VirtAddr::new(cur));
            }
            cur += PAGE_SIZE as u64;
        }
        Ok(())
    }

    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
        if self.validate_va(va).is_err() {
            return None;
        }
        let raw = va.as_u64();
        let l1 = self.get_next_table(self.root_pa, l0_index(raw))?;
        let l1e = self.read_entry(l1, l1_index(raw));
        match l1e & PTE_TYPE_MASK {
            PTE_TYPE_BLOCK => {
                let pa = (l1e & PTE_ADDR_MASK_1G) | (raw & (GIGA_PAGE_SIZE as u64 - 1));
                return Some((PhysAddr::new(pa), decode_pte_flags(l1e, true)));
            }
            PTE_TYPE_TABLE => {}
            _ => return None,
        }

        let l2 = PhysAddr::new(l1e & PTE_ADDR_MASK_4K);
        let l2e = self.read_entry(l2, l2_index(raw));
        match l2e & PTE_TYPE_MASK {
            PTE_TYPE_BLOCK => {
                let pa = (l2e & PTE_ADDR_MASK_2M) | (raw & (HUGE_PAGE_SIZE as u64 - 1));
                return Some((PhysAddr::new(pa), decode_pte_flags(l2e, true)));
            }
            PTE_TYPE_TABLE => {}
            _ => return None,
        }

        let l3 = PhysAddr::new(l2e & PTE_ADDR_MASK_4K);
        let l3e = self.read_entry(l3, l3_index(raw));
        if (l3e & PTE_TYPE_MASK) == PTE_TYPE_PAGE {
            let pa = (l3e & PTE_ADDR_MASK_4K) | (raw & (PAGE_SIZE as u64 - 1));
            Some((PhysAddr::new(pa), decode_pte_flags(l3e, false)))
        } else {
            None
        }
    }

    #[inline]
    fn root_pa(&self) -> PhysAddr {
        self.root_pa
    }

    fn activate(&self) {
        if !self.is_kernel {
            write_ttbr0(self.root_pa);
        }
    }

    #[inline]
    fn flush_tlb_page(&self, va: VirtAddr) {
        tlbi_vae1is(va);
    }

    #[inline]
    fn flush_tlb_all(&self) {
        tlbi_vmalle1is();
    }
}
