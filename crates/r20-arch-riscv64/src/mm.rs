//! RISC-V Sv39 3-level virtual memory (`PageTableOps`) and IPI-driven remote TLB shootdown.
//!
//! Sv39 virtual address layout (39-bit canonical, sign-extended from bit 38):
//! - User space:   `0x0000_0000_0000_0000 .. 0x0000_003F_FFFF_FFFF` (L2 indices `0..256`)
//! - Kernel space: `0xFFFF_FFC0_0000_0000 .. 0xFFFF_FFFF_FFFF_FFFF` (L2 indices `256..512`)
//!
//! Supports 4 KiB L0 pages, 2 MiB L1 megapages (`map_2m`, `unmap_2m`, `split_2m`),
//! 1 GiB L2 gigapages (read/translate), `PROT_NONE` preservation, local `sfence.vma`,
//! and lock-free generation-counted IPI remote `sfence.vma` shootdowns (intentionally
//! avoiding SBI `REMOTE_SFENCE_VMA` which is unreliable under QEMU TCG).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{fence, AtomicU64, Ordering};

use r20_core::addr::{
    PageFlags, PhysAddr, VirtAddr, GIGA_PAGE_SIZE, HUGE_PAGE_SIZE, PAGE_SHIFT, PAGE_SIZE,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::PageTableOps;
use r20_core::mm_iface::{FrameAllocatorOps, FrameRef};
use r20_core::services::KernelServices;
use r20_core::sync::MAX_CPUS;

use crate::plic::{self, IPI_TLB_FLUSH};
use crate::{sbi, HHDM_OFFSET};

// --- Sv39 Architectural Constants ---

/// Upper exclusive limit of canonical Sv39 user virtual addresses (256 GiB).
pub const USER_VA_LIMIT: u64 = 1u64 << 38;
/// Base of canonical Sv39 kernel higher half.
pub const KERNEL_VA_START: u64 = 0xFFFF_FFC0_0000_0000;

/// `satp.MODE = 8` selects Sv39 paging.
pub const SATP_MODE_SV39: u64 = 8u64 << 60;

/// Sv39 PTE hardware and software (RSW) flags.
pub const PTE_V: u64 = 1 << 0;
pub const PTE_R: u64 = 1 << 1;
pub const PTE_W: u64 = 1 << 2;
pub const PTE_X: u64 = 1 << 3;
pub const PTE_U: u64 = 1 << 4;
pub const PTE_G: u64 = 1 << 5;
pub const PTE_A: u64 = 1 << 6;
pub const PTE_D: u64 = 1 << 7;
/// RSW bit 8: Copy-on-Write software marker.
pub const PTE_COW: u64 = 1 << 8;
/// RSW bit 9: `PROT_NONE` mapped page marker (stored with `PTE_V = 0` so hardware faults).
pub const PTE_PROT_NONE: u64 = 1 << 9;

/// Mask covering the 44-bit PPN field (bits 53:10) of an Sv39 PTE.
pub const PTE_PPN_MASK: u64 = ((1u64 << 44) - 1) << 10;

/// Number of entries per Sv39 page table page (512 * 8B = 4096B).
pub const PT_ENTRIES: usize = 512;
/// First L2 index belonging to the kernel higher half.
pub const KERNEL_L2_START: usize = 256;

/// Physical address of the master kernel root page table (`boot_pgdir`), published during boot.
static KERNEL_ROOT_PA: AtomicU64 = AtomicU64::new(0);

/// Telemetry counters for remote TLB shootdowns.
static TLB_SHOOTDOWN_CALLS: AtomicU64 = AtomicU64::new(0);
static TLB_SHOOTDOWN_SERVICED: AtomicU64 = AtomicU64::new(0);

/// Publish the master kernel L2 root page table physical address (called once by `boot.rs`).
pub fn set_kernel_root_pa(pa: PhysAddr) {
    KERNEL_ROOT_PA.store(pa.as_u64(), Ordering::Release);
}

/// Return the master kernel L2 root page table physical address.
#[inline]
pub fn kernel_root_pa() -> PhysAddr {
    PhysAddr::new(KERNEL_ROOT_PA.load(Ordering::Acquire))
}

/// Return `(shootdown_calls, shootdowns_serviced)` counters for diagnostics.
pub fn tlb_shootdown_stats() -> (u64, u64) {
    (
        TLB_SHOOTDOWN_CALLS.load(Ordering::Relaxed),
        TLB_SHOOTDOWN_SERVICED.load(Ordering::Relaxed),
    )
}

// --- Sv39 Address & PTE Encoding Helpers ---

/// Return `true` if `va` is a canonical Sv39 virtual address (bits 63..38 all 0 or all 1).
#[inline]
pub const fn is_canonical_sv39(va: u64) -> bool {
    let top = (va as i64) >> 38;
    top == 0 || top == -1
}

/// Return `true` if `va` lies strictly in canonical Sv39 user space.
#[inline]
pub const fn is_user_va(va: u64) -> bool {
    va < USER_VA_LIMIT
}

#[inline]
pub const fn vpn2(va: u64) -> usize {
    ((va >> 30) & 0x1FF) as usize
}

#[inline]
pub const fn vpn1(va: u64) -> usize {
    ((va >> 21) & 0x1FF) as usize
}

#[inline]
pub const fn vpn0(va: u64) -> usize {
    ((va >> 12) & 0x1FF) as usize
}

#[inline]
pub const fn pa_to_pte_ppn(pa: PhysAddr) -> u64 {
    ((pa.as_u64() >> PAGE_SHIFT) << 10) & PTE_PPN_MASK
}

#[inline]
pub const fn pte_to_pa(pte: u64) -> PhysAddr {
    PhysAddr::new(((pte & PTE_PPN_MASK) >> 10) << PAGE_SHIFT)
}

#[inline]
pub const fn make_branch_pte(next_table_pa: PhysAddr) -> u64 {
    pa_to_pte_ppn(next_table_pa) | PTE_V
}

/// True if `pte` is a valid non-leaf directory entry (`V=1, R=W=X=0`).
#[inline]
pub const fn pte_is_branch(pte: u64) -> bool {
    (pte & PTE_V) != 0 && (pte & (PTE_R | PTE_W | PTE_X)) == 0
}

/// True if `pte` is a valid hardware leaf mapping (`V=1` and at least one of `R|W|X`).
#[inline]
pub const fn pte_is_hw_leaf(pte: u64) -> bool {
    (pte & PTE_V) != 0 && (pte & (PTE_R | PTE_W | PTE_X)) != 0
}

/// True if `pte` is a software-marked `PROT_NONE` leaf mapping (`V=0, PTE_PROT_NONE=1`).
#[inline]
pub const fn pte_is_prot_none(pte: u64) -> bool {
    (pte & PTE_V) == 0 && (pte & PTE_PROT_NONE) != 0
}

/// True if `pte` represents any leaf mapping (active hardware leaf or `PROT_NONE` leaf).
#[inline]
pub const fn pte_is_any_leaf(pte: u64) -> bool {
    pte_is_hw_leaf(pte) || pte_is_prot_none(pte)
}

/// Encode architecture-neutral [`PageFlags`] into Sv39 leaf PTE flag bits.
///
/// Enforces Sv39 hardware invariants:
/// - `W=1, R=0` is reserved, so `WRITE` always sets `PTE_R`.
/// - `PTE_A` is pre-set on readable/executable leaves and `PTE_D` on writable leaves so
///   implementations without hardware Svadu never trap spuriously on first access.
/// - `PROT_NONE` (no `R|W|X`, or `!PRESENT`) is stored with `PTE_V=0 | PTE_PROT_NONE` so
///   hardware faults cleanly while preserving the physical frame PPN for `mprotect`/`munmap`.
/// - Upper reserved/PBMT bits (`63:54`) are always 0 for universal QEMU/hardware safety.
#[inline]
pub const fn encode_leaf_flags(flags: PageFlags) -> u64 {
    let has_rwx = flags.intersects(PageFlags::READ.union(PageFlags::WRITE).union(PageFlags::EXEC));

    let mut bits = 0u64;
    if flags.contains(PageFlags::USER) {
        bits |= PTE_U;
    }
    if flags.contains(PageFlags::GLOBAL) {
        bits |= PTE_G;
    }
    if flags.contains(PageFlags::COW) {
        bits |= PTE_COW;
    }

    if !flags.contains(PageFlags::PRESENT) || !has_rwx {
        // Store as non-present PROT_NONE leaf preserving PPN + U/COW bits.
        return bits | PTE_PROT_NONE;
    }

    bits |= PTE_V | PTE_A;
    if flags.contains(PageFlags::READ) || flags.contains(PageFlags::WRITE) {
        bits |= PTE_R;
    }
    if flags.contains(PageFlags::WRITE) {
        bits |= PTE_W | PTE_D;
    }
    if flags.contains(PageFlags::EXEC) {
        bits |= PTE_X;
    }
    if flags.contains(PageFlags::DIRTY) {
        bits |= PTE_D;
    }
    bits
}

/// Decode Sv39 leaf PTE flags back into [`PageFlags`].
#[inline]
pub const fn decode_leaf_flags(pte: u64, is_huge: bool) -> PageFlags {
    let mut raw = 0u64;
    if (pte & PTE_V) != 0 {
        raw |= PageFlags::PRESENT.bits();
    }
    if (pte & PTE_R) != 0 {
        raw |= PageFlags::READ.bits();
    }
    if (pte & PTE_W) != 0 {
        raw |= PageFlags::WRITE.bits();
    }
    if (pte & PTE_X) != 0 {
        raw |= PageFlags::EXEC.bits();
    }
    if (pte & PTE_U) != 0 {
        raw |= PageFlags::USER.bits();
    }
    if (pte & PTE_G) != 0 {
        raw |= PageFlags::GLOBAL.bits();
    }
    if (pte & PTE_A) != 0 {
        raw |= PageFlags::ACCESSED.bits();
    }
    if (pte & PTE_D) != 0 {
        raw |= PageFlags::DIRTY.bits();
    }
    if (pte & PTE_COW) != 0 {
        raw |= PageFlags::COW.bits();
    }
    if is_huge {
        raw |= PageFlags::HUGE.bits();
    }
    PageFlags::from_bits_truncate(raw)
}

/// Build an Sv39 `satp` value for `(root_pa, asid)`.
#[inline]
pub const fn make_satp(root_pa: PhysAddr, asid: u16) -> u64 {
    SATP_MODE_SV39 | ((asid as u64) << 44) | ((root_pa.as_u64() >> PAGE_SHIFT) & ((1u64 << 44) - 1))
}

/// Read the current `satp` CSR.
#[inline]
pub fn read_satp() -> u64 {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        let val: u64;
        unsafe {
            core::arch::asm!("csrr {}, satp", out(reg) val, options(nomem, nostack));
        }
        val
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        0
    }
}

/// Write `satp` and synchronize with `sfence.vma`.
#[inline]
pub fn write_satp(satp: u64) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        core::arch::asm!(
            "fence rw, rw",
            "csrw satp, {val}",
            "sfence.vma zero, zero",
            val = in(reg) satp,
            options(nostack),
        );
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = satp;
    }
}

/// Execute local `sfence.vma` for a single virtual address.
#[inline]
pub fn sfence_vma_va(va: VirtAddr) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        core::arch::asm!("sfence.vma {}, zero", in(reg) va.as_u64(), options(nostack));
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let _ = va;
    }
}

/// Execute local full `sfence.vma`.
#[inline]
pub fn sfence_vma_all() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        core::arch::asm!("sfence.vma zero, zero", options(nostack));
    }
}

// --- IPI-Driven Remote `sfence.vma` TLB Shootdown ---

const TLB_MODE_IDLE: u64 = 0;
const TLB_MODE_FULL: u64 = 1;
const TLB_MODE_PAGE_BIT: u64 = 2;

/// Perform a local TLB flush followed by a synchronous IPI-driven remote `sfence.vma`
/// across all online CPUs in `cpu_mask` (excluding the calling CPU).
///
/// Intentionally does NOT call SBI `REMOTE_SFENCE_VMA` (unreliable under QEMU TCG).
/// Deadlock-safe even when called with interrupts disabled: the wait loop polls
/// [`service_pending_tlb_flush`] locally to break any simultaneous mutual shootdown cycle.
pub fn remote_tlb_flush(cpu_mask: u64, va: VirtAddr, len: usize) {
    // 1. Local TLB invalidation first.
    if len > 0 && len <= 32 * PAGE_SIZE && va.is_page_aligned() && !va.is_null() {
        let mut off = 0usize;
        while off < len {
            sfence_vma_va(VirtAddr::new(va.as_u64().wrapping_add(off as u64)));
            off += PAGE_SIZE;
        }
    } else {
        sfence_vma_all();
    }

    let self_cpu = plic::current_cpu_id();
    let online = plic::online_cpu_mask();
    let self_bit = if self_cpu < 64 { 1u64 << self_cpu } else { 0 };
    let targets = cpu_mask & online & !self_bit;
    if targets == 0 {
        return;
    }

    TLB_SHOOTDOWN_CALLS.fetch_add(1, Ordering::Relaxed);

    let desired_mode = if len == PAGE_SIZE && va.is_page_aligned() && !va.is_null() {
        (va.as_u64() & !0xFFF) | TLB_MODE_PAGE_BIT
    } else {
        TLB_MODE_FULL
    };

    let mut expected = [0u32; MAX_CPUS];
    let mut sent_mask = 0u64;

    // 2. Publish generation + target VA and dispatch SBI software IPIs to each target hart.
    for cpu in 0..MAX_CPUS {
        if (targets & (1u64 << cpu)) == 0 {
            continue;
        }
        let Some(target) = plic::percpu_by_id(cpu) else {
            continue;
        };
        let Some(hart_id) = plic::logical_to_hart(cpu) else {
            continue;
        };

        // Coalesce desired flush mode lock-free (idle -> desired, same -> keep, conflict -> FULL).
        let mut cur = target.tlb_pending_va.load(Ordering::Relaxed);
        loop {
            let next = if cur == TLB_MODE_IDLE || cur == desired_mode {
                desired_mode
            } else {
                TLB_MODE_FULL
            };
            match target.tlb_pending_va.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }

        let gen = target
            .tlb_req_gen
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        expected[cpu] = gen;
        target
            .ipi_pending
            .fetch_or(IPI_TLB_FLUSH, Ordering::Release);
        sent_mask |= 1u64 << cpu;

        let _ = sbi::send_ipi_single(hart_id);
    }

    if sent_mask == 0 {
        return;
    }

    // 3. Wait for all target harts to retire `sfence.vma` and advance `tlb_ack_gen`.
    let timeout_ticks = plic::timebase_hz().saturating_mul(5);
    let start_ticks = plic::rdtime();

    for cpu in 0..MAX_CPUS {
        if (sent_mask & (1u64 << cpu)) == 0 {
            continue;
        }
        let Some(target) = plic::percpu_by_id(cpu) else {
            continue;
        };
        let exp = expected[cpu];
        loop {
            let ack = target.tlb_ack_gen.load(Ordering::Acquire);
            if (ack.wrapping_sub(exp) as i32) >= 0 {
                break;
            }
            // Service any incoming TLB shootdown targeted at our own CPU to prevent
            // ABBA deadlocks even if IRQs are disabled on both CPUs.
            service_pending_tlb_flush();

            if timeout_ticks > 0 && plic::rdtime().wrapping_sub(start_ticks) > timeout_ticks {
                r20_core::kwarn!(
                    "RV64 remote TLB shootdown timeout waiting for cpu={} exp={} ack={}",
                    cpu,
                    exp,
                    ack
                );
                break;
            }
            core::hint::spin_loop();
        }
    }
}

/// Service any pending remote TLB flush requests targeting the current CPU.
///
/// Called from the supervisor software interrupt (`IRQ_S_SOFT`) handler and from
/// inside [`remote_tlb_flush`]'s wait loop. Never acknowledges a generation until
/// `sfence.vma` has retired.
pub fn service_pending_tlb_flush() {
    let pcpu = plic::current_percpu();
    loop {
        let req = pcpu.tlb_req_gen.load(Ordering::Acquire);
        let ack = pcpu.tlb_ack_gen.load(Ordering::Relaxed);
        if ack == req {
            break;
        }

        let mode = pcpu.tlb_pending_va.swap(TLB_MODE_IDLE, Ordering::AcqRel);
        if (mode & TLB_MODE_PAGE_BIT) != 0 && req.wrapping_sub(ack) == 1 {
            sfence_vma_va(VirtAddr::new(mode & !0xFFF));
        } else {
            sfence_vma_all();
        }

        pcpu.tlb_ack_gen.store(req, Ordering::Release);
        TLB_SHOOTDOWN_SERVICED.fetch_add(1, Ordering::Relaxed);
    }
}

// --- Sv39 3-Level Page Table (`PageTableOps`) ---

/// Hardware RISC-V Sv39 3-level page table managing 4 KiB pages and 2 MiB megapages.
pub struct Sv39PageTable {
    root_pa: PhysAddr,
    hhdm_offset: u64,
    asid: u16,
    owned_frames: Vec<FrameRef>,
    custom_alloc: Option<&'static dyn FrameAllocatorOps>,
}

// SAFETY: Page table frames are owned exclusively by `Sv39PageTable` (mutation takes `&mut self`).
unsafe impl Send for Sv39PageTable {}
unsafe impl Sync for Sv39PageTable {}

impl Sv39PageTable {
    /// Allocate a brand-new user Sv39 address space cloning kernel higher-half L2 entries `[256..512]`.
    pub fn new_user() -> SysResult<Box<dyn PageTableOps>> {
        let fa = KernelServices::frame_alloc().ok_or(Errno::ENOMEM)?;
        let root_frame = fa.alloc_4k_zeroed()?;
        let root_pa = root_frame.pa();

        // Clone higher-half kernel L2 entries [256..512] from the master kernel root.
        let kroot = kernel_root_pa();
        if !kroot.is_null() {
            unsafe {
                let src = kroot.to_virt(HHDM_OFFSET).as_ptr::<u64>();
                let dst = root_pa.to_virt(HHDM_OFFSET).as_mut_ptr::<u64>();
                core::ptr::copy_nonoverlapping(
                    src.add(KERNEL_L2_START),
                    dst.add(KERNEL_L2_START),
                    PT_ENTRIES - KERNEL_L2_START,
                );
            }
        }

        let mut owned = Vec::new();
        owned.push(root_frame);

        Ok(Box::new(Self {
            root_pa,
            hhdm_offset: HHDM_OFFSET,
            asid: 0,
            owned_frames: owned,
            custom_alloc: None,
        }))
    }

    /// Wrap an existing static/unmanaged Sv39 root page table (e.g. `boot_pgdir`).
    ///
    /// # Safety
    /// `root_pa` must point to a valid 4 KiB-aligned Sv39 L2 page table accessible via
    /// `root_pa + hhdm_offset`.
    pub unsafe fn from_raw_unmanaged(root_pa: PhysAddr, hhdm_offset: u64) -> Self {
        Self {
            root_pa,
            hhdm_offset,
            asid: 0,
            owned_frames: Vec::new(),
            custom_alloc: None,
        }
    }

    /// Create an empty page table backed by an explicit allocator and HHDM offset (used by host tests).
    pub fn new_with_allocator(
        alloc: &'static dyn FrameAllocatorOps,
        hhdm_offset: u64,
    ) -> SysResult<Self> {
        let root_frame = alloc.alloc_4k_zeroed()?;
        let root_pa = root_frame.pa();
        let mut owned = Vec::new();
        owned.push(root_frame);
        Ok(Self {
            root_pa,
            hhdm_offset,
            asid: 0,
            owned_frames: owned,
            custom_alloc: Some(alloc),
        })
    }

    #[inline]
    fn frame_allocator(&self) -> SysResult<&'static dyn FrameAllocatorOps> {
        if let Some(a) = self.custom_alloc {
            Ok(a)
        } else {
            KernelServices::frame_alloc().ok_or(Errno::ENOMEM)
        }
    }

    #[inline]
    unsafe fn table_slice(&self, table_pa: PhysAddr) -> &[u64; PT_ENTRIES] {
        &*table_pa
            .to_virt(self.hhdm_offset)
            .as_ptr::<[u64; PT_ENTRIES]>()
    }

    #[inline]
    unsafe fn table_slice_mut(&mut self, table_pa: PhysAddr) -> &mut [u64; PT_ENTRIES] {
        &mut *table_pa
            .to_virt(self.hhdm_offset)
            .as_mut_ptr::<[u64; PT_ENTRIES]>()
    }

    fn alloc_zeroed_table(&mut self) -> SysResult<PhysAddr> {
        let fa = self.frame_allocator()?;
        let frame = fa.alloc_4k_zeroed()?;
        let pa = frame.pa();
        self.owned_frames.push(frame);
        Ok(pa)
    }

    /// Walk or allocate L1 table for `va`. Rejects 1 GiB gigapage leaves.
    fn ensure_l1(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        let i2 = vpn2(va.as_u64());
        let pte2 = unsafe { self.table_slice(self.root_pa)[i2] };
        if pte_is_branch(pte2) {
            return Ok(pte_to_pa(pte2));
        }
        if pte_is_any_leaf(pte2) {
            return Err(Errno::EEXIST);
        }
        let l1_pa = self.alloc_zeroed_table()?;
        fence(Ordering::Release);
        unsafe {
            self.table_slice_mut(self.root_pa)[i2] = make_branch_pte(l1_pa);
        }
        Ok(l1_pa)
    }

    /// Walk or allocate L0 table for `va`. If L1 is a 2 MiB megapage, splits it automatically.
    fn ensure_l0(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        let l1_pa = self.ensure_l1(va)?;
        let i1 = vpn1(va.as_u64());
        let pte1 = unsafe { self.table_slice(l1_pa)[i1] };
        if pte_is_branch(pte1) {
            return Ok(pte_to_pa(pte1));
        }
        if pte_is_any_leaf(pte1) {
            self.split_2m(va)?;
            let updated = unsafe { self.table_slice(l1_pa)[i1] };
            debug_assert!(pte_is_branch(updated));
            return Ok(pte_to_pa(updated));
        }
        let l0_pa = self.alloc_zeroed_table()?;
        fence(Ordering::Release);
        unsafe {
            self.table_slice_mut(l1_pa)[i1] = make_branch_pte(l0_pa);
        }
        Ok(l0_pa)
    }

    /// Split a 2 MiB L1 leaf PTE at `(l1_pa, i1)` into 512 4 KiB L0 entries.
    fn split_l1_entry(&mut self, l1_pa: PhysAddr, i1: usize) -> SysResult<PhysAddr> {
        let pte1 = unsafe { self.table_slice(l1_pa)[i1] };
        if !pte_is_any_leaf(pte1) {
            return Err(Errno::EINVAL);
        }
        let base_pa = pte_to_pa(pte1);
        if !base_pa.is_aligned(HUGE_PAGE_SIZE as u64) {
            return Err(Errno::EINVAL);
        }
        let leaf_flags = pte1 & !PTE_PPN_MASK;

        let l0_pa = self.alloc_zeroed_table()?;
        unsafe {
            let l0 = self.table_slice_mut(l0_pa);
            for i in 0..PT_ENTRIES {
                let page_pa = PhysAddr::new(base_pa.as_u64() + (i as u64) * (PAGE_SIZE as u64));
                l0[i] = pa_to_pte_ppn(page_pa) | leaf_flags;
            }
        }
        // Ensure all 512 L0 PTEs are globally visible before publishing the L1 branch pointer.
        fence(Ordering::Release);
        unsafe {
            self.table_slice_mut(l1_pa)[i1] = make_branch_pte(l0_pa);
        }
        sfence_vma_all();
        Ok(l0_pa)
    }
}

impl Drop for Sv39PageTable {
    fn drop(&mut self) {
        if self.owned_frames.is_empty() {
            return;
        }
        // Defensive guard: never free the currently active root page table while `satp` points to it.
        #[cfg(all(target_arch = "riscv64", target_os = "none"))]
        {
            let cur_root = (read_satp() & ((1u64 << 44) - 1)) << PAGE_SHIFT;
            if cur_root == self.root_pa.as_u64() {
                let kroot = kernel_root_pa();
                if !kroot.is_null() {
                    write_satp(make_satp(kroot, 0));
                }
            }
        }
        // `owned_frames` drops automatically here, returning all page table frames via `FrameRef`.
    }
}

impl PageTableOps for Sv39PageTable {
    fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        if !va.is_page_aligned() || !pa.is_page_aligned() || !is_canonical_sv39(va.as_u64()) {
            return Err(Errno::EINVAL);
        }
        let l0_pa = self.ensure_l0(va)?;
        let i0 = vpn0(va.as_u64());
        let pte = pa_to_pte_ppn(pa) | encode_leaf_flags(flags);
        let was_valid = unsafe {
            let slot = &mut self.table_slice_mut(l0_pa)[i0];
            let old = *slot;
            *slot = pte;
            (old & PTE_V) != 0
        };
        fence(Ordering::Release);
        if was_valid {
            sfence_vma_va(va);
        }
        Ok(())
    }

    fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()> {
        if !va.is_aligned(HUGE_PAGE_SIZE as u64)
            || !pa.is_aligned(HUGE_PAGE_SIZE as u64)
            || !is_canonical_sv39(va.as_u64())
        {
            return Err(Errno::EINVAL);
        }
        let l1_pa = self.ensure_l1(va)?;
        let i1 = vpn1(va.as_u64());
        let existing = unsafe { self.table_slice(l1_pa)[i1] };
        let mut reclaim_l0: Option<PhysAddr> = None;
        if pte_is_branch(existing) {
            // Reclaim an empty leftover L0 table (e.g. after `unmap_4k` / `mremap`),
            // while rejecting active 4 KiB mappings with `EEXIST`.
            let l0_pa = pte_to_pa(existing);
            let has_live = unsafe { self.table_slice(l0_pa) }.iter().any(|&e| e != 0);
            if has_live {
                return Err(Errno::EEXIST);
            }
            reclaim_l0 = Some(l0_pa);
        }
        let pte = pa_to_pte_ppn(pa) | encode_leaf_flags(flags | PageFlags::HUGE);
        unsafe {
            self.table_slice_mut(l1_pa)[i1] = pte;
        }
        fence(Ordering::Release);
        if let Some(l0_pa) = reclaim_l0 {
            sfence_vma_all();
            if let Some(pos) = self.owned_frames.iter().position(|f| f.pa() == l0_pa) {
                self.owned_frames.swap_remove(pos);
            }
        } else {
            sfence_vma_va(va);
        }
        Ok(())
    }

    fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        if !va.is_page_aligned() || !is_canonical_sv39(va.as_u64()) {
            return Err(Errno::EINVAL);
        }
        let pte2 = unsafe { self.table_slice(self.root_pa)[vpn2(va.as_u64())] };
        if !pte_is_branch(pte2) {
            return Err(Errno::ENOENT);
        }
        let l1_pa = pte_to_pa(pte2);
        let pte1 = unsafe { self.table_slice(l1_pa)[vpn1(va.as_u64())] };
        if pte_is_any_leaf(pte1) {
            // Caller must call `split_2m` or `unmap_2m`.
            return Err(Errno::EINVAL);
        }
        if !pte_is_branch(pte1) {
            return Err(Errno::ENOENT);
        }
        let l0_pa = pte_to_pa(pte1);
        let i0 = vpn0(va.as_u64());
        let pte0 = unsafe { self.table_slice(l0_pa)[i0] };
        if !pte_is_any_leaf(pte0) {
            return Err(Errno::ENOENT);
        }
        let old_pa = pte_to_pa(pte0);
        unsafe {
            self.table_slice_mut(l0_pa)[i0] = 0;
        }
        fence(Ordering::Release);
        sfence_vma_va(va);
        Ok(old_pa)
    }

    fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr> {
        if !va.is_aligned(HUGE_PAGE_SIZE as u64) || !is_canonical_sv39(va.as_u64()) {
            return Err(Errno::EINVAL);
        }
        let pte2 = unsafe { self.table_slice(self.root_pa)[vpn2(va.as_u64())] };
        if !pte_is_branch(pte2) {
            return Err(Errno::ENOENT);
        }
        let l1_pa = pte_to_pa(pte2);
        let i1 = vpn1(va.as_u64());
        let pte1 = unsafe { self.table_slice(l1_pa)[i1] };
        if !pte_is_any_leaf(pte1) {
            return Err(Errno::ENOENT);
        }
        let old_pa = pte_to_pa(pte1);
        unsafe {
            self.table_slice_mut(l1_pa)[i1] = 0;
        }
        fence(Ordering::Release);
        sfence_vma_all();
        Ok(old_pa)
    }

    fn split_2m(&mut self, va: VirtAddr) -> SysResult<()> {
        if !is_canonical_sv39(va.as_u64()) {
            return Err(Errno::EINVAL);
        }
        let pte2 = unsafe { self.table_slice(self.root_pa)[vpn2(va.as_u64())] };
        if !pte_is_branch(pte2) {
            return Err(Errno::ENOENT);
        }
        let l1_pa = pte_to_pa(pte2);
        let i1 = vpn1(va.as_u64());
        let pte1 = unsafe { self.table_slice(l1_pa)[i1] };
        if !pte_is_any_leaf(pte1) {
            return Err(Errno::ENOENT);
        }
        let _ = self.split_l1_entry(l1_pa, i1)?;
        Ok(())
    }

    fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()> {
        if len == 0 {
            return Ok(());
        }
        let start = va.page_align_down().as_u64();
        let end_raw = va
            .as_u64()
            .checked_add(len as u64)
            .ok_or(Errno::EINVAL)?;
        let end = r20_core::addr::checked_align_up_u64(end_raw, PAGE_SIZE as u64)
            .ok_or(Errno::EINVAL)?;
        if end <= start
            || !is_canonical_sv39(start)
            || !is_canonical_sv39(end - 1)
            || is_user_va(start) != is_user_va(end - 1)
        {
            return Err(Errno::EINVAL);
        }

        let new_flags = encode_leaf_flags(flags);
        let mut cur = start;
        let mut flushed_any_huge = false;

        while cur < end {
            let pte2 = unsafe { self.table_slice(self.root_pa)[vpn2(cur)] };
            if !pte_is_branch(pte2) {
                // Skip unmapped 1 GiB slot (or 1 GiB leaf if kernel).
                let next = (cur & !(GIGA_PAGE_SIZE as u64 - 1))
                    .saturating_add(GIGA_PAGE_SIZE as u64);
                if next <= cur {
                    break;
                }
                cur = next.min(end);
                continue;
            }

            let l1_pa = pte_to_pa(pte2);
            let i1 = vpn1(cur);
            let pte1 = unsafe { self.table_slice(l1_pa)[i1] };

            if pte_is_any_leaf(pte1) {
                let remaining = end - cur;
                if (cur & (HUGE_PAGE_SIZE as u64 - 1)) == 0 && remaining >= HUGE_PAGE_SIZE as u64 {
                    let updated = (pte1 & PTE_PPN_MASK) | new_flags;
                    unsafe {
                        self.table_slice_mut(l1_pa)[i1] = updated;
                    }
                    flushed_any_huge = true;
                    cur += HUGE_PAGE_SIZE as u64;
                    continue;
                } else {
                    // Partial protect across a 2 MiB megapage: split into 512 x 4 KiB pages first.
                    let _ = self.split_l1_entry(l1_pa, i1)?;
                    // Re-read L0 pointer below.
                }
            }

            let pte1_now = unsafe { self.table_slice(l1_pa)[i1] };
            if !pte_is_branch(pte1_now) {
                let next = (cur & !(HUGE_PAGE_SIZE as u64 - 1))
                    .saturating_add(HUGE_PAGE_SIZE as u64);
                if next <= cur {
                    break;
                }
                cur = next.min(end);
                continue;
            }

            let l0_pa = pte_to_pa(pte1_now);
            let i0 = vpn0(cur);
            let pte0 = unsafe { self.table_slice(l0_pa)[i0] };
            if pte_is_any_leaf(pte0) {
                let updated = (pte0 & PTE_PPN_MASK) | new_flags;
                unsafe {
                    self.table_slice_mut(l0_pa)[i0] = updated;
                }
                sfence_vma_va(VirtAddr::new(cur));
            }
            cur += PAGE_SIZE as u64;
        }

        fence(Ordering::Release);
        if flushed_any_huge {
            sfence_vma_all();
        }
        Ok(())
    }

    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)> {
        let addr = va.as_u64();
        if !is_canonical_sv39(addr) {
            return None;
        }

        let pte2 = unsafe { self.table_slice(self.root_pa)[vpn2(addr)] };
        if pte_is_any_leaf(pte2) {
            let base = pte_to_pa(pte2).as_u64();
            let off = addr & (GIGA_PAGE_SIZE as u64 - 1);
            return Some((PhysAddr::new(base | off), decode_leaf_flags(pte2, true)));
        }
        if !pte_is_branch(pte2) {
            return None;
        }

        let l1_pa = pte_to_pa(pte2);
        let pte1 = unsafe { self.table_slice(l1_pa)[vpn1(addr)] };
        if pte_is_any_leaf(pte1) {
            let base = pte_to_pa(pte1).as_u64();
            let off = addr & (HUGE_PAGE_SIZE as u64 - 1);
            return Some((PhysAddr::new(base | off), decode_leaf_flags(pte1, true)));
        }
        if !pte_is_branch(pte1) {
            return None;
        }

        let l0_pa = pte_to_pa(pte1);
        let pte0 = unsafe { self.table_slice(l0_pa)[vpn0(addr)] };
        if pte_is_any_leaf(pte0) {
            let base = pte_to_pa(pte0).as_u64();
            let off = addr & (PAGE_SIZE as u64 - 1);
            return Some((PhysAddr::new(base | off), decode_leaf_flags(pte0, false)));
        }
        None
    }

    #[inline]
    fn root_pa(&self) -> PhysAddr {
        self.root_pa
    }

    #[inline]
    fn activate(&self) {
        write_satp(make_satp(self.root_pa, self.asid));
    }

    #[inline]
    fn flush_tlb_page(&self, va: VirtAddr) {
        sfence_vma_va(va);
    }

    #[inline]
    fn flush_tlb_all(&self) {
        sfence_vma_all();
    }
}
