//! Hardware Abstraction Layer (HAL) types, boot metadata, trap frames, page table operations,
//! and architecture vtable trait.

use alloc::boxed::Box;

use crate::addr::{PageFlags, PhysAddr, VirtAddr};
use crate::errno::{Errno, SysResult};

pub const MAX_MEM_REGIONS: usize = 64;
pub const MAX_CMDLINE_LEN: usize = 256;

/// Supported R20 target architectures.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ArchKind {
    X86_64 = 0,
    Aarch64 = 1,
    Riscv64 = 2,
    Loongarch64 = 3,
}

impl ArchKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Riscv64 => "riscv64",
            Self::Loongarch64 => "loongarch64",
        }
    }

    /// Return the compile-time target architecture.
    #[inline]
    pub const fn current() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self::X86_64
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::Aarch64
        }
        #[cfg(target_arch = "riscv64")]
        {
            Self::Riscv64
        }
        #[cfg(target_arch = "loongarch64")]
        {
            Self::Loongarch64
        }
    }
}

/// Physical memory map region classification.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum MemRegionKind {
    #[default]
    Usable = 0,
    Reserved = 1,
    Kernel = 2,
    Initramfs = 3,
    Mmio = 4,
    Acpi = 5,
    Framebuffer = 6,
    Dtb = 7,
}

/// A physical memory map entry discovered during early boot.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct MemRegion {
    pub base: PhysAddr,
    pub len: u64,
    pub kind: MemRegionKind,
}

impl MemRegion {
    #[inline]
    pub const fn new(base: PhysAddr, len: u64, kind: MemRegionKind) -> Self {
        Self { base, len, kind }
    }

    #[inline]
    pub const fn end(&self) -> PhysAddr {
        PhysAddr(self.base.0.saturating_add(self.len))
    }
}

/// Architecture-neutral boot handoff structure passed from `r20-arch-*` to `r20-kernel`.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct BootInfo {
    pub arch: ArchKind,
    pub cpu_count: u32,
    pub boot_cpu_id: u32,
    pub mem_regions: [MemRegion; MAX_MEM_REGIONS],
    pub mem_region_count: usize,
    pub initramfs_pa: PhysAddr,
    pub initramfs_len: u64,
    pub dtb_pa: PhysAddr,
    pub acpi_rsdp_pa: PhysAddr,
    pub cmdline: [u8; MAX_CMDLINE_LEN],
    pub cmdline_len: usize,
    pub kernel_pa_start: PhysAddr,
    pub kernel_pa_end: PhysAddr,
    pub hhdm_offset: u64,
}

impl BootInfo {
    pub const fn empty(arch: ArchKind) -> Self {
        Self {
            arch,
            cpu_count: 1,
            boot_cpu_id: 0,
            mem_regions: [MemRegion {
                base: PhysAddr::ZERO,
                len: 0,
                kind: MemRegionKind::Usable,
            }; MAX_MEM_REGIONS],
            mem_region_count: 0,
            initramfs_pa: PhysAddr::ZERO,
            initramfs_len: 0,
            dtb_pa: PhysAddr::ZERO,
            acpi_rsdp_pa: PhysAddr::ZERO,
            cmdline: [0u8; MAX_CMDLINE_LEN],
            cmdline_len: 0,
            kernel_pa_start: PhysAddr::ZERO,
            kernel_pa_end: PhysAddr::ZERO,
            hhdm_offset: 0,
        }
    }

    /// Append a memory region if space remains. Returns `true` on success.
    pub fn add_region(&mut self, base: PhysAddr, len: u64, kind: MemRegionKind) -> bool {
        if len == 0 || self.mem_region_count >= MAX_MEM_REGIONS {
            return false;
        }
        self.mem_regions[self.mem_region_count] = MemRegion { base, len, kind };
        self.mem_region_count += 1;
        true
    }

    #[inline]
    pub fn regions(&self) -> &[MemRegion] {
        &self.mem_regions[..self.mem_region_count.min(MAX_MEM_REGIONS)]
    }

    pub fn set_cmdline(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let n = bytes.len().min(MAX_CMDLINE_LEN);
        self.cmdline[..n].copy_from_slice(&bytes[..n]);
        if n < MAX_CMDLINE_LEN {
            self.cmdline[n..].fill(0);
        }
        self.cmdline_len = n;
    }

    pub fn cmdline_str(&self) -> &str {
        let n = self.cmdline_len.min(MAX_CMDLINE_LEN);
        core::str::from_utf8(&self.cmdline[..n]).unwrap_or("")
    }

    #[inline]
    pub const fn has_initramfs(&self) -> bool {
        !self.initramfs_pa.is_null() && self.initramfs_len > 0
    }

    #[inline]
    pub const fn phys_to_virt(&self, pa: PhysAddr) -> VirtAddr {
        pa.to_virt(self.hhdm_offset)
    }

    #[inline]
    pub const fn virt_to_phys(&self, va: VirtAddr) -> PhysAddr {
        va.to_phys(self.hhdm_offset)
    }
}

/// Portable architecture-neutral trap register snapshot used by syscalls, fork/clone, and signals.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TrapRegs {
    pub syscall_nr: usize,
    pub args: [usize; 6],
    pub ret: usize,
    pub ip: usize,
    pub sp: usize,
    pub tls: usize,
    pub flags: usize,
    pub is_user: bool,
}

/// Architecture-independent interface to a saved CPU exception/syscall trap frame.
pub trait TrapFrame {
    fn syscall_nr(&self) -> usize;
    fn args(&self) -> [usize; 6];
    #[inline]
    fn arg(&self, idx: usize) -> usize {
        self.args().get(idx).copied().unwrap_or(0)
    }
    fn ret(&self) -> usize;
    fn set_ret(&mut self, val: usize);
    fn ip(&self) -> usize;
    fn set_ip(&mut self, ip: usize);
    fn sp(&self) -> usize;
    fn set_sp(&mut self, sp: usize);
    fn tls(&self) -> usize;
    fn set_tls(&mut self, tls: usize);
    fn flags(&self) -> usize;
    fn set_flags(&mut self, flags: usize);
    fn is_user(&self) -> bool;

    fn to_portable(&self) -> TrapRegs {
        TrapRegs {
            syscall_nr: self.syscall_nr(),
            args: self.args(),
            ret: self.ret(),
            ip: self.ip(),
            sp: self.sp(),
            tls: self.tls(),
            flags: self.flags(),
            is_user: self.is_user(),
        }
    }

    fn from_portable(&mut self, regs: &TrapRegs) {
        self.set_ret(regs.ret);
        self.set_ip(regs.ip);
        self.set_sp(regs.sp);
        self.set_tls(regs.tls);
        self.set_flags(regs.flags);
    }

    /// Reset all general-purpose registers for a fresh `execve` image (matches Linux
    /// `start_thread` / `ELF_PLAT_INIT`: clears caller GPRs including x86_64 `%rdx` `rtld_fini`).
    fn reset_for_exec(&mut self, entry: usize, sp: usize, tls: usize) {
        self.set_ip(entry);
        self.set_sp(sp);
        self.set_ret(0);
        self.set_tls(tls);
    }

    /// Optional mutable `Any` view allowing `r20-kernel` to access full arch trap state
    /// (callee-saved registers for `fork`/`clone`, arch signal frames for `rt_sigreturn`).
    fn as_any_mut(&mut self) -> Option<&mut dyn core::any::Any> {
        None
    }
}

impl TrapFrame for TrapRegs {
    fn syscall_nr(&self) -> usize {
        self.syscall_nr
    }
    fn args(&self) -> [usize; 6] {
        self.args
    }
    fn ret(&self) -> usize {
        self.ret
    }
    fn set_ret(&mut self, val: usize) {
        self.ret = val;
    }
    fn ip(&self) -> usize {
        self.ip
    }
    fn set_ip(&mut self, ip: usize) {
        self.ip = ip;
    }
    fn sp(&self) -> usize {
        self.sp
    }
    fn set_sp(&mut self, sp: usize) {
        self.sp = sp;
    }
    fn tls(&self) -> usize {
        self.tls
    }
    fn set_tls(&mut self, tls: usize) {
        self.tls = tls;
    }
    fn flags(&self) -> usize {
        self.flags
    }
    fn set_flags(&mut self, flags: usize) {
        self.flags = flags;
    }
    fn is_user(&self) -> bool {
        self.is_user
    }
}

/// Architecture-neutral page fault descriptor passed from arch fault handlers to `r20-mm`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PageFaultInfo {
    pub fault_addr: VirtAddr,
    pub is_write: bool,
    pub is_exec: bool,
    pub is_user: bool,
    pub is_present: bool,
}

/// Architecture-neutral hardware page table manipulation trait.
pub trait PageTableOps: Send + Sync {
    /// Map (or atomically update in-place) a single 4 KiB page at `va` -> `pa` with `flags`.
    /// Returns `Err(Errno::EEXIST)` only if a 2 MiB huge mapping covers `va` and is not split.
    fn map_4k(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()>;
    /// Batch-map `pas.len()` contiguous 4 KiB pages starting at `start_va` with identical `flags`.
    /// Architecture implementations override this to amortize upper-level page table walks.
    fn map_4k_batch(
        &mut self,
        start_va: VirtAddr,
        pas: &[PhysAddr],
        flags: PageFlags,
    ) -> SysResult<()> {
        for (i, &pa) in pas.iter().enumerate() {
            let va = VirtAddr::new(start_va.as_u64() + (i * crate::addr::PAGE_SIZE) as u64);
            self.map_4k(va, pa, flags)?;
        }
        Ok(())
    }
    /// Map a 2 MiB huge page at `va` -> `pa` with `flags` (`PageFlags::HUGE` implied).
    fn map_2m(&mut self, va: VirtAddr, pa: PhysAddr, flags: PageFlags) -> SysResult<()>;
    /// Unmap a 4 KiB page at `va`, returning its previously mapped physical address.
    fn unmap_4k(&mut self, va: VirtAddr) -> SysResult<PhysAddr>;
    /// Batch-unmap `num_pages` contiguous 4 KiB pages starting at `start_va` WITHOUT issuing
    /// per-page local TLB invalidations; the caller MUST flush the affected range via `TlbBatch`.
    fn unmap_4k_range_no_tlb(&mut self, start_va: VirtAddr, num_pages: usize) {
        for i in 0..num_pages {
            let va = VirtAddr::new(start_va.as_u64() + (i * crate::addr::PAGE_SIZE) as u64);
            let _ = self.unmap_4k(va);
        }
    }
    /// Unmap a 2 MiB huge page at `va`, returning its previously mapped physical address.
    fn unmap_2m(&mut self, va: VirtAddr) -> SysResult<PhysAddr>;
    /// Split a 2 MiB huge page mapping covering `va` into 512 4 KiB mappings.
    fn split_2m(&mut self, va: VirtAddr) -> SysResult<()>;
    /// Update page protection flags over `[va, va + len)`.
    fn protect(&mut self, va: VirtAddr, len: usize, flags: PageFlags) -> SysResult<()>;
    /// Translate virtual address `va` to `(PhysAddr, PageFlags)`.
    fn translate(&self, va: VirtAddr) -> Option<(PhysAddr, PageFlags)>;
    /// Physical address of the top-level page table root (CR3 / TTBR0 / SATP / PGDL).
    fn root_pa(&self) -> PhysAddr;
    /// Activate this page table on the current CPU.
    fn activate(&self);
    /// Invalidate TLB entry for virtual address `va` on the current CPU.
    fn flush_tlb_page(&self, va: VirtAddr);
    /// Invalidate all non-global TLB entries on the current CPU.
    fn flush_tlb_all(&self);
}

/// Architecture HAL operations vtable implemented by each `r20-arch-*` crate.
pub trait ArchHalOps: Send + Sync {
    fn arch(&self) -> ArchKind;
    fn console_putc(&self, ch: u8);
    fn console_write(&self, bytes: &[u8]) {
        for &b in bytes {
            self.console_putc(b);
        }
    }
    fn console_getc(&self) -> Option<u8>;
    fn cpu_id(&self) -> usize;
    fn cpu_count(&self) -> usize {
        1
    }
    fn irq_save_disable(&self) -> usize;
    fn irq_restore(&self, flags: usize);
    fn irq_enable(&self) {}
    fn ticks(&self) -> u64;
    fn ticks_per_sec(&self) -> u64;
    fn set_timer_ns(&self, delta_ns: u64);
    fn send_ipi(&self, target_cpu: usize, vector: u32);
    fn remote_tlb_flush(&self, cpu_mask: u64, va: VirtAddr, len: usize);
    fn start_cpu(&self, cpu_id: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()>;
    fn poweroff(&self) -> !;
    fn halt(&self);
    fn hhdm_offset(&self) -> u64 {
        0
    }
    /// Safely copy bytes from userspace address `user_src` into kernel slice `dst`.
    /// Returns `Err(Errno::EFAULT)` if any user address is invalid or faults.
    fn usercopy_from(&self, dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize>;
    /// Safely copy bytes from kernel slice `src` into userspace address `user_dst`.
    /// Returns `Err(Errno::EFAULT)` if any user address is invalid or faults.
    fn usercopy_to(&self, user_dst: VirtAddr, src: &[u8]) -> SysResult<usize>;
    /// Allocate a fresh user address space page table cloning the kernel half.
    fn new_user_page_table(&self) -> SysResult<Box<dyn PageTableOps>> {
        Err(Errno::ENOSYS)
    }
    /// Set user-mode TLS pointer (FS_BASE / TPIDR_EL0 / tp).
    fn set_user_tls(&self, _tls: usize) {}
    /// Set user-mode secondary segment base (x86_64 `IA32_KERNEL_GS_BASE` for `ARCH_SET_GS`).
    fn set_user_gs_base(&self, _gs: usize) {}
    /// Activate user page-table root `root_pa` on the current CPU without locking `AddressSpace`.
    /// Returns `true` when handled directly by the HAL (`false` falls back to `PageTableOps::activate`).
    fn activate_page_table_root(&self, _root_pa: PhysAddr) -> bool {
        false
    }
    /// Flush all non-global TLB entries on the current CPU without holding `AddressSpace` locks.
    fn flush_local_tlb_all(&self) {}
    /// Service any pending incoming TLB shootdown addressed to the current CPU while spinning
    /// with local IRQs disabled (lock-free, idempotent; no-op on hardware-broadcast arches).
    fn poll_tlb_shootdown(&self) {}
}
