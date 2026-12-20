//! `ArchHalOps` implementation for x86_64 (`X86Hal`).

use alloc::boxed::Box;

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::SysResult;
use r20_core::hal::{ArchHalOps, ArchKind, PageTableOps};

use crate::{acpi, cpu, mm, serial, smp, trap};

/// Global stateless x86_64 HAL vtable object registered with `KernelServices::register_hal`.
pub struct X86Hal;

static X86_HAL: X86Hal = X86Hal;

/// Return a `'static` reference to the x86_64 [`ArchHalOps`] implementation.
#[inline]
pub fn hal_instance() -> &'static dyn ArchHalOps {
    &X86_HAL
}

impl ArchHalOps for X86Hal {
    #[inline]
    fn arch(&self) -> ArchKind {
        ArchKind::X86_64
    }

    #[inline]
    fn console_putc(&self, ch: u8) {
        serial::putc(ch);
    }

    #[inline]
    fn console_write(&self, bytes: &[u8]) {
        serial::write_bytes(bytes);
    }

    #[inline]
    fn console_getc(&self) -> Option<u8> {
        serial::getc()
    }

    #[inline]
    fn cpu_id(&self) -> usize {
        smp::current_cpu_id()
    }

    #[inline]
    fn cpu_count(&self) -> usize {
        smp::cpu_count()
    }

    #[inline]
    fn irq_save_disable(&self) -> usize {
        cpu::irq_save_disable()
    }

    #[inline]
    fn irq_restore(&self, flags: usize) {
        cpu::irq_restore(flags);
    }

    #[inline]
    fn irq_enable(&self) {
        unsafe {
            cpu::sti();
        }
    }

    #[inline]
    fn ticks(&self) -> u64 {
        cpu::rdtsc()
    }

    #[inline]
    fn ticks_per_sec(&self) -> u64 {
        smp::tsc_freq_hz()
    }

    #[inline]
    fn set_timer_ns(&self, delta_ns: u64) {
        smp::set_timer_ns(delta_ns);
    }

    #[inline]
    fn send_ipi(&self, target_cpu: usize, vector: u32) {
        smp::send_ipi(target_cpu, vector);
    }

    #[inline]
    fn remote_tlb_flush(&self, cpu_mask: u64, va: VirtAddr, len: usize) {
        mm::remote_tlb_flush(cpu_mask, va, len);
    }

    #[inline]
    fn start_cpu(&self, cpu_id: usize, entry_pa: PhysAddr, stack_top: VirtAddr) -> SysResult<()> {
        smp::start_cpu(cpu_id, entry_pa, stack_top)
    }

    #[inline]
    fn poweroff(&self) -> ! {
        acpi::poweroff()
    }

    #[inline]
    fn halt(&self) {
        unsafe {
            cpu::hlt();
        }
    }

    #[inline]
    fn hhdm_offset(&self) -> u64 {
        cpu::HHDM_BASE
    }

    #[inline]
    fn usercopy_from(&self, dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize> {
        trap::usercopy_from(dst, user_src)
    }

    #[inline]
    fn usercopy_to(&self, user_dst: VirtAddr, src: &[u8]) -> SysResult<usize> {
        trap::usercopy_to(user_dst, src)
    }

    #[inline]
    fn new_user_page_table(&self) -> SysResult<Box<dyn PageTableOps>> {
        mm::X86PageTable::new_user_boxed()
    }

    #[inline]
    fn set_user_tls(&self, tls: usize) {
        smp::set_user_fs_base(tls as u64);
    }

    #[inline]
    fn set_user_gs_base(&self, gs: usize) {
        smp::set_user_gs_base(gs as u64);
    }

    #[inline]
    fn activate_page_table_root(&self, root_pa: PhysAddr) -> bool {
        let target = root_pa.as_u64() & !0xFFFu64;
        if target != 0 && (cpu::read_cr3() & !0xFFFu64) != target {
            unsafe {
                cpu::write_cr3(target);
            }
        }
        true
    }

    #[inline]
    fn flush_local_tlb_all(&self) {
        mm::flush_local_tlb_all();
    }

    #[inline]
    fn poll_tlb_shootdown(&self) {
        mm::handle_tlb_shootdown_ipi();
    }
}
