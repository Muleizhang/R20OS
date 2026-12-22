//! R20 monolithic kernel entry point integrating arch HALs and all OS subsystems.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

extern crate alloc;

#[cfg(target_arch = "x86_64")]
extern crate r20_arch_x86_64;
#[cfg(target_arch = "aarch64")]
extern crate r20_arch_aarch64;
#[cfg(target_arch = "riscv64")]
extern crate r20_arch_riscv64;
#[cfg(target_arch = "loongarch64")]
extern crate r20_arch_loongarch64;

pub mod boot;
pub mod cmdline;
pub mod userspace;

use r20_core::hal::BootInfo;
use r20_core::services::KernelServices;

#[cfg(target_os = "none")]
mod runtime {
    use core::alloc::{GlobalAlloc, Layout};
    use core::panic::PanicInfo;

    /// Global kernel allocator forwarding directly to `r20_mm::global_allocator()`
    /// (`R20Allocator`: lock-free boot bump pool transitioning seamlessly to Per-CPU Slab + Buddy
    /// upon `r20_mm::init`).
    struct KernelGlobalAlloc;

    unsafe impl GlobalAlloc for KernelGlobalAlloc {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            r20_mm::global_allocator().alloc(layout)
        }

        #[inline]
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            r20_mm::global_allocator().dealloc(ptr, layout)
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            r20_mm::global_allocator().alloc_zeroed(layout)
        }

        #[inline]
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            r20_mm::global_allocator().realloc(ptr, layout, new_size)
        }
    }

    #[global_allocator]
    static ALLOCATOR: KernelGlobalAlloc = KernelGlobalAlloc;

    #[panic_handler]
    fn panic(info: &PanicInfo<'_>) -> ! {
        r20_core::kpanic_println!("R20_PANIC: {}", info);
        if let Some(hal) = r20_core::services::hal() {
            hal.poweroff();
        }
        loop {
            core::hint::spin_loop();
        }
    }
}

/// Primary BSP kernel entry point invoked by `r20-arch-*` after early boot and HAL registration.
#[no_mangle]
pub extern "C" fn r20_kernel_main(boot_info: &BootInfo) -> ! {
    let mut info = boot_info.clone();
    boot::enrich_boot_info(&mut info);
    KernelServices::set_boot_info(info.clone());

    let cfg = cmdline::BootConfig::parse(info.cmdline_str());
    boot::apply_boot_epoch(&cfg);
    boot::print_boot_banner(&info, &cfg);

    // Deterministic subsystem bring-up order:
    // 1. Physical Buddy frame allocator + Per-CPU Slab (activates R20Allocator) + PageCache + VMA
    r20_mm::init(&info);
    // 2. SMP EEVDF+RT scheduler & PID 1 bootstrap task
    r20_sched::init(&info);
    // 3. Hardware bus probing (DTB VirtIO-MMIO, PCIe ECAM/PCI, VirtIO blk/net/gpu/input, DRM, evdev, TTY)
    r20_drivers::init(&info);
    boot::bridge_driver_char_devices();
    // 4. VFS, root tmpfs (skip initramfs unpack when direct block root is requested), devfs/procfs/sysfs,
    //    direct ext4 root (`/`) or ext4/FAT32 mounts (falls back to initramfs if block root fails).
    let direct_block_root = cfg.root_block_name().is_some();
    r20_vfs::init_with_options(&info, !direct_block_root);
    boot::mount_block_filesystems(&info, &cfg);
    // 5. Unified network stack (attaches VirtIO-Net devices via sync_from_kernel_devices)
    r20_net::init(&info);
    boot::apply_network_config(&cfg);
    // 6. Linux syscall ABI, ELF64 loader, io_uring, and arch userspace runtime bridge
    r20_abi::init(&info);
    userspace::init_userspace_runtime(&info);

    // 7. Bringup verification self-tests & markers
    boot::run_bringup_selftest(&info, &cfg);

    // 8. Launch PID 1 (/init -> /bin/busybox sh) or clean poweroff in bringup mode
    userspace::launch_pid1_or_poweroff(&info, &cfg)
}

/// Secondary CPU (AP) kernel entry point invoked by `r20-arch-*` SMP bring-up.
#[no_mangle]
pub extern "C" fn r20_secondary_cpu_main(cpu_id: usize) -> ! {
    userspace::secondary_cpu_idle_loop(cpu_id)
}

#[cfg(not(target_os = "none"))]
fn main() {
    // Host stub binary so `cargo test -p r20-kernel` runs unit tests cleanly.
}
