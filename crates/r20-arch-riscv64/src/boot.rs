//! RISC-V 64 boot entry (`_start` + 64-byte Linux Image header), early Sv39 paging
//! (identity + higher-half `0xFFFFFFC080200000` + 1 GiB/2 MiB direct map), FDT parsing
//! into [`BootInfo`], SBI HSM SMP secondary hart bring-up, and handoff to `r20_kernel_main`.

use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use r20_core::addr::{align_down_u64, align_up_u64, PhysAddr, VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::fdt::Fdt;
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use r20_core::hal::ArchKind;
use r20_core::hal::{BootInfo, MemRegion, MemRegionKind, MAX_MEM_REGIONS};
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use r20_core::services::KernelServices;
use r20_core::sync::MAX_CPUS;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use crate::{mm, sbi, trap, vdso, RISCV64_HAL};
use crate::{plic, HHDM_OFFSET};

/// Size of each per-CPU early boot stack (64 KiB).
pub const BOOT_STACK_SIZE: usize = 64 * 1024;
/// Number of CPUs backed by static `.bss.stack` boot stacks.
pub const MAX_STATIC_BOOT_CPUS: usize = 8;

/// QEMU virt physical DRAM base (`0x8000_0000`).
pub const QEMU_RAM_BASE: u64 = 0x8000_0000;
/// Default fallback RAM size if FDT contains no `/memory` node (128 MiB).
const FALLBACK_RAM_LEN: u64 = 128 * 1024 * 1024;

/// Per-CPU handoff record written by BSP in [`start_secondary_cpu`] and read by
/// secondary harts in assembly/Rust before entering higher-half execution.
#[repr(C, align(64))]
struct SecondaryBootSlot {
    ready: AtomicU32,
    _pad: u32,
    logical_cpu: AtomicUsize,
    hart_id: AtomicUsize,
    entry_va: AtomicUsize,
    stack_top: AtomicUsize,
}

impl SecondaryBootSlot {
    const fn new() -> Self {
        Self {
            ready: AtomicU32::new(0),
            _pad: 0,
            logical_cpu: AtomicUsize::new(0),
            hart_id: AtomicUsize::new(usize::MAX),
            entry_va: AtomicUsize::new(0),
            stack_top: AtomicUsize::new(0),
        }
    }
}

/// Non-zero initial `.data` sentinel for `R20_SMP_RELEASE` (kept out of `.bss` so
/// secondary harts can never release early on non-zeroed DRAM or before BSP clears `.bss`).
const SMP_RELEASE_WAIT: u32 = 0x5741_4954; // "WAIT"
/// Magic cookie published to `R20_SMP_RELEASE` once BSP has populated `boot_pgdir` and slots.
const SMP_RELEASE_GO: u32 = 0x5232_3053; // "R20S"

#[no_mangle]
static R20_SMP_RELEASE: AtomicU32 = AtomicU32::new(SMP_RELEASE_WAIT);

#[no_mangle]
static R20_SECONDARY_SLOTS: [SecondaryBootSlot; MAX_CPUS] =
    [const { SecondaryBootSlot::new() }; MAX_CPUS];

// Verify offsets read by `.Lsecondary_wait` assembly in `boot.rs`.
const _: () = {
    assert!(core::mem::size_of::<SecondaryBootSlot>() == 64);
    assert!(core::mem::offset_of!(SecondaryBootSlot, ready) == 0);
    assert!(core::mem::offset_of!(SecondaryBootSlot, logical_cpu) == 8);
    assert!(core::mem::offset_of!(SecondaryBootSlot, hart_id) == 16);
    assert!(core::mem::offset_of!(SecondaryBootSlot, entry_va) == 24);
    assert!(core::mem::offset_of!(SecondaryBootSlot, stack_top) == 32);
};

/// Result of parsing FDT metadata relevant to RISC-V platform initialization.
#[derive(Copy, Clone, Debug)]
pub struct ParsedFdtPlatform {
    pub timebase_hz: u64,
    pub uart_pa: Option<u64>,
    pub plic_pa: Option<u64>,
    pub rtc_pa: Option<u64>,
    pub hart_ids: [usize; MAX_CPUS],
    pub hart_count: usize,
}

impl Default for ParsedFdtPlatform {
    fn default() -> Self {
        Self {
            timebase_hz: plic::DEFAULT_TIMEBASE_HZ,
            uart_pa: None,
            plic_pa: None,
            rtc_pa: None,
            hart_ids: [usize::MAX; MAX_CPUS],
            hart_count: 0,
        }
    }
}

/// Carve a reserved range `[res_start, res_end)` out of a list of `Usable` regions,
/// splitting any overlapping usable region cleanly into at most two non-overlapping pieces.
fn carve_usable_region(
    usable: &mut [(u64, u64); MAX_MEM_REGIONS],
    usable_len: &mut usize,
    res_start: u64,
    res_end: u64,
) {
    if res_end <= res_start {
        return;
    }
    let mut i = 0;
    while i < *usable_len {
        let (s, e) = usable[i];
        if res_end <= s || res_start >= e {
            i += 1;
            continue;
        }
        if res_start <= s && res_end >= e {
            // Entire usable region is covered: remove it.
            usable[i] = usable[*usable_len - 1];
            *usable_len -= 1;
            continue;
        }
        if res_start <= s {
            // Trim left side.
            usable[i] = (res_end, e);
            i += 1;
        } else if res_end >= e {
            // Trim right side.
            usable[i] = (s, res_start);
            i += 1;
        } else {
            // Split into [s, res_start) and [res_end, e).
            usable[i] = (s, res_start);
            if *usable_len < MAX_MEM_REGIONS {
                usable[*usable_len] = (res_end, e);
                *usable_len += 1;
            }
            i += 1;
        }
    }
}

/// Populate `boot_info` and platform topology from a validated [`Fdt`].
///
/// Produces clean, non-overlapping [`MemRegion`] entries where OpenSBI firmware, the
/// kernel image, the initramfs, and the DTB are explicitly typed and carved out of
/// `MemRegionKind::Usable` regions.
pub fn populate_boot_info_from_fdt(
    boot_info: &mut BootInfo,
    fdt: &Fdt<'_>,
    boot_hart_id: usize,
    kernel_pa_start: PhysAddr,
    kernel_pa_end: PhysAddr,
    dtb_pa: PhysAddr,
) -> ParsedFdtPlatform {
    let mut plat = ParsedFdtPlatform::default();

    // 1. Parse `/cpus`: timebase-frequency and enabled supervisor-capable harts.
    if let Some(cpus_node) = fdt.find_node("/cpus") {
        if let Some(freq) = cpus_node
            .property("timebase-frequency")
            .and_then(|p| p.as_u64_or_u32())
        {
            if freq > 0 {
                plat.timebase_hz = freq;
            }
        }
    }

    let mut raw_harts = [usize::MAX; MAX_CPUS];
    let mut raw_count = 0usize;
    fdt.walk(|node| {
        if node.depth() == 2 && node.parent_name() == Some("cpus") {
            let is_cpu = node
                .property("device_type")
                .and_then(|p| p.as_str())
                .map_or(false, |s| s == "cpu")
                || node.name().starts_with("cpu@");
            if !is_cpu {
                return;
            }
            if let Some(status) = node.property("status").and_then(|p| p.as_str()) {
                if status == "disabled" {
                    return;
                }
            }
            if let Some(mmu) = node.property("mmu-type").and_then(|p| p.as_str()) {
                if mmu == "riscv,none" {
                    return;
                }
            }
            let hart = node
                .property("reg")
                .and_then(|p| p.as_u64_or_u32())
                .map(|v| v as usize)
                .unwrap_or(raw_count);
            if raw_count < MAX_CPUS {
                raw_harts[raw_count] = hart;
                raw_count += 1;
            }
        }
    });

    // Place boot_hart_id at logical CPU 0 and remaining harts in ascending order.
    plat.hart_ids[0] = boot_hart_id;
    plat.hart_count = 1;
    // Sort raw_harts ascending (insertion sort, no alloc).
    for i in 1..raw_count {
        let key = raw_harts[i];
        let mut j = i;
        while j > 0 && raw_harts[j - 1] > key {
            raw_harts[j] = raw_harts[j - 1];
            j -= 1;
        }
        raw_harts[j] = key;
    }
    for &h in &raw_harts[..raw_count] {
        if h != boot_hart_id && plat.hart_count < MAX_CPUS {
            // Avoid duplicates.
            let dup = plat.hart_ids[..plat.hart_count].iter().any(|&x| x == h);
            if !dup {
                plat.hart_ids[plat.hart_count] = h;
                plat.hart_count += 1;
            }
        }
    }
    boot_info.cpu_count = plat.hart_count as u32;
    boot_info.boot_cpu_id = 0;

    // 2. Parse `/chosen`: cmdline (`bootargs`) and initramfs (`linux,initrd-start`/`end`).
    if let Some(cmdline) = fdt.chosen_bootargs() {
        boot_info.set_cmdline(cmdline);
    }
    if let Some((initrd_pa, initrd_len)) = fdt.chosen_initrd() {
        boot_info.initramfs_pa = initrd_pa;
        boot_info.initramfs_len = initrd_len;
    }

    // 3. Probe UART0 (`ns16550a`) and PLIC (`riscv,plic0` / `sifive,plic-1.0.0`) addresses.
    let (root_ac, root_sc) = fdt.root_cells();
    let mut nodes = [None; 4];
    if fdt.find_compatible("ns16550a", &mut nodes) > 0 {
        if let Some(uart_node) = nodes[0] {
            if let Some((base, _len)) = uart_node.reg(root_ac, root_sc).next() {
                plat.uart_pa = Some(base);
            }
        }
    }
    nodes = [None; 4];
    let n_plic = fdt.find_compatible("sifive,plic-1.0.0", &mut nodes);
    let n_plic = if n_plic > 0 {
        n_plic
    } else {
        fdt.find_compatible("riscv,plic0", &mut nodes)
    };
    if n_plic > 0 {
        if let Some(plic_node) = nodes[0] {
            if let Some((base, _len)) = plic_node.reg(root_ac, root_sc).next() {
                plat.plic_pa = Some(base);
            }
        }
    }
    nodes = [None; 4];
    if fdt.find_compatible("google,goldfish-rtc", &mut nodes) > 0 {
        if let Some(rtc_node) = nodes[0] {
            if let Some((base, _len)) = rtc_node.reg(root_ac, root_sc).next() {
                plat.rtc_pa = Some(base);
            }
        }
    }

    // 4. Parse `/memory*` and carve out OpenSBI, Kernel, Initramfs, and DTB.
    let mut raw_mem = [MemRegion::default(); MAX_MEM_REGIONS];
    let n_mem = fdt.memory_regions(&mut raw_mem);

    let mut usable = [(0u64, 0u64); MAX_MEM_REGIONS];
    let mut usable_len = 0usize;
    let mut ram_min = u64::MAX;

    if n_mem > 0 {
        for r in &raw_mem[..n_mem] {
            let s = align_up_u64(r.base.as_u64(), PAGE_SIZE as u64);
            let e = align_down_u64(r.end().as_u64(), PAGE_SIZE as u64);
            if e > s && usable_len < MAX_MEM_REGIONS {
                usable[usable_len] = (s, e);
                usable_len += 1;
                if s < ram_min {
                    ram_min = s;
                }
            }
        }
    } else {
        usable[0] = (QEMU_RAM_BASE, QEMU_RAM_BASE + FALLBACK_RAM_LEN);
        usable_len = 1;
        ram_min = QEMU_RAM_BASE;
    }

    // Reserved range 1: OpenSBI firmware [ram_min, kernel_pa_start) (typically 0x80000000..0x80200000).
    let k_start = align_down_u64(kernel_pa_start.as_u64(), PAGE_SIZE as u64);
    let k_end = align_up_u64(kernel_pa_end.as_u64(), PAGE_SIZE as u64);
    if ram_min < k_start {
        carve_usable_region(&mut usable, &mut usable_len, ram_min, k_start);
        boot_info.add_region(
            PhysAddr::new(ram_min),
            k_start - ram_min,
            MemRegionKind::Reserved,
        );
    }

    // Reserved range 2: Kernel image [k_start, k_end).
    if k_end > k_start {
        carve_usable_region(&mut usable, &mut usable_len, k_start, k_end);
        boot_info.add_region(PhysAddr::new(k_start), k_end - k_start, MemRegionKind::Kernel);
    }

    // Reserved range 3: Initramfs (if present).
    if boot_info.has_initramfs() {
        let i_start = align_down_u64(boot_info.initramfs_pa.as_u64(), PAGE_SIZE as u64);
        let i_end = align_up_u64(
            boot_info
                .initramfs_pa
                .as_u64()
                .saturating_add(boot_info.initramfs_len),
            PAGE_SIZE as u64,
        );
        carve_usable_region(&mut usable, &mut usable_len, i_start, i_end);
        boot_info.add_region(
            PhysAddr::new(i_start),
            i_end - i_start,
            MemRegionKind::Initramfs,
        );
    }

    // Reserved range 4: DTB blob (if present).
    if !dtb_pa.is_null() {
        let d_start = align_down_u64(dtb_pa.as_u64(), PAGE_SIZE as u64);
        let d_end = align_up_u64(
            dtb_pa.as_u64().saturating_add(fdt.totalsize() as u64),
            PAGE_SIZE as u64,
        );
        carve_usable_region(&mut usable, &mut usable_len, d_start, d_end);
        boot_info.add_region(PhysAddr::new(d_start), d_end - d_start, MemRegionKind::Dtb);
    }

    // Sort remaining usable regions by base address and emit them into `boot_info`.
    for i in 1..usable_len {
        let key = usable[i];
        let mut j = i;
        while j > 0 && usable[j - 1].0 > key.0 {
            usable[j] = usable[j - 1];
            j -= 1;
        }
        usable[j] = key;
    }
    for &(s, e) in &usable[..usable_len] {
        if e > s {
            boot_info.add_region(PhysAddr::new(s), e - s, MemRegionKind::Usable);
        }
    }

    plat
}

/// Start secondary logical CPU `cpu_id` via OpenSBI HSM `hart_start`.
///
/// - If `entry_pa` is `PhysAddr::ZERO`, the secondary hart completes HAL initialization
///   and enters the idle `wfi` loop (servicing timer, PLIC, and TLB shootdown IPIs).
/// - If `entry_pa` is non-zero, it is converted to a higher-half function pointer
///   `extern "C" fn(usize) -> !` and invoked with `logical_cpu_id`.
pub fn start_secondary_cpu(
    cpu_id: usize,
    entry_pa: PhysAddr,
    stack_top: VirtAddr,
) -> SysResult<()> {
    if cpu_id == 0 || cpu_id >= MAX_CPUS {
        return Err(Errno::EINVAL);
    }
    let hart_id = plic::logical_to_hart(cpu_id).ok_or(Errno::ENODEV)?;

    let entry_va = if entry_pa.is_null() {
        0usize
    } else if entry_pa.as_u64() >= HHDM_OFFSET {
        entry_pa.as_usize()
    } else {
        entry_pa.to_virt(HHDM_OFFSET).as_usize()
    };

    let slot = &R20_SECONDARY_SLOTS[cpu_id];
    slot.logical_cpu.store(cpu_id, Ordering::Relaxed);
    slot.hart_id.store(hart_id, Ordering::Relaxed);
    slot.entry_va.store(entry_va, Ordering::Relaxed);
    slot.stack_top
        .store(stack_top.as_usize(), Ordering::Relaxed);
    slot.ready.store(1, Ordering::Release);
    R20_SMP_RELEASE.store(SMP_RELEASE_GO, Ordering::Release);

    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    {
        extern "C" {
            fn __r20_rv64_secondary_entry();
        }
        let tramp_va = __r20_rv64_secondary_entry as *const () as u64;
        let tramp_pa = tramp_va.wrapping_sub(HHDM_OFFSET);

        let ret = sbi::hart_start(hart_id, tramp_pa, cpu_id);
        if ret.error != sbi::SBI_SUCCESS
            && ret.error != sbi::SBI_ERR_ALREADY_AVAILABLE
            && ret.error != sbi::SBI_ERR_ALREADY_STARTED
        {
            return ret.into_sys_result().map(|_| ());
        }

        // Wait up to 2 seconds for secondary CPU to come online.
        let deadline = plic::rdtime().wrapping_add(plic::timebase_hz().saturating_mul(2));
        while let Some(pcpu) = plic::percpu_by_id(cpu_id) {
            if pcpu.online.load(Ordering::Acquire) != 0 {
                return Ok(());
            }
            if plic::rdtime() >= deadline {
                return Err(Errno::ETIMEDOUT);
            }
            core::hint::spin_loop();
        }
    }

    Ok(())
}

/// Remove the temporary early-boot identity mappings (`L2[0..256]`) from `boot_pgdir`
/// once all secondary harts have transitioned into the higher half.
pub fn unmap_boot_identity() {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    unsafe {
        let root_pa = mm::kernel_root_pa();
        if root_pa.is_null() {
            return;
        }
        let l2 = root_pa.to_virt(HHDM_OFFSET).as_mut_ptr::<u64>();
        for i in 0..mm::KERNEL_L2_START {
            core::ptr::write_volatile(l2.add(i), 0);
        }
        core::sync::atomic::fence(Ordering::Release);
        mm::sfence_vma_all();
    }
}

/// Higher-half Rust entry point for the bootstrap hart (logical CPU 0).
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[no_mangle]
pub extern "C" fn r20_rv64_bsp_start(boot_hart_id: usize, dtb_pa: u64) -> ! {
    extern "C" {
        static __text_start: u8;
        static _end: u8;
        static boot_pgdir: [u64; 512];
        static _boot_stack_end: u8;
        fn r20_kernel_main(boot_info: &BootInfo) -> !;
    }

    let kernel_va_start = unsafe { &__text_start as *const u8 as u64 };
    let kernel_va_end = unsafe { &_end as *const u8 as u64 };
    let kernel_pa_start = PhysAddr::new(kernel_va_start.wrapping_sub(HHDM_OFFSET));
    let kernel_pa_end = PhysAddr::new(kernel_va_end.wrapping_sub(HHDM_OFFSET));

    let pgdir_pa =
        PhysAddr::new((unsafe { boot_pgdir.as_ptr() as u64 }).wrapping_sub(HHDM_OFFSET));
    mm::set_kernel_root_pa(pgdir_pa);

    let bsp_sp = unsafe { &_boot_stack_end as *const u8 as usize };
    unsafe {
        plic::init_percpu(0, boot_hart_id, bsp_sp);
    }

    // Enable early UART0 console, user rdtime access, and trap handler.
    plic::uart_init();
    plic::enable_user_counters();
    trap::init_trap_vector();

    // Build architecture-neutral BootInfo from the OpenSBI DTB.
    let mut boot_info = BootInfo::empty(ArchKind::Riscv64);
    boot_info.hhdm_offset = HHDM_OFFSET;
    boot_info.kernel_pa_start = kernel_pa_start;
    boot_info.kernel_pa_end = kernel_pa_end;
    boot_info.dtb_pa = PhysAddr::new(dtb_pa);

    if dtb_pa != 0 {
        let dtb_va = (dtb_pa.wrapping_add(HHDM_OFFSET)) as *const u8;
        if let Ok(fdt) = unsafe { Fdt::from_ptr(dtb_va) } {
            let plat = populate_boot_info_from_fdt(
                &mut boot_info,
                &fdt,
                boot_hart_id,
                kernel_pa_start,
                kernel_pa_end,
                PhysAddr::new(dtb_pa),
            );
            plic::set_timebase_hz(plat.timebase_hz);
            if let Some(uart_pa) = plat.uart_pa {
                plic::configure_uart(uart_pa, plic::DEFAULT_UART0_IRQ);
                plic::uart_init();
            }
            if let Some(plic_pa) = plat.plic_pa {
                plic::configure_plic(plic_pa);
            }
            if let Some(rtc_pa) = plat.rtc_pa {
                plic::configure_rtc(rtc_pa);
            }
            plic::set_cpu_count(plat.hart_count);
            for (logical, &hart) in plat.hart_ids[..plat.hart_count].iter().enumerate() {
                plic::register_cpu_topology(logical, hart);
            }
        } else {
            plic::register_cpu_topology(0, boot_hart_id);
            plic::set_cpu_count(1);
            boot_info.add_region(
                PhysAddr::new(align_up_u64(kernel_pa_end.as_u64(), PAGE_SIZE as u64)),
                FALLBACK_RAM_LEN,
                MemRegionKind::Usable,
            );
        }
    } else {
        plic::register_cpu_topology(0, boot_hart_id);
        plic::set_cpu_count(1);
    }

    // Initialize PLIC context for BSP and unmask S-mode soft/timer/external IRQs in `sie`.
    plic::plic_init_hart(boot_hart_id, true);

    // Register global HAL and publish exact vDSO vvar page PA before handing off.
    KernelServices::register_hal(&RISCV64_HAL);
    KernelServices::set_vdso_page_pa(vdso::vvar_page_pa());

    // Seed shared 4 KiB VdsoPage timekeeping anchor with initial `rdtime` and real Goldfish RTC epoch.
    let now_cycles = plic::rdtime();
    let (real_sec, real_nsec) = plic::read_wall_clock_timespec(boot_info.cmdline_str());
    if real_sec > 0 {
        KernelServices::set_real_epoch_sec(real_sec as u64);
    }
    KernelServices::update_vdso(|vdso| {
        vdso.cycle_last = now_cycles;
        vdso.mono_sec = 0;
        vdso.mono_nsec = 0;
        vdso.real_sec = real_sec;
        vdso.real_nsec = real_nsec;
    });

    // Bring up all discovered secondary harts via OpenSBI HSM before entering `r20_kernel_main`,
    // then clear the temporary boot identity map (`L2[0..256]`) once all APs are in higher half.
    let total_cpus = plic::cpu_count().min(MAX_STATIC_BOOT_CPUS);
    for cpu in 1..total_cpus {
        if let Err(e) = start_secondary_cpu(cpu, PhysAddr::ZERO, VirtAddr::ZERO) {
            r20_core::kwarn!("SMP: failed to start RV64 CPU {}: {}", cpu, e);
        }
    }
    unmap_boot_identity();

    // Arm periodic supervisor timer tick (10 ms default) before entering kernel main.
    trap::set_timer_ns(trap::DEFAULT_TICK_NS);

    // Hand off to the architecture-independent monolithic kernel entry point.
    unsafe { r20_kernel_main(&boot_info) }
}

/// Higher-half Rust entry point for secondary harts launched via OpenSBI HSM.
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[no_mangle]
pub extern "C" fn r20_rv64_ap_start(logical_cpu: usize, hart_id: usize) -> ! {
    extern "C" {
        fn r20_secondary_cpu_main(cpu_id: usize) -> !;
    }

    let cur_sp: usize;
    unsafe {
        core::arch::asm!("mv {}, sp", out(reg) cur_sp, options(nomem, nostack));
        plic::init_percpu(logical_cpu, hart_id, cur_sp);
    }

    plic::enable_user_counters();
    trap::init_trap_vector();
    plic::plic_init_hart(hart_id, false);
    trap::set_timer_ns(trap::DEFAULT_TICK_NS);

    let entry_va = R20_SECONDARY_SLOTS[logical_cpu.min(MAX_CPUS - 1)]
        .entry_va
        .load(Ordering::Acquire);
    if entry_va != 0 {
        let entry_fn: extern "C" fn(usize) -> ! = unsafe { core::mem::transmute(entry_va) };
        entry_fn(logical_cpu);
    }

    unsafe { r20_secondary_cpu_main(logical_cpu) }
}

// --- Bare-Metal Entry Assembly (64B Linux Image Header + Early Sv39 Bring-Up) ---

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
core::arch::global_asm!(
    r#"
.option push
.option arch, +m, +a, +f, +d

.section .text.entry, "ax", @progbits
.globl _start
_start:
    # 64-byte RISC-V Linux Image header (v0.2):
    #   0x00: code0 (uncompressed jump to .Limage_entry)
    #   0x04: code1 (0)
    #   0x08: text_offset = 0x200000 (2 MiB from RAM base 0x80000000)
    #   0x10: image_size  = _end - _start
    #   0x18: flags       = 0 (little-endian)
    #   0x20: version     = 0.2
    #   0x30: magic       = "RISCV\0\0\0"
    #   0x38: magic2      = 0x05435352 ("RSC\x05")
    .option push
    .option norvc
    j       .Limage_entry
    .word   0
    .dword  0x200000
    .dword  _end - _start
    .dword  0
    .word   2
    .word   0
    .dword  0
    .ascii  "RISCV\0\0\0"
    .word   0x05435352
    .word   0
    .option pop

.Limage_entry:
    # Entered in S-mode from OpenSBI with a0 = hartid, a1 = dtb_pa.
    # Deterministically hand global boot to hart 0 via SBI HSM if possible,
    # falling back cleanly to atomic claim if hart 0 is unavailable.
    beqz    a0, .Lclaim_bsp
    mv      s0, a0
    mv      s1, a1
    li      a0, 0
    la      a1, _start
    mv      a2, s1
    li      a6, 0
    li      a7, 0x48534D
    ecall
    beqz    a0, .Lhandoff_ok
    li      t0, -6
    beq     a0, t0, .Lhandoff_ok
    mv      a0, s0
    mv      a1, s1
    j       .Lclaim_bsp

.Lhandoff_ok:
    mv      a0, s0
    mv      a1, s1
    j       __r20_rv64_secondary_entry

.Lclaim_bsp:
    la      t0, __r20_boot_hart_claim
.Lclaim_loop:
    lr.d    t1, (t0)
    bgez    t1, __r20_rv64_secondary_entry
    sc.d    t2, a0, (t0)
    bnez    t2, .Lclaim_loop

    # Save boot arguments in callee-saved registers across BSS zeroing.
    mv      s0, a0
    mv      s1, a1

    # Zero .bss (including boot_pgdir, boot_l1_ram0, and boot stacks).
    la      t0, _bss_start
    la      t1, _bss_end
.Lbss_zero:
    bgeu    t0, t1, .Lbss_done
    sd      zero, 0(t0)
    addi    t0, t0, 8
    j       .Lbss_zero
.Lbss_done:

    # Set temporary physical stack pointer for BSP.
    la      sp, _boot_stack_end

    # Build initial Sv39 page tables in boot_pgdir (L2) and boot_l1_ram0 (L1):
    #   Identity: L2[0] = PA 0..1G, L2[2..18] = PA 0x80000000..+16G
    #   Higher-half (HHDM = 0xFFFFFFC000000000):
    #     L2[256]      = PA 0x00000000 (1G MMIO, V|R|W|G|A|D = 0xE7)
    #     L2[257]      = PA 0x40000000 (1G PCIe MMIO, V|R|W|G|A|D = 0xE7)
    #     L2[258]      -> boot_l1_ram0 (512 x 2M megapages, PA 0x80000000..0xC0000000, 0xEF)
    #     L2[259..274] = PA 0xC0000000..+15G (1G direct-map RAM, 0xE7)
    la      t0, boot_pgdir

    # Identity L2[0]: PA 0x0000_0000, 1 GiB, V|R|W|X|A|D = 0xCF
    li      t1, 0xCF
    sd      t1, 0(t0)

    # Higher-half L2[256]: PA 0x0000_0000, 1 GiB, V|R|W|G|A|D = 0xE7
    li      t1, 0xE7
    li      t2, 256 * 8
    add     t3, t0, t2
    sd      t1, 0(t3)

    # Higher-half L2[257]: PA 0x4000_0000 (PPN<<10 = 0x1000_0000), V|R|W|G|A|D = 0xE7
    li      t1, 0x100000E7
    sd      t1, 8(t3)

    # Populate boot_l1_ram0[0..512] with 2 MiB megapages for PA 0x8000_0000..0xC000_0000.
    la      t4, boot_l1_ram0
    li      t1, 0x200000EF
    li      t2, 0
    li      t5, 512
    li      t6, 0x00080000
.Lfill_l1_ram0:
    slli    t3, t2, 3
    add     t3, t4, t3
    sd      t1, 0(t3)
    add     t1, t1, t6
    addi    t2, t2, 1
    bltu    t2, t5, .Lfill_l1_ram0

    # Install boot_l1_ram0 as branch entry in L2[258].
    srli    t4, t4, 12
    slli    t4, t4, 10
    ori     t4, t4, 1
    li      t2, 258 * 8
    add     t3, t0, t2
    sd      t4, 0(t3)

    # Map identity L2[2..18] (16 GiB RAM) and higher-half L2[259..274] (+1..+16 GiB RAM).
    li      t1, 0x200000CF
    li      t2, 2
    li      t5, 18
    li      t6, 0x10000000
.Lfill_ram_giga:
    slli    t3, t2, 3
    add     t3, t0, t3
    sd      t1, 0(t3)
    li      t4, 2
    beq     t2, t4, .Lskip_hh_slot2
    addi    t4, t2, 256
    slli    t4, t4, 3
    add     t4, t0, t4
    ori     t3, t1, 0x20
    andi    t3, t3, ~0x08
    sd      t3, 0(t4)
.Lskip_hh_slot2:
    add     t1, t1, t6
    addi    t2, t2, 1
    bltu    t2, t5, .Lfill_ram_giga

    # Enable Sv39 MMU and jump to higher-half BSP entry.
    la      t6, .Learly_trap
    csrw    stvec, t6
    fence   rw, rw
    sfence.vma zero, zero

    la      t0, boot_pgdir
    srli    t0, t0, 12
    li      t1, 8
    slli    t1, t1, 60
    or      t0, t0, t1
    csrw    satp, t0
    sfence.vma zero, zero
    fence.i

    la      t0, .Lhh_bsp_entry
    li      t1, 0xFFFFFFC000000000
    add     t0, t0, t1
    jr      t0

.Lhh_bsp_entry:
    # Now running in higher-half VA! Reload SP with higher-half VA.
    la      sp, _boot_stack_end
    csrw    sscratch, zero
    li      t0, (1 << 8) | (1 << 13)
    csrs    sstatus, t0
    li      t0, (1 << 18)
    csrc    sstatus, t0

    mv      a0, s0
    mv      a1, s1
    call    r20_rv64_bsp_start
.Lpark_forever:
    wfi
    j       .Lpark_forever

# Secondary hart entry point (entered in bare physical mode from SBI HSM hart_start
# or from the cold-boot lottery handoff with a0 = hart_id).
.balign 4
.globl __r20_rv64_secondary_entry
__r20_rv64_secondary_entry:
    mv      s1, a0
.Lsec_wait_release:
    la      t0, R20_SMP_RELEASE
    lw      t1, 0(t0)
    li      t2, 0x52323053
    beq     t1, t2, .Lsec_find_slot
    j       .Lsec_wait_release

.Lsec_find_slot:
    fence   rw, rw
    la      t6, R20_SECONDARY_SLOTS
    li      t2, 1
    li      t5, 64
.Lsec_scan:
    bgeu    t2, t5, .Lsec_wait_release
    slli    t3, t2, 6
    add     t3, t6, t3
    lw      t4, 0(t3)
    beqz    t4, .Lsec_next
    ld      t4, 16(t3)
    beq     t4, s1, .Lsec_found
.Lsec_next:
    addi    t2, t2, 1
    j       .Lsec_scan

.Lsec_found:
    mv      s0, t2
    ld      s2, 32(t3)

    # Enable Sv39 MMU using BSP-populated boot_pgdir.
    la      t6, .Learly_trap
    csrw    stvec, t6
    fence   rw, rw
    sfence.vma zero, zero

    la      t0, boot_pgdir
    srli    t0, t0, 12
    li      t1, 8
    slli    t1, t1, 60
    or      t0, t0, t1
    csrw    satp, t0
    sfence.vma zero, zero
    fence.i

    la      t0, .Lhh_ap_entry
    li      t1, 0xFFFFFFC000000000
    add     t0, t0, t1
    jr      t0

.Lhh_ap_entry:
    bnez    s2, .Lap_use_custom_sp
    la      sp, _boot_stack_end
    li      t0, 65536
    mul     t0, s0, t0
    sub     sp, sp, t0
    j       .Lap_sp_ready
.Lap_use_custom_sp:
    mv      sp, s2
.Lap_sp_ready:
    csrw    sscratch, zero
    li      t0, (1 << 8) | (1 << 13)
    csrs    sstatus, t0
    li      t0, (1 << 18)
    csrc    sstatus, t0

    mv      a0, s0
    mv      a1, s1
    call    r20_rv64_ap_start
    j       .Lpark_forever

# Stack-free emergency trap diagnostic handler active only across csrw satp.
# Prints T<scause>/<stval>/<sepc>\n directly to NS16550A UART at PA 0x10000000.
.balign 4
.Learly_trap:
    csrr    t0, scause
    csrr    t1, stval
    csrr    t2, sepc
    li      a0, 0x54
    jal     ra, .Learly_putc
    mv      t3, t0
    jal     ra, .Learly_hex
    li      a0, 0x2F
    jal     ra, .Learly_putc
    mv      t3, t1
    jal     ra, .Learly_hex
    li      a0, 0x2F
    jal     ra, .Learly_putc
    mv      t3, t2
    jal     ra, .Learly_hex
    li      a0, 0x0A
    jal     ra, .Learly_putc
1:  wfi
    j       1b

.Learly_hex:
    mv      a3, ra
    li      t4, 16
2:  srli    t5, t3, 60
    slli    t3, t3, 4
    li      t6, 10
    bltu    t5, t6, 3f
    addi    t5, t5, 55
    j       4f
3:  addi    t5, t5, 48
4:  mv      a0, t5
    jal     ra, .Learly_putc
    addi    t4, t4, -1
    bnez    t4, 2b
    jr      a3

.Learly_putc:
    li      a1, 0x10000000
    li      a2, 100000
5:  lbu     a4, 5(a1)
    andi    a4, a4, 0x20
    bnez    a4, 6f
    addi    a2, a2, -1
    bnez    a2, 5b
6:  sb      a0, 0(a1)
    ret

# Static page-aligned early boot page tables in .bss
.section .bss
.balign 4096
.globl boot_pgdir
boot_pgdir:
    .space 4096

.balign 4096
.globl boot_l1_ram0
boot_l1_ram0:
    .space 4096

# Static per-CPU boot stacks (8 x 64 KiB = 512 KiB) placed at start of .bss
.section .bss.stack, "aw", @nobits
.balign 4096
.globl _boot_stack_bottom
_boot_stack_bottom:
    .space 65536 * 8
.globl _boot_stack_end
_boot_stack_end:

# Cold-boot hart election atomic initialized to -1 in .data (not cleared by BSS loop)
.section .data
.balign 8
.globl __r20_boot_hart_claim
__r20_boot_hart_claim:
    .dword -1

.option pop
"#
);
