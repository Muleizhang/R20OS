//! R20 kernel boot orchestration: FDT enrichment, driver->devfs bridging, block filesystem
//! auto-mount (ext4/FAT32), kernel self-tests, and PID 1 `/init` launch skeleton.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use r20_core::addr::{PhysAddr, PAGE_SIZE};
use r20_core::dev_iface::CharDevice;
use r20_core::errno::SysResult;
use r20_core::fdt::Fdt;
use r20_core::hal::{BootInfo, MemRegion, MemRegionKind, MAX_MEM_REGIONS};
use r20_core::mm_iface::FrameRef;
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, PollEvents, RingBuf, SeqLock, SpinLock};
use r20_core::vfs_iface::{makedev, FileMode, FileOps, OpenFlags};

use crate::cmdline::BootConfig;

static ONLINE_CPUS: AtomicUsize = AtomicUsize::new(1);

/// Number of CPUs that have reached the kernel entry point.
#[inline]
pub fn online_cpu_count() -> usize {
    ONLINE_CPUS.load(Ordering::Acquire)
}

/// Secondary CPU notification invoked by `r20_secondary_cpu_main`.
pub fn register_secondary_cpu_online(cpu_id: usize) {
    let total = ONLINE_CPUS.fetch_add(1, Ordering::AcqRel) + 1;
    r20_core::kinfo!("SMP: CPU {} online (total online: {})", cpu_id, total);
}

/// Adapter exposing a `r20-drivers` `FileOps` device (DRM card/render, evdev, VT) as a named
/// `CharDevice` in `KernelServices` so `r20-vfs` `devfs` routes full ioctls, mmap & `st_rdev`.
struct FileOpsCharBridge {
    dev_name: String,
    rdev: u64,
    file: Arc<dyn FileOps>,
}

impl CharDevice for FileOpsCharBridge {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.file.read(buf)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.file.write(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.file.ioctl(cmd, arg)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        self.file.poll(events)
    }

    fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
        self.file.mmap_frame(page_offset)
    }

    fn dev_rdev(&self) -> u64 {
        self.rdev
    }

    fn name(&self) -> &str {
        &self.dev_name
    }
}

/// Register `r20-drivers`'s DRM (`/dev/dri/cardN`, `/dev/dri/renderD128`) and evdev
/// (`/dev/input/eventN`) file devices into `KernelServices::register_char_device` with exact
/// Linux `st_rdev` numbers so `devfs` exposes their full ioctl and dumb-buffer handlers.
pub fn bridge_driver_char_devices() {
    let drm_cnt = r20_drivers::drm_card_count();
    for idx in 0..drm_cnt {
        let name = format!("dri/card{}", idx);
        if KernelServices::char_device_by_name(&name).is_none() {
            if let Ok(file) = r20_drivers::open_drm_card(idx) {
                KernelServices::register_char_device(Arc::new(FileOpsCharBridge {
                    dev_name: name,
                    rdev: makedev(226, idx as u32),
                    file,
                }));
            }
        }
    }

    // Ensure `/dev/dri/renderD128` (226:128) is also visible in `CHAR_DEVICES` if registered
    // via `KernelServices::register_render_dev`.
    if KernelServices::char_device_by_name("dri/renderD128").is_none() {
        if let Some(render_dev) = KernelServices::drm_render_dev() {
            KernelServices::register_char_device(render_dev);
        }
    }

    let ev_cnt = r20_drivers::evdev_count();
    for idx in 0..ev_cnt {
        let name = format!("input/event{}", idx);
        if KernelServices::char_device_by_name(&name).is_none() {
            if let Ok(file) = r20_drivers::open_evdev(idx) {
                KernelServices::register_char_device(Arc::new(FileOpsCharBridge {
                    dev_name: name,
                    rdev: makedev(13, 64 + idx as u32),
                    file,
                }));
            }
        }
    }
}

/// Fill any missing `BootInfo` fields (memory regions, CPU count, cmdline, initramfs) from
/// the FDT blob if `dtb_pa` is provided and from `r20.initrd=` cmdline overrides.
pub fn enrich_boot_info(boot_info: &mut BootInfo) {
    if !boot_info.dtb_pa.is_null() {
        let dtb_va = boot_info.phys_to_virt(boot_info.dtb_pa);
        // SAFETY: Arch early boot mapped the DTB physical address into HHDM/identity memory.
        if let Ok(fdt) = unsafe { Fdt::from_ptr(dtb_va.as_ptr()) } {
            if boot_info.mem_region_count == 0 {
                let mut regs = [MemRegion::default(); MAX_MEM_REGIONS];
                let count = fdt.memory_regions(&mut regs);
                for reg in &regs[..count] {
                    boot_info.add_region(reg.base, reg.len, reg.kind);
                }
            }
            if boot_info.cpu_count <= 1 {
                let cpus = fdt.cpu_count();
                if cpus > 1 {
                    boot_info.cpu_count = cpus as u32;
                }
            }
            if boot_info.cmdline_len == 0 {
                if let Some(args) = fdt.chosen_bootargs() {
                    boot_info.set_cmdline(args);
                }
            }
            if !boot_info.has_initramfs() {
                if let Some((pa, len)) = fdt.chosen_initrd() {
                    boot_info.initramfs_pa = pa;
                    boot_info.initramfs_len = len;
                }
            }
        }
    }

    // Apply `r20.initrd=<addr>,<size>` fallback override (used e.g. on LoongArch64 QEMU).
    let override_initrd = BootConfig::parse(boot_info.cmdline_str()).initrd_override;
    if !boot_info.has_initramfs() {
        if let Some((pa, len)) = override_initrd {
            boot_info.initramfs_pa = pa;
            boot_info.initramfs_len = len;
        }
    }
}

/// Print early kernel boot banner and memory/firmware topology.
pub fn print_boot_banner(boot_info: &BootInfo, cfg: &BootConfig<'_>) {
    let mut usable_bytes: u64 = 0;
    for r in boot_info.regions() {
        if r.kind == MemRegionKind::Usable {
            usable_bytes = usable_bytes.saturating_add(r.len);
        }
    }

    r20_core::kprintln!("============================================================");
    r20_core::kinfo!(
        "R20 OS v0.3.0 | arch={} | cpus={} | mode={}",
        boot_info.arch.as_str(),
        boot_info.cpu_count,
        cfg.mode.as_str()
    );
    r20_core::kinfo!(
        "Memory: {} MiB usable ({} region(s)) | kernel={}..{} | hhdm={:#018x}",
        usable_bytes / (1024 * 1024),
        boot_info.mem_region_count,
        boot_info.kernel_pa_start,
        boot_info.kernel_pa_end,
        boot_info.hhdm_offset
    );
    if boot_info.has_initramfs() {
        r20_core::kinfo!(
            "Initramfs: {} ({} bytes)",
            boot_info.initramfs_pa,
            boot_info.initramfs_len
        );
    }
    if !boot_info.dtb_pa.is_null() {
        r20_core::kinfo!("DTB: {}", boot_info.dtb_pa);
    }
    if !boot_info.acpi_rsdp_pa.is_null() {
        r20_core::kinfo!("ACPI RSDP: {}", boot_info.acpi_rsdp_pa);
    }
    if boot_info.cmdline_len > 0 {
        r20_core::kinfo!("Cmdline: {}", boot_info.cmdline_str());
    }
    r20_core::kprintln!("============================================================");
}

/// Mount direct block root (`root=/dev/vda`) if requested on cmdline, re-mount standard pseudo
/// filesystems (`/dev`, `/proc`, `/sys`, `/tmp`, `/run`, `/dev/pts`), and auto-detect remaining
/// VirtIO-Blk disks onto `/mnt/ext4` and `/mnt/fat32` without ever double-mounting the root disk.
pub fn mount_block_filesystems(boot_info: &BootInfo, cfg: &BootConfig<'_>) {
    let Some(vfs) = KernelServices::vfs() else {
        return;
    };

    let mut mounted_root_blk: Option<&str> = None;

    if let Some(root_blk) = cfg.root_block_name() {
        let fstype = cfg.root_fstype.unwrap_or("ext4");
        let flags = if cfg.root_ro { 1u64 } else { 0u64 };
        match vfs.mount(root_blk, "/", fstype, flags) {
            Ok(()) => {
                mounted_root_blk = Some(root_blk);
                r20_core::kinfo!(
                    "VFS: mounted /dev/{} directly on / ({}, {})",
                    root_blk,
                    fstype,
                    if cfg.root_ro { "ro" } else { "rw" }
                );
                // Re-mount standard pseudo filesystems (`/dev`, `/dev/pts`, `/dev/shm`, `/proc`,
                // `/sys`, `/tmp`, `/run`) on top of the new block root with full `MountedFsOps`.
                if let Some(gvfs) = r20_vfs::global_vfs() {
                    if let Err(e) = gvfs.mount_standard_pseudo_fs() {
                        r20_core::kwarn!("VFS: pseudo-fs remount on / warning: {}", e);
                    }
                }
            }
            Err(e) => {
                r20_core::kerror!(
                    "VFS: failed to mount root=/dev/{} ({}): {}; falling back to initramfs",
                    root_blk,
                    fstype,
                    e
                );
                r20_vfs::unpack_boot_initramfs(boot_info);
                if let Some(gvfs) = r20_vfs::global_vfs() {
                    let _ = gvfs.mount_standard_pseudo_fs();
                }
            }
        }
    }

    let blocks = KernelServices::block_devices();
    if !cfg.disks && blocks.is_empty() {
        return;
    }

    let mut ext4_mounted = false;
    let mut fat32_mounted = false;

    for dev in &blocks {
        let src = dev.name();
        // CRITICAL: Never mount the active root block device a second time at `/mnt/ext4`.
        if mounted_root_blk == Some(src) {
            continue;
        }
        let _ = vfs.mkdir("/", "/mnt", FileMode::dir(0o755));
        if !ext4_mounted {
            let _ = vfs.mkdir("/", "/mnt/ext4", FileMode::dir(0o755));
            if vfs.mount(src, "/mnt/ext4", "ext4", 0).is_ok() {
                ext4_mounted = true;
                r20_core::kinfo!("VFS: mounted /dev/{} on /mnt/ext4 (ext4)", src);
                continue;
            }
        }
        if !fat32_mounted {
            let _ = vfs.mkdir("/", "/mnt/fat32", FileMode::dir(0o755));
            if vfs.mount(src, "/mnt/fat32", "vfat", 0).is_ok() {
                fat32_mounted = true;
                r20_core::kinfo!("VFS: mounted /dev/{} on /mnt/fat32 (vfat)", src);
                continue;
            }
        }
    }
}

/// Apply optional cmdline wall-clock epoch override (`r20.epoch=`) early during boot.
pub fn apply_boot_epoch(cfg: &BootConfig<'_>) {
    if let Some(sec) = cfg.epoch_sec {
        if sec >= 1_000_000_000 {
            KernelServices::set_real_epoch_sec(sec);
            r20_core::kinfo!("Time: seeded wall-clock epoch {} from cmdline", sec);
        }
    }
}

/// Apply optional static IPv4 cmdline override (`r20.ip=<ip>/<prefix>,<gw>`) after `r20_net::init`.
pub fn apply_network_config(cfg: &BootConfig<'_>) {
    if let Some((ip, prefix, gw)) = cfg.net_ip {
        if let Some(net) = KernelServices::net() {
            net.configure_ipv4(ip, prefix, gw);
            r20_core::kinfo!("Net: configured static IPv4 {}/{} gw {}", ip, prefix, gw);
        }
    }
}

/// Run kernel bring-up self-checks verifying Buddy+Slab allocator, sync primitives, VFS/mounts,
/// device registries, and timer, then emit `R20_BRINGUP_OK` and `R20_KERNEL_READY`.
pub fn run_bringup_selftest(boot_info: &BootInfo, cfg: &BootConfig<'_>) {
    // 1. Verify Buddy+Slab heap allocation & drop (including multi-page >8 KiB allocation).
    let mut v: Vec<u64> = Vec::with_capacity(2048);
    for i in 0..2048u64 {
        v.push(i * i);
    }
    assert_eq!(v[2047], 2047 * 2047);
    drop(v);

    // 2. Verify core synchronization & ring buffer primitives.
    let lock = SpinLock::new(1u32);
    *lock.lock() += 41;
    assert_eq!(*lock.lock(), 42);

    let irq_lock = IrqSpinLock::new(7u32);
    assert_eq!(*irq_lock.lock(), 7);

    let seq = SeqLock::new(0x1234_5678u64);
    seq.write(0xCAFE_BABEu64);
    assert_eq!(seq.read(), 0xCAFE_BABEu64);

    let mut rb = RingBuf::<u8>::with_capacity(16);
    assert_eq!(rb.write_bytes(b"r20-ok"), 6);
    let mut out = [0u8; 6];
    assert_eq!(rb.read_bytes(&mut out), 6);
    assert_eq!(&out, b"r20-ok");

    // 3. Spot-check VFS mounts when initramfs root or secondary disks are active.
    if let Some(vfs) = KernelServices::vfs() {
        if boot_info.has_initramfs() && cfg.root_block_name().is_none() {
            let init_ok = vfs.stat("/", "/init", true).is_ok();
            let bb_ok = vfs.stat("/", "/bin/busybox", true).is_ok();
            r20_core::kinfo!("VFS check: /init={} /bin/busybox={}", init_ok, bb_ok);
        }
        let has_secondary_disks =
            KernelServices::block_devices().len() > usize::from(cfg.root_block_name().is_some());
        if cfg.disks && has_secondary_disks {
            let mut ext4_ok = false;
            if let Ok(f) = vfs.open("/", "/mnt/ext4/hello.txt", OpenFlags::O_RDONLY, FileMode::default()) {
                let mut buf = [0u8; 64];
                if let Ok(n) = f.read(&mut buf) {
                    ext4_ok = n > 0 && core::str::from_utf8(&buf[..n]).map_or(false, |s| s.contains("ext4"));
                }
            }
            let mut fat_ok = false;
            if let Ok(f) = vfs.open("/", "/mnt/fat32/HELLO.TXT", OpenFlags::O_RDONLY, FileMode::default()) {
                let mut buf = [0u8; 64];
                if let Ok(n) = f.read(&mut buf) {
                    fat_ok = n > 0;
                }
            }
            r20_core::kinfo!("Disk check: /mnt/ext4/hello.txt={} /mnt/fat32/HELLO.TXT={}", ext4_ok, fat_ok);
        }
    }

    // 4. Report registered services, Slab state, and hardware timer status.
    let hal_present = KernelServices::hal().is_some();
    let fa_present = KernelServices::frame_alloc().is_some();
    let sched_present = KernelServices::sched().is_some();
    let vfs_present = KernelServices::vfs().is_some();
    let net_present = KernelServices::net().is_some();
    let slab_active = r20_mm::global_allocator().is_slab_active();
    let blk_cnt = KernelServices::block_devices().len();
    let nic_cnt = KernelServices::net_devices().len();
    let gpu_cnt = KernelServices::gpu_devices().len();
    let inp_cnt = KernelServices::input_devices().len();

    let (ticks, freq) = match KernelServices::hal() {
        Some(h) => (h.ticks(), h.ticks_per_sec()),
        None => (0, 0),
    };

    r20_core::kinfo!(
        "Services: hal={} mm={} slab={} sched={} vfs={} net={} | devs: blk={} nic={} gpu={} input={}",
        hal_present,
        fa_present,
        slab_active,
        sched_present,
        vfs_present,
        net_present,
        blk_cnt,
        nic_cnt,
        gpu_cnt,
        inp_cnt
    );
    r20_core::kinfo!(
        "Timer: ticks={} freq={} Hz | page_size={} | arch={} | online_cpus={}",
        ticks,
        freq,
        PAGE_SIZE,
        boot_info.arch.as_str(),
        online_cpu_count()
    );

    r20_core::kprintln!("R20_BRINGUP_OK");
    r20_core::kprintln!("R20_KERNEL_READY");
}

/// Build the initial environment variables for PID 1 (`/init` or `/bin/busybox`).
pub fn build_init_env(cfg: &BootConfig<'_>) -> Vec<String> {
    let mut env = Vec::new();
    env.push(String::from("PATH=/bin:/sbin:/usr/bin:/usr/sbin"));
    env.push(String::from("HOME=/root"));
    env.push(String::from("TERM=vt100"));

    let mut mode_kv = String::from("R20_MODE=");
    mode_kv.push_str(cfg.mode.as_str());
    env.push(mode_kv);

    env.push(String::from(if cfg.disks {
        "R20_DISKS=1"
    } else {
        "R20_DISKS=0"
    }));
    env.push(String::from(if cfg.probe {
        "R20_REQUIRE_PROBE=1"
    } else {
        "R20_REQUIRE_PROBE=0"
    }));
    if let Some(proxy) = cfg.proxy {
        let mut p = String::from("R20_PROXY=");
        p.push_str(proxy);
        env.push(p);
    }
    if let Some(dns) = cfg.net_dns {
        env.push(format!("R20_DNS={}", dns));
    }
    env
}

/// Flush all mounted writable filesystems and power off via HAL (or halt indefinitely).
pub fn poweroff_or_halt() -> ! {
    if let Some(vfs) = KernelServices::vfs() {
        let _ = vfs.sync_all();
    }
    if let Some(hal) = KernelServices::hal() {
        hal.poweroff();
    }
    loop {
        core::hint::spin_loop();
    }
}

/// Helper to construct a minimal physical address range sanity check during bringup.
#[allow(dead_code)]
pub const fn is_valid_pa_range(start: PhysAddr, end: PhysAddr) -> bool {
    end.as_u64() >= start.as_u64()
}
