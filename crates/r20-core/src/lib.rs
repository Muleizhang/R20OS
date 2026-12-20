//! `r20-core`: frozen shared types, synchronization primitives, HAL/subsystem interface traits,
//! zero-alloc FDT & ELF64 parsers, and global `KernelServices` registry for the R20 OS.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod addr;
pub mod dev_iface;
pub mod elf;
pub mod errno;
pub mod fdt;
pub mod hal;
pub mod log;
pub mod mm_iface;
pub mod net_iface;
pub mod perf;
pub mod sched_iface;
pub mod services;
pub mod sync;
pub mod time;
pub mod vfs_iface;

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicUsize, Ordering};

    use crate::addr::*;
    use crate::dev_iface::*;
    use crate::elf::*;
    use crate::errno::*;
    use crate::fdt::*;
    use crate::hal::*;
    use crate::mm_iface::*;
    use crate::net_iface::*;
    use crate::sched_iface::*;
    use crate::services::KernelServices;
    use crate::sync::*;
    use crate::time::*;
    use crate::vfs_iface::*;

    #[test]
    fn test_addr_and_page_flags() {
        assert_eq!(PAGE_SIZE, 4096);
        assert_eq!(HUGE_PAGE_SIZE, 2 * 1024 * 1024);
        assert_eq!(align_up(0, 4096), 0);
        assert_eq!(align_up(1, 4096), 4096);
        assert_eq!(align_up(4096, 4096), 4096);
        assert_eq!(align_down(4097, 4096), 4096);
        assert!(is_page_aligned(0x2000_0000));
        assert!(!is_page_aligned(0x2000_0001));

        let pa = PhysAddr::new(0x0200_1234);
        assert_eq!(pa.page_offset(), 0x234);
        assert_eq!(pa.page_align_down(), PhysAddr::new(0x0200_1000));
        assert_eq!(pa.page_align_up(), PhysAddr::new(0x0200_2000));
        assert_eq!(pa.frame_number(), 0x2001);
        assert_eq!(PhysAddr::from_pfn(0x2001), PhysAddr::new(0x0200_1000));

        let hhdm = 0xFFFF_8000_0000_0000u64;
        let va = pa.to_virt(hhdm);
        assert_eq!(va, VirtAddr::new(0xFFFF_8000_0200_1234));
        assert_eq!(va.to_phys(hhdm), pa);

        let mut flags = PageFlags::PRESENT | PageFlags::READ | PageFlags::USER;
        assert!(flags.contains(PageFlags::USER_RO));
        assert!(!flags.contains(PageFlags::WRITE));
        flags.insert(PageFlags::WRITE | PageFlags::COW);
        assert!(flags.contains(PageFlags::COW));
        flags.remove(PageFlags::WRITE);
        assert!(!flags.contains(PageFlags::WRITE));
        assert!(flags.intersects(PageFlags::COW));
    }

    #[test]
    fn test_errno_and_sysresult() {
        assert_eq!(Errno::ENOENT.as_i32(), 2);
        assert_eq!(Errno::ENOENT.to_isize(), -2);
        assert_eq!(Errno::EWOULDBLOCK, Errno::EAGAIN);
        assert_eq!(Errno::from_i32(38), Some(Errno::ENOSYS));
        assert_eq!(Errno::from_i32(9999), None);

        let ok: SysResult<usize> = Ok(42);
        let err: SysResult<usize> = Err(Errno::EFAULT);
        assert_eq!(to_isize(ok), 42);
        assert_eq!(to_isize(err), -14);
        assert_eq!(ok.to_isize(), 42);
        assert_eq!(err.to_isize(), -14);
    }

    #[test]
    fn test_spinlock_rwlock_seqlock_percpu() {
        let lock = SpinLock::with_rank(10usize, LockRank::Process);
        assert_eq!(lock.rank(), LockRank::Process);
        {
            let mut g = lock.lock();
            assert!(lock.is_locked());
            assert!(lock.try_lock().is_none());
            *g += 5;
        }
        assert!(!lock.is_locked());
        assert_eq!(*lock.lock(), 15);

        let irq_lock = IrqSpinLock::with_rank(7u32, LockRank::Irq);
        *irq_lock.lock() = 99;
        assert_eq!(*irq_lock.lock(), 99);

        let rw = RwSpinLock::new(100u64);
        {
            let r1 = rw.read();
            let r2 = rw.read();
            assert_eq!(*r1, 100);
            assert_eq!(*r2, 100);
            assert!(rw.try_write().is_none());
        }
        {
            let mut w = rw.write();
            *w = 200;
            assert!(rw.try_read().is_none());
        }
        assert_eq!(*rw.read(), 200);

        let sl = SeqLock::new((1u64, 2u64));
        assert_eq!(sl.read(), (1, 2));
        sl.write((3, 4));
        assert_eq!(sl.read(), (3, 4));
        sl.update(|v| {
            v.0 += 10;
            v.1 += 20;
        });
        assert_eq!(sl.read(), (13, 24));
        assert_eq!(sl.seq() & 1, 0);

        assert_eq!(core::mem::align_of::<CachePadded<u64>>(), 64);
        let pcpu = PerCpu::from_fn(|cpu| cpu * 10);
        assert_eq!(*pcpu.get_cpu(0), 0);
        assert_eq!(*pcpu.get_cpu(7), 70);
        assert_eq!(*pcpu.get_cpu(MAX_CPUS - 1), (MAX_CPUS - 1) * 10);
    }

    #[test]
    fn test_ringbuf_and_waitqueue() {
        let mut rb = RingBuf::with_capacity(4);
        assert!(rb.is_empty());
        assert_eq!(rb.push(1), Ok(()));
        assert_eq!(rb.push(2), Ok(()));
        assert_eq!(rb.push(3), Ok(()));
        assert_eq!(rb.push(4), Ok(()));
        assert!(rb.is_full());
        assert_eq!(rb.push(5), Err(5));
        assert_eq!(rb.pop(), Some(1));
        assert_eq!(rb.push(5), Ok(()));
        assert_eq!(rb.pop(), Some(2));
        assert_eq!(rb.pop(), Some(3));
        assert_eq!(rb.pop(), Some(4));
        assert_eq!(rb.pop(), Some(5));
        assert_eq!(rb.pop(), None);

        // Byte ring wrap-around test.
        let mut bytes = RingBuf::<u8>::with_capacity(8);
        assert_eq!(bytes.write_bytes(b"abcdef"), 6);
        let mut out = [0u8; 4];
        assert_eq!(bytes.read_bytes(&mut out), 4);
        assert_eq!(&out, b"abcd");
        assert_eq!(bytes.write_bytes(b"123456"), 6);
        let mut out2 = [0u8; 8];
        assert_eq!(bytes.read_bytes(&mut out2), 8);
        assert_eq!(&out2, b"ef123456");

        // Tokenized WaitQueue test.
        let wq = WaitQueue::new();
        let t1 = wq.prepare_wait(TaskId(101));
        let t2 = wq.prepare_wait(TaskId(102));
        assert_eq!(wq.waiter_count(), 2);
        assert!(!wq.is_token_woken(t1));
        assert_eq!(wq.wake_one(), Some(TaskId(101)));
        assert!(wq.is_token_woken(t1));
        assert!(wq.is_token_woken(t2));
        assert_eq!(wq.waiter_count(), 1);
        assert_eq!(wq.wake_all(), 1);
        assert_eq!(wq.waiter_count(), 0);

        let ev = PollEvents::POLLIN | PollEvents::EPOLLET;
        assert!(ev.contains(PollEvents::POLLIN));
        assert!(ev.contains(PollEvents::EPOLLET));
        assert!(!ev.contains(PollEvents::POLLOUT));
    }

    #[test]
    fn test_time_and_vdso() {
        let ts = Timespec::from_nanos(2_500_000_000);
        assert_eq!(ts.tv_sec, 2);
        assert_eq!(ts.tv_nsec, 500_000_000);
        assert!(ts.is_valid());
        assert_eq!(ts.to_nanos(), 2_500_000_000);

        let tv = Timeval::from_timespec(ts);
        assert_eq!(tv.tv_sec, 2);
        assert_eq!(tv.tv_usec, 500_000);
        assert_eq!(ClockId::from_i32(1), Some(ClockId::Monotonic));

        // 10 MHz clock (e.g. QEMU RISC-V / AArch64 timer)
        let mut vdso = VdsoData::new(10_000_000);
        vdso.mono_sec = 5;
        vdso.mono_nsec = 200_000_000;
        vdso.cycle_last = 1_000;
        // +15_000_000 cycles at 10 MHz = +1.5 seconds
        let now = vdso.read_monotonic(15_001_000);
        assert_eq!(now.tv_sec, 6);
        assert!((now.tv_nsec - 700_000_000).abs() <= 100);
    }

    #[test]
    fn test_frame_ref_refcounting() {
        static CLONES: AtomicUsize = AtomicUsize::new(0);
        static DROPS: AtomicUsize = AtomicUsize::new(0);

        fn on_clone(_pa: PhysAddr, _ord: FrameOrder) {
            CLONES.fetch_add(1, Ordering::SeqCst);
        }
        fn on_drop(_pa: PhysAddr, _ord: FrameOrder) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }

        {
            let f1 = FrameRef::new(PhysAddr::new(0x10_0000), FrameOrder::Page4K, on_clone, on_drop);
            let f2 = f1.clone();
            assert_eq!(f1.pa(), f2.pa());
            assert_eq!(f1.size(), PAGE_SIZE);
            assert!(!f1.is_huge());
        }
        assert_eq!(CLONES.load(Ordering::SeqCst), 1);
        assert_eq!(DROPS.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_boot_info_and_signals_and_vfs_types() {
        let mut bi = BootInfo::empty(ArchKind::Riscv64);
        bi.add_region(PhysAddr::new(0x8000_0000), 512 * 1024 * 1024, MemRegionKind::Usable);
        bi.set_cmdline("console=ttyS0 r20.mode=smoke");
        assert_eq!(bi.regions().len(), 1);
        assert_eq!(bi.cmdline_str(), "console=ttyS0 r20.mode=smoke");

        let mut set = SignalSet::empty();
        set.add(sig::SIGTERM);
        set.add(sig::SIGINT);
        assert!(set.contains(sig::SIGINT));
        assert_eq!(set.first_pending(), Some(sig::SIGINT));
        set.remove(sig::SIGINT);
        assert_eq!(set.first_pending(), Some(sig::SIGTERM));

        assert_eq!(WaitStatus::Exited(42).to_linux_wstatus(), 42 << 8);
        assert_eq!(
            WaitStatus::Signaled {
                sig: sig::SIGKILL,
                core_dumped: false
            }
            .to_linux_wstatus(),
            9
        );

        let mode = FileMode::reg(0o644);
        assert!(mode.is_reg());
        assert_eq!(mode.permissions(), 0o644);
        assert_eq!(mode.to_d_type(), DT_REG);

        let ip = Ipv4Addr::LOCALHOST;
        assert!(ip.is_loopback());
        assert_eq!(ip.to_u32_be(), 0x7f00_0001);
        assert_eq!(core::mem::size_of::<InputEvent>(), 24);
    }

    /// Build a valid synthetic FDT binary in memory for testing the zero-alloc FDT parser.
    fn build_test_fdt() -> Vec<u8> {
        let mut strings = Vec::new();
        let mut add_str = |s: &str| -> u32 {
            let off = strings.len() as u32;
            strings.extend_from_slice(s.as_bytes());
            strings.push(0);
            off
        };

        let s_addr_cells = add_str("#address-cells");
        let s_size_cells = add_str("#size-cells");
        let s_dev_type = add_str("device_type");
        let s_reg = add_str("reg");
        let s_bootargs = add_str("bootargs");
        let s_initrd_start = add_str("linux,initrd-start");
        let s_initrd_end = add_str("linux,initrd-end");
        let s_compat = add_str("compatible");

        let mut st = Vec::new();
        let push_u32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_be_bytes());
        let push_begin = |v: &mut Vec<u8>, name: &str| {
            push_u32(v, 1);
            v.extend_from_slice(name.as_bytes());
            v.push(0);
            while v.len() % 4 != 0 {
                v.push(0);
            }
        };
        let push_prop = |v: &mut Vec<u8>, nameoff: u32, val: &[u8]| {
            push_u32(v, 3);
            push_u32(v, val.len() as u32);
            push_u32(v, nameoff);
            v.extend_from_slice(val);
            while v.len() % 4 != 0 {
                v.push(0);
            }
        };
        let push_end = |v: &mut Vec<u8>| push_u32(v, 2);

        // Root node
        push_begin(&mut st, "");
        push_prop(&mut st, s_addr_cells, &2u32.to_be_bytes());
        push_prop(&mut st, s_size_cells, &2u32.to_be_bytes());

        // /memory@80000000
        push_begin(&mut st, "memory@80000000");
        push_prop(&mut st, s_dev_type, b"memory\0");
        let mut reg = Vec::new();
        reg.extend_from_slice(&0x8000_0000u64.to_be_bytes());
        reg.extend_from_slice(&(512u64 * 1024 * 1024).to_be_bytes());
        push_prop(&mut st, s_reg, &reg);
        push_end(&mut st);

        // /cpus with 2 CPUs
        push_begin(&mut st, "cpus");
        push_begin(&mut st, "cpu@0");
        push_prop(&mut st, s_dev_type, b"cpu\0");
        push_end(&mut st);
        push_begin(&mut st, "cpu@1");
        push_prop(&mut st, s_dev_type, b"cpu\0");
        push_end(&mut st);
        push_end(&mut st);

        // /chosen
        push_begin(&mut st, "chosen");
        push_prop(&mut st, s_bootargs, b"earlycon r20.smoke=1\0");
        push_prop(&mut st, s_initrd_start, &0x8400_0000u64.to_be_bytes());
        push_prop(&mut st, s_initrd_end, &0x8420_0000u64.to_be_bytes());
        push_end(&mut st);

        // /soc/virtio_mmio@10001000
        push_begin(&mut st, "soc");
        push_begin(&mut st, "virtio_mmio@10001000");
        push_prop(&mut st, s_compat, b"virtio,mmio\0");
        let mut vreg = Vec::new();
        vreg.extend_from_slice(&0x1000_1000u64.to_be_bytes());
        vreg.extend_from_slice(&0x1000u64.to_be_bytes());
        push_prop(&mut st, s_reg, &vreg);
        push_end(&mut st);
        push_end(&mut st);

        push_end(&mut st); // end root
        push_u32(&mut st, 9); // FDT_END

        let off_mem_rsvmap = 40u32;
        let mem_rsvmap = [0u8; 16];
        let off_dt_struct = off_mem_rsvmap + mem_rsvmap.len() as u32;
        let size_dt_struct = st.len() as u32;
        let off_dt_strings = off_dt_struct + size_dt_struct;
        let size_dt_strings = strings.len() as u32;
        let totalsize = off_dt_strings + size_dt_strings;

        let mut blob = Vec::with_capacity(totalsize as usize);
        push_u32(&mut blob, FDT_MAGIC);
        push_u32(&mut blob, totalsize);
        push_u32(&mut blob, off_dt_struct);
        push_u32(&mut blob, off_dt_strings);
        push_u32(&mut blob, off_mem_rsvmap);
        push_u32(&mut blob, 17); // version
        push_u32(&mut blob, 16); // last_comp_version
        push_u32(&mut blob, 0); // boot_cpuid_phys
        push_u32(&mut blob, size_dt_strings);
        push_u32(&mut blob, size_dt_struct);
        blob.extend_from_slice(&mem_rsvmap);
        blob.extend_from_slice(&st);
        blob.extend_from_slice(&strings);
        blob
    }

    #[test]
    fn test_fdt_parser() {
        let blob = build_test_fdt();
        let fdt = Fdt::from_bytes(&blob).expect("valid FDT");
        assert_eq!(fdt.totalsize(), blob.len());

        let mut regions = [MemRegion::default(); 4];
        let n = fdt.memory_regions(&mut regions);
        assert_eq!(n, 1);
        assert_eq!(regions[0].base, PhysAddr::new(0x8000_0000));
        assert_eq!(regions[0].len, 512 * 1024 * 1024);

        assert_eq!(fdt.cpu_count(), 2);
        assert_eq!(fdt.chosen_bootargs(), Some("earlycon r20.smoke=1"));
        assert_eq!(
            fdt.chosen_initrd(),
            Some((PhysAddr::new(0x8400_0000), 0x20_0000))
        );

        let mut virtio = [None; 4];
        let vn = fdt.find_compatible("virtio,mmio", &mut virtio);
        assert_eq!(vn, 1);
        let node = virtio[0].unwrap();
        assert_eq!(node.name(), "virtio_mmio@10001000");
        let reg = node.reg(2, 2).next();
        assert_eq!(reg, Some((0x1000_1000, 0x1000)));
    }

    #[test]
    fn test_elf64_parser() {
        let mut img = vec![0u8; 256];
        // Header
        img[0..4].copy_from_slice(&ELFMAG);
        img[4] = ELFCLASS64;
        img[5] = ELFDATA2LSB;
        img[6] = EV_CURRENT;
        img[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        img[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        img[20..24].copy_from_slice(&1u32.to_le_bytes());
        img[24..32].copy_from_slice(&0x40_1000u64.to_le_bytes()); // e_entry
        img[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        img[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        img[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        img[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

        // Phdr 0: PT_LOAD at offset 192, filesz 16, memsz 32
        let p0 = 64;
        img[p0..p0 + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        img[p0 + 4..p0 + 8].copy_from_slice(&(PF_R | PF_X).to_le_bytes());
        img[p0 + 8..p0 + 16].copy_from_slice(&192u64.to_le_bytes());
        img[p0 + 16..p0 + 24].copy_from_slice(&0x40_1000u64.to_le_bytes());
        img[p0 + 32..p0 + 40].copy_from_slice(&16u64.to_le_bytes());
        img[p0 + 40..p0 + 48].copy_from_slice(&32u64.to_le_bytes());
        img[p0 + 48..p0 + 56].copy_from_slice(&4096u64.to_le_bytes());

        // Phdr 1: PT_INTERP at offset 208, "/lib/ld.so\0"
        let p1 = 64 + 56;
        img[p1..p1 + 4].copy_from_slice(&PT_INTERP.to_le_bytes());
        img[p1 + 4..p1 + 8].copy_from_slice(&PF_R.to_le_bytes());
        img[p1 + 8..p1 + 16].copy_from_slice(&208u64.to_le_bytes());
        img[p1 + 32..p1 + 40].copy_from_slice(&11u64.to_le_bytes());
        img[p1 + 40..p1 + 48].copy_from_slice(&11u64.to_le_bytes());

        img[192..208].copy_from_slice(&[0x90; 16]);
        img[208..219].copy_from_slice(b"/lib/ld.so\0");

        let elf = Elf64File::parse(&img).expect("valid ELF64");
        assert_eq!(elf.entry(), 0x40_1000);
        assert!(!elf.is_pie());
        assert_eq!(elf.interp(), Some("/lib/ld.so"));
        let loads: Vec<_> = elf.load_segments().collect();
        assert_eq!(loads.len(), 1);
        assert_eq!(elf.segment_data(&loads[0]).unwrap(), &[0x90; 16]);
        assert!(loads[0].to_user_page_flags().contains(PageFlags::USER_RX));
    }

    #[test]
    fn test_services_device_registry_and_syscall_dispatch() {
        struct DummyBlk;
        impl BlockDevice for DummyBlk {
            fn read_blocks(&self, _lba: u64, _buf: &mut [u8]) -> SysResult<usize> {
                Ok(512)
            }
            fn write_blocks(&self, _lba: u64, _buf: &[u8]) -> SysResult<usize> {
                Ok(512)
            }
            fn flush(&self) -> SysResult<()> {
                Ok(())
            }
            fn block_size(&self) -> usize {
                512
            }
            fn num_blocks(&self) -> u64 {
                1024
            }
            fn name(&self) -> &str {
                "vda-test"
            }
        }

        KernelServices::register_block_device(Arc::new(DummyBlk));
        let found = KernelServices::block_device_by_name("vda-test").expect("block device");
        assert_eq!(found.block_size(), 512);
        assert_eq!(found.num_blocks(), 1024);

        fn mock_syscall(frame: &mut dyn TrapFrame) {
            frame.set_ret(frame.syscall_nr() + frame.arg(0));
        }
        KernelServices::register_syscall_handler(mock_syscall);
        let mut regs = TrapRegs {
            syscall_nr: 39,
            args: [10, 0, 0, 0, 0, 0],
            ..Default::default()
        };
        KernelServices::dispatch_syscall(&mut regs);
        assert_eq!(regs.ret(), 49);
    }

    #[test]
    fn test_audit_fixes_regression() {
        // 1. LockRank Heap < FrameAlloc
        assert!(LockRank::Heap < LockRank::FrameAlloc);

        // 2. checked_align_up overflow safety
        assert_eq!(checked_align_up(usize::MAX, 4096), None);
        assert_eq!(checked_align_up_u64(u64::MAX, 4096), None);
        assert_eq!(checked_align_up(4097, 4096), Some(8192));
        assert_eq!(PhysAddr::new(u64::MAX).checked_align_up(4096), None);

        // 3. MmapProt only sets PRESENT when R/W/X bits are non-zero
        assert!(!MmapProt(0x80).to_page_flags().contains(PageFlags::PRESENT));
        assert!(MmapProt::READ.to_page_flags().contains(PageFlags::PRESENT));

        // 4. Timespec negative tv_nsec safety & VdsoData backward skew clamp
        let neg = Timespec::new(10, -5).add_nanos(500);
        assert_eq!(neg, Timespec::new(10, 500));

        let mut vd = VdsoData::new(10_000_000);
        vd.cycle_last = 10_000;
        assert_eq!(vd.delta_ns(9_999), 0); // 1-cycle backward skew clamps to 0
        assert_eq!(vd.delta_ns(10_000), 0);
        assert!(vd.delta_ns(20_000) > 0);

        // 5. Dedicated 4 KiB-aligned VdsoPage updates VdsoData.seq atomically
        let _vdso_guard = VDSO_TEST_GUARD.lock();
        assert!(KernelServices::vdso_page_va().is_page_aligned());
        let before = KernelServices::read_vdso().seq;
        KernelServices::update_vdso(|d| {
            d.mono_sec = 42;
            d.mono_nsec = 123;
        });
        let after = KernelServices::read_vdso();
        assert_eq!(after.seq, before.wrapping_add(2));
        assert_eq!(after.seq & 1, 0);
        assert_eq!(after.mono_sec, 42);
        assert_eq!(after.mono_nsec, 123);
        drop(_vdso_guard);

        // 6. WaitQueue stack-batched wake_all (>16 waiters) & prepare_wait seq update
        let wq = WaitQueue::new();
        for i in 1..=25u64 {
            let _ = wq.prepare_wait(TaskId(i));
        }
        assert_eq!(wq.waiter_count(), 25);
        assert_eq!(wq.wake_all(), 25);
        assert_eq!(wq.waiter_count(), 0);

        // Re-registering same TaskId updates wait_seq so finish_wait removes it cleanly.
        let t_old = wq.prepare_wait(TaskId(77));
        let _ = wq.wake_n(0); // bumps seq without removing TaskId(77)
        let t_new = wq.prepare_wait(TaskId(77));
        assert_ne!(t_old.wait_seq, t_new.wait_seq);
        wq.finish_wait(t_new);
        assert_eq!(wq.waiter_count(), 0);
    }

    #[test]
    fn test_wayland_core_hooks() {
        use crate::net_iface::{SockDomain, SocketAddr, AF_NETLINK, NETLINK_KOBJECT_UEVENT};
        use crate::vfs_iface::{dev_major, dev_minor, makedev};
        use core::sync::atomic::{AtomicU32, Ordering};

        // makedev / dev_major / dev_minor round-trip including extended minors (>= 256)
        assert_eq!(makedev(226, 0), (226u64 << 8) | 0);
        assert_eq!(makedev(226, 128), (226u64 << 8) | 128);
        assert_eq!(makedev(13, 64), (13u64 << 8) | 64);
        assert_eq!(makedev(4, 1), (4u64 << 8) | 1);
        let ext = makedev(0x1234, 0x5678);
        assert_eq!(dev_major(ext), 0x1234);
        assert_eq!(dev_minor(ext), 0x5678);

        assert_eq!(SockDomain::from_i32(AF_NETLINK), Some(SockDomain::Netlink));
        assert_eq!(NETLINK_KOBJECT_UEVENT, 15);
        assert_eq!(
            SocketAddr::Netlink { pid: 1, groups: 1 },
            SocketAddr::Netlink { pid: 1, groups: 1 }
        );

        static UEVENT_SEEN: AtomicU32 = AtomicU32::new(0);
        static FS_MASK_SEEN: AtomicU32 = AtomicU32::new(0);
        fn on_uevent(_a: &str, _s: &str, _p: &str, _d: &str, maj: u32, min: u32) {
            UEVENT_SEEN.store((maj << 16) | min, Ordering::SeqCst);
        }
        fn on_fs(_parent: &str, _name: &str, mask: u32) {
            FS_MASK_SEEN.store(mask, Ordering::SeqCst);
        }
        KernelServices::register_uevent_emitter(on_uevent);
        KernelServices::emit_uevent("add", "drm", "/devices/drm/card0", "dri/card0", 226, 0);
        assert_eq!(UEVENT_SEEN.load(Ordering::SeqCst), 226 << 16);

        KernelServices::register_fs_notify(on_fs);
        KernelServices::emit_fs_notify("/tmp", "wayland-0", 0x100);
        assert_eq!(FS_MASK_SEEN.load(Ordering::SeqCst), 0x100);
    }

    static VDSO_TEST_GUARD: SpinLock<()> = SpinLock::with_rank((), LockRank::Vfs);

    #[test]
    fn test_wave0_desktop_and_net_contracts() {
        use crate::dev_iface::InputSysfsCaps;
        use crate::net_iface::{
            Ipv4Addr, NetIfInfo, NetRouteInfo, ScmAncillary, UCred, NETLINK_ROUTE,
            SCM_CREDENTIALS, SO_PASSCRED,
        };
        use crate::services::ProcInfo;
        use crate::vfs_iface::KStatFs;
        use core::sync::atomic::{AtomicU32, Ordering};

        // InputSysfsCaps
        let caps = InputSysfsCaps {
            ev: String::from("1b"),
            bustype: 0x0006,
            vendor: 0x1af4,
            product: 0x1052,
            version: 1,
            ..Default::default()
        };
        assert_eq!(caps.ev, "1b");
        assert_eq!(caps.vendor, 0x1af4);

        // NetIfInfo, NetRouteInfo, UCred, ScmAncillary
        assert_eq!(NETLINK_ROUTE, 0);
        assert_eq!(SCM_CREDENTIALS, 2);
        assert_eq!(SO_PASSCRED, 16);
        let iface = NetIfInfo {
            name: NetIfInfo::name_bytes("eth0"),
            index: 2,
            mtu: 1500,
            ipv4: Some(Ipv4Addr::new(10, 0, 2, 15)),
            ipv4_prefix: 24,
            ..Default::default()
        };
        assert_eq!(iface.name_str(), "eth0");
        let route = NetRouteInfo {
            dst: Ipv4Addr::UNSPECIFIED,
            prefix: 0,
            gateway: Ipv4Addr::new(10, 0, 2, 2),
            oif_index: 2,
        };
        assert_eq!(route.gateway, Ipv4Addr::new(10, 0, 2, 2));

        let mut anc = ScmAncillary::new();
        assert!(anc.is_empty());
        anc.cred = Some(UCred { pid: 7, uid: 0, gid: 0 });
        assert!(!anc.is_empty());

        // KStatFs
        let sfs = KStatFs { f_type: 0xEF53, f_bsize: 4096, f_namelen: 255, ..Default::default() };
        assert_eq!(sfs.f_type, 0xEF53);

        // PTY hooks & ProcInfo inspector hooks
        fn fake_ptmx(_f: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
            Err(Errno::ENODEV)
        }
        fn fake_pts(_id: u32, _f: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
            Err(Errno::ENOENT)
        }
        fn fake_list_pts() -> Vec<u32> {
            vec![0, 1]
        }
        KernelServices::register_pty_hooks(fake_ptmx, fake_pts, fake_list_pts);
        assert_eq!(KernelServices::list_pts(), Some(vec![0, 1]));
        assert!(KernelServices::open_ptmx(OpenFlags::O_RDWR).is_some());

        fn fake_inspect(pid: Pid) -> Option<ProcInfo> {
            Some(ProcInfo {
                pid,
                ppid: 1,
                pgid: pid,
                comm: String::from("labwc"),
                exe: String::from("/usr/bin/labwc"),
                cwd: String::from("/root"),
                ..Default::default()
            })
        }
        fn fake_list_pids() -> Vec<Pid> {
            vec![1, 42]
        }
        fn fake_get_fd(_pid: Pid, _fd: i32) -> Option<Arc<dyn FileOps>> {
            None
        }
        KernelServices::register_proc_inspector(fake_inspect, fake_list_pids, fake_get_fd);
        assert_eq!(KernelServices::list_proc_pids(), Some(vec![1, 42]));
        assert_eq!(KernelServices::inspect_proc(42).unwrap().comm, "labwc");
        assert!(KernelServices::get_proc_fd_file(42, 0).is_none());

        // Driver poller & deferred polls
        static DRV_POLLS: AtomicU32 = AtomicU32::new(0);
        fn fake_drv_poll() {
            DRV_POLLS.fetch_add(1, Ordering::SeqCst);
        }
        KernelServices::register_driver_poller(fake_drv_poll);
        KernelServices::request_driver_poll();
        KernelServices::request_net_poll();
        assert!(KernelServices::has_pending_deferred_polls());
        KernelServices::service_deferred_polls();
        assert!(!KernelServices::has_pending_deferred_polls());
        assert_eq!(DRV_POLLS.load(Ordering::SeqCst), 1);

        // Real epoch wall-clock seeding
        let _vdso_guard = VDSO_TEST_GUARD.lock();
        KernelServices::set_real_epoch_sec(1_760_000_000);
        assert_eq!(KernelServices::real_epoch_sec(), 1_760_000_000);
        assert!(KernelServices::read_vdso().real_sec >= 1_760_000_000);
    }
}
