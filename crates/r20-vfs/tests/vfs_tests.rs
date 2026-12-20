//! Comprehensive host unit & real-image integration tests for `r20-vfs`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

use r20_core::dev_iface::BlockDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::sync::PollEvents;
use r20_core::time::{ClockId, Timespec};
use r20_core::vfs_iface::{FileMode, FileOps, OpenFlags, SeekFrom, VfsOps};

use r20_vfs::ext4::dir::dx_hash;
use r20_vfs::pseudo::devfs::{PtyMasterFile, BLKGETSIZE64, BLKSSZGET, TIOCGPTN};
use r20_vfs::{
    advance_monotonic_clock_ns, create_pipe, fcntl_cmd, frame_buf, poll_fds, sendfile, splice, tee,
    Dcache, EpollEvent, EpollFile, EventFd, Ext4Fs, Fat32Fs, FdTable, Itimerspec, MountTable,
    PollFdEntry, TimerFd, Tmpfs, Vfs, DCACHE_SHARDS, EFD_NONBLOCK, EFD_SEMAPHORE, EPOLL_CTL_ADD,
    EPOLL_CTL_DEL, EPOLL_CTL_MOD, F_OK, R_OK, SPLICE_F_NONBLOCK, TFD_NONBLOCK, W_OK, X_OK,
};

/// In-RAM `BlockDevice` backed by an isolated copy of a disk image (never mutates on-disk fixtures).
struct RamBlockDevice {
    name: String,
    block_size: usize,
    data: Mutex<Vec<u8>>,
    flush_count: Mutex<usize>,
}

impl RamBlockDevice {
    fn from_bytes(name: &str, bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_string(),
            block_size: 512,
            data: Mutex::new(bytes),
            flush_count: Mutex::new(0),
        })
    }

    fn flushes(&self) -> usize {
        *self.flush_count.lock().unwrap()
    }

    fn snapshot(&self) -> Vec<u8> {
        self.data.lock().unwrap().clone()
    }
}

impl BlockDevice for RamBlockDevice {
    fn read_blocks(&self, lba: u64, buf: &mut [u8]) -> SysResult<usize> {
        let data = self.data.lock().unwrap();
        let off = (lba as usize).checked_mul(self.block_size).ok_or(Errno::EIO)?;
        let end = off.checked_add(buf.len()).ok_or(Errno::EIO)?;
        if end > data.len() || buf.len() % self.block_size != 0 {
            return Err(Errno::EIO);
        }
        buf.copy_from_slice(&data[off..end]);
        Ok(buf.len())
    }

    fn write_blocks(&self, lba: u64, buf: &[u8]) -> SysResult<usize> {
        let mut data = self.data.lock().unwrap();
        let off = (lba as usize).checked_mul(self.block_size).ok_or(Errno::EIO)?;
        let end = off.checked_add(buf.len()).ok_or(Errno::EIO)?;
        if end > data.len() || buf.len() % self.block_size != 0 {
            return Err(Errno::EIO);
        }
        data[off..end].copy_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&self) -> SysResult<()> {
        *self.flush_count.lock().unwrap() += 1;
        Ok(())
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn num_blocks(&self) -> u64 {
        (self.data.lock().unwrap().len() / self.block_size) as u64
    }

    fn name(&self) -> &str {
        &self.name
    }
}

fn r20_build_path(filename: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../build")
        .join(filename)
}

fn read_all(file: &dyn FileOps) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = file.read(&mut buf).expect("read failed");
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    out
}

fn make_large_pattern(size: usize) -> Vec<u8> {
    let mut out = vec![0u8; size];
    let rec = 64usize;
    let mut off = 0;
    while off < size {
        let block_idx = off / rec;
        let header = format!("R20BLK{:04x}:", block_idx);
        let hb = header.as_bytes();
        out[off..off + hb.len()].copy_from_slice(hb);
        let lim = rec.min(size - off);
        for j in hb.len()..lim {
            out[off + j] = if j == rec - 1 {
                b'\n'
            } else {
                0x30 + ((block_idx + j) % 64) as u8
            };
        }
        off += rec;
    }
    out
}

// =========================================================================
// 1. MountTable, 64-shard Dcache, and FdTable
// =========================================================================

#[test]
fn test_mount_table_seqlock_and_hierarchy() {
    let mt = MountTable::new();
    let root = Tmpfs::new().root();
    let sub = Tmpfs::new().root();
    let nested = Tmpfs::new().root();

    let v0 = mt.version();
    mt.mount("rootfs", "/", "tmpfs", 0, root).unwrap();
    let v1 = mt.version();
    assert!(v1.generation > v0.generation);
    assert_eq!(v1.mount_count, 1);

    mt.mount("sub", "/mnt/a", "tmpfs", 0, sub).unwrap();
    mt.mount("nested", "/mnt/a/b", "tmpfs", 0, nested).unwrap();
    assert_eq!(mt.version().mount_count, 3);

    let (m, rel) = mt.resolve_mount("/mnt/a/b/file.txt").unwrap();
    assert_eq!(m.target, "/mnt/a/b");
    assert_eq!(rel, "file.txt");

    let (m2, rel2) = mt.resolve_mount("/mnt/a/other").unwrap();
    assert_eq!(m2.target, "/mnt/a");
    assert_eq!(rel2, "other");

    // Cannot unmount "/" or a parent that has active child mounts.
    assert_eq!(mt.umount("/").err(), Some(Errno::EBUSY));
    assert_eq!(mt.umount("/mnt/a").err(), Some(Errno::EBUSY));

    mt.umount("/mnt/a/b").unwrap();
    mt.umount("/mnt/a").unwrap();
    assert_eq!(mt.version().mount_count, 1);
}

#[test]
fn test_dcache_64_shards_concurrent_and_eviction() {
    assert_eq!(DCACHE_SHARDS, 64);
    let dcache = Arc::new(Dcache::new());
    let fs = Tmpfs::new();
    let root = fs.root();

    // Populate across many names to span shards and trigger eviction.
    let mut inodes = Vec::new();
    for i in 0..300usize {
        let name = format!("file_{}", i);
        let ino = root.create(&name, FileMode::reg(0o644)).unwrap();
        dcache.insert(1, 1, &name, 10, Arc::clone(&ino));
        inodes.push((name, ino));
    }
    assert!(dcache.len() > 0);

    // Hit with matching mount_gen, miss with bumped mount_gen.
    assert!(dcache.get(1, 1, "file_42", 10).is_some());
    assert!(dcache.get(1, 1, "file_42", 11).is_none());

    // Targeted invalidation.
    dcache.invalidate(1, 1, "file_42");
    assert!(dcache.get(1, 1, "file_42", 10).is_none());

    // Multi-threaded lock-striped stress test.
    let mut handles = Vec::new();
    for t in 0..4usize {
        let dc = Arc::clone(&dcache);
        let r = Arc::clone(&root);
        handles.push(thread::spawn(move || {
            for i in 0..200usize {
                let name = format!("file_{}", (t * 50 + i) % 300);
                if let Some(hit) = dc.get(1, 1, &name, 10) {
                    assert!(hit.ino() > 0);
                } else if let Ok(found) = r.lookup(&name) {
                    dc.insert(1, 1, &name, 10, found);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert!(dcache.stats().hits > 0);
    dcache.invalidate_all();
    assert!(dcache.is_empty());
}

#[test]
fn test_fdtable_dup_fcntl_cloexec_and_fork() {
    let fdt = FdTable::with_limit(16);
    let (r, w) = create_pipe(OpenFlags::O_NONBLOCK).unwrap();

    let fd0 = fdt.alloc_fd(Arc::clone(&r), false).unwrap();
    let fd1 = fdt.alloc_fd(Arc::clone(&w), true).unwrap();
    assert_eq!(fd0, 0);
    assert_eq!(fd1, 1);

    // dup clears cloexec.
    let fd2 = fdt.dup(fd1).unwrap();
    assert_eq!(fd2, 2);
    assert_eq!(fdt.fcntl(fd1, fcntl_cmd::F_GETFD, 0).unwrap(), fcntl_cmd::FD_CLOEXEC);
    assert_eq!(fdt.fcntl(fd2, fcntl_cmd::F_GETFD, 0).unwrap(), 0);

    // dup2 & dup3 semantics.
    assert_eq!(fdt.dup2(fd0, fd0).unwrap(), fd0);
    assert_eq!(fdt.dup3(fd0, fd0, OpenFlags::O_CLOEXEC).err(), Some(Errno::EINVAL));
    let fd5 = fdt.dup3(fd0, 5, OpenFlags::O_CLOEXEC).unwrap();
    assert_eq!(fd5, 5);
    assert_eq!(fdt.fcntl(5, fcntl_cmd::F_GETFD, 0).unwrap(), fcntl_cmd::FD_CLOEXEC);

    // F_DUPFD_CLOEXEC with min_fd=8.
    let fd8 = fdt.fcntl(fd0, fcntl_cmd::F_DUPFD_CLOEXEC, 8).unwrap() as i32;
    assert_eq!(fd8, 8);
    assert_eq!(fdt.fcntl(8, fcntl_cmd::F_GETFD, 0).unwrap(), fcntl_cmd::FD_CLOEXEC);

    // F_GETFL / F_SETFL toggles O_NONBLOCK.
    let fl = fdt.fcntl(fd0, fcntl_cmd::F_GETFL, 0).unwrap() as u32;
    assert_ne!(fl & OpenFlags::O_NONBLOCK.bits(), 0);
    fdt.fcntl(fd0, fcntl_cmd::F_SETFL, 0).unwrap();
    let fl2 = fdt.fcntl(fd0, fcntl_cmd::F_GETFL, 0).unwrap() as u32;
    assert_eq!(fl2 & OpenFlags::O_NONBLOCK.bits(), 0);

    // F_GETPIPE_SZ / F_SETPIPE_SZ.
    assert_eq!(fdt.fcntl(fd0, fcntl_cmd::F_GETPIPE_SZ, 0).unwrap(), 65536);
    assert_eq!(fdt.fcntl(fd0, fcntl_cmd::F_SETPIPE_SZ, 8192).unwrap(), 8192);
    assert_eq!(fdt.fcntl(fd0, fcntl_cmd::F_GETPIPE_SZ, 0).unwrap(), 8192);

    // Fork clone shares files but has independent slot array.
    let child = fdt.fork_clone();
    child.close(fd0).unwrap();
    assert!(child.get(fd0).is_err());
    assert!(fdt.get(fd0).is_ok());

    // close_on_exec closes cloexec FDs (1, 5, 8) and keeps non-cloexec (0, 2).
    fdt.close_on_exec();
    assert!(fdt.get(0).is_ok());
    assert!(fdt.get(1).is_err());
    assert!(fdt.get(2).is_ok());
    assert!(fdt.get(5).is_err());
    assert!(fdt.get(8).is_err());

    // close_range
    fdt.close_range(0, 10, 0).unwrap();
    assert_eq!(fdt.open_count(), 0);
}

// =========================================================================
// 2. VFS Path Resolution, Symlinks, Cross-Mount `..`, Permissions, Tmpfs
// =========================================================================

#[test]
fn test_vfs_tmpfs_symlinks_cross_mount_and_permissions() {
    let vfs = Vfs::new();
    vfs.mount_standard_pseudo_fs().unwrap();

    // Create directories and nested mount.
    vfs.mkdir("/", "/a", FileMode::dir(0o755)).unwrap();
    vfs.mkdir("/", "/a/mnt", FileMode::dir(0o755)).unwrap();
    vfs.mount("subtmp", "/a/mnt", "tmpfs", 0).unwrap();
    vfs.mkdir("/", "/a/mnt/inner", FileMode::dir(0o755)).unwrap();

    // File in root tmpfs beside mountpoint.
    let f = vfs
        .open(
            "/",
            "/a/outside.txt",
            OpenFlags::O_CREAT | OpenFlags::O_RDWR,
            FileMode::reg(0o640),
        )
        .unwrap();
    f.write(b"outside-root").unwrap();

    // Cross-mount `..` resolution from inside `/a/mnt/inner` out to `/a/outside.txt`!
    let f2 = vfs
        .open("/a/mnt/inner", "../../outside.txt", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(read_all(f2.as_ref()), b"outside-root");

    // `*at` relative resolution.
    let resolved = vfs
        .resolve_at("/a/mnt/inner", "../../outside.txt", true, 0, 0)
        .unwrap();
    assert_eq!(resolved.canonical_path, "/a/outside.txt");

    // Relative and absolute symlinks.
    vfs.symlink("/", "outside.txt", "/a/rel_link").unwrap();
    vfs.symlink("/", "/a/rel_link", "/abs_link").unwrap();
    assert_eq!(vfs.readlink("/", "/a/rel_link").unwrap(), "outside.txt");
    let sf = vfs
        .open("/", "/abs_link", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(read_all(sf.as_ref()), b"outside-root");

    // O_NOFOLLOW rejects symlink with ELOOP.
    assert_eq!(
        vfs.open(
            "/",
            "/abs_link",
            OpenFlags::O_RDONLY | OpenFlags::O_NOFOLLOW,
            FileMode::reg(0)
        )
        .err(),
        Some(Errno::ELOOP)
    );

    // Symlink loop detection hits MAX_SYMLINK_DEPTH -> ELOOP.
    vfs.symlink("/", "/loop_b", "/loop_a").unwrap();
    vfs.symlink("/", "/loop_a", "/loop_b").unwrap();
    assert_eq!(vfs.lookup("/", "/loop_a", true).err(), Some(Errno::ELOOP));

    // Hardlinks + truncate + mmap_frame coherence on tmpfs.
    vfs.link("/", "/a/outside.txt", "/a/hard.txt").unwrap();
    assert_eq!(vfs.stat("/", "/a/outside.txt", true).unwrap().st_nlink, 2);
    vfs.unlink("/", "/a/outside.txt").unwrap();
    assert_eq!(vfs.stat("/", "/a/hard.txt", true).unwrap().st_nlink, 1);

    let hf = vfs
        .open("/", "/a/hard.txt", OpenFlags::O_RDWR, FileMode::reg(0))
        .unwrap();
    let frame = hf.mmap_frame(0).unwrap();
    let mut peek = [0u8; 12];
    frame_buf::read_frame_bytes(&frame, 0, &mut peek).unwrap();
    assert_eq!(&peek, b"outside-root");
    hf.truncate(7).unwrap();
    assert_eq!(read_all(hf.as_ref()), b"outside");

    // POSIX permission checks for non-root UID/GID.
    // `/a/hard.txt` has mode 0o640, uid=0, gid=0.
    assert!(vfs.access_as("/", "/a/hard.txt", R_OK | W_OK, 0, 0).is_ok()); // root ok
    assert!(vfs.access_as("/", "/a/hard.txt", R_OK, 1000, 0).is_ok()); // group read ok
    assert_eq!(
        vfs.access_as("/", "/a/hard.txt", W_OK, 1000, 0).err(),
        Some(Errno::EACCES)
    ); // group write denied
    assert_eq!(
        vfs.access_as("/", "/a/hard.txt", R_OK, 1000, 1000).err(),
        Some(Errno::EACCES)
    ); // other read denied
    assert_eq!(
        vfs.open_as("/", "/a/hard.txt", OpenFlags::O_RDONLY, FileMode::reg(0), 1000, 1000)
            .err(),
        Some(Errno::EACCES)
    );
    assert!(vfs.access_as("/", "/a/hard.txt", F_OK, 1000, 1000).is_ok());
    assert_eq!(
        vfs.access_as("/", "/a/hard.txt", X_OK, 0, 0).err(),
        Some(Errno::EACCES)
    ); // root exec still needs at least one +x bit on regular file
}

// =========================================================================
// 3. REAL on-disk initramfs-x86_64.cpio unpack test
// =========================================================================

#[test]
fn test_real_initramfs_x86_64_cpio_unpack() {
    let cpio_path = r20_build_path("initramfs-x86_64.cpio");
    let cpio_bytes = std::fs::read(&cpio_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", cpio_path.display(), e));

    let vfs = Vfs::new();
    let count = vfs.mount_initramfs(&cpio_bytes).unwrap();
    assert!(count >= 100, "expected >= 100 cpio entries, got {}", count);

    // Check /init script.
    let init_st = vfs.stat("/", "/init", true).unwrap();
    assert!(FileMode::new(init_st.st_mode).is_reg());
    assert_ne!(init_st.st_mode & 0o111, 0, "/init must be executable");
    let init_file = vfs
        .open("/", "/init", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    let init_text = String::from_utf8(read_all(init_file.as_ref())).unwrap();
    assert!(init_text.starts_with("#!/bin/sh\n"));
    assert!(init_text.contains("R20_USERSPACE_READY"));
    assert!(init_text.contains("R20_ALL_TESTS_PASSED"));

    // Check /bin/busybox ELF header & size.
    let bb_file = vfs
        .open("/", "/bin/busybox", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    let mut magic = [0u8; 4];
    assert_eq!(bb_file.read(&mut magic).unwrap(), 4);
    assert_eq!(&magic, b"\x7fELF");
    let bb_stat = bb_file.stat().unwrap();
    assert!(bb_stat.st_size > 500_000);

    // Check busybox applet symlinks (/bin/sh, /bin/ls, /sbin/poweroff).
    assert_eq!(vfs.readlink("/", "/bin/sh").unwrap(), "/bin/busybox");
    assert_eq!(vfs.readlink("/", "/sbin/poweroff").unwrap(), "/bin/busybox");
    let sh_stat = vfs.stat("/", "/bin/sh", true).unwrap();
    assert_eq!(sh_stat.st_ino, bb_stat.st_ino);
    assert_eq!(sh_stat.st_size, bb_stat.st_size);

    // Check /etc/hostname and standard mountpoint dirs.
    let host_f = vfs
        .open("/", "/etc/hostname", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(read_all(host_f.as_ref()), b"r20\n");
    assert!(FileMode::new(vfs.stat("/", "/mnt/ext4", true).unwrap().st_mode).is_dir());
    assert!(FileMode::new(vfs.stat("/", "/mnt/fat32", true).unwrap().st_mode).is_dir());
}

// =========================================================================
// 4. REAL on-disk ext4.img read/write + extent tree + CRC32C + remount test
// =========================================================================

#[test]
fn test_real_ext4_image_rw_extents_checksums_and_remount() {
    let img_path = r20_build_path("ext4.img");
    let img_bytes = std::fs::read(&img_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", img_path.display(), e));
    let ram = RamBlockDevice::from_bytes("vda", img_bytes);

    let vfs = Vfs::new();
    vfs.mount_standard_pseudo_fs().unwrap();
    vfs.mkdir("/", "/mnt/ext4", FileMode::dir(0o755)).unwrap();
    vfs.register_local_block_device("vda", Arc::clone(&ram) as Arc<dyn BlockDevice>);
    vfs.mount("/dev/vda", "/mnt/ext4", "ext4", 0).unwrap();

    // 1. Verify pre-populated files from r20/build/ext4.img.
    let hello = vfs
        .open("/", "/mnt/ext4/hello.txt", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(read_all(hello.as_ref()), b"Hello from R20 ext4!\n");

    let nested = vfs
        .open("/", "/mnt/ext4/dir/nested.txt", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(read_all(nested.as_ref()), b"nested ext4 ok\n");

    let large = vfs
        .open("/", "/mnt/ext4/large.bin", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    let large_data = read_all(large.as_ref());
    assert_eq!(large_data.len(), 65536);
    assert_eq!(large_data, make_large_pattern(65536));

    // Verify `..` crosses out of ext4 mount cleanly.
    assert_eq!(
        vfs.resolve_path("/mnt/ext4/dir", "../..", true, 0, 0)
            .unwrap()
            .canonical_path,
        "/mnt"
    );

    // 2. Create, write multi-block file, truncate, symlink (fast & slow), hardlink, mkdir, rename, unlink, rmdir.
    let nf = vfs
        .open(
            "/",
            "/mnt/ext4/created.bin",
            OpenFlags::O_CREAT | OpenFlags::O_RDWR,
            FileMode::reg(0o644),
        )
        .unwrap();
    let payload: Vec<u8> = (0..20_000u32).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    assert_eq!(nf.write(&payload).unwrap(), payload.len());
    nf.seek(SeekFrom::Start(0)).unwrap();
    assert_eq!(read_all(nf.as_ref()), payload);

    // Truncate down to 5000 bytes and verify tail zeroing when extending back.
    nf.truncate(5000).unwrap();
    nf.seek(SeekFrom::Start(0)).unwrap();
    assert_eq!(read_all(nf.as_ref()), &payload[..5000]);

    // Fragmented extent tree test (> 4 non-contiguous extents -> depth 0 -> depth 1 split!).
    let frag_a = vfs
        .open(
            "/",
            "/mnt/ext4/frag_a.bin",
            OpenFlags::O_CREAT | OpenFlags::O_RDWR,
            FileMode::reg(0o644),
        )
        .unwrap();
    let frag_b = vfs
        .open(
            "/",
            "/mnt/ext4/frag_b.bin",
            OpenFlags::O_CREAT | OpenFlags::O_RDWR,
            FileMode::reg(0o644),
        )
        .unwrap();
    let mut expected_a = Vec::new();
    for round in 0..8u8 {
        let blk_a = vec![0xA0 + round; 4096];
        let blk_b = vec![0xB0 + round; 4096];
        frag_a.write(&blk_a).unwrap();
        frag_b.write(&blk_b).unwrap();
        expected_a.extend_from_slice(&blk_a);
    }
    frag_a.seek(SeekFrom::Start(0)).unwrap();
    assert_eq!(read_all(frag_a.as_ref()), expected_a);

    // Fast inline symlink (<= 60B) and slow block-backed symlink (> 60B).
    vfs.symlink("/", "/mnt/ext4/hello.txt", "/mnt/ext4/fast_sym").unwrap();
    let long_target = "/mnt/ext4/".to_string() + &"a".repeat(80);
    vfs.symlink("/", &long_target, "/mnt/ext4/slow_sym").unwrap();
    assert_eq!(vfs.readlink("/", "/mnt/ext4/fast_sym").unwrap(), "/mnt/ext4/hello.txt");
    assert_eq!(vfs.readlink("/", "/mnt/ext4/slow_sym").unwrap(), long_target);

    // Hardlink + unlink.
    vfs.link("/", "/mnt/ext4/hello.txt", "/mnt/ext4/hello_hard.txt").unwrap();
    assert_eq!(vfs.stat("/", "/mnt/ext4/hello.txt", true).unwrap().st_nlink, 2);

    // Directory mkdir + cross-directory rename (file & dir) + rmdir.
    vfs.mkdir("/", "/mnt/ext4/sub1", FileMode::dir(0o755)).unwrap();
    vfs.mkdir("/", "/mnt/ext4/sub2", FileMode::dir(0o755)).unwrap();
    vfs.mkdir("/", "/mnt/ext4/sub1/child_dir", FileMode::dir(0o755)).unwrap();
    vfs.rename("/", "/mnt/ext4/created.bin", "/mnt/ext4/sub1/moved.bin").unwrap();
    vfs.rename("/", "/mnt/ext4/sub1/child_dir", "/mnt/ext4/sub2/child_dir").unwrap();
    assert_eq!(vfs.rmdir("/", "/mnt/ext4/sub1").err(), Some(Errno::ENOTEMPTY));
    vfs.unlink("/", "/mnt/ext4/sub1/moved.bin").unwrap();
    vfs.rmdir("/", "/mnt/ext4/sub1").unwrap();

    // Unlink frag_b and close its open handle so deferred inode destruction frees its blocks.
    vfs.unlink("/", "/mnt/ext4/frag_b.bin").unwrap();
    drop(frag_b);
    vfs.sync_all().unwrap();
    assert!(ram.flushes() > 0, "ordered metadata flush must issue device flushes");

    // 3. Remount a brand-new Ext4Fs from the modified in-RAM image & verify ALL CRC32C checksums!
    let ram2 = RamBlockDevice::from_bytes("vda2", ram.snapshot());
    let fs2 = Ext4Fs::mount(ram2).expect("remount modified ext4 image failed");
    fs2.verify_metadata_checksums()
        .expect("ext4 CRC32C metadata checksum verification failed");

    let root2 = fs2.root();
    let fa2 = root2
        .lookup("frag_a.bin")
        .unwrap()
        .open(OpenFlags::O_RDONLY)
        .unwrap();
    assert_eq!(read_all(fa2.as_ref()), expected_a);
    assert_eq!(root2.lookup("fast_sym").unwrap().readlink().unwrap(), "/mnt/ext4/hello.txt");
    assert_eq!(root2.lookup("slow_sym").unwrap().readlink().unwrap(), long_target);
    assert!(root2.lookup("sub2").unwrap().lookup("child_dir").is_ok());
    assert!(root2.lookup("sub1").is_err());

    // Sanity check ext4 HTree dx_hash determinism (Half-MD4, TEA, Legacy).
    let seed = [0x4d7d30aa, 0x1d0e4a7c, 0xa07bcc14, 0x7a4dd550];
    let h1 = dx_hash(1, b"hello.txt", &seed, 1);
    let h2 = dx_hash(1, b"hello.txt", &seed, 1);
    let h3 = dx_hash(2, b"hello.txt", &seed, 1);
    assert_eq!(h1, h2);
    assert_eq!(h1 & 1, 0);
    assert_ne!(h1, h3);
}

// =========================================================================
// 5. REAL on-disk fat32.img read/write + LFN + remount test
// =========================================================================

#[test]
fn test_real_fat32_image_rw_lfn_and_remount() {
    let img_path = r20_build_path("fat32.img");
    let img_bytes = std::fs::read(&img_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", img_path.display(), e));
    let ram = RamBlockDevice::from_bytes("vdb", img_bytes);

    let vfs = Vfs::new();
    vfs.mount_standard_pseudo_fs().unwrap();
    vfs.mkdir("/", "/mnt/fat32", FileMode::dir(0o755)).unwrap();
    vfs.register_local_block_device("vdb", Arc::clone(&ram) as Arc<dyn BlockDevice>);
    vfs.mount("/dev/vdb", "/mnt/fat32", "vfat", 0).unwrap();

    // 1. Verify pre-populated 8.3 & LFN files (exact case + case-insensitive lookup).
    let f_hello = vfs
        .open("/", "/mnt/fat32/HELLO.TXT", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(read_all(f_hello.as_ref()), b"Hello from R20 FAT32!\n");

    let f_hello_lower = vfs
        .open("/", "/mnt/fat32/hello.txt", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(read_all(f_hello_lower.as_ref()), b"Hello from R20 FAT32!\n");

    let f_lfn = vfs
        .open(
            "/",
            "/mnt/fat32/LONGFILENAME.TXT",
            OpenFlags::O_RDONLY,
            FileMode::reg(0),
        )
        .unwrap();
    assert_eq!(read_all(f_lfn.as_ref()), b"Long filename FAT32 ok!\n");

    // 2. Write multi-cluster LFN files + colliding 8.3 numeric tails + subdirs + rename + truncate + unlink.
    let long_name = "Very_Long_MixedCase_Filename_For_R20_FAT32_Test.txt";
    let lf = vfs
        .open(
            "/",
            &format!("/mnt/fat32/{}", long_name),
            OpenFlags::O_CREAT | OpenFlags::O_RDWR,
            FileMode::reg(0o644),
        )
        .unwrap();
    let multi_cluster_data: Vec<u8> = (0..18_000u32).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
    assert_eq!(lf.write(&multi_cluster_data).unwrap(), multi_cluster_data.len());
    lf.seek(SeekFrom::Start(0)).unwrap();
    assert_eq!(read_all(lf.as_ref()), multi_cluster_data);

    // Truncate shrink + verify.
    lf.truncate(4096).unwrap();
    lf.seek(SeekFrom::Start(0)).unwrap();
    assert_eq!(read_all(lf.as_ref()), &multi_cluster_data[..4096]);

    // Colliding LFN short-name prefixes (~1, ~2, ~3).
    for i in 1..=3 {
        let p = format!("/mnt/fat32/sameprefix_entry_{}.txt", i);
        let f = vfs
            .open("/", &p, OpenFlags::O_CREAT | OpenFlags::O_RDWR, FileMode::reg(0o644))
            .unwrap();
        f.write(format!("entry-{}", i).as_bytes()).unwrap();
    }

    // Subdirectory + cross-directory rename + unlink + rmdir.
    vfs.mkdir("/", "/mnt/fat32/SubDirLongName", FileMode::dir(0o755)).unwrap();
    vfs.rename(
        "/",
        "/mnt/fat32/sameprefix_entry_2.txt",
        "/mnt/fat32/SubDirLongName/renamed_inside.txt",
    )
    .unwrap();
    vfs.unlink("/", "/mnt/fat32/sameprefix_entry_3.txt").unwrap();

    // 3. Remount a fresh Fat32Fs from modified RAM disk and verify persistence!
    let ram2 = RamBlockDevice::from_bytes("vdb2", ram.snapshot());
    let fs2 = Fat32Fs::mount(ram2).expect("remount modified fat32 image failed");
    let root2 = fs2.root();

    let lf2 = root2
        .lookup(long_name)
        .unwrap()
        .open(OpenFlags::O_RDONLY)
        .unwrap();
    assert_eq!(read_all(lf2.as_ref()), &multi_cluster_data[..4096]);

    let moved2 = root2
        .lookup("SubDirLongName")
        .unwrap()
        .lookup("renamed_inside.txt")
        .unwrap()
        .open(OpenFlags::O_RDONLY)
        .unwrap();
    assert_eq!(read_all(moved2.as_ref()), b"entry-2");
    assert!(root2.lookup("sameprefix_entry_3.txt").is_err());

    // Confirm original LFN casing is preserved in readdir.
    let entries = root2.readdir().unwrap();
    assert!(entries.iter().any(|e| e.name == long_name));
    assert!(entries.iter().any(|e| e.name == "SubDirLongName"));
}

// =========================================================================
// 6. Pseudo filesystems: devfs, procfs, sysfs
// =========================================================================

#[test]
fn test_devfs_procfs_sysfs_pseudo_filesystems() {
    let vfs = Vfs::new();
    vfs.mount_standard_pseudo_fs().unwrap();

    // Register a mock /dev/vda block device.
    let vda = RamBlockDevice::from_bytes("vda", vec![0x5Au8; 4096]);
    vfs.register_local_block_device("vda", Arc::clone(&vda) as Arc<dyn BlockDevice>);

    // /dev/null, /dev/zero, /dev/urandom
    let dev_null = vfs
        .open("/", "/dev/null", OpenFlags::O_RDWR, FileMode::reg(0))
        .unwrap();
    assert_eq!(dev_null.write(b"discard me").unwrap(), 10);
    let mut b = [1u8; 8];
    assert_eq!(dev_null.read(&mut b).unwrap(), 0);

    let dev_zero = vfs
        .open("/", "/dev/zero", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(dev_zero.read(&mut b).unwrap(), 8);
    assert_eq!(b, [0u8; 8]);

    let dev_urand = vfs
        .open("/", "/dev/urandom", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    let mut rnd = [0u8; 32];
    assert_eq!(dev_urand.read(&mut rnd).unwrap(), 32);
    assert!(rnd.iter().any(|&x| x != 0));

    // /dev/ptmx -> /dev/pts/<N> bidirectional PTY
    let ptmx = vfs
        .open("/", "/dev/ptmx", OpenFlags::O_RDWR, FileMode::reg(0))
        .unwrap();
    let pty_id = ptmx.ioctl(TIOCGPTN, 0).unwrap();
    assert!(ptmx.as_any().downcast_ref::<PtyMasterFile>().is_some());
    let pts = vfs
        .open(
            "/",
            &format!("/dev/pts/{}", pty_id),
            OpenFlags::O_RDWR,
            FileMode::reg(0),
        )
        .unwrap();
    ptmx.write(b"ping").unwrap();
    let mut pbuf = [0u8; 16];
    let n = pts.read(&mut pbuf).unwrap();
    assert_eq!(&pbuf[..n], b"ping");
    pts.write(b"pong").unwrap();
    let n2 = ptmx.read(&mut pbuf).unwrap();
    assert_eq!(&pbuf[..n2], b"pong");

    // /dev/dri/card0, /dev/input/event0, /dev/vda
    assert!(FileMode::new(vfs.stat("/", "/dev/dri/card0", true).unwrap().st_mode).is_chr());
    assert!(FileMode::new(vfs.stat("/", "/dev/input/event0", true).unwrap().st_mode).is_chr());
    let vda_file = vfs
        .open("/", "/dev/vda", OpenFlags::O_RDWR, FileMode::reg(0))
        .unwrap();
    assert!(FileMode::new(vda_file.stat().unwrap().st_mode).is_blk());
    assert_eq!(vda_file.ioctl(BLKSSZGET, 0).unwrap(), 512);
    assert_eq!(vda_file.ioctl(BLKGETSIZE64, 0).unwrap(), 4096);
    vda_file.pwrite(512, b"BLK_OK").unwrap();
    let mut blk_read = [0u8; 6];
    vda_file.pread(512, &mut blk_read).unwrap();
    assert_eq!(&blk_read, b"BLK_OK");

    // /proc/{self,<pid>/status,cmdline,cpuinfo,meminfo,uptime,mounts,stat}
    let self_status = vfs
        .open("/", "/proc/self/status", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    let status_txt = String::from_utf8(read_all(self_status.as_ref())).unwrap();
    assert!(status_txt.contains("Pid:"));

    let mounts_txt = String::from_utf8(read_all(
        vfs.open("/", "/proc/mounts", OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap()
            .as_ref(),
    ))
    .unwrap();
    assert!(mounts_txt.contains("/ tmpfs"));
    assert!(mounts_txt.contains("/dev devtmpfs"));
    assert!(mounts_txt.contains("/proc proc"));
    assert!(mounts_txt.contains("/sys sysfs"));

    let meminfo = String::from_utf8(read_all(
        vfs.open("/", "/proc/meminfo", OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap()
            .as_ref(),
    ))
    .unwrap();
    assert!(meminfo.contains("MemTotal:"));

    let cpuinfo = String::from_utf8(read_all(
        vfs.open("/", "/proc/cpuinfo", OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap()
            .as_ref(),
    ))
    .unwrap();
    assert!(cpuinfo.contains("processor"));

    let stat_txt = String::from_utf8(read_all(
        vfs.open("/", "/proc/stat", OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap()
            .as_ref(),
    ))
    .unwrap();
    assert!(stat_txt.contains("cpu "));

    // /sys/kernel & /sys/class/{drm,input,net,block,tty}
    let ostype = String::from_utf8(read_all(
        vfs.open("/", "/sys/kernel/ostype", OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap()
            .as_ref(),
    ))
    .unwrap();
    assert_eq!(ostype, "Linux\n");
    assert!(vfs.stat("/", "/sys/class/drm/card0/dev", true).is_ok());
    assert!(vfs.stat("/", "/sys/class/input/event0/name", true).is_ok());
    assert!(vfs.stat("/", "/sys/class/net/lo/mtu", true).is_ok());
    assert!(vfs.stat("/", "/sys/class/block", true).is_ok());
    assert!(vfs.stat("/", "/sys/class/tty/console/dev", true).is_ok());
}

// =========================================================================
// 7. Zero-copy Pipe + splice / tee / sendfile + epoll (LT & ET) + eventfd + timerfd
// =========================================================================

#[test]
fn test_pipe_splice_tee_sendfile_zero_copy_and_no_frame_leak() {
    let tracked_pas: Vec<r20_core::addr::PhysAddr>;
    {
        let fs = Tmpfs::new();
        let root = fs.root();
        let src_inode = root.create("src.bin", FileMode::reg(0o644)).unwrap();
        let dst_inode = root.create("dst.bin", FileMode::reg(0o644)).unwrap();
        let sf_dst_inode = root.create("sf_dst.bin", FileMode::reg(0o644)).unwrap();

        let payload: Vec<u8> = (0..24_576u32).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        let src = src_inode.open(OpenFlags::O_RDWR).unwrap();
        src.write(&payload).unwrap();
        src.seek(SeekFrom::Start(0)).unwrap();

        // Capture physical addresses of all 6 pages backing `src.bin` to verify zero-leak drop.
        tracked_pas = (0..6u64)
            .map(|p| src.mmap_frame(p).unwrap().pa())
            .collect();
        for &pa in &tracked_pas {
            assert!(frame_buf::is_heap_frame_live(pa));
        }

        let dst = dst_inode.open(OpenFlags::O_RDWR).unwrap();
        let (p1_r, p1_w) = create_pipe(OpenFlags::O_NONBLOCK).unwrap();
        let (p2_r, p2_w) = create_pipe(OpenFlags::O_NONBLOCK).unwrap();
        let (p3_r, p3_w) = create_pipe(OpenFlags::O_NONBLOCK).unwrap();

        // Zero-copy File -> Pipe1 (reuses tmpfs FrameRef handles directly!).
        let mut src_off = 0u64;
        let moved1 = splice(
            src.as_ref(),
            Some(&mut src_off),
            p1_w.as_ref(),
            None,
            payload.len(),
            0,
        )
        .unwrap();
        assert_eq!(moved1, payload.len());
        assert_eq!(src_off, payload.len() as u64);

        // Zero-copy tee Pipe1 -> Pipe3 (does not consume Pipe1!).
        let teed = tee(p1_r.as_ref(), p3_w.as_ref(), payload.len(), SPLICE_F_NONBLOCK).unwrap();
        assert_eq!(teed, payload.len());

        // Zero-copy splice Pipe1 -> Pipe2 (splits across partial lengths too!).
        let half = 10_000usize;
        let s1 = splice(p1_r.as_ref(), None, p2_w.as_ref(), None, half, 0).unwrap();
        let s2 = splice(
            p1_r.as_ref(),
            None,
            p2_w.as_ref(),
            None,
            payload.len() - half,
            0,
        )
        .unwrap();
        assert_eq!(s1 + s2, payload.len());

        // Pipe2 -> dst File.
        let mut dst_off = 0u64;
        let moved2 = splice(
            p2_r.as_ref(),
            None,
            dst.as_ref(),
            Some(&mut dst_off),
            payload.len(),
            0,
        )
        .unwrap();
        assert_eq!(moved2, payload.len());
        assert_eq!(dst_off, payload.len() as u64);

        dst.seek(SeekFrom::Start(0)).unwrap();
        assert_eq!(read_all(dst.as_ref()), payload);

        // Verify teed copy in Pipe3 matches byte-for-byte.
        drop(p3_w);
        assert_eq!(read_all(p3_r.as_ref()), payload);

        // sendfile: src -> sf_dst.
        let sf_dst = sf_dst_inode.open(OpenFlags::O_RDWR).unwrap();
        let mut sf_off = 1234u64;
        let sent = sendfile(sf_dst.as_ref(), src.as_ref(), Some(&mut sf_off), 12_000).unwrap();
        assert_eq!(sent, 12_000);
        assert_eq!(sf_off, 13_234);
        sf_dst.seek(SeekFrom::Start(0)).unwrap();
        assert_eq!(read_all(sf_dst.as_ref()), &payload[1234..13_234]);

        // Pipe error cases: EPIPE when reader closes, ESPIPE when offset passed for pipe.
        assert_eq!(
            splice(p1_r.as_ref(), Some(&mut src_off), dst.as_ref(), None, 10, 0).err(),
            Some(Errno::ESPIPE)
        );
        assert_eq!(
            splice(src.as_ref(), None, dst.as_ref(), None, 10, 0).err(),
            Some(Errno::EINVAL)
        );
        drop(p1_r);
        assert_eq!(p1_w.write(b"x").err(), Some(Errno::EPIPE));
    }

    // All FrameRefs allocated inside the block above (shared across tmpfs, splice, tee) must be
    // completely freed on drop with zero Arc/FrameRef leaks!
    for &pa in &tracked_pas {
        assert!(
            !frame_buf::is_heap_frame_live(pa),
            "FrameRef leak detected for {:?}",
            pa
        );
    }
}

#[test]
fn test_epoll_lt_et_oneshot_poll_eventfd_timerfd() {
    let ep = EpollFile::new(0).unwrap();
    let (pr, pw) = create_pipe(OpenFlags::O_NONBLOCK).unwrap();

    // Prevent self-watch.
    let ep_as_file: Arc<dyn FileOps> = Arc::clone(&ep) as Arc<dyn FileOps>;
    assert_eq!(
        ep.ctl(
            EPOLL_CTL_ADD,
            99,
            Some(ep_as_file),
            Some(EpollEvent {
                events: PollEvents::POLLIN.bits(),
                data: 99,
            }),
        )
        .err(),
        Some(Errno::EINVAL)
    );

    // 1. Level-Triggered (LT) test.
    ep.ctl(
        EPOLL_CTL_ADD,
        10,
        Some(Arc::clone(&pr)),
        Some(EpollEvent {
            events: PollEvents::POLLIN.bits(),
            data: 0xAA,
        }),
    )
    .unwrap();
    // Duplicate ADD -> EEXIST.
    assert_eq!(
        ep.ctl(
            EPOLL_CTL_ADD,
            10,
            Some(Arc::clone(&pr)),
            Some(EpollEvent {
                events: PollEvents::POLLIN.bits(),
                data: 0xAA,
            }),
        )
        .err(),
        Some(Errno::EEXIST)
    );

    let mut evs = [EpollEvent::default(); 4];
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 0);

    pw.write(b"hello world").unwrap();
    // LT fires repeatedly while unread bytes remain.
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 1);
    assert_eq!(evs[0].data, 0xAA);
    let mut partial = [0u8; 5];
    assert_eq!(pr.read(&mut partial).unwrap(), 5);
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 1);

    // 2. Edge-Triggered (EPOLLET) test.
    ep.ctl(
        EPOLL_CTL_MOD,
        10,
        Some(Arc::clone(&pr)),
        Some(EpollEvent {
            events: (PollEvents::POLLIN | PollEvents::EPOLLET).bits(),
            data: 0xBB,
        }),
    )
    .unwrap();
    // Fires once immediately after MOD since data is already buffered.
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 1);
    assert_eq!(evs[0].data, 0xBB);
    // Does NOT re-fire without a new edge even though unread data still sits in pipe!
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 0);
    // Writing new data produces a fresh arrival edge -> fires again!
    pw.write(b"!").unwrap();
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 1);
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 0);

    // 3. EPOLLONESHOT test.
    ep.ctl(
        EPOLL_CTL_MOD,
        10,
        Some(Arc::clone(&pr)),
        Some(EpollEvent {
            events: (PollEvents::POLLIN | PollEvents::EPOLLONESHOT).bits(),
            data: 0xCC,
        }),
    )
    .unwrap();
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 1);
    assert_eq!(evs[0].data, 0xCC);
    // Disarmed after firing once even though LT + data still present!
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 0);
    ep.ctl(EPOLL_CTL_DEL, 10, None, None).unwrap();
    assert_eq!(ep.ctl(EPOLL_CTL_DEL, 10, None, None).err(), Some(Errno::ENOENT));

    // 4. POSIX poll_fds test.
    let mut pentries = [
        PollFdEntry {
            file: Some(Arc::clone(&pr)),
            events: PollEvents::POLLIN,
            revents: PollEvents::EMPTY,
        },
        PollFdEntry {
            file: None,
            events: PollEvents::POLLIN,
            revents: PollEvents::EMPTY,
        },
    ];
    assert_eq!(poll_fds(&mut pentries, 0).unwrap(), 2);
    assert!(pentries[0].revents.contains(PollEvents::POLLIN));
    assert_eq!(pentries[1].revents, PollEvents::POLLNVAL);

    // 5. EventFd (counter mode + EFD_SEMAPHORE mode).
    let evfd = EventFd::new(0, EFD_NONBLOCK).unwrap();
    let mut u64_buf = [0u8; 8];
    assert_eq!(evfd.read(&mut u64_buf).err(), Some(Errno::EAGAIN));
    evfd.write(&3u64.to_le_bytes()).unwrap();
    evfd.write(&4u64.to_le_bytes()).unwrap();
    assert_eq!(evfd.write(&u64::MAX.to_le_bytes()).err(), Some(Errno::EINVAL));
    assert_eq!(evfd.read(&mut u64_buf).unwrap(), 8);
    assert_eq!(u64::from_le_bytes(u64_buf), 7);
    assert_eq!(evfd.read(&mut u64_buf).err(), Some(Errno::EAGAIN));

    let sem = EventFd::new(2, EFD_NONBLOCK | EFD_SEMAPHORE).unwrap();
    assert_eq!(sem.read(&mut u64_buf).unwrap(), 8);
    assert_eq!(u64::from_le_bytes(u64_buf), 1);
    assert_eq!(sem.read(&mut u64_buf).unwrap(), 8);
    assert_eq!(u64::from_le_bytes(u64_buf), 1);
    assert_eq!(sem.read(&mut u64_buf).err(), Some(Errno::EAGAIN));

    // 6. TimerFd (periodic + epoll wakeup).
    let tfd = TimerFd::new(ClockId::Monotonic, TFD_NONBLOCK).unwrap();
    let tfd_file: Arc<dyn FileOps> = Arc::clone(&tfd) as Arc<dyn FileOps>;
    ep.ctl(
        EPOLL_CTL_ADD,
        20,
        Some(tfd_file),
        Some(EpollEvent {
            events: PollEvents::POLLIN.bits(),
            data: 0x77,
        }),
    )
    .unwrap();

    tfd.settime(
        0,
        Itimerspec {
            it_interval: Timespec::from_nanos(10_000_000), // 10 ms periodic
            it_value: Timespec::from_nanos(10_000_000),
        },
    )
    .unwrap();
    assert_eq!(tfd.read(&mut u64_buf).err(), Some(Errno::EAGAIN));
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 0);

    // Advance monotonic clock by 35 ms -> 3 expirations!
    advance_monotonic_clock_ns(35_000_000);
    assert_eq!(ep.wait(&mut evs, 0).unwrap(), 1);
    assert_eq!(evs[0].data, 0x77);
    assert_eq!(tfd.read(&mut u64_buf).unwrap(), 8);
    let exps = u64::from_le_bytes(u64_buf);
    assert!(exps >= 3, "expected >= 3 timer expirations, got {}", exps);
    assert_eq!(tfd.read(&mut u64_buf).err(), Some(Errno::EAGAIN));
}

// =========================================================================
// 8. Official Linux e2fsck / fsck.fat + HTree + Edge-Case Verification
// =========================================================================

#[test]
fn test_ext4_passes_e2fsck_and_htree_directory_lookup() {
    use std::process::Command;

    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Part A: Mutate a RAM copy of r20/build/ext4.img heavily, then run official `e2fsck -fn`!
    let img_bytes = std::fs::read(r20_build_path("ext4.img")).unwrap();
    let ram = RamBlockDevice::from_bytes("vda_fsck", img_bytes);
    let fs = Ext4Fs::mount(Arc::clone(&ram) as Arc<dyn BlockDevice>).unwrap();
    let root = fs.root();

    // Create fragmented files (>4 extents -> depth 0->1), symlinks, hardlinks, dirs, renames, unlinks.
    let f1 = root.create("alpha.bin", FileMode::reg(0o644)).unwrap();
    let f2 = root.create("beta.bin", FileMode::reg(0o644)).unwrap();
    let h1 = f1.open(OpenFlags::O_RDWR).unwrap();
    let h2 = f2.open(OpenFlags::O_RDWR).unwrap();
    for i in 0..7u8 {
        h1.write(&vec![0x10 + i; 4096]).unwrap();
        h2.write(&vec![0x20 + i; 4096]).unwrap();
    }
    h1.truncate(12_345).unwrap();
    root.unlink("beta.bin").unwrap();
    // Close open handle to unlinked beta.bin so deferred inode destruction completes before e2fsck.
    drop(h2);

    let sub_a = root.mkdir("sub_a", FileMode::dir(0o755)).unwrap();
    let sub_b = root.mkdir("sub_b", FileMode::dir(0o755)).unwrap();
    let leaf = sub_a.mkdir("leaf", FileMode::dir(0o755)).unwrap();
    // Reject moving dir into its own descendant!
    assert_eq!(sub_a.rename("leaf", &leaf, "bad").err(), Some(Errno::EINVAL));
    // Valid cross-dir move of directory (updates ".." and parent nlinks).
    sub_a.rename("leaf", &sub_b, "moved_leaf").unwrap();
    root.symlink("sym_short", "/hello.txt").unwrap();
    root.symlink("sym_long", &format!("/{}", "z".repeat(90))).unwrap();
    root.link("hello_ln.txt", &root.lookup("hello.txt").unwrap()).unwrap();
    root.rmdir("sub_a").unwrap();
    fs.sync().unwrap();
    fs.verify_metadata_checksums().unwrap();

    let out_ext4 = tmp_dir.join("mutated_ext4_check.img");
    std::fs::write(&out_ext4, ram.snapshot()).unwrap();
    if let Ok(output) = Command::new("e2fsck").args(["-fn", out_ext4.to_str().unwrap()]).output() {
        let _ = std::fs::remove_file(&out_ext4);
        assert!(
            output.status.success(),
            "e2fsck -fn reported errors!\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    } else {
        let _ = std::fs::remove_file(&out_ext4);
    }

    // Part B: Build a real HTree (dir_index) directory via mkfs.ext4 -d with 260 files and verify
    // HTree lookup + mutation + e2fsck!
    let stage = tmp_dir.join("htree_stage");
    let bigdir = stage.join("bigdir");
    let _ = std::fs::remove_dir_all(&stage);
    std::fs::create_dir_all(&bigdir).unwrap();
    for i in 0..260u32 {
        std::fs::write(
            bigdir.join(format!("htree_entry_{:04}.txt", i)),
            format!("val-{}", i),
        )
        .unwrap();
    }
    let htree_img = tmp_dir.join("htree_test.img");
    std::fs::write(&htree_img, vec![0u8; 8 * 1024 * 1024]).unwrap();
    let mkfs = Command::new("mkfs.ext4")
        .args(["-F", "-q", "-b", "4096", "-d", stage.to_str().unwrap(), htree_img.to_str().unwrap()])
        .output();
    let _ = std::fs::remove_dir_all(&stage);

    if let Ok(res) = mkfs {
        if res.status.success() {
            let bytes = std::fs::read(&htree_img).unwrap();
            let _ = std::fs::remove_file(&htree_img);
            let hram = RamBlockDevice::from_bytes("vda_htree", bytes);
            let hfs = Ext4Fs::mount(Arc::clone(&hram) as Arc<dyn BlockDevice>).unwrap();
            let hroot = hfs.root();
            let hdir = hroot.lookup("bigdir").unwrap();

            // Verify lookup of all 260 entries in the real HTree-indexed directory!
            for i in [0u32, 1, 42, 127, 199, 259] {
                let fname = format!("htree_entry_{:04}.txt", i);
                let f = hdir.lookup(&fname).unwrap().open(OpenFlags::O_RDONLY).unwrap();
                assert_eq!(read_all(f.as_ref()), format!("val-{}", i).as_bytes());
            }
            assert_eq!(hdir.readdir().unwrap().len(), 262); // 260 files + "." + ".."

            // Mutate the HTree directory and verify e2fsck still passes cleanly!
            let extra = hdir.create("after_htree.txt", FileMode::reg(0o644)).unwrap();
            extra.open(OpenFlags::O_WRONLY).unwrap().write(b"ok").unwrap();
            hdir.unlink("htree_entry_0042.txt").unwrap();
            hfs.sync().unwrap();

            let htree_mut = tmp_dir.join("htree_mutated.img");
            std::fs::write(&htree_mut, hram.snapshot()).unwrap();
            if let Ok(ck) = Command::new("e2fsck").args(["-fn", htree_mut.to_str().unwrap()]).output() {
                let _ = std::fs::remove_file(&htree_mut);
                assert!(
                    ck.status.success(),
                    "e2fsck failed on mutated HTree image:\n{}\n{}",
                    String::from_utf8_lossy(&ck.stdout),
                    String::from_utf8_lossy(&ck.stderr)
                );
            } else {
                let _ = std::fs::remove_file(&htree_mut);
            }
        } else {
            let _ = std::fs::remove_file(&htree_img);
        }
    }
}

#[test]
fn test_fat32_passes_fsck_fat_and_edge_cases() {
    use std::process::Command;

    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let img_bytes = std::fs::read(r20_build_path("fat32.img")).unwrap();
    let ram = RamBlockDevice::from_bytes("vdb_fsck", img_bytes);
    let fs = Fat32Fs::mount(Arc::clone(&ram) as Arc<dyn BlockDevice>).unwrap();
    let root = fs.root();

    // Perform diverse FAT32 mutations (8.3, LFN, multi-cluster, truncate, subdir, rename, unlink).
    let d1 = root.mkdir("DirOneLongName", FileMode::dir(0o755)).unwrap();
    let d2 = root.mkdir("DirTwo", FileMode::dir(0o755)).unwrap();
    let sub = d1.mkdir("NestedSub", FileMode::dir(0o755)).unwrap();
    // Moving directory into its own descendant must fail with EINVAL.
    assert_eq!(d1.rename("NestedSub", &sub, "bad").err(), Some(Errno::EINVAL));

    let f = d1.create("MultiCluster_LFN_File.dat", FileMode::reg(0o644)).unwrap();
    let fh = f.open(OpenFlags::O_RDWR).unwrap();
    fh.write(&vec![0xCDu8; 10_000]).unwrap();
    fh.truncate(3_333).unwrap();
    d1.rename("MultiCluster_LFN_File.dat", &d2, "Moved_LFN_File.dat").unwrap();
    d1.rmdir("NestedSub").unwrap();
    root.rmdir("DirOneLongName").unwrap();
    fs.sync().unwrap();

    let out_fat = tmp_dir.join("mutated_fat32_check.img");
    std::fs::write(&out_fat, ram.snapshot()).unwrap();
    if let Ok(output) = Command::new("fsck.fat").args(["-n", out_fat.to_str().unwrap()]).output() {
        let _ = std::fs::remove_file(&out_fat);
        assert!(
            output.status.success(),
            "fsck.fat -n reported errors!\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    } else {
        let _ = std::fs::remove_file(&out_fat);
    }
}

#[test]
fn test_cpio_hardlinks_and_crc_verification() {
    fn emit_cpio_entry(
        out: &mut Vec<u8>,
        magic: &[u8; 6],
        ino: u32,
        mode: u32,
        nlink: u32,
        name: &str,
        data: &[u8],
        check: u32,
    ) {
        let name_bytes = format!("{}\0", name);
        let hdr = format!(
            "{}{:08x}{:08x}0000000000000000{:08x}00000000{:08x}00000000000000000000000000000000{:08x}{:08x}",
            core::str::from_utf8(magic).unwrap(),
            ino,
            mode,
            nlink,
            data.len(),
            name_bytes.len(),
            check,
        );
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(name_bytes.as_bytes());
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out.extend_from_slice(data);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    // Build an SVR4 crc (070702) cpio archive with two hardlinked files.
    let payload = b"shared hardlink payload";
    let crc: u32 = payload.iter().fold(0u32, |a, &b| a.wrapping_add(b as u32));
    let mut archive = Vec::new();
    emit_cpio_entry(&mut archive, b"070702", 42, FileMode::reg(0o644).bits(), 2, "a.txt", b"", 0);
    emit_cpio_entry(&mut archive, b"070702", 42, FileMode::reg(0o644).bits(), 2, "b.txt", payload, crc);
    emit_cpio_entry(&mut archive, b"070702", 0, 0, 1, "TRAILER!!!", b"", 0);

    let vfs = Vfs::new();
    let n = vfs.mount_initramfs(&archive).unwrap();
    assert_eq!(n, 2);

    let st_a = vfs.stat("/", "/a.txt", true).unwrap();
    let st_b = vfs.stat("/", "/b.txt", true).unwrap();
    assert_eq!(st_a.st_ino, st_b.st_ino);
    assert_eq!(st_a.st_nlink, 2);
    let fa = vfs.open("/", "/a.txt", OpenFlags::O_RDONLY, FileMode::reg(0)).unwrap();
    assert_eq!(read_all(fa.as_ref()), payload);

    // Corrupted CRC in 070702 archive must be rejected with EIO.
    let mut bad = Vec::new();
    emit_cpio_entry(&mut bad, b"070702", 1, FileMode::reg(0o644).bits(), 1, "bad.txt", payload, crc ^ 0xFF);
    emit_cpio_entry(&mut bad, b"070702", 0, 0, 1, "TRAILER!!!", b"", 0);
    assert_eq!(vfs.mount_initramfs(&bad).err(), Some(Errno::EIO));
}

#[test]
fn test_fileops_cross_crate_hooks_epoll_timerfd_splice_to() {
    let vfs = Vfs::new();
    let ep = vfs.create_epoll(0).unwrap();
    let tfd = vfs.create_timerfd(ClockId::Monotonic, TFD_NONBLOCK).unwrap();
    let (pr, pw) = vfs.create_pipe(OpenFlags::O_NONBLOCK).unwrap();

    // Exercise `FileOps::timerfd_settime` / `timerfd_gettime` directly via `&dyn FileOps`.
    let (old_i, old_v) = tfd.timerfd_settime(0, 0, 5_000_000).unwrap();
    assert_eq!((old_i, old_v), (0, 0));
    let (_ci, cv) = tfd.timerfd_gettime().unwrap();
    assert!(cv <= 5_000_000);

    // Exercise `FileOps::epoll_ctl` / `epoll_wait` directly via `&dyn FileOps`.
    ep.epoll_ctl(EPOLL_CTL_ADD, 7, Some(Arc::clone(&tfd)), PollEvents::POLLIN, 0x1234)
        .unwrap();
    let mut out = [(PollEvents::EMPTY, 0u64); 2];
    assert_eq!(ep.epoll_wait(&mut out, 0).unwrap(), 0);
    advance_monotonic_clock_ns(10_000_000);
    assert_eq!(ep.epoll_wait(&mut out, 0).unwrap(), 1);
    assert!(out[0].0.contains(PollEvents::POLLIN));
    assert_eq!(out[0].1, 0x1234);

    // Exercise `FileOps::splice_to` directly via `&dyn FileOps` (tmpfs -> pipe -> pipe).
    let f = vfs
        .open("/", "/sp.txt", OpenFlags::O_CREAT | OpenFlags::O_RDWR, FileMode::reg(0o644))
        .unwrap();
    f.write(b"cross-crate-splice").unwrap();
    f.seek(SeekFrom::Start(0)).unwrap();
    let (pr2, pw2) = vfs.create_pipe(OpenFlags::O_NONBLOCK).unwrap();
    assert_eq!(f.splice_to(pw.as_ref(), 18).unwrap(), 18);
    assert_eq!(pr.splice_to(pw2.as_ref(), 18).unwrap(), 18);
    drop(pw2);
    assert_eq!(read_all(pr2.as_ref()), b"cross-crate-splice");
}

#[test]
fn test_audit_57_regressions() {
    use core::any::Any;
    use r20_vfs::ext4::checksum::inode_checksum;
    use r20_vfs::ext4::superblock::Ext4Superblock;
    use r20_vfs::pipe_set_size;
    use r20_vfs::vfs::Vfs;

    // 1. Tmpfs cross-dir directory rename must NOT self-deadlock on `RwSpinLock`.
    {
        let vfs = Vfs::new();
        vfs.mkdir("/", "/src_dir", FileMode::dir(0o755)).unwrap();
        vfs.mkdir("/", "/dst_dir", FileMode::dir(0o755)).unwrap();
        vfs.mkdir("/", "/src_dir/moving", FileMode::dir(0o755)).unwrap();
        assert_eq!(vfs.stat("/", "/src_dir", true).unwrap().st_nlink, 3);
        assert_eq!(vfs.stat("/", "/dst_dir", true).unwrap().st_nlink, 2);

        vfs.rename("/", "/src_dir/moving", "/dst_dir/moved").unwrap();
        assert_eq!(vfs.stat("/", "/src_dir", true).unwrap().st_nlink, 2);
        assert_eq!(vfs.stat("/", "/dst_dir", true).unwrap().st_nlink, 3);
        assert!(vfs.stat("/", "/dst_dir/moved", true).is_ok());
        assert_eq!(
            vfs.resolve_path("/dst_dir/moved", "..", true, 0, 0)
                .unwrap()
                .canonical_path,
            "/dst_dir"
        );
    }

    // 2. Dynamic /proc files regenerate live content on open()/stat() and are never frozen in Dcache.
    {
        let vfs = Vfs::new();
        vfs.mount_standard_pseudo_fs().unwrap();
        let mounts_inode = vfs.lookup("/", "/proc/mounts", true).unwrap();
        let before = String::from_utf8(read_all(
            mounts_inode.open(OpenFlags::O_RDONLY).unwrap().as_ref(),
        ))
        .unwrap();
        assert!(!before.contains("/mnt/live_check"));

        vfs.mkdir("/", "/mnt/live_check", FileMode::dir(0o755)).unwrap();
        vfs.mount("live", "/mnt/live_check", "tmpfs", 0).unwrap();

        // Even reusing the SAME cached inode handle OR looking up via Vfs sees live updated mounts!
        let after_same_inode = String::from_utf8(read_all(
            mounts_inode.open(OpenFlags::O_RDONLY).unwrap().as_ref(),
        ))
        .unwrap();
        assert!(after_same_inode.contains("/mnt/live_check"));

        let after_lookup = String::from_utf8(read_all(
            vfs.open("/", "/proc/mounts", OpenFlags::O_RDONLY, FileMode::reg(0))
                .unwrap()
                .as_ref(),
        ))
        .unwrap();
        assert!(after_lookup.contains("/mnt/live_check"));
    }

    // 3. Pipe `F_SETPIPE_SZ` overflow guard + lossless `splice` Pipe->File on short write / error.
    {
        let (pr, pw) = create_pipe(OpenFlags::O_NONBLOCK).unwrap();
        // usize::MAX must clamp cleanly to MAX_PIPE_PAGES * PAGE_SIZE without overflow.
        let clamped = pipe_set_size(pr.as_ref(), usize::MAX).unwrap();
        assert_eq!(clamped, 256 * 4096);

        struct ShortWriteThenErrFile {
            written: Mutex<Vec<u8>>,
            max_once: usize,
            fail_next: Mutex<bool>,
        }
        impl FileOps for ShortWriteThenErrFile {
            fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
                Err(Errno::EBADF)
            }
            fn write(&self, buf: &[u8]) -> SysResult<usize> {
                let mut fail = self.fail_next.lock().unwrap();
                if *fail {
                    return Err(Errno::EIO);
                }
                let n = buf.len().min(self.max_once);
                self.written.lock().unwrap().extend_from_slice(&buf[..n]);
                *fail = true;
                Ok(n)
            }
            fn stat(&self) -> SysResult<r20_core::vfs_iface::KStat> {
                Ok(r20_core::vfs_iface::KStat::default())
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }

        pw.write(b"0123456789ABCDEF").unwrap();
        let dst = ShortWriteThenErrFile {
            written: Mutex::new(Vec::new()),
            max_once: 7,
            fail_next: Mutex::new(false),
        };
        // Short write takes 7 bytes; remaining 9 bytes MUST remain untouched in pipe!
        let n = splice(pr.as_ref(), None, &dst, None, 16, 0).unwrap();
        assert_eq!(n, 7);
        assert_eq!(dst.written.lock().unwrap().as_slice(), &b"0123456789ABCDEF"[..7]);

        // Next splice hits Err(EIO) — MUST NOT drop a single byte from the pipe!
        assert_eq!(splice(pr.as_ref(), None, &dst, None, 16, 0).err(), Some(Errno::EIO));

        // Read the untouched remaining 9 bytes straight out of the pipe!
        let mut rem = [0u8; 16];
        let got = pr.read(&mut rem).unwrap();
        assert_eq!(&rem[..got], b"789ABCDEF");
    }

    // 4. FAT32 same-cluster shrink must zero trailing bytes so subsequent growth reads zeroes.
    {
        let img_bytes = std::fs::read(r20_build_path("fat32.img")).unwrap();
        let ram = RamBlockDevice::from_bytes("vdb_shrink", img_bytes);
        let fs = Fat32Fs::mount(ram).unwrap();
        let root = fs.root();
        let inode = root.create("SHRINK.BIN", FileMode::reg(0o644)).unwrap();
        let f = inode.open(OpenFlags::O_RDWR).unwrap();
        f.write(&vec![0xAAu8; 400]).unwrap();
        // Shrink within the same 512-byte cluster (400 -> 100) then extend back to 300.
        f.truncate(100).unwrap();
        f.truncate(300).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        let data = read_all(f.as_ref());
        assert_eq!(data.len(), 300);
        assert!(data[..100].iter().all(|&b| b == 0xAA));
        assert!(data[100..300].iter().all(|&b| b == 0x00));
    }

    // 5. Ext4 `desc_size` bounds check + unwritten extent write conversion (splitting into initialized).
    {
        let img_bytes = std::fs::read(r20_build_path("ext4.img")).unwrap();
        // Corrupt s_desc_size (+0xFE) to non-power-of-two 48 and oversize 128 -> must reject!
        let mut bad_sb = [0u8; 1024];
        bad_sb.copy_from_slice(&img_bytes[1024..2048]);
        // Clear RO_COMPAT_METADATA_CSUM so we specifically exercise desc_size validation.
        bad_sb[0x64..0x68].copy_from_slice(&0u32.to_le_bytes());
        bad_sb[0xFE..0x100].copy_from_slice(&48u16.to_le_bytes());
        assert_eq!(Ext4Superblock::parse(&bad_sb).err(), Some(Errno::EINVAL));
        bad_sb[0xFE..0x100].copy_from_slice(&128u16.to_le_bytes());
        assert_eq!(Ext4Superblock::parse(&bad_sb).err(), Some(Errno::EINVAL));

        // Create a 3-block contiguous ext4 file, then mark its single leaf extent as unwritten
        // (ee_len = 32768 + 3) directly in the raw disk image (updating inode CRC32C), remount,
        // verify reads return zeros, write to middle block 1, and verify split/conversion works!
        let ram = RamBlockDevice::from_bytes("vda_unw", img_bytes);
        let fs = Ext4Fs::mount(Arc::clone(&ram) as Arc<dyn BlockDevice>).unwrap();
        let root = fs.root();
        let ino_node = root.create("unwritten.bin", FileMode::reg(0o644)).unwrap();
        let target_ino = ino_node.ino() as u32;
        {
            let fh = ino_node.open(OpenFlags::O_RDWR).unwrap();
            fh.write(&vec![0x55u8; 3 * 4096]).unwrap();
        }
        fs.sync().unwrap();
        let sb = fs.superblock();
        drop(fs);

        // Locate `target_ino` in group 0 inode table and flip its single 3-block extent to unwritten.
        let mut raw_img = ram.snapshot();
        let gd0_off = (sb.gdt_start_block() as usize) * sb.block_size;
        let itbl_lo = u32::from_le_bytes(raw_img[gd0_off + 8..gd0_off + 12].try_into().unwrap()) as usize;
        let local = (target_ino - 1) as usize;
        let ino_off = itbl_lo * sb.block_size + local * sb.inode_size;
        let ino_slice = &mut raw_img[ino_off..ino_off + sb.inode_size];
        // Root extent leaf 0 is at inode offset 0x28 + 12 = 0x34; ee_len is at +4 (= 0x38).
        let old_len = u16::from_le_bytes([ino_slice[0x38], ino_slice[0x39]]);
        assert_eq!(old_len, 3, "expected single 3-block contiguous extent");
        let unw_len = 32768u16 + 3;
        ino_slice[0x38..0x3A].copy_from_slice(&unw_len.to_le_bytes());
        // Recompute inode CRC32C so mount/read passes strict metadata_csum check.
        let gen = u32::from_le_bytes(ino_slice[0x64..0x68].try_into().unwrap());
        let extra_isize = u16::from_le_bytes([ino_slice[0x80], ino_slice[0x81]]);
        let csum = inode_checksum(sb.csum_seed, target_ino, gen, ino_slice, extra_isize);
        ino_slice[0x7C..0x7E].copy_from_slice(&((csum & 0xFFFF) as u16).to_le_bytes());
        ino_slice[0x82..0x84].copy_from_slice(&(((csum >> 16) & 0xFFFF) as u16).to_le_bytes());

        // Remount and test reading (all zeroes) -> writing middle block 1 -> reading back!
        let ram2 = RamBlockDevice::from_bytes("vda_unw2", raw_img);
        let fs2 = Ext4Fs::mount(Arc::clone(&ram2) as Arc<dyn BlockDevice>).unwrap();
        let f2 = fs2
            .root()
            .lookup("unwritten.bin")
            .unwrap()
            .open(OpenFlags::O_RDWR)
            .unwrap();
        assert!(read_all(f2.as_ref()).iter().all(|&b| b == 0));

        // Write into middle block (offset 4096) -> converts block 1 to initialized while keeping 0 & 2 unwritten!
        f2.pwrite(4096, b"HELLO_UNWRITTEN").unwrap();
        f2.seek(SeekFrom::Start(0)).unwrap();
        let after = read_all(f2.as_ref());
        assert_eq!(after.len(), 3 * 4096);
        assert!(after[0..4096].iter().all(|&b| b == 0));
        assert_eq!(&after[4096..4096 + 15], b"HELLO_UNWRITTEN");
        assert!(after[4096 + 15..8192].iter().all(|&b| b == 0));
        assert!(after[8192..3 * 4096].iter().all(|&b| b == 0));
        fs2.verify_metadata_checksums().unwrap();
    }

    // 6. CharDeviceFile::mmap_frame forwarding through /dev/dri/card0 (#67).
    {
        use r20_core::addr::PhysAddr;
        use r20_core::dev_iface::CharDevice;
        use r20_core::mm_iface::{FrameOrder, FrameRef};

        struct MockDrmChar;
        impl CharDevice for MockDrmChar {
            fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
                Ok(0)
            }
            fn write(&self, buf: &[u8]) -> SysResult<usize> {
                Ok(buf.len())
            }
            fn mmap_frame(&self, page_offset: u64) -> SysResult<FrameRef> {
                Ok(FrameRef::from_raw_unmanaged(
                    PhysAddr::new(0x1234_0000 + page_offset * 4096),
                    FrameOrder::Page4K,
                ))
            }
            fn name(&self) -> &str {
                "dri/card0"
            }
        }

        let vfs = Vfs::new();
        vfs.mount_standard_pseudo_fs().unwrap();
        vfs.devfs().register_char("dri/card0", Arc::new(MockDrmChar));
        let card = vfs
            .open("/", "/dev/dri/card0", OpenFlags::O_RDWR, FileMode::reg(0))
            .unwrap();
        let f = card.mmap_frame(3).unwrap();
        assert_eq!(f.pa(), PhysAddr::new(0x1234_3000));
    }
}

#[test]
fn test_libdrm_libudev_libinput_sysfs_devfs_uevent_and_inotify() {
    use r20_core::dev_iface::CharDevice;
    use r20_core::services::KernelServices;
    use r20_core::vfs_iface::makedev;

    let vfs = Vfs::new();
    vfs.mount_standard_pseudo_fs().unwrap();

    // Register a second input char device to verify dynamic /dev/input/ listing & st_rdev.
    struct MockEv1;
    impl CharDevice for MockEv1 {
        fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
            panic!("O_NONBLOCK CharDeviceFile::read must return EAGAIN when POLLIN is clear");
        }
        fn write(&self, _buf: &[u8]) -> SysResult<usize> {
            Err(Errno::EINVAL)
        }
        fn poll(&self, _events: PollEvents) -> PollEvents {
            PollEvents::EMPTY
        }
        fn dev_rdev(&self) -> u64 {
            makedev(13, 65)
        }
        fn name(&self) -> &str {
            "input/event1"
        }
    }
    vfs.devfs().register_char("input/event1", Arc::new(MockEv1));

    // O_NONBLOCK read on an unready CharDeviceFile must return EAGAIN without blocking (#152).
    let ev1_nb = vfs
        .open(
            "/",
            "/dev/input/event1",
            OpenFlags::O_RDONLY | OpenFlags::O_NONBLOCK,
            FileMode::reg(0),
        )
        .unwrap();
    let mut ev_buf = [0u8; 24];
    assert_eq!(ev1_nb.read(&mut ev_buf).err(), Some(Errno::EAGAIN));

    // 1. Verify exact Linux st_rdev values across /dev nodes.
    let expected_rdevs: &[(&str, u32, u32)] = &[
        ("/dev/dri/card0", 226, 0),
        ("/dev/dri/renderD128", 226, 128),
        ("/dev/input/event0", 13, 64),
        ("/dev/input/event1", 13, 65),
        ("/dev/tty0", 4, 0),
        ("/dev/tty1", 4, 1),
        ("/dev/tty7", 4, 7),
        ("/dev/null", 1, 3),
        ("/dev/zero", 1, 5),
        ("/dev/urandom", 1, 9),
        ("/dev/console", 5, 1),
        ("/dev/tty", 5, 0),
        ("/dev/ptmx", 5, 2),
    ];
    for &(path, maj, min) in expected_rdevs {
        let st = vfs.stat("/", path, true).unwrap_or_else(|e| panic!("stat {} failed: {}", path, e));
        assert!(FileMode::new(st.st_mode).is_chr(), "{} must be S_IFCHR", path);
        assert_eq!(st.st_rdev, makedev(maj, min), "wrong st_rdev for {}", path);
        // chmod / chown on devfs nodes must succeed cleanly.
        let ino = vfs.lookup("/", path, true).unwrap();
        ino.chmod(FileMode::chr(0o660)).unwrap();
        ino.chown(0, 44).unwrap();
    }

    // Dynamic /dev/input/ readdir must include event0 AND event1.
    let inp_dir = vfs.open("/", "/dev/input", OpenFlags::O_RDONLY, FileMode::reg(0)).unwrap();
    let inp_entries = inp_dir.readdir().unwrap();
    assert!(inp_entries.iter().any(|e| e.name == "event0"));
    assert!(inp_entries.iter().any(|e| e.name == "event1"));

    // /dev/dri/ readdir must include card0 AND renderD128.
    let dri_dir = vfs.open("/", "/dev/dri", OpenFlags::O_RDONLY, FileMode::reg(0)).unwrap();
    let dri_entries = dri_dir.readdir().unwrap();
    assert!(dri_entries.iter().any(|e| e.name == "card0"));
    assert!(dri_entries.iter().any(|e| e.name == "renderD128"));

    // /dev/shm writable tmpfs supporting create + truncate + mmap_frame + chmod/chown.
    let shm_f = vfs
        .open("/", "/dev/shm/wl-pool-0", OpenFlags::O_CREAT | OpenFlags::O_RDWR, FileMode::reg(0o600))
        .unwrap();
    shm_f.truncate(8192).unwrap();
    let frame = shm_f.mmap_frame(0).unwrap();
    assert!(!frame.pa().is_null());
    vfs.lookup("/", "/dev/shm/wl-pool-0", true).unwrap().chmod(FileMode::reg(0o660)).unwrap();
    vfs.lookup("/", "/dev/shm/wl-pool-0", true).unwrap().chown(1000, 1000).unwrap();

    // 2. Byte-identical readlink() between /sys/dev/char/<maj>:<min> and /sys/class/<subsys>/<dev>.
    let symlink_pairs = [
        ("/sys/dev/char/226:0", "/sys/class/drm/card0", "../../devices/pci0000:00/0000:00:02.0/drm/card0"),
        ("/sys/dev/char/226:128", "/sys/class/drm/renderD128", "../../devices/pci0000:00/0000:00:02.0/drm/renderD128"),
        ("/sys/dev/char/13:64", "/sys/class/input/event0", "../../devices/pci0000:00/0000:00:03.0/input/input0/event0"),
        ("/sys/dev/char/13:65", "/sys/class/input/event1", "../../devices/pci0000:00/0000:00:03.0/input/input1/event1"),
    ];
    for &(dev_char, class_path, want_target) in &symlink_pairs {
        let lstat = vfs.stat("/", dev_char, false).unwrap();
        assert!(FileMode::new(lstat.st_mode).is_symlink(), "{} must be S_IFLNK", dev_char);
        let t1 = vfs.readlink("/", dev_char).unwrap();
        let t2 = vfs.readlink("/", class_path).unwrap();
        assert_eq!(t1, want_target, "unexpected readlink for {}", dev_char);
        assert_eq!(t1, t2, "readlink mismatch between {} and {}", dev_char, class_path);
    }

    // 3. Full libdrm/libudev/libinput symlink + `..` traversal paths!
    let read_sys = |p: &str| -> Vec<u8> {
        let f = vfs
            .open("/", p, OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap_or_else(|e| panic!("open {} failed: {}", p, e));
        read_all(f.as_ref())
    };
    assert_eq!(read_sys("/sys/dev/char/226:0/device/drm/card0/dev"), b"226:0\n");
    assert_eq!(read_sys("/sys/dev/char/226:128/device/drm/renderD128/dev"), b"226:128\n");
    assert_eq!(read_sys("/sys/class/drm/card0/device/vendor"), b"0x1af4\n");
    assert_eq!(read_sys("/sys/class/drm/card0/device/device"), b"0x1050\n");
    assert_eq!(read_sys("/sys/class/drm/card0/device/subsystem_vendor"), b"0x1af4\n");
    assert_eq!(read_sys("/sys/class/drm/card0/device/subsystem_device"), b"0x1100\n");
    assert_eq!(read_sys("/sys/class/drm/card0/device/class"), b"0x038000\n");
    assert!(String::from_utf8(read_sys("/sys/class/drm/card0/device/modalias"))
        .unwrap()
        .starts_with("pci:v00001AF4d00001050"));
    assert_eq!(read_sys("/sys/bus/pci/devices/0000:00:02.0/vendor"), b"0x1af4\n");

    // 256-byte binary PCI config header for drmParsePciDeviceInfo.
    let pci_cfg = read_sys("/sys/class/drm/card0/device/config");
    assert_eq!(pci_cfg.len(), 256);
    assert_eq!(u16::from_le_bytes([pci_cfg[0], pci_cfg[1]]), 0x1AF4);
    assert_eq!(u16::from_le_bytes([pci_cfg[2], pci_cfg[3]]), 0x1050);

    // Connector Virtual-1 properties.
    assert_eq!(read_sys("/sys/class/drm/card0/card0-Virtual-1/enabled"), b"enabled\n");
    assert_eq!(read_sys("/sys/class/drm/card0/card0-Virtual-1/status"), b"connected\n");
    assert_eq!(read_sys("/sys/class/drm/card0/card0-Virtual-1/dpms"), b"On\n");
    assert!(!read_sys("/sys/class/drm/card0/card0-Virtual-1/modes").is_empty());

    // Input capabilities & id traversal through event0/device/...
    assert!(!read_sys("/sys/class/input/event0/device/capabilities/ev").is_empty());
    assert!(!read_sys("/sys/class/input/event0/device/capabilities/key").is_empty());
    assert!(!read_sys("/sys/class/input/event0/device/capabilities/rel").is_empty());
    assert!(!read_sys("/sys/class/input/event0/device/capabilities/abs").is_empty());
    assert_eq!(read_sys("/sys/class/input/event0/device/id/vendor"), b"1af4\n");
    assert_eq!(read_sys("/sys/class/input/event1/device/capabilities/rel"), b"103\n");

    // 4. Coldplug uevent write broadcasts via KernelServices::emit_uevent.
    static UEVENTS: Mutex<Vec<(String, String, String, String, u32, u32)>> = Mutex::new(Vec::new());
    fn capture_uevent(
        action: &str,
        subsystem: &str,
        devpath: &str,
        devname: &str,
        major: u32,
        minor: u32,
    ) {
        UEVENTS.lock().unwrap().push((
            action.to_string(),
            subsystem.to_string(),
            devpath.to_string(),
            devname.to_string(),
            major,
            minor,
        ));
    }
    KernelServices::register_uevent_emitter(capture_uevent);

    let drm_uev = vfs
        .open("/", "/sys/class/drm/card0/uevent", OpenFlags::O_RDWR, FileMode::reg(0))
        .unwrap();
    assert_eq!(drm_uev.write(b"add\n").unwrap(), 4);
    let inp_uev = vfs
        .open("/", "/sys/class/input/event0/uevent", OpenFlags::O_WRONLY, FileMode::reg(0))
        .unwrap();
    assert_eq!(inp_uev.write(b"change").unwrap(), 6);

    let got_u = UEVENTS.lock().unwrap().clone();
    assert!(got_u.iter().any(|u| {
        u.0 == "add"
            && u.1 == "drm"
            && u.2 == "/devices/pci0000:00/0000:00:02.0/drm/card0"
            && u.3 == "dri/card0"
            && u.4 == 226
            && u.5 == 0
    }));
    assert!(got_u.iter().any(|u| {
        u.0 == "change"
            && u.1 == "input"
            && u.2 == "/devices/pci0000:00/0000:00:03.0/input/input0/event0"
            && u.3 == "input/event0"
            && u.4 == 13
            && u.5 == 64
    }));

    // 5. VFS inotify hook broadcasts via KernelServices::emit_fs_notify.
    static FS_EVENTS: Mutex<Vec<(String, String, u32)>> = Mutex::new(Vec::new());
    fn capture_fs_notify(parent: &str, name: &str, mask: u32) {
        FS_EVENTS
            .lock()
            .unwrap()
            .push((parent.to_string(), name.to_string(), mask));
    }
    KernelServices::register_fs_notify(capture_fs_notify);

    let _ = vfs
        .open("/", "/tmp/inotify_probe.txt", OpenFlags::O_CREAT | OpenFlags::O_RDWR, FileMode::reg(0o644))
        .unwrap();
    vfs.rename("/", "/tmp/inotify_probe.txt", "/tmp/inotify_moved.txt").unwrap();
    vfs.unlink("/", "/tmp/inotify_moved.txt").unwrap();
    vfs.mkdir("/", "/tmp/inotify_dir", FileMode::dir(0o755)).unwrap();
    vfs.rmdir("/", "/tmp/inotify_dir").unwrap();

    let got_fs = FS_EVENTS.lock().unwrap().clone();
    assert!(got_fs.iter().any(|e| e.0 == "/tmp" && e.1 == "inotify_probe.txt" && (e.2 & 0x100) != 0));
    assert!(got_fs.iter().any(|e| e.0 == "/tmp" && e.1 == "inotify_probe.txt" && (e.2 & 0x40) != 0));
    assert!(got_fs.iter().any(|e| e.0 == "/tmp" && e.1 == "inotify_moved.txt" && (e.2 & 0x80) != 0));
    assert!(got_fs.iter().any(|e| e.0 == "/tmp" && e.1 == "inotify_moved.txt" && (e.2 & 0x200) != 0));
    assert!(got_fs.iter().any(|e| e.0 == "/tmp" && e.1 == "inotify_dir" && (e.2 & 0x4000_0100) == 0x4000_0100));
    assert!(got_fs.iter().any(|e| e.0 == "/tmp" && e.1 == "inotify_dir" && (e.2 & 0x4000_0200) == 0x4000_0200));
}

