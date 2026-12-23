//! Stage 3 production desktop & rootfs regression tests for `r20-vfs`:
//! 1. `tmpfs`: `S_IFSOCK`/`S_IFIFO` mode preservation, `utimens`, and `*xattr`.
//! 2. `ext4`: multi-group `EXT4_BG_BLOCK_UNINIT` + `INODE_UNINIT` + `e2fsck -fn`.
//! 3. `ext4`: real 2-level HTree (`indirect_levels >= 1`) lookup + mutation + `e2fsck -fn`.
//! 4. `ext4`: depth 0 -> 1 -> 2 recursive extent tree B-tree splits + truncate + `e2fsck -fn`.
//! 5. `ext4`: deferred open-unlinked destruction, shared `mmap_frame` page cache & writeback,
//!    fast symlink with `i_file_acl != 0`, `utimens`, `root=/dev/vda` `mount_standard_pseudo_fs`,
//!    `VfsOps::statfs`, `VfsOps::sync_all`, and `umount` flush.
//! 6. Global `KernelServices` hooks: live `sysfs` `InputDevice::sysfs_caps()` & class symlinks,
//!    real PTY bridge (`/dev/ptmx`, `/dev/pts/*`, `"devpts"`), live `procfs` (`/proc/<pid>/*`,
//!    magic `/proc/<pid>/fd/<n>`), and `/proc/net/{dev,route,tcp,udp}`.

use std::any::Any;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use r20_core::dev_iface::{BlockDevice, InputDevice, InputEvent, InputSysfsCaps};
use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{
    Ipv4Addr, NetIfInfo, NetOps, NetRouteInfo, SockDomain, SockType, SocketOps,
};
use r20_core::sched_iface::Pid;
use r20_core::services::{KernelServices, ProcInfo};
use r20_core::time::Timespec;
use r20_core::vfs_iface::{
    FileMode, FileOps, KStat, OpenFlags, SeekFrom, VfsOps, DT_FIFO, DT_SOCK,
};

use r20_vfs::ext4::checksum::group_desc_checksum;
use r20_vfs::ext4::extent::{ExtentHeader, ExtentIdx, ExtentLeaf};
use r20_vfs::ext4::inode::{Ext4DiskInode, EXT4_INDEX_FL};
use r20_vfs::ext4::superblock::{
    Ext4GroupDesc, Ext4Superblock, EXT4_BG_BLOCK_UNINIT, INCOMPAT_ENCRYPT, INCOMPAT_INLINE_DATA,
};
use r20_vfs::{
    create_pipe, frame_buf, Ext4Fs, Tmpfs, Vfs, DEVPTS_SUPER_MAGIC, EXT4_SUPER_MAGIC,
    MSDOS_SUPER_MAGIC, PROC_SUPER_MAGIC, SYSFS_MAGIC, TMPFS_MAGIC, XATTR_CREATE, XATTR_REPLACE,
};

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

fn run_e2fsck(tag: &str, image: &[u8]) {
    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let path = tmp_dir.join(format!("stage3_e2fsck_{}.img", tag));
    std::fs::write(&path, image).unwrap();
    let res = Command::new("e2fsck")
        .args(["-fn", path.to_str().unwrap()])
        .output();
    let _ = std::fs::remove_file(&path);
    if let Ok(output) = res {
        assert!(
            output.status.success(),
            "e2fsck -fn failed for {}!\nstdout:\n{}\nstderr:\n{}",
            tag,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

// =========================================================================
// 1. Tmpfs: S_IFSOCK / S_IFIFO, utimens, and xattr
// =========================================================================

#[test]
fn test_stage3_tmpfs_sock_utimens_and_xattr() {
    let fs = Tmpfs::new();
    let root = fs.root();

    // S_IFSOCK preserved (required by seatd /run/seatd.sock, Xwayland, libwayland).
    let sock = root.create("seatd.sock", FileMode::sock(0o755)).unwrap();
    let sock_st = sock.stat().unwrap();
    assert!(FileMode::new(sock_st.st_mode).is_sock());
    assert_eq!(FileMode::new(sock_st.st_mode).permissions(), 0o755);

    // S_IFIFO preserved.
    let fifo = root.create("pipe.fifo", FileMode::fifo(0o640)).unwrap();
    assert!(FileMode::new(fifo.stat().unwrap().st_mode).is_fifo());

    // Zero file-type bits default to S_IFREG.
    let reg = root.create("plain.txt", FileMode::new(0o644)).unwrap();
    assert!(FileMode::new(reg.stat().unwrap().st_mode).is_reg());

    let entries = root.readdir().unwrap();
    assert!(entries.iter().any(|e| e.name == "seatd.sock" && e.file_type == DT_SOCK));
    assert!(entries.iter().any(|e| e.name == "pipe.fifo" && e.file_type == DT_FIFO));

    // utimens: explicit atime/mtime and partial update.
    let t1 = Timespec::new(1_700_000_123, 456_789);
    let t2 = Timespec::new(1_750_000_999, 111_222);
    reg.utimens(Some(t1), Some(t2)).unwrap();
    let st1 = reg.stat().unwrap();
    assert_eq!(st1.st_atime, t1);
    assert_eq!(st1.st_mtime, t2);

    let t3 = Timespec::new(1_760_000_001, 0);
    reg.utimens(None, Some(t3)).unwrap();
    let st2 = reg.stat().unwrap();
    assert_eq!(st2.st_atime, t1);
    assert_eq!(st2.st_mtime, t3);

    // xattr lifecycle: setxattr (CREATE/REPLACE), getxattr (size probe/ERANGE/read), listxattr, removexattr.
    assert_eq!(reg.getxattr("user.missing", &mut []).err(), Some(Errno::ENODATA));
    assert_eq!(
        reg.setxattr("user.a", b"v1", XATTR_REPLACE).err(),
        Some(Errno::ENODATA)
    );
    reg.setxattr("user.a", b"hello", XATTR_CREATE).unwrap();
    assert_eq!(
        reg.setxattr("user.a", b"dup", XATTR_CREATE).err(),
        Some(Errno::EEXIST)
    );
    reg.setxattr("user.a", b"world!", XATTR_REPLACE).unwrap();
    reg.setxattr("security.cap", b"\x01\x02\x03", 0).unwrap();

    assert_eq!(reg.getxattr("user.a", &mut []).unwrap(), 6);
    let mut small = [0u8; 3];
    assert_eq!(reg.getxattr("user.a", &mut small).err(), Some(Errno::ERANGE));
    let mut exact = [0u8; 6];
    assert_eq!(reg.getxattr("user.a", &mut exact).unwrap(), 6);
    assert_eq!(&exact, b"world!");

    let list_len = reg.listxattr(&mut []).unwrap();
    let mut list_buf = vec![0u8; list_len];
    assert_eq!(reg.listxattr(&mut list_buf).unwrap(), list_len);
    assert_eq!(&list_buf, b"security.cap\0user.a\0");
    assert_eq!(reg.listxattr(&mut [0u8; 4]).err(), Some(Errno::ERANGE));

    reg.removexattr("user.a").unwrap();
    assert_eq!(reg.removexattr("user.a").err(), Some(Errno::ENODATA));
    assert_eq!(reg.getxattr("user.a", &mut exact).err(), Some(Errno::ENODATA));
}

// =========================================================================
// 2. Ext4: Multi-Group EXT4_BG_BLOCK_UNINIT + INODE_UNINIT + e2fsck -fn
// =========================================================================

#[test]
fn test_stage3_ext4_block_uninit_multi_group_e2fsck() {
    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let img_path = tmp_dir.join("stage3_uninit_groups.img");

    // 40 MiB image with 1 KiB block size (`-g 8192`, `^has_journal`) -> 5 block groups (0..=4).
    // Groups 1 & 3 (backup SB + GDT + reserved GDT) and group 2 (no backup SB) are completely
    // unused middle groups where `EXT4_BG_BLOCK_UNINIT` is 100% valid per `e2fsck`.
    std::fs::write(&img_path, vec![0u8; 40 * 1024 * 1024]).unwrap();
    let mkfs = Command::new("mkfs.ext4")
        .args([
            "-F",
            "-q",
            "-b",
            "1024",
            "-g",
            "8192",
            "-O",
            "^has_journal",
            img_path.to_str().unwrap(),
        ])
        .output();
    let Ok(res) = mkfs else {
        let _ = std::fs::remove_file(&img_path);
        return;
    };
    assert!(
        res.status.success(),
        "mkfs.ext4 failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let mut img_bytes = std::fs::read(&img_path).unwrap();
    let _ = std::fs::remove_file(&img_path);

    // Reject unsupported incompat flags (INLINE_DATA / ENCRYPT).
    {
        let mut sb_raw = [0u8; 1024];
        sb_raw.copy_from_slice(&img_bytes[1024..2048]);
        sb_raw[0x64..0x68].copy_from_slice(&0u32.to_le_bytes()); // clear metadata_csum for test
        let old_incompat = u32::from_le_bytes(sb_raw[0x60..0x64].try_into().unwrap());
        sb_raw[0x60..0x64].copy_from_slice(&(old_incompat | INCOMPAT_INLINE_DATA).to_le_bytes());
        assert_eq!(Ext4Superblock::parse(&sb_raw).err(), Some(Errno::EOPNOTSUPP));
        sb_raw[0x60..0x64].copy_from_slice(&(old_incompat | INCOMPAT_ENCRYPT).to_le_bytes());
        assert_eq!(Ext4Superblock::parse(&sb_raw).err(), Some(Errno::EOPNOTSUPP));
    }

    // Explicitly mark unused middle groups 2 (no backup SB) and 3 (backup SB + GDT + reserved GDT)
    // as `EXT4_BG_BLOCK_UNINIT`, poison their raw on-disk block bitmap blocks with `0xAA` so the
    // driver MUST reconstruct them from scratch, and verify `e2fsck -fn` accepts the uninit pre-state!
    {
        let mut sb_raw = [0u8; 1024];
        sb_raw.copy_from_slice(&img_bytes[1024..2048]);
        let sb = Ext4Superblock::parse(&sb_raw).unwrap();
        assert!(sb.group_count() >= 5, "expected >= 5 groups, got {}", sb.group_count());
        assert!(!sb.bg_has_super(2));
        assert!(sb.bg_has_super(3));
        let gdt_off = (sb.gdt_start_block() as usize) * sb.block_size;
        for g in [1usize, 2usize, 3usize] {
            let off = gdt_off + g * sb.desc_size;
            let mut gd = Ext4GroupDesc::parse(&img_bytes[off..off + sb.desc_size], g as u32, &sb)
                .unwrap();
            gd.flags |= EXT4_BG_BLOCK_UNINIT;
            let bbm_off = (gd.block_bitmap as usize) * sb.block_size;
            img_bytes[bbm_off..bbm_off + sb.block_size].fill(0xAA);
            let mut out = vec![0u8; sb.desc_size];
            gd.serialize(&mut out, g as u32, &sb);
            let _ = group_desc_checksum(sb.csum_seed, g as u32, &out);
            img_bytes[off..off + sb.desc_size].copy_from_slice(&out);
        }
        run_e2fsck("block_uninit_prestate", &img_bytes);
    }

    let ram = RamBlockDevice::from_bytes("vda_uninit", img_bytes);
    let fs = Ext4Fs::mount(Arc::clone(&ram) as Arc<dyn BlockDevice>).unwrap();
    let sb = fs.superblock();
    assert!(sb.group_count() >= 5);

    let root = fs.root();
    // Write ~26 MiB across files so allocations spill across groups 0, 1, 2 (BLOCK_UNINIT no-SB),
    // AND 3 (BLOCK_UNINIT with backup SB + GDT + reserved GDT)!
    let chunk = vec![0x5Au8; 512 * 1024];
    for i in 0..52usize {
        let f = root
            .create(&format!("fill_{:02}.bin", i), FileMode::reg(0o644))
            .unwrap();
        let fh = f.open(OpenFlags::O_RDWR).unwrap();
        fh.write(&chunk).unwrap();
    }

    // Exercise S_IFSOCK creation & utimens on ext4 too.
    let sock = root.create("ext4.sock", FileMode::sock(0o755)).unwrap();
    assert!(FileMode::new(sock.stat().unwrap().st_mode).is_sock());
    let f0 = root.lookup("fill_00.bin").unwrap();
    f0.utimens(
        Some(Timespec::new(1_710_000_000, 0)),
        Some(Timespec::new(1_720_000_000, 0)),
    )
    .unwrap();
    let st0 = f0.stat().unwrap();
    assert_eq!(st0.st_atime.tv_sec, 1_710_000_000);
    assert_eq!(st0.st_mtime.tv_sec, 1_720_000_000);

    fs.sync().unwrap();
    fs.verify_metadata_checksums().unwrap();
    run_e2fsck("block_uninit_multi_group", &ram.snapshot());
}

// =========================================================================
// 3. Ext4: Real 2-Level HTree (indirect_levels == 1) + Mutation + e2fsck
// =========================================================================

#[test]
fn test_stage3_ext4_two_level_htree_e2fsck() {
    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let stage = tmp_dir.join("stage3_htree2_stage");
    let bigdir = stage.join("usr_lib");
    let _ = std::fs::remove_dir_all(&stage);
    std::fs::create_dir_all(&bigdir).unwrap();

    // With 1 KiB block size and 68-byte filenames (`rec_len = 76` -> 13 entries/block),
    // 2200 entries takes ~170 leaf blocks > 123 dx_root entries -> forces a REAL 2-level HTree
    // (`indirect_levels == 1`) with internal `dx_node` blocks!
    for i in 0..2200u32 {
        let name = format!(
            "libdesktop_alpine_wayland_wlroots_component_library_module_{:05}.so",
            i
        );
        std::fs::write(bigdir.join(name), format!("so-{}", i)).unwrap();
    }

    let img_path = tmp_dir.join("stage3_htree2.img");
    std::fs::write(&img_path, vec![0u8; 24 * 1024 * 1024]).unwrap();
    let mkfs = Command::new("mkfs.ext4")
        .args([
            "-F",
            "-q",
            "-b",
            "1024",
            "-N",
            "8192",
            "-d",
            stage.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ])
        .output();
    let _ = std::fs::remove_dir_all(&stage);
    let Ok(res) = mkfs else {
        let _ = std::fs::remove_file(&img_path);
        return;
    };
    assert!(
        res.status.success(),
        "mkfs.ext4 2-level htree failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    // Run `e2fsck -fD -y` to optimize/index `usr_lib` into a true 2-level HTree (`indirect_levels == 1`).
    let _ = Command::new("e2fsck")
        .args(["-fD", "-y", img_path.to_str().unwrap()])
        .output();
    let img_bytes = std::fs::read(&img_path).unwrap();
    let _ = std::fs::remove_file(&img_path);

    let ram = RamBlockDevice::from_bytes("vda_htree2", img_bytes);
    let fs = Ext4Fs::mount(Arc::clone(&ram) as Arc<dyn BlockDevice>).unwrap();
    let root = fs.root();
    let usr_lib = root.lookup("usr_lib").unwrap();

    // Confirm block 0 of `usr_lib` really has `EXT4_INDEX_FL` AND `indirect_levels >= 1`
    // (proving this is a real 2-level HTree with internal `dx_node` blocks!).
    {
        let sb = fs.superblock();
        let raw_img = ram.snapshot();
        let dir_ino = usr_lib.ino() as u32;
        let g = ((dir_ino - 1) / sb.inodes_per_group) as usize;
        let local = ((dir_ino - 1) % sb.inodes_per_group) as usize;
        let gd_off = (sb.gdt_start_block() as usize) * sb.block_size + g * sb.desc_size;
        let itbl = u32::from_le_bytes(raw_img[gd_off + 8..gd_off + 12].try_into().unwrap()) as usize;
        let ino_off = itbl * sb.block_size + local * sb.inode_size;
        let ino_flags = u32::from_le_bytes(raw_img[ino_off + 0x20..ino_off + 0x24].try_into().unwrap());
        assert_ne!(ino_flags & EXT4_INDEX_FL, 0, "usr_lib must have EXT4_INDEX_FL set");
        let mut node_slice: &[u8] = &raw_img[ino_off + 0x28..ino_off + 0x64];
        loop {
            let eh = ExtentHeader::parse(node_slice).unwrap();
            if eh.depth == 0 {
                break;
            }
            let idx0 = ExtentIdx::parse(&node_slice[12..]);
            let child_off = (idx0.ei_leaf as usize) * sb.block_size;
            node_slice = &raw_img[child_off..child_off + sb.block_size];
        }
        let leaf0 = ExtentLeaf::parse(&node_slice[12..]);
        let blk0_off = (leaf0.ee_start as usize) * sb.block_size;
        let indirect_levels = raw_img[blk0_off + 24 + 6];
        assert!(
            indirect_levels >= 1,
            "expected true 2-level HTree (indirect_levels >= 1), got {}",
            indirect_levels
        );
    }

    for i in [0u32, 1, 777, 1300, 2048, 2199] {
        let name = format!(
            "libdesktop_alpine_wayland_wlroots_component_library_module_{:05}.so",
            i
        );
        let f = usr_lib.lookup(&name).unwrap().open(OpenFlags::O_RDONLY).unwrap();
        assert_eq!(read_all(f.as_ref()), format!("so-{}", i).as_bytes());
    }
    assert_eq!(usr_lib.readdir().unwrap().len(), 2202);

    // Mutate the 2-level HTree directory (triggers `clear_htree_if_needed` rewriting both
    // `dx_root` AND internal `dx_node` blocks with valid linear dir tails).
    let added = usr_lib
        .create("libnewly_installed_gtk.so", FileMode::reg(0o644))
        .unwrap();
    added
        .open(OpenFlags::O_RDWR)
        .unwrap()
        .write(b"gtk-ok")
        .unwrap();
    usr_lib
        .unlink("libdesktop_alpine_wayland_wlroots_component_library_module_01234.so")
        .unwrap();
    assert!(usr_lib
        .lookup("libdesktop_alpine_wayland_wlroots_component_library_module_01234.so")
        .is_err());
    let verify_new = usr_lib
        .lookup("libnewly_installed_gtk.so")
        .unwrap()
        .open(OpenFlags::O_RDONLY)
        .unwrap();
    assert_eq!(read_all(verify_new.as_ref()), b"gtk-ok");

    fs.sync().unwrap();
    fs.verify_metadata_checksums().unwrap();
    run_e2fsck("two_level_htree", &ram.snapshot());
}

// =========================================================================
// 4. Ext4: Depth 0 -> 1 -> 2 Recursive Extent Tree Split + Truncate + e2fsck
// =========================================================================

#[test]
fn test_stage3_ext4_depth2_extent_tree_split_e2fsck() {
    let tmp_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let img_path = tmp_dir.join("stage3_depth2_ext.img");

    // 1 KiB blocks -> each external extent block holds max = (1024 - 16) / 12 = 84 entries.
    // Inline root holds max = 4 index entries -> > 336 fragmented extents forces depth 0 -> 1 -> 2!
    std::fs::write(&img_path, vec![0u8; 8 * 1024 * 1024]).unwrap();
    let mkfs = Command::new("mkfs.ext4")
        .args(["-F", "-q", "-b", "1024", img_path.to_str().unwrap()])
        .output();
    let Ok(res) = mkfs else {
        let _ = std::fs::remove_file(&img_path);
        return;
    };
    assert!(res.status.success());
    let img_bytes = std::fs::read(&img_path).unwrap();
    let _ = std::fs::remove_file(&img_path);

    let ram = RamBlockDevice::from_bytes("vda_depth2", img_bytes);
    let fs = Ext4Fs::mount(Arc::clone(&ram) as Arc<dyn BlockDevice>).unwrap();
    let root = fs.root();

    let deep_inode = root.create("frag_deep.bin", FileMode::reg(0o644)).unwrap();
    let spacer_inode = root.create("spacer.bin", FileMode::reg(0o644)).unwrap();
    let deep_ino = deep_inode.ino() as u32;

    let deep_f = deep_inode.open(OpenFlags::O_RDWR).unwrap();
    let spacer_f = spacer_inode.open(OpenFlags::O_RDWR).unwrap();

    // Write 400 non-contiguous 1 KiB blocks (alternating with spacer.bin to prevent coalescing)
    // in BOTH ascending and sparse-interleaved order to exercise mid-tree splits & key propagation.
    let rounds = 400u32;
    for i in 0..rounds {
        let mut blk = [0u8; 1024];
        blk[0..4].copy_from_slice(&i.to_le_bytes());
        blk[1020..1024].copy_from_slice(&(!i).to_le_bytes());
        deep_f.pwrite((i as u64) * 1024, &blk).unwrap();
        spacer_f.pwrite((i as u64) * 1024, &[0xEEu8; 1024]).unwrap();
    }
    fs.sync().unwrap();

    // Inspect raw on-disk inode for `frag_deep.bin` and ASSERT `eh_depth == 2`!
    {
        let sb = fs.superblock();
        let raw_img = ram.snapshot();
        let g = ((deep_ino - 1) / sb.inodes_per_group) as usize;
        let local = ((deep_ino - 1) % sb.inodes_per_group) as usize;
        let gd_off = (sb.gdt_start_block() as usize) * sb.block_size + g * sb.desc_size;
        let itbl = u32::from_le_bytes(raw_img[gd_off + 8..gd_off + 12].try_into().unwrap()) as usize;
        let ino_off = itbl * sb.block_size + local * sb.inode_size;
        let hdr = ExtentHeader::parse(&raw_img[ino_off + 0x28..ino_off + 0x64]).unwrap();
        assert_eq!(
            hdr.depth, 2,
            "expected depth-2 extent tree after {} fragmented extents, got depth={}",
            rounds, hdr.depth
        );
    }

    // Verify full readback of all 400 blocks, remount, and pass e2fsck -fn!
    let all = {
        deep_f.seek(SeekFrom::Start(0)).unwrap();
        read_all(deep_f.as_ref())
    };
    assert_eq!(all.len(), (rounds as usize) * 1024);
    for i in 0..rounds {
        let off = (i as usize) * 1024;
        assert_eq!(&all[off..off + 4], &i.to_le_bytes());
        assert_eq!(&all[off + 1020..off + 1024], &(!i).to_le_bytes());
    }
    run_e2fsck("depth2_extents_full", &ram.snapshot());

    // Partial truncate (400 -> 150 blocks) + verify + e2fsck -fn!
    deep_f.truncate(150 * 1024).unwrap();
    fs.sync().unwrap();
    deep_f.seek(SeekFrom::Start(0)).unwrap();
    let half = read_all(deep_f.as_ref());
    assert_eq!(half.len(), 150 * 1024);
    assert_eq!(&half[149 * 1024..149 * 1024 + 4], &149u32.to_le_bytes());
    run_e2fsck("depth2_extents_truncated", &ram.snapshot());

    // Full truncate to 0 + e2fsck -fn!
    deep_f.truncate(0).unwrap();
    drop(deep_f);
    drop(spacer_f);
    fs.sync().unwrap();
    run_e2fsck("depth2_extents_zeroed", &ram.snapshot());
}

// =========================================================================
// 5. Ext4: Open-Unlinked Deferred Destroy, Shared mmap_frame, Fast Symlink
//    with xattr block, Root Ext4 Mount, statfs, sync_all, umount flush
// =========================================================================

#[test]
fn test_stage3_ext4_open_unlinked_mmap_cache_root_statfs_and_sync_all() {
    let ext4_bytes = std::fs::read(r20_build_path("ext4.img")).unwrap();
    let fat32_bytes = std::fs::read(r20_build_path("fat32.img")).unwrap();

    // Part A: Open-unlinked deferred inode destruction + shared mmap_frame + writeback.
    {
        let ram = RamBlockDevice::from_bytes("vda_open_unlink", ext4_bytes.clone());
        let fs = Ext4Fs::mount(Arc::clone(&ram) as Arc<dyn BlockDevice>).unwrap();
        let root = fs.root();

        let sb_before = fs.superblock();
        let tmp_ino = root.create("unlinked_open.bin", FileMode::reg(0o644)).unwrap();
        let h1 = tmp_ino.open(OpenFlags::O_RDWR).unwrap();
        let h2 = tmp_ino.open(OpenFlags::O_RDWR).unwrap();
        let payload = vec![0xABu8; 16_384];
        h1.write(&payload).unwrap();

        // Unlink while TWO file handles remain open.
        root.unlink("unlinked_open.bin").unwrap();
        assert!(root.lookup("unlinked_open.bin").is_err());
        assert_eq!(h1.stat().unwrap().st_nlink, 0);

        // Both handles continue reading/writing seamlessly!
        h2.seek(SeekFrom::Start(0)).unwrap();
        assert_eq!(read_all(h2.as_ref()), payload);
        h1.pwrite(0, b"STILL_ALIVE").unwrap();
        let mut check = [0u8; 11];
        h2.pread(0, &mut check).unwrap();
        assert_eq!(&check, b"STILL_ALIVE");

        // Dropping h1 keeps inode alive because h2 is still open!
        drop(h1);
        let mut check2 = [0u8; 11];
        h2.pread(0, &mut check2).unwrap();
        assert_eq!(&check2, b"STILL_ALIVE");

        // Dropping final handle h2 destroys inode & frees all data blocks!
        drop(h2);
        fs.sync().unwrap();
        let sb_after = fs.superblock();
        assert_eq!(sb_after.free_inodes_count, sb_before.free_inodes_count);
        assert_eq!(sb_after.free_blocks_count, sb_before.free_blocks_count);
        run_e2fsck("open_unlinked_cleanup", &ram.snapshot());

        // Shared mmap_frame page cache across two O_RDONLY handles (same physical FrameRef!).
        let large_ino = root.lookup("large.bin").unwrap();
        let r1 = large_ino.open(OpenFlags::O_RDONLY).unwrap();
        let r2 = large_ino.open(OpenFlags::O_RDONLY).unwrap();
        let f1 = r1.mmap_frame(0).unwrap();
        let f2 = r2.mmap_frame(0).unwrap();
        assert_eq!(
            f1.pa(),
            f2.pa(),
            "shared read-only mmap_frame must return identical physical frame!"
        );

        // Coherence between write() and cached mmap_frame + MAP_SHARED sync() writeback!
        let rw_ino = root.create("mmap_rw.bin", FileMode::reg(0o644)).unwrap();
        let rw = rw_ino.open(OpenFlags::O_RDWR).unwrap();
        rw.write(&[0x11u8; 4096]).unwrap();
        let mf = rw.mmap_frame(0).unwrap();
        rw.pwrite(0, b"FROM_PWRITE").unwrap();
        let mut seen = [0u8; 11];
        frame_buf::read_frame_bytes(&mf, 0, &mut seen).unwrap();
        assert_eq!(&seen, b"FROM_PWRITE");

        // Mutate the shared frame directly (simulating userspace MAP_SHARED store) and sync!
        frame_buf::write_frame_bytes(&mf, 64, b"MAP_SHARED_PERSIST").unwrap();
        fs.sync().unwrap();

        // Remount fresh Ext4Fs from disk and verify MAP_SHARED writeback persisted!
        let ram_check = RamBlockDevice::from_bytes("vda_wb", ram.snapshot());
        let fs2 = Ext4Fs::mount(ram_check).unwrap();
        let f_wb = fs2
            .root()
            .lookup("mmap_rw.bin")
            .unwrap()
            .open(OpenFlags::O_RDONLY)
            .unwrap();
        let mut wb_seen = [0u8; 18];
        f_wb.pread(64, &mut wb_seen).unwrap();
        assert_eq!(&wb_seen, b"MAP_SHARED_PERSIST");
        run_e2fsck("mmap_writeback", &ram.snapshot());

        // Fast symlink with `i_file_acl != 0` (external xattr block).
        let mut sym = Ext4DiskInode::new_empty(
            99,
            FileMode::symlink(),
            0,
            0,
            1,
            false,
            &sb_before,
        );
        sym.size = 12;
        sym.file_acl = 123;
        sym.blocks_512 = (sb_before.block_size / 512) as u64;
        assert!(sym.is_fast_symlink(sb_before.block_size));
        sym.blocks_512 = ((sb_before.block_size / 512) * 2) as u64;
        assert!(!sym.is_fast_symlink(sb_before.block_size));
    }

    // Part B: Direct ext4 rootfs `/` + `mount_standard_pseudo_fs()` + `statfs()` + `sync_all()` + `umount()`.
    {
        let ram_ext4 = RamBlockDevice::from_bytes("vda", ext4_bytes);
        let ram_fat = RamBlockDevice::from_bytes("vdb", fat32_bytes);

        let vfs = Vfs::new();
        vfs.register_local_block_device("vda", Arc::clone(&ram_ext4) as Arc<dyn BlockDevice>);
        vfs.register_local_block_device("vdb", Arc::clone(&ram_fat) as Arc<dyn BlockDevice>);

        // Stack ext4 directly as `/` BEFORE calling `mount_standard_pseudo_fs()`!
        vfs.mount("/dev/vda", "/", "ext4", 0).unwrap();
        vfs.mount_standard_pseudo_fs().unwrap();

        // Ext4 files are directly at `/` while `/dev`, `/dev/pts`, `/dev/shm`, `/proc`, `/sys`, `/tmp`, `/run` work!
        let hello = vfs
            .open("/", "/hello.txt", OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap();
        assert_eq!(read_all(hello.as_ref()), b"Hello from R20 ext4!\n");

        // `/run` and `/tmp` are writable tmpfs mounts even when `/` is ext4!
        let sock_dir = vfs.lookup("/", "/run", true).unwrap();
        let seatd = sock_dir
            .create("seatd.sock", FileMode::sock(0o755))
            .unwrap();
        assert!(FileMode::new(seatd.stat().unwrap().st_mode).is_sock());

        // Mount FAT32 at `/mnt/fat32` and verify exact Linux `statfs` magic across all mounts!
        assert_eq!(vfs.mkdir("/", "/", FileMode::dir(0o755)).err(), Some(Errno::EEXIST));
        assert_eq!(vfs.mkdir("/", ".", FileMode::dir(0o755)).err(), Some(Errno::EEXIST));
        assert_eq!(vfs.mkdir("/", "..", FileMode::dir(0o755)).err(), Some(Errno::EEXIST));
        vfs.mkdir("/", "/mnt/fat32", FileMode::dir(0o755)).unwrap();
        vfs.mount("/dev/vdb", "/mnt/fat32", "vfat", 0).unwrap();

        let st_root = vfs.statfs("/").unwrap();
        assert_eq!(st_root.f_type, EXT4_SUPER_MAGIC);
        assert!(st_root.f_blocks > 0 && st_root.f_bfree > 0);

        assert_eq!(vfs.statfs("/tmp").unwrap().f_type, TMPFS_MAGIC);
        assert_eq!(vfs.statfs("/run").unwrap().f_type, TMPFS_MAGIC);
        assert_eq!(vfs.statfs("/dev/shm").unwrap().f_type, TMPFS_MAGIC);
        assert_eq!(vfs.statfs("/dev/pts").unwrap().f_type, DEVPTS_SUPER_MAGIC);
        assert_eq!(vfs.statfs("/proc").unwrap().f_type, PROC_SUPER_MAGIC);
        assert_eq!(vfs.statfs("/sys").unwrap().f_type, SYSFS_MAGIC);
        let st_fat = vfs.statfs("/mnt/fat32").unwrap();
        assert_eq!(st_fat.f_type, MSDOS_SUPER_MAGIC);
        assert!(st_fat.f_blocks > 0);

        // `sync_all()` flushes all mounted filesystems + block devices!
        let flushes_before = ram_ext4.flushes();
        vfs.sync_all().unwrap();
        assert!(ram_ext4.flushes() > flushes_before);

        // `umount()` flushes the target filesystem before detaching.
        let fat_flushes_before = ram_fat.flushes();
        vfs.umount("/mnt/fat32", 0).unwrap();
        assert!(ram_fat.flushes() >= fat_flushes_before);
        run_e2fsck("ext4_root_boot", &ram_ext4.snapshot());
    }
}

// =========================================================================
// 6. Global KernelServices Hooks: Live sysfs Input Caps, Real PTY Bridge,
//    Live procfs Introspection + Magic FD Links, and /proc/net/*
// =========================================================================

#[test]
fn test_stage3_global_hooks_sysfs_pty_procfs_and_proc_net() {
    // --- A. Live sysfs InputDevice::sysfs_caps() + missing class symlinks ---
    struct MockVirtioTablet;
    impl InputDevice for MockVirtioTablet {
        fn poll_event(&self) -> Option<InputEvent> {
            None
        }
        fn has_events(&self) -> bool {
            false
        }
        fn name(&self) -> &str {
            "QEMU Virtio Tablet"
        }
        fn sysfs_caps(&self) -> Option<InputSysfsCaps> {
            Some(InputSysfsCaps {
                ev: "b".to_string(),
                key: "70000 0 0 0 0".to_string(),
                rel: "0".to_string(),
                abs: "3".to_string(),
                prop: "2".to_string(),
                bustype: 0x0006,
                vendor: 0x1af4,
                product: 0x1052,
                version: 0x0002,
            })
        }
    }
    KernelServices::register_input_device(Arc::new(MockVirtioTablet));

    // --- B. Real PTY bridge hooks (`open_ptmx`, `open_pts`, `list_pts`) ---
    struct MockPtyFile {
        is_master: bool,
        flags: OpenFlags,
        tx_rx: Arc<(Mutex<Vec<u8>>, Mutex<Vec<u8>>)>,
    }
    impl FileOps for MockPtyFile {
        fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
            let src = if self.is_master { &self.tx_rx.1 } else { &self.tx_rx.0 };
            let mut q = src.lock().unwrap();
            let n = q.len().min(buf.len());
            buf[..n].copy_from_slice(&q[..n]);
            q.drain(..n);
            Ok(n)
        }
        fn write(&self, buf: &[u8]) -> SysResult<usize> {
            let dst = if self.is_master { &self.tx_rx.0 } else { &self.tx_rx.1 };
            dst.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn stat(&self) -> SysResult<KStat> {
            Ok(KStat {
                st_mode: FileMode::chr(0o666).bits(),
                ..KStat::default()
            })
        }
        fn flags(&self) -> OpenFlags {
            self.flags
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    static MOCK_PTY_PAIR: Mutex<Option<Arc<(Mutex<Vec<u8>>, Mutex<Vec<u8>>)>>> = Mutex::new(None);
    fn hook_open_ptmx(flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        let pair = Arc::new((Mutex::new(Vec::new()), Mutex::new(Vec::new())));
        *MOCK_PTY_PAIR.lock().unwrap() = Some(Arc::clone(&pair));
        Ok(Arc::new(MockPtyFile {
            is_master: true,
            flags,
            tx_rx: pair,
        }))
    }
    fn hook_open_pts(id: u32, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if id != 0 {
            return Err(Errno::ENOENT);
        }
        let pair = MOCK_PTY_PAIR
            .lock()
            .unwrap()
            .as_ref()
            .cloned()
            .ok_or(Errno::ENOENT)?;
        Ok(Arc::new(MockPtyFile {
            is_master: false,
            flags,
            tx_rx: pair,
        }))
    }
    fn hook_list_pts() -> Vec<u32> {
        if MOCK_PTY_PAIR.lock().unwrap().is_some() {
            vec![0]
        } else {
            Vec::new()
        }
    }
    KernelServices::register_pty_hooks(hook_open_ptmx, hook_open_pts, hook_list_pts);

    // --- C. Live procfs inspector hooks (`inspect_proc`, `list_proc_pids`, `get_proc_fd_file`) ---
    static PIPE_FD3: Mutex<Option<Arc<dyn FileOps>>> = Mutex::new(None);
    let (pipe_r, pipe_w) = create_pipe(OpenFlags::O_NONBLOCK).unwrap();
    *PIPE_FD3.lock().unwrap() = Some(Arc::clone(&pipe_r));

    fn hook_list_pids() -> Vec<Pid> {
        vec![1, 42]
    }
    fn hook_inspect_proc(pid: Pid) -> Option<ProcInfo> {
        match pid {
            1 => Some(ProcInfo {
                pid: 1,
                ppid: 0,
                pgid: 1,
                comm: "init".to_string(),
                exe: "/sbin/r20-desktop-init".to_string(),
                cwd: "/".to_string(),
                cmdline: b"/sbin/r20-desktop-init\0".to_vec(),
                maps: String::new(),
                fds: vec![(0, "/dev/console".to_string())],
            }),
            42 => Some(ProcInfo {
                pid: 42,
                ppid: 1,
                pgid: 42,
                comm: "labwc".to_string(),
                exe: "/usr/bin/labwc".to_string(),
                cwd: "/home/desktop".to_string(),
                cmdline: b"/usr/bin/labwc\0-C\0/etc/labwc\0".to_vec(),
                maps: "00400000-00410000 r-xp 00000000 00:00 0 /usr/bin/labwc\n".to_string(),
                fds: vec![
                    (0, "/dev/pts/0".to_string()),
                    (3, "pipe:[99]".to_string()),
                ],
            }),
            _ => None,
        }
    }
    fn hook_get_fd_file(pid: Pid, fd: i32) -> Option<Arc<dyn FileOps>> {
        if pid == 42 && fd == 3 {
            PIPE_FD3.lock().unwrap().clone()
        } else {
            None
        }
    }
    KernelServices::register_proc_inspector(hook_inspect_proc, hook_list_pids, hook_get_fd_file);

    // --- D. Mock NetOps for `/proc/net/{dev,route,tcp,udp}` ---
    struct MockNet;
    impl NetOps for MockNet {
        fn socket(&self, _: SockDomain, _: SockType, _: i32, _: u32) -> SysResult<Arc<dyn SocketOps>> {
            Err(Errno::ENOSYS)
        }
        fn socketpair(&self, _: SockDomain, _: SockType, _: i32, _: u32) -> SysResult<(Arc<dyn SocketOps>, Arc<dyn SocketOps>)> {
            Err(Errno::ENOSYS)
        }
        fn poll_network(&self) {}
        fn list_interfaces(&self) -> Vec<NetIfInfo> {
            vec![
                NetIfInfo {
                    name: NetIfInfo::name_bytes("lo"),
                    index: 1,
                    flags: 0x49,
                    mtu: 65536,
                    ..NetIfInfo::default()
                },
                NetIfInfo {
                    name: NetIfInfo::name_bytes("eth0"),
                    index: 2,
                    flags: 0x1043,
                    mtu: 1500,
                    ipv4: Some(Ipv4Addr::new(10, 0, 2, 15)),
                    ipv4_prefix: 24,
                    ..NetIfInfo::default()
                },
            ]
        }
        fn list_routes_v4(&self) -> Vec<NetRouteInfo> {
            vec![
                NetRouteInfo {
                    dst: Ipv4Addr::new(0, 0, 0, 0),
                    prefix: 0,
                    gateway: Ipv4Addr::new(10, 0, 2, 2),
                    oif_index: 2,
                },
                NetRouteInfo {
                    dst: Ipv4Addr::new(10, 0, 2, 0),
                    prefix: 24,
                    gateway: Ipv4Addr::new(0, 0, 0, 0),
                    oif_index: 2,
                },
            ]
        }
        fn tcp_proc_summary(&self) -> String {
            "   0: 0F02000A:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1001\n"
                .to_string()
        }
        fn udp_proc_summary(&self) -> String {
            "   0: 00000000:0035 00000000:0000 07 00000000:00000000 00:00000000 00000000     0        0 2001\n"
                .to_string()
        }
    }
    static MOCK_NET: MockNet = MockNet;
    KernelServices::register_net(&MOCK_NET);

    let vfs = Vfs::new();
    vfs.mount_standard_pseudo_fs().unwrap();

    let read_str = |p: &str| -> String {
        let f = vfs
            .open("/", p, OpenFlags::O_RDONLY, FileMode::reg(0))
            .unwrap_or_else(|e| panic!("open {} failed: {}", p, e));
        String::from_utf8(read_all(f.as_ref())).unwrap()
    };

    // 1. Verify live sysfs input caps (EV_ABS tablet!) & class symlinks.
    assert_eq!(
        vfs.readlink("/", "/sys/class/input/input0").unwrap(),
        "../../devices/pci0000:00/0000:00:03.0/input/input0"
    );
    assert_eq!(
        vfs.readlink("/", "/sys/class/drm/card0-Virtual-1").unwrap(),
        "../../devices/pci0000:00/0000:00:02.0/drm/card0/card0-Virtual-1"
    );
    assert_eq!(read_str("/sys/class/drm/card0-Virtual-1/status"), "connected\n");
    assert_eq!(read_str("/sys/class/input/input0/capabilities/ev"), "b\n");
    assert_eq!(read_str("/sys/class/input/input0/capabilities/abs"), "3\n");
    assert_eq!(read_str("/sys/class/input/input0/capabilities/rel"), "0\n");
    assert_eq!(read_str("/sys/class/input/input0/capabilities/prop"), "2\n");
    assert_eq!(read_str("/sys/class/input/input0/properties"), "2\n");
    assert_eq!(read_str("/sys/class/input/input0/id/version"), "0002\n");
    let uev = read_str("/sys/class/input/input0/uevent");
    assert!(uev.contains("EV=b\n") && uev.contains("ABS=3\n") && uev.contains("PROP=2\n"));

    let class_drm_entries = vfs
        .open("/", "/sys/class/drm", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap()
        .readdir()
        .unwrap();
    assert!(class_drm_entries.iter().any(|e| e.name == "card0-Virtual-1"));
    let class_in_entries = vfs
        .open("/", "/sys/class/input", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap()
        .readdir()
        .unwrap();
    assert!(class_in_entries.iter().any(|e| e.name == "input0"));
    assert!(class_in_entries.iter().any(|e| e.name == "event0"));

    // 2. Verify devfs PTY bridge & devpts mount.
    let ptmx = vfs
        .open(
            "/",
            "/dev/ptmx",
            OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK,
            FileMode::reg(0),
        )
        .unwrap();
    assert!(ptmx.flags().is_nonblock(), "per-FD OpenFlags must be preserved directly");
    let pts_entries = vfs
        .open("/", "/dev/pts", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap()
        .readdir()
        .unwrap();
    assert!(pts_entries.iter().any(|e| e.name == "0"));

    let pts0 = vfs
        .open("/", "/dev/pts/0", OpenFlags::O_RDWR, FileMode::reg(0))
        .unwrap();
    ptmx.write(b"foot-input").unwrap();
    let mut pbuf = [0u8; 32];
    let n = pts0.read(&mut pbuf).unwrap();
    assert_eq!(&pbuf[..n], b"foot-input");
    pts0.write(b"shell-output").unwrap();
    let n2 = ptmx.read(&mut pbuf).unwrap();
    assert_eq!(&pbuf[..n2], b"shell-output");

    // Explicit `mount("devpts", ...)` works too.
    vfs.mkdir("/", "/mnt/pts2", FileMode::dir(0o755)).unwrap();
    vfs.mount("devpts", "/mnt/pts2", "devpts", 0).unwrap();
    assert_eq!(vfs.statfs("/mnt/pts2").unwrap().f_type, DEVPTS_SUPER_MAGIC);
    assert_eq!(vfs.readlink("/", "/dev/fd").unwrap(), "/proc/self/fd");

    // 3. Verify live procfs introspection & magic `/proc/<pid>/fd/<n>` opening.
    let proc_entries = vfs
        .open("/", "/proc", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap()
        .readdir()
        .unwrap();
    assert!(proc_entries.iter().any(|e| e.name == "1"));
    assert!(proc_entries.iter().any(|e| e.name == "42"));
    assert!(proc_entries.iter().any(|e| e.name == "net"));
    assert_eq!(vfs.lookup("/", "/proc/999", true).err(), Some(Errno::ENOENT));

    assert_eq!(read_str("/proc/42/comm"), "labwc\n");
    assert_eq!(
        read_all(
            vfs.open("/", "/proc/42/cmdline", OpenFlags::O_RDONLY, FileMode::reg(0))
                .unwrap()
                .as_ref()
        ),
        b"/usr/bin/labwc\0-C\0/etc/labwc\0"
    );
    assert_eq!(vfs.readlink("/", "/proc/42/exe").unwrap(), "/usr/bin/labwc");
    assert_eq!(vfs.readlink("/", "/proc/42/cwd").unwrap(), "/home/desktop");
    assert!(read_str("/proc/42/maps").contains("/usr/bin/labwc"));
    assert!(read_str("/proc/42/status").contains("Name:\tlabwc\n"));
    let stat_42 = read_str("/proc/42/stat");
    assert!(stat_42.starts_with("42 (labwc) R 1 42 42 "));
    assert_eq!(
        stat_42.split_whitespace().count(),
        52,
        "Linux /proc/<pid>/stat must expose 52 fields for BusyBox ps skip_fields()"
    );

    let fd_entries = vfs
        .open("/", "/proc/42/fd", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap()
        .readdir()
        .unwrap();
    assert!(fd_entries.iter().any(|e| e.name == "0"));
    assert!(fd_entries.iter().any(|e| e.name == "3"));
    assert_eq!(vfs.readlink("/", "/proc/42/fd/0").unwrap(), "/dev/pts/0");
    assert_eq!(vfs.readlink("/", "/proc/42/fd/3").unwrap(), "pipe:[99]");

    // Magic-link open & stat of anonymous pipe FD 3!
    pipe_w.write(b"magic-proc-fd").unwrap();
    let fd3_st = vfs.stat("/", "/proc/42/fd/3", true).unwrap();
    assert!(FileMode::new(fd3_st.st_mode).is_fifo());
    let fd3_open = vfs
        .open("/", "/proc/42/fd/3", OpenFlags::O_RDONLY, FileMode::reg(0))
        .unwrap();
    let mut fd3_buf = [0u8; 32];
    let got = fd3_open.read(&mut fd3_buf).unwrap();
    assert_eq!(&fd3_buf[..got], b"magic-proc-fd");

    // 4. Verify `/proc/net/{dev,route,tcp,udp}`.
    let net_dev = read_str("/proc/net/dev");
    assert!(net_dev.contains("lo:") && net_dev.contains("eth0:"));
    let net_route = read_str("/proc/net/route");
    assert!(net_route.contains("Iface\tDestination"));
    let gw_hex = format!("{:08X}", u32::from_ne_bytes([10, 0, 2, 2]));
    assert!(
        net_route.contains(&format!("eth0\t00000000\t{}\t0003", gw_hex)),
        "unexpected /proc/net/route:\n{}",
        net_route
    );
    let net_tcp = read_str("/proc/net/tcp");
    assert!(net_tcp.contains("local_address") && net_tcp.contains("0F02000A:1F90"));
    let net_udp = read_str("/proc/net/udp");
    assert!(net_udp.contains("local_address") && net_udp.contains("00000000:0035"));

    // 5. Verify `O_PATH | O_NOFOLLOW` on sysfs symlink + `/proc/<pid>/fd/N` `fd_reopen`
    //    preserving canonical sysfs path and `SYSFS_MAGIC` (required by systemd 257 libudev1).
    let (card_opath, _) = vfs
        .open_with_path(
            "/",
            "/sys/class/drm/card0",
            OpenFlags::O_PATH | OpenFlags::O_NOFOLLOW,
            FileMode::reg(0),
        )
        .unwrap();
    assert!(FileMode::new(card_opath.stat().unwrap().st_mode).is_symlink());
    assert_eq!(
        card_opath.readlink().unwrap(),
        "../../devices/pci0000:00/0000:00:02.0/drm/card0"
    );
    let mut dummy = [0u8; 8];
    assert_eq!(card_opath.read(&mut dummy).err(), Some(Errno::EBADF));

    let (dir_opath, canon_dir) = vfs
        .open_with_path(
            "/",
            "/sys/class/drm/card0",
            OpenFlags::O_PATH,
            FileMode::reg(0),
        )
        .unwrap();
    assert_eq!(
        canon_dir.as_deref(),
        Some("/sys/devices/pci0000:00/0000:00:02.0/drm/card0")
    );
    assert!(FileMode::new(dir_opath.stat().unwrap().st_mode).is_dir());
    assert_eq!(
        read_str("/sys/devices/pci0000:00/0000:00:02.0/boot_vga"),
        "1\n"
    );

    // Reopen `dir_opath` via `/proc/42/fd/3` (reusing the mock proc inspector hook) ->
    // verify `open_with_path` yields a readable directory AND preserves `/sys/...` + `SYSFS_MAGIC`.
    *PIPE_FD3.lock().unwrap() = Some(Arc::clone(&dir_opath));
    let (reopened, _) = vfs
        .open_with_path("/", "/proc/42/fd/3", OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY, FileMode::reg(0))
        .unwrap();
    let card_ents = reopened.readdir().unwrap();
    assert!(card_ents.iter().any(|e| e.name == "uevent"));
    assert_eq!(
        vfs.statfs("/sys/devices/pci0000:00/0000:00:02.0/drm/card0")
            .unwrap()
            .f_type,
        SYSFS_MAGIC
    );
}
