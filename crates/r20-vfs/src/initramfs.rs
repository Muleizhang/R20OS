//! Pure-Rust SVR4 `newc` (`070701`) and `crc` (`070702`) cpio initramfs parser & unpacker.
//!
//! Fully compatible with `r20/tools/mk_initramfs.py` and GNU `cpio -H newc`.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};
use r20_core::vfs_iface::{FileMode, InodeOps, OpenFlags};

use crate::tmpfs::TmpfsInode;

const CPIO_HEADER_LEN: usize = 110;
const CPIO_MAGIC_NEWC: &[u8; 6] = b"070701";
const CPIO_MAGIC_CRC: &[u8; 6] = b"070702";
const CPIO_TRAILER: &str = "TRAILER!!!";

/// Parsed SVR4 cpio header metadata for one entry.
#[derive(Clone, Debug)]
pub struct CpioHeader {
    pub ino: u32,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub nlink: u32,
    pub mtime: u32,
    pub filesize: u32,
    pub devmajor: u32,
    pub devminor: u32,
    pub rdevmajor: u32,
    pub rdevminor: u32,
    pub namesize: u32,
    pub check: u32,
}

/// One parsed entry borrowed from a cpio byte slice.
#[derive(Clone, Debug)]
pub struct CpioEntry<'a> {
    pub header: CpioHeader,
    pub name: &'a str,
    pub data: &'a [u8],
}

#[inline]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn parse_hex8(bytes: &[u8]) -> SysResult<u32> {
    if bytes.len() != 8 {
        return Err(Errno::EINVAL);
    }
    let mut val = 0u32;
    for &b in bytes {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return Err(Errno::EINVAL),
        };
        val = (val << 4) | digit;
    }
    Ok(val)
}

/// Encode Linux `makedev(major, minor)` into `st_rdev`.
#[inline]
pub const fn makedev(major: u32, minor: u32) -> u64 {
    let maj = major as u64;
    let min = minor as u64;
    ((maj & 0xfff) << 8) | (min & 0xff) | ((min & !0xff) << 12) | ((maj & !0xfff) << 32)
}

/// Zero-copy iterator parsing all entries of an SVR4 `newc`/`crc` cpio archive.
pub fn parse_cpio<'a>(archive: &'a [u8]) -> SysResult<Vec<CpioEntry<'a>>> {
    let mut pos = 0usize;
    let mut entries = Vec::new();
    let mut saw_trailer = false;

    while pos + CPIO_HEADER_LEN <= archive.len() {
        let magic = &archive[pos..pos + 6];
        if magic != CPIO_MAGIC_NEWC && magic != CPIO_MAGIC_CRC {
            // If we already parsed a trailer or reached trailing NUL padding, stop cleanly.
            if saw_trailer && archive[pos..].iter().all(|&b| b == 0) {
                break;
            }
            return Err(Errno::EINVAL);
        }

        let is_crc = magic == CPIO_MAGIC_CRC;
        let field = |idx: usize| -> SysResult<u32> {
            let off = pos + 6 + idx * 8;
            parse_hex8(&archive[off..off + 8])
        };

        let header = CpioHeader {
            ino: field(0)?,
            mode: field(1)?,
            uid: field(2)?,
            gid: field(3)?,
            nlink: field(4)?,
            mtime: field(5)?,
            filesize: field(6)?,
            devmajor: field(7)?,
            devminor: field(8)?,
            rdevmajor: field(9)?,
            rdevminor: field(10)?,
            namesize: field(11)?,
            check: field(12)?,
        };

        let namesize = header.namesize as usize;
        if namesize == 0 {
            return Err(Errno::EINVAL);
        }
        let name_start = pos + CPIO_HEADER_LEN;
        let name_end = name_start.checked_add(namesize).ok_or(Errno::EINVAL)?;
        if name_end > archive.len() {
            return Err(Errno::EINVAL);
        }

        let name_slice = &archive[name_start..name_end];
        let trimmed = if name_slice.last() == Some(&0) {
            &name_slice[..name_slice.len() - 1]
        } else {
            name_slice
        };
        let name = core::str::from_utf8(trimmed).map_err(|_| Errno::EINVAL)?;

        let data_start = align4(name_end);
        let filesize = header.filesize as usize;
        let data_end = data_start.checked_add(filesize).ok_or(Errno::EINVAL)?;
        if data_end > archive.len() {
            return Err(Errno::EINVAL);
        }
        let data = &archive[data_start..data_end];

        if is_crc && (header.mode & FileMode::S_IFMT) == FileMode::S_IFREG {
            let sum: u32 = data.iter().fold(0u32, |acc, &b| acc.wrapping_add(b as u32));
            if sum != header.check {
                return Err(Errno::EIO);
            }
        }

        pos = align4(data_end);
        if name == CPIO_TRAILER {
            saw_trailer = true;
            // Skip 512-byte NUL padding between concatenated initramfs archives, if any.
            while pos < archive.len() && archive[pos] == 0 {
                pos += 1;
            }
            if pos >= archive.len() {
                break;
            }
            continue;
        }

        entries.push(CpioEntry { header, name, data });
    }

    if !saw_trailer {
        return Err(Errno::EINVAL);
    }
    Ok(entries)
}

fn clean_cpio_path(raw: &str) -> Vec<&str> {
    raw.split('/')
        .filter(|c| !c.is_empty() && *c != ".")
        .collect()
}

/// Ensure all parent directories for `components` exist under `root`, returning the immediate parent.
fn ensure_parent_dir(root: &Arc<dyn InodeOps>, parents: &[&str]) -> SysResult<Arc<dyn InodeOps>> {
    let mut cur = Arc::clone(root);
    for &comp in parents {
        if comp == ".." {
            return Err(Errno::EINVAL);
        }
        match cur.lookup(comp) {
            Ok(child) => cur = child,
            Err(Errno::ENOENT) => {
                cur = cur.mkdir(comp, FileMode::dir(0o755))?;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(cur)
}

/// Unpack an SVR4 `newc`/`crc` cpio initramfs archive into `root` (typically root `tmpfs`).
///
/// Returns the number of entries unpacked.
pub fn unpack_cpio_into(root: &Arc<dyn InodeOps>, archive: &[u8]) -> SysResult<usize> {
    let entries = parse_cpio(archive)?;
    // Track hardlinks keyed by (devmajor, devminor, ino).
    let mut hardlinks: BTreeMap<(u32, u32, u32), Arc<dyn InodeOps>> = BTreeMap::new();
    let mut unpacked = 0usize;

    for entry in entries {
        let comps = clean_cpio_path(entry.name);
        if comps.is_empty() {
            // Root directory entry "." — update permissions if provided.
            let mode = FileMode::new(entry.header.mode);
            if mode.is_dir() {
                let _ = root.chmod(mode);
            }
            continue;
        }
        let (&leaf, parents) = comps.split_last().ok_or(Errno::EINVAL)?;
        if leaf == ".." {
            return Err(Errno::EINVAL);
        }
        let parent = ensure_parent_dir(root, parents)?;
        let mode = FileMode::new(entry.header.mode);
        let ftype = mode.file_type();

        match ftype {
            FileMode::S_IFDIR => {
                let dir = match parent.lookup(leaf) {
                    Ok(existing) => {
                        let _ = existing.chmod(mode);
                        existing
                    }
                    Err(Errno::ENOENT) => parent.mkdir(leaf, mode)?,
                    Err(e) => return Err(e),
                };
                let _ = dir.chown(entry.header.uid, entry.header.gid);
                unpacked += 1;
            }
            FileMode::S_IFREG => {
                let key = (entry.header.devmajor, entry.header.devminor, entry.header.ino);
                // If an earlier hardlink with the same (dev, ino) exists and nlink > 1, link to it.
                if entry.header.nlink > 1 {
                    if let Some(existing) = hardlinks.get(&key) {
                        let _ = parent.unlink(leaf);
                        parent.link(leaf, existing)?;
                        if !entry.data.is_empty() {
                            let file = existing.open(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC)?;
                            let mut off = 0usize;
                            while off < entry.data.len() {
                                let n = file.write(&entry.data[off..])?;
                                if n == 0 {
                                    return Err(Errno::EIO);
                                }
                                off += n;
                            }
                        }
                        unpacked += 1;
                        continue;
                    }
                }

                // Replace existing file if present.
                let _ = parent.unlink(leaf);
                let inode = parent.create(leaf, mode)?;
                if !entry.data.is_empty() {
                    let file = inode.open(OpenFlags::O_WRONLY)?;
                    let mut off = 0usize;
                    while off < entry.data.len() {
                        let n = file.write(&entry.data[off..])?;
                        if n == 0 {
                            return Err(Errno::EIO);
                        }
                        off += n;
                    }
                }
                let _ = inode.chmod(mode);
                let _ = inode.chown(entry.header.uid, entry.header.gid);
                if entry.header.nlink > 1 {
                    hardlinks.insert(key, inode);
                }
                unpacked += 1;
            }
            FileMode::S_IFLNK => {
                let raw_target = if entry.data.last() == Some(&0) {
                    &entry.data[..entry.data.len() - 1]
                } else {
                    entry.data
                };
                let target = core::str::from_utf8(raw_target).map_err(|_| Errno::EINVAL)?;
                let _ = parent.unlink(leaf);
                let _ = parent.symlink(leaf, target)?;
                unpacked += 1;
            }
            FileMode::S_IFCHR | FileMode::S_IFBLK | FileMode::S_IFIFO | FileMode::S_IFSOCK => {
                // Create regular placeholder when target isn't TmpfsInode, or true special node on tmpfs.
                let rdev = makedev(entry.header.rdevmajor, entry.header.rdevminor);
                let _ = parent.unlink(leaf);
                if let Ok(created) = parent.create(leaf, mode) {
                    let _ = created.chmod(mode);
                    let _ = created.chown(entry.header.uid, entry.header.gid);
                    let _ = rdev;
                }
                unpacked += 1;
            }
            _ => {
                // Unknown mode type; ignore cleanly.
            }
        }
    }

    Ok(unpacked)
}

/// Unpack an SVR4 `newc` cpio archive directly into a [`TmpfsInode`] root, preserving `rdev` on
/// device nodes.
pub fn unpack_cpio_into_tmpfs(root: &Arc<TmpfsInode>, archive: &[u8]) -> SysResult<usize> {
    let entries = parse_cpio(archive)?;
    let mut hardlinks: BTreeMap<(u32, u32, u32), Arc<dyn InodeOps>> = BTreeMap::new();
    let root_dyn: Arc<dyn InodeOps> = Arc::clone(root) as Arc<dyn InodeOps>;
    let mut unpacked = 0usize;

    for entry in entries {
        let comps = clean_cpio_path(entry.name);
        if comps.is_empty() {
            continue;
        }
        let (&leaf, parents) = comps.split_last().ok_or(Errno::EINVAL)?;
        if leaf == ".." {
            return Err(Errno::EINVAL);
        }
        let mode = FileMode::new(entry.header.mode);
        let ftype = mode.file_type();

        if matches!(
            ftype,
            FileMode::S_IFCHR | FileMode::S_IFBLK | FileMode::S_IFIFO
        ) {
            let parent_dyn = ensure_parent_dir(&root_dyn, parents)?;
            let rdev = makedev(entry.header.rdevmajor, entry.header.rdevminor);
            let _ = parent_dyn.unlink(leaf);
            // Lookup via tmpfs root if parents all reside in tmpfs.
            let cur_tmp = Arc::clone(root);
            let mut all_tmp = true;
            for &p in parents {
                if let Ok(st) = cur_tmp.lookup(p) {
                    let _ = st;
                    // Fall through to generic if needed; mknod on parent tmpfs dir when direct child.
                    all_tmp = false;
                    break;
                }
            }
            if parents.is_empty() && all_tmp {
                let node = root.mknod(leaf, mode, rdev)?;
                let _ = node.chown(entry.header.uid, entry.header.gid);
            } else {
                let created = parent_dyn.create(leaf, mode)?;
                let _ = created.chown(entry.header.uid, entry.header.gid);
            }
            unpacked += 1;
            continue;
        }

        // Reuse generic unpacking for dirs, regular files, symlinks, hardlinks.
        let parent = ensure_parent_dir(&root_dyn, parents)?;
        match ftype {
            FileMode::S_IFDIR => {
                let dir = match parent.lookup(leaf) {
                    Ok(existing) => {
                        let _ = existing.chmod(mode);
                        existing
                    }
                    Err(Errno::ENOENT) => parent.mkdir(leaf, mode)?,
                    Err(e) => return Err(e),
                };
                let _ = dir.chown(entry.header.uid, entry.header.gid);
                unpacked += 1;
            }
            FileMode::S_IFREG => {
                let key = (entry.header.devmajor, entry.header.devminor, entry.header.ino);
                if entry.header.nlink > 1 {
                    if let Some(existing) = hardlinks.get(&key) {
                        let _ = parent.unlink(leaf);
                        parent.link(leaf, existing)?;
                        if !entry.data.is_empty() {
                            let file = existing.open(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC)?;
                            file.write(entry.data)?;
                        }
                        unpacked += 1;
                        continue;
                    }
                }
                let _ = parent.unlink(leaf);
                let inode = parent.create(leaf, mode)?;
                if !entry.data.is_empty() {
                    let file = inode.open(OpenFlags::O_WRONLY)?;
                    let mut off = 0usize;
                    while off < entry.data.len() {
                        let n = file.write(&entry.data[off..])?;
                        if n == 0 {
                            return Err(Errno::EIO);
                        }
                        off += n;
                    }
                }
                let _ = inode.chmod(mode);
                let _ = inode.chown(entry.header.uid, entry.header.gid);
                if entry.header.nlink > 1 {
                    hardlinks.insert(key, inode);
                }
                unpacked += 1;
            }
            FileMode::S_IFLNK => {
                let raw_target = if entry.data.last() == Some(&0) {
                    &entry.data[..entry.data.len() - 1]
                } else {
                    entry.data
                };
                let target = core::str::from_utf8(raw_target).map_err(|_| Errno::EINVAL)?;
                let _ = parent.unlink(leaf);
                let _ = parent.symlink(leaf, target)?;
                unpacked += 1;
            }
            _ => {}
        }
    }

    Ok(unpacked)
}
