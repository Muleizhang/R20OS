//! Ext4 linear and HTree (`dir_index`) directory lookup, enumeration, entry insertion,
//! deletion, replacement, and directory block tail CRC32C consistency.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};
use r20_core::vfs_iface::{
    Dirent, FileMode, DT_BLK, DT_CHR, DT_DIR, DT_FIFO, DT_LNK, DT_REG, DT_SOCK, DT_UNKNOWN,
};

use super::checksum::dir_block_checksum;
use super::extent::{insert_extent_block, lookup_block, lookup_extent_run_ro};
use super::inode::{Ext4DiskInode, EXT4_INDEX_FL};
use super::superblock::{
    read_u16_le, read_u32_le, write_u16_le, write_u32_le, EXT2_FLAGS_UNSIGNED_HASH,
};
use super::Ext4Core;

// Ext4 on-disk `file_type` codes
pub const EXT4_FT_UNKNOWN: u8 = 0;
pub const EXT4_FT_REG_FILE: u8 = 1;
pub const EXT4_FT_DIR: u8 = 2;
pub const EXT4_FT_CHRDEV: u8 = 3;
pub const EXT4_FT_BLKDEV: u8 = 4;
pub const EXT4_FT_FIFO: u8 = 5;
pub const EXT4_FT_SOCK: u8 = 6;
pub const EXT4_FT_SYMLINK: u8 = 7;
pub const EXT4_FT_DIR_CSUM: u8 = 0xDE;

// HTree hash version constants
const DX_HASH_LEGACY: u8 = 0;
const DX_HASH_HALF_MD4: u8 = 1;
const DX_HASH_TEA: u8 = 2;
const DX_HASH_LEGACY_UNSIGNED: u8 = 3;
const DX_HASH_HALF_MD4_UNSIGNED: u8 = 4;
const DX_HASH_TEA_UNSIGNED: u8 = 5;

#[inline]
pub fn mode_to_ext4_ft(mode: FileMode) -> u8 {
    match mode.file_type() {
        FileMode::S_IFREG => EXT4_FT_REG_FILE,
        FileMode::S_IFDIR => EXT4_FT_DIR,
        FileMode::S_IFCHR => EXT4_FT_CHRDEV,
        FileMode::S_IFBLK => EXT4_FT_BLKDEV,
        FileMode::S_IFIFO => EXT4_FT_FIFO,
        FileMode::S_IFSOCK => EXT4_FT_SOCK,
        FileMode::S_IFLNK => EXT4_FT_SYMLINK,
        _ => EXT4_FT_UNKNOWN,
    }
}

#[inline]
pub fn ext4_ft_to_dt(ft: u8) -> u8 {
    match ft {
        EXT4_FT_REG_FILE => DT_REG,
        EXT4_FT_DIR => DT_DIR,
        EXT4_FT_CHRDEV => DT_CHR,
        EXT4_FT_BLKDEV => DT_BLK,
        EXT4_FT_FIFO => DT_FIFO,
        EXT4_FT_SOCK => DT_SOCK,
        EXT4_FT_SYMLINK => DT_LNK,
        _ => DT_UNKNOWN,
    }
}

#[inline]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Minimum on-disk record length for a directory entry with `name_len` bytes.
#[inline]
fn entry_rec_len(name_len: usize) -> usize {
    align4(8 + name_len)
}

#[inline]
fn is_dir_tail(buf: &[u8], off: usize) -> bool {
    if off + 12 != buf.len() {
        return false;
    }
    let ino = read_u32_le(buf, off);
    let rec_len = read_u16_le(buf, off + 4);
    let name_len = buf[off + 6];
    let ft = buf[off + 7];
    ino == 0 && rec_len == 12 && name_len == 0 && ft == EXT4_FT_DIR_CSUM
}

/// Write the 12-byte `ext4_dir_entry_tail` header sentinel without computing CRC32C yet
/// (CRC32C is computed once per dirty directory block in `Ext4Core::flush_ordered()`).
#[inline]
pub fn prepare_dir_tail_slot(has_metadata_csum: bool, blk: &mut [u8]) {
    if !has_metadata_csum || blk.len() < 12 {
        return;
    }
    let tail_off = blk.len() - 12;
    write_u32_le(blk, tail_off, 0);
    write_u16_le(blk, tail_off + 4, 12);
    blk[tail_off + 6] = 0;
    blk[tail_off + 7] = EXT4_FT_DIR_CSUM;
}

/// Write/update the 12-byte `ext4_dir_entry_tail` checksum at the end of a linear dir block.
pub fn stamp_dir_tail(core: &Ext4Core, dir_inode: &Ext4DiskInode, blk: &mut [u8]) {
    if !core.sb.has_metadata_csum() || blk.len() < 12 {
        return;
    }
    let tail_off = blk.len() - 12;
    prepare_dir_tail_slot(true, blk);
    let csum = dir_block_checksum(core.sb.csum_seed, dir_inode.ino, dir_inode.generation, blk);
    write_u32_le(blk, tail_off + 8, csum);
}

/// Stamp the 12-byte `ext4_dir_entry_tail` CRC32C using explicit `(csum_seed, ino, generation)`.
pub fn stamp_dir_tail_raw(csum_seed: u32, ino: u32, generation: u32, blk: &mut [u8]) {
    if blk.len() < 12 {
        return;
    }
    let tail_off = blk.len() - 12;
    prepare_dir_tail_slot(true, blk);
    let csum = dir_block_checksum(csum_seed, ino, generation, blk);
    write_u32_le(blk, tail_off + 8, csum);
}

// --- HTree directory hashing (Linux `ext4fs_dirhash`) ---

fn str2hashbuf(msg: &[u8], signed: bool, buf: &mut [u32; 8]) {
    let pad = (msg.len() as u32) | ((msg.len() as u32) << 8);
    let pad = pad | (pad << 16);
    let mut val = pad;
    let mut idx = 0usize;
    let mut i = 0usize;
    for &b in msg {
        let ch = if signed { (b as i8) as i32 as u32 } else { b as u32 };
        val = ch.wrapping_add(val << 8);
        i += 1;
        if (i & 3) == 0 {
            if idx < buf.len() {
                buf[idx] = val;
                idx += 1;
            }
            val = pad;
        }
    }
    if (i & 3) != 0 && idx < buf.len() {
        buf[idx] = val;
        idx += 1;
    }
    while idx < buf.len() {
        buf[idx] = pad;
        idx += 1;
    }
}

fn half_md4_transform(buf: &mut [u32; 4], input: &[u32; 8]) {
    let mut a = buf[0];
    let mut b = buf[1];
    let mut c = buf[2];
    let mut d = buf[3];

    // Round 1: F(x, y, z) = z ^ (x & (y ^ z))
    macro_rules! r1 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $k:expr, $s:expr) => {
            $a = $a
                .wrapping_add($d ^ ($b & ($c ^ $d)))
                .wrapping_add(input[$k]);
            $a = $a.rotate_left($s);
        };
    }
    r1!(a, b, c, d, 0, 3);
    r1!(d, a, b, c, 1, 7);
    r1!(c, d, a, b, 2, 11);
    r1!(b, c, d, a, 3, 19);
    r1!(a, b, c, d, 4, 3);
    r1!(d, a, b, c, 5, 7);
    r1!(c, d, a, b, 6, 11);
    r1!(b, c, d, a, 7, 19);

    // Round 2: G(x, y, z) = (x & y) + ((x ^ y) & z)
    const K2: u32 = 0x5A82_7999;
    macro_rules! r2 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $k:expr, $s:expr) => {
            $a = $a
                .wrapping_add(($b & $c).wrapping_add(($b ^ $c) & $d))
                .wrapping_add(input[$k])
                .wrapping_add(K2);
            $a = $a.rotate_left($s);
        };
    }
    r2!(a, b, c, d, 1, 3);
    r2!(d, a, b, c, 3, 5);
    r2!(c, d, a, b, 5, 9);
    r2!(b, c, d, a, 7, 13);
    r2!(a, b, c, d, 0, 3);
    r2!(d, a, b, c, 2, 5);
    r2!(c, d, a, b, 4, 9);
    r2!(b, c, d, a, 6, 13);

    // Round 3: H(x, y, z) = x ^ y ^ z
    const K3: u32 = 0x6ED9_EBA1;
    macro_rules! r3 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $k:expr, $s:expr) => {
            $a = $a
                .wrapping_add($b ^ $c ^ $d)
                .wrapping_add(input[$k])
                .wrapping_add(K3);
            $a = $a.rotate_left($s);
        };
    }
    r3!(a, b, c, d, 3, 3);
    r3!(d, a, b, c, 7, 9);
    r3!(c, d, a, b, 2, 11);
    r3!(b, c, d, a, 6, 15);
    r3!(a, b, c, d, 1, 3);
    r3!(d, a, b, c, 5, 9);
    r3!(c, d, a, b, 0, 11);
    r3!(b, c, d, a, 4, 15);

    buf[0] = buf[0].wrapping_add(a);
    buf[1] = buf[1].wrapping_add(b);
    buf[2] = buf[2].wrapping_add(c);
    buf[3] = buf[3].wrapping_add(d);
}

fn tea_transform(buf: &mut [u32; 4], input: &[u32; 4]) {
    let mut b0 = buf[0];
    let mut b1 = buf[1];
    let mut sum = 0u32;
    const DELTA: u32 = 0x9E37_79B9;
    for _ in 0..16 {
        sum = sum.wrapping_add(DELTA);
        b0 = b0.wrapping_add(
            ((b1 << 4).wrapping_add(input[0]))
                ^ (b1.wrapping_add(sum))
                ^ ((b1 >> 5).wrapping_add(input[1])),
        );
        b1 = b1.wrapping_add(
            ((b0 << 4).wrapping_add(input[2]))
                ^ (b0.wrapping_add(sum))
                ^ ((b0 >> 5).wrapping_add(input[3])),
        );
    }
    buf[0] = buf[0].wrapping_add(b0);
    buf[1] = buf[1].wrapping_add(b1);
}

/// Compute ext4 HTree directory major hash (LSB cleared, matching Linux `ext4fs_dirhash`).
pub fn dx_hash(version: u8, name: &[u8], seed: &[u32; 4], sb_flags: u32) -> u32 {
    let mut buf = [0x6745_2301u32, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476];
    if seed != &[0, 0, 0, 0] {
        buf = *seed;
    }

    let default_signed = (sb_flags & EXT2_FLAGS_UNSIGNED_HASH) == 0;
    let hash = match version {
        DX_HASH_LEGACY | DX_HASH_LEGACY_UNSIGNED => {
            let signed = if version == DX_HASH_LEGACY_UNSIGNED {
                false
            } else {
                default_signed
            };
            let mut h0 = 0x12A3_FE2Du32;
            let mut h1 = 0x37AB_E8F9u32;
            for &b in name {
                let c = if signed { (b as i8) as i32 as u32 } else { b as u32 };
                let next = h1.wrapping_add(h0 ^ (c.wrapping_mul(715_2373)));
                let next = if (next & 0x8000_0000) != 0 {
                    next.wrapping_sub(0x7FFF_FFFF)
                } else {
                    next
                };
                h1 = h0;
                h0 = next;
            }
            h0 << 1
        }
        DX_HASH_HALF_MD4 | DX_HASH_HALF_MD4_UNSIGNED => {
            let signed = if version == DX_HASH_HALF_MD4_UNSIGNED {
                false
            } else {
                default_signed
            };
            let mut pos = 0usize;
            while pos < name.len() {
                let end = (pos + 32).min(name.len());
                let mut input = [0u32; 8];
                str2hashbuf(&name[pos..end], signed, &mut input);
                half_md4_transform(&mut buf, &input);
                pos = end;
            }
            buf[1]
        }
        DX_HASH_TEA | DX_HASH_TEA_UNSIGNED => {
            let signed = if version == DX_HASH_TEA_UNSIGNED {
                false
            } else {
                default_signed
            };
            let mut pos = 0usize;
            while pos < name.len() {
                let end = (pos + 16).min(name.len());
                let mut tmp = [0u32; 8];
                str2hashbuf(&name[pos..end], signed, &mut tmp);
                let input = [tmp[0], tmp[1], tmp[2], tmp[3]];
                tea_transform(&mut buf, &input);
                pos = end;
            }
            buf[0]
        }
        _ => 0,
    };

    hash & !1u32
}

/// Search a single linear directory block for `target_name`.
fn search_dir_block(blk: &[u8], target_name: &str) -> Option<u32> {
    let mut off = 0usize;
    while off + 8 <= blk.len() {
        if is_dir_tail(blk, off) {
            break;
        }
        let ino = read_u32_le(blk, off);
        let rec_len = read_u16_le(blk, off + 4) as usize;
        let name_len = blk[off + 6] as usize;
        if rec_len < 8 || off + rec_len > blk.len() {
            break;
        }
        if ino != 0 && off + 8 + name_len <= off + rec_len {
            if &blk[off + 8..off + 8 + name_len] == target_name.as_bytes() {
                return Some(ino);
            }
        }
        off += rec_len;
    }
    None
}

/// Binary search a `dx_entry` table starting at `entries_off` (entry 0 holds `(limit, count)` at
/// bytes `0..4` and `block0` at bytes `4..8`; entries `1..count` hold `(hash, block)`).
fn dx_search_entries(blk: &[u8], entries_off: usize, target_hash: u32) -> SysResult<Vec<(u32, u32)>> {
    if entries_off + 8 > blk.len() {
        return Err(Errno::EIO);
    }
    let limit = read_u16_le(blk, entries_off) as usize;
    let count = read_u16_le(blk, entries_off + 2) as usize;
    if count == 0 || count > limit || entries_off + count * 8 > blk.len() {
        return Err(Errno::EIO);
    }
    let block0 = read_u32_le(blk, entries_off + 4) & 0x00FF_FFFF;

    // Binary search entries 1..count for largest hash <= target_hash.
    let mut lo = 1usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let h = read_u32_le(blk, entries_off + mid * 8);
        if h <= target_hash {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let start_idx = lo - 1;
    let mut candidates = Vec::new();
    let first_blk = if start_idx == 0 {
        block0
    } else {
        read_u32_le(blk, entries_off + start_idx * 8 + 4) & 0x00FF_FFFF
    };
    candidates.push((0, first_blk));

    // Include continuation blocks if subsequent entries have hash-collision bit (LSB == 1).
    let mut idx = start_idx + 1;
    while idx < count {
        let next_h = read_u32_le(blk, entries_off + idx * 8);
        if (next_h & 1) == 0 && next_h > target_hash {
            break;
        }
        let next_blk = read_u32_le(blk, entries_off + idx * 8 + 4) & 0x00FF_FFFF;
        candidates.push((next_h, next_blk));
        idx += 1;
    }
    Ok(candidates)
}

/// Shared-read (`&Ext4Core`) directory lookup using only already-cached blocks (`None` on miss).
pub fn dir_lookup_ro(
    core: &Ext4Core,
    dir_inode: &Ext4DiskInode,
    name: &str,
) -> Option<SysResult<u32>> {
    if !dir_inode.is_dir() {
        return Some(Err(Errno::ENOTDIR));
    }
    if dir_inode.is_htree_dir() && name != "." && name != ".." {
        match dir_lookup_htree_ro(core, dir_inode, name) {
            Some(Ok(Some(ino))) => return Some(Ok(ino)),
            None => return None,
            Some(Ok(None)) | Some(Err(_)) => {}
        }
    }
    let bs = core.sb.block_size as u64;
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    for lb in 0..num_blocks {
        let phys_opt = match lookup_extent_run_ro(core, dir_inode, lb, 1)? {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        if let Some((phys, _, unwritten)) = phys_opt {
            if unwritten {
                continue;
            }
            let blk = core.peek_block_slice(phys)?;
            if let Some(ino) = search_dir_block(blk, name) {
                return Some(Ok(ino));
            }
        }
    }
    Some(Err(Errno::ENOENT))
}

fn dx_lookup_level_ro(
    core: &Ext4Core,
    dir_inode: &Ext4DiskInode,
    node_blk: &[u8],
    entries_off: usize,
    indirect_levels: u8,
    target_hash: u32,
    name: &str,
) -> Option<SysResult<Option<u32>>> {
    let entries = match dx_search_entries(node_blk, entries_off, target_hash) {
        Ok(e) => e,
        Err(e) => return Some(Err(e)),
    };
    for &(_, blk_num) in &entries {
        let phys_opt = match lookup_extent_run_ro(core, dir_inode, blk_num, 1)? {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        if let Some((phys, _, false)) = phys_opt {
            let blk = core.peek_block_slice(phys)?;
            if indirect_levels == 0 {
                if let Some(ino) = search_dir_block(blk, name) {
                    return Some(Ok(Some(ino)));
                }
            } else {
                match dx_lookup_level_ro(
                    core,
                    dir_inode,
                    blk,
                    8,
                    indirect_levels - 1,
                    target_hash,
                    name,
                )? {
                    Ok(Some(ino)) => return Some(Ok(Some(ino))),
                    Ok(None) => {}
                    Err(e) => return Some(Err(e)),
                }
            }
        }
    }
    Some(Ok(None))
}

fn dir_lookup_htree_ro(
    core: &Ext4Core,
    dir_inode: &Ext4DiskInode,
    name: &str,
) -> Option<SysResult<Option<u32>>> {
    let (root_phys, _, _) = match lookup_extent_run_ro(core, dir_inode, 0, 1)? {
        Ok(Some(v)) => v,
        Ok(None) => return Some(Ok(None)),
        Err(e) => return Some(Err(e)),
    };
    let root_blk = core.peek_block_slice(root_phys)?;
    if root_blk.len() < 40 {
        return Some(Ok(None));
    }
    let hash_version = root_blk[24 + 4];
    let info_len = root_blk[24 + 5] as usize;
    let indirect_levels = root_blk[24 + 6];
    if info_len != 8 || indirect_levels > 2 {
        return Some(Ok(None));
    }
    let h = dx_hash(hash_version, name.as_bytes(), &core.sb.hash_seed, core.sb.s_flags);
    dx_lookup_level_ro(core, dir_inode, root_blk, 24 + info_len, indirect_levels, h, name)
}

/// Look up `name` in directory `dir_inode` using HTree when `EXT4_INDEX_FL` is set, with clean
/// linear scan fallback.
pub fn dir_lookup(core: &mut Ext4Core, dir_inode: &Ext4DiskInode, name: &str) -> SysResult<u32> {
    if !dir_inode.is_dir() {
        return Err(Errno::ENOTDIR);
    }

    if dir_inode.is_htree_dir() && name != "." && name != ".." {
        if let Ok(Some(ino)) = dir_lookup_htree(core, dir_inode, name) {
            return Ok(ino);
        }
    }

    // Linear scan across all directory blocks.
    let bs = core.sb.block_size as u64;
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    for lb in 0..num_blocks {
        if let Some((phys, unwritten)) = lookup_block(core, dir_inode, lb)? {
            if unwritten {
                continue;
            }
            let blk = core.read_block_shared(phys)?;
            if let Some(ino) = search_dir_block(&blk, name) {
                return Ok(ino);
            }
        }
    }
    Err(Errno::ENOENT)
}

fn dx_lookup_level(
    core: &mut Ext4Core,
    dir_inode: &Ext4DiskInode,
    node_blk: &[u8],
    entries_off: usize,
    indirect_levels: u8,
    target_hash: u32,
    name: &str,
) -> SysResult<Option<u32>> {
    let entries = dx_search_entries(node_blk, entries_off, target_hash)?;
    for &(_, blk_num) in &entries {
        if indirect_levels == 0 {
            if let Some((phys, false)) = lookup_block(core, dir_inode, blk_num)? {
                let leaf = core.read_block_shared(phys)?;
                if let Some(ino) = search_dir_block(&leaf, name) {
                    return Ok(Some(ino));
                }
            }
        } else if let Some((node_phys, false)) = lookup_block(core, dir_inode, blk_num)? {
            let child_blk = core.read_block_shared(node_phys)?;
            if let Some(ino) = dx_lookup_level(
                core,
                dir_inode,
                &child_blk,
                8,
                indirect_levels - 1,
                target_hash,
                name,
            )? {
                return Ok(Some(ino));
            }
        }
    }
    Ok(None)
}

fn dir_lookup_htree(
    core: &mut Ext4Core,
    dir_inode: &Ext4DiskInode,
    name: &str,
) -> SysResult<Option<u32>> {
    let (root_phys, _) = match lookup_block(core, dir_inode, 0)? {
        Some(p) => p,
        None => return Ok(None),
    };
    let root_blk = core.read_block_shared(root_phys)?;
    if root_blk.len() < 40 {
        return Ok(None);
    }
    // `dx_root_info` starts at offset 24 (after 12B "." and 12B "..").
    let hash_version = root_blk[24 + 4];
    let info_len = root_blk[24 + 5] as usize;
    let indirect_levels = root_blk[24 + 6];
    if info_len != 8 || indirect_levels > 2 {
        return Ok(None);
    }

    let h = dx_hash(hash_version, name.as_bytes(), &core.sb.hash_seed, core.sb.s_flags);
    let entries_off = 24 + info_len;
    dx_lookup_level(core, dir_inode, &root_blk, entries_off, indirect_levels, h, name)
}

/// Enumerate all entries of `dir_inode`.
pub fn dir_readdir(core: &mut Ext4Core, dir_inode: &Ext4DiskInode) -> SysResult<Vec<Dirent>> {
    if !dir_inode.is_dir() {
        return Err(Errno::ENOTDIR);
    }
    let bs = core.sb.block_size as u64;
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    let mut out = Vec::new();
    let has_ft = core.sb.has_filetype();

    for lb in 0..num_blocks {
        if let Some((phys, unwritten)) = lookup_block(core, dir_inode, lb)? {
            if unwritten {
                continue;
            }
            let blk = core.read_block_shared(phys)?;
            let mut off = 0usize;
            while off + 8 <= blk.len() {
                if is_dir_tail(&blk, off) {
                    break;
                }
                let ino = read_u32_le(&blk, off);
                let rec_len = read_u16_le(&blk, off + 4) as usize;
                let name_len = blk[off + 6] as usize;
                let ft = if has_ft { blk[off + 7] } else { EXT4_FT_UNKNOWN };
                if rec_len < 8 || off + rec_len > blk.len() {
                    break;
                }
                if ino != 0 && off + 8 + name_len <= off + rec_len {
                    let name = String::from_utf8_lossy(&blk[off + 8..off + 8 + name_len])
                        .into_owned();
                    out.push(Dirent {
                        ino: ino as u64,
                        file_type: ext4_ft_to_dt(ft),
                        name,
                    });
                }
                off += rec_len;
            }
        }
    }
    Ok(out)
}

/// Encode one `struct linux_dirent64` record directly into `out[pos..]`.
#[inline]
fn encode_linux_dirent64(
    out: &mut [u8],
    pos: &mut usize,
    ino: u64,
    d_off: i64,
    d_type: u8,
    name: &[u8],
) -> bool {
    let raw_len = 19usize.saturating_add(name.len()).saturating_add(1);
    let reclen = (raw_len + 7) & !7;
    if reclen > u16::MAX as usize || *pos + reclen > out.len() {
        return false;
    }
    let p = *pos;
    out[p..p + 8].copy_from_slice(&ino.to_le_bytes());
    out[p + 8..p + 16].copy_from_slice(&d_off.to_le_bytes());
    out[p + 16..p + 18].copy_from_slice(&(reclen as u16).to_le_bytes());
    out[p + 18] = d_type;
    out[p + 19..p + 19 + name.len()].copy_from_slice(name);
    out[p + 19 + name.len()..p + reclen].fill(0);
    *pos = p + reclen;
    true
}

#[inline]
fn stream_dir_block(
    blk: &[u8],
    lb: u32,
    start_off: usize,
    has_ft: bool,
    offset: &mut u64,
    out: &mut [u8],
    written: &mut usize,
) -> SysResult<bool> {
    let mut off = start_off;
    while off + 8 <= blk.len() {
        if is_dir_tail(blk, off) {
            break;
        }
        let ino = read_u32_le(blk, off);
        let rec_len = read_u16_le(blk, off + 4) as usize;
        let name_len = blk[off + 6] as usize;
        let ft = if has_ft { blk[off + 7] } else { EXT4_FT_UNKNOWN };
        if rec_len < 8 || off + rec_len > blk.len() {
            break;
        }
        let next_off = off + rec_len;
        let next_cookie = if next_off + 8 > blk.len() || is_dir_tail(blk, next_off) {
            (lb as u64 + 1) << 20
        } else {
            ((lb as u64) << 20) | (next_off as u64)
        };
        if ino != 0 && off + 8 + name_len <= next_off {
            let name = &blk[off + 8..off + 8 + name_len];
            if !encode_linux_dirent64(
                out,
                written,
                ino as u64,
                next_cookie as i64,
                ext4_ft_to_dt(ft),
                name,
            ) {
                if *written == 0 {
                    return Err(Errno::EINVAL);
                }
                *offset = ((lb as u64) << 20) | (off as u64);
                return Ok(true); // buffer full
            }
            *offset = next_cookie;
        }
        off = next_off;
    }
    *offset = (lb as u64 + 1) << 20;
    Ok(false)
}

/// Zero-allocation streaming `getdents64` under shared `&Ext4Core` read lock (`None` on cache miss).
pub fn dir_read_dents_ro(
    core: &Ext4Core,
    dir_inode: &Ext4DiskInode,
    offset: &mut u64,
    out: &mut [u8],
) -> Option<SysResult<usize>> {
    if !dir_inode.is_dir() {
        return Some(Err(Errno::ENOTDIR));
    }
    let bs = core.sb.block_size as u64;
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    let has_ft = core.sb.has_filetype();
    let start_lb = (*offset >> 20) as u32;
    let mut cur_off = (*offset & 0xF_FFFF) as usize;
    if start_lb >= num_blocks {
        return Some(Ok(0));
    }
    let saved_offset = *offset;
    let mut written = 0usize;

    for lb in start_lb..num_blocks {
        let phys_opt = match lookup_extent_run_ro(core, dir_inode, lb, 1) {
            Some(Ok(v)) => v,
            Some(Err(e)) => {
                *offset = saved_offset;
                return Some(Err(e));
            }
            None => {
                *offset = saved_offset;
                return None;
            }
        };
        if let Some((phys, _, unwritten)) = phys_opt {
            if !unwritten {
                let Some(blk) = core.peek_block_slice(phys) else {
                    *offset = saved_offset;
                    return None;
                };
                match stream_dir_block(blk, lb, cur_off, has_ft, offset, out, &mut written) {
                    Ok(true) => return Some(Ok(written)),
                    Ok(false) => {}
                    Err(e) => {
                        *offset = saved_offset;
                        return Some(Err(e));
                    }
                }
            }
        }
        cur_off = 0;
    }
    *offset = (num_blocks as u64) << 20;
    Some(Ok(written))
}

/// Zero-allocation streaming `getdents64` directly into `out`, advancing opaque cursor `offset`.
pub fn dir_read_dents(
    core: &mut Ext4Core,
    dir_inode: &Ext4DiskInode,
    offset: &mut u64,
    out: &mut [u8],
) -> SysResult<usize> {
    if !dir_inode.is_dir() {
        return Err(Errno::ENOTDIR);
    }
    let bs = core.sb.block_size as u64;
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    let has_ft = core.sb.has_filetype();
    let start_lb = (*offset >> 20) as u32;
    let mut cur_off = (*offset & 0xF_FFFF) as usize;
    if start_lb >= num_blocks {
        return Ok(0);
    }
    let mut written = 0usize;

    for lb in start_lb..num_blocks {
        if let Some((phys, unwritten)) = lookup_block(core, dir_inode, lb)? {
            if !unwritten {
                let blk = core.read_block_shared(phys)?;
                if stream_dir_block(&blk, lb, cur_off, has_ft, offset, out, &mut written)? {
                    return Ok(written);
                }
            }
        }
        cur_off = 0;
    }
    *offset = (num_blocks as u64) << 20;
    Ok(written)
}

/// Return true if directory contains only `.` and `..` (zero heap allocations).
pub fn dir_is_empty(core: &mut Ext4Core, dir_inode: &Ext4DiskInode) -> SysResult<bool> {
    if !dir_inode.is_dir() {
        return Err(Errno::ENOTDIR);
    }
    let bs = core.sb.block_size as u64;
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    for lb in 0..num_blocks {
        if let Some((phys, false)) = lookup_block(core, dir_inode, lb)? {
            let blk = core.read_block_shared(phys)?;
            let mut off = 0usize;
            while off + 8 <= blk.len() {
                if is_dir_tail(&blk, off) {
                    break;
                }
                let ino = read_u32_le(&blk, off);
                let rec_len = read_u16_le(&blk, off + 4) as usize;
                let name_len = blk[off + 6] as usize;
                if rec_len < 8 || off + rec_len > blk.len() {
                    break;
                }
                if ino != 0 && off + 8 + name_len <= off + rec_len {
                    let name = &blk[off + 8..off + 8 + name_len];
                    if name != b"." && name != b".." {
                        return Ok(false);
                    }
                }
                off += rec_len;
            }
        }
    }
    Ok(true)
}

/// Initialize a brand-new directory inode with block 0 containing `.` and `..` (and tail checksum).
pub fn dir_init_empty(
    core: &mut Ext4Core,
    dir_inode: &mut Ext4DiskInode,
    parent_ino: u32,
) -> SysResult<()> {
    let phys = core.alloc_block(0)?;
    let bs = core.sb.block_size;
    let tail_len = if core.sb.has_metadata_csum() { 12 } else { 0 };
    let usable = bs - tail_len;
    let mut blk = vec![0u8; bs];

    // "." (12 bytes)
    write_u32_le(&mut blk, 0, dir_inode.ino);
    write_u16_le(&mut blk, 4, 12);
    blk[6] = 1;
    blk[7] = if core.sb.has_filetype() { EXT4_FT_DIR } else { 0 };
    blk[8] = b'.';

    // ".." (usable - 12 bytes)
    write_u32_le(&mut blk, 12, parent_ino);
    write_u16_le(&mut blk, 16, (usable - 12) as u16);
    blk[18] = 2;
    blk[19] = if core.sb.has_filetype() { EXT4_FT_DIR } else { 0 };
    blk[20] = b'.';
    blk[21] = b'.';

    stamp_dir_tail(core, dir_inode, &mut blk);
    core.write_meta_block(phys, blk);

    insert_extent_block(core, dir_inode, 0, phys)?;
    dir_inode.size = bs as u64;
    Ok(())
}

/// Recursively collect all internal `dx_node` logical blocks (`lb > 0`) referenced by an
/// HTree index node at `entries_off` when `indirect_levels >= 1`.
fn collect_dx_node_blocks(
    core: &mut Ext4Core,
    dir_inode: &Ext4DiskInode,
    blk: &[u8],
    entries_off: usize,
    indirect_levels: u8,
    out: &mut Vec<u32>,
) -> SysResult<()> {
    if indirect_levels == 0 || entries_off + 8 > blk.len() {
        return Ok(());
    }
    let limit = read_u16_le(blk, entries_off) as usize;
    let count = read_u16_le(blk, entries_off + 2) as usize;
    if count == 0 || count > limit || entries_off + count * 8 > blk.len() {
        return Ok(());
    }
    for i in 0..count {
        let child_lb = read_u32_le(blk, entries_off + i * 8 + 4) & 0x00FF_FFFF;
        if child_lb > 0 && !out.contains(&child_lb) {
            out.push(child_lb);
            if indirect_levels > 1 {
                if let Some((phys, false)) = lookup_block(core, dir_inode, child_lb)? {
                    let child_blk = core.read_block(phys)?;
                    collect_dx_node_blocks(core, dir_inode, &child_blk, 8, indirect_levels - 1, out)?;
                }
            }
        }
    }
    Ok(())
}

/// Convert an HTree-indexed directory (1-, 2-, or 3-level) to linear format cleanly before
/// structural edits so `dx_root`, internal `dx_node` blocks (`lb > 0`), and all directory tail
/// CRC32C checksums remain 100% consistent with Linux `e2fsck -fn`.
fn clear_htree_if_needed(core: &mut Ext4Core, dir_inode: &mut Ext4DiskInode) -> SysResult<()> {
    if !dir_inode.is_htree_dir() {
        return Ok(());
    }
    let bs = core.sb.block_size;
    let tail_len = if core.sb.has_metadata_csum() { 12 } else { 0 };
    let usable = bs - tail_len;

    // Inspect block 0 (`dx_root`) BEFORE clearing `EXT4_INDEX_FL` to locate any internal
    // `dx_node` blocks (`indirect_levels >= 1`) that lack a 12-byte `ext4_dir_entry_tail`.
    if let Some((phys0, false)) = lookup_block(core, dir_inode, 0)? {
        let mut blk0 = core.read_block(phys0)?;
        let parent_ino = read_u32_le(&blk0, 12);

        if blk0.len() >= 40 {
            let info_len = blk0[24 + 5] as usize;
            let indirect_levels = blk0[24 + 6];
            if info_len == 8 && indirect_levels >= 1 && indirect_levels <= 2 {
                let mut dx_nodes = Vec::new();
                collect_dx_node_blocks(
                    core,
                    dir_inode,
                    &blk0,
                    24 + info_len,
                    indirect_levels,
                    &mut dx_nodes,
                )?;
                for node_lb in dx_nodes {
                    if let Some((node_phys, false)) = lookup_block(core, dir_inode, node_lb)? {
                        let mut node_blk = core.read_block(node_phys)?;
                        let fake_ino = read_u32_le(&node_blk, 0);
                        let fake_rec = read_u16_le(&node_blk, 4) as usize;
                        let is_dx_node = fake_ino == 0
                            && (fake_rec == bs || (bs == 65536 && fake_rec == 0xFFFF))
                            && node_blk[6] == 0
                            && node_blk[7] == 0;
                        if is_dx_node {
                            node_blk.fill(0);
                            write_u32_le(&mut node_blk, 0, 0);
                            write_u16_le(&mut node_blk, 4, usable as u16);
                            node_blk[6] = 0;
                            node_blk[7] = 0;
                            stamp_dir_tail(core, dir_inode, &mut node_blk);
                            core.write_meta_block(node_phys, node_blk);
                        }
                    }
                }
            }
        }

        // Rewrite block 0 as clean linear "." + ".." preserving the tail checksum slot.
        blk0.fill(0);
        write_u32_le(&mut blk0, 0, dir_inode.ino);
        write_u16_le(&mut blk0, 4, 12);
        blk0[6] = 1;
        blk0[7] = if core.sb.has_filetype() { EXT4_FT_DIR } else { 0 };
        blk0[8] = b'.';
        write_u32_le(&mut blk0, 12, parent_ino);
        write_u16_le(&mut blk0, 16, (usable - 12) as u16);
        blk0[18] = 2;
        blk0[19] = if core.sb.has_filetype() { EXT4_FT_DIR } else { 0 };
        blk0[20] = b'.';
        blk0[21] = b'.';
        stamp_dir_tail(core, dir_inode, &mut blk0);
        core.write_meta_block(phys0, blk0);
    }

    dir_inode.flags &= !EXT4_INDEX_FL;
    Ok(())
}

/// Add a `(name -> child_ino)` entry into `dir_inode`.
pub fn dir_add_entry(
    core: &mut Ext4Core,
    dir_inode: &mut Ext4DiskInode,
    name: &str,
    child_ino: u32,
    file_type: u8,
) -> SysResult<()> {
    if name.is_empty() || name.len() > 255 || name.contains('/') {
        return Err(Errno::EINVAL);
    }
    clear_htree_if_needed(core, dir_inode)?;

    let bs = core.sb.block_size;
    let has_csum = core.sb.has_metadata_csum();
    let tail_len = if has_csum { 12 } else { 0 };
    let usable = bs - tail_len;
    let needed = entry_rec_len(name.len());
    let ft_byte = if core.sb.has_filetype() { file_type } else { 0 };
    let dir_ino = dir_inode.ino;
    let dir_gen = dir_inode.generation;

    let num_blocks = ((dir_inode.size + bs as u64 - 1) / bs as u64) as u32;
    for lb in 0..num_blocks {
        let Some((phys, false)) = lookup_block(core, dir_inode, lb)? else {
            continue;
        };
        // Locate a free or splittable slot without cloning the 4 KiB block first.
        let found_slot: Option<(usize, usize, Option<usize>)> = {
            let blk = core.read_block_shared(phys)?;
            let mut off = 0usize;
            let mut hit = None;
            while off + 8 <= usable {
                if is_dir_tail(&blk, off) {
                    break;
                }
                let ino = read_u32_le(&blk, off);
                let rec_len = read_u16_le(&blk, off + 4) as usize;
                let name_len = blk[off + 6] as usize;
                if rec_len < 8 || off + rec_len > bs {
                    break;
                }
                let eff_rec_len = if off + rec_len > usable {
                    usable - off
                } else {
                    rec_len
                };
                if ino == 0 && eff_rec_len >= needed {
                    hit = Some((off, eff_rec_len, None));
                    break;
                }
                if ino != 0 {
                    let actual = entry_rec_len(name_len);
                    if eff_rec_len >= actual + needed {
                        hit = Some((off, eff_rec_len, Some(actual)));
                        break;
                    }
                }
                off += rec_len;
            }
            hit
        };

        if let Some((off, eff_rec_len, split_actual)) = found_slot {
            // Mutate staged metadata block in-place (zero 4 KiB clone/free on hot dir) and
            // defer directory tail CRC32C until `flush_ordered()`.
            let blk = core.ensure_meta_dirty_mut(phys)?;
            if let Some(actual) = split_actual {
                let new_off = off + actual;
                let new_rec_len = eff_rec_len - actual;
                write_u16_le(blk, off + 4, actual as u16);
                write_u32_le(blk, new_off, child_ino);
                write_u16_le(blk, new_off + 4, new_rec_len as u16);
                blk[new_off + 6] = name.len() as u8;
                blk[new_off + 7] = ft_byte;
                blk[new_off + 8..new_off + 8 + name.len()].copy_from_slice(name.as_bytes());
            } else {
                write_u32_le(blk, off, child_ino);
                write_u16_le(blk, off + 4, eff_rec_len as u16);
                blk[off + 6] = name.len() as u8;
                blk[off + 7] = ft_byte;
                blk[off + 8..off + 8 + name.len()].copy_from_slice(name.as_bytes());
            }
            prepare_dir_tail_slot(has_csum, blk);
            core.mark_dir_tail_dirty(phys, dir_ino, dir_gen);
            return Ok(());
        }
    }

    // No space in existing blocks -> append a new directory block.
    let new_phys = core.alloc_block(0)?;
    let mut blk = vec![0u8; bs];
    write_u32_le(&mut blk, 0, child_ino);
    write_u16_le(&mut blk, 4, usable as u16);
    blk[6] = name.len() as u8;
    blk[7] = ft_byte;
    blk[8..8 + name.len()].copy_from_slice(name.as_bytes());
    prepare_dir_tail_slot(has_csum, &mut blk);
    core.write_meta_block(new_phys, blk);
    core.mark_dir_tail_dirty(new_phys, dir_ino, dir_gen);

    insert_extent_block(core, dir_inode, num_blocks, new_phys)?;
    dir_inode.size = (num_blocks as u64 + 1) * bs as u64;
    Ok(())
}

/// Remove the directory entry matching `name` from `dir_inode`. Returns removed inode number.
pub fn dir_remove_entry(
    core: &mut Ext4Core,
    dir_inode: &mut Ext4DiskInode,
    name: &str,
) -> SysResult<u32> {
    clear_htree_if_needed(core, dir_inode)?;
    let bs = core.sb.block_size as u64;
    let has_csum = core.sb.has_metadata_csum();
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    let dir_ino = dir_inode.ino;
    let dir_gen = dir_inode.generation;

    for lb in 0..num_blocks {
        let Some((phys, false)) = lookup_block(core, dir_inode, lb)? else {
            continue;
        };
        let found: Option<(u32, usize, usize, Option<usize>)> = {
            let blk = core.read_block_shared(phys)?;
            let mut off = 0usize;
            let mut prev_off: Option<usize> = None;
            let mut hit = None;
            while off + 8 <= blk.len() {
                if is_dir_tail(&blk, off) {
                    break;
                }
                let ino = read_u32_le(&blk, off);
                let rec_len = read_u16_le(&blk, off + 4) as usize;
                let name_len = blk[off + 6] as usize;
                if rec_len < 8 || off + rec_len > blk.len() {
                    break;
                }
                if ino != 0
                    && off + 8 + name_len <= off + rec_len
                    && &blk[off + 8..off + 8 + name_len] == name.as_bytes()
                {
                    hit = Some((ino, off, rec_len, prev_off));
                    break;
                }
                prev_off = Some(off);
                off += rec_len;
            }
            hit
        };

        if let Some((ino, off, rec_len, prev_off)) = found {
            let blk = core.ensure_meta_dirty_mut(phys)?;
            if let Some(poff) = prev_off {
                let prev_rec = read_u16_le(blk, poff + 4) as usize;
                write_u16_le(blk, poff + 4, (prev_rec + rec_len) as u16);
            } else {
                write_u32_le(blk, off, 0);
            }
            prepare_dir_tail_slot(has_csum, blk);
            core.mark_dir_tail_dirty(phys, dir_ino, dir_gen);
            return Ok(ino);
        }
    }
    Err(Errno::ENOENT)
}

/// Update the inode number (and file_type) of an existing entry `name` in `dir_inode`.
pub fn dir_update_entry(
    core: &mut Ext4Core,
    dir_inode: &mut Ext4DiskInode,
    name: &str,
    new_ino: u32,
    new_ft: u8,
) -> SysResult<u32> {
    if dir_inode.is_htree_dir() && name == ".." {
        clear_htree_if_needed(core, dir_inode)?;
    }
    let bs = core.sb.block_size as u64;
    let has_csum = core.sb.has_metadata_csum();
    let num_blocks = ((dir_inode.size + bs - 1) / bs) as u32;
    let has_ft = core.sb.has_filetype();
    let is_htree = dir_inode.is_htree_dir();
    let dir_ino = dir_inode.ino;
    let dir_gen = dir_inode.generation;

    for lb in 0..num_blocks {
        let Some((phys, false)) = lookup_block(core, dir_inode, lb)? else {
            continue;
        };
        let found: Option<(u32, usize)> = {
            let blk = core.read_block_shared(phys)?;
            let mut off = 0usize;
            let mut hit = None;
            while off + 8 <= blk.len() {
                if is_dir_tail(&blk, off) {
                    break;
                }
                let ino = read_u32_le(&blk, off);
                let rec_len = read_u16_le(&blk, off + 4) as usize;
                let name_len = blk[off + 6] as usize;
                if rec_len < 8 || off + rec_len > blk.len() {
                    break;
                }
                if ino != 0
                    && off + 8 + name_len <= off + rec_len
                    && &blk[off + 8..off + 8 + name_len] == name.as_bytes()
                {
                    hit = Some((ino, off));
                    break;
                }
                off += rec_len;
            }
            hit
        };

        if let Some((ino, off)) = found {
            let blk = core.ensure_meta_dirty_mut(phys)?;
            write_u32_le(blk, off, new_ino);
            if has_ft {
                blk[off + 7] = new_ft;
            }
            // Only mark linear tail if block actually has a linear tail (don't clobber dx_root).
            if !is_htree || lb > 0 {
                prepare_dir_tail_slot(has_csum, blk);
                core.mark_dir_tail_dirty(phys, dir_ino, dir_gen);
            }
            return Ok(ino);
        }
    }
    Err(Errno::ENOENT)
}
