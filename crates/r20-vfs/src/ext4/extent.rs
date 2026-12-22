//! Ext4 extent tree lookup, insertion, splitting, truncation, and legacy block-map fallback.

use alloc::vec;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};

use super::checksum::extent_block_checksum;
use super::inode::Ext4DiskInode;
use super::superblock::{read_u16_le, read_u32_le, write_u16_le, write_u32_le};
use super::Ext4Core;

pub const EXT4_EXT_MAGIC: u16 = 0xF30A;
const EXT4_INIT_MAX_LEN: u16 = 32768;

#[derive(Copy, Clone, Debug)]
pub struct ExtentHeader {
    pub magic: u16,
    pub entries: u16,
    pub max: u16,
    pub depth: u16,
    pub generation: u32,
}

impl ExtentHeader {
    pub fn parse(buf: &[u8]) -> SysResult<Self> {
        if buf.len() < 12 {
            return Err(Errno::EIO);
        }
        let magic = read_u16_le(buf, 0);
        if magic != EXT4_EXT_MAGIC {
            return Err(Errno::EIO);
        }
        Ok(Self {
            magic,
            entries: read_u16_le(buf, 2),
            max: read_u16_le(buf, 4),
            depth: read_u16_le(buf, 6),
            generation: read_u32_le(buf, 8),
        })
    }

    pub fn write(&self, buf: &mut [u8]) {
        write_u16_le(buf, 0, EXT4_EXT_MAGIC);
        write_u16_le(buf, 2, self.entries);
        write_u16_le(buf, 4, self.max);
        write_u16_le(buf, 6, self.depth);
        write_u32_le(buf, 8, self.generation);
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ExtentLeaf {
    pub ee_block: u32,
    pub ee_len: u16,
    pub ee_start: u64,
}

impl ExtentLeaf {
    pub fn parse(buf: &[u8]) -> Self {
        let ee_block = read_u32_le(buf, 0);
        let ee_len = read_u16_le(buf, 4);
        let start_hi = read_u16_le(buf, 6) as u64;
        let start_lo = read_u32_le(buf, 8) as u64;
        Self {
            ee_block,
            ee_len,
            ee_start: start_lo | (start_hi << 32),
        }
    }

    pub fn write(&self, buf: &mut [u8]) {
        write_u32_le(buf, 0, self.ee_block);
        write_u16_le(buf, 4, self.ee_len);
        write_u16_le(buf, 6, ((self.ee_start >> 32) & 0xFFFF) as u16);
        write_u32_le(buf, 8, (self.ee_start & 0xFFFF_FFFF) as u32);
    }

    #[inline]
    pub fn is_unwritten(&self) -> bool {
        self.ee_len > EXT4_INIT_MAX_LEN
    }

    #[inline]
    pub fn actual_len(&self) -> u32 {
        if self.ee_len > EXT4_INIT_MAX_LEN {
            (self.ee_len - EXT4_INIT_MAX_LEN) as u32
        } else {
            self.ee_len as u32
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ExtentIdx {
    pub ei_block: u32,
    pub ei_leaf: u64,
}

impl ExtentIdx {
    pub fn parse(buf: &[u8]) -> Self {
        let ei_block = read_u32_le(buf, 0);
        let leaf_lo = read_u32_le(buf, 4) as u64;
        let leaf_hi = read_u16_le(buf, 8) as u64;
        Self {
            ei_block,
            ei_leaf: leaf_lo | (leaf_hi << 32),
        }
    }

    pub fn write(&self, buf: &mut [u8]) {
        write_u32_le(buf, 0, self.ei_block);
        write_u32_le(buf, 4, (self.ei_leaf & 0xFFFF_FFFF) as u32);
        write_u16_le(buf, 8, ((self.ei_leaf >> 32) & 0xFFFF) as u16);
        write_u16_le(buf, 10, 0);
    }
}

/// Update the 4-byte `ext4_extent_tail` checksum at the end of an external extent block.
fn stamp_extent_tail(core: &Ext4Core, inode: &Ext4DiskInode, blk_buf: &mut [u8]) {
    if core.sb.has_metadata_csum() && blk_buf.len() >= 16 {
        let csum = extent_block_checksum(core.sb.csum_seed, inode.ino, inode.generation, blk_buf);
        let tail_off = blk_buf.len() - 4;
        write_u32_le(blk_buf, tail_off, csum);
    }
}

fn verify_extent_tail(core: &Ext4Core, inode: &Ext4DiskInode, blk_buf: &[u8]) -> SysResult<()> {
    if core.sb.has_metadata_csum() && blk_buf.len() >= 16 {
        let tail_off = blk_buf.len() - 4;
        let stored = read_u32_le(blk_buf, tail_off);
        let calc = extent_block_checksum(core.sb.csum_seed, inode.ino, inode.generation, blk_buf);
        if stored != calc {
            return Err(Errno::EIO);
        }
    }
    Ok(())
}

/// Look up the physical block for `logical_block` in `inode`.
/// Returns `Ok(Some((phys_block, is_unwritten)))` or `Ok(None)` for a sparse hole.
pub fn lookup_block(
    core: &mut Ext4Core,
    inode: &Ext4DiskInode,
    logical_block: u32,
) -> SysResult<Option<(u64, bool)>> {
    lookup_extent_run(core, inode, logical_block, 1)
        .map(|opt| opt.map(|(phys, _len, unw)| (phys, unw)))
}

/// Look up a physically contiguous run of blocks starting at `logical_block` (capped at `max_blocks`).
/// Returns `Ok(Some((phys_start, run_len, is_unwritten)))` or `Ok(None)` for a sparse hole.
pub fn lookup_extent_run(
    core: &mut Ext4Core,
    inode: &Ext4DiskInode,
    logical_block: u32,
    max_blocks: u32,
) -> SysResult<Option<(u64, u32, bool)>> {
    let max_blocks = max_blocks.max(1);
    if inode.uses_extents() {
        lookup_extent_run_node(core, inode, &inode.block, logical_block, max_blocks)
    } else {
        lookup_legacy_block(core, inode, logical_block).map(|opt| opt.map(|p| (p, 1, false)))
    }
}

/// Shared-read (`&Ext4Core`) extent run lookup using only already-cached blocks (`None` on miss).
pub fn lookup_extent_run_ro(
    core: &Ext4Core,
    inode: &Ext4DiskInode,
    logical_block: u32,
    max_blocks: u32,
) -> Option<SysResult<Option<(u64, u32, bool)>>> {
    if !inode.uses_extents() {
        return None;
    }
    lookup_extent_run_node_ro(core, inode, &inode.block, logical_block, max_blocks.max(1))
}

fn lookup_extent_run_node_ro(
    core: &Ext4Core,
    inode: &Ext4DiskInode,
    node_buf: &[u8],
    logical_block: u32,
    max_blocks: u32,
) -> Option<SysResult<Option<(u64, u32, bool)>>> {
    let hdr = match ExtentHeader::parse(node_buf) {
        Ok(h) => h,
        Err(e) => return Some(Err(e)),
    };
    let count = hdr.entries as usize;
    if 12 + count * 12 > node_buf.len() {
        return Some(Err(Errno::EIO));
    }
    if hdr.depth == 0 {
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let leaf = ExtentLeaf::parse(&node_buf[12 + mid * 12..]);
            let end = leaf.ee_block.saturating_add(leaf.actual_len());
            if logical_block < leaf.ee_block {
                hi = mid;
            } else if logical_block >= end {
                lo = mid + 1;
            } else {
                let offset = (logical_block - leaf.ee_block) as u64;
                let avail = (end - logical_block).min(max_blocks);
                return Some(Ok(Some((leaf.ee_start + offset, avail, leaf.is_unwritten()))));
            }
        }
        return Some(Ok(None));
    }
    if count == 0 {
        return Some(Ok(None));
    }
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let idx = ExtentIdx::parse(&node_buf[12 + mid * 12..]);
        if idx.ei_block <= logical_block {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return Some(Ok(None));
    }
    let chosen = ExtentIdx::parse(&node_buf[12 + (lo - 1) * 12..]);
    let child_buf = core.peek_block_slice(chosen.ei_leaf)?;
    if let Err(e) = verify_extent_tail(core, inode, child_buf) {
        return Some(Err(e));
    }
    lookup_extent_run_node_ro(core, inode, child_buf, logical_block, max_blocks)
}

fn lookup_extent_run_node(
    core: &mut Ext4Core,
    inode: &Ext4DiskInode,
    node_buf: &[u8],
    logical_block: u32,
    max_blocks: u32,
) -> SysResult<Option<(u64, u32, bool)>> {
    let hdr = ExtentHeader::parse(node_buf)?;
    let count = hdr.entries as usize;
    if 12 + count * 12 > node_buf.len() {
        return Err(Errno::EIO);
    }

    if hdr.depth == 0 {
        // Binary search leaf extents.
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let leaf = ExtentLeaf::parse(&node_buf[12 + mid * 12..]);
            let end = leaf.ee_block.saturating_add(leaf.actual_len());
            if logical_block < leaf.ee_block {
                hi = mid;
            } else if logical_block >= end {
                lo = mid + 1;
            } else {
                let offset = (logical_block - leaf.ee_block) as u64;
                let avail = (end - logical_block).min(max_blocks);
                return Ok(Some((leaf.ee_start + offset, avail, leaf.is_unwritten())));
            }
        }
        return Ok(None);
    }

    if count == 0 {
        return Ok(None);
    }

    // Binary search index entries to find the largest `ei_block <= logical_block`.
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let idx = ExtentIdx::parse(&node_buf[12 + mid * 12..]);
        if idx.ei_block <= logical_block {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return Ok(None);
    }
    let chosen = ExtentIdx::parse(&node_buf[12 + (lo - 1) * 12..]);
    let child_buf = core.read_block_shared(chosen.ei_leaf)?;
    verify_extent_tail(core, inode, &child_buf)?;
    lookup_extent_run_node(core, inode, &child_buf, logical_block, max_blocks)
}

/// Legacy ext2/ext3 direct + single/double/triple indirect block map lookup.
fn lookup_legacy_block(
    core: &mut Ext4Core,
    inode: &Ext4DiskInode,
    logical_block: u32,
) -> SysResult<Option<u64>> {
    let b = logical_block as u64;
    if b < 12 {
        let p = read_u32_le(&inode.block, (b as usize) * 4) as u64;
        return Ok(if p == 0 { None } else { Some(p) });
    }
    let ptrs_per_blk = (core.sb.block_size / 4) as u64;
    let mut rel = b - 12;

    // Single indirect (i_block[12])
    if rel < ptrs_per_blk {
        let ind = read_u32_le(&inode.block, 12 * 4) as u64;
        if ind == 0 {
            return Ok(None);
        }
        let buf = core.read_block(ind)?;
        let p = read_u32_le(&buf, (rel as usize) * 4) as u64;
        return Ok(if p == 0 { None } else { Some(p) });
    }
    rel -= ptrs_per_blk;

    // Double indirect (i_block[13])
    let dbl_span = ptrs_per_blk * ptrs_per_blk;
    if rel < dbl_span {
        let dind = read_u32_le(&inode.block, 13 * 4) as u64;
        if dind == 0 {
            return Ok(None);
        }
        let buf1 = core.read_block(dind)?;
        let ind = read_u32_le(&buf1, ((rel / ptrs_per_blk) as usize) * 4) as u64;
        if ind == 0 {
            return Ok(None);
        }
        let buf2 = core.read_block(ind)?;
        let p = read_u32_le(&buf2, ((rel % ptrs_per_blk) as usize) * 4) as u64;
        return Ok(if p == 0 { None } else { Some(p) });
    }
    rel -= dbl_span;

    // Triple indirect (i_block[14])
    let tind = read_u32_le(&inode.block, 14 * 4) as u64;
    if tind == 0 {
        return Ok(None);
    }
    let buf1 = core.read_block(tind)?;
    let dind = read_u32_le(&buf1, ((rel / dbl_span) as usize) * 4) as u64;
    if dind == 0 {
        return Ok(None);
    }
    let rem = rel % dbl_span;
    let buf2 = core.read_block(dind)?;
    let ind = read_u32_le(&buf2, ((rem / ptrs_per_blk) as usize) * 4) as u64;
    if ind == 0 {
        return Ok(None);
    }
    let buf3 = core.read_block(ind)?;
    let p = read_u32_le(&buf3, ((rem % ptrs_per_blk) as usize) * 4) as u64;
    Ok(if p == 0 { None } else { Some(p) })
}

const EXT4_MAX_EXTENT_DEPTH: u16 = 5;

#[inline]
fn max_ext_entries(block_size: usize) -> u16 {
    ((block_size.saturating_sub(16)) / 12) as u16
}

fn write_leaves_to_node(node_buf: &mut [u8], max_entries: u16, leaves: &[ExtentLeaf]) {
    node_buf.fill(0);
    ExtentHeader {
        magic: EXT4_EXT_MAGIC,
        entries: leaves.len() as u16,
        max: max_entries,
        depth: 0,
        generation: 0,
    }
    .write(node_buf);
    for (i, l) in leaves.iter().enumerate() {
        l.write(&mut node_buf[12 + i * 12..]);
    }
}

fn write_indices_to_node(node_buf: &mut [u8], max_entries: u16, depth: u16, indices: &[ExtentIdx]) {
    node_buf.fill(0);
    ExtentHeader {
        magic: EXT4_EXT_MAGIC,
        entries: indices.len() as u16,
        max: max_entries,
        depth,
        generation: 0,
    }
    .write(node_buf);
    for (i, idx) in indices.iter().enumerate() {
        idx.write(&mut node_buf[12 + i * 12..]);
    }
}

#[derive(Copy, Clone)]
enum LeafOp {
    InsertRun {
        logical_block: u32,
        phys_block: u64,
        count: u16,
    },
    MarkInitialized {
        logical_block: u32,
    },
}

impl LeafOp {
    #[inline]
    fn logical_block(self) -> u32 {
        match self {
            LeafOp::InsertRun { logical_block, .. }
            | LeafOp::MarkInitialized { logical_block } => logical_block,
        }
    }
}

enum NodeOpOutcome {
    Fit {
        first_key: Option<u32>,
        changed: bool,
    },
    Split {
        left_first_key: u32,
        right: ExtentIdx,
    },
    RootOverflowLeaves(Vec<ExtentLeaf>),
    RootOverflowIndices {
        depth: u16,
        indices: Vec<ExtentIdx>,
    },
}

/// Apply `op` recursively to the extent B-tree node `node_buf`, half-splitting any overflowing
/// external leaf or internal index node and propagating the new sibling index to its parent.
fn apply_leaf_op_recursive(
    core: &mut Ext4Core,
    inode: &Ext4DiskInode,
    node_buf: &mut [u8],
    is_root: bool,
    op: LeafOp,
    pref_group: u32,
    added_meta_blocks: &mut u64,
) -> SysResult<NodeOpOutcome> {
    let hdr = ExtentHeader::parse(node_buf)?;
    let count = hdr.entries as usize;
    if 12 + count * 12 > node_buf.len() {
        return Err(Errno::EIO);
    }

    if hdr.depth == 0 {
        let mut leaves = match op {
            LeafOp::InsertRun {
                logical_block,
                phys_block,
                count: run_cnt,
            } => {
                let run_u32 = run_cnt as u32;
                let mut list = Vec::with_capacity(count + 1);
                for i in 0..count {
                    list.push(ExtentLeaf::parse(&node_buf[12 + i * 12..]));
                }
                // Find sorted insertion index by `ee_block`.
                let pos = list.partition_point(|l| l.ee_block < logical_block);

                // Try right-appending to `list[pos - 1]` (and merging with `list[pos]` if contiguous).
                let mut coalesced = false;
                if pos > 0 {
                    let prev = &mut list[pos - 1];
                    let prev_len = prev.actual_len();
                    if !prev.is_unwritten()
                        && prev.ee_block.saturating_add(prev_len) == logical_block
                        && prev.ee_start.saturating_add(prev_len as u64) == phys_block
                        && prev_len.saturating_add(run_u32) <= EXT4_INIT_MAX_LEN as u32
                    {
                        prev.ee_len += run_cnt;
                        coalesced = true;
                        // Check if extending `prev` made it contiguous with `list[pos]`.
                        if pos < list.len() {
                            let new_prev_len = list[pos - 1].actual_len();
                            let next = list[pos];
                            if !next.is_unwritten()
                                && list[pos - 1].ee_block.saturating_add(new_prev_len)
                                    == next.ee_block
                                && list[pos - 1].ee_start.saturating_add(new_prev_len as u64)
                                    == next.ee_start
                                && new_prev_len.saturating_add(next.actual_len())
                                    <= EXT4_INIT_MAX_LEN as u32
                            {
                                list[pos - 1].ee_len =
                                    (new_prev_len + next.actual_len()) as u16;
                                list.remove(pos);
                            }
                        }
                    }
                }
                // Try left-prepending to `list[pos]`.
                if !coalesced && pos < list.len() {
                    let next = &mut list[pos];
                    let next_len = next.actual_len();
                    if !next.is_unwritten()
                        && logical_block.checked_add(run_u32) == Some(next.ee_block)
                        && phys_block.checked_add(run_u32 as u64) == Some(next.ee_start)
                        && next_len.saturating_add(run_u32) <= EXT4_INIT_MAX_LEN as u32
                    {
                        next.ee_block = logical_block;
                        next.ee_start = phys_block;
                        next.ee_len += run_cnt;
                        coalesced = true;
                    }
                }
                if !coalesced {
                    list.insert(
                        pos,
                        ExtentLeaf {
                            ee_block: logical_block,
                            ee_len: run_cnt,
                            ee_start: phys_block,
                        },
                    );
                }
                list
            }
            LeafOp::MarkInitialized { logical_block } => {
                match split_unwritten_in_leaves(node_buf, logical_block)? {
                    Some(updated) => updated,
                    None => {
                        let first_key = if count > 0 {
                            Some(ExtentLeaf::parse(&node_buf[12..]).ee_block)
                        } else {
                            None
                        };
                        return Ok(NodeOpOutcome::Fit {
                            first_key,
                            changed: false,
                        });
                    }
                }
            }
        };

        if leaves.len() <= hdr.max as usize {
            write_leaves_to_node(node_buf, hdr.max, &leaves);
            return Ok(NodeOpOutcome::Fit {
                first_key: leaves.first().map(|l| l.ee_block),
                changed: true,
            });
        }
        if is_root {
            return Ok(NodeOpOutcome::RootOverflowLeaves(leaves));
        }

        // External leaf overflow -> split evenly into left (in-place) and new right sibling block.
        let max_ext = max_ext_entries(core.sb.block_size);
        let mid = leaves.len() / 2;
        let right_leaves = leaves.split_off(mid);
        write_leaves_to_node(node_buf, hdr.max, &leaves);

        let right_blk = core.alloc_block(pref_group)?;
        *added_meta_blocks += 1;
        let mut right_buf = vec![0u8; core.sb.block_size];
        write_leaves_to_node(&mut right_buf, max_ext, &right_leaves);
        stamp_extent_tail(core, inode, &mut right_buf);
        core.write_meta_block(right_blk, right_buf);

        return Ok(NodeOpOutcome::Split {
            left_first_key: leaves[0].ee_block,
            right: ExtentIdx {
                ei_block: right_leaves[0].ee_block,
                ei_leaf: right_blk,
            },
        });
    }

    // Internal index node (`hdr.depth > 0`).
    if count == 0 {
        return Err(Errno::EIO);
    }
    let mut indices = Vec::with_capacity(count + 1);
    for i in 0..count {
        indices.push(ExtentIdx::parse(&node_buf[12 + i * 12..]));
    }

    let target_lb = op.logical_block();
    if matches!(op, LeafOp::MarkInitialized { .. }) && target_lb < indices[0].ei_block {
        return Ok(NodeOpOutcome::Fit {
            first_key: Some(indices[0].ei_block),
            changed: false,
        });
    }

    let mut chosen_i = 0usize;
    for (i, idx) in indices.iter().enumerate() {
        if idx.ei_block <= target_lb {
            chosen_i = i;
        } else {
            break;
        }
    }

    let child_blk = indices[chosen_i].ei_leaf;
    let mut child_buf = core.read_block(child_blk)?;
    verify_extent_tail(core, inode, &child_buf)?;

    match apply_leaf_op_recursive(
        core,
        inode,
        &mut child_buf,
        false,
        op,
        pref_group,
        added_meta_blocks,
    )? {
        NodeOpOutcome::Fit { first_key, changed } => {
            if !changed {
                return Ok(NodeOpOutcome::Fit {
                    first_key: Some(indices[0].ei_block),
                    changed: false,
                });
            }
            stamp_extent_tail(core, inode, &mut child_buf);
            core.write_meta_block(child_blk, child_buf);
            if let Some(fk) = first_key {
                if fk != indices[chosen_i].ei_block {
                    indices[chosen_i].ei_block = fk;
                    write_indices_to_node(node_buf, hdr.max, hdr.depth, &indices);
                }
            }
            Ok(NodeOpOutcome::Fit {
                first_key: Some(indices[0].ei_block),
                changed: true,
            })
        }
        NodeOpOutcome::Split {
            left_first_key,
            right,
        } => {
            stamp_extent_tail(core, inode, &mut child_buf);
            core.write_meta_block(child_blk, child_buf);

            indices[chosen_i].ei_block = left_first_key;
            indices.insert(chosen_i + 1, right);

            if indices.len() <= hdr.max as usize {
                write_indices_to_node(node_buf, hdr.max, hdr.depth, &indices);
                return Ok(NodeOpOutcome::Fit {
                    first_key: Some(indices[0].ei_block),
                    changed: true,
                });
            }
            if is_root {
                return Ok(NodeOpOutcome::RootOverflowIndices {
                    depth: hdr.depth,
                    indices,
                });
            }

            // External internal index node overflow -> split evenly and propagate upward!
            let max_ext = max_ext_entries(core.sb.block_size);
            let mid = indices.len() / 2;
            let right_indices = indices.split_off(mid);
            write_indices_to_node(node_buf, hdr.max, hdr.depth, &indices);

            let right_blk = core.alloc_block(pref_group)?;
            *added_meta_blocks += 1;
            let mut right_buf = vec![0u8; core.sb.block_size];
            write_indices_to_node(&mut right_buf, max_ext, hdr.depth, &right_indices);
            stamp_extent_tail(core, inode, &mut right_buf);
            core.write_meta_block(right_blk, right_buf);

            Ok(NodeOpOutcome::Split {
                left_first_key: indices[0].ei_block,
                right: ExtentIdx {
                    ei_block: right_indices[0].ei_block,
                    ei_leaf: right_blk,
                },
            })
        }
        NodeOpOutcome::RootOverflowLeaves(_) | NodeOpOutcome::RootOverflowIndices { .. } => {
            Err(Errno::EIO)
        }
    }
}

fn apply_extent_tree_op(
    core: &mut Ext4Core,
    inode: &mut Ext4DiskInode,
    op: LeafOp,
    added_data_blocks: u64,
) -> SysResult<()> {
    if !inode.uses_extents() {
        return Err(Errno::EOPNOTSUPP);
    }
    let pref_group = inode
        .ino
        .saturating_sub(1)
        / core.sb.inodes_per_group.max(1);
    let max_ext = max_ext_entries(core.sb.block_size);
    let sectors_per_blk = (core.sb.block_size / 512) as u64;
    let mut added_meta_blocks = 0u64;
    let mut root_buf = inode.block;

    match apply_leaf_op_recursive(
        core,
        inode,
        &mut root_buf,
        true,
        op,
        pref_group,
        &mut added_meta_blocks,
    )? {
        NodeOpOutcome::Fit { .. } => {
            inode.block = root_buf;
        }
        NodeOpOutcome::RootOverflowLeaves(leaves) => {
            if leaves.len() > max_ext as usize {
                return Err(Errno::ENOSPC);
            }
            let child_blk = core.alloc_block(pref_group)?;
            added_meta_blocks += 1;
            let mut child_buf = vec![0u8; core.sb.block_size];
            write_leaves_to_node(&mut child_buf, max_ext, &leaves);
            stamp_extent_tail(core, inode, &mut child_buf);
            core.write_meta_block(child_blk, child_buf);

            let root_idx = [ExtentIdx {
                ei_block: leaves[0].ee_block,
                ei_leaf: child_blk,
            }];
            write_indices_to_node(&mut inode.block, 4, 1, &root_idx);
        }
        NodeOpOutcome::RootOverflowIndices { depth, indices } => {
            if depth >= EXT4_MAX_EXTENT_DEPTH {
                return Err(Errno::EFBIG);
            }
            if indices.len() > max_ext as usize {
                return Err(Errno::ENOSPC);
            }
            let child_blk = core.alloc_block(pref_group)?;
            added_meta_blocks += 1;
            let mut child_buf = vec![0u8; core.sb.block_size];
            write_indices_to_node(&mut child_buf, max_ext, depth, &indices);
            stamp_extent_tail(core, inode, &mut child_buf);
            core.write_meta_block(child_blk, child_buf);

            let root_idx = [ExtentIdx {
                ei_block: indices[0].ei_block,
                ei_leaf: child_blk,
            }];
            write_indices_to_node(&mut inode.block, 4, depth + 1, &root_idx);
        }
        NodeOpOutcome::Split { .. } => return Err(Errno::EIO),
    }

    let total_added = added_meta_blocks + added_data_blocks;
    if total_added > 0 {
        inode.blocks_512 = inode
            .blocks_512
            .saturating_add(total_added.saturating_mul(sectors_per_blk));
    }
    Ok(())
}

/// Insert a contiguous run of `count` (`1..=EXT4_INIT_MAX_LEN`) mapped logical->physical blocks
/// into an extent-enabled inode, coalescing with adjacent extents and splitting B-tree nodes.
pub fn insert_extent_run(
    core: &mut Ext4Core,
    inode: &mut Ext4DiskInode,
    logical_block: u32,
    phys_block: u64,
    count: u16,
) -> SysResult<()> {
    debug_assert!(count >= 1 && count <= EXT4_INIT_MAX_LEN);
    apply_extent_tree_op(
        core,
        inode,
        LeafOp::InsertRun {
            logical_block,
            phys_block,
            count,
        },
        count as u64,
    )
}

/// Insert a single mapped logical->physical block into an extent-enabled inode.
pub fn insert_extent_block(
    core: &mut Ext4Core,
    inode: &mut Ext4DiskInode,
    logical_block: u32,
    phys_block: u64,
) -> SysResult<()> {
    insert_extent_run(core, inode, logical_block, phys_block, 1)
}

/// Convert a single logical block inside a preallocated unwritten extent into an initialized
/// extent, splitting the unwritten extent into up to 3 leaves (`[left_unwritten?, init(1), right_unwritten?]`)
/// and recursively splitting any overflowing leaf/index nodes up to the root.
pub fn mark_extent_block_initialized(
    core: &mut Ext4Core,
    inode: &mut Ext4DiskInode,
    logical_block: u32,
) -> SysResult<()> {
    apply_extent_tree_op(core, inode, LeafOp::MarkInitialized { logical_block }, 0)
}

/// If `logical_block` lies inside an unwritten leaf in `node_buf`, return the replacement leaf list.
fn split_unwritten_in_leaves(
    node_buf: &[u8],
    logical_block: u32,
) -> SysResult<Option<Vec<ExtentLeaf>>> {
    let hdr = ExtentHeader::parse(node_buf)?;
    let count = hdr.entries as usize;
    let mut out = Vec::with_capacity(count + 2);
    let mut changed = false;

    for i in 0..count {
        let leaf = ExtentLeaf::parse(&node_buf[12 + i * 12..]);
        let len = leaf.actual_len();
        let end = leaf.ee_block.saturating_add(len);
        if leaf.is_unwritten() && logical_block >= leaf.ee_block && logical_block < end {
            changed = true;
            if logical_block > leaf.ee_block {
                let left_len = (logical_block - leaf.ee_block) as u16;
                out.push(ExtentLeaf {
                    ee_block: leaf.ee_block,
                    ee_len: EXT4_INIT_MAX_LEN + left_len,
                    ee_start: leaf.ee_start,
                });
            }
            let mid_off = (logical_block - leaf.ee_block) as u64;
            out.push(ExtentLeaf {
                ee_block: logical_block,
                ee_len: 1,
                ee_start: leaf.ee_start + mid_off,
            });
            if logical_block + 1 < end {
                let right_len = (end - (logical_block + 1)) as u16;
                out.push(ExtentLeaf {
                    ee_block: logical_block + 1,
                    ee_len: EXT4_INIT_MAX_LEN + right_len,
                    ee_start: leaf.ee_start + mid_off + 1,
                });
            }
        } else {
            out.push(leaf);
        }
    }

    if changed {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

/// Truncate an inode's extent tree, freeing all physical data blocks with `logical >= keep_blocks`
/// as well as any external extent blocks that become empty.
pub fn truncate_extents(
    core: &mut Ext4Core,
    inode: &mut Ext4DiskInode,
    keep_blocks: u32,
) -> SysResult<()> {
    if !inode.uses_extents() {
        return Ok(());
    }
    let mut freed_blocks = 0u64;
    let mut root_copy = inode.block;
    truncate_node(core, inode, &mut root_copy, keep_blocks, &mut freed_blocks)?;
    inode.block = root_copy;

    // If depth > 0 and root now has 0 entries, reset root to empty depth-0 extent header.
    let hdr = ExtentHeader::parse(&inode.block)?;
    if hdr.depth > 0 && hdr.entries == 0 {
        inode.block.fill(0);
        ExtentHeader {
            magic: EXT4_EXT_MAGIC,
            entries: 0,
            max: 4,
            depth: 0,
            generation: 0,
        }
        .write(&mut inode.block);
    }

    let sectors_per_blk = (core.sb.block_size / 512) as u64;
    inode.blocks_512 = inode
        .blocks_512
        .saturating_sub(freed_blocks.saturating_mul(sectors_per_blk));
    Ok(())
}

fn truncate_node(
    core: &mut Ext4Core,
    inode: &Ext4DiskInode,
    node_buf: &mut [u8],
    keep_blocks: u32,
    freed_blocks: &mut u64,
) -> SysResult<()> {
    let mut hdr = ExtentHeader::parse(node_buf)?;
    let count = hdr.entries as usize;

    if hdr.depth == 0 {
        let mut kept = Vec::with_capacity(count);
        for i in 0..count {
            let mut leaf = ExtentLeaf::parse(&node_buf[12 + i * 12..]);
            let len = leaf.actual_len();
            let end = leaf.ee_block.saturating_add(len);
            if end <= keep_blocks {
                kept.push(leaf);
            } else if leaf.ee_block >= keep_blocks {
                // Free entire extent.
                for off in 0..len as u64 {
                    core.free_block(leaf.ee_start + off)?;
                    *freed_blocks += 1;
                }
            } else {
                // Partially shrink this extent.
                let new_len = keep_blocks - leaf.ee_block;
                for off in (new_len as u64)..(len as u64) {
                    core.free_block(leaf.ee_start + off)?;
                    *freed_blocks += 1;
                }
                leaf.ee_len = if leaf.is_unwritten() {
                    EXT4_INIT_MAX_LEN + new_len as u16
                } else {
                    new_len as u16
                };
                kept.push(leaf);
            }
        }
        hdr.entries = kept.len() as u16;
        hdr.write(node_buf);
        for (i, l) in kept.iter().enumerate() {
            l.write(&mut node_buf[12 + i * 12..]);
        }
        // Zero trailing unused slots.
        for i in kept.len()..count {
            node_buf[12 + i * 12..12 + (i + 1) * 12].fill(0);
        }
        return Ok(());
    }

    let mut kept_idx = Vec::with_capacity(count);
    for i in 0..count {
        let idx = ExtentIdx::parse(&node_buf[12 + i * 12..]);
        let mut child_buf = core.read_block(idx.ei_leaf)?;
        verify_extent_tail(core, inode, &child_buf)?;
        truncate_node(core, inode, &mut child_buf, keep_blocks, freed_blocks)?;
        let child_hdr = ExtentHeader::parse(&child_buf)?;
        if child_hdr.entries == 0 {
            core.free_block(idx.ei_leaf)?;
            *freed_blocks += 1;
        } else {
            stamp_extent_tail(core, inode, &mut child_buf);
            core.write_meta_block(idx.ei_leaf, child_buf);
            kept_idx.push(idx);
        }
    }
    hdr.entries = kept_idx.len() as u16;
    hdr.write(node_buf);
    for (i, idx) in kept_idx.iter().enumerate() {
        idx.write(&mut node_buf[12 + i * 12..]);
    }
    for i in kept_idx.len()..count {
        node_buf[12 + i * 12..12 + (i + 1) * 12].fill(0);
    }
    Ok(())
}
