//! FAT32 28-bit File Allocation Table cluster chain operations (read, write, alloc, free).

use alloc::vec;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};

use super::Fat32Core;

pub const FAT32_MASK: u32 = 0x0FFF_FFFF;
pub const FAT32_FREE: u32 = 0x0000_0000;
pub const FAT32_BAD: u32 = 0x0FFF_FFF7;
pub const FAT32_EOC_MIN: u32 = 0x0FFF_FFF8;
pub const FAT32_EOC_MARK: u32 = 0x0FFF_FFFF;

#[inline]
pub fn is_eoc(val: u32) -> bool {
    (val & FAT32_MASK) >= FAT32_EOC_MIN
}

/// Read the 28-bit FAT32 entry for `cluster` from FAT #0.
pub fn read_fat(core: &mut Fat32Core, cluster: u32) -> SysResult<u32> {
    if cluster < 2 || cluster >= core.bpb.max_cluster() {
        return Err(Errno::EIO);
    }
    let byte_off = core.bpb.fat_byte_offset(0) + (cluster as u64) * 4;
    let bps = core.bpb.bytes_per_sector as u64;
    let sec = byte_off / bps;
    let in_sec = (byte_off % bps) as usize;
    let data = core.read_sector(sec)?;
    let raw = u32::from_le_bytes([
        data[in_sec],
        data[in_sec + 1],
        data[in_sec + 2],
        data[in_sec + 3],
    ]);
    Ok(raw & FAT32_MASK)
}

/// Write a 28-bit FAT32 entry for `cluster` to ALL FAT copies, preserving the top 4 reserved bits.
pub fn write_fat(core: &mut Fat32Core, cluster: u32, val: u32) -> SysResult<()> {
    if cluster < 2 || cluster >= core.bpb.max_cluster() {
        return Err(Errno::EIO);
    }
    let bps = core.bpb.bytes_per_sector as u64;
    let num_fats = core.bpb.num_fats;
    for fi in 0..num_fats {
        let byte_off = core.bpb.fat_byte_offset(fi) + (cluster as u64) * 4;
        let sec = byte_off / bps;
        let in_sec = (byte_off % bps) as usize;
        let mut data = core.read_sector(sec)?;
        let old = u32::from_le_bytes([
            data[in_sec],
            data[in_sec + 1],
            data[in_sec + 2],
            data[in_sec + 3],
        ]);
        let updated = (old & !FAT32_MASK) | (val & FAT32_MASK);
        data[in_sec..in_sec + 4].copy_from_slice(&updated.to_le_bytes());
        core.write_sector(sec, data);
    }
    Ok(())
}

/// Traverse the FAT32 cluster chain starting at `first_cluster` (guarded against loops).
pub fn cluster_chain(core: &mut Fat32Core, first_cluster: u32) -> SysResult<Vec<u32>> {
    if first_cluster < 2 {
        return Ok(Vec::new());
    }
    let max_len = core.bpb.total_clusters as usize;
    let mut chain = Vec::new();
    let mut cur = first_cluster;
    while cur >= 2 && cur < core.bpb.max_cluster() {
        if chain.len() >= max_len {
            return Err(Errno::EIO);
        }
        chain.push(cur);
        let next = read_fat(core, cur)?;
        if next == FAT32_FREE || next == FAT32_BAD || is_eoc(next) {
            break;
        }
        cur = next;
    }
    Ok(chain)
}

/// Allocate one free cluster, link it after `prev_cluster` if given, mark EOC, and optionally zero.
pub fn alloc_cluster(
    core: &mut Fat32Core,
    prev_cluster: Option<u32>,
    zero_fill: bool,
) -> SysResult<u32> {
    let max_c = core.bpb.max_cluster();
    let total = core.bpb.total_clusters;
    let start = core.fsinfo.next_free.clamp(2, max_c - 1);

    let mut found = None;
    for step in 0..total {
        let c = 2 + ((start - 2 + step) % total);
        if read_fat(core, c)? == FAT32_FREE {
            found = Some(c);
            break;
        }
    }
    let new_c = found.ok_or(Errno::ENOSPC)?;

    write_fat(core, new_c, FAT32_EOC_MARK)?;
    if let Some(prev) = prev_cluster {
        write_fat(core, prev, new_c)?;
    }
    if zero_fill {
        let zeros = vec![0u8; core.bpb.cluster_size];
        core.write_cluster(new_c, &zeros)?;
    }

    core.fsinfo.next_free = if new_c + 1 < max_c { new_c + 1 } else { 2 };
    if core.fsinfo.free_count != 0xFFFF_FFFF && core.fsinfo.free_count > 0 {
        core.fsinfo.free_count -= 1;
    }
    core.fsinfo_dirty = true;
    Ok(new_c)
}

/// Free all clusters in the chain starting at `first_cluster`.
pub fn free_chain(core: &mut Fat32Core, first_cluster: u32) -> SysResult<()> {
    if first_cluster < 2 {
        return Ok(());
    }
    let chain = cluster_chain(core, first_cluster)?;
    for &c in &chain {
        write_fat(core, c, FAT32_FREE)?;
        if core.fsinfo.free_count != 0xFFFF_FFFF {
            core.fsinfo.free_count = core.fsinfo.free_count.saturating_add(1);
        }
    }
    if let Some(&first) = chain.first() {
        if first < core.fsinfo.next_free {
            core.fsinfo.next_free = first;
        }
    }
    core.fsinfo_dirty = true;
    Ok(())
}
