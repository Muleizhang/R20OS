//! FAT32 directory enumeration, lookup (8.3 & LFN), creation, deletion, and update.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};

use super::fat::{alloc_cluster, cluster_chain};
use super::lfn::{
    build_lfn_entries, decode_lfn_utf16, decode_short_name, extract_lfn_utf16, fat_name_eq,
    generate_short_name, lfn_checksum, ATTR_DIRECTORY, ATTR_LFN, ATTR_VOLUME_ID,
};
use super::Fat32Core;

/// Parsed directory entry inside a FAT32 directory cluster chain.
#[derive(Clone, Debug)]
pub struct FatDirEntry {
    pub name: String,
    pub short_name: [u8; 11],
    pub attr: u8,
    pub first_cluster: u32,
    pub size: u32,
    /// First slot index belonging to this entry (LFN start, or `short_slot` if no LFN).
    pub lfn_start_slot: usize,
    /// Slot index of the 32-byte 8.3 entry in the directory's linear slot stream.
    pub short_slot: usize,
}

impl FatDirEntry {
    #[inline]
    pub fn is_dir(&self) -> bool {
        (self.attr & ATTR_DIRECTORY) != 0
    }
}

/// Scan all valid entries in directory `dir_cluster` (assembling VFAT LFN entries).
pub fn scan_dir(core: &mut Fat32Core, dir_cluster: u32) -> SysResult<Vec<FatDirEntry>> {
    let chain = cluster_chain(core, dir_cluster)?;
    let slots_per_cluster = core.bpb.cluster_size / 32;
    let mut entries = Vec::new();

    // Pending LFN state accumulated across contiguous LFN entries.
    let mut lfn_chunks: Vec<(u8, [u16; 13])> = Vec::new();
    let mut lfn_chk: Option<u8> = None;
    let mut lfn_start_slot: Option<usize> = None;

    for (ci, &clus) in chain.iter().enumerate() {
        let buf = core.read_cluster(clus)?;
        for s in 0..slots_per_cluster {
            let global_slot = ci * slots_per_cluster + s;
            let raw: &[u8; 32] = buf[s * 32..(s + 1) * 32]
                .try_into()
                .map_err(|_| Errno::EIO)?;

            let first = raw[0];
            if first == 0x00 {
                // End of directory table.
                return Ok(entries);
            }
            if first == 0xE5 {
                // Deleted entry resets any partial LFN sequence.
                lfn_chunks.clear();
                lfn_chk = None;
                lfn_start_slot = None;
                continue;
            }

            let attr = raw[11];
            if attr == ATTR_LFN {
                let ord = raw[0];
                let seq = ord & 0x1F;
                let chk = raw[13];
                if (ord & 0x40) != 0 {
                    lfn_chunks.clear();
                    lfn_chk = Some(chk);
                    lfn_start_slot = Some(global_slot);
                }
                if lfn_chk == Some(chk) && seq >= 1 {
                    lfn_chunks.push((seq, extract_lfn_utf16(raw)));
                } else {
                    lfn_chunks.clear();
                    lfn_chk = None;
                    lfn_start_slot = None;
                }
                continue;
            }

            if (attr & ATTR_VOLUME_ID) != 0 {
                lfn_chunks.clear();
                lfn_chk = None;
                lfn_start_slot = None;
                continue;
            }

            let mut short_name = [0u8; 11];
            short_name.copy_from_slice(&raw[0..11]);
            let nt_res = raw[12];

            let (name, start_slot) = if !lfn_chunks.is_empty()
                && lfn_chk == Some(lfn_checksum(&short_name))
            {
                lfn_chunks.sort_by_key(|(seq, _)| *seq);
                let mut units = Vec::with_capacity(lfn_chunks.len() * 13);
                for (_, chunk) in &lfn_chunks {
                    units.extend_from_slice(chunk);
                }
                let decoded = decode_lfn_utf16(&units);
                (decoded, lfn_start_slot.unwrap_or(global_slot))
            } else {
                (decode_short_name(&short_name, nt_res), global_slot)
            };

            lfn_chunks.clear();
            lfn_chk = None;
            lfn_start_slot = None;

            let clus_hi = u16::from_le_bytes([raw[20], raw[21]]) as u32;
            let clus_lo = u16::from_le_bytes([raw[26], raw[27]]) as u32;
            let first_cluster = ((clus_hi << 16) | clus_lo) & 0x0FFF_FFFF;
            let size = u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]);

            entries.push(FatDirEntry {
                name,
                short_name,
                attr,
                first_cluster,
                size,
                lfn_start_slot: start_slot,
                short_slot: global_slot,
            });
        }
    }
    Ok(entries)
}

/// Case-insensitive lookup for `name` inside `dir_cluster` (matching both LFN and 8.3 alias).
pub fn find_entry(core: &mut Fat32Core, dir_cluster: u32, name: &str) -> SysResult<FatDirEntry> {
    let entries = scan_dir(core, dir_cluster)?;
    for e in entries {
        if fat_name_eq(&e.name, name) {
            return Ok(e);
        }
        let s83 = decode_short_name(&e.short_name, 0);
        if fat_name_eq(&s83, name) {
            return Ok(e);
        }
    }
    Err(Errno::ENOENT)
}

/// Write a single 32-byte directory slot at linear slot index `slot_idx` inside `dir_cluster`.
pub fn write_slot(
    core: &mut Fat32Core,
    dir_cluster: u32,
    slot_idx: usize,
    raw32: &[u8; 32],
) -> SysResult<()> {
    let chain = cluster_chain(core, dir_cluster)?;
    let slots_per_cluster = core.bpb.cluster_size / 32;
    let ci = slot_idx / slots_per_cluster;
    let s = slot_idx % slots_per_cluster;
    let clus = *chain.get(ci).ok_or(Errno::EIO)?;
    let mut buf = core.read_cluster(clus)?;
    buf[s * 32..(s + 1) * 32].copy_from_slice(raw32);
    core.write_cluster(clus, &buf)
}

/// Update cluster pointer, file size, and attribute byte on an existing 8.3 directory slot.
pub fn update_short_slot(
    core: &mut Fat32Core,
    dir_cluster: u32,
    short_slot: usize,
    first_cluster: u32,
    size: u32,
    attr: u8,
) -> SysResult<()> {
    let chain = cluster_chain(core, dir_cluster)?;
    let slots_per_cluster = core.bpb.cluster_size / 32;
    let ci = short_slot / slots_per_cluster;
    let s = short_slot % slots_per_cluster;
    let clus = *chain.get(ci).ok_or(Errno::EIO)?;
    let mut buf = core.read_cluster(clus)?;
    let slot = &mut buf[s * 32..(s + 1) * 32];
    slot[11] = attr;
    let hi = ((first_cluster >> 16) & 0xFFFF) as u16;
    let lo = (first_cluster & 0xFFFF) as u16;
    slot[20..22].copy_from_slice(&hi.to_le_bytes());
    slot[26..28].copy_from_slice(&lo.to_le_bytes());
    slot[28..32].copy_from_slice(&size.to_le_bytes());
    core.write_cluster(clus, &buf)
}

/// Delete all slots (`lfn_start_slot..=short_slot`) belonging to `entry` by marking `0xE5`.
pub fn delete_entry_slots(
    core: &mut Fat32Core,
    dir_cluster: u32,
    lfn_start_slot: usize,
    short_slot: usize,
) -> SysResult<()> {
    let chain = cluster_chain(core, dir_cluster)?;
    let slots_per_cluster = core.bpb.cluster_size / 32;
    for slot_idx in lfn_start_slot..=short_slot {
        let ci = slot_idx / slots_per_cluster;
        let s = slot_idx % slots_per_cluster;
        let clus = *chain.get(ci).ok_or(Errno::EIO)?;
        let mut buf = core.read_cluster(clus)?;
        buf[s * 32] = 0xE5;
        core.write_cluster(clus, &buf)?;
    }
    Ok(())
}

/// Create a new directory entry (8.3 + VFAT LFN if needed) in `dir_cluster`, extending the
/// directory's cluster chain if no contiguous run of free slots exists.
pub fn create_entry(
    core: &mut Fat32Core,
    dir_cluster: u32,
    name: &str,
    attr: u8,
    first_cluster: u32,
    size: u32,
) -> SysResult<FatDirEntry> {
    if name.is_empty() || name.len() > 255 || name == "." || name == ".." || name.contains('/') {
        return Err(Errno::EINVAL);
    }

    let existing_entries = scan_dir(core, dir_cluster)?;
    for e in &existing_entries {
        if fat_name_eq(&e.name, name) {
            return Err(Errno::EEXIST);
        }
    }
    let existing_shorts: Vec<[u8; 11]> = existing_entries.iter().map(|e| e.short_name).collect();
    let (short11, needs_lfn) = generate_short_name(name, &existing_shorts);
    let lfn_entries = if needs_lfn {
        build_lfn_entries(name, &short11)
    } else {
        Vec::new()
    };
    let total_needed = lfn_entries.len() + 1;

    // Build the 8.3 entry bytes.
    let mut short_raw = [0u8; 32];
    short_raw[0..11].copy_from_slice(&short11);
    short_raw[11] = attr;
    let hi = ((first_cluster >> 16) & 0xFFFF) as u16;
    let lo = (first_cluster & 0xFFFF) as u16;
    short_raw[20..22].copy_from_slice(&hi.to_le_bytes());
    short_raw[26..28].copy_from_slice(&lo.to_le_bytes());
    short_raw[28..32].copy_from_slice(&size.to_le_bytes());

    // Find `total_needed` contiguous free slots (0xE5 or 0x00) across the directory chain.
    let mut chain = cluster_chain(core, dir_cluster)?;
    let slots_per_cluster = core.bpb.cluster_size / 32;
    let mut run_start: Option<usize> = None;
    let mut run_len = 0usize;
    let mut hit_eod = false;

    'outer: for (ci, &clus) in chain.iter().enumerate() {
        let buf = core.read_cluster(clus)?;
        for s in 0..slots_per_cluster {
            let gslot = ci * slots_per_cluster + s;
            let b0 = buf[s * 32];
            if hit_eod || b0 == 0x00 || b0 == 0xE5 {
                if b0 == 0x00 {
                    hit_eod = true;
                }
                if run_start.is_none() {
                    run_start = Some(gslot);
                }
                run_len += 1;
                if run_len >= total_needed {
                    break 'outer;
                }
            } else {
                run_start = None;
                run_len = 0;
            }
        }
    }

    // Grow directory cluster chain until enough trailing free slots exist.
    while run_len < total_needed {
        let last = *chain.last().ok_or(Errno::EIO)?;
        let new_c = alloc_cluster(core, Some(last), true)?;
        if run_start.is_none() {
            run_start = Some(chain.len() * slots_per_cluster);
        }
        chain.push(new_c);
        run_len += slots_per_cluster;
    }

    let start_slot = run_start.ok_or(Errno::ENOSPC)?;
    for (i, lfn_raw) in lfn_entries.iter().enumerate() {
        write_slot(core, dir_cluster, start_slot + i, lfn_raw)?;
    }
    let short_slot = start_slot + lfn_entries.len();
    write_slot(core, dir_cluster, short_slot, &short_raw)?;

    Ok(FatDirEntry {
        name: String::from(name),
        short_name: short11,
        attr,
        first_cluster,
        size,
        lfn_start_slot: start_slot,
        short_slot,
    })
}

/// Populate a newly allocated subdirectory cluster with standard `.` and `..` entries.
pub fn init_subdir_cluster(
    core: &mut Fat32Core,
    dir_cluster: u32,
    parent_cluster: u32,
) -> SysResult<()> {
    let mut buf = vec![0u8; core.bpb.cluster_size];

    // "." -> self
    buf[0..11].copy_from_slice(b".          ");
    buf[11] = ATTR_DIRECTORY;
    buf[20..22].copy_from_slice(&(((dir_cluster >> 16) & 0xFFFF) as u16).to_le_bytes());
    buf[26..28].copy_from_slice(&((dir_cluster & 0xFFFF) as u16).to_le_bytes());

    // ".." -> parent (0 if parent is FAT32 root directory, per Microsoft FAT32 spec)
    let dotdot_clus = if parent_cluster == core.bpb.root_cluster {
        0u32
    } else {
        parent_cluster
    };
    buf[32..43].copy_from_slice(b"..         ");
    buf[43] = ATTR_DIRECTORY;
    buf[52..54].copy_from_slice(&(((dotdot_clus >> 16) & 0xFFFF) as u16).to_le_bytes());
    buf[58..60].copy_from_slice(&((dotdot_clus & 0xFFFF) as u16).to_le_bytes());

    core.write_cluster(dir_cluster, &buf)
}
