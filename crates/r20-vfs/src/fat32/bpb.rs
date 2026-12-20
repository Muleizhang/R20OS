//! FAT32 BIOS Parameter Block (BPB) and FSInfo parsing/serialization.

use r20_core::errno::{Errno, SysResult};

#[inline]
fn u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Parsed FAT32 Boot Sector / BPB geometry.
#[derive(Clone, Debug)]
pub struct Fat32Bpb {
    pub bytes_per_sector: u32,
    pub sectors_per_cluster: u32,
    pub reserved_sectors: u32,
    pub num_fats: u32,
    pub total_sectors: u32,
    pub fat_size_sectors: u32,
    pub root_cluster: u32,
    pub fsinfo_sector: u32,
    pub cluster_size: usize,
    pub first_data_sector: u32,
    pub total_clusters: u32,
}

impl Fat32Bpb {
    pub fn parse(sector0: &[u8]) -> SysResult<Self> {
        if sector0.len() < 512 {
            return Err(Errno::EINVAL);
        }
        if sector0[510] != 0x55 || sector0[511] != 0xAA {
            return Err(Errno::EINVAL);
        }
        let bytes_per_sector = u16_le(sector0, 11) as u32;
        let sectors_per_cluster = sector0[13] as u32;
        let reserved_sectors = u16_le(sector0, 14) as u32;
        let num_fats = sector0[16] as u32;
        let root_entry_count = u16_le(sector0, 17);
        let tot16 = u16_le(sector0, 19) as u32;
        let fat16 = u16_le(sector0, 22) as u32;
        let tot32 = u32_le(sector0, 32);
        let fat32 = u32_le(sector0, 36);
        let root_cluster = u32_le(sector0, 44);
        let fsinfo_sector = u16_le(sector0, 48) as u32;

        if bytes_per_sector < 512
            || !bytes_per_sector.is_power_of_two()
            || sectors_per_cluster == 0
            || !sectors_per_cluster.is_power_of_two()
            || num_fats == 0
            || root_entry_count != 0
            || fat16 != 0
            || fat32 == 0
            || root_cluster < 2
        {
            return Err(Errno::EINVAL);
        }

        let total_sectors = if tot16 != 0 { tot16 } else { tot32 };
        let first_data_sector = reserved_sectors
            .checked_add(num_fats.checked_mul(fat32).ok_or(Errno::EINVAL)?)
            .ok_or(Errno::EINVAL)?;
        if total_sectors <= first_data_sector {
            return Err(Errno::EINVAL);
        }
        let data_sectors = total_sectors - first_data_sector;
        let total_clusters = data_sectors / sectors_per_cluster;
        if total_clusters < 2 {
            return Err(Errno::EINVAL);
        }

        let cluster_size = (bytes_per_sector as usize)
            .checked_mul(sectors_per_cluster as usize)
            .ok_or(Errno::EINVAL)?;

        Ok(Self {
            bytes_per_sector,
            sectors_per_cluster,
            reserved_sectors,
            num_fats,
            total_sectors,
            fat_size_sectors: fat32,
            root_cluster,
            fsinfo_sector,
            cluster_size,
            first_data_sector,
            total_clusters,
        })
    }

    /// Byte offset of FAT table copy `fat_idx` (`0..num_fats`).
    #[inline]
    pub fn fat_byte_offset(&self, fat_idx: u32) -> u64 {
        let sector = (self.reserved_sectors as u64)
            + (fat_idx as u64) * (self.fat_size_sectors as u64);
        sector * (self.bytes_per_sector as u64)
    }

    /// Byte offset of data cluster `cluster` (valid for `2..2 + total_clusters`).
    #[inline]
    pub fn cluster_byte_offset(&self, cluster: u32) -> SysResult<u64> {
        if cluster < 2 || cluster >= self.total_clusters.saturating_add(2) {
            return Err(Errno::EIO);
        }
        let sector = (self.first_data_sector as u64)
            + ((cluster - 2) as u64) * (self.sectors_per_cluster as u64);
        Ok(sector * (self.bytes_per_sector as u64))
    }

    /// Highest valid cluster number (exclusive).
    #[inline]
    pub fn max_cluster(&self) -> u32 {
        self.total_clusters.saturating_add(2)
    }
}

/// Optional FAT32 FSInfo free-cluster tracking hints.
#[derive(Clone, Debug)]
pub struct Fat32FsInfo {
    pub valid: bool,
    pub free_count: u32,
    pub next_free: u32,
}

impl Fat32FsInfo {
    pub fn parse(buf: &[u8]) -> Self {
        if buf.len() >= 512
            && u32_le(buf, 0) == 0x4161_5252
            && u32_le(buf, 484) == 0x6141_7272
            && u32_le(buf, 508) == 0xAA55_0000
        {
            let free_count = u32_le(buf, 488);
            let next_free = u32_le(buf, 492);
            Self {
                valid: true,
                free_count,
                next_free: if next_free >= 2 && next_free != 0xFFFF_FFFF {
                    next_free
                } else {
                    2
                },
            }
        } else {
            Self {
                valid: false,
                free_count: 0xFFFF_FFFF,
                next_free: 2,
            }
        }
    }

    pub fn update_sector(&self, buf: &mut [u8]) {
        if self.valid && buf.len() >= 512 {
            buf[488..492].copy_from_slice(&self.free_count.to_le_bytes());
            buf[492..496].copy_from_slice(&self.next_free.to_le_bytes());
        }
    }
}
