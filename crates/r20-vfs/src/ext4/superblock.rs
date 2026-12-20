//! Ext4 Superblock and 32/64-byte Block Group Descriptor parsing & serialization.

use r20_core::errno::{Errno, SysResult};

use super::checksum::{crc16_ext4, crc32c_raw, group_desc_checksum, superblock_checksum};

pub const EXT4_SUPER_MAGIC: u16 = 0xEF53;
pub const EXT4_ROOT_INO: u32 = 2;

// Compatible feature flags
pub const COMPAT_HAS_JOURNAL: u32 = 0x0004;
pub const COMPAT_RESIZE_INODE: u32 = 0x0010;
pub const COMPAT_DIR_INDEX: u32 = 0x0020;

// Incompatible feature flags
pub const INCOMPAT_FILETYPE: u32 = 0x0002;
pub const INCOMPAT_META_BG: u32 = 0x0010;
pub const INCOMPAT_EXTENTS: u32 = 0x0040;
pub const INCOMPAT_64BIT: u32 = 0x0080;
pub const INCOMPAT_FLEX_BG: u32 = 0x0200;
pub const INCOMPAT_CSUM_SEED: u32 = 0x2000;
pub const INCOMPAT_INLINE_DATA: u32 = 0x8000;
pub const INCOMPAT_ENCRYPT: u32 = 0x0001_0000;

// Read-only compatible feature flags
pub const RO_COMPAT_SPARSE_SUPER: u32 = 0x0001;
pub const RO_COMPAT_LARGE_FILE: u32 = 0x0002;
pub const RO_COMPAT_HUGE_FILE: u32 = 0x0008;
pub const RO_COMPAT_GDT_CSUM: u32 = 0x0010;
pub const RO_COMPAT_DIR_NLINK: u32 = 0x0020;
pub const RO_COMPAT_EXTRA_ISIZE: u32 = 0x0040;
pub const RO_COMPAT_SPARSE_SUPER2: u32 = 0x0200;
pub const RO_COMPAT_METADATA_CSUM: u32 = 0x0400;

// Block group descriptor flags
pub const EXT4_BG_INODE_UNINIT: u16 = 0x0001;
pub const EXT4_BG_BLOCK_UNINIT: u16 = 0x0002;
pub const EXT4_BG_INODE_ZEROED: u16 = 0x0004;

// Superblock `s_flags`
pub const EXT2_FLAGS_SIGNED_HASH: u32 = 0x0001;
pub const EXT2_FLAGS_UNSIGNED_HASH: u32 = 0x0002;

#[inline]
pub(crate) fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub(crate) fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub(crate) fn write_u16_le(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub(crate) fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

/// Parsed ext4 superblock preserving the raw 1024-byte image for lossless write-back.
#[derive(Clone, Debug)]
pub struct Ext4Superblock {
    pub raw: [u8; 1024],
    pub inodes_count: u32,
    pub blocks_count: u64,
    pub r_blocks_count: u64,
    pub free_blocks_count: u64,
    pub free_inodes_count: u32,
    pub first_data_block: u32,
    pub block_size: usize,
    pub blocks_per_group: u32,
    pub inodes_per_group: u32,
    pub first_ino: u32,
    pub inode_size: usize,
    pub desc_size: usize,
    pub feature_compat: u32,
    pub feature_incompat: u32,
    pub feature_ro_compat: u32,
    pub uuid: [u8; 16],
    pub hash_seed: [u32; 4],
    pub def_hash_version: u8,
    pub want_extra_isize: u16,
    pub s_flags: u32,
    pub csum_seed: u32,
    pub reserved_gdt_blocks: u16,
    pub backup_bgs: [u32; 2],
}

impl Ext4Superblock {
    pub fn parse(raw: &[u8; 1024]) -> SysResult<Self> {
        let magic = read_u16_le(raw, 0x38);
        if magic != EXT4_SUPER_MAGIC {
            return Err(Errno::EINVAL);
        }

        let log_block_size = read_u32_le(raw, 0x18);
        if log_block_size > 6 {
            return Err(Errno::EINVAL);
        }
        let block_size = 1024usize << log_block_size;

        let rev_level = read_u32_le(raw, 0x4C);
        let feature_compat = read_u32_le(raw, 0x5C);
        let feature_incompat = read_u32_le(raw, 0x60);
        let feature_ro_compat = read_u32_le(raw, 0x64);

        if (feature_incompat & (INCOMPAT_INLINE_DATA | INCOMPAT_ENCRYPT)) != 0 {
            return Err(Errno::EOPNOTSUPP);
        }

        let is_64bit = (feature_incompat & INCOMPAT_64BIT) != 0;
        let has_metadata_csum = (feature_ro_compat & RO_COMPAT_METADATA_CSUM) != 0;

        if has_metadata_csum {
            let stored = read_u32_le(raw, 0x3FC);
            let calc = superblock_checksum(raw);
            if stored != calc {
                return Err(Errno::EIO);
            }
        }

        let inodes_count = read_u32_le(raw, 0x00);
        let blocks_lo = read_u32_le(raw, 0x04) as u64;
        let r_blocks_lo = read_u32_le(raw, 0x08) as u64;
        let free_blocks_lo = read_u32_le(raw, 0x0C) as u64;
        let free_inodes_count = read_u32_le(raw, 0x10);
        let first_data_block = read_u32_le(raw, 0x14);
        let blocks_per_group = read_u32_le(raw, 0x20);
        let inodes_per_group = read_u32_le(raw, 0x28);

        if blocks_per_group == 0 || inodes_per_group == 0 || inodes_count == 0 {
            return Err(Errno::EINVAL);
        }

        let (blocks_count, r_blocks_count, free_blocks_count) = if is_64bit {
            let blocks_hi = read_u32_le(raw, 0x150) as u64;
            let r_blocks_hi = read_u32_le(raw, 0x154) as u64;
            let free_blocks_hi = read_u32_le(raw, 0x158) as u64;
            (
                blocks_lo | (blocks_hi << 32),
                r_blocks_lo | (r_blocks_hi << 32),
                free_blocks_lo | (free_blocks_hi << 32),
            )
        } else {
            (blocks_lo, r_blocks_lo, free_blocks_lo)
        };

        let first_ino = if rev_level >= 1 {
            read_u32_le(raw, 0x54).max(11)
        } else {
            11
        };
        let inode_size = if rev_level >= 1 {
            read_u16_le(raw, 0x58) as usize
        } else {
            128
        };
        if inode_size < 128 || inode_size > block_size || !inode_size.is_power_of_two() {
            return Err(Errno::EINVAL);
        }

        let raw_desc_size = read_u16_le(raw, 0xFE) as usize;
        let desc_size = if is_64bit && raw_desc_size != 0 {
            if raw_desc_size < 64
                || raw_desc_size > 64
                || raw_desc_size > block_size
                || !raw_desc_size.is_power_of_two()
            {
                return Err(Errno::EINVAL);
            }
            raw_desc_size
        } else {
            if raw_desc_size != 0
                && (raw_desc_size < 32
                    || raw_desc_size > 64
                    || raw_desc_size > block_size
                    || !raw_desc_size.is_power_of_two())
            {
                return Err(Errno::EINVAL);
            }
            32
        };

        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&raw[0x68..0x78]);

        let hash_seed = [
            read_u32_le(raw, 0xEC),
            read_u32_le(raw, 0xF0),
            read_u32_le(raw, 0xF4),
            read_u32_le(raw, 0xF8),
        ];
        let def_hash_version = raw[0xFC];
        let want_extra_isize = read_u16_le(raw, 0x15E);
        let s_flags = read_u32_le(raw, 0x160);
        let reserved_gdt_blocks = read_u16_le(raw, 0xCE);
        let backup_bgs = [read_u32_le(raw, 0x25C), read_u32_le(raw, 0x260)];

        let csum_seed = if (feature_incompat & INCOMPAT_CSUM_SEED) != 0 {
            read_u32_le(raw, 0x270)
        } else {
            crc32c_raw(!0u32, &uuid)
        };

        Ok(Self {
            raw: *raw,
            inodes_count,
            blocks_count,
            r_blocks_count,
            free_blocks_count,
            free_inodes_count,
            first_data_block,
            block_size,
            blocks_per_group,
            inodes_per_group,
            first_ino,
            inode_size,
            desc_size,
            feature_compat,
            feature_incompat,
            feature_ro_compat,
            uuid,
            hash_seed,
            def_hash_version,
            want_extra_isize,
            s_flags,
            csum_seed,
            reserved_gdt_blocks,
            backup_bgs,
        })
    }

    #[inline]
    pub fn is_64bit(&self) -> bool {
        (self.feature_incompat & INCOMPAT_64BIT) != 0
    }

    #[inline]
    pub fn has_extents(&self) -> bool {
        (self.feature_incompat & INCOMPAT_EXTENTS) != 0
    }

    #[inline]
    pub fn has_filetype(&self) -> bool {
        (self.feature_incompat & INCOMPAT_FILETYPE) != 0
    }

    #[inline]
    pub fn has_metadata_csum(&self) -> bool {
        (self.feature_ro_compat & RO_COMPAT_METADATA_CSUM) != 0
    }

    #[inline]
    pub fn has_gdt_csum(&self) -> bool {
        (self.feature_ro_compat & RO_COMPAT_GDT_CSUM) != 0
    }

    #[inline]
    pub fn group_count(&self) -> u32 {
        let usable = self.blocks_count.saturating_sub(self.first_data_block as u64);
        let bpg = self.blocks_per_group as u64;
        ((usable + bpg - 1) / bpg) as u32
    }

    /// Block index where the Block Group Descriptor Table starts.
    #[inline]
    pub fn gdt_start_block(&self) -> u64 {
        if self.block_size == 1024 {
            2
        } else {
            1
        }
    }

    /// Return whether block group `group` stores a primary/backup superblock & GDT copy,
    /// matching Linux `ext4_bg_has_super`.
    pub fn bg_has_super(&self, group: u32) -> bool {
        if group == 0 {
            return true;
        }
        if (self.feature_ro_compat & RO_COMPAT_SPARSE_SUPER2) != 0 {
            return (self.backup_bgs[0] != 0 && group == self.backup_bgs[0])
                || (self.backup_bgs[1] != 0 && group == self.backup_bgs[1]);
        }
        if (self.feature_ro_compat & RO_COMPAT_SPARSE_SUPER) != 0 {
            if group == 1 {
                return true;
            }
            return is_power_of(group, 3) || is_power_of(group, 5) || is_power_of(group, 7);
        }
        true
    }

    /// Update mutable counters and recompute superblock CRC32C checksum.
    pub fn serialize(&mut self) -> [u8; 1024] {
        write_u32_le(&mut self.raw, 0x0C, self.free_blocks_count as u32);
        write_u32_le(&mut self.raw, 0x10, self.free_inodes_count);
        if self.is_64bit() {
            write_u32_le(
                &mut self.raw,
                0x158,
                (self.free_blocks_count >> 32) as u32,
            );
        }
        if self.has_metadata_csum() {
            let csum = superblock_checksum(&self.raw);
            write_u32_le(&mut self.raw, 0x3FC, csum);
        }
        self.raw
    }
}

#[inline]
fn is_power_of(mut n: u32, base: u32) -> bool {
    if n < base {
        return false;
    }
    while n % base == 0 {
        n /= base;
    }
    n == 1
}

/// Parsed 32-byte or 64-byte ext4 Block Group Descriptor.
#[derive(Clone, Debug)]
pub struct Ext4GroupDesc {
    pub raw: [u8; 64],
    pub block_bitmap: u64,
    pub inode_bitmap: u64,
    pub inode_table: u64,
    pub free_blocks_count: u32,
    pub free_inodes_count: u32,
    pub used_dirs_count: u32,
    pub flags: u16,
    pub itable_unused: u32,
    pub block_bitmap_csum: u32,
    pub inode_bitmap_csum: u32,
    pub checksum: u16,
}

impl Ext4GroupDesc {
    pub fn parse(raw_slice: &[u8], group: u32, sb: &Ext4Superblock) -> SysResult<Self> {
        let sz = sb.desc_size.min(64);
        if raw_slice.len() < sz || sz < 32 {
            return Err(Errno::EINVAL);
        }
        let mut raw = [0u8; 64];
        raw[..sz].copy_from_slice(&raw_slice[..sz]);

        let checksum = read_u16_le(&raw, 0x1E);
        if sb.has_metadata_csum() {
            let calc = group_desc_checksum(sb.csum_seed, group, &raw[..sz]);
            if calc != checksum {
                return Err(Errno::EIO);
            }
        }

        let bb_lo = read_u32_le(&raw, 0x00) as u64;
        let ib_lo = read_u32_le(&raw, 0x04) as u64;
        let it_lo = read_u32_le(&raw, 0x08) as u64;
        let fb_lo = read_u16_le(&raw, 0x0C) as u32;
        let fi_lo = read_u16_le(&raw, 0x0E) as u32;
        let ud_lo = read_u16_le(&raw, 0x10) as u32;
        let flags = read_u16_le(&raw, 0x12);
        let bbc_lo = read_u16_le(&raw, 0x18) as u32;
        let ibc_lo = read_u16_le(&raw, 0x1A) as u32;
        let iu_lo = read_u16_le(&raw, 0x1C) as u32;

        let (
            block_bitmap,
            inode_bitmap,
            inode_table,
            free_blocks_count,
            free_inodes_count,
            used_dirs_count,
            itable_unused,
            block_bitmap_csum,
            inode_bitmap_csum,
        ) = if sb.is_64bit() && sz >= 64 {
            let bb_hi = read_u32_le(&raw, 0x20) as u64;
            let ib_hi = read_u32_le(&raw, 0x24) as u64;
            let it_hi = read_u32_le(&raw, 0x28) as u64;
            let fb_hi = read_u16_le(&raw, 0x2C) as u32;
            let fi_hi = read_u16_le(&raw, 0x2E) as u32;
            let ud_hi = read_u16_le(&raw, 0x30) as u32;
            let iu_hi = read_u16_le(&raw, 0x32) as u32;
            let bbc_hi = read_u16_le(&raw, 0x38) as u32;
            let ibc_hi = read_u16_le(&raw, 0x3A) as u32;
            (
                bb_lo | (bb_hi << 32),
                ib_lo | (ib_hi << 32),
                it_lo | (it_hi << 32),
                fb_lo | (fb_hi << 16),
                fi_lo | (fi_hi << 16),
                ud_lo | (ud_hi << 16),
                iu_lo | (iu_hi << 16),
                bbc_lo | (bbc_hi << 16),
                ibc_lo | (ibc_hi << 16),
            )
        } else {
            (
                bb_lo, ib_lo, it_lo, fb_lo, fi_lo, ud_lo, iu_lo, bbc_lo, ibc_lo,
            )
        };

        Ok(Self {
            raw,
            block_bitmap,
            inode_bitmap,
            inode_table,
            free_blocks_count,
            free_inodes_count,
            used_dirs_count,
            flags,
            itable_unused,
            block_bitmap_csum,
            inode_bitmap_csum,
            checksum,
        })
    }

    pub fn serialize(&mut self, out: &mut [u8], group: u32, sb: &Ext4Superblock) {
        let sz = sb.desc_size.min(64);
        write_u32_le(&mut self.raw, 0x00, self.block_bitmap as u32);
        write_u32_le(&mut self.raw, 0x04, self.inode_bitmap as u32);
        write_u32_le(&mut self.raw, 0x08, self.inode_table as u32);
        write_u16_le(&mut self.raw, 0x0C, self.free_blocks_count as u16);
        write_u16_le(&mut self.raw, 0x0E, self.free_inodes_count as u16);
        write_u16_le(&mut self.raw, 0x10, self.used_dirs_count as u16);
        write_u16_le(&mut self.raw, 0x12, self.flags);
        write_u16_le(&mut self.raw, 0x18, self.block_bitmap_csum as u16);
        write_u16_le(&mut self.raw, 0x1A, self.inode_bitmap_csum as u16);
        write_u16_le(&mut self.raw, 0x1C, self.itable_unused as u16);

        if sb.is_64bit() && sz >= 64 {
            write_u32_le(&mut self.raw, 0x20, (self.block_bitmap >> 32) as u32);
            write_u32_le(&mut self.raw, 0x24, (self.inode_bitmap >> 32) as u32);
            write_u32_le(&mut self.raw, 0x28, (self.inode_table >> 32) as u32);
            write_u16_le(&mut self.raw, 0x2C, (self.free_blocks_count >> 16) as u16);
            write_u16_le(&mut self.raw, 0x2E, (self.free_inodes_count >> 16) as u16);
            write_u16_le(&mut self.raw, 0x30, (self.used_dirs_count >> 16) as u16);
            write_u16_le(&mut self.raw, 0x32, (self.itable_unused >> 16) as u16);
            write_u16_le(&mut self.raw, 0x38, (self.block_bitmap_csum >> 16) as u16);
            write_u16_le(&mut self.raw, 0x3A, (self.inode_bitmap_csum >> 16) as u16);
        }

        if sb.has_metadata_csum() {
            let csum = group_desc_checksum(sb.csum_seed, group, &self.raw[..sz]);
            self.checksum = csum;
            write_u16_le(&mut self.raw, 0x1E, csum);
        } else if sb.has_gdt_csum() {
            let mut c = crc16_ext4(!0u16, &sb.uuid);
            c = crc16_ext4(c, &group.to_le_bytes());
            c = crc16_ext4(c, &self.raw[..0x1E]);
            if sz > 0x20 {
                c = crc16_ext4(c, &self.raw[0x20..sz]);
            }
            self.checksum = c;
            write_u16_le(&mut self.raw, 0x1E, c);
        }

        out[..sz].copy_from_slice(&self.raw[..sz]);
    }
}
