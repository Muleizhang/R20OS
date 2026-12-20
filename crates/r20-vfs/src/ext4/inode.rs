//! Ext4 on-disk inode parsing, serialization, and metadata checksum handling.

use alloc::vec;
use alloc::vec::Vec;

use r20_core::errno::{Errno, SysResult};
use r20_core::vfs_iface::FileMode;

use super::checksum::inode_checksum;
use super::superblock::{
    read_u16_le, read_u32_le, write_u16_le, write_u32_le, Ext4Superblock, RO_COMPAT_HUGE_FILE,
};

pub const EXT4_INDEX_FL: u32 = 0x0000_1000;
pub const EXT4_HUGE_FILE_FL: u32 = 0x0004_0000;
pub const EXT4_EXTENTS_FL: u32 = 0x0008_0000;

/// Parsed ext4 on-disk inode retaining the full raw inode buffer (128 or 256+ bytes).
#[derive(Clone, Debug)]
pub struct Ext4DiskInode {
    pub ino: u32,
    pub raw: Vec<u8>,
    pub mode: u16,
    pub uid: u32,
    pub gid: u32,
    pub size: u64,
    pub atime: u32,
    pub ctime: u32,
    pub mtime: u32,
    pub dtime: u32,
    pub links_count: u16,
    pub blocks_512: u64,
    pub flags: u32,
    pub block: [u8; 60],
    pub generation: u32,
    pub file_acl: u64,
    pub extra_isize: u16,
}

impl Ext4DiskInode {
    pub fn parse(ino: u32, raw_slice: &[u8], sb: &Ext4Superblock) -> SysResult<Self> {
        if raw_slice.len() < 128 {
            return Err(Errno::EINVAL);
        }
        let mut raw = vec![0u8; sb.inode_size];
        let copy_len = sb.inode_size.min(raw_slice.len());
        raw[..copy_len].copy_from_slice(&raw_slice[..copy_len]);

        let mode = read_u16_le(&raw, 0x00);
        let uid_lo = read_u16_le(&raw, 0x02) as u32;
        let size_lo = read_u32_le(&raw, 0x04) as u64;
        let atime = read_u32_le(&raw, 0x08);
        let ctime = read_u32_le(&raw, 0x0C);
        let mtime = read_u32_le(&raw, 0x10);
        let dtime = read_u32_le(&raw, 0x14);
        let gid_lo = read_u16_le(&raw, 0x18) as u32;
        let links_count = read_u16_le(&raw, 0x1A);
        let blocks_lo = read_u32_le(&raw, 0x1C) as u64;
        let flags = read_u32_le(&raw, 0x20);
        let mut block = [0u8; 60];
        block.copy_from_slice(&raw[0x28..0x64]);
        let generation = read_u32_le(&raw, 0x64);
        let file_acl_lo = read_u32_le(&raw, 0x68) as u64;
        let size_hi = read_u32_le(&raw, 0x6C) as u64;
        let blocks_hi = read_u16_le(&raw, 0x74) as u64;
        let file_acl_hi = read_u16_le(&raw, 0x76) as u64;
        let file_acl = file_acl_lo | (file_acl_hi << 32);
        let uid_hi = read_u16_le(&raw, 0x78) as u32;
        let gid_hi = read_u16_le(&raw, 0x7A) as u32;
        let csum_lo = read_u16_le(&raw, 0x7C) as u32;

        let extra_isize = if raw.len() >= 0x82 {
            read_u16_le(&raw, 0x80)
        } else {
            0
        };
        let csum_hi = if raw.len() >= 0x84 && extra_isize >= 4 {
            read_u16_le(&raw, 0x82) as u32
        } else {
            0
        };

        // Verify metadata checksum for allocated inodes.
        if sb.has_metadata_csum() && (mode != 0 || links_count != 0) {
            let calc = inode_checksum(sb.csum_seed, ino, generation, &raw, extra_isize);
            let stored = csum_lo | (csum_hi << 16);
            let mask = if raw.len() >= 0x84 && extra_isize >= 4 {
                0xFFFF_FFFF
            } else {
                0x0000_FFFF
            };
            if (calc & mask) != (stored & mask) {
                return Err(Errno::EIO);
            }
        }

        let is_reg = (mode as u32 & FileMode::S_IFMT) == FileMode::S_IFREG;
        let size = if is_reg {
            size_lo | (size_hi << 32)
        } else {
            size_lo
        };

        let raw_blocks = if (sb.feature_ro_compat & RO_COMPAT_HUGE_FILE) != 0 {
            blocks_lo | (blocks_hi << 32)
        } else {
            blocks_lo
        };
        let blocks_512 = if (flags & EXT4_HUGE_FILE_FL) != 0 {
            raw_blocks.saturating_mul((sb.block_size / 512) as u64)
        } else {
            raw_blocks
        };

        Ok(Self {
            ino,
            raw,
            mode,
            uid: uid_lo | (uid_hi << 16),
            gid: gid_lo | (gid_hi << 16),
            size,
            atime,
            ctime,
            mtime,
            dtime,
            links_count,
            blocks_512,
            flags,
            block,
            generation,
            file_acl,
            extra_isize,
        })
    }

    /// Create a fresh zero-initialized on-disk inode ready for writing.
    pub fn new_empty(
        ino: u32,
        mode: FileMode,
        uid: u32,
        gid: u32,
        links_count: u16,
        use_extents: bool,
        sb: &Ext4Superblock,
    ) -> Self {
        let raw = vec![0u8; sb.inode_size];
        let extra_isize = if sb.inode_size > 128 {
            sb.want_extra_isize.max(32).min((sb.inode_size - 128) as u16)
        } else {
            0
        };
        let mut block = [0u8; 60];
        let mut flags = 0u32;
        if use_extents {
            flags |= EXT4_EXTENTS_FL;
            // Empty root extent header: magic=0xF30A, entries=0, max=4, depth=0, gen=0.
            write_u16_le(&mut block, 0, 0xF30A);
            write_u16_le(&mut block, 2, 0);
            write_u16_le(&mut block, 4, 4);
            write_u16_le(&mut block, 6, 0);
            write_u32_le(&mut block, 8, 0);
        }
        Self {
            ino,
            raw,
            mode: mode.bits() as u16,
            uid,
            gid,
            size: 0,
            atime: 0,
            ctime: 0,
            mtime: 0,
            dtime: 0,
            links_count,
            blocks_512: 0,
            flags,
            block,
            generation: 1,
            file_acl: 0,
            extra_isize,
        }
    }

    #[inline]
    pub fn file_mode(&self) -> FileMode {
        FileMode::new(self.mode as u32)
    }

    #[inline]
    pub fn is_dir(&self) -> bool {
        self.file_mode().is_dir()
    }

    #[inline]
    pub fn is_reg(&self) -> bool {
        self.file_mode().is_reg()
    }

    #[inline]
    pub fn is_symlink(&self) -> bool {
        self.file_mode().is_symlink()
    }

    #[inline]
    pub fn uses_extents(&self) -> bool {
        (self.flags & EXT4_EXTENTS_FL) != 0
    }

    #[inline]
    pub fn is_htree_dir(&self) -> bool {
        self.is_dir() && (self.flags & EXT4_INDEX_FL) != 0
    }

    /// Return whether this symlink target is stored inline in `i_block[0..60]`, accounting
    /// for an external extended-attribute block (`i_file_acl != 0`) just like Linux
    /// `ext4_inode_is_fast_symlink`.
    #[inline]
    pub fn is_fast_symlink(&self, block_size: usize) -> bool {
        if !self.is_symlink() || self.size > 60 || self.uses_extents() {
            return false;
        }
        let ea_sectors = if self.file_acl != 0 {
            (block_size / 512) as u64
        } else {
            0
        };
        self.blocks_512 == ea_sectors
    }

    /// Serialize inode back to `sb.inode_size` bytes with updated CRC32C checksum.
    pub fn serialize(&mut self, sb: &Ext4Superblock) -> &[u8] {
        if self.raw.len() != sb.inode_size {
            self.raw.resize(sb.inode_size, 0);
        }
        write_u16_le(&mut self.raw, 0x00, self.mode);
        write_u16_le(&mut self.raw, 0x02, (self.uid & 0xFFFF) as u16);
        write_u32_le(&mut self.raw, 0x04, self.size as u32);
        write_u32_le(&mut self.raw, 0x08, self.atime);
        write_u32_le(&mut self.raw, 0x0C, self.ctime);
        write_u32_le(&mut self.raw, 0x10, self.mtime);
        write_u32_le(&mut self.raw, 0x14, self.dtime);
        write_u16_le(&mut self.raw, 0x18, (self.gid & 0xFFFF) as u16);
        write_u16_le(&mut self.raw, 0x1A, self.links_count);

        // Store `blocks_512` in 512-byte sectors (clearing EXT4_HUGE_FILE_FL for clean sector units).
        self.flags &= !EXT4_HUGE_FILE_FL;
        write_u32_le(&mut self.raw, 0x1C, self.blocks_512 as u32);
        write_u32_le(&mut self.raw, 0x20, self.flags);
        self.raw[0x28..0x64].copy_from_slice(&self.block);
        write_u32_le(&mut self.raw, 0x64, self.generation);

        if self.is_reg() {
            write_u32_le(&mut self.raw, 0x6C, (self.size >> 32) as u32);
        } else {
            write_u32_le(&mut self.raw, 0x6C, 0);
        }
        write_u16_le(&mut self.raw, 0x74, ((self.blocks_512 >> 32) & 0xFFFF) as u16);
        write_u16_le(&mut self.raw, 0x78, ((self.uid >> 16) & 0xFFFF) as u16);
        write_u16_le(&mut self.raw, 0x7A, ((self.gid >> 16) & 0xFFFF) as u16);

        if self.raw.len() >= 0x82 {
            write_u16_le(&mut self.raw, 0x80, self.extra_isize);
        }

        if sb.has_metadata_csum() {
            let csum = inode_checksum(
                sb.csum_seed,
                self.ino,
                self.generation,
                &self.raw,
                self.extra_isize,
            );
            write_u16_le(&mut self.raw, 0x7C, (csum & 0xFFFF) as u16);
            if self.raw.len() >= 0x84 && self.extra_isize >= 4 {
                write_u16_le(&mut self.raw, 0x82, ((csum >> 16) & 0xFFFF) as u16);
            }
        }

        &self.raw
    }
}
