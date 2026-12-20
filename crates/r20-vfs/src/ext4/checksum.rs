//! Pure-Rust Castagnoli CRC32C and CRC16 checksums for ext4 `metadata_csum` consistency.
//!
//! Matches Linux kernel `ext4_chksum()` (un-inverted CRC32C with reflected polynomial `0x82F63B78`
//! and initial accumulator `0xFFFF_FFFF`).

const CRC32C_POLY: u32 = 0x82F6_3B78;

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ CRC32C_POLY;
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Raw (un-inverted) ext4 CRC32C matching Linux `crypto_shash` `"crc32c"` with initial value `init`.
#[inline]
pub fn crc32c_raw(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ (b as u32)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

/// Legacy ext4 GDT CRC16 (polynomial `0x8005` reflected `0xA001`) for filesystems using
/// `RO_COMPAT_GDT_CSUM` without `RO_COMPAT_METADATA_CSUM`.
pub fn crc16_ext4(mut crc: u16, data: &[u8]) -> u16 {
    for &b in data {
        crc ^= b as u16;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xA001;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

/// Compute ext4 superblock checksum over bytes `[0..0x3FC]`.
#[inline]
pub fn superblock_checksum(sb_raw: &[u8; 1024]) -> u32 {
    crc32c_raw(!0u32, &sb_raw[..0x3FC])
}

/// Compute per-inode checksum seed: `crc32c(crc32c(csum_seed, le32(ino)), le32(gen))`.
#[inline]
pub fn inode_csum_seed(csum_seed: u32, ino: u32, generation: u32) -> u32 {
    let c = crc32c_raw(csum_seed, &ino.to_le_bytes());
    crc32c_raw(c, &generation.to_le_bytes())
}

/// Compute ext4 group descriptor `bg_checksum` (low 16 bits of CRC32C).
pub fn group_desc_checksum(csum_seed: u32, group: u32, desc: &[u8]) -> u16 {
    let mut c = crc32c_raw(csum_seed, &group.to_le_bytes());
    // Feed descriptor bytes with `bg_checksum` (+0x1E..+0x20) treated as zero.
    let csum_off = 0x1Eusize;
    if desc.len() >= csum_off + 2 {
        c = crc32c_raw(c, &desc[..csum_off]);
        c = crc32c_raw(c, &[0u8, 0u8]);
        c = crc32c_raw(c, &desc[csum_off + 2..]);
    } else {
        c = crc32c_raw(c, desc);
    }
    (c & 0xFFFF) as u16
}

/// Compute ext4 block or inode bitmap CRC32C checksum over `bitmap_bytes`.
#[inline]
pub fn bitmap_checksum(csum_seed: u32, bitmap_bytes: &[u8]) -> u32 {
    crc32c_raw(csum_seed, bitmap_bytes)
}

/// Compute ext4 inode CRC32C checksum (32-bit value split into `i_checksum_lo` and `i_checksum_hi`).
pub fn inode_checksum(
    csum_seed: u32,
    ino: u32,
    generation: u32,
    inode_raw: &[u8],
    extra_isize: u16,
) -> u32 {
    let mut c = inode_csum_seed(csum_seed, ino, generation);
    // Offset 0x7C..0x7E is `l_i_checksum_lo` (2 bytes).
    // Offset 0x82..0x84 is `i_checksum_hi` (2 bytes), valid when inode_size > 128 && extra_isize >= 4.
    let has_hi = inode_raw.len() >= 0x84 && extra_isize >= 4;
    if inode_raw.len() >= 0x7E {
        c = crc32c_raw(c, &inode_raw[..0x7C]);
        c = crc32c_raw(c, &[0u8, 0u8]);
        if has_hi {
            c = crc32c_raw(c, &inode_raw[0x7E..0x82]);
            c = crc32c_raw(c, &[0u8, 0u8]);
            c = crc32c_raw(c, &inode_raw[0x84..]);
        } else {
            c = crc32c_raw(c, &inode_raw[0x7E..]);
        }
    } else {
        c = crc32c_raw(c, inode_raw);
    }
    c
}

/// Compute ext4 linear directory block tail checksum (`block[0..block_size - 12]`).
#[inline]
pub fn dir_block_checksum(csum_seed: u32, dir_ino: u32, dir_gen: u32, block: &[u8]) -> u32 {
    let seed = inode_csum_seed(csum_seed, dir_ino, dir_gen);
    let len = block.len().saturating_sub(12);
    crc32c_raw(seed, &block[..len])
}

/// Compute ext4 external extent tree block tail checksum (`block[0..block_size - 4]`).
#[inline]
pub fn extent_block_checksum(csum_seed: u32, ino: u32, generation: u32, block: &[u8]) -> u32 {
    let seed = inode_csum_seed(csum_seed, ino, generation);
    let len = block.len().saturating_sub(4);
    crc32c_raw(seed, &block[..len])
}
