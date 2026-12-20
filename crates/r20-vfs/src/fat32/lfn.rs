//! FAT32 8.3 short filename & VFAT Long File Name (LFN) UTF-16LE codec.

use alloc::string::String;
use alloc::vec::Vec;

pub const ATTR_READ_ONLY: u8 = 0x01;
pub const ATTR_HIDDEN: u8 = 0x02;
pub const ATTR_SYSTEM: u8 = 0x04;
pub const ATTR_VOLUME_ID: u8 = 0x08;
pub const ATTR_DIRECTORY: u8 = 0x10;
pub const ATTR_ARCHIVE: u8 = 0x20;
pub const ATTR_LFN: u8 = ATTR_READ_ONLY | ATTR_HIDDEN | ATTR_SYSTEM | ATTR_VOLUME_ID;

/// Compute the 8-bit VFAT LFN checksum over an 11-byte 8.3 short name.
#[inline]
pub fn lfn_checksum(short11: &[u8; 11]) -> u8 {
    let mut sum: u8 = 0;
    for &b in short11 {
        sum = sum.rotate_right(1).wrapping_add(b);
    }
    sum
}

/// Check whether `ch` is a valid FAT 8.3 short-name character (uppercase ASCII / digits / allowed symbols).
fn is_valid_short_char(b: u8) -> bool {
    matches!(
        b,
        b'A'..=b'Z'
            | b'0'..=b'9'
            | b'$'
            | b'%'
            | b'\''
            | b'-'
            | b'_'
            | b'@'
            | b'~'
            | b'`'
            | b'!'
            | b'('
            | b')'
            | b'{'
            | b'}'
            | b'^'
            | b'#'
            | b'&'
    )
}

/// Decode an 11-byte FAT 8.3 short name into a readable filename, respecting NT lowercase flags.
pub fn decode_short_name(short11: &[u8; 11], nt_res: u8) -> String {
    let base_raw = &short11[0..8];
    let ext_raw = &short11[8..11];
    let base_len = base_raw
        .iter()
        .rposition(|&b| b != b' ')
        .map(|i| i + 1)
        .unwrap_or(0);
    let ext_len = ext_raw
        .iter()
        .rposition(|&b| b != b' ')
        .map(|i| i + 1)
        .unwrap_or(0);

    let lower_base = (nt_res & 0x08) != 0;
    let lower_ext = (nt_res & 0x10) != 0;

    let mut out = String::with_capacity(base_len + ext_len + 1);
    for (idx, &b) in base_raw[..base_len].iter().enumerate() {
        let b = if idx == 0 && b == 0x05 { 0xE5 } else { b };
        let c = if lower_base { b.to_ascii_lowercase() } else { b };
        out.push(c as char);
    }
    if ext_len > 0 {
        out.push('.');
        for &b in &ext_raw[..ext_len] {
            let c = if lower_ext { b.to_ascii_lowercase() } else { b };
            out.push(c as char);
        }
    }
    out
}

/// If `name` can be losslessly represented as a pure uppercase 8.3 entry without LFN, return it.
pub fn encode_exact_8_3(name: &str) -> Option<[u8; 11]> {
    if name.is_empty() || name.starts_with('.') || name.ends_with('.') || name.ends_with(' ') {
        return None;
    }
    let mut parts = name.split('.');
    let stem = parts.next()?;
    let ext = parts.next();
    if parts.next().is_some() {
        // More than one dot -> requires LFN.
        return None;
    }
    if stem.is_empty() || stem.len() > 8 {
        return None;
    }
    if let Some(e) = ext {
        if e.is_empty() || e.len() > 3 {
            return None;
        }
    }
    let mut out = [b' '; 11];
    for (i, &b) in stem.as_bytes().iter().enumerate() {
        if !is_valid_short_char(b) {
            return None;
        }
        out[i] = b;
    }
    if let Some(e) = ext {
        for (i, &b) in e.as_bytes().iter().enumerate() {
            if !is_valid_short_char(b) {
                return None;
            }
            out[8 + i] = b;
        }
    }
    Some(out)
}

/// Generate a collision-free 8.3 short name (with `~N` numeric tail) for a long filename.
pub fn generate_short_name(name: &str, existing: &[[u8; 11]]) -> ([u8; 11], bool) {
    if let Some(exact) = encode_exact_8_3(name) {
        if !existing.contains(&exact) {
            return (exact, false);
        }
    }

    let trimmed = name.trim_start_matches('.').trim_end_matches('.');
    let (stem_str, ext_str) = match trimmed.rfind('.') {
        Some(pos) => (&trimmed[..pos], &trimmed[pos + 1..]),
        None => (trimmed, ""),
    };

    let mut clean_stem = Vec::new();
    for b in stem_str.bytes() {
        let u = b.to_ascii_uppercase();
        if is_valid_short_char(u) && u != b' ' {
            clean_stem.push(u);
        }
    }
    if clean_stem.is_empty() {
        clean_stem.push(b'_');
    }

    let mut clean_ext = [b' '; 3];
    let mut ei = 0usize;
    for b in ext_str.bytes() {
        let u = b.to_ascii_uppercase();
        if is_valid_short_char(u) && u != b' ' {
            clean_ext[ei] = u;
            ei += 1;
            if ei == 3 {
                break;
            }
        }
    }

    for n in 1u32..999_999 {
        let suffix = alloc::format!("~{}", n);
        let suf_bytes = suffix.as_bytes();
        let prefix_max = 8usize.saturating_sub(suf_bytes.len());
        let prefix_len = clean_stem.len().min(prefix_max);

        let mut cand = [b' '; 11];
        cand[..prefix_len].copy_from_slice(&clean_stem[..prefix_len]);
        cand[prefix_len..prefix_len + suf_bytes.len()].copy_from_slice(suf_bytes);
        cand[8..11].copy_from_slice(&clean_ext);

        if !existing.contains(&cand) {
            return (cand, true);
        }
    }

    // Fallback (practically unreachable).
    let mut cand = [b' '; 11];
    cand[0] = b'F';
    cand[1] = b'~';
    cand[2] = b'1';
    (cand, true)
}

/// Extract the 13 UTF-16LE code units stored in a 32-byte VFAT LFN directory entry.
pub fn extract_lfn_utf16(entry: &[u8; 32]) -> [u16; 13] {
    let mut out = [0u16; 13];
    for i in 0..5 {
        out[i] = u16::from_le_bytes([entry[1 + i * 2], entry[2 + i * 2]]);
    }
    for i in 0..6 {
        out[5 + i] = u16::from_le_bytes([entry[14 + i * 2], entry[15 + i * 2]]);
    }
    for i in 0..2 {
        out[11 + i] = u16::from_le_bytes([entry[28 + i * 2], entry[29 + i * 2]]);
    }
    out
}

/// Decode a collected sequence of LFN UTF-16 code units (from entry #1..#N) into a Rust `String`.
pub fn decode_lfn_utf16(units: &[u16]) -> String {
    let end = units
        .iter()
        .position(|&u| u == 0x0000 || u == 0xFFFF)
        .unwrap_or(units.len());
    String::from_utf16_lossy(&units[..end])
}

/// Build the sequence of 32-byte VFAT LFN entries (in on-disk order: `0x40|N` down to `1`).
pub fn build_lfn_entries(name: &str, short11: &[u8; 11]) -> Vec<[u8; 32]> {
    let chk = lfn_checksum(short11);
    let mut units: Vec<u16> = name.encode_utf16().collect();
    // Append NUL terminator if length isn't an exact multiple of 13, then pad to multiple of 13 with 0xFFFF.
    if units.len() % 13 != 0 {
        units.push(0x0000);
        while units.len() % 13 != 0 {
            units.push(0xFFFF);
        }
    }
    let count = (units.len() / 13).max(1);
    let mut out = Vec::with_capacity(count);
    for seq in (1..=count).rev() {
        let base = (seq - 1) * 13;
        let mut raw = [0u8; 32];
        raw[0] = (seq as u8) | if seq == count { 0x40 } else { 0 };
        raw[11] = ATTR_LFN;
        raw[12] = 0;
        raw[13] = chk;
        raw[26] = 0;
        raw[27] = 0;
        for i in 0..5 {
            let b = units[base + i].to_le_bytes();
            raw[1 + i * 2] = b[0];
            raw[2 + i * 2] = b[1];
        }
        for i in 0..6 {
            let b = units[base + 5 + i].to_le_bytes();
            raw[14 + i * 2] = b[0];
            raw[15 + i * 2] = b[1];
        }
        for i in 0..2 {
            let b = units[base + 11 + i].to_le_bytes();
            raw[28 + i * 2] = b[0];
            raw[29 + i * 2] = b[1];
        }
        out.push(raw);
    }
    out
}

/// Case-insensitive FAT filename comparison.
#[inline]
pub fn fat_name_eq(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}
