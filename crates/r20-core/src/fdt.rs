//! Zero-allocation Flattened Device Tree (FDT / DTB) parser for QEMU virt / ARM / RISC-V / LoongArch.

use crate::addr::PhysAddr;
use crate::errno::{Errno, SysResult};
use crate::hal::{MemRegion, MemRegionKind};

pub const FDT_MAGIC: u32 = 0xD00D_FEED;
const FDT_HEADER_SIZE: usize = 40;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;
const MAX_FDT_DEPTH: usize = 16;

#[inline]
fn read_be_u32(data: &[u8], off: usize) -> Option<u32> {
    let slice = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_be_u64(data: &[u8], off: usize) -> Option<u64> {
    let slice = data.get(off..off + 8)?;
    Some(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn cstr_at(data: &[u8], off: usize) -> Option<(&str, usize)> {
    let tail = data.get(off..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    let s = core::str::from_utf8(&tail[..nul]).ok()?;
    Some((s, nul + 1))
}

/// Parsed Flattened Device Tree blob borrowed directly from memory (zero heap allocations).
#[derive(Copy, Clone, Debug)]
pub struct Fdt<'a> {
    data: &'a [u8],
    off_dt_struct: usize,
    size_dt_struct: usize,
    off_dt_strings: usize,
    size_dt_strings: usize,
}

impl<'a> Fdt<'a> {
    /// Validate and parse an FDT blob from a byte slice.
    pub fn from_bytes(data: &'a [u8]) -> SysResult<Self> {
        if data.len() < FDT_HEADER_SIZE {
            return Err(Errno::EINVAL);
        }
        let magic = read_be_u32(data, 0).ok_or(Errno::EINVAL)?;
        if magic != FDT_MAGIC {
            return Err(Errno::EINVAL);
        }
        let totalsize = read_be_u32(data, 4).ok_or(Errno::EINVAL)? as usize;
        let off_dt_struct = read_be_u32(data, 8).ok_or(Errno::EINVAL)? as usize;
        let off_dt_strings = read_be_u32(data, 12).ok_or(Errno::EINVAL)? as usize;
        let size_dt_strings = read_be_u32(data, 32).ok_or(Errno::EINVAL)? as usize;
        let size_dt_struct = read_be_u32(data, 36).ok_or(Errno::EINVAL)? as usize;

        if totalsize < FDT_HEADER_SIZE || totalsize > data.len() {
            return Err(Errno::EINVAL);
        }
        if off_dt_struct.checked_add(size_dt_struct).map_or(true, |e| e > totalsize) {
            return Err(Errno::EINVAL);
        }
        if off_dt_strings.checked_add(size_dt_strings).map_or(true, |e| e > totalsize) {
            return Err(Errno::EINVAL);
        }

        Ok(Self {
            data: &data[..totalsize],
            off_dt_struct,
            size_dt_struct,
            off_dt_strings,
            size_dt_strings,
        })
    }

    /// Parse an FDT directly from a raw pointer in memory.
    ///
    /// # Safety
    /// `ptr` must point to a valid, readable FDT header and `totalsize` bytes of memory
    /// that remain valid for lifetime `'a`.
    pub unsafe fn from_ptr(ptr: *const u8) -> SysResult<Self> {
        if ptr.is_null() {
            return Err(Errno::EINVAL);
        }
        let hdr = core::slice::from_raw_parts(ptr, FDT_HEADER_SIZE);
        let magic = read_be_u32(hdr, 0).ok_or(Errno::EINVAL)?;
        if magic != FDT_MAGIC {
            return Err(Errno::EINVAL);
        }
        let totalsize = read_be_u32(hdr, 4).ok_or(Errno::EINVAL)? as usize;
        if totalsize < FDT_HEADER_SIZE || totalsize > (16 * 1024 * 1024) {
            return Err(Errno::EINVAL);
        }
        let slice = core::slice::from_raw_parts(ptr, totalsize);
        Self::from_bytes(slice)
    }

    #[inline]
    pub fn totalsize(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn struct_slice(&self) -> &'a [u8] {
        &self.data[self.off_dt_struct..self.off_dt_struct + self.size_dt_struct]
    }

    #[inline]
    fn strings_slice(&self) -> &'a [u8] {
        &self.data[self.off_dt_strings..self.off_dt_strings + self.size_dt_strings]
    }

    /// Walk all nodes in pre-order, invoking `f` for each node with its properties and path.
    pub fn walk<F>(&self, mut f: F)
    where
        F: FnMut(&FdtNode<'a>),
    {
        let st = self.struct_slice();
        let strings = self.strings_slice();
        let mut off = 0usize;
        let mut depth = 0usize;
        let mut path_stack: [&'a str; MAX_FDT_DEPTH] = [""; MAX_FDT_DEPTH];

        while let Some(token) = read_be_u32(st, off) {
            off += 4;
            match token {
                FDT_BEGIN_NODE => {
                    let Some((name, raw_len)) = cstr_at(st, off) else {
                        break;
                    };
                    off += align4(raw_len);
                    let props_off = off;

                    if depth < MAX_FDT_DEPTH {
                        path_stack[depth] = name;
                    }
                    let node = FdtNode {
                        name,
                        depth,
                        path_stack,
                        struct_slice: st,
                        strings_slice: strings,
                        props_off,
                    };
                    f(&node);
                    depth += 1;
                }
                FDT_PROP => {
                    let Some(prop_len) = read_be_u32(st, off) else {
                        break;
                    };
                    let Some(_nameoff) = read_be_u32(st, off + 4) else {
                        break;
                    };
                    off += 8 + align4(prop_len as usize);
                }
                FDT_END_NODE => {
                    depth = depth.saturating_sub(1);
                }
                FDT_NOP => {}
                FDT_END => break,
                _ => break,
            }
        }
    }

    /// Find the first node matching an absolute path such as `"/"`, `"/chosen"`, `"/cpus"`,
    /// or `"/soc/virtio_mmio@10001000"`.
    pub fn find_node(&self, path: &str) -> Option<FdtNode<'a>> {
        let mut found = None;
        self.walk(|node| {
            if found.is_none() && node.matches_path(path) {
                found = Some(*node);
            }
        });
        found
    }

    /// Collect all nodes matching a `compatible` string into `out`, returning the count written.
    pub fn find_compatible(&self, compat: &str, out: &mut [Option<FdtNode<'a>>]) -> usize {
        let mut count = 0;
        self.walk(|node| {
            if count < out.len() && node.is_compatible(compat) {
                out[count] = Some(*node);
                count += 1;
            }
        });
        count
    }

    /// Root `#address-cells` and `#size-cells` (defaults to `(2, 1)` per DT spec).
    pub fn root_cells(&self) -> (u32, u32) {
        if let Some(root) = self.find_node("/") {
            let ac = root.property("#address-cells").and_then(|p| p.as_u32()).unwrap_or(2);
            let sc = root.property("#size-cells").and_then(|p| p.as_u32()).unwrap_or(1);
            (ac, sc)
        } else {
            (2, 1)
        }
    }

    /// Extract physical RAM regions from `/memory*` nodes into `out`, returning count written.
    pub fn memory_regions(&self, out: &mut [MemRegion]) -> usize {
        let (addr_cells, size_cells) = self.root_cells();
        let mut count = 0;
        self.walk(|node| {
            if node.depth != 1 {
                return;
            }
            let is_mem = node
                .property("device_type")
                .and_then(|p| p.as_str())
                .map_or(false, |s| s == "memory")
                || node.name == "memory"
                || node.name.starts_with("memory@");
            if !is_mem {
                return;
            }
            for (base, len) in node.reg(addr_cells, size_cells) {
                if len > 0 && count < out.len() {
                    out[count] = MemRegion::new(PhysAddr(base), len, MemRegionKind::Usable);
                    count += 1;
                }
            }
        });
        count
    }

    /// Count CPU nodes under `/cpus`.
    pub fn cpu_count(&self) -> usize {
        let mut count = 0usize;
        self.walk(|node| {
            if node.depth == 2 && node.parent_name() == Some("cpus") {
                let is_cpu = node
                    .property("device_type")
                    .and_then(|p| p.as_str())
                    .map_or(false, |s| s == "cpu")
                    || node.name.starts_with("cpu@")
                    || node.name == "cpu";
                if is_cpu {
                    count += 1;
                }
            }
        });
        count
    }

    /// Return `/chosen/bootargs` command line string if present.
    pub fn chosen_bootargs(&self) -> Option<&'a str> {
        self.find_node("/chosen")?
            .property("bootargs")?
            .as_str()
    }

    /// Return `/chosen` initrd `(start_pa, len)` if `linux,initrd-start` & `linux,initrd-end` exist.
    pub fn chosen_initrd(&self) -> Option<(PhysAddr, u64)> {
        let chosen = self.find_node("/chosen")?;
        let start = chosen.property("linux,initrd-start")?.as_u64_or_u32()?;
        let end = chosen.property("linux,initrd-end")?.as_u64_or_u32()?;
        if end > start {
            Some((PhysAddr(start), end - start))
        } else {
            None
        }
    }
}

/// A single node in the Flattened Device Tree.
#[derive(Copy, Clone, Debug)]
pub struct FdtNode<'a> {
    pub name: &'a str,
    pub depth: usize,
    path_stack: [&'a str; MAX_FDT_DEPTH],
    struct_slice: &'a [u8],
    strings_slice: &'a [u8],
    props_off: usize,
}

impl<'a> FdtNode<'a> {
    #[inline]
    pub fn name(&self) -> &'a str {
        self.name
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.depth
    }

    #[inline]
    pub fn parent_name(&self) -> Option<&'a str> {
        if self.depth > 0 && self.depth - 1 < MAX_FDT_DEPTH {
            Some(self.path_stack[self.depth - 1])
        } else {
            None
        }
    }

    /// Check if this node's full path matches `path` (e.g. `"/chosen"` or `"/"`).
    pub fn matches_path(&self, path: &str) -> bool {
        if path == "/" {
            return self.depth == 0;
        }
        let trimmed = path.trim_start_matches('/').trim_end_matches('/');
        if trimmed.is_empty() {
            return self.depth == 0;
        }
        let mut idx = 1usize;
        for seg in trimmed.split('/') {
            if idx > self.depth || idx >= MAX_FDT_DEPTH || self.path_stack[idx] != seg {
                return false;
            }
            idx += 1;
        }
        idx == self.depth + 1
    }

    /// Iterate over all direct properties of this node.
    pub fn properties(&self) -> FdtPropIter<'a> {
        FdtPropIter {
            struct_slice: self.struct_slice,
            strings_slice: self.strings_slice,
            off: self.props_off,
        }
    }

    /// Lookup a direct property by name.
    pub fn property(&self, name: &str) -> Option<FdtProp<'a>> {
        self.properties().find(|p| p.name == name)
    }

    /// Return `true` if the node's `compatible` string list contains `needle`.
    pub fn is_compatible(&self, needle: &str) -> bool {
        let Some(prop) = self.property("compatible") else {
            return false;
        };
        for s in prop.value.split(|&b| b == 0) {
            if !s.is_empty() && s == needle.as_bytes() {
                return true;
            }
        }
        false
    }

    /// Parse the `reg` property as `(address, size)` pairs using `(addr_cells, size_cells)`.
    pub fn reg(&self, addr_cells: u32, size_cells: u32) -> RegIter<'a> {
        let data = self.property("reg").map(|p| p.value).unwrap_or(&[]);
        RegIter {
            data,
            off: 0,
            addr_cells: addr_cells as usize,
            size_cells: size_cells as usize,
        }
    }
}

/// A single FDT property `(name, raw big-endian value bytes)`.
#[derive(Copy, Clone, Debug)]
pub struct FdtProp<'a> {
    pub name: &'a str,
    pub value: &'a [u8],
}

impl<'a> FdtProp<'a> {
    #[inline]
    pub fn as_u32(&self) -> Option<u32> {
        if self.value.len() >= 4 {
            read_be_u32(self.value, 0)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        if self.value.len() >= 8 {
            read_be_u64(self.value, 0)
        } else {
            None
        }
    }

    /// Decode either an 8-byte `u64` or a 4-byte `u32` big-endian cell property.
    #[inline]
    pub fn as_u64_or_u32(&self) -> Option<u64> {
        match self.value.len() {
            8.. => read_be_u64(self.value, 0),
            4..=7 => read_be_u32(self.value, 0).map(|v| v as u64),
            _ => None,
        }
    }

    /// Decode a NUL-terminated UTF-8 string property.
    #[inline]
    pub fn as_str(&self) -> Option<&'a str> {
        let end = self
            .value
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.value.len());
        core::str::from_utf8(&self.value[..end]).ok()
    }
}

/// Zero-alloc iterator over an [`FdtNode`]'s direct properties.
pub struct FdtPropIter<'a> {
    struct_slice: &'a [u8],
    strings_slice: &'a [u8],
    off: usize,
}

impl<'a> Iterator for FdtPropIter<'a> {
    type Item = FdtProp<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let token = read_be_u32(self.struct_slice, self.off)?;
            self.off += 4;
            match token {
                FDT_NOP => continue,
                FDT_PROP => {
                    let len = read_be_u32(self.struct_slice, self.off)? as usize;
                    let nameoff = read_be_u32(self.struct_slice, self.off + 4)? as usize;
                    self.off += 8;
                    let value = self.struct_slice.get(self.off..self.off + len)?;
                    self.off += align4(len);
                    let (name, _) = cstr_at(self.strings_slice, nameoff)?;
                    return Some(FdtProp { name, value });
                }
                _ => {
                    // Encountered child node or end of current node: stop iterating properties.
                    self.off = self.struct_slice.len();
                    return None;
                }
            }
        }
    }
}

/// Zero-alloc iterator over `(address, size)` tuples encoded in a `reg` property.
pub struct RegIter<'a> {
    data: &'a [u8],
    off: usize,
    addr_cells: usize,
    size_cells: usize,
}

impl<'a> Iterator for RegIter<'a> {
    type Item = (u64, u64);

    fn next(&mut self) -> Option<Self::Item> {
        let entry_bytes = (self.addr_cells + self.size_cells) * 4;
        if entry_bytes == 0 || self.off + entry_bytes > self.data.len() {
            return None;
        }
        let mut addr = 0u64;
        for _ in 0..self.addr_cells {
            addr = (addr << 32) | (read_be_u32(self.data, self.off)? as u64);
            self.off += 4;
        }
        let mut size = 0u64;
        for _ in 0..self.size_cells {
            size = (size << 32) | (read_be_u32(self.data, self.off)? as u64);
            self.off += 4;
        }
        Some((addr, size))
    }
}
