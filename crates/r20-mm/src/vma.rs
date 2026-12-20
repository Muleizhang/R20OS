//! `BTreeMap`-backed interval-tree Virtual Memory Area (VMA) manager supporting
//! non-overlapping lookup, alignment-aware free-gap search, splitting, trimming,
//! protection updates, advisory hints (`madvise`), and automatic neighbor coalescing.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::Write;

use r20_core::addr::{align_down_u64, VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{MmapFlags, MmapProt, VmaKind};
use r20_core::vfs_iface::FileOps;

/// Linux `madvise(2)` advice constants (generic ABI across x86_64/aarch64/riscv64/loongarch64).
pub mod madv {
    pub const MADV_NORMAL: i32 = 0;
    pub const MADV_RANDOM: i32 = 1;
    pub const MADV_SEQUENTIAL: i32 = 2;
    pub const MADV_WILLNEED: i32 = 3;
    pub const MADV_DONTNEED: i32 = 4;
    pub const MADV_FREE: i32 = 8;
    pub const MADV_REMOVE: i32 = 9;
    pub const MADV_DONTFORK: i32 = 10;
    pub const MADV_DOFORK: i32 = 11;
    pub const MADV_HUGEPAGE: i32 = 14;
    pub const MADV_NOHUGEPAGE: i32 = 15;
}

/// Transparent Huge Page advisory policy for a VMA.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum HugePageAdvice {
    /// Follow the address space's default THP policy.
    #[default]
    Default,
    /// Explicitly prefer 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`).
    HugePage,
    /// Disable 2 MiB Transparent Huge Pages for this VMA (`MADV_NOHUGEPAGE`).
    NoHugePage,
}

/// Page access pattern hint for a VMA.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum AccessAdvice {
    #[default]
    Normal,
    Random,
    Sequential,
}

/// Combined per-VMA `madvise` state.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct VmaAdvice {
    pub hugepage: HugePageAdvice,
    pub access: AccessAdvice,
    pub dontfork: bool,
}

/// A single contiguous Virtual Memory Area `[start, end)`.
#[derive(Clone)]
pub struct Vma {
    pub start: VirtAddr,
    pub end: VirtAddr,
    pub prot: MmapProt,
    pub flags: MmapFlags,
    pub kind: VmaKind,
    pub file: Option<Arc<dyn FileOps>>,
    /// Byte offset into `file` corresponding to `self.start` (page-aligned when file-backed).
    pub file_offset: u64,
    pub advice: VmaAdvice,
}

impl core::fmt::Debug for Vma {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Vma")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("prot", &self.prot)
            .field("flags", &self.flags)
            .field("kind", &self.kind)
            .field("has_file", &self.file.is_some())
            .field("file_offset", &self.file_offset)
            .field("advice", &self.advice)
            .finish()
    }
}

impl Vma {
    #[inline]
    pub fn len(&self) -> u64 {
        self.end.as_u64().saturating_sub(self.start.as_u64())
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    #[inline]
    pub fn contains(&self, va: VirtAddr) -> bool {
        va >= self.start && va < self.end
    }

    #[inline]
    pub fn overlaps(&self, start: VirtAddr, end: VirtAddr) -> bool {
        self.start < end && start < self.end
    }

    #[inline]
    pub fn is_shared(&self) -> bool {
        self.flags.contains(MmapFlags::SHARED) || self.kind == VmaKind::Shared
    }

    #[inline]
    pub fn is_private(&self) -> bool {
        !self.is_shared()
    }

    #[inline]
    pub fn is_anonymous(&self) -> bool {
        self.file.is_none()
    }

    /// Return a sub-VMA restricted to `[sub_start, sub_end)` within `[self.start, self.end)`,
    /// automatically advancing `file_offset` for file-backed VMAs.
    pub fn subslice(&self, sub_start: VirtAddr, sub_end: VirtAddr) -> Self {
        debug_assert!(sub_start >= self.start && sub_end <= self.end && sub_start < sub_end);
        let delta = sub_start.as_u64() - self.start.as_u64();
        let file_offset = if self.file.is_some() {
            self.file_offset.saturating_add(delta)
        } else {
            0
        };
        Self {
            start: sub_start,
            end: sub_end,
            prot: self.prot,
            flags: self.flags,
            kind: self.kind,
            file: self.file.clone(),
            file_offset,
            advice: self.advice,
        }
    }

    /// Return `true` if `self` (on the left) can be coalesced with `right` (immediately adjacent).
    pub fn can_merge_with(&self, right: &Vma) -> bool {
        if self.end != right.start {
            return false;
        }
        if self.prot != right.prot
            || self.flags != right.flags
            || self.kind != right.kind
            || self.advice != right.advice
        {
            return false;
        }
        if self.kind == VmaKind::Vdso || self.kind == VmaKind::DeviceMmio {
            return false;
        }
        match (&self.file, &right.file) {
            (None, None) => true,
            (Some(f1), Some(f2)) => {
                Arc::ptr_eq(f1, f2) && self.file_offset.saturating_add(self.len()) == right.file_offset
            }
            _ => false,
        }
    }
}

/// Non-overlapping interval tree of [`Vma`]s backed by a `BTreeMap<u64, Vma>`.
#[derive(Clone, Default)]
pub struct VmaTree {
    map: BTreeMap<u64, Vma>,
}

impl VmaTree {
    pub const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &Vma> {
        self.map.values()
    }

    /// Format all VMAs in standard Linux `/proc/<pid>/maps` text format:
    /// `<start>-<end> <rwx><s|p> <offset> 00:00 0 [label]\n`.
    ///
    /// Strictly lock-free with respect to `FileOps` (never invokes `FileOps::stat` under the
    /// `AddressSpace` lock, preserving `LockRank::File (40) < LockRank::AddressSpace (60)`).
    pub fn format_maps(&self) -> String {
        let mut out = String::new();
        for vma in self.map.values() {
            let r = if vma.prot.contains(MmapProt::READ) { 'r' } else { '-' };
            let w = if vma.prot.contains(MmapProt::WRITE) { 'w' } else { '-' };
            let x = if vma.prot.contains(MmapProt::EXEC) { 'x' } else { '-' };
            let s = if vma.is_shared() { 's' } else { 'p' };
            let label = match vma.kind {
                VmaKind::Heap => "          [heap]",
                VmaKind::Stack => "          [stack]",
                VmaKind::Vdso => {
                    if vma.prot.contains(MmapProt::EXEC) {
                        "          [vdso]"
                    } else {
                        "          [vvar]"
                    }
                }
                _ => "",
            };
            let _ = writeln!(
                out,
                "{:08x}-{:08x} {}{}{}{} {:08x} 00:00 0{}",
                vma.start.as_u64(),
                vma.end.as_u64(),
                r,
                w,
                x,
                s,
                vma.file_offset,
                label,
            );
        }
        out
    }

    /// Look up the VMA containing `va` in O(log N).
    #[inline]
    pub fn find(&self, va: VirtAddr) -> Option<&Vma> {
        let (_, vma) = self.map.range(..=va.as_u64()).next_back()?;
        if va < vma.end {
            Some(vma)
        } else {
            None
        }
    }

    /// Mutable lookup of the VMA containing `va` in O(log N).
    pub fn find_mut(&mut self, va: VirtAddr) -> Option<&mut Vma> {
        let (_, vma) = self.map.range_mut(..=va.as_u64()).next_back()?;
        if va < vma.end {
            Some(vma)
        } else {
            None
        }
    }

    /// Return `true` if any existing VMA intersects `[start, end)` in O(log N).
    pub fn has_overlap(&self, start: VirtAddr, end: VirtAddr) -> bool {
        if start >= end {
            return false;
        }
        if let Some((_, prev)) = self.map.range(..start.as_u64()).next_back() {
            if prev.end > start {
                return true;
            }
        }
        if let Some((&next_start, _)) = self.map.range(start.as_u64()..end.as_u64()).next() {
            if next_start < end.as_u64() {
                return true;
            }
        }
        false
    }

    /// Return `true` iff every byte in `[start, end)` is covered by VMAs with zero gaps.
    pub fn covers_range(&self, start: VirtAddr, end: VirtAddr) -> bool {
        if start >= end {
            return true;
        }
        let mut cursor = start;
        if let Some((_, prev)) = self.map.range(..=start.as_u64()).next_back() {
            if prev.end > cursor {
                cursor = prev.end;
                if cursor >= end {
                    return true;
                }
            } else {
                return false;
            }
        } else {
            return false;
        }

        for (_, vma) in self.map.range(cursor.as_u64()..end.as_u64()) {
            if vma.start != cursor {
                return false;
            }
            cursor = vma.end;
            if cursor >= end {
                return true;
            }
        }
        cursor >= end
    }

    /// Collect clones of all VMAs overlapping `[start, end)` in ascending address order.
    pub fn overlapping(&self, start: VirtAddr, end: VirtAddr) -> Vec<Vma> {
        let mut out = Vec::new();
        if start >= end {
            return out;
        }
        if let Some((_, prev)) = self.map.range(..start.as_u64()).next_back() {
            if prev.end > start {
                out.push(prev.clone());
            }
        }
        for (_, vma) in self.map.range(start.as_u64()..end.as_u64()) {
            out.push(vma.clone());
        }
        out
    }

    /// Find an unmapped virtual address range of length `len` aligned to `align` within
    /// `[min_va, max_va)`. Honors `hint` if valid and free, otherwise allocates top-down.
    pub fn find_free_range(
        &self,
        hint: VirtAddr,
        len: usize,
        align: usize,
        min_va: VirtAddr,
        max_va: VirtAddr,
    ) -> Option<VirtAddr> {
        if len == 0 || !align.is_power_of_two() {
            return None;
        }
        let align_u64 = (align.max(PAGE_SIZE)) as u64;
        let len_u64 = (len as u64)
            .checked_add(PAGE_SIZE as u64 - 1)
            .map(|v| v & !(PAGE_SIZE as u64 - 1))?;
        if len_u64 == 0 || min_va >= max_va {
            return None;
        }

        // 1. Honor non-zero hint when aligned, in bounds, and free.
        if !hint.is_null() && hint.is_aligned(align_u64) && hint >= min_va {
            if let Some(hint_end) = hint.checked_add(len_u64) {
                if hint_end <= max_va && !self.has_overlap(hint, hint_end) {
                    return Some(hint);
                }
            }
        }

        // 2. Top-down search across gaps from `max_va` down to `min_va`.
        let min_u = min_va.as_u64();
        let mut cursor_end = max_va.as_u64();

        for (_, vma) in self.map.iter().rev() {
            let v_start = vma.start.as_u64();
            let v_end = vma.end.as_u64();
            if v_start >= cursor_end {
                continue;
            }
            if v_end < cursor_end {
                let gap_start = v_end.max(min_u);
                if cursor_end > gap_start && cursor_end - gap_start >= len_u64 {
                    let cand = align_down_u64(cursor_end - len_u64, align_u64);
                    if cand >= gap_start {
                        return Some(VirtAddr::new(cand));
                    }
                }
            }
            cursor_end = cursor_end.min(v_start);
            if cursor_end < min_u.saturating_add(len_u64) {
                return None;
            }
        }

        if cursor_end >= min_u && cursor_end - min_u >= len_u64 {
            let cand = align_down_u64(cursor_end - len_u64, align_u64);
            if cand >= min_u {
                return Some(VirtAddr::new(cand));
            }
        }
        None
    }

    /// Insert an already-validated, non-overlapping VMA directly (fast path for `clone_cow`
    /// copying an already-coalesced `VmaTree` without redundant overlap/merge probes).
    #[inline]
    pub(crate) fn insert_prevalidated(&mut self, vma: Vma) {
        debug_assert!(vma.start.is_page_aligned() && vma.end.is_page_aligned() && vma.start < vma.end);
        self.map.insert(vma.start.as_u64(), vma);
    }

    /// Insert a non-overlapping VMA and automatically merge with compatible adjacent neighbors.
    pub fn insert(&mut self, vma: Vma) -> SysResult<()> {
        if !vma.start.is_page_aligned() || !vma.end.is_page_aligned() || vma.start >= vma.end {
            return Err(Errno::EINVAL);
        }
        if self.has_overlap(vma.start, vma.end) {
            return Err(Errno::EEXIST);
        }
        let start = vma.start.as_u64();
        self.map.insert(start, vma);
        self.try_merge_around(start);
        Ok(())
    }

    /// Unmap/punch a range `[start, end)`, splitting or trimming any partially intersecting VMAs.
    /// Returns the exact clipped sub-VMAs that were removed, in ascending address order.
    pub fn remove_range(&mut self, start: VirtAddr, end: VirtAddr) -> Vec<Vma> {
        let mut removed = Vec::new();
        if start >= end {
            return removed;
        }

        let keys: Vec<u64> = self
            .overlapping(start, end)
            .into_iter()
            .map(|v| v.start.as_u64())
            .collect();

        for key in keys {
            let Some(vma) = self.map.remove(&key) else {
                continue;
            };
            let clip_start = vma.start.max(start);
            let clip_end = vma.end.min(end);
            if clip_start < clip_end {
                removed.push(vma.subslice(clip_start, clip_end));
            }

            if vma.start < start {
                let left = vma.subslice(vma.start, start);
                self.map.insert(left.start.as_u64(), left);
            }
            if end < vma.end {
                let right = vma.subslice(end, vma.end);
                self.map.insert(right.start.as_u64(), right);
            }
        }
        removed
    }

    /// Update protection flags over `[start, end)`, splitting boundaries and coalescing neighbors.
    ///
    /// Returns `Err(Errno::ENOMEM)` without modifying the tree if any part of `[start, end)` is
    /// unmapped. On success, returns each affected clipped VMA paired with its previous `MmapProt`.
    pub fn protect_range(
        &mut self,
        start: VirtAddr,
        end: VirtAddr,
        new_prot: MmapProt,
    ) -> SysResult<Vec<(Vma, MmapProt)>> {
        if !start.is_page_aligned() || !end.is_page_aligned() || start > end {
            return Err(Errno::EINVAL);
        }
        if start == end {
            return Ok(Vec::new());
        }
        if !self.covers_range(start, end) {
            return Err(Errno::ENOMEM);
        }

        let keys: Vec<u64> = self
            .overlapping(start, end)
            .into_iter()
            .map(|v| v.start.as_u64())
            .collect();

        let mut affected = Vec::with_capacity(keys.len());
        let mut inserted_keys = Vec::with_capacity(keys.len());

        for key in keys {
            let Some(vma) = self.map.remove(&key) else {
                continue;
            };
            let old_prot = vma.prot;
            let mid_start = vma.start.max(start);
            let mid_end = vma.end.min(end);

            if vma.start < mid_start {
                let left = vma.subslice(vma.start, mid_start);
                self.map.insert(left.start.as_u64(), left);
            }
            if mid_end < vma.end {
                let right = vma.subslice(mid_end, vma.end);
                self.map.insert(right.start.as_u64(), right);
            }

            let mut mid = vma.subslice(mid_start, mid_end);
            mid.prot = new_prot;
            affected.push((mid.clone(), old_prot));
            inserted_keys.push(mid.start.as_u64());
            self.map.insert(mid.start.as_u64(), mid);
        }

        for k in inserted_keys {
            self.try_merge_around(k);
        }
        Ok(affected)
    }

    /// Update advisory metadata over `[start, end)`, splitting boundaries and coalescing neighbors.
    pub fn advise_range<F>(&mut self, start: VirtAddr, end: VirtAddr, f: F) -> SysResult<()>
    where
        F: Fn(&mut VmaAdvice),
    {
        if !start.is_page_aligned() || !end.is_page_aligned() || start > end {
            return Err(Errno::EINVAL);
        }
        if start == end {
            return Ok(());
        }
        if !self.covers_range(start, end) {
            return Err(Errno::ENOMEM);
        }

        let keys: Vec<u64> = self
            .overlapping(start, end)
            .into_iter()
            .map(|v| v.start.as_u64())
            .collect();

        let mut inserted_keys = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(vma) = self.map.remove(&key) else {
                continue;
            };
            let mid_start = vma.start.max(start);
            let mid_end = vma.end.min(end);

            if vma.start < mid_start {
                let left = vma.subslice(vma.start, mid_start);
                self.map.insert(left.start.as_u64(), left);
            }
            if mid_end < vma.end {
                let right = vma.subslice(mid_end, vma.end);
                self.map.insert(right.start.as_u64(), right);
            }

            let mut mid = vma.subslice(mid_start, mid_end);
            f(&mut mid.advice);
            inserted_keys.push(mid.start.as_u64());
            self.map.insert(mid.start.as_u64(), mid);
        }

        for k in inserted_keys {
            self.try_merge_around(k);
        }
        Ok(())
    }

    /// Attempt to merge the VMA at `key` with its immediate predecessor and/or successor.
    pub fn try_merge_around(&mut self, mut key: u64) {
        if !self.map.contains_key(&key) {
            return;
        }

        // Try merging with immediate predecessor.
        if let Some((&prev_key, _)) = self.map.range(..key).next_back() {
            let can = {
                let prev = &self.map[&prev_key];
                let cur = &self.map[&key];
                prev.can_merge_with(cur)
            };
            if can {
                let cur = self.map.remove(&key).unwrap();
                if let Some(prev) = self.map.get_mut(&prev_key) {
                    prev.end = cur.end;
                }
                key = prev_key;
            }
        }

        // Try merging with immediate successors (loop in case multiple adjacent fragments coalesce).
        while let Some((&next_key, _)) = self.map.range((key + 1)..).next() {
            let can = {
                let cur = &self.map[&key];
                let next = &self.map[&next_key];
                cur.can_merge_with(next)
            };
            if can {
                let next = self.map.remove(&next_key).unwrap();
                if let Some(cur) = self.map.get_mut(&key) {
                    cur.end = next.end;
                }
            } else {
                break;
            }
        }
    }

    /// Verify all interval-tree invariants (sorted, non-overlapping, page-aligned, non-empty).
    pub fn verify_invariants(&self) -> bool {
        let mut prev_end = 0u64;
        for (&k, vma) in &self.map {
            if k != vma.start.as_u64() {
                return false;
            }
            if !vma.start.is_page_aligned() || !vma.end.is_page_aligned() || vma.start >= vma.end {
                return false;
            }
            if vma.start.as_u64() < prev_end {
                return false;
            }
            prev_end = vma.end.as_u64();
        }
        true
    }
}
