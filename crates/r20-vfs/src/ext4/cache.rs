//! O(1) open-addressed hash table + CLOCK eviction cache (zero `unsafe`, zero external crates).
//!
//! Replaces `BTreeMap + BTreeSet` dual-tree LRU caches in `ext4` with a single compact structure:
//! - O(1) lookups with 1-byte `referenced` bit update (zero tree mutations or rebalancing)
//! - O(1) amortized CLOCK eviction with pre-eviction callback (for dirty mmap writeback)
//! - Tombstone-free backward-shift deletion (zero hash table degradation over long uptimes)
//! - Lazy storage allocation (0 heap bytes until first insertion)

use alloc::vec;
use alloc::vec::Vec;

/// Hashable copyable cache key.
pub(crate) trait ClockKey: Copy + Eq {
    fn hash64(self) -> u64;
}

impl ClockKey for u64 {
    #[inline(always)]
    fn hash64(self) -> u64 {
        let mut x = self.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
}

impl ClockKey for (u32, u64) {
    #[inline(always)]
    fn hash64(self) -> u64 {
        let mixed = (self.0 as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ self.1.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed.hash64()
    }
}

struct ClockSlot<K, V> {
    key: K,
    val: V,
    referenced: bool,
}

/// Compact O(1) hash-indexed CLOCK cache bounded to `max_cap` entries.
pub(crate) struct ClockCache<K: ClockKey, V> {
    slots: Vec<ClockSlot<K, V>>,
    /// Open-addressed index table storing `slot_idx + 1` (`0` = empty). Always power-of-two len
    /// (or empty when no entries have been inserted yet).
    index: Vec<u32>,
    max_cap: usize,
    hand: usize,
}

impl<K: ClockKey, V> ClockCache<K, V> {
    pub fn new(max_cap: usize) -> Self {
        Self {
            slots: Vec::new(),
            index: Vec::new(),
            max_cap: max_cap.max(1),
            hand: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    fn find_table_pos(&self, key: K) -> Option<(usize, usize)> {
        let cap = self.index.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = (key.hash64() as usize) & mask;
        loop {
            let raw = self.index[pos];
            if raw == 0 {
                return None;
            }
            let slot_idx = (raw - 1) as usize;
            if self.slots[slot_idx].key == key {
                return Some((pos, slot_idx));
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    pub fn contains_key(&self, key: K) -> bool {
        self.find_table_pos(key).is_some()
    }

    /// Read-only O(1) lookup without touching the CLOCK reference bit.
    #[inline]
    pub fn peek(&self, key: K) -> Option<&V> {
        let (_, slot_idx) = self.find_table_pos(key)?;
        Some(&self.slots[slot_idx].val)
    }

    /// O(1) lookup that marks the entry as recently referenced for CLOCK eviction.
    #[inline]
    pub fn get(&mut self, key: K) -> Option<&V> {
        let (_, slot_idx) = self.find_table_pos(key)?;
        let slot = &mut self.slots[slot_idx];
        slot.referenced = true;
        Some(&slot.val)
    }

    fn insert_index_entry(index: &mut [u32], slots: &[ClockSlot<K, V>], key: K, slot_idx: usize) {
        let mask = index.len() - 1;
        let mut pos = (key.hash64() as usize) & mask;
        while index[pos] != 0 {
            debug_assert!(slots[(index[pos] - 1) as usize].key != key);
            pos = (pos + 1) & mask;
        }
        index[pos] = (slot_idx as u32) + 1;
    }

    fn ensure_index_capacity(&mut self, needed_entries: usize) {
        if self.index.len() >= needed_entries * 2 && !self.index.is_empty() {
            return;
        }
        let target = (needed_entries * 2)
            .max(64)
            .next_power_of_two();
        let mut new_index = vec![0u32; target];
        for (slot_idx, slot) in self.slots.iter().enumerate() {
            Self::insert_index_entry(&mut new_index, &self.slots, slot.key, slot_idx);
        }
        self.index = new_index;
    }

    /// Remove entry at hash-table position `del_pos` using backward-shift deletion (no tombstones).
    fn delete_index_pos(&mut self, mut del_pos: usize) {
        let mask = self.index.len() - 1;
        let mut cur = (del_pos + 1) & mask;
        loop {
            let raw = self.index[cur];
            if raw == 0 {
                self.index[del_pos] = 0;
                return;
            }
            let slot_idx = (raw - 1) as usize;
            let ideal = (self.slots[slot_idx].key.hash64() as usize) & mask;
            // Move `cur` back into `del_pos` if `del_pos` lies cyclically within `[ideal, cur)`.
            let dist_cur = cur.wrapping_sub(ideal) & mask;
            let dist_del = del_pos.wrapping_sub(ideal) & mask;
            if dist_del < dist_cur {
                self.index[del_pos] = raw;
                del_pos = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    /// Remove `key` in O(1), returning its value if present.
    pub fn remove(&mut self, key: K) -> Option<V> {
        let (table_pos, slot_idx) = self.find_table_pos(key)?;
        self.delete_index_pos(table_pos);
        let removed = self.slots.swap_remove(slot_idx);
        // If `swap_remove` moved the last slot into `slot_idx`, update its hash index entry.
        if slot_idx < self.slots.len() {
            let moved_key = self.slots[slot_idx].key;
            let mask = self.index.len() - 1;
            let mut pos = (moved_key.hash64() as usize) & mask;
            let old_raw = (self.slots.len() as u32) + 1;
            while self.index[pos] != 0 {
                if self.index[pos] == old_raw {
                    self.index[pos] = (slot_idx as u32) + 1;
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
        if self.slots.is_empty() {
            self.hand = 0;
        } else if self.hand >= self.slots.len() {
            self.hand = 0;
        }
        Some(removed.val)
    }

    /// Pick a victim key using the CLOCK algorithm without removing it yet (so callers can
    /// perform writeback while the victim's value is still accessible in the cache).
    pub fn pick_evict_victim(&mut self) -> Option<K> {
        let len = self.slots.len();
        if len < self.max_cap || len == 0 {
            return None;
        }
        if self.hand >= len {
            self.hand = 0;
        }
        loop {
            let slot = &mut self.slots[self.hand];
            if slot.referenced {
                slot.referenced = false;
                self.hand += 1;
                if self.hand >= len {
                    self.hand = 0;
                }
            } else {
                let victim = slot.key;
                self.hand += 1;
                if self.hand >= len {
                    self.hand = 0;
                }
                return Some(victim);
            }
        }
    }

    /// Insert or replace `(key, val)`. If the cache is full, evicts one CLOCK victim cleanly.
    pub fn insert(&mut self, key: K, val: V) {
        if let Some((_, slot_idx)) = self.find_table_pos(key) {
            let slot = &mut self.slots[slot_idx];
            slot.val = val;
            slot.referenced = true;
            return;
        }

        if self.slots.len() >= self.max_cap {
            if let Some(victim) = self.pick_evict_victim() {
                let _ = self.remove(victim);
            }
        }

        let next_len = self.slots.len() + 1;
        self.ensure_index_capacity(next_len);
        // Never let `Vec` doubling overshoot `max_cap` (prevents >4 MiB contiguous Buddy allocs).
        if self.slots.len() == self.slots.capacity() {
            let target_cap = (self.slots.capacity().saturating_mul(2))
                .max(64)
                .min(self.max_cap);
            let extra = target_cap.saturating_sub(self.slots.len());
            if extra > 0 {
                self.slots.reserve_exact(extra);
            }
        }
        let slot_idx = self.slots.len();
        self.slots.push(ClockSlot {
            key,
            val,
            referenced: true,
        });
        Self::insert_index_entry(&mut self.index, &self.slots, key, slot_idx);
    }

    /// Collect all cached keys matching `pred` (used for rare inode unlink/truncate invalidation).
    pub fn collect_keys_where(&self, mut pred: impl FnMut(K) -> bool) -> Vec<K> {
        let mut out = Vec::new();
        for slot in &self.slots {
            if pred(slot.key) {
                out.push(slot.key);
            }
        }
        out
    }
}
