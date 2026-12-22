//! 64-shard lock-striped directory entry cache (`Dcache`).
//!
//! Each shard is cache-line padded (`CachePadded`) and protected by an independent `RwSpinLock`
//! (`LockRank::Vfs`) so concurrent lookups across SMP cores do not contend on a single lock.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use r20_core::sync::{CachePadded, LockRank, RwSpinLock};
use r20_core::vfs_iface::{InodeId, InodeOps};

/// Number of independent cache-line-isolated lock stripes.
pub const DCACHE_SHARDS: usize = 64;

/// Maximum cached entries per shard before LRU eviction (64 * 64 = 4096 total dentries).
pub const MAX_ENTRIES_PER_SHARD: usize = 64;

/// Lookup key uniquely identifying a directory entry within a mount generation.
#[derive(Clone, Debug, Eq, PartialEq)]
struct DcacheKey {
    mount_id: u64,
    parent_ino: InodeId,
    name: String,
}

/// Immutable file-type classification cached alongside a dentry (POSIX forbids mutating an
/// existing inode's file type without unlink + recreate, which invalidates the dentry).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DcacheKind {
    pub known: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
}

#[derive(Clone)]
struct DcacheEntry {
    key: DcacheKey,
    inode: Arc<dyn InodeOps>,
    kind: DcacheKind,
    mount_gen: u64,
    last_used: u64,
}

struct DcacheShard {
    entries: Vec<DcacheEntry>,
}

impl DcacheShard {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

/// Snapshot of dentry cache hit/miss counters.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct DcacheStats {
    pub hits: u64,
    pub misses: u64,
    pub insertions: u64,
    pub evictions: u64,
    pub invalidations: u64,
}

/// 64-shard lock-striped directory entry cache.
pub struct Dcache {
    shards: [CachePadded<RwSpinLock<DcacheShard>>; DCACHE_SHARDS],
    clock: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    insertions: AtomicU64,
    evictions: AtomicU64,
    invalidations: AtomicU64,
}

impl Dcache {
    pub fn new() -> Self {
        Self {
            shards: core::array::from_fn(|_| {
                CachePadded::new(RwSpinLock::with_rank(DcacheShard::new(), LockRank::Vfs))
            }),
            clock: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            insertions: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            invalidations: AtomicU64::new(0),
        }
    }

    /// FNV-1a 64-bit hash mapping `(mount_id, parent_ino, name)` to a shard index in `0..64`.
    #[inline]
    fn shard_index(mount_id: u64, parent_ino: InodeId, name: &str) -> usize {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in mount_id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for b in parent_ino.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in name.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        ((h ^ (h >> 32)) as usize) & (DCACHE_SHARDS - 1)
    }

    /// Look up a cached child inode plus its cached immutable file-type flags.
    pub fn get_with_kind(
        &self,
        mount_id: u64,
        parent_ino: InodeId,
        name: &str,
        mount_gen: u64,
    ) -> Option<(Arc<dyn InodeOps>, DcacheKind)> {
        let idx = Self::shard_index(mount_id, parent_ino, name);
        let shard = self.shards[idx].read();
        for entry in &shard.entries {
            if entry.mount_gen == mount_gen
                && entry.key.mount_id == mount_id
                && entry.key.parent_ino == parent_ino
                && entry.key.name == name
            {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some((entry.inode.clone(), entry.kind));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Look up a cached child inode. Validates `mount_gen` so stale entries across mount/umount
    /// are never returned.
    pub fn get(
        &self,
        mount_id: u64,
        parent_ino: InodeId,
        name: &str,
        mount_gen: u64,
    ) -> Option<Arc<dyn InodeOps>> {
        self.get_with_kind(mount_id, parent_ino, name, mount_gen)
            .map(|(inode, _)| inode)
    }

    /// Insert or update a cached dentry with file-type flags, evicting the oldest entry if full.
    pub fn insert_with_kind(
        &self,
        mount_id: u64,
        parent_ino: InodeId,
        name: &str,
        mount_gen: u64,
        inode: Arc<dyn InodeOps>,
        kind: DcacheKind,
    ) {
        let idx = Self::shard_index(mount_id, parent_ino, name);
        let tick = self.clock.fetch_add(1, Ordering::Relaxed);
        let mut shard = self.shards[idx].write();

        if let Some(existing) = shard.entries.iter_mut().find(|e| {
            e.key.mount_id == mount_id && e.key.parent_ino == parent_ino && e.key.name == name
        }) {
            existing.inode = inode;
            existing.kind = kind;
            existing.mount_gen = mount_gen;
            existing.last_used = tick;
            return;
        }

        // Prune stale mount-gen entries first before evicting live LRU entries.
        shard.entries.retain(|e| e.mount_gen == mount_gen);

        if shard.entries.len() >= MAX_ENTRIES_PER_SHARD {
            if let Some((evict_idx, _)) = shard
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                shard.entries.swap_remove(evict_idx);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }

        shard.entries.push(DcacheEntry {
            key: DcacheKey {
                mount_id,
                parent_ino,
                name: String::from(name),
            },
            inode,
            kind,
            mount_gen,
            last_used: tick,
        });
        self.insertions.fetch_add(1, Ordering::Relaxed);
    }

    /// Insert or update a cached dentry in its shard, evicting the oldest entry if full.
    pub fn insert(
        &self,
        mount_id: u64,
        parent_ino: InodeId,
        name: &str,
        mount_gen: u64,
        inode: Arc<dyn InodeOps>,
    ) {
        self.insert_with_kind(
            mount_id,
            parent_ino,
            name,
            mount_gen,
            inode,
            DcacheKind::default(),
        );
    }

    /// Invalidate a specific `(mount_id, parent_ino, name)` entry.
    pub fn invalidate(&self, mount_id: u64, parent_ino: InodeId, name: &str) {
        let idx = Self::shard_index(mount_id, parent_ino, name);
        let mut shard = self.shards[idx].write();
        let before = shard.entries.len();
        shard.entries.retain(|e| {
            !(e.key.mount_id == mount_id && e.key.parent_ino == parent_ino && e.key.name == name)
        });
        if shard.entries.len() < before {
            self.invalidations
                .fetch_add((before - shard.entries.len()) as u64, Ordering::Relaxed);
        }
    }

    /// Invalidate all entries across all shards (e.g. after mount/umount or directory rename).
    pub fn invalidate_all(&self) {
        let mut removed = 0u64;
        for shard_lock in &self.shards {
            let mut shard = shard_lock.write();
            removed += shard.entries.len() as u64;
            shard.entries.clear();
        }
        if removed > 0 {
            self.invalidations.fetch_add(removed, Ordering::Relaxed);
        }
    }

    /// Total number of currently cached dentries across all 64 shards.
    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.read().entries.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> DcacheStats {
        DcacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            insertions: self.insertions.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            invalidations: self.invalidations.load(Ordering::Relaxed),
        }
    }
}

impl Default for Dcache {
    fn default() -> Self {
        Self::new()
    }
}
