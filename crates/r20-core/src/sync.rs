//! Synchronization primitives: strict lock ordering, ticket spinlocks, IRQ-safe locks,
//! RW spinlocks, seqlocks, cache-line padding, per-CPU storage, ring buffers, poll events,
//! and tokenized wait queues.

use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Deref, DerefMut, Not};
use core::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};

use crate::errno::{Errno, SysResult};
use crate::sched_iface::TaskId;

/// Maximum number of logical CPUs supported by per-CPU arrays.
pub const MAX_CPUS: usize = 64;

/// Strict lock ordering hierarchy. Lower numeric rank MUST be acquired before higher rank
/// when holding multiple locks simultaneously.
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum LockRank {
    /// Unranked / leaf-independent lock (default when rank is not specified).
    None = 0,
    Vfs = 10,
    Mount = 20,
    Inode = 30,
    File = 40,
    Socket = 50,
    AddressSpace = 60,
    PageTable = 70,
    Process = 80,
    Sched = 90,
    WaitQueue = 100,
    /// Slab / kernel heap allocator (may refill pages from [`Self::FrameAlloc`]).
    Heap = 110,
    /// Physical buddy frame allocator (acquired below [`Self::Heap`]).
    FrameAlloc = 120,
    Driver = 130,
    Console = 140,
    Irq = 150,
}

// --- Architecture hooks for IRQ save/restore and CPU ID ---

fn default_irq_save_disable() -> usize {
    0
}

fn default_irq_restore(_flags: usize) {}

fn default_cpu_id() -> usize {
    0
}

static IRQ_SAVE_FN: AtomicUsize = AtomicUsize::new(0);
static IRQ_RESTORE_FN: AtomicUsize = AtomicUsize::new(0);
static CPU_ID_FN: AtomicUsize = AtomicUsize::new(0);

/// Register architecture-specific IRQ save/disable and restore callbacks used by [`IrqSpinLock`].
/// Stores `restore` before `save_disable` so concurrent lockers never observe a mismatched pair.
pub fn register_irq_hooks(save_disable: fn() -> usize, restore: fn(usize)) {
    IRQ_RESTORE_FN.store(restore as usize, Ordering::Release);
    IRQ_SAVE_FN.store(save_disable as usize, Ordering::Release);
}

/// Register architecture-specific current CPU ID callback used by [`PerCpu`].
pub fn register_cpu_id_hook(cpu_id: fn() -> usize) {
    CPU_ID_FN.store(cpu_id as usize, Ordering::Release);
}

#[inline]
pub fn irq_save_disable() -> usize {
    let f = IRQ_SAVE_FN.load(Ordering::Acquire);
    if f == 0 {
        default_irq_save_disable()
    } else {
        // SAFETY: only ever written by `register_irq_hooks` with a valid `fn() -> usize`.
        let func: fn() -> usize = unsafe { core::mem::transmute(f) };
        func()
    }
}

#[inline]
pub fn irq_restore(flags: usize) {
    let f = IRQ_RESTORE_FN.load(Ordering::Acquire);
    if f == 0 {
        default_irq_restore(flags)
    } else {
        // SAFETY: only ever written by `register_irq_hooks` with a valid `fn(usize)`.
        let func: fn(usize) = unsafe { core::mem::transmute(f) };
        func(flags)
    }
}

#[inline]
pub fn current_cpu_id() -> usize {
    let f = CPU_ID_FN.load(Ordering::Acquire);
    if f == 0 {
        default_cpu_id()
    } else {
        // SAFETY: only ever written by `register_cpu_id_hook` with a valid `fn() -> usize`.
        let func: fn() -> usize = unsafe { core::mem::transmute(f) };
        func()
    }
}

// --- Fair ticket SpinLock ---

/// Fair ticket spinlock with optional [`LockRank`] metadata.
pub struct SpinLock<T: ?Sized> {
    next_ticket: AtomicUsize,
    serving: AtomicUsize,
    rank: LockRank,
    data: UnsafeCell<T>,
}

// SAFETY: SpinLock provides mutual exclusion across threads/CPUs.
unsafe impl<T: ?Sized + Send> Send for SpinLock<T> {}
unsafe impl<T: ?Sized + Send> Sync for SpinLock<T> {}

impl<T> SpinLock<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self::with_rank(val, LockRank::None)
    }

    #[inline]
    pub const fn with_rank(val: T, rank: LockRank) -> Self {
        Self {
            next_ticket: AtomicUsize::new(0),
            serving: AtomicUsize::new(0),
            rank,
            data: UnsafeCell::new(val),
        }
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.data.into_inner()
    }
}

impl<T: ?Sized> SpinLock<T> {
    #[inline]
    pub const fn rank(&self) -> LockRank {
        self.rank
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.next_ticket.load(Ordering::Relaxed) != self.serving.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn lock(&self) -> SpinLockGuard<'_, T> {
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        while self.serving.load(Ordering::Acquire) != ticket {
            if let Some(hal) = crate::services::hal() {
                hal.poll_tlb_shootdown();
            }
            core::hint::spin_loop();
        }
        SpinLockGuard {
            lock: self,
            _not_send: PhantomData,
        }
    }

    #[inline]
    pub fn try_lock(&self) -> Option<SpinLockGuard<'_, T>> {
        let serving = self.serving.load(Ordering::Acquire);
        if self
            .next_ticket
            .compare_exchange(
                serving,
                serving.wrapping_add(1),
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            Some(SpinLockGuard {
                lock: self,
                _not_send: PhantomData,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }

    #[inline]
    fn unlock(&self) {
        self.serving.fetch_add(1, Ordering::Release);
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for SpinLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_lock() {
            Some(guard) => f
                .debug_struct("SpinLock")
                .field("rank", &self.rank)
                .field("data", &&*guard)
                .finish(),
            None => f
                .debug_struct("SpinLock")
                .field("rank", &self.rank)
                .field("data", &"<locked>")
                .finish(),
        }
    }
}

impl<T: Default> Default for SpinLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

pub struct SpinLockGuard<'a, T: ?Sized> {
    lock: &'a SpinLock<T>,
    _not_send: PhantomData<*mut ()>,
}

impl<T: ?Sized> Deref for SpinLockGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: guard holds exclusive access.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T: ?Sized> DerefMut for SpinLockGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: guard holds exclusive access.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T: ?Sized> Drop for SpinLockGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.unlock();
    }
}

// --- IRQ-safe SpinLock ---

/// Ticket spinlock that disables local CPU interrupts while held and restores the previous
/// interrupt state upon drop. Safe to acquire from both task context and IRQ handlers.
pub struct IrqSpinLock<T: ?Sized> {
    inner: SpinLock<T>,
}

unsafe impl<T: ?Sized + Send> Send for IrqSpinLock<T> {}
unsafe impl<T: ?Sized + Send> Sync for IrqSpinLock<T> {}

impl<T> IrqSpinLock<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self {
            inner: SpinLock::new(val),
        }
    }

    #[inline]
    pub const fn with_rank(val: T, rank: LockRank) -> Self {
        Self {
            inner: SpinLock::with_rank(val, rank),
        }
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.inner.into_inner()
    }
}

impl<T: ?Sized> IrqSpinLock<T> {
    #[inline]
    pub const fn rank(&self) -> LockRank {
        self.inner.rank()
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.inner.is_locked()
    }

    #[inline]
    pub fn lock(&self) -> IrqSpinLockGuard<'_, T> {
        let irq_flags = irq_save_disable();
        let guard = self.inner.lock();
        IrqSpinLockGuard {
            guard: Some(guard),
            irq_flags,
            _not_send: PhantomData,
        }
    }

    #[inline]
    pub fn try_lock(&self) -> Option<IrqSpinLockGuard<'_, T>> {
        let irq_flags = irq_save_disable();
        match self.inner.try_lock() {
            Some(guard) => Some(IrqSpinLockGuard {
                guard: Some(guard),
                irq_flags,
                _not_send: PhantomData,
            }),
            None => {
                irq_restore(irq_flags);
                None
            }
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.inner.get_mut()
    }
}

impl<T: Default> Default for IrqSpinLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

pub struct IrqSpinLockGuard<'a, T: ?Sized> {
    guard: Option<SpinLockGuard<'a, T>>,
    irq_flags: usize,
    _not_send: PhantomData<*mut ()>,
}

impl<T: ?Sized> Deref for IrqSpinLockGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        self.guard.as_ref().unwrap()
    }
}

impl<T: ?Sized> DerefMut for IrqSpinLockGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_mut().unwrap()
    }
}

impl<T: ?Sized> Drop for IrqSpinLockGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // Release spinlock BEFORE restoring interrupts.
        drop(self.guard.take());
        irq_restore(self.irq_flags);
    }
}

// --- Reader-Writer SpinLock ---

const RW_WRITER: usize = 1 << (usize::BITS - 1);
const RW_WRITER_WAIT: usize = 1 << (usize::BITS - 2);
const RW_READER_MASK: usize = !(RW_WRITER | RW_WRITER_WAIT);

/// Reader-writer spinlock supporting multiple concurrent readers or a single exclusive writer.
pub struct RwSpinLock<T: ?Sized> {
    state: AtomicUsize,
    rank: LockRank,
    data: UnsafeCell<T>,
}

unsafe impl<T: ?Sized + Send> Send for RwSpinLock<T> {}
unsafe impl<T: ?Sized + Send + Sync> Sync for RwSpinLock<T> {}

impl<T> RwSpinLock<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self::with_rank(val, LockRank::None)
    }

    #[inline]
    pub const fn with_rank(val: T, rank: LockRank) -> Self {
        Self {
            state: AtomicUsize::new(0),
            rank,
            data: UnsafeCell::new(val),
        }
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.data.into_inner()
    }
}

impl<T: ?Sized> RwSpinLock<T> {
    #[inline]
    pub const fn rank(&self) -> LockRank {
        self.rank
    }

    #[inline]
    pub fn try_read(&self) -> Option<RwSpinLockReadGuard<'_, T>> {
        let s = self.state.load(Ordering::Relaxed);
        if (s & (RW_WRITER | RW_WRITER_WAIT)) != 0 || (s & RW_READER_MASK) == RW_READER_MASK {
            return None;
        }
        if self
            .state
            .compare_exchange(s, s + 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(RwSpinLockReadGuard {
                lock: self,
                _not_send: PhantomData,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn read(&self) -> RwSpinLockReadGuard<'_, T> {
        loop {
            let s = self.state.load(Ordering::Relaxed);
            if (s & (RW_WRITER | RW_WRITER_WAIT)) == 0 && (s & RW_READER_MASK) < RW_READER_MASK {
                if self
                    .state
                    .compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return RwSpinLockReadGuard {
                        lock: self,
                        _not_send: PhantomData,
                    };
                }
            } else {
                core::hint::spin_loop();
            }
        }
    }

    #[inline]
    pub fn try_write(&self) -> Option<RwSpinLockWriteGuard<'_, T>> {
        if self
            .state
            .compare_exchange(0, RW_WRITER, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(RwSpinLockWriteGuard {
                lock: self,
                _not_send: PhantomData,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn write(&self) -> RwSpinLockWriteGuard<'_, T> {
        loop {
            let s = self.state.load(Ordering::Relaxed);
            if (s & !RW_WRITER_WAIT) == 0 {
                if self
                    .state
                    .compare_exchange_weak(s, RW_WRITER, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return RwSpinLockWriteGuard {
                        lock: self,
                        _not_send: PhantomData,
                    };
                }
            } else {
                if (s & RW_WRITER_WAIT) == 0 {
                    let _ = self.state.compare_exchange_weak(
                        s,
                        s | RW_WRITER_WAIT,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
                core::hint::spin_loop();
            }
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }
}

impl<T: Default> Default for RwSpinLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

pub struct RwSpinLockReadGuard<'a, T: ?Sized> {
    lock: &'a RwSpinLock<T>,
    _not_send: PhantomData<*mut ()>,
}

impl<T: ?Sized> Deref for RwSpinLockReadGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        unsafe { &*self.lock.data.get() }
    }
}

impl<T: ?Sized> Drop for RwSpinLockReadGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.state.fetch_sub(1, Ordering::Release);
    }
}

pub struct RwSpinLockWriteGuard<'a, T: ?Sized> {
    lock: &'a RwSpinLock<T>,
    _not_send: PhantomData<*mut ()>,
}

impl<T: ?Sized> Deref for RwSpinLockWriteGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        unsafe { &*self.lock.data.get() }
    }
}

impl<T: ?Sized> DerefMut for RwSpinLockWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T: ?Sized> Drop for RwSpinLockWriteGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.state.fetch_and(!RW_WRITER, Ordering::Release);
    }
}

// --- SeqLock ---

/// Lock-free-reader sequence lock for small `Copy` data (e.g. timekeeping / vDSO data).
pub struct SeqLock<T: Copy> {
    seq: AtomicU64,
    writer: IrqSpinLock<()>,
    data: UnsafeCell<T>,
}

unsafe impl<T: Copy + Send> Send for SeqLock<T> {}
unsafe impl<T: Copy + Send> Sync for SeqLock<T> {}

impl<T: Copy> SeqLock<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self {
            seq: AtomicU64::new(0),
            writer: IrqSpinLock::new(()),
            data: UnsafeCell::new(val),
        }
    }

    /// Read a consistent snapshot without blocking writers.
    /// Reads into `MaybeUninit<T>` and only materializes `T` after verifying `s1 == s2`.
    #[inline]
    pub fn read(&self) -> T {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            // SAFETY: Reading into `MaybeUninit<T>` avoids materializing an invalid bit pattern
            // for `bool`/enum fields if a concurrent writer tears the memory; `assume_init` is
            // reached only when `s1 == s2`, proving no writer overlapped the read.
            let val = unsafe {
                core::ptr::read_volatile(self.data.get() as *const MaybeUninit<T>)
            };
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return unsafe { val.assume_init() };
            }
            core::hint::spin_loop();
        }
    }

    /// Atomically replace the stored value.
    #[inline]
    pub fn write(&self, val: T) {
        let _guard = self.writer.lock();
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        unsafe {
            core::ptr::write_volatile(self.data.get(), val);
        }
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Update the stored value in place under the writer lock.
    #[inline]
    pub fn update<F: FnOnce(&mut T)>(&self, f: F) {
        let _guard = self.writer.lock();
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        unsafe {
            let mut val = core::ptr::read_volatile(self.data.get());
            f(&mut val);
            core::ptr::write_volatile(self.data.get(), val);
        }
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    pub fn seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }
}

// --- CachePadded & PerCpu ---

/// Cache-line aligned (64-byte) wrapper to prevent false sharing across SMP cores.
#[repr(align(64))]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CachePadded<T>(pub T);

impl<T> CachePadded<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self(val)
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Per-CPU cache-line-isolated array indexed by current CPU ID (`0..MAX_CPUS`).
pub struct PerCpu<T> {
    slots: [CachePadded<T>; MAX_CPUS],
}

impl<T: Copy> PerCpu<T> {
    #[inline]
    pub const fn new_const(val: T) -> Self {
        Self {
            slots: [CachePadded(val); MAX_CPUS],
        }
    }
}

impl<T> PerCpu<T> {
    #[inline]
    pub const fn from_array(slots: [CachePadded<T>; MAX_CPUS]) -> Self {
        Self { slots }
    }

    #[inline]
    pub fn from_fn<F: FnMut(usize) -> T>(mut f: F) -> Self {
        Self {
            slots: core::array::from_fn(|i| CachePadded::new(f(i))),
        }
    }

    /// Return a reference to the current CPU's slot.
    #[inline]
    pub fn get(&self) -> &T {
        let cpu = current_cpu_id() % MAX_CPUS;
        &self.slots[cpu]
    }

    /// Return a reference to CPU `cpu`'s slot.
    #[inline]
    pub fn get_cpu(&self, cpu: usize) -> &T {
        &self.slots[cpu % MAX_CPUS]
    }

    /// Iterate over all `MAX_CPUS` slots.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().map(|s| &s.0)
    }
}

// --- RingBuf ---

/// Bounded FIFO ring buffer backed by a contiguous heap buffer.
pub struct RingBuf<T> {
    buf: Vec<MaybeUninit<T>>,
    head: usize,
    tail: usize,
    len: usize,
}

impl<T> RingBuf<T> {
    /// Allocate a ring buffer holding up to `capacity` elements.
    pub fn with_capacity(capacity: usize) -> Self {
        let mut buf = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            buf.push(MaybeUninit::uninit());
        }
        Self {
            buf,
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn free_space(&self) -> usize {
        self.buf.len() - self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    pub fn push(&mut self, val: T) -> Result<(), T> {
        if self.is_full() {
            return Err(val);
        }
        self.buf[self.tail].write(val);
        self.tail = (self.tail + 1) % self.buf.len();
        self.len += 1;
        Ok(())
    }

    pub fn pop(&mut self) -> Option<T> {
        if self.is_empty() {
            return None;
        }
        // SAFETY: `head` points to an initialized element because `len > 0`.
        let val = unsafe { self.buf[self.head].assume_init_read() };
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        Some(val)
    }

    pub fn peek(&self) -> Option<&T> {
        if self.is_empty() {
            return None;
        }
        // SAFETY: `head` points to an initialized element because `len > 0`.
        Some(unsafe { self.buf[self.head].assume_init_ref() })
    }

    pub fn clear(&mut self) {
        while self.pop().is_some() {}
    }
}

impl RingBuf<u8> {
    /// Bulk-write as many bytes from `src` as fit, returning the number written.
    pub fn write_bytes(&mut self, src: &[u8]) -> usize {
        let cap = self.buf.len();
        if cap == 0 || src.is_empty() {
            return 0;
        }
        let to_write = src.len().min(cap - self.len);
        if to_write == 0 {
            return 0;
        }
        let first = to_write.min(cap - self.tail);
        for i in 0..first {
            self.buf[self.tail + i].write(src[i]);
        }
        let second = to_write - first;
        for i in 0..second {
            self.buf[i].write(src[first + i]);
        }
        self.tail = (self.tail + to_write) % cap;
        self.len += to_write;
        to_write
    }

    /// Bulk-read up to `dst.len()` bytes into `dst`, returning the number read.
    pub fn read_bytes(&mut self, dst: &mut [u8]) -> usize {
        let cap = self.buf.len();
        if cap == 0 || dst.is_empty() {
            return 0;
        }
        let to_read = dst.len().min(self.len);
        if to_read == 0 {
            return 0;
        }
        let first = to_read.min(cap - self.head);
        for i in 0..first {
            dst[i] = unsafe { self.buf[self.head + i].assume_init_read() };
        }
        let second = to_read - first;
        for i in 0..second {
            dst[first + i] = unsafe { self.buf[i].assume_init_read() };
        }
        self.head = (self.head + to_read) % cap;
        self.len -= to_read;
        to_read
    }
}

impl<T> Drop for RingBuf<T> {
    fn drop(&mut self) {
        self.clear();
    }
}

// --- PollEvents ---

/// Linux `poll` / `epoll` event bitmask.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct PollEvents(pub u32);

impl PollEvents {
    pub const EMPTY: Self = Self(0);
    pub const POLLIN: Self = Self(0x0001);
    pub const POLLPRI: Self = Self(0x0002);
    pub const POLLOUT: Self = Self(0x0004);
    pub const POLLERR: Self = Self(0x0008);
    pub const POLLHUP: Self = Self(0x0010);
    pub const POLLNVAL: Self = Self(0x0020);
    pub const POLLRDNORM: Self = Self(0x0040);
    pub const POLLWRNORM: Self = Self(0x0100);
    pub const POLLRDHUP: Self = Self(0x2000);
    pub const EPOLLEXCLUSIVE: Self = Self(1 << 28);
    pub const EPOLLWAKEUP: Self = Self(1 << 29);
    pub const EPOLLONESHOT: Self = Self(1 << 30);
    pub const EPOLLET: Self = Self(1 << 31);

    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for PollEvents {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for PollEvents {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for PollEvents {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for PollEvents {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl Not for PollEvents {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0)
    }
}

// --- Tokenized WaitQueue ---

/// Token returned when registering a waiter on a [`WaitQueue`].
/// Pairs the waiting [`TaskId`] with the queue's monotonic wakeup sequence number so the
/// scheduler can detect wakeups that raced ahead of parking (preventing lost wakeups).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct WaitToken {
    pub task_id: TaskId,
    pub wait_seq: u64,
}

#[derive(Copy, Clone, Debug)]
struct WaiterEntry {
    task_id: TaskId,
    wait_seq: u64,
}

/// SMP-safe wait queue using tokenized `(TaskId, wait_seq)` park/wake handshaking,
/// with zero-overhead downstream subscriber forwarding (for targeted `epoll`/`poll` wakeups).
pub struct WaitQueue {
    seq: AtomicU64,
    waiter_count: AtomicUsize,
    waiters: IrqSpinLock<Vec<WaiterEntry>>,
    sub_count: AtomicUsize,
    subs: IrqSpinLock<Vec<Weak<WaitQueue>>>,
}

impl WaitQueue {
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            waiter_count: AtomicUsize::new(0),
            waiters: IrqSpinLock::with_rank(Vec::new(), LockRank::WaitQueue),
            sub_count: AtomicUsize::new(0),
            subs: IrqSpinLock::with_rank(Vec::new(), LockRank::WaitQueue),
        }
    }

    /// Subscribe a downstream wait queue (e.g. an `epoll` instance's private `WaitQueue`) so
    /// wakeups on `self` wake ONLY interested watchers instead of a global thundering herd.
    pub fn subscribe(&self, downstream: &Arc<WaitQueue>) {
        let mut subs = self.subs.lock();
        let target_ptr = Arc::as_ptr(downstream);
        let mut already = false;
        subs.retain(|w| {
            if w.strong_count() == 0 {
                return false;
            }
            if w.as_ptr() == target_ptr {
                already = true;
            }
            true
        });
        if !already {
            subs.push(Arc::downgrade(downstream));
        }
        self.sub_count.store(subs.len(), Ordering::SeqCst);
    }

    /// Lock-free check whether any task or downstream subscriber is currently attached.
    #[inline]
    pub fn has_waiters(&self) -> bool {
        self.waiter_count.load(Ordering::Acquire) > 0
            || self.sub_count.load(Ordering::Acquire) > 0
    }

    /// Notify any downstream subscribed `WaitQueue`s (e.g. `epoll`/`poll` instances) without
    /// holding any lock across the downstream `wake_all()` call.
    fn notify_subscribers(&self, depth: u8) {
        if depth >= 4 || self.sub_count.load(Ordering::SeqCst) == 0 {
            return;
        }
        let mut stack_live: [Option<Arc<WaitQueue>>; 8] =
            [None, None, None, None, None, None, None, None];
        let mut stack_len = 0usize;
        let mut overflow: Vec<Arc<WaitQueue>> = Vec::new();
        {
            let mut subs = self.subs.lock();
            subs.retain(|w| match w.upgrade() {
                Some(arc) => {
                    if stack_len < stack_live.len() {
                        stack_live[stack_len] = Some(arc);
                        stack_len += 1;
                    } else {
                        overflow.push(arc);
                    }
                    true
                }
                None => false,
            });
            self.sub_count.store(subs.len(), Ordering::Release);
        }
        for slot in stack_live.iter().take(stack_len) {
            if let Some(ref wq) = slot {
                let _ = wq.wake_n_inner(usize::MAX, depth + 1);
            }
        }
        for wq in overflow {
            let _ = wq.wake_n_inner(usize::MAX, depth + 1);
        }
    }

    /// Current monotonic wake sequence number of this queue.
    #[inline]
    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// Register `task_id` on this wait queue and return a [`WaitToken`] capturing the current
    /// sequence number before the caller re-checks its condition and parks.
    /// Updates `wait_seq` in-place if `task_id` was already queued so `finish_wait` never leaks.
    pub fn prepare_wait(&self, task_id: TaskId) -> WaitToken {
        let mut waiters = self.waiters.lock();
        let cur_len = waiters.len();
        if let Some(existing) = waiters.iter_mut().find(|w| w.task_id == task_id) {
            self.waiter_count.store(cur_len, Ordering::SeqCst);
            let wait_seq = self.seq.load(Ordering::SeqCst);
            existing.wait_seq = wait_seq;
            WaitToken { task_id, wait_seq }
        } else {
            waiters.push(WaiterEntry {
                task_id,
                wait_seq: 0,
            });
            // Dekker ordering with `wake_one`/`wake_n`: publish non-zero waiter count BEFORE
            // observing `seq` so no concurrent wakeup can take the empty fast path while we park.
            self.waiter_count.store(waiters.len(), Ordering::SeqCst);
            let wait_seq = self.seq.load(Ordering::SeqCst);
            waiters.last_mut().unwrap().wait_seq = wait_seq;
            WaitToken { task_id, wait_seq }
        }
    }

    /// Remove a previously registered waiter matching `token` (both `task_id` and `wait_seq`).
    pub fn finish_wait(&self, token: WaitToken) {
        let mut waiters = self.waiters.lock();
        if let Some(pos) = waiters
            .iter()
            .position(|w| w.task_id == token.task_id && w.wait_seq == token.wait_seq)
        {
            waiters.remove(pos);
            self.waiter_count.store(waiters.len(), Ordering::SeqCst);
        }
    }

    /// Number of tasks currently queued.
    pub fn waiter_count(&self) -> usize {
        self.waiters.lock().len()
    }

    /// Wake at most one waiting task, advancing `seq`. Returns the woken `TaskId` if any.
    /// Zero heap allocations (safe from IRQ context) and lock-free when no waiters are queued.
    pub fn wake_one(&self) -> Option<TaskId> {
        self.seq.fetch_add(1, Ordering::SeqCst);
        if self.waiter_count.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let popped = {
            let mut waiters = self.waiters.lock();
            if waiters.is_empty() {
                self.waiter_count.store(0, Ordering::Release);
                None
            } else {
                let tid = waiters.remove(0).task_id;
                self.waiter_count.store(waiters.len(), Ordering::Release);
                Some(tid)
            }
        };
        if let Some(tid) = popped {
            if let Some(sched) = crate::services::sched() {
                sched.wake_task_sync(tid);
            }
        }
        self.notify_subscribers(0);
        popped
    }

    /// Wake up to `max_wake` waiting tasks, advancing `seq`. Returns number of tasks woken.
    /// Drains via a fixed stack batch (zero heap allocations, IRQ-safe, lock-free when empty).
    pub fn wake_n(&self, max_wake: usize) -> usize {
        self.wake_n_inner(max_wake, 0)
    }

    fn wake_n_inner(&self, max_wake: usize, depth: u8) -> usize {
        const BATCH: usize = 16;
        self.seq.fetch_add(1, Ordering::SeqCst);
        let mut total = 0usize;
        if max_wake > 0 && self.waiter_count.load(Ordering::SeqCst) > 0 {
            let mut remaining = max_wake;

            loop {
                let mut batch = [TaskId::INVALID; BATCH];
                let mut count = 0usize;
                let more_left = {
                    let mut waiters = self.waiters.lock();
                    let take = remaining.min(BATCH).min(waiters.len());
                    for slot in batch.iter_mut().take(take) {
                        *slot = waiters.remove(0).task_id;
                        count += 1;
                    }
                    self.waiter_count.store(waiters.len(), Ordering::Release);
                    !waiters.is_empty()
                };
                if count == 0 {
                    break;
                }
                if let Some(sched) = crate::services::sched() {
                    if total == 0 && count == 1 && !more_left {
                        sched.wake_task_sync(batch[0]);
                    } else {
                        for &tid in &batch[..count] {
                            sched.wake_task(tid);
                        }
                    }
                }
                total += count;
                remaining -= count;
                if remaining == 0 || !more_left {
                    break;
                }
            }
        }
        self.notify_subscribers(depth);
        total
    }

    /// Wake all waiting tasks, advancing `seq`. Returns number of tasks woken.
    /// Drains via a fixed stack batch (zero heap allocations, IRQ-safe).
    pub fn wake_all(&self) -> usize {
        self.wake_n(usize::MAX)
    }

    /// Check whether a [`WaitToken`] has already been superseded by a wakeup.
    #[inline]
    pub fn is_token_woken(&self, token: WaitToken) -> bool {
        self.seq.load(Ordering::Acquire) != token.wait_seq
    }

    /// Block the current task until `cond()` returns `true` (or interrupted with `EINTR`).
    /// Captures the task's per-task scheduler wake epoch BEFORE enqueueing so wakeups racing
    /// between the condition check and `park_task()` are never lost.
    pub fn wait_until<F: FnMut() -> bool>(&self, mut cond: F) -> SysResult<()> {
        loop {
            if cond() {
                return Ok(());
            }
            let sched = crate::services::sched().ok_or(Errno::EAGAIN)?;
            let task_id = sched.current_task_id();
            let task_wake_seq = sched.current_wake_seq();
            let q_token = self.prepare_wait(task_id);
            if cond() {
                self.finish_wait(q_token);
                return Ok(());
            }
            if self.is_token_woken(q_token) {
                self.finish_wait(q_token);
                continue;
            }
            let park_token = WaitToken {
                task_id,
                wait_seq: if task_wake_seq != 0 {
                    task_wake_seq
                } else {
                    q_token.wait_seq
                },
            };
            let res = sched.park_task(park_token);
            self.finish_wait(q_token);
            res?;
        }
    }

    /// Park the current task once until either `cond()` becomes true, this wait queue is woken,
    /// `timeout_ns` elapses, or a deliverable signal interrupts with `EINTR`.
    /// Returns `Ok(true)` if `cond()` became true before parking, `Ok(false)` after waking/timeout.
    pub fn wait_once_timeout<F: FnMut() -> bool>(
        &self,
        timeout_ns: u64,
        mut cond: F,
    ) -> SysResult<bool> {
        if cond() {
            return Ok(true);
        }
        if timeout_ns == 0 {
            return Ok(false);
        }
        let sched = crate::services::sched().ok_or(Errno::EAGAIN)?;
        let task_id = sched.current_task_id();
        let task_wake_seq = sched.current_wake_seq();
        let q_token = self.prepare_wait(task_id);
        if cond() {
            self.finish_wait(q_token);
            return Ok(true);
        }
        if self.is_token_woken(q_token) {
            self.finish_wait(q_token);
            return Ok(false);
        }
        let park_token = WaitToken {
            task_id,
            wait_seq: if task_wake_seq != 0 {
                task_wake_seq
            } else {
                q_token.wait_seq
            },
        };
        let res = sched.park_task_timeout(park_token, timeout_ns);
        self.finish_wait(q_token);
        res?;
        Ok(false)
    }
}

impl Default for WaitQueue {
    fn default() -> Self {
        Self::new()
    }
}
