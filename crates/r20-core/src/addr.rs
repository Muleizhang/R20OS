//! Physical/virtual address types, page alignment helpers, and architecture-neutral page flags.

use core::fmt;
use core::ops::{Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, Not, Sub, SubAssign};

/// Standard 4 KiB base page size.
pub const PAGE_SIZE: usize = 4096;
/// Shift corresponding to [`PAGE_SIZE`] (`1 << 12`).
pub const PAGE_SHIFT: usize = 12;
/// Standard 2 MiB huge/superpage size.
pub const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024;
/// Shift corresponding to [`HUGE_PAGE_SIZE`] (`1 << 21`).
pub const HUGE_PAGE_SHIFT: usize = 21;
/// 1 GiB gigapage size.
pub const GIGA_PAGE_SIZE: usize = 1024 * 1024 * 1024;

/// Align `val` up to the next multiple of `align` (must be a power of two).
#[inline]
pub const fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

/// Align `val` down to the previous multiple of `align` (must be a power of two).
#[inline]
pub const fn align_down(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    val & !(align - 1)
}

/// Align a `u64` up to the next multiple of `align` (must be a power of two).
#[inline]
pub const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

/// Align a `u64` down to the previous multiple of `align` (must be a power of two).
#[inline]
pub const fn align_down_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    val & !(align - 1)
}

/// Checked align `val` up to the next multiple of `align` (power of two), returning `None` on overflow.
#[inline]
pub const fn checked_align_up(val: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Checked align `val` up to the next multiple of `align` (power of two), returning `None` on overflow.
#[inline]
pub const fn checked_align_up_u64(val: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Return `true` if `val` is aligned to `align` (power of two).
#[inline]
pub const fn is_aligned(val: usize, align: usize) -> bool {
    debug_assert!(align.is_power_of_two());
    (val & (align - 1)) == 0
}

/// Return `true` if `val` is aligned to [`PAGE_SIZE`].
#[inline]
pub const fn is_page_aligned(val: u64) -> bool {
    (val & (PAGE_SIZE as u64 - 1)) == 0
}

/// Physical memory address.
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub struct PhysAddr(pub u64);

impl PhysAddr {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn new(addr: u64) -> Self {
        Self(addr)
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_aligned(self, align: u64) -> bool {
        debug_assert!(align.is_power_of_two());
        (self.0 & (align - 1)) == 0
    }

    #[inline]
    pub const fn is_page_aligned(self) -> bool {
        self.is_aligned(PAGE_SIZE as u64)
    }

    #[inline]
    pub const fn align_up(self, align: u64) -> Self {
        Self(align_up_u64(self.0, align))
    }

    #[inline]
    pub const fn checked_align_up(self, align: u64) -> Option<Self> {
        match checked_align_up_u64(self.0, align) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn align_down(self, align: u64) -> Self {
        Self(align_down_u64(self.0, align))
    }

    #[inline]
    pub const fn page_align_up(self) -> Self {
        self.align_up(PAGE_SIZE as u64)
    }

    #[inline]
    pub const fn page_align_down(self) -> Self {
        self.align_down(PAGE_SIZE as u64)
    }

    #[inline]
    pub const fn page_offset(self) -> usize {
        (self.0 as usize) & (PAGE_SIZE - 1)
    }

    /// 4 KiB physical frame number (`pa >> 12`).
    #[inline]
    pub const fn frame_number(self) -> u64 {
        self.0 >> PAGE_SHIFT
    }

    #[inline]
    pub const fn from_pfn(pfn: u64) -> Self {
        Self(pfn << PAGE_SHIFT)
    }

    #[inline]
    pub const fn checked_add(self, delta: u64) -> Option<Self> {
        match self.0.checked_add(delta) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn checked_sub(self, delta: u64) -> Option<Self> {
        match self.0.checked_sub(delta) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn offset(self, delta: u64) -> Self {
        Self(self.0.wrapping_add(delta))
    }

    /// Translate physical address to higher-half direct map virtual address.
    #[inline]
    pub const fn to_virt(self, hhdm_offset: u64) -> VirtAddr {
        VirtAddr(self.0.wrapping_add(hhdm_offset))
    }
}

impl fmt::Debug for PhysAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PhysAddr({:#018x})", self.0)
    }
}

impl fmt::Display for PhysAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#018x}", self.0)
    }
}

impl Add<u64> for PhysAddr {
    type Output = Self;
    #[inline]
    fn add(self, rhs: u64) -> Self {
        Self(self.0.wrapping_add(rhs))
    }
}

impl AddAssign<u64> for PhysAddr {
    #[inline]
    fn add_assign(&mut self, rhs: u64) {
        self.0 = self.0.wrapping_add(rhs);
    }
}

impl Sub<u64> for PhysAddr {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: u64) -> Self {
        Self(self.0.wrapping_sub(rhs))
    }
}

impl SubAssign<u64> for PhysAddr {
    #[inline]
    fn sub_assign(&mut self, rhs: u64) {
        self.0 = self.0.wrapping_sub(rhs);
    }
}

impl Sub<PhysAddr> for PhysAddr {
    type Output = u64;
    #[inline]
    fn sub(self, rhs: PhysAddr) -> u64 {
        self.0.wrapping_sub(rhs.0)
    }
}

impl From<u64> for PhysAddr {
    #[inline]
    fn from(v: u64) -> Self {
        Self(v)
    }
}

impl From<usize> for PhysAddr {
    #[inline]
    fn from(v: usize) -> Self {
        Self(v as u64)
    }
}

/// Virtual memory address.
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub struct VirtAddr(pub u64);

impl VirtAddr {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn new(addr: u64) -> Self {
        Self(addr)
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn as_ptr<T>(self) -> *const T {
        self.0 as usize as *const T
    }

    #[inline]
    pub const fn as_mut_ptr<T>(self) -> *mut T {
        self.0 as usize as *mut T
    }

    #[inline]
    pub fn from_ptr<T>(ptr: *const T) -> Self {
        Self(ptr as usize as u64)
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_aligned(self, align: u64) -> bool {
        debug_assert!(align.is_power_of_two());
        (self.0 & (align - 1)) == 0
    }

    #[inline]
    pub const fn is_page_aligned(self) -> bool {
        self.is_aligned(PAGE_SIZE as u64)
    }

    #[inline]
    pub const fn align_up(self, align: u64) -> Self {
        Self(align_up_u64(self.0, align))
    }

    #[inline]
    pub const fn checked_align_up(self, align: u64) -> Option<Self> {
        match checked_align_up_u64(self.0, align) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn align_down(self, align: u64) -> Self {
        Self(align_down_u64(self.0, align))
    }

    #[inline]
    pub const fn page_align_up(self) -> Self {
        self.align_up(PAGE_SIZE as u64)
    }

    #[inline]
    pub const fn page_align_down(self) -> Self {
        self.align_down(PAGE_SIZE as u64)
    }

    #[inline]
    pub const fn page_offset(self) -> usize {
        (self.0 as usize) & (PAGE_SIZE - 1)
    }

    /// 4 KiB virtual page number (`va >> 12`).
    #[inline]
    pub const fn vpn(self) -> u64 {
        self.0 >> PAGE_SHIFT
    }

    #[inline]
    pub const fn from_vpn(vpn: u64) -> Self {
        Self(vpn << PAGE_SHIFT)
    }

    #[inline]
    pub const fn checked_add(self, delta: u64) -> Option<Self> {
        match self.0.checked_add(delta) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn checked_sub(self, delta: u64) -> Option<Self> {
        match self.0.checked_sub(delta) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    pub const fn offset(self, delta: u64) -> Self {
        Self(self.0.wrapping_add(delta))
    }

    /// Translate higher-half direct map virtual address back to physical address.
    #[inline]
    pub const fn to_phys(self, hhdm_offset: u64) -> PhysAddr {
        PhysAddr(self.0.wrapping_sub(hhdm_offset))
    }
}

impl fmt::Debug for VirtAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VirtAddr({:#018x})", self.0)
    }
}

impl fmt::Display for VirtAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#018x}", self.0)
    }
}

impl Add<u64> for VirtAddr {
    type Output = Self;
    #[inline]
    fn add(self, rhs: u64) -> Self {
        Self(self.0.wrapping_add(rhs))
    }
}

impl AddAssign<u64> for VirtAddr {
    #[inline]
    fn add_assign(&mut self, rhs: u64) {
        self.0 = self.0.wrapping_add(rhs);
    }
}

impl Sub<u64> for VirtAddr {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: u64) -> Self {
        Self(self.0.wrapping_sub(rhs))
    }
}

impl SubAssign<u64> for VirtAddr {
    #[inline]
    fn sub_assign(&mut self, rhs: u64) {
        self.0 = self.0.wrapping_sub(rhs);
    }
}

impl Sub<VirtAddr> for VirtAddr {
    type Output = u64;
    #[inline]
    fn sub(self, rhs: VirtAddr) -> u64 {
        self.0.wrapping_sub(rhs.0)
    }
}

impl From<u64> for VirtAddr {
    #[inline]
    fn from(v: u64) -> Self {
        Self(v)
    }
}

impl From<usize> for VirtAddr {
    #[inline]
    fn from(v: usize) -> Self {
        Self(v as u64)
    }
}

/// Architecture-neutral page table entry flags bitmask.
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Hash, Default)]
pub struct PageFlags(u64);

impl PageFlags {
    pub const EMPTY: Self = Self(0);
    pub const PRESENT: Self = Self(1 << 0);
    pub const READ: Self = Self(1 << 1);
    pub const WRITE: Self = Self(1 << 2);
    pub const EXEC: Self = Self(1 << 3);
    pub const USER: Self = Self(1 << 4);
    pub const GLOBAL: Self = Self(1 << 5);
    pub const HUGE: Self = Self(1 << 6);
    pub const DEVICE: Self = Self(1 << 7);
    pub const COW: Self = Self(1 << 8);
    pub const ACCESSED: Self = Self(1 << 9);
    pub const DIRTY: Self = Self(1 << 10);
    pub const NO_CACHE: Self = Self(1 << 11);
    pub const WRITE_COMBINE: Self = Self(1 << 12);

    /// Common flag combinations.
    pub const KERNEL_RO: Self = Self(Self::PRESENT.0 | Self::READ.0 | Self::GLOBAL.0);
    pub const KERNEL_RW: Self =
        Self(Self::PRESENT.0 | Self::READ.0 | Self::WRITE.0 | Self::GLOBAL.0);
    pub const KERNEL_RX: Self =
        Self(Self::PRESENT.0 | Self::READ.0 | Self::EXEC.0 | Self::GLOBAL.0);
    pub const KERNEL_MMIO: Self = Self(
        Self::PRESENT.0 | Self::READ.0 | Self::WRITE.0 | Self::GLOBAL.0 | Self::DEVICE.0,
    );
    pub const USER_RO: Self = Self(Self::PRESENT.0 | Self::READ.0 | Self::USER.0);
    pub const USER_RW: Self =
        Self(Self::PRESENT.0 | Self::READ.0 | Self::WRITE.0 | Self::USER.0);
    pub const USER_RX: Self = Self(Self::PRESENT.0 | Self::READ.0 | Self::EXEC.0 | Self::USER.0);
    pub const USER_RWX: Self =
        Self(Self::PRESENT.0 | Self::READ.0 | Self::WRITE.0 | Self::EXEC.0 | Self::USER.0);

    const ALL_BITS: u64 = (1 << 13) - 1;

    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u64) -> Self {
        Self(bits & Self::ALL_BITS)
    }

    #[inline]
    pub const fn bits(self) -> u64 {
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

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

impl BitOr for PageFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for PageFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for PageFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for PageFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl Not for PageFlags {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0 & Self::ALL_BITS)
    }
}

impl fmt::Debug for PageFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PageFlags(")?;
        let mut first = true;
        let names = [
            (Self::PRESENT, "PRESENT"),
            (Self::READ, "READ"),
            (Self::WRITE, "WRITE"),
            (Self::EXEC, "EXEC"),
            (Self::USER, "USER"),
            (Self::GLOBAL, "GLOBAL"),
            (Self::HUGE, "HUGE"),
            (Self::DEVICE, "DEVICE"),
            (Self::COW, "COW"),
            (Self::ACCESSED, "ACCESSED"),
            (Self::DIRTY, "DIRTY"),
            (Self::NO_CACHE, "NO_CACHE"),
            (Self::WRITE_COMBINE, "WRITE_COMBINE"),
        ];
        for (flag, name) in names {
            if self.contains(flag) {
                if !first {
                    write!(f, "|")?;
                }
                write!(f, "{}", name)?;
                first = false;
            }
        }
        if first {
            write!(f, "EMPTY")?;
        }
        write!(f, ")")
    }
}
