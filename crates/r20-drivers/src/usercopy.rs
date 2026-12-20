//! Safe user/kernel memory copy helpers for driver `ioctl` implementations.
//!
//! When an architecture HAL is registered via `KernelServices::hal()`, all ioctl
//! argument reads/writes use `hal.usercopy_from` / `hal.usercopy_to` so invalid
//! user pointers fault cleanly with `EFAULT`. When running standalone host unit
//! tests (no HAL registered), direct pointer access is used against test buffers.

use core::mem::{size_of, MaybeUninit};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::services::KernelServices;

/// Copy `dst.len()` bytes from user pointer `user_ptr` into `dst`.
pub fn copy_from_user_bytes(dst: &mut [u8], user_ptr: usize) -> SysResult<()> {
    if dst.is_empty() {
        return Ok(());
    }
    if user_ptr == 0 {
        return Err(Errno::EFAULT);
    }
    if let Some(hal) = KernelServices::hal() {
        let n = hal.usercopy_from(dst, VirtAddr::new(user_ptr as u64))?;
        if n < dst.len() {
            return Err(Errno::EFAULT);
        }
        Ok(())
    } else {
        // Host unit test / early-boot fallback (no HAL usercopy trap handler installed).
        // SAFETY: Caller supplies a valid pointer in host tests.
        unsafe {
            core::ptr::copy_nonoverlapping(user_ptr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }
}

/// Copy `src.len()` bytes from kernel slice `src` to user pointer `user_ptr`.
pub fn copy_to_user_bytes(user_ptr: usize, src: &[u8]) -> SysResult<()> {
    if src.is_empty() {
        return Ok(());
    }
    if user_ptr == 0 {
        return Err(Errno::EFAULT);
    }
    if let Some(hal) = KernelServices::hal() {
        let n = hal.usercopy_to(VirtAddr::new(user_ptr as u64), src)?;
        if n < src.len() {
            return Err(Errno::EFAULT);
        }
        Ok(())
    } else {
        // SAFETY: Caller supplies a valid pointer in host tests.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), user_ptr as *mut u8, src.len());
        }
        Ok(())
    }
}

/// Read a `#[repr(C)]` `Copy` struct from user pointer `user_ptr`.
pub fn read_user_struct<T: Copy>(user_ptr: usize) -> SysResult<T> {
    // Zero-initialize before forming `&mut [u8]` so no uninitialized slice is ever constructed.
    let mut val = MaybeUninit::<T>::zeroed();
    let dst = unsafe { core::slice::from_raw_parts_mut(val.as_mut_ptr() as *mut u8, size_of::<T>()) };
    copy_from_user_bytes(dst, user_ptr)?;
    // SAFETY: `copy_from_user_bytes` populated all `size_of::<T>()` bytes.
    Ok(unsafe { val.assume_init() })
}

/// Write a `#[repr(C)]` `Copy` struct to user pointer `user_ptr`.
pub fn write_user_struct<T: Copy>(user_ptr: usize, val: &T) -> SysResult<()> {
    let src = unsafe { core::slice::from_raw_parts(val as *const T as *const u8, size_of::<T>()) };
    copy_to_user_bytes(user_ptr, src)
}

/// Write a slice of `#[repr(C)]` `Copy` elements to user pointer `user_ptr`.
pub fn write_user_slice<T: Copy>(user_ptr: usize, vals: &[T]) -> SysResult<()> {
    if vals.is_empty() {
        return Ok(());
    }
    let byte_len = vals
        .len()
        .checked_mul(size_of::<T>())
        .ok_or(Errno::EOVERFLOW)?;
    let src = unsafe { core::slice::from_raw_parts(vals.as_ptr() as *const u8, byte_len) };
    copy_to_user_bytes(user_ptr, src)
}

/// Read a slice of `#[repr(C)]` `Copy` elements from user pointer `user_ptr`.
pub fn read_user_slice<T: Copy + Default>(user_ptr: usize, count: usize) -> SysResult<alloc::vec::Vec<T>> {
    let byte_len = count
        .checked_mul(size_of::<T>())
        .ok_or(Errno::EOVERFLOW)?;
    let mut out = alloc::vec![T::default(); count];
    if byte_len > 0 {
        let dst = unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, byte_len) };
        copy_from_user_bytes(dst, user_ptr)?;
    }
    Ok(out)
}
