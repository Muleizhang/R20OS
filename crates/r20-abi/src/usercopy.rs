//! Safe user-memory copy and validation primitives (`copy_from_user`, `copy_to_user`,
//! typed `Pod` reads/writes, NUL-terminated string reads, and `argv`/`envp` array readers).
//!
//! All addresses are bounds-checked against the architecture's user virtual address limit
//! with overflow protection before delegating to `ArchHalOps::usercopy_from` / `usercopy_to`.

use alloc::string::String;
use alloc::vec::Vec;
use core::mem::size_of;

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::ArchKind;
use r20_core::services::KernelServices;

use crate::types::{pod_as_bytes, Pod};
#[cfg(not(test))]
use crate::types::UserLayout;

/// Maximum single user path length (`PATH_MAX`).
pub const PATH_MAX: usize = 4096;
/// Maximum `argv`/`envp` entries accepted by `execve`.
pub const MAX_EXEC_ARGS: usize = 512;
/// Maximum single `argv`/`envp` string length.
pub const MAX_ARG_STR_LEN: usize = 4096;
/// Maximum `iovec` array entries (`UIO_MAXIOV`).
pub const UIO_MAXIOV: usize = 1024;
/// Maximum single kernel bounce buffer size (1 MiB) — strictly below Buddy `MAX_ORDER` (4 MiB)
/// so large userspace `read`/`write` requests (e.g. `apt` cache I/O) never panic kernel alloc.
pub const MAX_USER_RW_LEN: usize = 1024 * 1024;

/// Return the active architecture (from registered HAL or compile-time target).
#[inline]
pub fn active_arch() -> ArchKind {
    if let Some(hal) = KernelServices::hal() {
        hal.arch()
    } else {
        ArchKind::current()
    }
}

/// Validate that `[va, va + len)` lies completely inside the non-null lower user address range.
#[inline]
pub fn validate_user_range(va: VirtAddr, len: usize) -> SysResult<()> {
    if len == 0 {
        return Ok(());
    }
    let start = va.as_u64();
    if start == 0 {
        return Err(Errno::EFAULT);
    }
    let end = start.checked_add(len as u64).ok_or(Errno::EFAULT)?;
    let limit = user_addr_limit();
    if end > limit {
        return Err(Errno::EFAULT);
    }
    Ok(())
}

#[inline]
fn user_addr_limit() -> u64 {
    #[cfg(test)]
    {
        // Host Linux 64-bit test pointers live in [0, 0x0000_8000_0000_0000).
        0x0000_8000_0000_0000
    }
    #[cfg(not(test))]
    {
        UserLayout::for_arch(active_arch()).addr_limit
    }
}

/// Copy `dst.len()` bytes from user address `user_src` into kernel slice `dst`.
pub fn copy_from_user(dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    validate_user_range(user_src, dst.len())?;

    if let Some(hal) = KernelServices::hal() {
        return hal.usercopy_from(dst, user_src);
    }

    #[cfg(test)]
    {
        // SAFETY: Only active in host unit tests when no mock HAL is registered; tests pass
        // valid host stack/heap pointers within `user_addr_limit()`.
        unsafe {
            core::ptr::copy_nonoverlapping(user_src.as_ptr::<u8>(), dst.as_mut_ptr(), dst.len());
        }
        return Ok(dst.len());
    }

    #[cfg(not(test))]
    {
        Err(Errno::EFAULT)
    }
}

/// Copy `src.len()` bytes from kernel slice `src` into user address `user_dst`.
pub fn copy_to_user(user_dst: VirtAddr, src: &[u8]) -> SysResult<usize> {
    if src.is_empty() {
        return Ok(0);
    }
    validate_user_range(user_dst, src.len())?;

    if let Some(hal) = KernelServices::hal() {
        return hal.usercopy_to(user_dst, src);
    }

    #[cfg(test)]
    {
        // SAFETY: Only active in host unit tests when no mock HAL is registered.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), user_dst.as_mut_ptr::<u8>(), src.len());
        }
        return Ok(src.len());
    }

    #[cfg(not(test))]
    {
        Err(Errno::EFAULT)
    }
}

/// Read a typed `Pod` value from user address `user_src` with zero heap allocation.
#[inline]
pub fn read_user_val<T: Pod>(user_src: VirtAddr) -> SysResult<T> {
    let mut val = core::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: `val` is fully zero-initialized (`size_of::<T>()` initialized bytes) and
    // `T: Pod` accepts any bit pattern written by `copy_from_user`.
    let slice = unsafe {
        core::slice::from_raw_parts_mut(val.as_mut_ptr() as *mut u8, size_of::<T>())
    };
    copy_from_user(slice, user_src)?;
    Ok(unsafe { val.assume_init() })
}

/// Write a typed `Pod` value to user address `user_dst`.
pub fn write_user_val<T: Pod>(user_dst: VirtAddr, val: &T) -> SysResult<()> {
    copy_to_user(user_dst, pod_as_bytes(val))?;
    Ok(())
}

/// Stack-buffered fast path for reading a NUL-terminated user UTF-8 string with zero heap
/// allocation for common paths (`<= 256` bytes), falling back to [`read_user_cstr`] for longer
/// or page-boundary-crossing strings.
pub fn with_user_cstr<R>(
    user_ptr: VirtAddr,
    max_len: usize,
    f: impl FnOnce(&str) -> SysResult<R>,
) -> SysResult<R> {
    if user_ptr.is_null() {
        return Err(Errno::EFAULT);
    }
    let limit = max_len.min(PATH_MAX);
    const STACK_CAP: usize = 256;
    let page_rem = 4096usize - user_ptr.page_offset();
    let probe = STACK_CAP.min(limit).min(page_rem);
    if probe > 0 {
        let mut raw = [core::mem::MaybeUninit::<u8>::uninit(); STACK_CAP];
        let ptr = raw.as_mut_ptr() as *mut u8;
        // Zero-init only if needed; `copy_from_user` writes all `probe` bytes on `Ok`.
        let slice = unsafe {
            core::ptr::write_bytes(ptr, 0, probe);
            core::slice::from_raw_parts_mut(ptr, probe)
        };
        if copy_from_user(slice, user_ptr).is_ok() {
            if let Some(nul) = slice.iter().position(|&b| b == 0) {
                let s = core::str::from_utf8(&slice[..nul]).map_err(|_| Errno::EINVAL)?;
                return f(s);
            }
        }
    }
    let owned = read_user_cstr(user_ptr, max_len)?;
    f(&owned)
}

/// Read a NUL-terminated UTF-8/byte string from user space (up to `max_len` bytes).
pub fn read_user_cstr(user_ptr: VirtAddr, max_len: usize) -> SysResult<String> {
    if user_ptr.is_null() {
        return Err(Errno::EFAULT);
    }
    let limit = max_len.min(PATH_MAX);
    let mut out = Vec::with_capacity(64);
    let mut off: u64 = 0;

    // Read in small chunks safely, falling back to 1-byte reads near page boundaries.
    let mut chunk = [0u8; 64];
    while out.len() < limit {
        let cur_va = user_ptr.checked_add(off).ok_or(Errno::EFAULT)?;
        let page_rem = 4096usize - cur_va.page_offset();
        let want = chunk.len().min(limit - out.len()).min(page_rem);
        let slice = &mut chunk[..want];
        if copy_from_user(slice, cur_va).is_err() {
            // Fall back to byte-by-byte in case string ends before `want` bytes on a boundary.
            let mut b = [0u8; 1];
            copy_from_user(&mut b, cur_va)?;
            if b[0] == 0 {
                return String::from_utf8(out).map_err(|_| Errno::EINVAL);
            }
            out.push(b[0]);
            off += 1;
            continue;
        }
        if let Some(nul) = slice.iter().position(|&b| b == 0) {
            out.extend_from_slice(&slice[..nul]);
            return String::from_utf8(out).map_err(|_| Errno::EINVAL);
        }
        out.extend_from_slice(slice);
        off += want as u64;
    }

    Err(Errno::ENAMETOOLONG)
}

/// Read a NULL-terminated array of NUL-terminated user string pointers (`argv` / `envp`).
pub fn read_user_cstr_array(array_ptr: VirtAddr, max_items: usize) -> SysResult<Vec<String>> {
    if array_ptr.is_null() {
        return Ok(Vec::new());
    }
    let cap = max_items.min(MAX_EXEC_ARGS);
    let mut result = Vec::new();
    for i in 0..cap {
        let elem_va = array_ptr
            .checked_add((i * size_of::<u64>()) as u64)
            .ok_or(Errno::EFAULT)?;
        let str_ptr = read_user_val::<u64>(elem_va)?;
        if str_ptr == 0 {
            return Ok(result);
        }
        result.push(read_user_cstr(VirtAddr::new(str_ptr), MAX_ARG_STR_LEN)?);
    }
    Err(Errno::E2BIG)
}
