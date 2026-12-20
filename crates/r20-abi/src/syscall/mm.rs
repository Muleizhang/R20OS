//! Memory management syscalls: `brk`, `mmap`, `munmap`, `mprotect`, `mremap`,
//! `madvise` (including `MADV_HUGEPAGE` / `MADV_NOHUGEPAGE`), `msync`, `mincore`.

use alloc::sync::Arc;
use alloc::vec;
use core::sync::atomic::Ordering;

use r20_core::addr::{checked_align_up, is_page_aligned, VirtAddr, PAGE_SIZE};
use r20_core::errno::{Errno, SysResult};
use r20_core::mm_iface::{AddressSpaceOps, MmapFlags, MmapProt};
use r20_core::services::KernelServices;
use r20_core::vfs_iface::FileOps;

use crate::process::current_process;
use crate::types::{
    MADV_DODUMP, MADV_DOFORK, MADV_DONTDUMP, MADV_DONTFORK, MADV_DONTNEED, MADV_FREE,
    MADV_HUGEPAGE, MADV_MERGEABLE, MADV_NOHUGEPAGE, MADV_NORMAL, MADV_RANDOM, MADV_REMOVE,
    MADV_SEQUENTIAL, MADV_UNMERGEABLE, MADV_WILLNEED, MREMAP_DONTUNMAP, MREMAP_FIXED,
    MREMAP_MAYMOVE,
};
use crate::usercopy::{copy_to_user, validate_user_range};

#[inline]
fn current_aspace() -> SysResult<Arc<dyn AddressSpaceOps>> {
    KernelServices::sched()
        .and_then(|s| s.current_address_space())
        .ok_or(Errno::ENOMEM)
}

pub fn sys_brk(addr: usize) -> SysResult<usize> {
    if let Ok(aspace) = current_aspace() {
        let res = aspace.brk(VirtAddr::new(addr as u64))?;
        return Ok(res.as_usize());
    }
    let proc = current_process();
    if addr == 0 {
        return Ok(proc.fallback_brk.load(Ordering::Relaxed) as usize);
    }
    proc.fallback_brk.store(addr as u64, Ordering::Relaxed);
    Ok(addr)
}

pub fn sys_mmap(
    addr: usize,
    len: usize,
    prot: u32,
    flags: u32,
    fd: i32,
    offset: u64,
) -> SysResult<usize> {
    if len == 0 {
        return Err(Errno::EINVAL);
    }
    if !is_page_aligned(offset) {
        return Err(Errno::EINVAL);
    }
    // Linux MAP_TYPE mask (0x0f): accept MAP_SHARED (0x01), MAP_PRIVATE (0x02), and
    // MAP_SHARED_VALIDATE (0x03, normalized to MAP_SHARED for downstream VMA storage).
    const MAP_TYPE_MASK: u32 = 0x0f;
    let map_type = flags & MAP_TYPE_MASK;
    let normalized_flags = match map_type {
        0x01 | 0x02 => flags,
        0x03 => (flags & !MAP_TYPE_MASK) | MmapFlags::SHARED.bits(),
        _ => return Err(Errno::EINVAL),
    };
    let mmap_flags = MmapFlags(normalized_flags);
    let aligned_len = checked_align_up(len, PAGE_SIZE).ok_or(Errno::ENOMEM)?;
    if (mmap_flags.contains(MmapFlags::FIXED) || mmap_flags.contains(MmapFlags::FIXED_NOREPLACE))
        && !is_page_aligned(addr as u64)
    {
        return Err(Errno::EINVAL);
    }

    let file: Option<Arc<dyn FileOps>> = if mmap_flags.contains(MmapFlags::ANONYMOUS) {
        None
    } else {
        if fd < 0 {
            return Err(Errno::EBADF);
        }
        Some(current_process().fd_table.lock().get_file(fd)?)
    };

    let aspace = current_aspace()?;
    let mapped = aspace.mmap(
        VirtAddr::new(addr as u64),
        aligned_len,
        MmapProt(prot),
        mmap_flags,
        file,
        offset,
    )?;
    Ok(mapped.as_usize())
}

pub fn sys_munmap(addr: usize, len: usize) -> SysResult<usize> {
    if len == 0 || !is_page_aligned(addr as u64) {
        return Err(Errno::EINVAL);
    }
    let aligned_len = checked_align_up(len, PAGE_SIZE).ok_or(Errno::EINVAL)?;
    let va = VirtAddr::new(addr as u64);
    validate_user_range(va, aligned_len)?;
    let aspace = current_aspace()?;
    aspace.munmap(va, aligned_len)?;
    Ok(0)
}

pub fn sys_mprotect(addr: usize, len: usize, prot: u32) -> SysResult<usize> {
    if !is_page_aligned(addr as u64) {
        return Err(Errno::EINVAL);
    }
    if len == 0 {
        return Ok(0);
    }
    let aligned_len = checked_align_up(len, PAGE_SIZE).ok_or(Errno::ENOMEM)?;
    let va = VirtAddr::new(addr as u64);
    validate_user_range(va, aligned_len)?;
    let aspace = current_aspace()?;
    aspace.mprotect(va, aligned_len, MmapProt(prot))?;
    Ok(0)
}

pub fn sys_mremap(
    old_addr: usize,
    old_len: usize,
    new_len: usize,
    flags: u32,
    new_addr: usize,
) -> SysResult<usize> {
    if !is_page_aligned(old_addr as u64) || new_len == 0 {
        return Err(Errno::EINVAL);
    }
    let known = MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP;
    if (flags & !known) != 0 {
        return Err(Errno::EINVAL);
    }
    if (flags & MREMAP_FIXED) != 0 && ((flags & MREMAP_MAYMOVE) == 0 || !is_page_aligned(new_addr as u64)) {
        return Err(Errno::EINVAL);
    }
    let aspace = current_aspace()?;
    let res = aspace.mremap(
        VirtAddr::new(old_addr as u64),
        old_len,
        new_len,
        flags,
        VirtAddr::new(new_addr as u64),
    )?;
    Ok(res.as_usize())
}

pub fn sys_madvise(addr: usize, len: usize, advice: i32) -> SysResult<usize> {
    if !is_page_aligned(addr as u64) {
        return Err(Errno::EINVAL);
    }
    if len == 0 {
        return Ok(0);
    }
    match advice {
        MADV_NORMAL
        | MADV_RANDOM
        | MADV_SEQUENTIAL
        | MADV_WILLNEED
        | MADV_DONTNEED
        | MADV_FREE
        | MADV_REMOVE
        | MADV_DONTFORK
        | MADV_DOFORK
        | MADV_MERGEABLE
        | MADV_UNMERGEABLE
        | MADV_HUGEPAGE
        | MADV_NOHUGEPAGE
        | MADV_DONTDUMP
        | MADV_DODUMP => {}
        _ => return Err(Errno::EINVAL),
    }
    let aligned_len = checked_align_up(len, PAGE_SIZE).ok_or(Errno::EINVAL)?;
    let va = VirtAddr::new(addr as u64);
    validate_user_range(va, aligned_len)?;
    if let Ok(aspace) = current_aspace() {
        aspace.madvise(va, aligned_len, advice)?;
    }
    Ok(0)
}

pub fn sys_msync(addr: usize, len: usize, flags: u32) -> SysResult<usize> {
    if !is_page_aligned(addr as u64) {
        return Err(Errno::EINVAL);
    }
    // MS_ASYNC=1, MS_INVALIDATE=2, MS_SYNC=4; MS_ASYNC|MS_SYNC is invalid.
    if (flags & !0x7) != 0 || ((flags & 1) != 0 && (flags & 4) != 0) {
        return Err(Errno::EINVAL);
    }
    if len > 0 {
        validate_user_range(VirtAddr::new(addr as u64), len)?;
    }
    Ok(0)
}

pub fn sys_mincore(addr: usize, len: usize, vec_ptr: usize) -> SysResult<usize> {
    if !is_page_aligned(addr as u64) {
        return Err(Errno::EINVAL);
    }
    if len == 0 {
        return Ok(0);
    }
    let aligned = checked_align_up(len, PAGE_SIZE).ok_or(Errno::ENOMEM)?;
    validate_user_range(VirtAddr::new(addr as u64), aligned)?;
    let npages = aligned / PAGE_SIZE;
    if npages > 65536 {
        return Err(Errno::ENOMEM);
    }
    let aspace = current_aspace()?;
    let mut out = vec![0u8; npages];
    for (i, slot) in out.iter_mut().enumerate() {
        let va = VirtAddr::new((addr as u64).wrapping_add((i * PAGE_SIZE) as u64));
        if aspace.translate(va).is_some() {
            *slot = 1;
        }
    }
    copy_to_user(VirtAddr::new(vec_ptr as u64), &out)?;
    Ok(0)
}
