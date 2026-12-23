//! Static and Dynamic ELF64 loader (`PT_LOAD`, PIE `ET_DYN`, `PT_INTERP`, `PT_TLS`,
//! `#!` shebang scripts, vDSO `AT_SYSINFO_EHDR`, and System V / 4-arch initial user stack).

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use r20_core::addr::{
    align_down_u64, checked_align_up_u64, PageFlags, PhysAddr, VirtAddr, PAGE_SIZE,
};
use r20_core::elf::{
    Elf64Auxv, Elf64File, Elf64Header, Elf64Phdr, AT_BASE, AT_CLKTCK, AT_EGID, AT_ENTRY, AT_EUID,
    AT_EXECFN, AT_FLAGS, AT_GID, AT_HWCAP, AT_NULL, AT_PAGESZ, AT_PHDR, AT_PHENT, AT_PHNUM,
    AT_PLATFORM, AT_RANDOM, AT_SECURE, AT_SYSINFO_EHDR, AT_UID, ELFCLASS64, ELFDATA2LSB, ELFMAG,
    EM_AARCH64, EM_LOONGARCH, EM_RISCV, EM_X86_64, ET_DYN, ET_EXEC, PF_R, PF_W, PF_X, PT_INTERP,
    PT_LOAD, PT_PHDR, PT_TLS,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, PageFaultInfo};
use r20_core::mm_iface::{AddressSpaceOps, MmapFlags, MmapProt};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, SpinLock};
use r20_core::vfs_iface::{FileMode, FileOps, OpenFlags};

use crate::process::normalize_path;
use crate::syscall::sys::fill_random_bytes;
use crate::types::UserLayout;

/// Maximum `#!` shebang interpreter recursion depth (matches Linux `BINPRM_MAX_RECURSION`).
const MAX_SHEBANG_DEPTH: usize = 4;
/// Maximum ELF image size loaded from VFS into kernel memory (64 MiB).
const MAX_ELF_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Registered embedded architecture vDSO ELF64 image bytes (set by `r20-arch-*` / `r20-kernel`).
static VDSO_IMAGE: SpinLock<Option<&'static [u8]>> =
    SpinLock::with_rank(None, LockRank::Driver);

/// Register the architecture's embedded ELF64 vDSO binary image for automatic mapping into
/// every loaded user process (`AT_SYSINFO_EHDR`).
pub fn register_vdso_image(elf_bytes: &'static [u8]) {
    *VDSO_IMAGE.lock() = Some(elf_bytes);
}

/// Register the physical address of the shared 4 KiB vDSO data (`vvar`) page.
/// Delegates directly to `KernelServices::set_vdso_page_pa`.
pub fn register_vdso_data_pa(pa: PhysAddr) {
    KernelServices::set_vdso_page_pa(pa);
}

/// Return the physical address of the shared 4 KiB vDSO data (`vvar`) page,
/// properly handling x86_64 top-2GiB kernel image VAs (`>= 0xFFFF_FFFF_8000_0000`)
/// if `KernelServices::set_vdso_page_pa` has not yet been called.
pub fn resolve_vdso_data_pa(hhdm_offset: u64) -> PhysAddr {
    let pa = KernelServices::vdso_page_pa();
    let va = KernelServices::vdso_page_va().as_u64();
    // On x86_64, `VDSO_PAGE` is linked in top-2GiB (`VIRT_BASE = 0xFFFF_FFFF_8200_0000`,
    // `LOAD_DELTA = 0xFFFF_FFFF_8000_0000`). If `set_vdso_page_pa` was not called yet,
    // `va.wrapping_sub(hhdm_offset)` would produce a bogus PA >= 0x7FFF_8000_0000.
    const X86_KERNEL_LOAD_DELTA: u64 = 0xFFFF_FFFF_8000_0000;
    if va >= X86_KERNEL_LOAD_DELTA && pa.as_u64() == va.wrapping_sub(hhdm_offset) && hhdm_offset != X86_KERNEL_LOAD_DELTA {
        return PhysAddr::new(va - X86_KERNEL_LOAD_DELTA);
    }
    pa
}

/// Return the registered vDSO ELF64 image bytes, if any.
pub fn vdso_image() -> Option<&'static [u8]> {
    *VDSO_IMAGE.lock()
}

/// Extracted `PT_TLS` thread-local storage template from the loaded ELF.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TlsTemplate {
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
}

/// Output of loading an ELF64 executable (static, PIE, or dynamic with `PT_INTERP`) and
/// constructing its initial user stack.
#[derive(Clone, Debug)]
pub struct LoadedElf {
    /// Initial instruction pointer (either main binary entry or dynamic linker `PT_INTERP` entry).
    pub entry: VirtAddr,
    /// Initial 16-byte-aligned user stack pointer pointing to `argc`.
    pub sp: VirtAddr,
    /// Initial program break (`brk`) page-aligned above the highest main `PT_LOAD` segment.
    pub brk_base: VirtAddr,
    /// Address of mapped `AT_PHDR` program header table in user memory.
    pub phdr_va: VirtAddr,
    /// Main executable entry point (`AT_ENTRY`).
    pub main_entry: VirtAddr,
    /// Dynamic linker load base (`AT_BASE`, `0` if static).
    pub interp_base: VirtAddr,
    /// Mapped vDSO ELF base (`AT_SYSINFO_EHDR`, `0` if not mapped).
    pub vdso_base: VirtAddr,
    /// Optional `PT_TLS` template metadata.
    pub tls: Option<TlsTemplate>,
    /// Optional initial TLS pointer (`0` if libc initializes TLS via `arch_prctl`/`tp`).
    pub tls_base: usize,
    /// Canonical resolved filesystem path of the executed ELF binary (for `/proc/self/exe`).
    pub resolved_exe: String,
    /// Auxiliary vector written onto the user stack (for diagnostics and testing).
    pub auxv: Vec<Elf64Auxv>,
}

/// Target memory writer abstraction allowing `elf_loader` to populate either a real
/// [`AddressSpaceOps`] via HHDM physical frame writes OR an in-memory mock address space in
/// host unit tests.
pub trait UserImageWriter {
    fn map_segment_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()>;
    /// Map the initial user stack lazily (demand-paged without `MAP_POPULATE` so an 8 MiB stack
    /// only consumes physical frames for pages actually touched).
    fn map_stack_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()> {
        self.map_segment_pages(start_va, len, prot)
    }
    fn protect_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()>;
    fn write_bytes(&mut self, va: u64, data: &[u8]) -> SysResult<()>;
    fn map_vdso(&mut self, vdso_code: &[u8], layout: &UserLayout) -> SysResult<u64>;
    fn set_brk_base(&mut self, brk: u64) -> SysResult<()>;
}

/// Adapter writing ELF segments and initial user stack directly into a kernel [`AddressSpaceOps`].
pub struct AspaceWriter {
    pub aspace: Arc<dyn AddressSpaceOps>,
    pub hhdm_offset: u64,
}

impl AspaceWriter {
    pub fn new(aspace: Arc<dyn AddressSpaceOps>) -> Self {
        let hhdm_offset = KernelServices::hal().map(|h| h.hhdm_offset()).unwrap_or(0);
        Self { aspace, hhdm_offset }
    }

    fn ensure_mapped_phys(&self, page_va: VirtAddr) -> SysResult<PhysAddr> {
        if let Some((pa, flags)) = self.aspace.translate(page_va) {
            if flags.contains(PageFlags::PRESENT) {
                return Ok(pa);
            }
        }
        // Trigger demand allocation for lazy VMAs so we can populate ELF/stack data directly.
        self.aspace.handle_page_fault(PageFaultInfo {
            fault_addr: page_va,
            is_write: true,
            is_exec: false,
            is_user: true,
            is_present: false,
        })?;
        self.aspace
            .translate(page_va)
            .map(|(pa, _)| pa)
            .ok_or(Errno::EFAULT)
    }

    /// Zero `[va .. va + len)` directly in HHDM physical frames (triggers single COW fault on
    /// writable `MAP_PRIVATE` file tail pages without allocating a zeroing buffer).
    fn zero_bytes(&self, va: u64, len: usize) -> SysResult<()> {
        let mut off = 0usize;
        while off < len {
            let cur_va = va.checked_add(off as u64).ok_or(Errno::EFAULT)?;
            let page_va = VirtAddr::new(align_down_u64(cur_va, PAGE_SIZE as u64));
            let page_off = (cur_va as usize) & (PAGE_SIZE - 1);
            let chunk = (PAGE_SIZE - page_off).min(len - off);
            let page_pa = self.ensure_mapped_phys(page_va)?;
            let dst = page_pa
                .offset(page_off as u64)
                .to_virt(self.hhdm_offset)
                .as_mut_ptr::<u8>();
            // SAFETY: `page_pa` is a writable private physical frame owned by `self.aspace`;
            // `chunk <= PAGE_SIZE - page_off`.
            unsafe {
                core::ptr::write_bytes(dst, 0, chunk);
            }
            off += chunk;
        }
        Ok(())
    }
}

impl UserImageWriter for AspaceWriter {
    fn map_segment_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()> {
        let _ = self.aspace.mmap(
            VirtAddr::new(start_va),
            len,
            prot,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED | MmapFlags::POPULATE,
            None,
            0,
        )?;
        Ok(())
    }

    fn map_stack_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()> {
        // Lazy demand-paged user stack (`MAP_STACK`, no `MAP_POPULATE`): avoids eagerly burning
        // 8 MiB physical RAM on every `execve`; initial argv/envp/auxv writes fault only top pages.
        let _ = self.aspace.mmap(
            VirtAddr::new(start_va),
            len,
            prot,
            MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED | MmapFlags::STACK,
            None,
            0,
        )?;
        Ok(())
    }

    fn protect_pages(&mut self, start_va: u64, len: usize, prot: MmapProt) -> SysResult<()> {
        self.aspace.mprotect(VirtAddr::new(start_va), len, prot)
    }

    fn write_bytes(&mut self, va: u64, data: &[u8]) -> SysResult<()> {
        let mut off = 0usize;
        while off < data.len() {
            let cur_va = va.checked_add(off as u64).ok_or(Errno::EFAULT)?;
            let page_va = VirtAddr::new(align_down_u64(cur_va, PAGE_SIZE as u64));
            let page_off = (cur_va as usize) & (PAGE_SIZE - 1);
            let chunk = (PAGE_SIZE - page_off).min(data.len() - off);
            let page_pa = self.ensure_mapped_phys(page_va)?;
            let dst = page_pa
                .offset(page_off as u64)
                .to_virt(self.hhdm_offset)
                .as_mut_ptr::<u8>();
            // SAFETY: `page_pa` is a valid physical frame owned by `self.aspace` and accessible
            // through the kernel HHDM window; `chunk <= PAGE_SIZE - page_off`.
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr().add(off), dst, chunk);
            }
            off += chunk;
        }
        Ok(())
    }

    fn map_vdso(&mut self, vdso_code: &[u8], layout: &UserLayout) -> SysResult<u64> {
        let vdso_data_pa = resolve_vdso_data_pa(self.hhdm_offset);
        match self.aspace.map_vdso(vdso_code, vdso_data_pa) {
            Ok(va) => Ok(va.as_u64()),
            Err(Errno::ENOSYS) => {
                // Fallback: map vDSO ELF pages directly at `layout.vdso_base`.
                let code_len = checked_align_up_u64(vdso_code.len() as u64, PAGE_SIZE as u64)
                    .ok_or(Errno::ENOMEM)? as usize;
                self.map_segment_pages(
                    layout.vdso_base,
                    code_len,
                    MmapProt::READ | MmapProt::WRITE,
                )?;
                self.write_bytes(layout.vdso_base, vdso_code)?;
                self.protect_pages(
                    layout.vdso_base,
                    code_len,
                    MmapProt::READ | MmapProt::EXEC,
                )?;
                Ok(layout.vdso_base)
            }
            Err(e) => Err(e),
        }
    }

    fn set_brk_base(&mut self, brk: u64) -> SysResult<()> {
        match self.aspace.set_brk_base(VirtAddr::new(brk)) {
            Ok(()) | Err(Errno::ENOSYS) => Ok(()),
            Err(e) => Err(e),
        }
    }
}

/// Read up to `buf.len()` bytes from `file` starting at `offset` (handling short `pread`s).
fn read_file_at(file: &dyn FileOps, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = file.pread(offset + done as u64, &mut buf[done..])?;
        if n == 0 {
            break;
        }
        done += n;
    }
    Ok(done)
}

/// Read an entire already-opened file into a `Vec<u8>` (fallback for non-mmap/overlapping ELFs).
fn read_open_file(file: &dyn FileOps) -> SysResult<Vec<u8>> {
    let st = file.stat()?;
    let size = st.st_size.max(0) as usize;
    if size > MAX_ELF_FILE_BYTES {
        return Err(Errno::ENOMEM);
    }
    let mut data = Vec::with_capacity(size.min(65536));
    let mut chunk = vec![0u8; 16384];
    let mut off = 0u64;
    loop {
        let n = file.pread(off, &mut chunk)?;
        if n == 0 {
            break;
        }
        if data.len() + n > MAX_ELF_FILE_BYTES {
            return Err(Errno::ENOMEM);
        }
        data.extend_from_slice(&chunk[..n]);
        off += n as u64;
    }
    Ok(data)
}

/// Lightweight parsed ELF64 header + program headers read without slurping the full binary.
struct ParsedElfMeta {
    header: Elf64Header,
    phdrs: Vec<Elf64Phdr>,
    interp: Option<String>,
    file_size: u64,
}

#[inline]
fn le_u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le_u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn le_u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn parse_phdr_slice(b: &[u8], off: usize) -> Elf64Phdr {
    Elf64Phdr {
        p_type: le_u32_at(b, off),
        p_flags: le_u32_at(b, off + 4),
        p_offset: le_u64_at(b, off + 8),
        p_vaddr: le_u64_at(b, off + 16),
        p_paddr: le_u64_at(b, off + 24),
        p_filesz: le_u64_at(b, off + 32),
        p_memsz: le_u64_at(b, off + 40),
        p_align: le_u64_at(b, off + 48),
    }
}

/// Parse only the ELF64 header, program header table, and optional `PT_INTERP` path from an open
/// file using its pre-read `head` prefix (usually fits completely inside the first 4 KiB page!).
fn parse_elf_meta_from_file(
    file: &dyn FileOps,
    head: &[u8],
    arch: ArchKind,
) -> SysResult<ParsedElfMeta> {
    if head.len() < 64
        || head[0..4] != ELFMAG
        || head[4] != ELFCLASS64
        || head[5] != ELFDATA2LSB
    {
        return Err(Errno::ENOEXEC);
    }
    let mut e_ident = [0u8; 16];
    e_ident.copy_from_slice(&head[0..16]);
    let header = Elf64Header {
        e_ident,
        e_type: le_u16_at(head, 16),
        e_machine: le_u16_at(head, 18),
        e_version: le_u32_at(head, 20),
        e_entry: le_u64_at(head, 24),
        e_phoff: le_u64_at(head, 32),
        e_shoff: le_u64_at(head, 40),
        e_flags: le_u32_at(head, 48),
        e_ehsize: le_u16_at(head, 52),
        e_phentsize: le_u16_at(head, 54),
        e_phnum: le_u16_at(head, 56),
        e_shentsize: le_u16_at(head, 58),
        e_shnum: le_u16_at(head, 60),
        e_shstrndx: le_u16_at(head, 62),
    };
    if (header.e_type != ET_EXEC && header.e_type != ET_DYN)
        || header.e_machine != expected_e_machine(arch)
    {
        return Err(Errno::ENOEXEC);
    }
    let file_size = file.stat()?.st_size.max(0) as u64;
    if file_size > MAX_ELF_FILE_BYTES as u64 {
        return Err(Errno::ENOMEM);
    }

    let phnum = header.e_phnum as usize;
    let phent = header.e_phentsize as usize;
    let mut phdrs = Vec::with_capacity(phnum);
    if phnum > 0 {
        if phent < 56 || phnum > 1024 {
            return Err(Errno::ENOEXEC);
        }
        let ph_bytes = phnum.checked_mul(phent).ok_or(Errno::ENOEXEC)?;
        let ph_end = header
            .e_phoff
            .checked_add(ph_bytes as u64)
            .ok_or(Errno::ENOEXEC)?;
        if ph_end > file_size {
            return Err(Errno::ENOEXEC);
        }
        if ph_end <= head.len() as u64 {
            let base = header.e_phoff as usize;
            for i in 0..phnum {
                phdrs.push(parse_phdr_slice(head, base + i * phent));
            }
        } else {
            let mut ph_buf = vec![0u8; ph_bytes];
            let got = read_file_at(file, header.e_phoff, &mut ph_buf)?;
            if got < ph_bytes {
                return Err(Errno::ENOEXEC);
            }
            for i in 0..phnum {
                phdrs.push(parse_phdr_slice(&ph_buf, i * phent));
            }
        }
    }

    let mut interp = None;
    if let Some(iph) = phdrs.iter().find(|p| p.p_type == PT_INTERP) {
        let len = iph.p_filesz as usize;
        let iend = iph
            .p_offset
            .checked_add(iph.p_filesz)
            .ok_or(Errno::ENOEXEC)?;
        if len == 0 || len > 512 || iend > file_size {
            return Err(Errno::ENOEXEC);
        }
        let mut stack_interp = [0u8; 512];
        let raw = if iend <= head.len() as u64 {
            &head[iph.p_offset as usize..iend as usize]
        } else {
            let got = read_file_at(file, iph.p_offset, &mut stack_interp[..len])?;
            if got < len {
                return Err(Errno::ENOEXEC);
            }
            &stack_interp[..len]
        };
        let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let s = core::str::from_utf8(&raw[..nul]).map_err(|_| Errno::ENOEXEC)?;
        if !s.is_empty() {
            interp = Some(s.to_string());
        }
    }

    Ok(ParsedElfMeta {
        header,
        phdrs,
        interp,
        file_size,
    })
}

/// Zero-copy demand-paged ELF64 segment mapper backed directly by the open VFS page cache
/// (`MAP_PRIVATE | MAP_FIXED`), identical in spirit to Linux `load_elf_binary`.
///
/// Returns `Ok(Some(info))` on success, `Ok(None)` if the file or segment layout requires the
/// eager buffer fallback (e.g. non-`mmap_frame` files, misaligned `p_vaddr`/`p_offset`, or
/// adjacent `PT_LOAD` segments overlapping on the same 4 KiB page).
fn try_mmap_elf_from_file(
    file: &Arc<dyn FileOps>,
    meta: &ParsedElfMeta,
    load_bias: u64,
    layout: &UserLayout,
    writer: &mut AspaceWriter,
) -> SysResult<Option<MappedElfInfo>> {
    // Probe whether this file exposes page-cache frames (Ext4/Tmpfs/memfd -> Ok; mock -> ENODEV).
    if file.mmap_frame(0).is_err() {
        return Ok(None);
    }

    let mut loads: Vec<(Elf64Phdr, u64, u64)> = Vec::new();
    let mut max_vaddr = 0u64;
    let mut phdr_va = 0u64;
    if let Some(pt_phdr) = meta.phdrs.iter().find(|p| p.p_type == PT_PHDR) {
        phdr_va = load_bias
            .checked_add(pt_phdr.p_vaddr)
            .ok_or(Errno::ENOEXEC)?;
    }
    let phoff = meta.header.e_phoff;

    for ph in meta.phdrs.iter().filter(|p| p.p_type == PT_LOAD) {
        if ph.p_memsz == 0 {
            continue;
        }
        if ph.p_filesz > ph.p_memsz {
            return Err(Errno::ENOEXEC);
        }
        let file_end_off = ph
            .p_offset
            .checked_add(ph.p_filesz)
            .ok_or(Errno::ENOEXEC)?;
        if file_end_off > meta.file_size {
            return Err(Errno::ENOEXEC);
        }
        if ph.p_filesz > 0 && (ph.p_vaddr & (PAGE_SIZE as u64 - 1)) != (ph.p_offset & (PAGE_SIZE as u64 - 1)) {
            return Ok(None);
        }
        // Partial BSS tail zeroing needs writable COW mapping on the tail page.
        if ph.p_memsz > ph.p_filesz && (ph.p_flags & PF_W) == 0 {
            return Ok(None);
        }
        let seg_start = load_bias.checked_add(ph.p_vaddr).ok_or(Errno::ENOEXEC)?;
        let seg_end = seg_start.checked_add(ph.p_memsz).ok_or(Errno::ENOEXEC)?;
        let page_start = align_down_u64(seg_start, PAGE_SIZE as u64);
        let page_end =
            checked_align_up_u64(seg_end, PAGE_SIZE as u64).ok_or(Errno::ENOEXEC)?;
        if page_end > layout.addr_limit {
            return Err(Errno::ENOMEM);
        }
        // Reject if any two `PT_LOAD` segments share a 4 KiB virtual page (fall back cleanly).
        for &(_, prev_start, prev_end) in &loads {
            if page_start < prev_end && prev_start < page_end {
                return Ok(None);
            }
        }
        if page_end > max_vaddr {
            max_vaddr = page_end;
        }
        if phdr_va == 0 && phoff >= ph.p_offset && phoff < file_end_off {
            phdr_va = seg_start + (phoff - ph.p_offset);
        }
        loads.push((*ph, page_start, page_end));
    }

    if loads.is_empty() {
        return Err(Errno::ENOEXEC);
    }

    for (ph, page_start, mem_end_page) in loads {
        let prot = phdr_prot(ph.p_flags);
        if ph.p_filesz == 0 {
            let _ = writer.aspace.mmap(
                VirtAddr::new(page_start),
                (mem_end_page - page_start) as usize,
                prot,
                MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
                None,
                0,
            )?;
            continue;
        }
        let seg_start = load_bias + ph.p_vaddr;
        let file_end = seg_start + ph.p_filesz;
        let file_end_page =
            checked_align_up_u64(file_end, PAGE_SIZE as u64).ok_or(Errno::ENOEXEC)?;
        let file_off_aligned = align_down_u64(ph.p_offset, PAGE_SIZE as u64);

        // Zero-copy shared page-cache mapping (automatic COW on write, fault-around on read/exec).
        let _ = writer.aspace.mmap(
            VirtAddr::new(page_start),
            (file_end_page - page_start) as usize,
            prot,
            MmapFlags::PRIVATE | MmapFlags::FIXED,
            Some(Arc::clone(file)),
            file_off_aligned,
        )?;

        if ph.p_memsz > ph.p_filesz {
            // Pad-zero partial BSS tail inside the final file-backed page (triggers COW on 1 page).
            if file_end < file_end_page {
                writer.zero_bytes(file_end, (file_end_page - file_end) as usize)?;
            }
            // Map pure BSS pages above `file_end_page` as lazy zero-fill anonymous pages.
            if mem_end_page > file_end_page {
                let _ = writer.aspace.mmap(
                    VirtAddr::new(file_end_page),
                    (mem_end_page - file_end_page) as usize,
                    prot,
                    MmapFlags::PRIVATE | MmapFlags::ANONYMOUS | MmapFlags::FIXED,
                    None,
                    0,
                )?;
            }
        }
    }

    let tls = meta
        .phdrs
        .iter()
        .find(|p| p.p_type == PT_TLS)
        .map(|t| TlsTemplate {
            vaddr: load_bias.wrapping_add(t.p_vaddr),
            filesz: t.p_filesz,
            memsz: t.p_memsz,
            align: t.p_align.max(1),
        });
    let entry = load_bias
        .checked_add(meta.header.e_entry)
        .ok_or(Errno::ENOEXEC)?;

    Ok(Some(MappedElfInfo {
        entry,
        phdr_va,
        max_vaddr,
        tls,
    }))
}

/// Map an already-opened ELF file into `writer`, preferring zero-copy file-backed `mmap` and
/// falling back to eager buffer loading only when required.
fn map_open_elf_file(
    file: &Arc<dyn FileOps>,
    meta: &ParsedElfMeta,
    load_bias: u64,
    layout: &UserLayout,
    writer: &mut AspaceWriter,
) -> SysResult<MappedElfInfo> {
    if let Some(info) = try_mmap_elf_from_file(file, meta, load_bias, layout, writer)? {
        return Ok(info);
    }
    let image = read_open_file(file.as_ref())?;
    let elf = Elf64File::parse(&image)?;
    map_elf_segments(&elf, load_bias, layout, writer)
}

/// Parse a `#!interpreter [optional-arg]` shebang line from a script header.
pub fn parse_shebang(data: &[u8]) -> Option<(String, Option<String>)> {
    if data.len() < 3 || data[0] != b'#' || data[1] != b'!' {
        return None;
    }
    let line_end = data
        .iter()
        .take(256)
        .position(|&b| b == b'\n' || b == b'\r')
        .unwrap_or_else(|| data.len().min(256));
    let line = core::str::from_utf8(&data[2..line_end]).ok()?.trim();
    if line.is_empty() {
        return None;
    }
    let mut parts = line.splitn(2, |c: char| c == ' ' || c == '\t');
    let interp = parts.next()?.trim();
    if interp.is_empty() {
        return None;
    }
    let opt_arg = parts
        .next()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    Some((interp.to_string(), opt_arg))
}

#[inline]
const fn expected_e_machine(arch: ArchKind) -> u16 {
    match arch {
        ArchKind::X86_64 => EM_X86_64,
        ArchKind::Aarch64 => EM_AARCH64,
        ArchKind::Riscv64 => EM_RISCV,
        ArchKind::Loongarch64 => EM_LOONGARCH,
    }
}

#[inline]
const fn phdr_prot(p_flags: u32) -> MmapProt {
    let mut bits = 0u32;
    if (p_flags & PF_R) != 0 {
        bits |= MmapProt::READ.bits();
    }
    if (p_flags & PF_W) != 0 {
        bits |= MmapProt::WRITE.bits();
    }
    if (p_flags & PF_X) != 0 {
        bits |= MmapProt::EXEC.bits();
    }
    MmapProt(bits)
}

struct MappedElfInfo {
    entry: u64,
    phdr_va: u64,
    max_vaddr: u64,
    tls: Option<TlsTemplate>,
}

/// Map all `PT_LOAD` segments of an [`Elf64File`] at `load_bias` into `writer`.
fn map_elf_segments(
    elf: &Elf64File<'_>,
    load_bias: u64,
    layout: &UserLayout,
    writer: &mut dyn UserImageWriter,
) -> SysResult<MappedElfInfo> {
    let loads: Vec<Elf64Phdr> = elf.load_segments().collect();
    if loads.is_empty() {
        return Err(Errno::ENOEXEC);
    }

    // Collect merged page permissions (handles adjacent PT_LOAD segments sharing a 4 KiB page).
    let mut page_perms: BTreeMap<u64, MmapProt> = BTreeMap::new();
    let mut max_vaddr = 0u64;
    let mut phdr_va = 0u64;

    if let Some(pt_phdr) = elf.phdrs().find(|p| p.p_type == PT_PHDR) {
        phdr_va = load_bias
            .checked_add(pt_phdr.p_vaddr)
            .ok_or(Errno::ENOEXEC)?;
    }

    let phoff = elf.header().e_phoff;

    for ph in &loads {
        if ph.p_memsz == 0 {
            continue;
        }
        if ph.p_filesz > ph.p_memsz {
            return Err(Errno::ENOEXEC);
        }
        let seg_start = load_bias.checked_add(ph.p_vaddr).ok_or(Errno::ENOEXEC)?;
        let seg_end = seg_start.checked_add(ph.p_memsz).ok_or(Errno::ENOEXEC)?;
        let page_start = align_down_u64(seg_start, PAGE_SIZE as u64);
        let page_end =
            checked_align_up_u64(seg_end, PAGE_SIZE as u64).ok_or(Errno::ENOEXEC)?;
        if page_end > layout.addr_limit {
            return Err(Errno::ENOMEM);
        }
        if page_end > max_vaddr {
            max_vaddr = page_end;
        }
        if phdr_va == 0 && phoff >= ph.p_offset && phoff < ph.p_offset.saturating_add(ph.p_filesz) {
            phdr_va = seg_start + (phoff - ph.p_offset);
        }
        let prot = phdr_prot(ph.p_flags);
        let mut p = page_start;
        while p < page_end {
            let entry = page_perms.entry(p).or_insert(MmapProt::NONE);
            *entry |= prot;
            p += PAGE_SIZE as u64;
        }
    }

    // Map contiguous runs of pages RW first so we can populate file data and zero BSS.
    let pages: Vec<(u64, MmapProt)> = page_perms.into_iter().collect();
    let mut idx = 0;
    while idx < pages.len() {
        let run_start = pages[idx].0;
        let mut run_end = run_start + PAGE_SIZE as u64;
        idx += 1;
        while idx < pages.len() && pages[idx].0 == run_end {
            run_end += PAGE_SIZE as u64;
            idx += 1;
        }
        let run_len = (run_end - run_start) as usize;
        writer.map_segment_pages(run_start, run_len, MmapProt::READ | MmapProt::WRITE)?;
    }

    // Copy segment file payloads (BSS remainder is already zeroed by fresh anonymous pages).
    for ph in &loads {
        if ph.p_filesz == 0 {
            continue;
        }
        let data = elf.segment_data(ph)?;
        let seg_start = load_bias.checked_add(ph.p_vaddr).ok_or(Errno::ENOEXEC)?;
        writer.write_bytes(seg_start, data)?;
    }

    // Apply final merged per-run protection flags (PF_R / PF_W / PF_X).
    let mut i = 0;
    while i < pages.len() {
        let start = pages[i].0;
        let prot = pages[i].1;
        let mut end = start + PAGE_SIZE as u64;
        i += 1;
        while i < pages.len() && pages[i].0 == end && pages[i].1 == prot {
            end += PAGE_SIZE as u64;
            i += 1;
        }
        writer.protect_pages(start, (end - start) as usize, prot)?;
    }

    let tls = elf.tls_segment().map(|t| TlsTemplate {
        vaddr: load_bias.wrapping_add(t.p_vaddr),
        filesz: t.p_filesz,
        memsz: t.p_memsz,
        align: t.p_align.max(1),
    });

    let entry = load_bias
        .checked_add(elf.entry())
        .ok_or(Errno::ENOEXEC)?;

    Ok(MappedElfInfo {
        entry,
        phdr_va,
        max_vaddr,
        tls,
    })
}

/// Load an ELF64 executable (static, PIE, or dynamic with `PT_INTERP`) and build the complete
/// initial user stack (`argc`, `argv`, `envp`, and Linux `AT_*` auxiliary vector).
pub fn load_elf_image<F>(
    arch: ArchKind,
    exec_path: &str,
    elf_bytes: &[u8],
    argv: &[String],
    envp: &[String],
    writer: &mut dyn UserImageWriter,
    mut load_interp: F,
) -> SysResult<LoadedElf>
where
    F: FnMut(&str) -> SysResult<Vec<u8>>,
{
    let elf = Elf64File::parse(elf_bytes)?;
    let hdr = elf.header();
    if hdr.e_type != ET_EXEC && hdr.e_type != ET_DYN {
        return Err(Errno::ENOEXEC);
    }
    if hdr.e_machine != expected_e_machine(arch) {
        return Err(Errno::ENOEXEC);
    }

    let layout = UserLayout::for_arch(arch);
    let main_bias = if elf.is_pie() { layout.pie_base } else { 0 };
    let main_info = map_elf_segments(&elf, main_bias, &layout, writer)?;

    // Optional dynamic linker (`PT_INTERP`).
    let (entry_va, interp_base) = if let Some(interp_path) = elf.interp() {
        let interp_bytes = load_interp(interp_path)?;
        let interp_elf = Elf64File::parse(&interp_bytes)?;
        if interp_elf.header().e_machine != expected_e_machine(arch) {
            return Err(Errno::ENOEXEC);
        }
        let ibase = if interp_elf.is_pie() {
            layout.interp_base
        } else {
            0
        };
        let interp_info = map_elf_segments(&interp_elf, ibase, &layout, writer)?;
        (interp_info.entry, ibase)
    } else {
        (main_info.entry, 0)
    };

    finish_loaded_elf(
        arch,
        exec_path,
        hdr,
        main_info,
        entry_va,
        interp_base,
        argv,
        envp,
        &layout,
        writer,
    )
}

/// Shared epilogue for both `load_elf_image` and zero-copy `exec_from_vfs`: maps vDSO, sets `brk`,
/// maps the lazy 8 MiB user stack, and writes `argv`/`envp`/`AT_*` auxiliary vector with zero
/// per-string heap allocations.
#[allow(clippy::too_many_arguments)]
fn finish_loaded_elf(
    arch: ArchKind,
    exec_path: &str,
    hdr: &Elf64Header,
    main_info: MappedElfInfo,
    entry_va: u64,
    interp_base: u64,
    argv: &[String],
    envp: &[String],
    layout: &UserLayout,
    writer: &mut dyn UserImageWriter,
) -> SysResult<LoadedElf> {
    // Optional vDSO mapping (`AT_SYSINFO_EHDR`).
    let vdso_base = if let Some(vdso_bytes) = vdso_image() {
        writer.map_vdso(vdso_bytes, layout).unwrap_or(0)
    } else {
        0
    };

    // Set program break right above the main binary's highest mapped page.
    let brk_base = checked_align_up_u64(main_info.max_vaddr, PAGE_SIZE as u64)
        .ok_or(Errno::ENOMEM)?;
    writer.set_brk_base(brk_base)?;

    // Map user stack (`[stack_bottom .. stack_top)`), lazily demand-paged (8 MiB).
    let stack_top = layout.stack_top;
    let stack_bottom = stack_top - layout.stack_size as u64;
    writer.map_stack_pages(stack_bottom, layout.stack_size, MmapProt::READ | MmapProt::WRITE)?;

    // Build initial user stack from top downward without per-string heap allocations.
    let mut cursor = stack_top;
    let mut push_cstr = |w: &mut dyn UserImageWriter, s: &str| -> SysResult<u64> {
        let bytes = s.as_bytes();
        let total = bytes.len() + 1;
        cursor = cursor
            .checked_sub(total as u64)
            .ok_or(Errno::E2BIG)?;
        if cursor < stack_bottom {
            return Err(Errno::E2BIG);
        }
        w.write_bytes(cursor, bytes)?;
        w.write_bytes(cursor + bytes.len() as u64, &[0u8])?;
        Ok(cursor)
    };

    // 1. Exec filename (`AT_EXECFN`) & platform string (`AT_PLATFORM`).
    let execfn_va = push_cstr(writer, exec_path)?;
    let platform_va = push_cstr(writer, arch.as_str())?;

    // 2. Environment strings (`envp`).
    let mut env_ptrs = Vec::with_capacity(envp.len());
    for e in envp {
        env_ptrs.push(push_cstr(writer, e)?);
    }

    // 3. Argument strings (`argv`).
    let mut arg_ptrs = Vec::with_capacity(argv.len().max(1));
    if argv.is_empty() {
        arg_ptrs.push(push_cstr(writer, exec_path)?);
    } else {
        for a in argv {
            arg_ptrs.push(push_cstr(writer, a)?);
        }
    }

    // 4. 16 random bytes (`AT_RANDOM`), 16-byte aligned.
    drop(push_cstr);
    cursor = (cursor & !15).checked_sub(16).ok_or(Errno::E2BIG)?;
    if cursor < stack_bottom {
        return Err(Errno::E2BIG);
    }
    let mut rand16 = [0u8; 16];
    fill_random_bytes(&mut rand16);
    writer.write_bytes(cursor, &rand16)?;
    let random_va = cursor;

    // 5. Assemble Linux auxiliary vector.
    let (uid, euid, gid, egid) = if crate::process::CREDS_MODIFIED.load(core::sync::atomic::Ordering::Acquire) {
        let c = *crate::process::current_process().creds.lock();
        (c.uid as u64, c.euid as u64, c.gid as u64, c.egid as u64)
    } else {
        (0u64, 0u64, 0u64, 0u64)
    };
    let mut auxv = vec![
        Elf64Auxv { key: AT_PHDR, val: main_info.phdr_va },
        Elf64Auxv { key: AT_PHENT, val: hdr.e_phentsize as u64 },
        Elf64Auxv { key: AT_PHNUM, val: hdr.e_phnum as u64 },
        Elf64Auxv { key: AT_PAGESZ, val: PAGE_SIZE as u64 },
        Elf64Auxv { key: AT_BASE, val: interp_base },
        Elf64Auxv { key: AT_FLAGS, val: 0 },
        Elf64Auxv { key: AT_ENTRY, val: main_info.entry },
        Elf64Auxv { key: AT_UID, val: uid },
        Elf64Auxv { key: AT_EUID, val: euid },
        Elf64Auxv { key: AT_GID, val: gid },
        Elf64Auxv { key: AT_EGID, val: egid },
        Elf64Auxv { key: AT_PLATFORM, val: platform_va },
        Elf64Auxv { key: AT_HWCAP, val: 0 },
        Elf64Auxv { key: AT_CLKTCK, val: 100 },
        Elf64Auxv { key: AT_SECURE, val: 0 },
        Elf64Auxv { key: AT_RANDOM, val: random_va },
        Elf64Auxv { key: AT_EXECFN, val: execfn_va },
    ];
    if vdso_base != 0 {
        auxv.push(Elf64Auxv {
            key: AT_SYSINFO_EHDR,
            val: vdso_base,
        });
    }
    auxv.push(Elf64Auxv {
        key: AT_NULL,
        val: 0,
    });

    // 6. Compute exact frame byte size and align final `sp` down to 16-byte boundary.
    let total_u64s = 1 + arg_ptrs.len() + 1 + env_ptrs.len() + 1 + auxv.len() * 2;
    let frame_bytes = (total_u64s * 8) as u64;
    let sp = (cursor.checked_sub(frame_bytes).ok_or(Errno::E2BIG)?) & !15;
    if sp < stack_bottom {
        return Err(Errno::E2BIG);
    }

    let mut frame_buf = Vec::with_capacity(frame_bytes as usize);
    frame_buf.extend_from_slice(&(arg_ptrs.len() as u64).to_le_bytes());
    for &p in &arg_ptrs {
        frame_buf.extend_from_slice(&p.to_le_bytes());
    }
    frame_buf.extend_from_slice(&0u64.to_le_bytes());
    for &p in &env_ptrs {
        frame_buf.extend_from_slice(&p.to_le_bytes());
    }
    frame_buf.extend_from_slice(&0u64.to_le_bytes());
    for a in &auxv {
        frame_buf.extend_from_slice(&a.key.to_le_bytes());
        frame_buf.extend_from_slice(&a.val.to_le_bytes());
    }
    writer.write_bytes(sp, &frame_buf)?;

    Ok(LoadedElf {
        entry: VirtAddr::new(entry_va),
        sp: VirtAddr::new(sp),
        brk_base: VirtAddr::new(brk_base),
        phdr_va: VirtAddr::new(main_info.phdr_va),
        main_entry: VirtAddr::new(main_info.entry),
        interp_base: VirtAddr::new(interp_base),
        vdso_base: VirtAddr::new(vdso_base),
        tls: main_info.tls,
        tls_base: 0,
        resolved_exe: String::from(exec_path),
        auxv,
    })
}

/// Resolve an executable path (including `#!` shebang scripts) from `VfsOps`, zero-copy demand-map
/// it (and its optional `PT_INTERP` dynamic linker) into a fresh [`AddressSpaceOps`], activate it
/// on the current process, and return [`LoadedElf`].
pub fn exec_from_vfs(
    arch: ArchKind,
    base: &str,
    path: &str,
    argv: &[String],
    envp: &[String],
) -> SysResult<LoadedElf> {
    let vfs = KernelServices::vfs().ok_or(Errno::ENOENT)?;
    let mut cur_path = normalize_path(base, path);
    let mut cur_argv: Vec<String> = if argv.is_empty() {
        vec![cur_path.clone()]
    } else {
        argv.to_vec()
    };

    let mut head = [0u8; PAGE_SIZE];
    let (main_file, main_meta, resolved_exe) = {
        let mut resolved: Option<(Arc<dyn FileOps>, ParsedElfMeta, String)> = None;
        for depth in 0..=MAX_SHEBANG_DEPTH {
            let (file, canon_opt) =
                vfs.open_with_path("/", &cur_path, OpenFlags::O_RDONLY, FileMode::reg(0))?;
            let head_len = read_file_at(file.as_ref(), 0, &mut head)?;
            if let Some((interp, opt_arg)) = parse_shebang(&head[..head_len]) {
                if depth == MAX_SHEBANG_DEPTH {
                    return Err(Errno::ELOOP);
                }
                let mut next_argv = Vec::with_capacity(cur_argv.len() + 2);
                next_argv.push(interp.clone());
                if let Some(arg) = opt_arg {
                    next_argv.push(arg);
                }
                next_argv.push(cur_path.clone());
                if cur_argv.len() > 1 {
                    next_argv.extend_from_slice(&cur_argv[1..]);
                }
                cur_path = normalize_path("/", &interp);
                cur_argv = next_argv;
                continue;
            }
            let meta = parse_elf_meta_from_file(file.as_ref(), &head[..head_len], arch)?;
            let exe_real = canon_opt.unwrap_or_else(|| cur_path.clone());
            resolved = Some((file, meta, exe_real));
            break;
        }
        resolved.ok_or(Errno::ENOEXEC)?
    };

    // Open & validate `PT_INTERP` BEFORE creating `new_aspace` so missing linker fails cleanly.
    let interp_pair = if let Some(ref interp_path) = main_meta.interp {
        let ifile = vfs.open("/", interp_path, OpenFlags::O_RDONLY, FileMode::reg(0))?;
        let ihead_len = read_file_at(ifile.as_ref(), 0, &mut head)?;
        let imeta = parse_elf_meta_from_file(ifile.as_ref(), &head[..ihead_len], arch)?;
        Some((ifile, imeta))
    } else {
        None
    };

    // Create a brand-new address space for the new image (or reuse current if factory absent).
    let (new_aspace, is_new) = match KernelServices::new_address_space() {
        Ok(aspace) => (aspace, true),
        Err(_) => {
            let existing = KernelServices::sched()
                .and_then(|s| s.current_address_space())
                .ok_or(Errno::ENOMEM)?;
            (existing, false)
        }
    };

    let layout = UserLayout::for_arch(arch);
    let mut writer = AspaceWriter::new(Arc::clone(&new_aspace));
    let main_bias = if main_meta.header.e_type == ET_DYN {
        layout.pie_base
    } else {
        0
    };
    let main_info = map_open_elf_file(&main_file, &main_meta, main_bias, &layout, &mut writer)?;

    let (entry_va, interp_base) = if let Some((ref ifile, ref imeta)) = interp_pair {
        let ibase = if imeta.header.e_type == ET_DYN {
            layout.interp_base
        } else {
            0
        };
        let interp_info = map_open_elf_file(ifile, imeta, ibase, &layout, &mut writer)?;
        (interp_info.entry, ibase)
    } else {
        (main_info.entry, 0)
    };

    let mut loaded = finish_loaded_elf(
        arch,
        &cur_path,
        &main_meta.header,
        main_info,
        entry_va,
        interp_base,
        &cur_argv,
        envp,
        &layout,
        &mut writer,
    )?;
    loaded.resolved_exe = resolved_exe;

    if is_new {
        if let Some(sched) = KernelServices::sched() {
            let _ = sched.set_current_address_space(Arc::clone(&new_aspace));
        }
        new_aspace.activate();
    }

    Ok(loaded)
}
