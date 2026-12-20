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
    Elf64Auxv, Elf64File, Elf64Phdr, AT_BASE, AT_CLKTCK, AT_EGID, AT_ENTRY, AT_EUID, AT_EXECFN,
    AT_FLAGS, AT_GID, AT_HWCAP, AT_NULL, AT_PAGESZ, AT_PHDR, AT_PHENT, AT_PHNUM, AT_PLATFORM,
    AT_RANDOM, AT_SECURE, AT_SYSINFO_EHDR, AT_UID, EM_AARCH64, EM_LOONGARCH, EM_RISCV, EM_X86_64,
    ET_DYN, ET_EXEC, PF_R, PF_W, PF_X, PT_PHDR,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{ArchKind, PageFaultInfo};
use r20_core::mm_iface::{AddressSpaceOps, MmapFlags, MmapProt};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, SpinLock};
use r20_core::vfs_iface::{FileMode, OpenFlags};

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

/// Read an entire file from `VfsOps` into a `Vec<u8>`.
fn read_vfs_file(base: &str, path: &str) -> SysResult<Vec<u8>> {
    let vfs = KernelServices::vfs().ok_or(Errno::ENOENT)?;
    let file = vfs.open(base, path, OpenFlags::O_RDONLY, FileMode::reg(0))?;
    let st = file.stat()?;
    let size = st.st_size.max(0) as usize;
    if size > MAX_ELF_FILE_BYTES {
        return Err(Errno::ENOMEM);
    }
    let mut data = Vec::with_capacity(size.min(65536));
    let mut chunk = vec![0u8; 16384];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        if data.len() + n > MAX_ELF_FILE_BYTES {
            return Err(Errno::ENOMEM);
        }
        data.extend_from_slice(&chunk[..n]);
    }
    Ok(data)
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

    // Optional vDSO mapping (`AT_SYSINFO_EHDR`).
    let vdso_base = if let Some(vdso_bytes) = vdso_image() {
        writer.map_vdso(vdso_bytes, &layout).unwrap_or(0)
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

    // Build initial user stack from top downward.
    let mut cursor = stack_top;

    // Helper: push raw bytes downward onto stack, returning their user VA.
    let mut push_bytes = |w: &mut dyn UserImageWriter, bytes: &[u8]| -> SysResult<u64> {
        cursor = cursor
            .checked_sub(bytes.len() as u64)
            .ok_or(Errno::E2BIG)?;
        if cursor < stack_bottom {
            return Err(Errno::E2BIG);
        }
        w.write_bytes(cursor, bytes)?;
        Ok(cursor)
    };

    // 1. Exec filename (`AT_EXECFN`) & platform string (`AT_PLATFORM`).
    let mut execfn_buf = exec_path.as_bytes().to_vec();
    execfn_buf.push(0);
    let execfn_va = push_bytes(writer, &execfn_buf)?;

    let mut platform_buf = arch.as_str().as_bytes().to_vec();
    platform_buf.push(0);
    let platform_va = push_bytes(writer, &platform_buf)?;

    // 2. Environment strings (`envp`).
    let mut env_ptrs = Vec::with_capacity(envp.len());
    for e in envp {
        let mut b = e.as_bytes().to_vec();
        b.push(0);
        env_ptrs.push(push_bytes(writer, &b)?);
    }

    // 3. Argument strings (`argv`).
    let eff_argv: Vec<String> = if argv.is_empty() {
        vec![exec_path.to_string()]
    } else {
        argv.to_vec()
    };
    let mut arg_ptrs = Vec::with_capacity(eff_argv.len());
    for a in &eff_argv {
        let mut b = a.as_bytes().to_vec();
        b.push(0);
        arg_ptrs.push(push_bytes(writer, &b)?);
    }

    // 4. 16 random bytes (`AT_RANDOM`), 16-byte aligned.
    drop(push_bytes);
    cursor = (cursor & !15).checked_sub(16).ok_or(Errno::E2BIG)?;
    if cursor < stack_bottom {
        return Err(Errno::E2BIG);
    }
    let mut rand16 = [0u8; 16];
    fill_random_bytes(&mut rand16);
    writer.write_bytes(cursor, &rand16)?;
    let random_va = cursor;

    // 5. Assemble Linux auxiliary vector.
    let mut auxv = vec![
        Elf64Auxv { key: AT_PHDR, val: main_info.phdr_va },
        Elf64Auxv { key: AT_PHENT, val: hdr.e_phentsize as u64 },
        Elf64Auxv { key: AT_PHNUM, val: hdr.e_phnum as u64 },
        Elf64Auxv { key: AT_PAGESZ, val: PAGE_SIZE as u64 },
        Elf64Auxv { key: AT_BASE, val: interp_base },
        Elf64Auxv { key: AT_FLAGS, val: 0 },
        Elf64Auxv { key: AT_ENTRY, val: main_info.entry },
        Elf64Auxv { key: AT_UID, val: 0 },
        Elf64Auxv { key: AT_EUID, val: 0 },
        Elf64Auxv { key: AT_GID, val: 0 },
        Elf64Auxv { key: AT_EGID, val: 0 },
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
        auxv,
    })
}

/// Resolve an executable path (including `#!` shebang scripts) from `VfsOps`, load it into a
/// fresh [`AddressSpaceOps`], activate it on the current process, and return [`LoadedElf`].
pub fn exec_from_vfs(
    arch: ArchKind,
    base: &str,
    path: &str,
    argv: &[String],
    envp: &[String],
) -> SysResult<LoadedElf> {
    let mut cur_path = normalize_path(base, path);
    let mut cur_argv: Vec<String> = if argv.is_empty() {
        vec![cur_path.clone()]
    } else {
        argv.to_vec()
    };

    let mut image = Vec::new();
    for depth in 0..=MAX_SHEBANG_DEPTH {
        image = read_vfs_file("/", &cur_path)?;
        if let Some((interp, opt_arg)) = parse_shebang(&image) {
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
        } else {
            break;
        }
    }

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

    let mut writer = AspaceWriter::new(Arc::clone(&new_aspace));
    let loaded = load_elf_image(
        arch,
        &cur_path,
        &image,
        &cur_argv,
        envp,
        &mut writer,
        |interp_path| read_vfs_file("/", interp_path),
    )?;

    if is_new {
        if let Some(sched) = KernelServices::sched() {
            let _ = sched.set_current_address_space(Arc::clone(&new_aspace));
        }
        new_aspace.activate();
    }

    Ok(loaded)
}
