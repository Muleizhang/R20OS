//! Zero-allocation ELF64 parser and Linux auxiliary vector (`AT_*`) constants.

use crate::addr::PageFlags;
use crate::errno::{Errno, SysResult};

pub const ELFMAG: [u8; 4] = *b"\x7fELF";
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;

// ELF file types (e_type).
pub const ET_NONE: u16 = 0;
pub const ET_REL: u16 = 1;
pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;
pub const ET_CORE: u16 = 4;

// ELF machine types (e_machine).
pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
pub const EM_RISCV: u16 = 243;
pub const EM_LOONGARCH: u16 = 258;

// Program header types (p_type).
pub const PT_NULL: u32 = 0;
pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;
pub const PT_INTERP: u32 = 3;
pub const PT_NOTE: u32 = 4;
pub const PT_SHLIB: u32 = 5;
pub const PT_PHDR: u32 = 6;
pub const PT_TLS: u32 = 7;
pub const PT_GNU_EH_FRAME: u32 = 0x6474_e550;
pub const PT_GNU_STACK: u32 = 0x6474_e551;
pub const PT_GNU_RELRO: u32 = 0x6474_e552;

// Program header flags (p_flags).
pub const PF_X: u32 = 1 << 0;
pub const PF_W: u32 = 1 << 1;
pub const PF_R: u32 = 1 << 2;

// Linux ELF auxiliary vector types (AT_*).
pub const AT_NULL: u64 = 0;
pub const AT_IGNORE: u64 = 1;
pub const AT_EXECFD: u64 = 2;
pub const AT_PHDR: u64 = 3;
pub const AT_PHENT: u64 = 4;
pub const AT_PHNUM: u64 = 5;
pub const AT_PAGESZ: u64 = 6;
pub const AT_BASE: u64 = 7;
pub const AT_FLAGS: u64 = 8;
pub const AT_ENTRY: u64 = 9;
pub const AT_NOTELF: u64 = 10;
pub const AT_UID: u64 = 11;
pub const AT_EUID: u64 = 12;
pub const AT_GID: u64 = 13;
pub const AT_EGID: u64 = 14;
pub const AT_PLATFORM: u64 = 15;
pub const AT_HWCAP: u64 = 16;
pub const AT_CLKTCK: u64 = 17;
pub const AT_SECURE: u64 = 23;
pub const AT_BASE_PLATFORM: u64 = 24;
pub const AT_RANDOM: u64 = 25;
pub const AT_HWCAP2: u64 = 26;
pub const AT_EXECFN: u64 = 31;
pub const AT_SYSINFO_EHDR: u64 = 33;

/// ELF64 file header (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Elf64Header {
    pub e_ident: [u8; 16],
    pub e_type: u16,
    pub e_machine: u16,
    pub e_version: u32,
    pub e_entry: u64,
    pub e_phoff: u64,
    pub e_shoff: u64,
    pub e_flags: u32,
    pub e_ehsize: u16,
    pub e_phentsize: u16,
    pub e_phnum: u16,
    pub e_shentsize: u16,
    pub e_shnum: u16,
    pub e_shstrndx: u16,
}

const _: () = assert!(core::mem::size_of::<Elf64Header>() == 64);

/// ELF64 program header entry (56 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Elf64Phdr {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_paddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
    pub p_align: u64,
}

const _: () = assert!(core::mem::size_of::<Elf64Phdr>() == 56);

impl Elf64Phdr {
    /// Convert ELF `PF_*` flags into user [`PageFlags`].
    #[inline]
    pub const fn to_user_page_flags(&self) -> PageFlags {
        let mut bits = PageFlags::PRESENT.bits() | PageFlags::USER.bits();
        if (self.p_flags & PF_R) != 0 {
            bits |= PageFlags::READ.bits();
        }
        if (self.p_flags & PF_W) != 0 {
            bits |= PageFlags::WRITE.bits();
        }
        if (self.p_flags & PF_X) != 0 {
            bits |= PageFlags::EXEC.bits();
        }
        PageFlags::from_bits_truncate(bits)
    }
}

/// ELF64 auxiliary vector entry pushed onto the initial user stack.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Elf64Auxv {
    pub key: u64,
    pub val: u64,
}

const _: () = assert!(core::mem::size_of::<Elf64Auxv>() == 16);

#[inline]
fn le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn le_u64(b: &[u8], off: usize) -> u64 {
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

/// Validated zero-copy ELF64 image handle.
#[derive(Copy, Clone, Debug)]
pub struct Elf64File<'a> {
    data: &'a [u8],
    header: Elf64Header,
}

impl<'a> Elf64File<'a> {
    /// Parse and validate a 64-bit little-endian ELF image.
    pub fn parse(data: &'a [u8]) -> SysResult<Self> {
        if data.len() < 64 {
            return Err(Errno::ENOEXEC);
        }
        if data[0..4] != ELFMAG || data[4] != ELFCLASS64 || data[5] != ELFDATA2LSB {
            return Err(Errno::ENOEXEC);
        }
        let mut e_ident = [0u8; 16];
        e_ident.copy_from_slice(&data[0..16]);

        let header = Elf64Header {
            e_ident,
            e_type: le_u16(data, 16),
            e_machine: le_u16(data, 18),
            e_version: le_u32(data, 20),
            e_entry: le_u64(data, 24),
            e_phoff: le_u64(data, 32),
            e_shoff: le_u64(data, 40),
            e_flags: le_u32(data, 48),
            e_ehsize: le_u16(data, 52),
            e_phentsize: le_u16(data, 54),
            e_phnum: le_u16(data, 56),
            e_shentsize: le_u16(data, 58),
            e_shnum: le_u16(data, 60),
            e_shstrndx: le_u16(data, 62),
        };

        if header.e_phnum > 0 {
            if (header.e_phentsize as usize) < 56 {
                return Err(Errno::ENOEXEC);
            }
            let ph_end = (header.e_phoff as usize)
                .checked_add((header.e_phnum as usize) * (header.e_phentsize as usize))
                .ok_or(Errno::ENOEXEC)?;
            if ph_end > data.len() {
                return Err(Errno::ENOEXEC);
            }
        }

        Ok(Self { data, header })
    }

    #[inline]
    pub fn header(&self) -> &Elf64Header {
        &self.header
    }

    #[inline]
    pub fn entry(&self) -> u64 {
        self.header.e_entry
    }

    #[inline]
    pub fn is_pie(&self) -> bool {
        self.header.e_type == ET_DYN
    }

    /// Return the expected ELF `e_machine` constant for the current target architecture.
    #[inline]
    pub const fn native_machine() -> u16 {
        #[cfg(target_arch = "x86_64")]
        {
            EM_X86_64
        }
        #[cfg(target_arch = "aarch64")]
        {
            EM_AARCH64
        }
        #[cfg(target_arch = "riscv64")]
        {
            EM_RISCV
        }
        #[cfg(target_arch = "loongarch64")]
        {
            EM_LOONGARCH
        }
    }

    /// Read program header at index `idx`.
    pub fn phdr(&self, idx: usize) -> Option<Elf64Phdr> {
        if idx >= self.header.e_phnum as usize {
            return None;
        }
        let off = self.header.e_phoff as usize + idx * (self.header.e_phentsize as usize);
        if off + 56 > self.data.len() {
            return None;
        }
        Some(Elf64Phdr {
            p_type: le_u32(self.data, off),
            p_flags: le_u32(self.data, off + 4),
            p_offset: le_u64(self.data, off + 8),
            p_vaddr: le_u64(self.data, off + 16),
            p_paddr: le_u64(self.data, off + 24),
            p_filesz: le_u64(self.data, off + 32),
            p_memsz: le_u64(self.data, off + 40),
            p_align: le_u64(self.data, off + 48),
        })
    }

    /// Iterate over all program headers.
    pub fn phdrs(&self) -> Elf64PhdrIter<'a> {
        Elf64PhdrIter {
            file: *self,
            idx: 0,
        }
    }

    /// Iterate over `PT_LOAD` segments.
    pub fn load_segments(&self) -> impl Iterator<Item = Elf64Phdr> + 'a {
        self.phdrs().filter(|p| p.p_type == PT_LOAD)
    }

    /// Return the `PT_INTERP` dynamic linker path string (without trailing NUL), if present.
    pub fn interp(&self) -> Option<&'a str> {
        let ph = self.phdrs().find(|p| p.p_type == PT_INTERP)?;
        let bytes = self.segment_data(&ph).ok()?;
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        core::str::from_utf8(&bytes[..end]).ok()
    }

    /// Return the `PT_TLS` segment header if present.
    pub fn tls_segment(&self) -> Option<Elf64Phdr> {
        self.phdrs().find(|p| p.p_type == PT_TLS)
    }

    /// Borrow the file bytes covered by `[ph.p_offset .. ph.p_offset + ph.p_filesz]`.
    pub fn segment_data(&self, ph: &Elf64Phdr) -> SysResult<&'a [u8]> {
        if ph.p_filesz > ph.p_memsz && ph.p_type == PT_LOAD {
            return Err(Errno::ENOEXEC);
        }
        let start = ph.p_offset as usize;
        let len = ph.p_filesz as usize;
        let end = start.checked_add(len).ok_or(Errno::ENOEXEC)?;
        self.data.get(start..end).ok_or(Errno::ENOEXEC)
    }
}

pub struct Elf64PhdrIter<'a> {
    file: Elf64File<'a>,
    idx: usize,
}

impl<'a> Iterator for Elf64PhdrIter<'a> {
    type Item = Elf64Phdr;

    fn next(&mut self) -> Option<Self::Item> {
        let ph = self.file.phdr(self.idx)?;
        self.idx += 1;
        Some(ph)
    }
}
