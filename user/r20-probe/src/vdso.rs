//! Pure-Rust ELF64 vDSO parser (`AT_SYSINFO_EHDR`) locating `__vdso_clock_gettime`
//! (or `__kernel_clock_gettime` on AArch64) with zero libc dependencies.

use core::slice;

use crate::sys::Timespec;

pub type VdsoClockGettimeFn = unsafe extern "C" fn(i32, *mut Timespec) -> i32;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const DT_NULL: i64 = 0;
const DT_HASH: i64 = 4;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_GNU_HASH: i64 = 0x6fff_fef5;

#[repr(C)]
struct Elf64Ehdr {
    e_ident: [u8; 16],
    e_type: u16,
    e_machine: u16,
    e_version: u32,
    e_entry: u64,
    e_phoff: u64,
    e_shoff: u64,
    e_flags: u32,
    e_ehsize: u16,
    e_phentsize: u16,
    e_phnum: u16,
    e_shentsize: u16,
    e_shnum: u16,
    e_shstrndx: u16,
}

#[repr(C)]
struct Elf64Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

#[repr(C)]
struct Elf64Dyn {
    d_tag: i64,
    d_val: u64,
}

#[repr(C)]
struct Elf64Sym {
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
}

unsafe fn cstr_eq(ptr: *const u8, target: &[u8]) -> bool {
    for (i, &b) in target.iter().enumerate() {
        if *ptr.add(i) != b {
            return false;
        }
    }
    *ptr.add(target.len()) == 0
}

/// Resolve the vDSO `clock_gettime` function pointer from the ELF64 image mapped at
/// `ehdr_addr` (`AT_SYSINFO_EHDR`).
pub unsafe fn resolve_clock_gettime(ehdr_addr: usize) -> Option<VdsoClockGettimeFn> {
    if ehdr_addr == 0 {
        return None;
    }
    let ehdr = &*(ehdr_addr as *const Elf64Ehdr);
    if ehdr.e_ident[0..4] != *b"\x7fELF" || ehdr.e_ident[4] != 2 {
        return None;
    }

    let phdrs = slice::from_raw_parts(
        (ehdr_addr + ehdr.e_phoff as usize) as *const Elf64Phdr,
        ehdr.e_phnum as usize,
    );

    let mut load_bias: usize = ehdr_addr;
    let mut dyn_ptr: *const Elf64Dyn = core::ptr::null();

    for ph in phdrs {
        if ph.p_type == PT_LOAD && ph.p_offset == 0 {
            load_bias = ehdr_addr.wrapping_sub(ph.p_vaddr as usize);
        } else if ph.p_type == PT_DYNAMIC {
            dyn_ptr = (ehdr_addr + ph.p_offset as usize) as *const Elf64Dyn;
        }
    }
    if dyn_ptr.is_null() {
        return None;
    }

    let mut symtab_va: usize = 0;
    let mut strtab_va: usize = 0;
    let mut hash_va: usize = 0;
    let mut gnu_hash_va: usize = 0;

    let mut d = dyn_ptr;
    for _ in 0..128 {
        let entry = &*d;
        if entry.d_tag == DT_NULL {
            break;
        }
        match entry.d_tag {
            DT_SYMTAB => symtab_va = entry.d_val as usize,
            DT_STRTAB => strtab_va = entry.d_val as usize,
            DT_HASH => hash_va = entry.d_val as usize,
            DT_GNU_HASH => gnu_hash_va = entry.d_val as usize,
            _ => {}
        }
        d = d.add(1);
    }
    if symtab_va == 0 || strtab_va == 0 {
        return None;
    }

    let resolve_va = |v: usize| -> usize {
        if v >= ehdr_addr {
            v
        } else {
            load_bias.wrapping_add(v)
        }
    };

    let symtab = resolve_va(symtab_va) as *const Elf64Sym;
    let strtab = resolve_va(strtab_va) as *const u8;

    let nsyms = if hash_va != 0 {
        let hash = resolve_va(hash_va) as *const u32;
        (*hash.add(1) as usize).min(128)
    } else if gnu_hash_va != 0 {
        // Scan up to 64 dynamic symbols (vDSOs typically export 4-12 symbols).
        let _ = gnu_hash_va;
        32
    } else {
        16
    };

    let targets: &[&[u8]] = &[b"__vdso_clock_gettime", b"__kernel_clock_gettime"];

    for i in 1..nsyms {
        let sym = &*symtab.add(i);
        if sym.st_value == 0 || sym.st_shndx == 0 {
            continue;
        }
        let name_ptr = strtab.add(sym.st_name as usize);
        for &t in targets {
            if cstr_eq(name_ptr, t) {
                let fn_addr = resolve_va(sym.st_value as usize);
                return Some(core::mem::transmute::<usize, VdsoClockGettimeFn>(fn_addr));
            }
        }
    }

    None
}
