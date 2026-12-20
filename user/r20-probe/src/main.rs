//! Standalone zero-libc pure-Rust `no_std` 4-arch test and benchmark probe for R20.
//!
//! Invoked by `/init` as `/bin/r20-probe --smoke` or `/bin/r20-probe --bench`.

#![no_std]
#![no_main]

#[macro_use]
mod sys;
mod arch;
mod bench;
mod smoke;
mod vdso;

use core::panic::PanicInfo;

use crate::arch::arch_name;
use crate::sys::exit_group;

const AT_NULL: u64 = 0;
const AT_PAGESZ: u64 = 6;
const AT_SYSINFO_EHDR: u64 = 33;

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    uprintln!("[FAIL] r20-probe panicked!");
    exit_group(1)
}

unsafe fn cstr_eq(ptr: *const u8, s: &[u8]) -> bool {
    if ptr.is_null() {
        return false;
    }
    for (i, &b) in s.iter().enumerate() {
        if *ptr.add(i) != b {
            return false;
        }
    }
    *ptr.add(s.len()) == 0
}

#[no_mangle]
pub extern "C" fn r20_probe_entry(initial_sp: *const u64) -> ! {
    let mut mode_bench = false;
    let mut vdso_ehdr: usize = 0;
    let mut page_sz: usize = 4096;

    unsafe {
        let argc = *initial_sp as usize;
        let argv = initial_sp.add(1) as *const *const u8;
        for i in 1..argc.min(16) {
            let arg = *argv.add(i);
            if cstr_eq(arg, b"--bench") {
                mode_bench = true;
            } else if cstr_eq(arg, b"--smoke") {
                mode_bench = false;
            }
        }
        // Skip argv[0..argc] + NULL, then envp[...] + NULL to reach auxv.
        let mut p = initial_sp.add(1 + argc + 1);
        for _ in 0..256 {
            if *p == 0 {
                p = p.add(1);
                break;
            }
            p = p.add(1);
        }
        for _ in 0..64 {
            let key = *p;
            let val = *p.add(1);
            p = p.add(2);
            if key == AT_NULL {
                break;
            }
            if key == AT_SYSINFO_EHDR {
                vdso_ehdr = val as usize;
            } else if key == AT_PAGESZ && val > 0 {
                page_sz = val as usize;
            }
        }
    }

    let vdso_fn = unsafe { vdso::resolve_clock_gettime(vdso_ehdr) };

    uprintln!(
        "[r20-probe] arch={} mode={} pagesz={} vdso={}",
        arch_name(),
        if mode_bench { "bench" } else { "smoke" },
        page_sz,
        if vdso_fn.is_some() { "yes" } else { "syscall-fallback" }
    );

    let rc = if mode_bench {
        bench::run_all(vdso_fn)
    } else {
        smoke::run_all(vdso_fn)
    };

    exit_group(rc)
}
