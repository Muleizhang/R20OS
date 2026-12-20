use std::env;
use std::path::PathBuf;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "none" {
        return;
    }

    let arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH not set");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ldscript = manifest_dir.join("ld").join(&arch).join("ldscript.ld");

    if !ldscript.exists() {
        panic!("Missing linker script for arch '{arch}': {}", ldscript.display());
    }

    println!("cargo:rerun-if-changed={}", ldscript.display());
    println!("cargo:rustc-link-arg=-T{}", ldscript.display());
}
