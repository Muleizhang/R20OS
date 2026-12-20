use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ld_path = manifest_dir.join("dyn.ld");
    println!("cargo:rerun-if-changed={}", ld_path.display());
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("none") {
        println!("cargo:rustc-link-arg=-pie");
        println!("cargo:rustc-link-arg=-Bsymbolic");
        println!("cargo:rustc-link-arg=-T{}", ld_path.display());
        println!("cargo:rustc-link-arg=--gc-sections");
        println!("cargo:rustc-link-arg=-zmax-page-size=4096");
        println!("cargo:rustc-link-arg=-zseparate-code");
    }
}
