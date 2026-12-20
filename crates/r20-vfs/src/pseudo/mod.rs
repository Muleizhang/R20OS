//! Virtual/pseudo filesystems: `devfs` (`/dev`), `procfs` (`/proc`), and `sysfs` (`/sys`).

pub mod devfs;
pub mod procfs;
pub mod sysfs;

pub use devfs::{DevFs, DevPtsFs};
pub use procfs::ProcFs;
pub use sysfs::SysFs;
