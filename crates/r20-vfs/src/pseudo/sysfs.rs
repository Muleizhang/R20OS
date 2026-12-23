//! Upstream libdrm / libudev / libinput compatible `sysfs` mounted at `/sys`.
//!
//! Topology (consistent across `/sys/devices`, `/sys/dev/char`, `/sys/class`, `/sys/bus`):
//! - `/sys/kernel/{ostype,osrelease,hostname}`
//! - `/sys/bus/pci/devices/{0000:00:02.0,0000:00:03.0}` -> symlinks into `/sys/devices/pci0000:00/`
//! - `/sys/devices/pci0000:00/0000:00:02.0/` (VirtIO-GPU PCI 0x1af4:0x1050):
//!   * `vendor`, `device`, `subsystem_vendor`, `subsystem_device`, `class`, `modalias`, `uevent`,
//!     256-byte binary `config`, `subsystem` symlink
//!   * `drm/card0/{dev,uevent,subsystem,device,enabled,modes,card0-Virtual-1/{enabled,status,modes,dpms}}`
//!   * `drm/renderD128/{dev,uevent,subsystem,device}`
//! - `/sys/devices/pci0000:00/0000:00:03.0/` (VirtIO-Input PCI 0x1af4:0x1052):
//!   * `vendor`, `device`, `subsystem_vendor`, `subsystem_device`, `class`, `modalias`, `uevent`,
//!     256-byte binary `config`, `subsystem` symlink
//!   * `input/inputN/{name,uevent,subsystem,device,id/{bustype,vendor,product,version},capabilities/{ev,key,rel,abs},eventN/{dev,uevent,subsystem,device,name}}`
//! - `/sys/dev/char/{226:0,226:128,13:64,13:65,...}` -> real `S_IFLNK` symlinks whose `readlink()`
//!   targets are byte-identical to `/sys/class/drm/{card0,renderD128}` and `/sys/class/input/eventN`!
//! - `/sys/class/{drm,input,net,block,tty}`
//! - Coldplug `uevent` write: writing `"add"`/`"change"` to any `uevent` node calls
//!   [`KernelServices::emit_uevent`] to broadcast a live netlink kobject uevent.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::services::KernelServices;
use r20_core::sync::PollEvents;
use r20_core::vfs_iface::{
    Dirent, FileMode, FileOps, InodeId, InodeOps, KStat, KStatFs, OpenFlags, SeekFrom, DT_DIR,
    DT_LNK, DT_REG,
};

use crate::mount::{MountedFsOps, SYSFS_MAGIC};

const SYSFS_DEV_ID: u64 = 6;

const PCI_GPU_DEVPATH: &str = "/devices/pci0000:00/0000:00:02.0";
const PCI_INPUT_DEVPATH: &str = "/devices/pci0000:00/0000:00:03.0";

const DRM_CARD0_SYMLINK: &str = "../../devices/pci0000:00/0000:00:02.0/drm/card0";
const DRM_RENDER128_SYMLINK: &str = "../../devices/pci0000:00/0000:00:02.0/drm/renderD128";
const DRM_CONNECTOR_SYMLINK: &str =
    "../../devices/pci0000:00/0000:00:02.0/drm/card0/card0-Virtual-1";

fn sys_dir_stat(ino: InodeId) -> KStat {
    KStat {
        st_dev: SYSFS_DEV_ID,
        st_ino: ino,
        st_mode: FileMode::dir(0o555).bits(),
        st_nlink: 2,
        st_blksize: 4096,
        ..KStat::default()
    }
}

fn sys_file_stat(ino: InodeId, len: usize, writable: bool) -> KStat {
    let perm = if writable { 0o644 } else { 0o444 };
    KStat {
        st_dev: SYSFS_DEV_ID,
        st_ino: ino,
        st_mode: FileMode::reg(perm).bits(),
        st_nlink: 1,
        st_size: len as i64,
        st_blksize: 4096,
        ..KStat::default()
    }
}

fn sys_symlink_stat(ino: InodeId, target_len: usize) -> KStat {
    KStat {
        st_dev: SYSFS_DEV_ID,
        st_ino: ino,
        st_mode: FileMode::symlink().bits(),
        st_nlink: 1,
        st_size: target_len as i64,
        st_blksize: 4096,
        ..KStat::default()
    }
}

/// Build a valid 256-byte PCI Configuration Space header so libdrm `drmParsePciDeviceInfo` works.
fn build_pci_config(
    vendor: u16,
    device: u16,
    class_code: u8,
    subclass: u8,
    prog_if: u8,
    subsys_vendor: u16,
    subsys_device: u16,
) -> Vec<u8> {
    let mut cfg = vec![0u8; 256];
    cfg[0..2].copy_from_slice(&vendor.to_le_bytes());
    cfg[2..4].copy_from_slice(&device.to_le_bytes());
    cfg[4..6].copy_from_slice(&0x0007u16.to_le_bytes()); // IO | MEM | BusMaster
    cfg[6..8].copy_from_slice(&0x0010u16.to_le_bytes()); // Capabilities List
    cfg[8] = 0x01; // Revision ID
    cfg[9] = prog_if;
    cfg[10] = subclass;
    cfg[11] = class_code;
    cfg[0x0E] = 0x00; // Header Type 0 (endpoint)
    cfg[0x2C..0x2E].copy_from_slice(&subsys_vendor.to_le_bytes());
    cfg[0x2E..0x30].copy_from_slice(&subsys_device.to_le_bytes());
    cfg
}

/// Number of input event devices exposed across `/sys/class/input`, `/sys/dev/char`, and `/sys/devices`.
/// Exposes at least 2 (event0 keyboard + event1 mouse) or all registered `InputDevice` / `input/event*`.
fn input_event_count() -> usize {
    let mut count = KernelServices::input_devices().len();
    for ch in KernelServices::char_devices() {
        if let Some(rest) = ch.name().strip_prefix("input/event") {
            if let Ok(idx) = rest.parse::<usize>() {
                count = count.max(idx + 1);
            }
        }
    }
    count.max(2)
}

fn input_dev_symlink(idx: usize) -> String {
    format!(
        "../../devices/pci0000:00/0000:00:03.0/input/input{}/event{}",
        idx, idx
    )
}

fn input_parent_symlink(idx: usize) -> String {
    format!("../../devices/pci0000:00/0000:00:03.0/input/input{}", idx)
}

fn ensure_sysfs_nl(mut s: String) -> String {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return String::from("0\n");
    }
    if trimmed.len() != s.len() {
        s = trimmed.to_string();
    }
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

fn input_dev_name(idx: usize) -> String {
    if let Some(dev) = KernelServices::input_device(idx) {
        return dev.name().to_string();
    }
    if idx == 0 {
        String::from("r20-virtio-keyboard")
    } else if idx == 1 {
        String::from("r20-virtio-mouse")
    } else {
        format!("r20-input-{}", idx)
    }
}

fn gpu_modes_string() -> String {
    if let Some(gpu) = KernelServices::gpu_device(0) {
        let info = gpu.display_info();
        if info.width > 0 && info.height > 0 {
            return format!("{}x{}\n", info.width, info.height);
        }
    }
    String::from("1024x768\n")
}

/// Mounted `sysfs` filesystem instance.
pub struct SysFs;

impl SysFs {
    pub fn new() -> Arc<Self> {
        Arc::new(Self)
    }

    pub fn root(self: &Arc<Self>) -> Arc<dyn InodeOps> {
        Arc::new(SysNode::Root)
    }
}

impl MountedFsOps for SysFs {
    fn statfs(&self) -> SysResult<KStatFs> {
        Ok(KStatFs {
            f_type: SYSFS_MAGIC,
            f_bsize: 4096,
            f_blocks: 0,
            f_bfree: 0,
            f_bavail: 0,
            f_files: 0,
            f_ffree: 0,
            f_namelen: 255,
            f_frsize: 4096,
            f_flags: 0,
        })
    }
}

#[derive(Clone)]
struct UeventMeta {
    content: String,
    subsystem: &'static str,
    devpath: String,
    devname: String,
    major: u32,
    minor: u32,
}

#[derive(Clone)]
enum SysEntry {
    File(InodeId, Vec<u8>),
    Uevent(InodeId, UeventMeta),
    Symlink(InodeId, String),
    Dir(InodeId, Vec<(String, SysEntry)>),
}

impl SysEntry {
    fn ino(&self) -> InodeId {
        match self {
            SysEntry::File(i, _)
            | SysEntry::Uevent(i, _)
            | SysEntry::Symlink(i, _)
            | SysEntry::Dir(i, _) => *i,
        }
    }
    fn d_type(&self) -> u8 {
        match self {
            SysEntry::File(_, _) | SysEntry::Uevent(_, _) => DT_REG,
            SysEntry::Symlink(_, _) => DT_LNK,
            SysEntry::Dir(_, _) => DT_DIR,
        }
    }
    fn to_node(&self, parent_ino: InodeId) -> SysNode {
        match self {
            SysEntry::File(ino, bytes) => SysNode::StaticFile {
                ino: *ino,
                content: bytes.clone(),
            },
            SysEntry::Uevent(ino, meta) => SysNode::UeventFile {
                ino: *ino,
                meta: meta.clone(),
            },
            SysEntry::Symlink(ino, target) => SysNode::Symlink {
                ino: *ino,
                target: target.clone(),
            },
            SysEntry::Dir(ino, kids) => SysNode::StaticDir {
                ino: *ino,
                parent_ino,
                children: kids.clone(),
            },
        }
    }
}

fn str_file(ino: InodeId, s: impl Into<String>) -> SysEntry {
    SysEntry::File(ino, s.into().into_bytes())
}

#[derive(Clone)]
enum SysNode {
    Root,
    KernelDir,
    BusDir,
    BusPciDir,
    BusPciDevicesDir,
    DevicesDir,
    DevicesPciRootDir,
    DevicesPciGpuDir,
    DevicesPciGpuDrmDir,
    DevicesPciInputDir,
    DevicesPciInputRootDir,
    DevDir,
    DevCharDir,
    ClassDir,
    ClassDrm,
    ClassInput,
    ClassNet,
    ClassBlock,
    ClassTty,
    StaticDir {
        ino: InodeId,
        parent_ino: InodeId,
        children: Vec<(String, SysEntry)>,
    },
    StaticFile {
        ino: InodeId,
        content: Vec<u8>,
    },
    UeventFile {
        ino: InodeId,
        meta: UeventMeta,
    },
    Symlink {
        ino: InodeId,
        target: String,
    },
}

fn drm_card0_dir() -> SysNode {
    let base = 2000u64;
    let modes = gpu_modes_string();
    let conn_kids = vec![
        (String::from("enabled"), str_file(base + 11, "enabled\n")),
        (String::from("status"), str_file(base + 12, "connected\n")),
        (String::from("dpms"), str_file(base + 13, "On\n")),
        (String::from("modes"), str_file(base + 14, modes.clone())),
    ];
    SysNode::StaticDir {
        ino: base,
        parent_ino: 105,
        children: vec![
            (String::from("dev"), str_file(base + 1, "226:0\n")),
            (
                String::from("uevent"),
                SysEntry::Uevent(
                    base + 2,
                    UeventMeta {
                        content: String::from(
                            "MAJOR=226\nMINOR=0\nDEVNAME=dri/card0\nDEVTYPE=drm_minor\n",
                        ),
                        subsystem: "drm",
                        devpath: format!("{}/drm/card0", PCI_GPU_DEVPATH),
                        devname: String::from("dri/card0"),
                        major: 226,
                        minor: 0,
                    },
                ),
            ),
            (
                String::from("subsystem"),
                SysEntry::Symlink(base + 3, String::from("../../../../../class/drm")),
            ),
            (
                String::from("device"),
                SysEntry::Symlink(base + 4, String::from("../..")),
            ),
            (String::from("enabled"), str_file(base + 5, "enabled\n")),
            (String::from("modes"), str_file(base + 6, modes)),
            (
                String::from("card0-Virtual-1"),
                SysEntry::Dir(base + 10, conn_kids),
            ),
        ],
    }
}

fn drm_render128_dir() -> SysNode {
    let base = 2100u64;
    SysNode::StaticDir {
        ino: base,
        parent_ino: 105,
        children: vec![
            (String::from("dev"), str_file(base + 1, "226:128\n")),
            (
                String::from("uevent"),
                SysEntry::Uevent(
                    base + 2,
                    UeventMeta {
                        content: String::from(
                            "MAJOR=226\nMINOR=128\nDEVNAME=dri/renderD128\nDEVTYPE=drm_minor\n",
                        ),
                        subsystem: "drm",
                        devpath: format!("{}/drm/renderD128", PCI_GPU_DEVPATH),
                        devname: String::from("dri/renderD128"),
                        major: 226,
                        minor: 128,
                    },
                ),
            ),
            (
                String::from("subsystem"),
                SysEntry::Symlink(base + 3, String::from("../../../../../class/drm")),
            ),
            (
                String::from("device"),
                SysEntry::Symlink(base + 4, String::from("../..")),
            ),
        ],
    }
}

fn input_device_dir(idx: usize) -> SysNode {
    let base = 3000 + (idx as u64) * 32;
    let name = input_dev_name(idx);
    let minor = 64 + idx as u32;

    let (ev_hex, key_hex, rel_hex, abs_hex, prop_hex, bustype, vendor, product, version) =
        if let Some(caps) = KernelServices::input_device(idx).and_then(|d| d.sysfs_caps()) {
            (
                ensure_sysfs_nl(caps.ev),
                ensure_sysfs_nl(caps.key),
                ensure_sysfs_nl(caps.rel),
                ensure_sysfs_nl(caps.abs),
                ensure_sysfs_nl(caps.prop),
                caps.bustype,
                caps.vendor,
                caps.product,
                caps.version,
            )
        } else {
            let lower = name.to_ascii_lowercase();
            let is_tablet = lower.contains("tablet") || lower.contains("touch");
            let is_mouse = !is_tablet
                && (lower.contains("mouse") || lower.contains("pointer") || idx == 1);
            let (ev, key, rel, abs, prop) = if is_tablet {
                // EV_SYN | EV_KEY | EV_ABS = 0x0b, BTN_LEFT/RIGHT/MIDDLE, ABS_X/Y
                ("b\n", "70000 0 0 0 0\n", "0\n", "3\n", "2\n")
            } else if is_mouse {
                // EV_SYN | EV_KEY | EV_REL | EV_ABS = 0x0f, BTN_LEFT/RIGHT/MIDDLE, REL_X/Y/WHEEL
                ("f\n", "70000 0 0 0 0\n", "103\n", "3\n", "0\n")
            } else {
                // EV_SYN | EV_KEY | EV_MSC | EV_LED | EV_REP = 0x120013, full keyboard keys
                (
                    "120013\n",
                    "1000002000007 ff9f207ac14057ff febeffdfffefffff fffffffffffffffe\n",
                    "0\n",
                    "0\n",
                    "0\n",
                )
            };
            (
                String::from(ev),
                String::from(key),
                String::from(rel),
                String::from(abs),
                String::from(prop),
                0x0006u16,
                0x1af4u16,
                0x1052u16,
                0x0001u16,
            )
        };

    let id_kids = vec![
        (
            String::from("bustype"),
            str_file(base + 11, format!("{:04x}\n", bustype)),
        ),
        (
            String::from("vendor"),
            str_file(base + 12, format!("{:04x}\n", vendor)),
        ),
        (
            String::from("product"),
            str_file(base + 13, format!("{:04x}\n", product)),
        ),
        (
            String::from("version"),
            str_file(base + 14, format!("{:04x}\n", version)),
        ),
    ];

    let cap_kids = vec![
        (String::from("ev"), str_file(base + 16, ev_hex.clone())),
        (String::from("key"), str_file(base + 17, key_hex.clone())),
        (String::from("rel"), str_file(base + 18, rel_hex.clone())),
        (String::from("abs"), str_file(base + 19, abs_hex.clone())),
        (String::from("prop"), str_file(base + 26, prop_hex.clone())),
    ];

    let event_kids = vec![
        (
            String::from("dev"),
            str_file(base + 21, format!("13:{}\n", minor)),
        ),
        (
            String::from("uevent"),
            SysEntry::Uevent(
                base + 22,
                UeventMeta {
                    content: format!("MAJOR=13\nMINOR={}\nDEVNAME=input/event{}\n", minor, idx),
                    subsystem: "input",
                    devpath: format!("{}/input/input{}/event{}", PCI_INPUT_DEVPATH, idx, idx),
                    devname: format!("input/event{}", idx),
                    major: 13,
                    minor,
                },
            ),
        ),
        (
            String::from("subsystem"),
            SysEntry::Symlink(base + 23, String::from("../../../../../../class/input")),
        ),
        (
            String::from("device"),
            SysEntry::Symlink(base + 24, String::from("..")),
        ),
        (
            String::from("name"),
            str_file(base + 25, format!("{}\n", name)),
        ),
    ];

    let uevent_content = format!(
        "PRODUCT={:x}/{:x}/{:x}/{:x}\nNAME=\"{}\"\nPROP={}\nEV={}\nKEY={}\nREL={}\nABS={}\n",
        bustype,
        vendor,
        product,
        version,
        name,
        prop_hex.trim(),
        ev_hex.trim(),
        key_hex.trim(),
        rel_hex.trim(),
        abs_hex.trim()
    );

    SysNode::StaticDir {
        ino: base,
        parent_ino: 107,
        children: vec![
            (
                String::from("name"),
                str_file(base + 1, format!("{}\n", name)),
            ),
            (
                String::from("uevent"),
                SysEntry::Uevent(
                    base + 2,
                    UeventMeta {
                        content: uevent_content,
                        subsystem: "input",
                        devpath: format!("{}/input/input{}", PCI_INPUT_DEVPATH, idx),
                        devname: String::new(),
                        major: 0,
                        minor: 0,
                    },
                ),
            ),
            (
                String::from("subsystem"),
                SysEntry::Symlink(base + 3, String::from("../../../../../class/input")),
            ),
            (
                String::from("device"),
                SysEntry::Symlink(base + 4, String::from("../..")),
            ),
            (String::from("properties"), str_file(base + 5, prop_hex)),
            (String::from("id"), SysEntry::Dir(base + 10, id_kids)),
            (
                String::from("capabilities"),
                SysEntry::Dir(base + 15, cap_kids),
            ),
            (
                format!("event{}", idx),
                SysEntry::Dir(base + 20, event_kids),
            ),
        ],
    }
}

fn net_dev_dir(idx: usize, name: &str, mac: [u8; 6], mtu: usize, up: bool) -> SysNode {
    let base = 4000 + (idx as u64) * 16;
    let addr = format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}\n",
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
    );
    SysNode::StaticDir {
        ino: base,
        parent_ino: 12,
        children: vec![
            (String::from("address"), str_file(base + 1, addr)),
            (String::from("mtu"), str_file(base + 2, format!("{}\n", mtu))),
            (
                String::from("operstate"),
                str_file(base + 3, if up { "up\n" } else { "down\n" }),
            ),
            (
                String::from("ifindex"),
                str_file(base + 4, format!("{}\n", idx + 1)),
            ),
            (
                String::from("uevent"),
                SysEntry::Uevent(
                    base + 5,
                    UeventMeta {
                        content: format!("INTERFACE={}\nIFINDEX={}\n", name, idx + 1),
                        subsystem: "net",
                        devpath: format!("/devices/virtual/net/{}", name),
                        devname: String::new(),
                        major: 0,
                        minor: 0,
                    },
                ),
            ),
        ],
    }
}

fn block_dev_dir(idx: usize, name: &str, num_blocks: u64, bs: usize) -> SysNode {
    let base = 5000 + (idx as u64) * 16;
    let sectors_512 = num_blocks.saturating_mul((bs / 512).max(1) as u64);
    let queue_kids = vec![(
        String::from("logical_block_size"),
        str_file(base + 5, format!("{}\n", bs)),
    )];
    SysNode::StaticDir {
        ino: base,
        parent_ino: 13,
        children: vec![
            (
                String::from("size"),
                str_file(base + 1, format!("{}\n", sectors_512)),
            ),
            (
                String::from("dev"),
                str_file(base + 2, format!("254:{}\n", idx)),
            ),
            (
                String::from("uevent"),
                SysEntry::Uevent(
                    base + 3,
                    UeventMeta {
                        content: format!("MAJOR=254\nMINOR={}\nDEVNAME={}\n", idx, name),
                        subsystem: "block",
                        devpath: format!("/devices/virtual/block/{}", name),
                        devname: name.to_string(),
                        major: 254,
                        minor: idx as u32,
                    },
                ),
            ),
            (String::from("queue"), SysEntry::Dir(base + 4, queue_kids)),
        ],
    }
}

fn tty_dev_dir(ino: InodeId, name: &str, maj: u32, min: u32) -> SysNode {
    SysNode::StaticDir {
        ino,
        parent_ino: 14,
        children: vec![
            (
                String::from("dev"),
                str_file(ino + 1, format!("{}:{}\n", maj, min)),
            ),
            (
                String::from("uevent"),
                SysEntry::Uevent(
                    ino + 2,
                    UeventMeta {
                        content: format!("MAJOR={}\nMINOR={}\nDEVNAME={}\n", maj, min, name),
                        subsystem: "tty",
                        devpath: format!("/devices/virtual/tty/{}", name),
                        devname: name.to_string(),
                        major: maj,
                        minor: min,
                    },
                ),
            ),
        ],
    }
}

impl InodeOps for SysNode {
    fn ino(&self) -> InodeId {
        match self {
            SysNode::Root => 1,
            SysNode::KernelDir => 2,
            SysNode::ClassDir => 3,
            SysNode::DevicesDir => 4,
            SysNode::DevDir => 5,
            SysNode::DevCharDir => 6,
            SysNode::BusDir => 7,
            SysNode::BusPciDir => 8,
            SysNode::BusPciDevicesDir => 9,
            SysNode::ClassDrm => 10,
            SysNode::ClassInput => 11,
            SysNode::ClassNet => 12,
            SysNode::ClassBlock => 13,
            SysNode::ClassTty => 14,
            SysNode::DevicesPciRootDir => 100,
            SysNode::DevicesPciGpuDir => 101,
            SysNode::DevicesPciGpuDrmDir => 105,
            SysNode::DevicesPciInputDir => 106,
            SysNode::DevicesPciInputRootDir => 107,
            SysNode::StaticDir { ino, .. }
            | SysNode::StaticFile { ino, .. }
            | SysNode::UeventFile { ino, .. }
            | SysNode::Symlink { ino, .. } => *ino,
        }
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        if name == "." {
            return Ok(Arc::new(self.clone()));
        }
        match self {
            SysNode::Root => match name {
                ".." => Ok(Arc::new(SysNode::Root)),
                "kernel" => Ok(Arc::new(SysNode::KernelDir)),
                "class" => Ok(Arc::new(SysNode::ClassDir)),
                "devices" => Ok(Arc::new(SysNode::DevicesDir)),
                "dev" => Ok(Arc::new(SysNode::DevDir)),
                "bus" => Ok(Arc::new(SysNode::BusDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::KernelDir => match name {
                ".." => Ok(Arc::new(SysNode::Root)),
                "ostype" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 20,
                    content: b"Linux\n".to_vec(),
                })),
                "osrelease" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 21,
                    content: b"6.6.0-r20\n".to_vec(),
                })),
                "hostname" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 22,
                    content: b"r20\n".to_vec(),
                })),
                _ => Err(Errno::ENOENT),
            },
            SysNode::BusDir => match name {
                ".." => Ok(Arc::new(SysNode::Root)),
                "pci" => Ok(Arc::new(SysNode::BusPciDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::BusPciDir => match name {
                ".." => Ok(Arc::new(SysNode::BusDir)),
                "devices" => Ok(Arc::new(SysNode::BusPciDevicesDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::BusPciDevicesDir => match name {
                ".." => Ok(Arc::new(SysNode::BusPciDir)),
                "0000:00:02.0" => Ok(Arc::new(SysNode::Symlink {
                    ino: 90,
                    target: String::from("../../../devices/pci0000:00/0000:00:02.0"),
                })),
                "0000:00:03.0" => Ok(Arc::new(SysNode::Symlink {
                    ino: 91,
                    target: String::from("../../../devices/pci0000:00/0000:00:03.0"),
                })),
                _ => Err(Errno::ENOENT),
            },
            SysNode::DevicesDir => match name {
                ".." => Ok(Arc::new(SysNode::Root)),
                "pci0000:00" => Ok(Arc::new(SysNode::DevicesPciRootDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::DevicesPciRootDir => match name {
                ".." => Ok(Arc::new(SysNode::DevicesDir)),
                "0000:00:02.0" => Ok(Arc::new(SysNode::DevicesPciGpuDir)),
                "0000:00:03.0" => Ok(Arc::new(SysNode::DevicesPciInputDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::DevicesPciGpuDir => match name {
                ".." => Ok(Arc::new(SysNode::DevicesPciRootDir)),
                "vendor" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 120,
                    content: b"0x1af4\n".to_vec(),
                })),
                "device" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 121,
                    content: b"0x1050\n".to_vec(),
                })),
                "subsystem_vendor" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 122,
                    content: b"0x1af4\n".to_vec(),
                })),
                "subsystem_device" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 123,
                    content: b"0x1100\n".to_vec(),
                })),
                "class" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 124,
                    content: b"0x038000\n".to_vec(),
                })),
                "modalias" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 125,
                    content: b"pci:v00001AF4d00001050sv00001AF4sd00001100bc03sc80i00\n".to_vec(),
                })),
                "config" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 126,
                    content: build_pci_config(0x1AF4, 0x1050, 0x03, 0x80, 0x00, 0x1AF4, 0x1100),
                })),
                "uevent" => Ok(Arc::new(SysNode::UeventFile {
                    ino: 127,
                    meta: UeventMeta {
                        content: String::from(
                            "DRIVER=virtio-pci\nPCI_CLASS=38000\nPCI_ID=1AF4:1050\nPCI_SUBSYS_ID=1AF4:1100\nPCI_SLOT_NAME=0000:00:02.0\nMODALIAS=pci:v00001AF4d00001050sv00001AF4sd00001100bc03sc80i00\n",
                        ),
                        subsystem: "pci",
                        devpath: String::from(PCI_GPU_DEVPATH),
                        devname: String::new(),
                        major: 0,
                        minor: 0,
                    },
                })),
                "subsystem" => Ok(Arc::new(SysNode::Symlink {
                    ino: 128,
                    target: String::from("../../../bus/pci"),
                })),
                "boot_vga" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 129,
                    content: b"1\n".to_vec(),
                })),
                "drm" => Ok(Arc::new(SysNode::DevicesPciGpuDrmDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::DevicesPciGpuDrmDir => match name {
                ".." => Ok(Arc::new(SysNode::DevicesPciGpuDir)),
                "card0" => Ok(Arc::new(drm_card0_dir())),
                "renderD128" => Ok(Arc::new(drm_render128_dir())),
                _ => Err(Errno::ENOENT),
            },
            SysNode::DevicesPciInputDir => match name {
                ".." => Ok(Arc::new(SysNode::DevicesPciRootDir)),
                "vendor" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 130,
                    content: b"0x1af4\n".to_vec(),
                })),
                "device" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 131,
                    content: b"0x1052\n".to_vec(),
                })),
                "subsystem_vendor" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 132,
                    content: b"0x1af4\n".to_vec(),
                })),
                "subsystem_device" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 133,
                    content: b"0x1100\n".to_vec(),
                })),
                "class" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 134,
                    content: b"0x098000\n".to_vec(),
                })),
                "modalias" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 135,
                    content: b"pci:v00001AF4d00001052sv00001AF4sd00001100bc09sc80i00\n".to_vec(),
                })),
                "config" => Ok(Arc::new(SysNode::StaticFile {
                    ino: 136,
                    content: build_pci_config(0x1AF4, 0x1052, 0x09, 0x80, 0x00, 0x1AF4, 0x1100),
                })),
                "uevent" => Ok(Arc::new(SysNode::UeventFile {
                    ino: 137,
                    meta: UeventMeta {
                        content: String::from(
                            "DRIVER=virtio-pci\nPCI_CLASS=98000\nPCI_ID=1AF4:1052\nPCI_SUBSYS_ID=1AF4:1100\nPCI_SLOT_NAME=0000:00:03.0\nMODALIAS=pci:v00001AF4d00001052sv00001AF4sd00001100bc09sc80i00\n",
                        ),
                        subsystem: "pci",
                        devpath: String::from(PCI_INPUT_DEVPATH),
                        devname: String::new(),
                        major: 0,
                        minor: 0,
                    },
                })),
                "subsystem" => Ok(Arc::new(SysNode::Symlink {
                    ino: 138,
                    target: String::from("../../../bus/pci"),
                })),
                "input" => Ok(Arc::new(SysNode::DevicesPciInputRootDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::DevicesPciInputRootDir => {
                if name == ".." {
                    return Ok(Arc::new(SysNode::DevicesPciInputDir));
                }
                if let Some(s) = name.strip_prefix("input") {
                    if let Ok(idx) = s.parse::<usize>() {
                        if idx < input_event_count() {
                            return Ok(Arc::new(input_device_dir(idx)));
                        }
                    }
                }
                Err(Errno::ENOENT)
            }
            SysNode::DevDir => match name {
                ".." => Ok(Arc::new(SysNode::Root)),
                "char" => Ok(Arc::new(SysNode::DevCharDir)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::DevCharDir => {
                if name == ".." {
                    return Ok(Arc::new(SysNode::DevDir));
                }
                if name == "226:0" {
                    return Ok(Arc::new(SysNode::Symlink {
                        ino: 700,
                        target: String::from(DRM_CARD0_SYMLINK),
                    }));
                }
                if name == "226:128" {
                    return Ok(Arc::new(SysNode::Symlink {
                        ino: 701,
                        target: String::from(DRM_RENDER128_SYMLINK),
                    }));
                }
                if let Some(min_str) = name.strip_prefix("13:") {
                    if let Ok(minor) = min_str.parse::<usize>() {
                        if minor >= 64 {
                            let idx = minor - 64;
                            if idx < input_event_count() {
                                return Ok(Arc::new(SysNode::Symlink {
                                    ino: 710 + idx as u64,
                                    target: input_dev_symlink(idx),
                                }));
                            }
                        }
                    }
                }
                Err(Errno::ENOENT)
            }
            SysNode::ClassDir => match name {
                ".." => Ok(Arc::new(SysNode::Root)),
                "drm" => Ok(Arc::new(SysNode::ClassDrm)),
                "input" => Ok(Arc::new(SysNode::ClassInput)),
                "net" => Ok(Arc::new(SysNode::ClassNet)),
                "block" => Ok(Arc::new(SysNode::ClassBlock)),
                "tty" => Ok(Arc::new(SysNode::ClassTty)),
                _ => Err(Errno::ENOENT),
            },
            SysNode::ClassDrm => match name {
                ".." => Ok(Arc::new(SysNode::ClassDir)),
                "card0" => Ok(Arc::new(SysNode::Symlink {
                    ino: 800,
                    target: String::from(DRM_CARD0_SYMLINK),
                })),
                "renderD128" => Ok(Arc::new(SysNode::Symlink {
                    ino: 801,
                    target: String::from(DRM_RENDER128_SYMLINK),
                })),
                "card0-Virtual-1" => Ok(Arc::new(SysNode::Symlink {
                    ino: 802,
                    target: String::from(DRM_CONNECTOR_SYMLINK),
                })),
                _ => Err(Errno::ENOENT),
            },
            SysNode::ClassInput => {
                if name == ".." {
                    return Ok(Arc::new(SysNode::ClassDir));
                }
                if let Some(s) = name.strip_prefix("event") {
                    if let Ok(idx) = s.parse::<usize>() {
                        if idx < input_event_count() {
                            return Ok(Arc::new(SysNode::Symlink {
                                ino: 810 + idx as u64,
                                target: input_dev_symlink(idx),
                            }));
                        }
                    }
                }
                if let Some(s) = name.strip_prefix("input") {
                    if let Ok(idx) = s.parse::<usize>() {
                        if idx < input_event_count() {
                            return Ok(Arc::new(SysNode::Symlink {
                                ino: 850 + idx as u64,
                                target: input_parent_symlink(idx),
                            }));
                        }
                    }
                }
                Err(Errno::ENOENT)
            }
            SysNode::ClassNet => {
                if name == ".." {
                    return Ok(Arc::new(SysNode::ClassDir));
                }
                if name == "lo" {
                    return Ok(Arc::new(net_dev_dir(0, "lo", [0; 6], 65536, true)));
                }
                for (i, dev) in KernelServices::net_devices().iter().enumerate() {
                    if dev.name() == name {
                        return Ok(Arc::new(net_dev_dir(
                            i + 1,
                            dev.name(),
                            dev.mac(),
                            dev.mtu(),
                            dev.link_up(),
                        )));
                    }
                }
                Err(Errno::ENOENT)
            }
            SysNode::ClassBlock => {
                if name == ".." {
                    return Ok(Arc::new(SysNode::ClassDir));
                }
                for (i, dev) in KernelServices::block_devices().iter().enumerate() {
                    if dev.name() == name {
                        return Ok(Arc::new(block_dev_dir(
                            i,
                            dev.name(),
                            dev.num_blocks(),
                            dev.block_size(),
                        )));
                    }
                }
                Err(Errno::ENOENT)
            }
            SysNode::ClassTty => match name {
                ".." => Ok(Arc::new(SysNode::ClassDir)),
                "console" => Ok(Arc::new(tty_dev_dir(6000, "console", 5, 1))),
                "tty" => Ok(Arc::new(tty_dev_dir(6010, "tty", 5, 0))),
                "ptmx" => Ok(Arc::new(tty_dev_dir(6020, "ptmx", 5, 2))),
                "tty0" | "tty1" | "tty2" | "tty3" | "tty4" | "tty5" | "tty6" | "tty7" => {
                    let n = (name.as_bytes()[3] - b'0') as u32;
                    Ok(Arc::new(tty_dev_dir(6030 + (n as u64) * 4, name, 4, n)))
                }
                _ => Err(Errno::ENOENT),
            },
            SysNode::StaticDir {
                ino,
                children,
                ..
            } => {
                if name == ".." {
                    return Ok(Arc::new(SysNode::ClassDir));
                }
                for (k, entry) in children {
                    if k == name {
                        return Ok(Arc::new(entry.to_node(*ino)));
                    }
                }
                Err(Errno::ENOENT)
            }
            SysNode::StaticFile { .. }
            | SysNode::UeventFile { .. }
            | SysNode::Symlink { .. } => Err(Errno::ENOTDIR),
        }
    }

    fn readlink(&self) -> SysResult<String> {
        match self {
            SysNode::Symlink { target, .. } => Ok(target.clone()),
            _ => Err(Errno::EINVAL),
        }
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        match self {
            SysNode::Symlink { .. } => Err(Errno::ELOOP),
            SysNode::UeventFile { ino, meta } => Ok(Arc::new(SysUeventFile {
                ino: *ino,
                meta: meta.clone(),
                offset: AtomicU64::new(0),
                flags,
            })),
            SysNode::StaticFile { ino, content } => {
                if flags.is_writable() {
                    return Err(Errno::EACCES);
                }
                Ok(Arc::new(SysMemFile {
                    ino: *ino,
                    data: content.clone(),
                    offset: AtomicU64::new(0),
                    flags,
                }))
            }
            _ => {
                if flags.is_writable() {
                    return Err(Errno::EISDIR);
                }
                Ok(Arc::new(SysDirFile {
                    inode: Arc::new(self.clone()),
                    flags,
                }))
            }
        }
    }

    fn stat(&self) -> SysResult<KStat> {
        match self {
            SysNode::StaticFile { ino, content } => Ok(sys_file_stat(*ino, content.len(), false)),
            SysNode::UeventFile { ino, meta } => Ok(sys_file_stat(*ino, meta.content.len(), true)),
            SysNode::Symlink { ino, target } => Ok(sys_symlink_stat(*ino, target.len())),
            _ => Ok(sys_dir_stat(self.ino())),
        }
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        match self {
            SysNode::Root => Ok(vec![
                Dirent { ino: 1, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 2, file_type: DT_DIR, name: String::from("kernel") },
                Dirent { ino: 3, file_type: DT_DIR, name: String::from("class") },
                Dirent { ino: 4, file_type: DT_DIR, name: String::from("devices") },
                Dirent { ino: 5, file_type: DT_DIR, name: String::from("dev") },
                Dirent { ino: 7, file_type: DT_DIR, name: String::from("bus") },
            ]),
            SysNode::KernelDir => Ok(vec![
                Dirent { ino: 2, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 20, file_type: DT_REG, name: String::from("ostype") },
                Dirent { ino: 21, file_type: DT_REG, name: String::from("osrelease") },
                Dirent { ino: 22, file_type: DT_REG, name: String::from("hostname") },
            ]),
            SysNode::BusDir => Ok(vec![
                Dirent { ino: 7, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 8, file_type: DT_DIR, name: String::from("pci") },
            ]),
            SysNode::BusPciDir => Ok(vec![
                Dirent { ino: 8, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 7, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 9, file_type: DT_DIR, name: String::from("devices") },
            ]),
            SysNode::BusPciDevicesDir => Ok(vec![
                Dirent { ino: 9, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 8, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 90, file_type: DT_LNK, name: String::from("0000:00:02.0") },
                Dirent { ino: 91, file_type: DT_LNK, name: String::from("0000:00:03.0") },
            ]),
            SysNode::DevicesDir => Ok(vec![
                Dirent { ino: 4, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 100, file_type: DT_DIR, name: String::from("pci0000:00") },
            ]),
            SysNode::DevicesPciRootDir => Ok(vec![
                Dirent { ino: 100, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 4, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 101, file_type: DT_DIR, name: String::from("0000:00:02.0") },
                Dirent { ino: 106, file_type: DT_DIR, name: String::from("0000:00:03.0") },
            ]),
            SysNode::DevicesPciGpuDir => Ok(vec![
                Dirent { ino: 101, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 100, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 120, file_type: DT_REG, name: String::from("vendor") },
                Dirent { ino: 121, file_type: DT_REG, name: String::from("device") },
                Dirent { ino: 122, file_type: DT_REG, name: String::from("subsystem_vendor") },
                Dirent { ino: 123, file_type: DT_REG, name: String::from("subsystem_device") },
                Dirent { ino: 124, file_type: DT_REG, name: String::from("class") },
                Dirent { ino: 125, file_type: DT_REG, name: String::from("modalias") },
                Dirent { ino: 126, file_type: DT_REG, name: String::from("config") },
                Dirent { ino: 127, file_type: DT_REG, name: String::from("uevent") },
                Dirent { ino: 128, file_type: DT_LNK, name: String::from("subsystem") },
                Dirent { ino: 129, file_type: DT_REG, name: String::from("boot_vga") },
                Dirent { ino: 105, file_type: DT_DIR, name: String::from("drm") },
            ]),
            SysNode::DevicesPciGpuDrmDir => Ok(vec![
                Dirent { ino: 105, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 101, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 2000, file_type: DT_DIR, name: String::from("card0") },
                Dirent { ino: 2100, file_type: DT_DIR, name: String::from("renderD128") },
            ]),
            SysNode::DevicesPciInputDir => Ok(vec![
                Dirent { ino: 106, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 100, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 130, file_type: DT_REG, name: String::from("vendor") },
                Dirent { ino: 131, file_type: DT_REG, name: String::from("device") },
                Dirent { ino: 132, file_type: DT_REG, name: String::from("subsystem_vendor") },
                Dirent { ino: 133, file_type: DT_REG, name: String::from("subsystem_device") },
                Dirent { ino: 134, file_type: DT_REG, name: String::from("class") },
                Dirent { ino: 135, file_type: DT_REG, name: String::from("modalias") },
                Dirent { ino: 136, file_type: DT_REG, name: String::from("config") },
                Dirent { ino: 137, file_type: DT_REG, name: String::from("uevent") },
                Dirent { ino: 138, file_type: DT_LNK, name: String::from("subsystem") },
                Dirent { ino: 107, file_type: DT_DIR, name: String::from("input") },
            ]),
            SysNode::DevicesPciInputRootDir => {
                let mut out = vec![
                    Dirent { ino: 107, file_type: DT_DIR, name: String::from(".") },
                    Dirent { ino: 106, file_type: DT_DIR, name: String::from("..") },
                ];
                for idx in 0..input_event_count() {
                    out.push(Dirent {
                        ino: 3000 + (idx as u64) * 32,
                        file_type: DT_DIR,
                        name: format!("input{}", idx),
                    });
                }
                Ok(out)
            }
            SysNode::DevDir => Ok(vec![
                Dirent { ino: 5, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 6, file_type: DT_DIR, name: String::from("char") },
            ]),
            SysNode::DevCharDir => {
                let mut out = vec![
                    Dirent { ino: 6, file_type: DT_DIR, name: String::from(".") },
                    Dirent { ino: 5, file_type: DT_DIR, name: String::from("..") },
                    Dirent { ino: 700, file_type: DT_LNK, name: String::from("226:0") },
                    Dirent { ino: 701, file_type: DT_LNK, name: String::from("226:128") },
                ];
                for idx in 0..input_event_count() {
                    out.push(Dirent {
                        ino: 710 + idx as u64,
                        file_type: DT_LNK,
                        name: format!("13:{}", 64 + idx),
                    });
                }
                Ok(out)
            }
            SysNode::ClassDir => Ok(vec![
                Dirent { ino: 3, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 10, file_type: DT_DIR, name: String::from("drm") },
                Dirent { ino: 11, file_type: DT_DIR, name: String::from("input") },
                Dirent { ino: 12, file_type: DT_DIR, name: String::from("net") },
                Dirent { ino: 13, file_type: DT_DIR, name: String::from("block") },
                Dirent { ino: 14, file_type: DT_DIR, name: String::from("tty") },
            ]),
            SysNode::ClassDrm => Ok(vec![
                Dirent { ino: 10, file_type: DT_DIR, name: String::from(".") },
                Dirent { ino: 3, file_type: DT_DIR, name: String::from("..") },
                Dirent { ino: 800, file_type: DT_LNK, name: String::from("card0") },
                Dirent { ino: 801, file_type: DT_LNK, name: String::from("renderD128") },
                Dirent { ino: 802, file_type: DT_LNK, name: String::from("card0-Virtual-1") },
            ]),
            SysNode::ClassInput => {
                let mut out = vec![
                    Dirent { ino: 11, file_type: DT_DIR, name: String::from(".") },
                    Dirent { ino: 3, file_type: DT_DIR, name: String::from("..") },
                ];
                for idx in 0..input_event_count() {
                    out.push(Dirent {
                        ino: 810 + idx as u64,
                        file_type: DT_LNK,
                        name: format!("event{}", idx),
                    });
                    out.push(Dirent {
                        ino: 850 + idx as u64,
                        file_type: DT_LNK,
                        name: format!("input{}", idx),
                    });
                }
                Ok(out)
            }
            SysNode::ClassNet => {
                let mut out = vec![
                    Dirent { ino: 12, file_type: DT_DIR, name: String::from(".") },
                    Dirent { ino: 3, file_type: DT_DIR, name: String::from("..") },
                    Dirent { ino: 4000, file_type: DT_DIR, name: String::from("lo") },
                ];
                for (i, dev) in KernelServices::net_devices().iter().enumerate() {
                    if dev.name() != "lo" {
                        out.push(Dirent {
                            ino: 4000 + ((i + 1) as u64) * 16,
                            file_type: DT_DIR,
                            name: dev.name().to_string(),
                        });
                    }
                }
                Ok(out)
            }
            SysNode::ClassBlock => {
                let mut out = vec![
                    Dirent { ino: 13, file_type: DT_DIR, name: String::from(".") },
                    Dirent { ino: 3, file_type: DT_DIR, name: String::from("..") },
                ];
                for (i, dev) in KernelServices::block_devices().iter().enumerate() {
                    out.push(Dirent {
                        ino: 5000 + (i as u64) * 16,
                        file_type: DT_DIR,
                        name: dev.name().to_string(),
                    });
                }
                Ok(out)
            }
            SysNode::ClassTty => {
                let mut out = vec![
                    Dirent { ino: 14, file_type: DT_DIR, name: String::from(".") },
                    Dirent { ino: 3, file_type: DT_DIR, name: String::from("..") },
                    Dirent { ino: 6000, file_type: DT_DIR, name: String::from("console") },
                    Dirent { ino: 6010, file_type: DT_DIR, name: String::from("tty") },
                    Dirent { ino: 6020, file_type: DT_DIR, name: String::from("ptmx") },
                ];
                for n in 0..8u64 {
                    out.push(Dirent {
                        ino: 6030 + n * 4,
                        file_type: DT_DIR,
                        name: format!("tty{}", n),
                    });
                }
                Ok(out)
            }
            SysNode::StaticDir {
                ino,
                parent_ino,
                children,
            } => {
                let mut out = vec![
                    Dirent { ino: *ino, file_type: DT_DIR, name: String::from(".") },
                    Dirent { ino: *parent_ino, file_type: DT_DIR, name: String::from("..") },
                ];
                for (k, entry) in children {
                    out.push(Dirent {
                        ino: entry.ino(),
                        file_type: entry.d_type(),
                        name: k.clone(),
                    });
                }
                Ok(out)
            }
            SysNode::StaticFile { .. }
            | SysNode::UeventFile { .. }
            | SysNode::Symlink { .. } => Err(Errno::ENOTDIR),
        }
    }
}

struct SysMemFile {
    ino: InodeId,
    data: Vec<u8>,
    offset: AtomicU64,
    flags: OpenFlags,
}

impl FileOps for SysMemFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let off = self.offset.load(Ordering::Acquire) as usize;
        if off >= self.data.len() {
            return Ok(0);
        }
        let n = (self.data.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&self.data[off..off + n]);
        self.offset.store((off + n) as u64, Ordering::Release);
        Ok(n)
    }
    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EACCES)
    }
    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        let off = offset as usize;
        if off >= self.data.len() {
            return Ok(0);
        }
        let n = (self.data.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&self.data[off..off + n]);
        Ok(n)
    }
    fn poll(&self, events: PollEvents) -> PollEvents {
        events & PollEvents::POLLIN
    }
    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let len = self.data.len() as i64;
        let next = match pos {
            SeekFrom::Start(v) => v as i64,
            SeekFrom::Current(d) => cur.checked_add(d).ok_or(Errno::EOVERFLOW)?,
            SeekFrom::End(d) => len.checked_add(d).ok_or(Errno::EOVERFLOW)?,
        };
        if next < 0 {
            return Err(Errno::EINVAL);
        }
        self.offset.store(next as u64, Ordering::Release);
        Ok(next as u64)
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(sys_file_stat(self.ino, self.data.len(), false))
    }
    fn flags(&self) -> OpenFlags {
        self.flags
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Read-write sysfs `uevent` attribute file supporting udev coldplug triggers (`echo add > uevent`).
struct SysUeventFile {
    ino: InodeId,
    meta: UeventMeta,
    offset: AtomicU64,
    flags: OpenFlags,
}

impl FileOps for SysUeventFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        let data = self.meta.content.as_bytes();
        let off = self.offset.load(Ordering::Acquire) as usize;
        if off >= data.len() {
            return Ok(0);
        }
        let n = (data.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&data[off..off + n]);
        self.offset.store((off + n) as u64, Ordering::Release);
        Ok(n)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let raw = core::str::from_utf8(buf).unwrap_or("add");
        let action = raw.trim();
        let action = match action {
            "add" | "remove" | "change" | "move" | "online" | "offline" | "bind" | "unbind" => {
                action
            }
            "" => "add",
            _ => "add",
        };
        KernelServices::emit_uevent(
            action,
            self.meta.subsystem,
            &self.meta.devpath,
            &self.meta.devname,
            self.meta.major,
            self.meta.minor,
        );
        Ok(buf.len())
    }

    fn pread(&self, offset: u64, buf: &mut [u8]) -> SysResult<usize> {
        let data = self.meta.content.as_bytes();
        let off = offset as usize;
        if off >= data.len() {
            return Ok(0);
        }
        let n = (data.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&data[off..off + n]);
        Ok(n)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        events & (PollEvents::POLLIN | PollEvents::POLLOUT)
    }

    fn seek(&self, pos: SeekFrom) -> SysResult<u64> {
        let cur = self.offset.load(Ordering::Acquire) as i64;
        let len = self.meta.content.len() as i64;
        let next = match pos {
            SeekFrom::Start(v) => v as i64,
            SeekFrom::Current(d) => cur.checked_add(d).ok_or(Errno::EOVERFLOW)?,
            SeekFrom::End(d) => len.checked_add(d).ok_or(Errno::EOVERFLOW)?,
        };
        if next < 0 {
            return Err(Errno::EINVAL);
        }
        self.offset.store(next as u64, Ordering::Release);
        Ok(next as u64)
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(sys_file_stat(self.ino, self.meta.content.len(), true))
    }

    fn flags(&self) -> OpenFlags {
        self.flags
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct SysDirFile {
    inode: Arc<dyn InodeOps>,
    flags: OpenFlags,
}

impl FileOps for SysDirFile {
    fn read(&self, _buf: &mut [u8]) -> SysResult<usize> {
        Err(Errno::EISDIR)
    }
    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EISDIR)
    }
    fn stat(&self) -> SysResult<KStat> {
        self.inode.stat()
    }
    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        self.inode.readdir()
    }
    fn flags(&self) -> OpenFlags {
        self.flags
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
