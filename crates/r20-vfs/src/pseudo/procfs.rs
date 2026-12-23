//! Process & kernel info filesystem (`procfs`) mounted at `/proc`.
//!
//! Exposes:
//! - `/proc/self` -> symlink to current PID
//! - `/proc/<pid>/{status,stat,cmdline,comm,exe,cwd,maps,fd/*}` (live via `KernelServices`)
//! - `/proc/net/{dev,route,tcp,udp}` (live via `KernelServices::net()`)
//! - `/proc/cmdline`, `/proc/cpuinfo`, `/proc/meminfo`, `/proc/uptime`, `/proc/mounts`,
//!   `/proc/stat`, `/proc/filesystems`, `/proc/version`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::hal::ArchKind;
use r20_core::services::KernelServices;
use r20_core::sync::PollEvents;
use r20_core::time::Timespec;
use r20_core::vfs_iface::{
    Dirent, FileMode, FileOps, InodeId, InodeOps, KStat, KStatFs, OpenFlags, SeekFrom, DT_DIR,
    DT_LNK, DT_REG,
};

use crate::mount::{MountTable, MountedFsOps, PROC_SUPER_MAGIC};

const PROCFS_DEV_ID: u64 = 4;

fn proc_file_stat(ino: InodeId, size: usize) -> KStat {
    KStat {
        st_dev: PROCFS_DEV_ID,
        st_ino: ino,
        st_mode: FileMode::reg(0o444).bits(),
        st_nlink: 1,
        st_size: size as i64,
        st_blksize: 4096,
        st_atime: Timespec::ZERO,
        st_mtime: Timespec::ZERO,
        st_ctime: Timespec::ZERO,
        ..KStat::default()
    }
}

fn proc_dir_stat(ino: InodeId) -> KStat {
    KStat {
        st_dev: PROCFS_DEV_ID,
        st_ino: ino,
        st_mode: FileMode::dir(0o555).bits(),
        st_nlink: 2,
        st_blksize: 4096,
        ..KStat::default()
    }
}

/// Mounted `procfs` filesystem backed by live `KernelServices` & `MountTable` queries.
pub struct ProcFs {
    mounts: Weak<MountTable>,
}

impl ProcFs {
    pub fn new(mounts: &Arc<MountTable>) -> Arc<Self> {
        Arc::new(Self {
            mounts: Arc::downgrade(mounts),
        })
    }

    pub fn root(self: &Arc<Self>) -> Arc<dyn InodeOps> {
        Arc::new(ProcRootInode {
            fs: Arc::clone(self),
        })
    }

    fn current_pid(&self) -> i32 {
        KernelServices::sched()
            .map(|s| s.current_pid())
            .filter(|&p| p > 0)
            .unwrap_or(1)
    }

    fn gen_cmdline(&self) -> String {
        let cmd = KernelServices::boot_info()
            .map(|b| b.cmdline_str().to_string())
            .unwrap_or_default();
        format!("{}\n", cmd)
    }

    fn gen_cpuinfo(&self) -> String {
        let arch = KernelServices::boot_info()
            .map(|b| b.arch)
            .unwrap_or_else(ArchKind::current);
        let ncpus = KernelServices::hal()
            .map(|h| h.cpu_count())
            .or_else(|| KernelServices::boot_info().map(|b| b.cpu_count as usize))
            .unwrap_or(1)
            .max(1);
        let mut out = String::new();
        for cpu in 0..ncpus {
            out.push_str(&format!(
                "processor\t: {}\nvendor_id\t: R20OS\nmodel name\t: R20 {} CPU\nBogoMIPS\t: 1000.00\n\n",
                cpu,
                arch.as_str()
            ));
        }
        out
    }

    fn gen_meminfo(&self) -> String {
        let (total_kb, free_kb) = if let Some(fa) = KernelServices::frame_alloc() {
            let st = fa.stats();
            let total = (st.total_4k as u64) * 4;
            let free = (st.free_4k as u64) * 4;
            (total, free)
        } else {
            (512 * 1024, 480 * 1024)
        };
        format!(
            "MemTotal:       {:8} kB\n\
             MemFree:        {:8} kB\n\
             MemAvailable:   {:8} kB\n\
             Buffers:               0 kB\n\
             Cached:                0 kB\n",
            total_kb, free_kb, free_kb
        )
    }

    fn gen_uptime(&self) -> String {
        let ns = if let Some(hal) = KernelServices::hal() {
            let vdso = KernelServices::vdso_data().read();
            vdso.read_monotonic(hal.ticks()).to_nanos()
        } else {
            0
        };
        let sec = ns / 1_000_000_000;
        let cs = (ns % 1_000_000_000) / 10_000_000;
        format!("{}.{:02} {}.{:02}\n", sec, cs, sec, cs)
    }

    fn gen_mounts(&self) -> String {
        let mut out = String::new();
        if let Some(mounts) = self.mounts.upgrade() {
            for m in mounts.list() {
                let src = if m.source.is_empty() {
                    m.fstype.as_str()
                } else {
                    m.source.as_str()
                };
                out.push_str(&format!("{} {} {} rw,relatime 0 0\n", src, m.target, m.fstype));
            }
        }
        out
    }

    fn gen_stat(&self) -> String {
        let ncpus = KernelServices::hal()
            .map(|h| h.cpu_count())
            .or_else(|| KernelServices::boot_info().map(|b| b.cpu_count as usize))
            .unwrap_or(1)
            .max(1);
        let tasks = KernelServices::sched()
            .map(|s| s.task_count())
            .unwrap_or(1)
            .max(1);
        let mut out = String::from("cpu  0 0 0 0 0 0 0 0 0 0\n");
        for i in 0..ncpus {
            out.push_str(&format!("cpu{} 0 0 0 0 0 0 0 0 0 0\n", i));
        }
        out.push_str(&format!(
            "intr 0\nctxt 0\nbtime 0\nprocesses {}\nprocs_running 1\nprocs_blocked 0\n",
            tasks
        ));
        out
    }

    fn gen_filesystems(&self) -> String {
        String::from(
            "nodev\ttmpfs\n\
             nodev\tdevtmpfs\n\
             nodev\tdevpts\n\
             nodev\tproc\n\
             nodev\tsysfs\n\
             \text4\n\
             \tvfat\n",
        )
    }

    fn gen_version(&self) -> String {
        let arch = KernelServices::boot_info()
            .map(|b| b.arch.as_str())
            .unwrap_or_else(|| ArchKind::current().as_str());
        format!("Linux version 6.6.0-r20 (r20-rust@{}) #1 SMP PREEMPT\n", arch)
    }

    fn gen_net_dev(&self) -> String {
        let mut out = String::from(
            "Inter-|   Receive                                                |  Transmit\n\
             \x20face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n",
        );
        let ifaces = KernelServices::net()
            .map(|n| n.list_interfaces())
            .unwrap_or_default();
        if !ifaces.is_empty() {
            for iface in &ifaces {
                let name = iface.name_str();
                if !name.is_empty() {
                    out.push_str(&format!(
                        "{:>6}: {:7} {:7} {:4} {:4} {:4} {:5} {:10} {:9} {:8} {:7} {:4} {:4} {:4} {:5} {:7} {:10}\n",
                        name, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
                    ));
                }
            }
        } else {
            out.push_str(&format!(
                "{:>6}: {:7} {:7} {:4} {:4} {:4} {:5} {:10} {:9} {:8} {:7} {:4} {:4} {:4} {:5} {:7} {:10}\n",
                "lo", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ));
            for dev in KernelServices::net_devices() {
                if dev.name() != "lo" {
                    out.push_str(&format!(
                        "{:>6}: {:7} {:7} {:4} {:4} {:4} {:5} {:10} {:9} {:8} {:7} {:4} {:4} {:4} {:5} {:7} {:10}\n",
                        dev.name(), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
                    ));
                }
            }
        }
        out
    }

    fn gen_net_route(&self) -> String {
        let mut out = String::from(
            "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n",
        );
        if let Some(net) = KernelServices::net() {
            let ifaces = net.list_interfaces();
            let routes = net.list_routes_v4();
            for r in &routes {
                let ifname = ifaces
                    .iter()
                    .find(|i| i.index == r.oif_index)
                    .map(|i| i.name_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(if r.oif_index <= 1 { "lo" } else { "eth0" });
                let mask_be: u32 = if r.prefix == 0 {
                    0
                } else if r.prefix >= 32 {
                    u32::MAX
                } else {
                    !0u32 << (32 - r.prefix)
                };
                let dst_hex = u32::from_ne_bytes(r.dst.octets());
                let gw_hex = u32::from_ne_bytes(r.gateway.octets());
                let mask_hex = u32::from_ne_bytes(mask_be.to_be_bytes());
                // RTF_UP (0x1) | RTF_GATEWAY (0x2 if gateway != 0.0.0.0)
                let flags: u32 = if !r.gateway.is_unspecified() {
                    0x0003
                } else {
                    0x0001
                };
                out.push_str(&format!(
                    "{}\t{:08X}\t{:08X}\t{:04X}\t0\t0\t0\t{:08X}\t0\t0\t0\n",
                    ifname, dst_hex, gw_hex, flags, mask_hex
                ));
            }
        }
        out
    }

    fn gen_net_tcp(&self) -> String {
        const HDR: &str = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n";
        let body = KernelServices::net()
            .map(|n| n.tcp_proc_summary())
            .unwrap_or_default();
        if body.is_empty() {
            String::from(HDR)
        } else if body.contains("local_address") {
            if body.ends_with('\n') {
                body
            } else {
                format!("{}\n", body)
            }
        } else {
            format!("{}{}", HDR, body)
        }
    }

    fn gen_net_udp(&self) -> String {
        const HDR: &str = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n";
        let body = KernelServices::net()
            .map(|n| n.udp_proc_summary())
            .unwrap_or_default();
        if body.is_empty() {
            String::from(HDR)
        } else if body.contains("local_address") {
            if body.ends_with('\n') {
                body
            } else {
                format!("{}\n", body)
            }
        } else {
            format!("{}{}", HDR, body)
        }
    }
}

impl MountedFsOps for ProcFs {
    fn statfs(&self) -> SysResult<KStatFs> {
        Ok(KStatFs {
            f_type: PROC_SUPER_MAGIC,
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

struct ProcRootInode {
    fs: Arc<ProcFs>,
}

impl InodeOps for ProcRootInode {
    fn ino(&self) -> InodeId {
        1
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        match name {
            "." | ".." => Ok(Arc::new(ProcRootInode {
                fs: Arc::clone(&self.fs),
            })),
            "self" => Ok(Arc::new(ProcSelfLinkInode {
                fs: Arc::clone(&self.fs),
            })),
            "cmdline" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 2,
                kind: ProcFileKind::Cmdline,
            })),
            "cpuinfo" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 3,
                kind: ProcFileKind::CpuInfo,
            })),
            "meminfo" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 4,
                kind: ProcFileKind::MemInfo,
            })),
            "uptime" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 5,
                kind: ProcFileKind::Uptime,
            })),
            "mounts" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 6,
                kind: ProcFileKind::Mounts,
            })),
            "stat" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 7,
                kind: ProcFileKind::Stat,
            })),
            "filesystems" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 8,
                kind: ProcFileKind::Filesystems,
            })),
            "version" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 9,
                kind: ProcFileKind::Version,
            })),
            "r20_perf" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 16,
                kind: ProcFileKind::R20Perf,
            })),
            "net" => Ok(Arc::new(ProcNetDirInode {
                fs: Arc::clone(&self.fs),
            })),
            other => {
                if let Ok(pid) = other.parse::<i32>() {
                    if pid > 0 {
                        if let Some(pids) = KernelServices::list_proc_pids() {
                            if !pids.contains(&pid) && KernelServices::inspect_proc(pid).is_none() {
                                return Err(Errno::ENOENT);
                            }
                        }
                        return Ok(Arc::new(ProcPidDirInode {
                            fs: Arc::clone(&self.fs),
                            pid,
                        }));
                    }
                }
                Err(Errno::ENOENT)
            }
        }
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(ProcDirFile {
            inode: Arc::new(ProcRootInode {
                fs: Arc::clone(&self.fs),
            }),
            flags,
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(proc_dir_stat(1))
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut out = vec![
            Dirent { ino: 1, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
            Dirent { ino: 10, file_type: DT_LNK, name: String::from("self") },
            Dirent { ino: 11, file_type: DT_DIR, name: String::from("net") },
            Dirent { ino: 2, file_type: DT_REG, name: String::from("cmdline") },
            Dirent { ino: 3, file_type: DT_REG, name: String::from("cpuinfo") },
            Dirent { ino: 4, file_type: DT_REG, name: String::from("meminfo") },
            Dirent { ino: 5, file_type: DT_REG, name: String::from("uptime") },
            Dirent { ino: 6, file_type: DT_REG, name: String::from("mounts") },
            Dirent { ino: 7, file_type: DT_REG, name: String::from("stat") },
            Dirent { ino: 8, file_type: DT_REG, name: String::from("filesystems") },
            Dirent { ino: 9, file_type: DT_REG, name: String::from("version") },
            Dirent { ino: 16, file_type: DT_REG, name: String::from("r20_perf") },
        ];
        if let Some(mut pids) = KernelServices::list_proc_pids() {
            pids.retain(|&p| p > 0);
            pids.sort_unstable();
            pids.dedup();
            for pid in pids {
                out.push(Dirent {
                    ino: 10000 + (pid as u64) * 32,
                    file_type: DT_DIR,
                    name: format!("{}", pid),
                });
            }
        } else {
            let cur_pid = self.fs.current_pid();
            out.push(Dirent {
                ino: 10000 + (cur_pid as u64) * 32,
                file_type: DT_DIR,
                name: format!("{}", cur_pid),
            });
            if cur_pid != 1 {
                out.push(Dirent {
                    ino: 10032,
                    file_type: DT_DIR,
                    name: String::from("1"),
                });
            }
        }
        Ok(out)
    }
}

struct ProcSelfLinkInode {
    fs: Arc<ProcFs>,
}

impl InodeOps for ProcSelfLinkInode {
    fn ino(&self) -> InodeId {
        10
    }
    fn readlink(&self) -> SysResult<String> {
        Ok(format!("{}", self.fs.current_pid()))
    }
    fn open(&self, _flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Err(Errno::ELOOP)
    }
    fn stat(&self) -> SysResult<KStat> {
        let target = format!("{}", self.fs.current_pid());
        Ok(KStat {
            st_dev: PROCFS_DEV_ID,
            st_ino: 10,
            st_mode: FileMode::symlink().bits(),
            st_nlink: 1,
            st_size: target.len() as i64,
            st_blksize: 4096,
            ..KStat::default()
        })
    }
}

struct ProcNetDirInode {
    fs: Arc<ProcFs>,
}

impl InodeOps for ProcNetDirInode {
    fn ino(&self) -> InodeId {
        11
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        match name {
            "." => Ok(Arc::new(ProcNetDirInode {
                fs: Arc::clone(&self.fs),
            })),
            ".." => Ok(Arc::new(ProcRootInode {
                fs: Arc::clone(&self.fs),
            })),
            "dev" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 12,
                kind: ProcFileKind::NetDev,
            })),
            "route" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 13,
                kind: ProcFileKind::NetRoute,
            })),
            "tcp" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 14,
                kind: ProcFileKind::NetTcp,
            })),
            "udp" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: 15,
                kind: ProcFileKind::NetUdp,
            })),
            _ => Err(Errno::ENOENT),
        }
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(ProcDirFile {
            inode: Arc::new(ProcNetDirInode {
                fs: Arc::clone(&self.fs),
            }),
            flags,
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(proc_dir_stat(11))
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        Ok(vec![
            Dirent { ino: 11, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
            Dirent { ino: 12, file_type: DT_REG, name: String::from("dev") },
            Dirent { ino: 13, file_type: DT_REG, name: String::from("route") },
            Dirent { ino: 14, file_type: DT_REG, name: String::from("tcp") },
            Dirent { ino: 15, file_type: DT_REG, name: String::from("udp") },
        ])
    }
}

struct ProcPidDirInode {
    fs: Arc<ProcFs>,
    pid: i32,
}

impl ProcPidDirInode {
    fn base_ino(&self) -> InodeId {
        10000 + (self.pid as u64) * 32
    }

    fn gen_status(&self) -> String {
        let info = KernelServices::inspect_proc(self.pid);
        let (sched_ppid, uid, gid) = KernelServices::sched()
            .filter(|s| s.current_pid() == self.pid)
            .map(|s| (s.current_ppid(), s.current_uid(), s.current_gid()))
            .unwrap_or((0, 0, 0));
        let comm = info
            .as_ref()
            .map(|i| i.comm.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("r20-task");
        let ppid = info.as_ref().map(|i| i.ppid).unwrap_or(sched_ppid);
        format!(
            "Name:\t{}\nState:\tR (running)\nTgid:\t{}\nPid:\t{}\nPPid:\t{}\nUid:\t{}\t{}\t{}\t{}\nGid:\t{}\t{}\t{}\t{}\nThreads:\t1\n",
            comm, self.pid, self.pid, ppid, uid, uid, uid, uid, gid, gid, gid, gid
        )
    }

    fn gen_stat(&self) -> String {
        let info = KernelServices::inspect_proc(self.pid);
        let sched_ppid = KernelServices::sched()
            .filter(|s| s.current_pid() == self.pid)
            .map(|s| s.current_ppid())
            .unwrap_or(0);
        let raw_comm = info
            .as_ref()
            .map(|i| i.comm.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("r20-task");
        let comm: String = raw_comm
            .chars()
            .filter(|&c| c != '(' && c != ')' && c != '\n' && c != '\r')
            .take(15)
            .collect();
        let comm = if comm.is_empty() { "r20-task" } else { comm.as_str() };
        let ppid = info.as_ref().map(|i| i.ppid).unwrap_or(sched_ppid);
        let pgid = info
            .as_ref()
            .map(|i| i.pgid)
            .filter(|&g| g > 0)
            .unwrap_or(self.pid);
        // Full 52-field Linux `/proc/<pid>/stat` format required by BusyBox `ps` (`skip_fields`),
        // `top`, `pgrep`, `pkill`, and panel CPU/memory monitors.
        format!(
            "{} ({}) R {} {} {} 0 -1 4194304 0 0 0 0 0 0 0 0 20 0 1 0 1 16777216 256 18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n",
            self.pid, comm, ppid, pgid, pgid
        )
    }

    fn gen_cmdline(&self) -> Vec<u8> {
        if let Some(info) = KernelServices::inspect_proc(self.pid) {
            if !info.cmdline.is_empty() {
                return info.cmdline;
            }
            if !info.exe.is_empty() {
                let mut v = info.exe.into_bytes();
                v.push(0);
                return v;
            }
            return Vec::new();
        }
        b"/init\0".to_vec()
    }

    fn gen_comm(&self) -> String {
        if let Some(info) = KernelServices::inspect_proc(self.pid) {
            let trimmed = info.comm.trim();
            if !trimmed.is_empty() {
                return format!("{}\n", trimmed);
            }
        }
        String::from("r20-task\n")
    }

    fn gen_maps(&self) -> String {
        KernelServices::inspect_proc(self.pid)
            .map(|i| i.maps)
            .unwrap_or_default()
    }
}

impl InodeOps for ProcPidDirInode {
    fn ino(&self) -> InodeId {
        self.base_ino()
    }

    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        let base = self.base_ino();
        match name {
            "." => Ok(Arc::new(ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid: self.pid,
            })),
            ".." => Ok(Arc::new(ProcRootInode {
                fs: Arc::clone(&self.fs),
            })),
            "status" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: base + 1,
                kind: ProcFileKind::PidStatus(self.pid),
            })),
            "stat" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: base + 2,
                kind: ProcFileKind::PidStat(self.pid),
            })),
            "cmdline" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: base + 3,
                kind: ProcFileKind::PidCmdline(self.pid),
            })),
            "comm" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: base + 4,
                kind: ProcFileKind::PidComm(self.pid),
            })),
            "maps" => Ok(Arc::new(ProcDynamicInode {
                fs: Arc::clone(&self.fs),
                ino: base + 5,
                kind: ProcFileKind::PidMaps(self.pid),
            })),
            "exe" => Ok(Arc::new(ProcDynamicSymlinkInode {
                ino: base + 6,
                pid: self.pid,
                is_exe: true,
            })),
            "cwd" => Ok(Arc::new(ProcDynamicSymlinkInode {
                ino: base + 7,
                pid: self.pid,
                is_exe: false,
            })),
            "fd" => Ok(Arc::new(ProcPidFdDirInode {
                fs: Arc::clone(&self.fs),
                ino: base + 8,
                parent_ino: base,
                pid: self.pid,
            })),
            _ => Err(Errno::ENOENT),
        }
    }

    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(ProcDirFile {
            inode: Arc::new(ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid: self.pid,
            }),
            flags,
        }))
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(proc_dir_stat(self.base_ino()))
    }

    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let base = self.base_ino();
        Ok(vec![
            Dirent { ino: base, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: 1, file_type: DT_DIR, name: String::from("..") },
            Dirent { ino: base + 1, file_type: DT_REG, name: String::from("status") },
            Dirent { ino: base + 2, file_type: DT_REG, name: String::from("stat") },
            Dirent { ino: base + 3, file_type: DT_REG, name: String::from("cmdline") },
            Dirent { ino: base + 4, file_type: DT_REG, name: String::from("comm") },
            Dirent { ino: base + 5, file_type: DT_REG, name: String::from("maps") },
            Dirent { ino: base + 6, file_type: DT_LNK, name: String::from("exe") },
            Dirent { ino: base + 7, file_type: DT_LNK, name: String::from("cwd") },
            Dirent { ino: base + 8, file_type: DT_DIR, name: String::from("fd") },
        ])
    }
}

struct ProcPidFdDirInode {
    fs: Arc<ProcFs>,
    ino: InodeId,
    parent_ino: InodeId,
    pid: i32,
}

impl InodeOps for ProcPidFdDirInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        if name == "." {
            return Ok(Arc::new(ProcPidFdDirInode {
                fs: Arc::clone(&self.fs),
                ino: self.ino,
                parent_ino: self.parent_ino,
                pid: self.pid,
            }));
        }
        if name == ".." {
            return Ok(Arc::new(ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid: self.pid,
            }));
        }
        let fd = name.parse::<i32>().map_err(|_| Errno::ENOENT)?;
        if fd < 0 {
            return Err(Errno::ENOENT);
        }
        if let Some(info) = KernelServices::inspect_proc(self.pid) {
            if let Some((_, target)) = info.fds.iter().find(|(n, _)| *n == fd) {
                let display = if target.is_empty() {
                    format!("anon_inode:[fd:{}]", fd)
                } else {
                    target.clone()
                };
                return Ok(Arc::new(ProcSymlinkInode {
                    ino: self.ino + 100 + fd as u64,
                    target: display,
                }));
            }
            if KernelServices::get_proc_fd_file(self.pid, fd).is_some() {
                return Ok(Arc::new(ProcSymlinkInode {
                    ino: self.ino + 100 + fd as u64,
                    target: format!("anon_inode:[fd:{}]", fd),
                }));
            }
            return Err(Errno::ENOENT);
        }
        // Fallback only when no live proc inspector is registered.
        if KernelServices::list_proc_pids().is_none() && (0..=2).contains(&fd) {
            return Ok(Arc::new(ProcSymlinkInode {
                ino: self.ino + 10 + fd as u64,
                target: String::from("/dev/console"),
            }));
        }
        Err(Errno::ENOENT)
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if flags.is_writable() {
            return Err(Errno::EISDIR);
        }
        Ok(Arc::new(ProcDirFile {
            inode: Arc::new(ProcPidFdDirInode {
                fs: Arc::clone(&self.fs),
                ino: self.ino,
                parent_ino: self.parent_ino,
                pid: self.pid,
            }),
            flags,
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(proc_dir_stat(self.ino))
    }
    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        let mut out = vec![
            Dirent { ino: self.ino, file_type: DT_DIR, name: String::from(".") },
            Dirent { ino: self.parent_ino, file_type: DT_DIR, name: String::from("..") },
        ];
        if let Some(info) = KernelServices::inspect_proc(self.pid) {
            for (fd, _) in info.fds {
                if fd >= 0 {
                    out.push(Dirent {
                        ino: self.ino + 100 + fd as u64,
                        file_type: DT_LNK,
                        name: format!("{}", fd),
                    });
                }
            }
            return Ok(out);
        }
        if KernelServices::list_proc_pids().is_none() {
            out.push(Dirent { ino: self.ino + 10, file_type: DT_LNK, name: String::from("0") });
            out.push(Dirent { ino: self.ino + 11, file_type: DT_LNK, name: String::from("1") });
            out.push(Dirent { ino: self.ino + 12, file_type: DT_LNK, name: String::from("2") });
        }
        Ok(out)
    }
}

/// Live symlink inode for `/proc/<pid>/exe` and `/proc/<pid>/cwd`.
struct ProcDynamicSymlinkInode {
    ino: InodeId,
    pid: i32,
    is_exe: bool,
}

impl ProcDynamicSymlinkInode {
    fn resolve_target(&self) -> String {
        if let Some(info) = KernelServices::inspect_proc(self.pid) {
            let s = if self.is_exe { info.exe } else { info.cwd };
            if !s.is_empty() {
                return s;
            }
        }
        if self.is_exe {
            String::from("/init")
        } else {
            String::from("/")
        }
    }
}

impl InodeOps for ProcDynamicSymlinkInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn readlink(&self) -> SysResult<String> {
        Ok(self.resolve_target())
    }
    fn open(&self, _flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Err(Errno::ELOOP)
    }
    fn stat(&self) -> SysResult<KStat> {
        let target = self.resolve_target();
        Ok(KStat {
            st_dev: PROCFS_DEV_ID,
            st_ino: self.ino,
            st_mode: FileMode::symlink().bits(),
            st_nlink: 1,
            st_size: target.len() as i64,
            st_blksize: 4096,
            ..KStat::default()
        })
    }
}

/// Magic-link resolved inode wrapping a live open `FileOps` returned by
/// `KernelServices::get_proc_fd_file(pid, fd)` so `open("/dev/stdin")`, `open("/dev/fd/N")`,
/// and `stat("/proc/self/fd/N", true)` work directly even for pipes, sockets, PTYs, and memfds.
pub(crate) struct ProcFdTargetInode {
    pub(crate) ino: InodeId,
    pub(crate) file: Arc<dyn FileOps>,
}

impl InodeOps for ProcFdTargetInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn lookup(&self, name: &str) -> SysResult<Arc<dyn InodeOps>> {
        if let Some(opath) = self.file.as_any().downcast_ref::<crate::vfs::OPathFile>() {
            return opath.inode.lookup(name);
        }
        Err(Errno::ENOTDIR)
    }
    fn readlink(&self) -> SysResult<String> {
        self.file.readlink()
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        if let Some(opath) = self.file.as_any().downcast_ref::<crate::vfs::OPathFile>() {
            if !flags.contains(OpenFlags::O_PATH) {
                return opath.inode.open(flags);
            }
        }
        Ok(Arc::clone(&self.file))
    }
    fn stat(&self) -> SysResult<KStat> {
        self.file.stat()
    }
    fn readdir(&self) -> SysResult<Vec<Dirent>> {
        if let Some(opath) = self.file.as_any().downcast_ref::<crate::vfs::OPathFile>() {
            return opath.inode.readdir();
        }
        self.file.readdir()
    }
}

struct ProcSymlinkInode {
    ino: InodeId,
    target: String,
}

impl InodeOps for ProcSymlinkInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn readlink(&self) -> SysResult<String> {
        Ok(self.target.clone())
    }
    fn open(&self, _flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        Err(Errno::ELOOP)
    }
    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: PROCFS_DEV_ID,
            st_ino: self.ino,
            st_mode: FileMode::symlink().bits(),
            st_nlink: 1,
            st_size: self.target.len() as i64,
            st_blksize: 4096,
            ..KStat::default()
        })
    }
}

#[derive(Copy, Clone)]
enum ProcFileKind {
    Cmdline,
    CpuInfo,
    MemInfo,
    Uptime,
    Mounts,
    Stat,
    Filesystems,
    Version,
    R20Perf,
    NetDev,
    NetRoute,
    NetTcp,
    NetUdp,
    PidStatus(i32),
    PidStat(i32),
    PidCmdline(i32),
    PidComm(i32),
    PidMaps(i32),
}

struct ProcDynamicInode {
    fs: Arc<ProcFs>,
    ino: InodeId,
    kind: ProcFileKind,
}

impl ProcDynamicInode {
    fn render_bytes(&self) -> Vec<u8> {
        match self.kind {
            ProcFileKind::Cmdline => self.fs.gen_cmdline().into_bytes(),
            ProcFileKind::CpuInfo => self.fs.gen_cpuinfo().into_bytes(),
            ProcFileKind::MemInfo => self.fs.gen_meminfo().into_bytes(),
            ProcFileKind::Uptime => self.fs.gen_uptime().into_bytes(),
            ProcFileKind::Mounts => self.fs.gen_mounts().into_bytes(),
            ProcFileKind::Stat => self.fs.gen_stat().into_bytes(),
            ProcFileKind::Filesystems => self.fs.gen_filesystems().into_bytes(),
            ProcFileKind::Version => self.fs.gen_version().into_bytes(),
            ProcFileKind::R20Perf => r20_core::perf::format_proc_r20_perf().into_bytes(),
            ProcFileKind::NetDev => self.fs.gen_net_dev().into_bytes(),
            ProcFileKind::NetRoute => self.fs.gen_net_route().into_bytes(),
            ProcFileKind::NetTcp => self.fs.gen_net_tcp().into_bytes(),
            ProcFileKind::NetUdp => self.fs.gen_net_udp().into_bytes(),
            ProcFileKind::PidStatus(pid) => ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid,
            }
            .gen_status()
            .into_bytes(),
            ProcFileKind::PidStat(pid) => ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid,
            }
            .gen_stat()
            .into_bytes(),
            ProcFileKind::PidCmdline(pid) => ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid,
            }
            .gen_cmdline(),
            ProcFileKind::PidComm(pid) => ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid,
            }
            .gen_comm()
            .into_bytes(),
            ProcFileKind::PidMaps(pid) => ProcPidDirInode {
                fs: Arc::clone(&self.fs),
                pid,
            }
            .gen_maps()
            .into_bytes(),
        }
    }
}

impl InodeOps for ProcDynamicInode {
    fn ino(&self) -> InodeId {
        self.ino
    }
    fn open(&self, flags: OpenFlags) -> SysResult<Arc<dyn FileOps>> {
        let writable_perf = matches!(self.kind, ProcFileKind::R20Perf);
        if flags.is_writable() && !writable_perf {
            return Err(Errno::EACCES);
        }
        let data = if flags.is_readable() || !writable_perf {
            self.render_bytes()
        } else {
            Vec::new()
        };
        Ok(Arc::new(ProcMemFile {
            ino: self.ino,
            data,
            offset: AtomicU64::new(0),
            flags,
            is_perf_ctl: writable_perf,
        }))
    }
    fn stat(&self) -> SysResult<KStat> {
        let len = self.render_bytes().len();
        Ok(proc_file_stat(self.ino, len))
    }
}

struct ProcMemFile {
    ino: InodeId,
    data: Vec<u8>,
    offset: AtomicU64,
    flags: OpenFlags,
    is_perf_ctl: bool,
}

impl FileOps for ProcMemFile {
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

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if !self.is_perf_ctl {
            return Err(Errno::EACCES);
        }
        if let Ok(s) = core::str::from_utf8(buf) {
            match s.trim() {
                "1" | "on" | "true" => r20_core::perf::set_enabled(true),
                "0" | "off" | "false" => r20_core::perf::set_enabled(false),
                "reset" => r20_core::perf::reset_all(),
                _ => {}
            }
        }
        Ok(buf.len())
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
        Ok(proc_file_stat(self.ino, self.data.len()))
    }

    fn flags(&self) -> OpenFlags {
        self.flags
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct ProcDirFile {
    inode: Arc<dyn InodeOps>,
    flags: OpenFlags,
}

impl FileOps for ProcDirFile {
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
