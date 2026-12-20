//! Kernel command-line parser for R20 boot modes, rootfs, networking, proxy, and initrd handoff.

use r20_core::addr::PhysAddr;
use r20_core::net_iface::Ipv4Addr;

/// Operational mode selected via `r20.mode=<mode>` on the kernel command line.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BootMode {
    /// Early kernel bringup self-test; prints `R20_BRINGUP_OK` and powers off cleanly.
    Bringup,
    /// Full userspace smoke test suite via `/init` + busybox + `r20-probe --smoke`.
    Smoke,
    /// Microbenchmark suite via `/init` + `r20-probe --bench`.
    Bench,
    /// Interactive shell via `/init` / `/bin/busybox sh`.
    Interactive,
    /// GUI Wayland desktop mode via `/init` (`R20_MODE=gui`, launches `r20-wl-compositor` + shell).
    Gui,
    /// Full Alpine `seatd` + `labwc` + `XWayland` desktop mode (`r20.mode=desktop`).
    Desktop,
    /// Automated Alpine desktop smoke test (`r20.mode=desktop-smoke`).
    DesktopSmoke,
}

impl BootMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bringup => "bringup",
            Self::Smoke => "smoke",
            Self::Bench => "bench",
            Self::Interactive => "interactive",
            Self::Gui => "gui",
            Self::Desktop => "desktop",
            Self::DesktopSmoke => "desktop-smoke",
        }
    }
}

/// Parsed kernel command-line parameters.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BootConfig<'a> {
    pub mode: BootMode,
    pub disks: bool,
    pub net: bool,
    pub gpu: bool,
    pub probe: bool,
    pub trace: bool,
    pub init_path: Option<&'a str>,
    pub initrd_override: Option<(PhysAddr, u64)>,
    /// Optional root block device (`root=/dev/vda` or `root=vda`) mounted directly at `/`.
    pub root_dev: Option<&'a str>,
    /// Optional root filesystem type (`rootfstype=ext4`, defaults to `"ext4"` when `root_dev` is set).
    pub root_fstype: Option<&'a str>,
    /// Whether root mount was requested read-only (`ro` vs `rw`).
    pub root_ro: bool,
    /// Optional static IPv4 configuration `r20.ip=<ip>/<prefix>,<gw>`.
    pub net_ip: Option<(Ipv4Addr, u8, Ipv4Addr)>,
    /// Optional DNS server override `r20.dns=<ip>`.
    pub net_dns: Option<Ipv4Addr>,
    /// Optional inherited HTTP/HTTPS proxy URL `r20.proxy=<url>`.
    pub proxy: Option<&'a str>,
    /// Optional wall-clock Unix epoch override `r20.epoch=<sec>`.
    pub epoch_sec: Option<u64>,
}

impl<'a> Default for BootConfig<'a> {
    fn default() -> Self {
        Self {
            mode: BootMode::Smoke,
            disks: false,
            net: false,
            gpu: false,
            probe: false,
            trace: false,
            init_path: None,
            initrd_override: None,
            root_dev: None,
            root_fstype: None,
            root_ro: false,
            net_ip: None,
            net_dns: None,
            proxy: None,
            epoch_sec: None,
        }
    }
}

impl<'a> BootConfig<'a> {
    /// Return the normalized block device name (`"vda"`) from `root_dev` (`"/dev/vda"` or `"vda"`).
    #[inline]
    pub fn root_block_name(&self) -> Option<&'a str> {
        let dev = self.root_dev?;
        let trimmed = dev.strip_prefix("/dev/").unwrap_or(dev);
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Parse space-delimited Linux/R20 kernel command line parameters without allocation.
    pub fn parse(cmdline: &'a str) -> Self {
        let mut cfg = Self::default();
        for tok in cmdline.split_ascii_whitespace() {
            if let Some(val) = tok.strip_prefix("r20.mode=").or_else(|| tok.strip_prefix("mode=")) {
                cfg.mode = match val {
                    "bringup" => BootMode::Bringup,
                    "smoke" => BootMode::Smoke,
                    "bench" => BootMode::Bench,
                    "interactive" | "sh" | "shell" => BootMode::Interactive,
                    "gui" | "wayland" => BootMode::Gui,
                    "desktop" => BootMode::Desktop,
                    "desktop-smoke" | "desktop_smoke" => BootMode::DesktopSmoke,
                    _ => cfg.mode,
                };
            } else if let Some(val) = tok.strip_prefix("r20.disks=") {
                cfg.disks = val == "1" || val == "true" || val == "yes";
            } else if let Some(val) = tok.strip_prefix("r20.net=") {
                cfg.net = val == "1" || val == "true" || val == "yes";
            } else if let Some(val) = tok.strip_prefix("r20.gpu=") {
                cfg.gpu = val == "1" || val == "true" || val == "yes";
            } else if let Some(val) = tok.strip_prefix("r20.probe=") {
                cfg.probe = val == "1" || val == "true" || val == "yes";
            } else if let Some(val) = tok.strip_prefix("r20.trace=") {
                cfg.trace = val == "1" || val == "true" || val == "yes";
            } else if let Some(val) = tok.strip_prefix("r20.init=").or_else(|| tok.strip_prefix("init=")) {
                if !val.is_empty() {
                    cfg.init_path = Some(val);
                }
            } else if let Some(val) = tok.strip_prefix("root=") {
                if !val.is_empty() {
                    cfg.root_dev = Some(val);
                }
            } else if let Some(val) = tok.strip_prefix("rootfstype=") {
                if !val.is_empty() {
                    cfg.root_fstype = Some(val);
                }
            } else if tok == "ro" {
                cfg.root_ro = true;
            } else if tok == "rw" {
                cfg.root_ro = false;
            } else if let Some(val) = tok.strip_prefix("r20.ip=") {
                if let Some(parsed) = parse_net_ip(val) {
                    cfg.net_ip = Some(parsed);
                }
            } else if let Some(val) = tok.strip_prefix("r20.dns=") {
                if let Some(ip) = parse_ipv4(val) {
                    cfg.net_dns = Some(ip);
                }
            } else if let Some(val) = tok.strip_prefix("r20.proxy=") {
                if !val.is_empty() {
                    cfg.proxy = Some(val);
                }
            } else if let Some(val) = tok.strip_prefix("r20.epoch=") {
                if let Some(sec) = parse_u64(val) {
                    if sec > 0 {
                        cfg.epoch_sec = Some(sec);
                    }
                }
            } else if let Some(val) = tok.strip_prefix("r20.initrd=") {
                if let Some((addr_s, len_s)) = val.split_once(',') {
                    if let (Some(addr), Some(len)) = (parse_u64(addr_s), parse_u64(len_s)) {
                        if addr != 0 && len > 0 {
                            cfg.initrd_override = Some((PhysAddr::new(addr), len));
                        }
                    }
                }
            }
        }
        cfg
    }
}

fn parse_u64(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn parse_ipv4(s: &str) -> Option<Ipv4Addr> {
    let mut octets = [0u8; 4];
    let mut idx = 0usize;
    for part in s.trim().split('.') {
        if idx >= 4 {
            return None;
        }
        octets[idx] = part.parse::<u8>().ok()?;
        idx += 1;
    }
    if idx == 4 {
        Some(Ipv4Addr(octets))
    } else {
        None
    }
}

fn parse_net_ip(s: &str) -> Option<(Ipv4Addr, u8, Ipv4Addr)> {
    let (ip_pfx, gw_opt) = match s.split_once(',') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let (ip_s, pfx_s) = ip_pfx.split_once('/')?;
    let ip = parse_ipv4(ip_s)?;
    let prefix = pfx_s.parse::<u8>().ok()?;
    if prefix == 0 || prefix > 32 {
        return None;
    }
    let gw = match gw_opt {
        Some(g) if !g.is_empty() => parse_ipv4(g)?,
        _ => {
            let o = ip.octets();
            Ipv4Addr::new(o[0], o[1], o[2], 2)
        }
    };
    Some((ip, prefix, gw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_smoke_cmdline() {
        let cfg = BootConfig::parse(
            "console=ttyS0 r20.mode=smoke r20.disks=1 r20.net=1 r20.gpu=1 r20.initrd=0x84000000,1866752",
        );
        assert_eq!(cfg.mode, BootMode::Smoke);
        assert!(cfg.disks);
        assert!(cfg.net);
        assert!(cfg.gpu);
        assert!(!cfg.probe);
        assert_eq!(
            cfg.initrd_override,
            Some((PhysAddr::new(0x8400_0000), 1_866_752))
        );
    }

    #[test]
    fn test_parse_bringup_and_init() {
        let cfg = BootConfig::parse("r20.mode=bringup init=/bin/sh r20.probe=1");
        assert_eq!(cfg.mode, BootMode::Bringup);
        assert_eq!(cfg.init_path, Some("/bin/sh"));
        assert!(cfg.probe);
        assert_eq!(cfg.initrd_override, None);
    }

    #[test]
    fn test_parse_bench_and_defaults() {
        let cfg = BootConfig::parse("r20.mode=bench");
        assert_eq!(cfg.mode, BootMode::Bench);
        assert!(!cfg.disks);
        assert!(!cfg.net);
    }

    #[test]
    fn test_parse_gui_and_interactive_modes() {
        let gui = BootConfig::parse("console=ttyS0 r20.mode=gui r20.gpu=1 r20.disks=1");
        assert_eq!(gui.mode, BootMode::Gui);
        assert_eq!(gui.mode.as_str(), "gui");
        assert!(gui.gpu);
        assert!(gui.disks);

        let sh = BootConfig::parse("r20.mode=interactive");
        assert_eq!(sh.mode, BootMode::Interactive);
        assert_eq!(sh.mode.as_str(), "interactive");
    }

    #[test]
    fn test_parse_desktop_root_and_network_cmdline() {
        let cfg = BootConfig::parse(
            "console=ttyS0 root=/dev/vda rootfstype=ext4 rw r20.mode=desktop-smoke \
             r20.ip=10.0.2.15/24,10.0.2.2 r20.dns=10.0.2.3 \
             r20.proxy=http://10.0.2.2:7890 r20.epoch=1797720000",
        );
        assert_eq!(cfg.mode, BootMode::DesktopSmoke);
        assert_eq!(cfg.mode.as_str(), "desktop-smoke");
        assert_eq!(cfg.root_dev, Some("/dev/vda"));
        assert_eq!(cfg.root_block_name(), Some("vda"));
        assert_eq!(cfg.root_fstype, Some("ext4"));
        assert!(!cfg.root_ro);
        assert_eq!(
            cfg.net_ip,
            Some((Ipv4Addr::new(10, 0, 2, 15), 24, Ipv4Addr::new(10, 0, 2, 2)))
        );
        assert_eq!(cfg.net_dns, Some(Ipv4Addr::new(10, 0, 2, 3)));
        assert_eq!(cfg.proxy, Some("http://10.0.2.2:7890"));
        assert_eq!(cfg.epoch_sec, Some(1_797_720_000));

        let desktop = BootConfig::parse("root=vda ro r20.mode=desktop");
        assert_eq!(desktop.mode, BootMode::Desktop);
        assert_eq!(desktop.root_block_name(), Some("vda"));
        assert!(desktop.root_ro);
    }
}
