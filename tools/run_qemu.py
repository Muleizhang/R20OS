#!/usr/bin/env python3
"""Interactive and GUI desktop QEMU 11.1.3 launcher for R20.

Invoked by `make run ARCH=<arch>` (interactive text shell) and
`make run-gui ARCH=<arch>` (graphical VirtIO-GPU Wayland desktop window).

Zero external Python dependencies (standard library only).
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"

sys.path.insert(0, str(SCRIPT_DIR))
import qemu_smoke  # noqa: E402

ALL_ARCHES = qemu_smoke.ALL_ARCHES
QEMU_BINS = qemu_smoke.QEMU_BINS


def probe_display_backends(qemu_bin: str) -> set[str]:
    """Query `qemu-system-<arch> -display help` for supported display backends."""
    try:
        proc = subprocess.run(
            [qemu_bin, "-display", "help"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return set()

    backends: set[str] = set()
    in_list = False
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if line.startswith("Available display backend"):
            in_list = True
            continue
        if in_list:
            if not line:
                break
            backends.add(line.split()[0])
    return backends


def host_has_dri_gl() -> bool:
    """Return True when the host exposes an accessible DRI render node for QEMU GTK OpenGL."""
    try:
        for entry in os.listdir("/dev/dri"):
            if entry.startswith("renderD") and os.access(f"/dev/dri/{entry}", os.R_OK | os.W_OK):
                return True
    except OSError:
        pass
    return False


def resolve_display_args(qemu_bin: str, requested: str) -> tuple[list[str], str]:
    """Return (qemu_display_args, human_label) for --mode gui."""
    req = requested.strip().lower()
    if req == "vnc" or req.startswith("vnc="):
        addr = req.split("=", 1)[1] if "=" in req else ":0"
        return (["-display", "none", "-vnc", addr], f"vnc ({addr})")
    if req == "none":
        return (["-display", "none"], "none")

    avail = probe_display_backends(qemu_bin)
    if req != "auto":
        base_backend = req.split(",", 1)[0]
        if avail and base_backend not in avail:
            print(
                f"WARNING: display backend '{base_backend}' not listed in `{qemu_bin} -display help` "
                f"(available: {', '.join(sorted(avail))})",
                file=sys.stderr,
            )
        return (["-display", req], req)

    # Auto-detect: prefer OpenGL-accelerated GTK window when DISPLAY/WAYLAND_DISPLAY (or macOS) is set
    # so HiDPI/4K scaling runs on host GPU instead of blocking QEMU's main loop in CPU Cairo software
    # scaling. Falls back cleanly to Cairo GTK, SDL, Cocoa, or headless VNC :0.
    has_gui_env = bool(
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
        or sys.platform == "darwin"
    )
    if has_gui_env:
        for cand in ("gtk", "sdl", "cocoa"):
            if cand in avail:
                if cand == "gtk":
                    if host_has_dri_gl():
                        return (
                            ["-display", "gtk,gl=on,zoom-to-fit=on"],
                            "gtk,gl=on,zoom-to-fit=on (auto)",
                        )
                    return (["-display", "gtk,zoom-to-fit=on"], "gtk,zoom-to-fit=on (auto)")
                return (["-display", cand], f"{cand} (auto)")
    return (["-display", "none", "-vnc", ":0"], "vnc (:0, headless auto-fallback)")


def detect_inherited_proxy() -> str | None:
    """Read host HTTP(S) proxy env and rewrite loopback hosts to QEMU SLIRP 10.0.2.2."""
    for key in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):
        val = os.environ.get(key, "").strip()
        if val:
            rewritten = re.sub(
                r"(?i)(https?://(?:[^/@]+@)?)(?:127\.0\.0\.1|localhost|\[::1\])(?=(?::\d+)?(?:/|$))",
                r"\g<1>10.0.2.2",
                val,
            )
            return rewritten
    return None


def build_launch_command(args: argparse.Namespace) -> tuple[list[str], str, list[str]]:
    """Build the QEMU command line for interactive, gui, desktop, or desktop-smoke execution."""
    arch: str = args.arch
    qemu_bin = QEMU_BINS[arch]
    notes: list[str] = []
    is_desktop = args.mode in ("desktop", "desktop-smoke")

    memory = args.memory if args.memory is not None else ("8G" if (is_desktop or args.mode == "gui") else "512M")

    kernel = qemu_smoke.find_kernel(arch, args.kernel_dir, args.kernel)
    if kernel is None:
        raise FileNotFoundError(
            f"kernel binary for {arch} not found in {args.kernel_dir} "
            f"(run `make build-{arch}` first)"
        )

    initrd: Path | None = None
    if not args.no_initrd:
        cand = args.initrd_dir / f"initramfs-{arch}.cpio"
        if cand.is_file():
            initrd = cand
        elif not is_desktop:
            raise FileNotFoundError(
                f"initramfs not found: {cand} (run `python3 tools/mk_initramfs.py` first)"
            )

    desktop_disk: Path | None = None
    ext4_img = args.disks_dir / "ext4.img"
    fat32_img = args.disks_dir / "fat32.img"
    with_disks = False

    if is_desktop:
        desktop_disk = args.disk or (args.disks_dir / f"desktop-{arch}.img")
        if not desktop_disk.is_file():
            raise FileNotFoundError(
                f"desktop rootfs image not found: {desktop_disk} "
                f"(run `python3 tools/mk_desktop_rootfs.py` first)"
            )
    else:
        with_disks = not args.no_disks and ext4_img.is_file() and fat32_img.is_file()
        if not args.no_disks and not with_disks:
            notes.append(
                f"disk images missing in {args.disks_dir} (run `python3 tools/mk_test_disks.py`)"
            )

    cmd: list[str] = [qemu_bin]

    # Base machine + CPU + optional/auto KVM
    if arch == "x86_64":
        cmd += ["-machine", "q35"]
        want_kvm = (args.kvm or is_desktop) and not args.no_kvm
        if want_kvm:
            if os.access("/dev/kvm", os.R_OK | os.W_OK):
                cmd += ["-enable-kvm", "-cpu", "host"]
                notes.append("KVM acceleration enabled (-enable-kvm -cpu host)")
            else:
                cmd += ["-cpu", "max"]
                notes.append("/dev/kvm not accessible; falling back to TCG (-cpu max)")
        else:
            cmd += ["-cpu", "max"]
        cmd += [
            "-m",
            memory,
            "-smp",
            str(args.smp),
            "-no-reboot",
            "-device",
            "isa-debug-exit,iobase=0xf4,iosize=0x04",
        ]
    elif arch == "aarch64":
        cmd += [
            "-machine",
            "virt",
            "-cpu",
            "cortex-a57",
            "-m",
            memory,
            "-smp",
            str(args.smp),
            "-no-reboot",
            "-global",
            "virtio-mmio.force-legacy=false",
        ]
    elif arch == "riscv64":
        cmd += [
            "-machine",
            "virt",
            "-bios",
            "default",
            "-m",
            memory,
            "-smp",
            str(args.smp),
            "-no-reboot",
            "-global",
            "virtio-mmio.force-legacy=false",
        ]
    elif arch == "loongarch64":
        cmd += [
            "-machine",
            "virt",
            "-m",
            memory,
            "-smp",
            str(args.smp),
            "-no-reboot",
        ]
    else:
        raise ValueError(f"unsupported arch: {arch}")

    # Display + serial configuration
    use_pci = arch in ("x86_64", "loongarch64")
    if args.mode in ("gui", "desktop", "desktop-smoke"):
        effective_display = "none" if (args.mode == "desktop-smoke" and args.display == "auto") else args.display
        disp_args, disp_label = resolve_display_args(qemu_bin, effective_display)
        cmd += disp_args + ["-serial", "stdio"]
        if use_pci:
            # Suppress legacy VGA so QEMU opens the VirtIO-GPU scanout directly.
            cmd += ["-vga", "none"]
    else:
        disp_label = "nographic (serial stdio)"
        cmd += ["-nographic"]

    # Kernel command line
    append_parts = [f"r20.mode={args.mode}"]
    if is_desktop:
        append_parts.append("root=/dev/vda")
    if with_disks or is_desktop:
        append_parts.append("r20.disks=1")
    if not args.no_net:
        append_parts.append("r20.net=1")
    append_parts.append("r20.gpu=1")
    if args.inherit_proxy:
        proxy_url = detect_inherited_proxy()
        if proxy_url:
            append_parts.append(f"r20.proxy={proxy_url}")
            notes.append(f"inherited host proxy -> r20.proxy={proxy_url}")
        else:
            notes.append("--inherit-proxy set, but no host http(s)_proxy env var found")
    if args.append.strip():
        append_parts.append(args.append.strip())

    # Kernel + initramfs (including LoongArch64 ROM-overlap loader handling)
    cmd += ["-kernel", str(kernel)]
    if initrd is not None:
        if arch == "loongarch64":
            ranges = qemu_smoke.elf_load_ranges(kernel)
            initrd_sz = initrd.stat().st_size
            overlaps_8000 = any(
                s < 0x80000000 + max(initrd_sz, 0x1000) and e > 0x80000000
                for s, e in ranges
            )
            if overlaps_8000:
                load_addr = qemu_smoke.pick_loongarch_loader_addr(ranges, initrd_sz)
                cmd += [
                    "-device",
                    f"loader,file={initrd},addr={load_addr:#x},force-raw=on",
                ]
                append_parts.append(f"r20.initrd={load_addr:#x},{initrd_sz}")
                notes.append(f"loongarch64 initrd via loader@{load_addr:#x} ({initrd_sz}B)")
            else:
                cmd += ["-initrd", str(initrd)]
        else:
            cmd += ["-initrd", str(initrd)]

    cmd += ["-append", " ".join(append_parts)]

    # VirtIO devices
    blk_dev = "virtio-blk-pci" if use_pci else "virtio-blk-device"
    net_dev = "virtio-net-pci" if use_pci else "virtio-net-device"
    gpu_dev = "virtio-gpu-pci" if use_pci else "virtio-gpu-device"
    kbd_dev = "virtio-keyboard-pci" if use_pci else "virtio-keyboard-device"
    ptr_dev = (
        ("virtio-tablet-pci" if use_pci else "virtio-tablet-device")
        if is_desktop
        else ("virtio-mouse-pci" if use_pci else "virtio-mouse-device")
    )

    use_mq = not args.no_mq
    blk_mq = f",num-queues={args.blk_queues}" if (use_mq and args.blk_queues > 1) else ""
    if is_desktop and desktop_disk is not None:
        # `--mode desktop` defaults to READ-WRITE persistence so `apt`/`r20-pkg`/user files persist
        # across reboots (pass `--snapshot` for an ephemeral throwaway session).
        # `--mode desktop-smoke` stays ephemeral (`snapshot=on`) unless `--rw` is explicitly passed.
        use_rw = (args.mode == "desktop" and not args.snapshot) or (args.rw and not args.snapshot)
        snap = "" if use_rw else ",snapshot=on"
        if snap:
            notes.append("desktop disk attached with snapshot=on (ephemeral; writes discarded on exit)")
        else:
            notes.append("desktop disk attached READ-WRITE (persistent ext4; pass --snapshot for ephemeral)")
        cmd += [
            "-drive",
            f"file={desktop_disk},if=none,format=raw{snap},id=blk0",
            "-device",
            f"{blk_dev},drive=blk0{blk_mq}",
        ]
    elif with_disks:
        cmd += [
            "-drive",
            f"file={ext4_img},if=none,format=raw,snapshot=on,id=blk0",
            "-device",
            f"{blk_dev},drive=blk0{blk_mq}",
            "-drive",
            f"file={fat32_img},if=none,format=raw,snapshot=on,id=blk1",
            "-device",
            f"{blk_dev},drive=blk1{blk_mq}",
        ]

    if not args.no_net:
        netdev_opts = ["user", "id=net0"]
        for fwd in args.hostfwd:
            netdev_opts.append(f"hostfwd={fwd}")
        net_mq = (",mq=on,vectors=10" if use_pci else ",mq=on") if use_mq else ""
        cmd += [
            "-netdev",
            ",".join(netdev_opts),
            "-device",
            f"{net_dev},netdev=net0{net_mq}",
        ]

    if is_desktop:
        m = re.fullmatch(r"(\d+)x(\d+)", args.res.strip())
        if not m:
            raise ValueError(f"invalid --res '{args.res}' (expected WxH, e.g. 1920x1080)")
        xres, yres = int(m.group(1)), int(m.group(2))
        gpu_opts = f"{gpu_dev},xres={xres},yres={yres}"
    else:
        gpu_opts = gpu_dev
    cmd += [
        "-device",
        gpu_opts,
        "-device",
        kbd_dev,
        "-device",
        ptr_dev,
    ]

    return cmd, disp_label, notes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Launch R20 interactively or with a live VirtIO-GPU Wayland GUI window."
    )
    ap.add_argument(
        "--arch",
        choices=ALL_ARCHES,
        default="x86_64",
        help="Target architecture (default: x86_64).",
    )
    ap.add_argument("--smp", type=int, default=4, help="Number of vCPUs (default: 4).")
    ap.add_argument(
        "--memory",
        default=None,
        help="Guest RAM size (default: 8G for desktop/desktop-smoke/gui, 512M otherwise).",
    )
    ap.add_argument(
        "--res",
        default="1920x1080",
        help="VirtIO-GPU desktop resolution WxH (default: 1920x1080).",
    )
    ap.add_argument(
        "--mode",
        choices=("interactive", "gui", "desktop", "desktop-smoke"),
        default="interactive",
        help="Boot mode: interactive, gui (built-in Wayland), desktop (Debian 13 labwc), or desktop-smoke.",
    )
    ap.add_argument(
        "--display",
        default="auto",
        help="GUI display backend: auto, gtk, sdl, vnc, cocoa, none (default: auto).",
    )
    ap.add_argument(
        "--kvm",
        action="store_true",
        help="Enable KVM on x86_64 if /dev/kvm is accessible (auto-enabled in desktop modes).",
    )
    ap.add_argument(
        "--no-kvm",
        action="store_true",
        help="Force TCG software emulation even on x86_64 desktop modes.",
    )
    ap.add_argument(
        "--disk",
        type=Path,
        default=None,
        help="Explicit rootfs ext4 disk path for --mode desktop/desktop-smoke (default: build/desktop-<arch>.img).",
    )
    ap.add_argument(
        "--rw",
        action="store_true",
        help="Attach desktop disk read-write (default for --mode desktop; opts in to RW for desktop-smoke).",
    )
    ap.add_argument(
        "--snapshot",
        action="store_true",
        help="Attach desktop disk with snapshot=on (ephemeral session; overrides default RW in --mode desktop).",
    )
    ap.add_argument(
        "--no-initrd",
        action="store_true",
        help="Do not attach initramfs-<arch>.cpio.",
    )
    ap.add_argument(
        "--hostfwd",
        action="append",
        default=[],
        help="SLIRP port forward rule (repeatable, e.g. --hostfwd tcp::2222-:22).",
    )
    ap.add_argument(
        "--inherit-proxy",
        action="store_true",
        help="Forward host http(s)_proxy into guest r20.proxy= (rewriting localhost/127.0.0.1 -> 10.0.2.2).",
    )
    ap.add_argument(
        "--kernel-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Directory containing kernel images (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument("--kernel", type=Path, default=None, help="Explicit kernel path.")
    ap.add_argument(
        "--initrd-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Directory containing initramfs-<arch>.cpio (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument(
        "--disks-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Directory containing ext4.img and fat32.img (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument("--no-disks", action="store_true", help="Do not attach ext4/fat32 disks.")
    ap.add_argument("--no-net", action="store_true", help="Do not attach VirtIO-Net.")
    ap.add_argument("--no-mq", action="store_true", help="Disable VirtIO Multi-Queue flags.")
    ap.add_argument(
        "--blk-queues",
        type=int,
        default=4,
        help="VirtIO-Blk num-queues when MQ is enabled (default: 4).",
    )
    ap.add_argument("--append", default="", help="Extra kernel command-line arguments.")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact QEMU command line and exit 0 without launching.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cmd, disp_label, notes = build_launch_command(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"# arch={args.arch} mode={args.mode} smp={args.smp} display={disp_label}")
        for n in notes:
            print(f"# note: {n}")
        print(shlex.join(cmd))
        return 0

    print(
        f"[r20] launching {args.arch} (mode={args.mode}, smp={args.smp}, display={disp_label})",
        flush=True,
    )
    if args.mode == "interactive":
        print("[r20] tip: press Ctrl-A then X to exit QEMU, or type `poweroff`.", flush=True)
    else:
        print("[r20] tip: close the QEMU window or type `poweroff` in this terminal.", flush=True)
    for n in notes:
        print(f"[r20] note: {n}", flush=True)
    print(f"+ {shlex.join(cmd)}", flush=True)

    os.execvp(cmd[0], cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
