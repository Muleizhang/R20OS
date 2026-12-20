#!/usr/bin/env python3
"""Automated multi-architecture QEMU 11.1.3 bringup/smoke/bench runner for R20.

Supports x86_64, aarch64, riscv64, and loongarch64 with verified QEMU 11.1.3 flags,
snapshot-isolated ext4/FAT32 VirtIO block devices, VirtIO networking, VirtIO GPU +
input devices, serial log capture, marker validation, and PASS/FAIL summary tables.

Zero external Python dependencies (standard library only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"
DEFAULT_LOG_DIR = DEFAULT_BUILD_DIR / "logs"

ALL_ARCHES = ("x86_64", "aarch64", "riscv64", "loongarch64")
RUST_TARGETS = {
    "x86_64": "x86_64-unknown-none",
    "aarch64": "aarch64-unknown-none",
    "riscv64": "riscv64gc-unknown-none-elf",
    "loongarch64": "loongarch64-unknown-none",
}
QEMU_BINS = {
    "x86_64": "qemu-system-x86_64",
    "aarch64": "qemu-system-aarch64",
    "riscv64": "qemu-system-riscv64",
    "loongarch64": "qemu-system-loongarch64",
}

BENCH_LINE_RE = re.compile(
    r"^BENCH\s+([A-Za-z0-9_.\-/]+)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s+(\S+)",
    re.MULTILINE,
)
WAYLAND_OK_RE = re.compile(r"R20_WAYLAND_DESKTOP_OK([^\r\n]*)")
PANIC_PATTERNS = (
    "KERNEL PANIC",
    "panicked at",
    "R20_PANIC",
    "R20_TESTS_FAILED",
)


@dataclass
class RunResult:
    arch: str
    mode: str
    passed: bool
    reason: str
    elapsed_s: float
    exit_code: int | None
    log_path: Path
    cmd: list[str]
    markers_found: list[str] = field(default_factory=list)
    bench_count: int = 0
    notes: list[str] = field(default_factory=list)


def is_arm64_linux_image(path: Path) -> bool:
    """Return True if path has the ARM64 Linux Image magic 'ARM\\x64' at offset 0x38."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(64)
        return len(hdr) >= 0x3C and hdr[0x38:0x3C] == b"ARM\x64"
    except OSError:
        return False


def elf_load_ranges(path: Path) -> list[tuple[int, int]]:
    """Parse ELF64 PT_LOAD physical address ranges [(paddr_start, paddr_end), ...]."""
    try:
        with open(path, "rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[0:4] != b"\x7fELF" or ehdr[4] != 2:
                return []
            endian = "<" if ehdr[5] == 1 else ">"
            phoff = struct.unpack_from(f"{endian}Q", ehdr, 32)[0]
            phentsize, phnum = struct.unpack_from(f"{endian}HH", ehdr, 54)
            ranges: list[tuple[int, int]] = []
            for i in range(phnum):
                f.seek(phoff + i * phentsize)
                ph = f.read(56)
                if len(ph) < 56:
                    break
                p_type, _flags, _off, _vaddr, paddr, filesz, memsz, _align = (
                    struct.unpack_from(f"{endian}IIQQQQQQ", ph, 0)
                )
                if p_type == 1:  # PT_LOAD
                    span = max(filesz, memsz)
                    if span > 0:
                        ranges.append((paddr, paddr + span))
            return ranges
    except OSError:
        return []


def find_kernel(arch: str, kernel_dir: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None

    target = RUST_TARGETS[arch]
    candidates: list[Path] = []
    if arch == "aarch64":
        # Prefer raw ARM64 Linux Image (with ARM\x64 magic) when present so
        # QEMU loads DTB + initrd natively via its ARM64 Linux boot protocol.
        candidates.extend(
            [
                kernel_dir / f"r20-{arch}.img",
                kernel_dir / f"r20-{arch}.bin",
                kernel_dir / f"Image-{arch}",
                kernel_dir / arch / "Image",
            ]
        )

    candidates.extend(
        [
            kernel_dir / f"r20-{arch}.elf",
            kernel_dir / f"r20-kernel-{arch}.elf",
            kernel_dir / f"kernel-{arch}.elf",
            kernel_dir / arch / "r20-kernel.elf",
            kernel_dir / arch / "r20-kernel",
            R20_ROOT / "target" / target / "release" / "r20-kernel",
            R20_ROOT / "target" / target / "debug" / "r20-kernel",
            R20_ROOT / f"target-{arch}" / target / "release" / "r20-kernel",
        ]
    )

    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def pick_loongarch_loader_addr(ranges: list[tuple[int, int]], initrd_size: int) -> int:
    """Pick a 16 MiB-aligned address inside LoongArch highmem (0x80000000..0x90000000)
    that does not overlap the kernel ELF."""
    high_base = 0x80000000
    high_limit = 0x90000000
    max_end = high_base
    for start, end in ranges:
        if start < high_limit and end > high_base:
            max_end = max(max_end, end)
    # Align up to 16 MiB boundary, minimum 0x84000000
    align = 0x01000000
    addr = max(0x84000000, (max_end + align - 1) & ~(align - 1))
    if addr + initrd_size <= high_limit:
        return addr
    # Fallback to lowmem at 0x08000000 (128 MiB)
    return 0x08000000


def build_qemu_command(
    arch: str,
    kernel: Path,
    initrd: Path | None,
    mode: str,
    smp: int,
    memory: str,
    with_disks: bool,
    with_net: bool,
    with_gpu: bool,
    ext4_img: Path | None,
    fat32_img: Path | None,
    extra_append: str = "",
    isa_debug_exit: bool = True,
    use_snapshot: bool = True,
    use_mq: bool = True,
    blk_queues: int = 4,
) -> tuple[list[str], list[str]]:
    """Construct verified QEMU 11.1.3 argv for the given architecture."""
    notes: list[str] = []
    qemu_bin = QEMU_BINS[arch]
    cmd: list[str] = [qemu_bin]

    # Base machine + CPU + memory + SMP + headless serial flags
    if arch == "x86_64":
        cmd += [
            "-machine",
            "q35",
            "-cpu",
            "max",
            "-m",
            memory,
            "-smp",
            str(smp),
            "-nographic",
            "-no-reboot",
        ]
        if isa_debug_exit:
            cmd += ["-device", "isa-debug-exit,iobase=0xf4,iosize=0x04"]
    elif arch == "aarch64":
        cmd += [
            "-machine",
            "virt",
            "-cpu",
            "cortex-a57",
            "-m",
            memory,
            "-smp",
            str(smp),
            "-nographic",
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
            str(smp),
            "-nographic",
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
            str(smp),
            "-nographic",
            "-no-reboot",
        ]
    else:
        raise ValueError(f"unsupported arch: {arch}")

    # Kernel command line
    append_parts = [f"r20.mode={mode}"]
    if with_disks:
        append_parts.append("r20.disks=1")
    if with_net:
        append_parts.append("r20.net=1")
    if with_gpu:
        append_parts.append("r20.gpu=1")
    if extra_append.strip():
        append_parts.append(extra_append.strip())

    # Kernel & initramfs
    cmd += ["-kernel", str(kernel)]
    if initrd is not None:
        if arch == "loongarch64":
            # QEMU 11.1.3 places -initrd at 0x80000000 whenever a LoongArch ELF
            # loads in highmem (>= 0x80000000), causing a ROM overlap error if
            # the kernel itself is linked at 0x80000000. Detect and fall back to
            # -device loader + cmdline handoff cleanly.
            ranges = elf_load_ranges(kernel)
            initrd_sz = initrd.stat().st_size if initrd.is_file() else 0
            overlaps_8000 = any(
                s < 0x80000000 + max(initrd_sz, 0x1000) and e > 0x80000000
                for s, e in ranges
            )
            if overlaps_8000:
                load_addr = pick_loongarch_loader_addr(ranges, initrd_sz)
                cmd += [
                    "-device",
                    f"loader,file={initrd},addr={load_addr:#x},force-raw=on",
                ]
                append_parts.append(f"r20.initrd={load_addr:#x},{initrd_sz}")
                notes.append(
                    f"loongarch64 ELF overlaps 0x80000000; loaded initrd via "
                    f"loader@{load_addr:#x} ({initrd_sz}B)"
                )
            else:
                cmd += ["-initrd", str(initrd)]
        else:
            if arch == "aarch64" and kernel.is_file() and not is_arm64_linux_image(kernel):
                notes.append(
                    "aarch64 kernel is ELF (no ARM64 Image magic at +0x38); "
                    "QEMU requires ARM64 Image header for native -initrd/DTB X0 handoff"
                )
            cmd += ["-initrd", str(initrd)]

    cmd += ["-append", " ".join(append_parts)]

    # VirtIO transport: PCI on x86_64 & loongarch64; MMIO on aarch64 & riscv64
    use_pci = arch in ("x86_64", "loongarch64")
    blk_dev = "virtio-blk-pci" if use_pci else "virtio-blk-device"
    net_dev = "virtio-net-pci" if use_pci else "virtio-net-device"
    gpu_dev = "virtio-gpu-pci" if use_pci else "virtio-gpu-device"
    kbd_dev = "virtio-keyboard-pci" if use_pci else "virtio-keyboard-device"
    mouse_dev = "virtio-mouse-pci" if use_pci else "virtio-mouse-device"

    if with_disks:
        snap = ",snapshot=on" if use_snapshot else ""
        blk_mq = f",num-queues={blk_queues}" if (use_mq and blk_queues > 1) else ""
        if ext4_img is not None:
            cmd += [
                "-drive",
                f"file={ext4_img},if=none,format=raw{snap},id=blk0",
                "-device",
                f"{blk_dev},drive=blk0{blk_mq}",
            ]
        if fat32_img is not None:
            cmd += [
                "-drive",
                f"file={fat32_img},if=none,format=raw{snap},id=blk1",
                "-device",
                f"{blk_dev},drive=blk1{blk_mq}",
            ]

    if with_net:
        if use_mq:
            net_mq = ",mq=on,vectors=10" if use_pci else ",mq=on"
        else:
            net_mq = ""
        cmd += [
            "-netdev",
            "user,id=net0",
            "-device",
            f"{net_dev},netdev=net0{net_mq}",
        ]

    if with_gpu:
        cmd += [
            "-device",
            gpu_dev,
            "-device",
            kbd_dev,
            "-device",
            mouse_dev,
        ]

    return cmd, notes


def required_markers_for_mode(mode: str, custom_expect: list[str]) -> tuple[list[str], list[str]]:
    """Return (all_required_markers, any_of_markers) for the chosen test mode."""
    if custom_expect:
        return (list(custom_expect), [])
    if mode == "bringup":
        return (
            [],
            ["R20_BRINGUP_OK", "R20_KERNEL_READY", "R20_USERSPACE_READY", "R20_ALL_TESTS_PASSED"],
        )
    if mode == "smoke":
        return (["R20_USERSPACE_READY", "R20_ALL_TESTS_PASSED"], [])
    if mode == "bench":
        return (["R20_USERSPACE_READY", "R20_ALL_TESTS_PASSED"], [])
    raise ValueError(f"unsupported mode: {mode}")


def _find_host_tool(names: tuple[str, ...]) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
        for d in ("/usr/sbin", "/sbin", "/usr/bin", "/bin"):
            cand = Path(d) / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def verify_post_qemu_disks(
    ext4_copy: Path,
    fat32_copy: Path,
    require_persist: bool,
    log_path: Path,
) -> tuple[bool, str, list[str]]:
    """Run host e2fsck -fn + debugfs and fsck.fat -n + mtype on post-QEMU disk copies."""
    notes: list[str] = []
    report_lines: list[str] = ["\n# === POST-QEMU DISK INTEGRITY GATE ==="]
    errors: list[str] = []

    e2fsck = _find_host_tool(("e2fsck", "fsck.ext4"))
    debugfs = _find_host_tool(("debugfs",))
    fsck_fat = _find_host_tool(("fsck.fat", "dosfsck"))
    mdir = _find_host_tool(("mdir",))
    mtype = _find_host_tool(("mtype",))

    # 1. ext4: e2fsck -fn
    if not e2fsck:
        errors.append("e2fsck not found on host")
    else:
        p = subprocess.run(
            [e2fsck, "-fn", str(ext4_copy)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        report_lines.append(f"$ e2fsck -fn {ext4_copy.name} (rc={p.returncode})\n{p.stdout.strip()}")
        if p.returncode != 0:
            errors.append(f"e2fsck -fn failed (rc={p.returncode})")
        else:
            notes.append("e2fsck -fn: CLEAN")

    # 2. ext4: debugfs baseline + /r20_persist.txt readback
    if debugfs:
        with tempfile.TemporaryDirectory(prefix="r20-fsck-ext4-") as vd:
            vd_path = Path(vd)
            # Confirm original files intact
            hello_out = vd_path / "hello.txt"
            subprocess.run(
                [debugfs, "-R", f"dump /hello.txt {hello_out}", str(ext4_copy)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if not hello_out.is_file() or hello_out.read_bytes() != b"Hello from R20 ext4!\n":
                errors.append("ext4 /hello.txt corrupted after guest run")

            # Check optional/required /r20_persist.txt
            stat_p = subprocess.run(
                [debugfs, "-R", "stat /r20_persist.txt", str(ext4_copy)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if "File not found" in stat_p.stdout or stat_p.returncode != 0:
                if require_persist:
                    errors.append("ext4 /r20_persist.txt missing after guest run")
                else:
                    report_lines.append("# ext4 /r20_persist.txt: not written by guest")
            else:
                pers_out = vd_path / "r20_persist.txt"
                subprocess.run(
                    [debugfs, "-R", f"dump /r20_persist.txt {pers_out}", str(ext4_copy)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if not pers_out.is_file() or pers_out.stat().st_size == 0:
                    errors.append("ext4 /r20_persist.txt exists but empty/unreadable")
                else:
                    text = pers_out.read_text(encoding="utf-8", errors="replace").strip()
                    report_lines.append(f"# ext4 /r20_persist.txt ({pers_out.stat().st_size}B): {text!r}")
                    notes.append(f"ext4 persist ok ({pers_out.stat().st_size}B)")

    # 3. FAT32: fsck.fat -n
    if not fsck_fat:
        errors.append("fsck.fat not found on host")
    else:
        p = subprocess.run(
            [fsck_fat, "-n", str(fat32_copy)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        report_lines.append(f"$ fsck.fat -n {fat32_copy.name} (rc={p.returncode})\n{p.stdout.strip()}")
        if p.returncode != 0:
            errors.append(f"fsck.fat -n failed (rc={p.returncode})")
        else:
            notes.append("fsck.fat -n: CLEAN")

    # 4. FAT32: mdir/mtype baseline + PERSIST.TXT readback
    if mtype and mdir:
        env = dict(os.environ, MTOOLS_SKIP_CHECK="1")
        p_hello = subprocess.run(
            [mtype, "-i", str(fat32_copy), "::/HELLO.TXT"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        if p_hello.returncode != 0 or p_hello.stdout != b"Hello from R20 FAT32!\n":
            errors.append("fat32 HELLO.TXT corrupted after guest run")

        p_dir = subprocess.run(
            [mdir, "-i", str(fat32_copy), "-b", "::/"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        persist_entry = None
        for line in p_dir.stdout.splitlines():
            tok = line.strip()
            if tok.upper().endswith("/PERSIST.TXT"):
                persist_entry = tok
                break
        if persist_entry is None:
            if require_persist:
                errors.append("fat32 PERSIST.TXT missing after guest run")
            else:
                report_lines.append("# fat32 PERSIST.TXT: not written by guest")
        else:
            p_pers = subprocess.run(
                [mtype, "-i", str(fat32_copy), persist_entry],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            if p_pers.returncode != 0 or len(p_pers.stdout) == 0:
                errors.append("fat32 PERSIST.TXT exists but empty/unreadable")
            else:
                text = p_pers.stdout.decode("utf-8", errors="replace").strip()
                report_lines.append(f"# fat32 {persist_entry} ({len(p_pers.stdout)}B): {text!r}")
                notes.append(f"fat32 persist ok ({len(p_pers.stdout)}B)")

    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write("\n".join(report_lines) + "\n")

    if errors:
        return (False, "fsck gate failed: " + "; ".join(errors), notes)
    return (True, "fsck ok", notes)


def validate_wayland_desktop_log(
    log_text: str, require_wayland: bool
) -> tuple[bool, str, list[str]]:
    """Validate R20_WAYLAND_DESKTOP_OK marker and non-zero composited framebuffer pixels."""
    notes: list[str] = []
    m = WAYLAND_OK_RE.search(log_text)
    if m is None:
        if require_wayland or "running /bin/r20-wl-compositor" in log_text:
            return (False, "missing R20_WAYLAND_DESKTOP_OK marker", notes)
        return (True, "", notes)

    tail = m.group(1)
    kv: dict[str, str] = {}
    for tok in tail.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k.strip()] = v.strip()

    if "non_zero_px" in kv:
        try:
            nz = int(kv["non_zero_px"], 0)
        except ValueError:
            return (False, f"invalid Wayland non_zero_px={kv['non_zero_px']!r}", notes)
        if nz <= 0:
            return (False, f"Wayland framebuffer has non_zero_px={nz} (expected > 0)", notes)
    elif require_wayland:
        return (False, "R20_WAYLAND_DESKTOP_OK missing non_zero_px=<N>", notes)

    if "client_rc" in kv and kv["client_rc"] != "0":
        return (False, f"Wayland client exited non-zero: client_rc={kv['client_rc']}", notes)

    summary_parts = [
        f"{k}={kv[k]}"
        for k in ("compositor_fb", "non_zero_px", "fb_crc", "flip_seq", "uevents", "client_rc")
        if k in kv
    ]
    notes.append("wayland ok" + (f" ({' '.join(summary_parts)})" if summary_parts else ""))
    return (True, "", notes)


def clean_exit_codes(arch: str, isa_debug_exit: bool) -> set[int]:
    if arch == "x86_64" and isa_debug_exit:
        # 0 = ACPI/QMP poweroff; 1 = isa-debug-exit value 0 ((0 << 1) | 1)
        return {0, 1}
    return {0}


def run_single_arch(
    arch: str,
    args: argparse.Namespace,
) -> RunResult:
    log_dir: Path = args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{arch}-{args.mode}.log"

    kernel = find_kernel(arch, args.kernel_dir, args.kernel)
    if kernel is None:
        return RunResult(
            arch=arch,
            mode=args.mode,
            passed=False,
            reason=f"kernel image not found in {args.kernel_dir}",
            elapsed_s=0.0,
            exit_code=None,
            log_path=log_path,
            cmd=[],
        )

    initrd: Path | None = args.initrd_dir / f"initramfs-{arch}.cpio"
    if args.no_initrd:
        initrd = None
    elif not initrd.is_file():
        if args.mode == "bringup":
            initrd = None
        else:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=False,
                reason=f"initramfs missing: {initrd}",
                elapsed_s=0.0,
                exit_code=None,
                log_path=log_path,
                cmd=[],
            )

    ext4_src = args.disks_dir / "ext4.img"
    fat32_src = args.disks_dir / "fat32.img"
    if args.with_disks:
        for p in (ext4_src, fat32_src):
            if not p.is_file():
                return RunResult(
                    arch=arch,
                    mode=args.mode,
                    passed=False,
                    reason=f"disk image missing: {p} (run mk_test_disks.py)",
                    elapsed_s=0.0,
                    exit_code=None,
                    log_path=log_path,
                    cmd=[],
                )

    temp_disk_dir: tempfile.TemporaryDirectory[str] | None = None
    ext4_use: Path | None = ext4_src if args.with_disks else None
    fat32_use: Path | None = fat32_src if args.with_disks else None

    do_fsck = bool(
        args.with_disks
        and not args.dry_run
        and (args.verify_fsck or (args.mode == "smoke" and not args.no_verify_fsck))
    )

    try:
        # When verifying post-QEMU disk integrity (or --copy-disks), copy the
        # backing images to a private per-run directory WITHOUT snapshot=on so
        # guest writes flush directly into the temp copies while keeping master
        # images immutable. Otherwise use QEMU snapshot=on.
        need_private_copies = args.with_disks and (args.copy_disks or do_fsck)
        use_snapshot = not need_private_copies
        if need_private_copies:
            temp_disk_dir = tempfile.TemporaryDirectory(prefix=f"r20-disks-{arch}-")
            td = Path(temp_disk_dir.name)
            ext4_use = td / "ext4.img"
            fat32_use = td / "fat32.img"
            shutil.copy2(ext4_src, ext4_use)
            shutil.copy2(fat32_src, fat32_use)

        extra_append = args.append
        if args.require_wayland and "r20.wayland=" not in extra_append:
            extra_append = (extra_append + " r20.wayland=1").strip()

        cmd, notes = build_qemu_command(
            arch=arch,
            kernel=kernel,
            initrd=initrd,
            mode=args.mode,
            smp=args.smp,
            memory=args.memory,
            with_disks=args.with_disks,
            with_net=args.with_net,
            with_gpu=args.with_gpu,
            ext4_img=ext4_use,
            fat32_img=fat32_use,
            extra_append=extra_append,
            isa_debug_exit=not args.no_debug_exit,
            use_snapshot=use_snapshot,
            use_mq=not args.no_mq,
            blk_queues=args.blk_queues,
        )

        if args.dry_run:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=True,
                reason="dry-run",
                elapsed_s=0.0,
                exit_code=0,
                log_path=log_path,
                cmd=cmd,
                notes=notes,
            )

        t0 = time.monotonic()
        timed_out = False
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        # Stream output to log file while enforcing wall-clock timeout and
        # early termination on panic/hang after terminal marker.
        captured = bytearray()
        assert proc.stdout is not None
        os.set_blocking(proc.stdout.fileno(), False)

        all_req, any_req = required_markers_for_mode(args.mode, args.expect)
        terminal_seen_at: float | None = None
        deadline = t0 + args.timeout

        with open(log_path, "wb") as lf:
            header = f"# CMD: {shlex.join(cmd)}\n".encode("utf-8")
            lf.write(header)
            for note in notes:
                lf.write(f"# NOTE: {note}\n".encode("utf-8"))
            lf.flush()

            while True:
                now = time.monotonic()
                try:
                    chunk = proc.stdout.read(8192)
                except BlockingIOError:
                    chunk = b""
                if chunk:
                    captured.extend(chunk)
                    lf.write(chunk)
                    lf.flush()

                    # Check whether bringup/terminal marker has appeared so a
                    # kernel that halts instead of powering off doesn't burn
                    # the full timeout (still wait 2s grace for clean exit).
                    if args.mode == "bringup" and terminal_seen_at is None:
                        text_so_far = captured.decode("utf-8", errors="replace")
                        if any_req and any(m in text_so_far for m in any_req):
                            terminal_seen_at = now
                        elif all_req and all(m in text_so_far for m in all_req):
                            terminal_seen_at = now

                rc = proc.poll()
                if rc is not None:
                    # Drain any remaining buffered bytes
                    while True:
                        try:
                            rest = proc.stdout.read(8192)
                        except BlockingIOError:
                            break
                        if not rest:
                            break
                        captured.extend(rest)
                        lf.write(rest)
                    lf.flush()
                    break

                if terminal_seen_at is not None and (now - terminal_seen_at) >= 2.0:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    notes.append("terminated cleanly 2s after bringup marker")
                    break

                if now >= deadline:
                    timed_out = True
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break

                time.sleep(0.05)

        elapsed = time.monotonic() - t0
        exit_code = proc.returncode
        log_text = captured.decode("utf-8", errors="replace")

        # Validate markers, panics, bench lines, and exit code
        found: list[str] = []
        for m in all_req + any_req:
            if m in log_text:
                found.append(m)

        panic_hits = [p for p in PANIC_PATTERNS if p in log_text]
        bench_matches = BENCH_LINE_RE.findall(log_text)
        valid_rcs = clean_exit_codes(arch, not args.no_debug_exit)

        if panic_hits:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=False,
                reason=f"failure/panic marker seen: {', '.join(panic_hits)}",
                elapsed_s=elapsed,
                exit_code=exit_code,
                log_path=log_path,
                cmd=cmd,
                markers_found=found,
                bench_count=len(bench_matches),
                notes=notes,
            )

        missing_all = [m for m in all_req if m not in log_text]
        missing_any = bool(any_req) and not any(m in log_text for m in any_req)

        if timed_out:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=False,
                reason=f"timeout after {args.timeout}s",
                elapsed_s=elapsed,
                exit_code=exit_code,
                log_path=log_path,
                cmd=cmd,
                markers_found=found,
                bench_count=len(bench_matches),
                notes=notes,
            )

        if missing_all:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=False,
                reason=f"missing markers: {', '.join(missing_all)}",
                elapsed_s=elapsed,
                exit_code=exit_code,
                log_path=log_path,
                cmd=cmd,
                markers_found=found,
                bench_count=len(bench_matches),
                notes=notes,
            )

        if missing_any:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=False,
                reason=f"none of expected markers seen: {', '.join(any_req)}",
                elapsed_s=elapsed,
                exit_code=exit_code,
                log_path=log_path,
                cmd=cmd,
                markers_found=found,
                bench_count=len(bench_matches),
                notes=notes,
            )

        if args.mode == "bench" and not bench_matches:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=False,
                reason="no BENCH <name>=<value> <unit> lines found",
                elapsed_s=elapsed,
                exit_code=exit_code,
                log_path=log_path,
                cmd=cmd,
                markers_found=found,
                bench_count=0,
                notes=notes,
            )

        if args.mode != "bringup" and exit_code not in valid_rcs:
            return RunResult(
                arch=arch,
                mode=args.mode,
                passed=False,
                reason=f"unexpected QEMU exit code {exit_code} (expected {sorted(valid_rcs)})",
                elapsed_s=elapsed,
                exit_code=exit_code,
                log_path=log_path,
                cmd=cmd,
                markers_found=found,
                bench_count=len(bench_matches),
                notes=notes,
            )

        # Validate Wayland desktop compositor + client framebuffer & flip metrics
        if args.mode == "smoke":
            wl_ok, wl_err, wl_notes = validate_wayland_desktop_log(
                log_text, require_wayland=args.require_wayland
            )
            notes.extend(wl_notes)
            if not wl_ok:
                return RunResult(
                    arch=arch,
                    mode=args.mode,
                    passed=False,
                    reason=wl_err,
                    elapsed_s=elapsed,
                    exit_code=exit_code,
                    log_path=log_path,
                    cmd=cmd,
                    markers_found=found,
                    bench_count=len(bench_matches),
                    notes=notes,
                )

        # Post-QEMU Disk Integrity Gate (e2fsck -fn + debugfs, fsck.fat -n + mtype)
        if do_fsck and ext4_use is not None and fat32_use is not None:
            guest_claimed_persist = (
                "r20_persist" in log_text or "PERSIST.TXT" in log_text
            )
            fsck_ok, fsck_msg, fsck_notes = verify_post_qemu_disks(
                ext4_use,
                fat32_use,
                require_persist=args.require_persist or guest_claimed_persist,
                log_path=log_path,
            )
            notes.extend(fsck_notes)
            if not fsck_ok:
                return RunResult(
                    arch=arch,
                    mode=args.mode,
                    passed=False,
                    reason=fsck_msg,
                    elapsed_s=elapsed,
                    exit_code=exit_code,
                    log_path=log_path,
                    cmd=cmd,
                    markers_found=found,
                    bench_count=len(bench_matches),
                    notes=notes,
                )

        reason = "ok"
        if args.mode == "bench":
            reason = f"ok ({len(bench_matches)} benchmarks)"
        elif do_fsck:
            reason = "ok (fsck clean)"
        return RunResult(
            arch=arch,
            mode=args.mode,
            passed=True,
            reason=reason,
            elapsed_s=elapsed,
            exit_code=exit_code,
            log_path=log_path,
            cmd=cmd,
            markers_found=found,
            bench_count=len(bench_matches),
            notes=notes,
        )
    finally:
        if temp_disk_dir is not None:
            temp_disk_dir.cleanup()


def validate_qemu_cli(arches: list[str], args: argparse.Namespace) -> int:
    """Validate QEMU 11.1.3 flags for all selected arches by launching each paused
    at -S with a tiny synthetic ELF (or ARM64 Image) and quitting cleanly."""
    print(f"[validate-qemu] verifying QEMU 11.1.3 flags for: {', '.join(arches)}")
    e_machines = {
        "x86_64": (62, 0x02000000, True),
        "aarch64": (183, 0x40080000, False),
        "riscv64": (243, 0x80200000, False),
        "loongarch64": (258, 0x00200000, False),
    }
    ok_all = True
    with tempfile.TemporaryDirectory(prefix="r20-qemu-validate-") as td_str:
        td = Path(td_str)
        dummy_initrd = td / "initrd.cpio"
        dummy_initrd.write_bytes(b"070701" + b"0" * 104 + b"TRAILER!!!\x00\x00\x00\x00")
        ext4 = args.disks_dir / "ext4.img"
        fat32 = args.disks_dir / "fat32.img"
        if args.with_disks:
            if not ext4.is_file():
                ext4 = td / "ext4.img"
                ext4.write_bytes(b"\x00" * (1024 * 1024))
            if not fat32.is_file():
                fat32 = td / "fat32.img"
                fat32.write_bytes(b"\x00" * (1024 * 1024))

        for arch in arches:
            em, addr, multiboot = e_machines[arch]
            kernel_path = td / f"dummy-{arch}.elf"
            if arch == "aarch64":
                # Synthetic ARM64 Linux Image so QEMU validates -initrd + DTB too
                hdr = bytearray(4096)
                struct.pack_into(
                    "<IIQQQQQQ4sI",
                    hdr,
                    0,
                    0x14000010,
                    0,
                    0x80000,
                    0x10000,
                    0x0A,
                    0,
                    0,
                    0,
                    b"ARM\x64",
                    0,
                )
                kernel_path.write_bytes(bytes(hdr))
            else:
                code = bytearray(64)
                if multiboot:
                    magic, flags = 0x1BADB002, 0x00010000
                    chk = (-(magic + flags)) & 0xFFFFFFFF
                    struct.pack_into(
                        "<8I", code, 0, magic, flags, chk, addr, addr, 0, 0, addr + 0x20
                    )
                ehdr = struct.pack(
                    "<16sHHIQQQIHHHHHH",
                    b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 8,
                    2,
                    em,
                    1,
                    addr + (0x20 if multiboot else 0),
                    64,
                    0,
                    0,
                    64,
                    56,
                    1,
                    0,
                    0,
                    0,
                )
                phdr = struct.pack(
                    "<IIQQQQQQ", 1, 7, 0x1000, addr, addr, len(code), len(code), 0x1000
                )
                kernel_path.write_bytes(
                    ehdr + phdr + b"\x00" * (0x1000 - 120) + bytes(code)
                )

            cmd, notes = build_qemu_command(
                arch=arch,
                kernel=kernel_path,
                initrd=None if args.no_initrd else dummy_initrd,
                mode=args.mode,
                smp=args.smp,
                memory=args.memory,
                with_disks=args.with_disks,
                with_net=args.with_net,
                with_gpu=args.with_gpu,
                ext4_img=ext4 if args.with_disks else None,
                fat32_img=fat32 if args.with_disks else None,
                extra_append=args.append,
                isa_debug_exit=not args.no_debug_exit,
                use_snapshot=not args.copy_disks,
                use_mq=not args.no_mq,
                blk_queues=args.blk_queues,
            )
            test_cmd = cmd + ["-S"]
            try:
                p = subprocess.run(
                    test_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=1.5,
                )
                # Exited early before timeout -> CLI or ROM error!
                ok_all = False
                err = p.stderr.decode("utf-8", errors="replace").strip()
                print(f"  [FAIL] {arch:12s} rc={p.returncode}: {err}")
            except subprocess.TimeoutExpired as exc:
                err = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
                print(f"  [PASS] {arch:12s} QEMU accepted all flags cleanly")
                if err:
                    print(f"         stderr: {err}")
                for n in notes:
                    print(f"         note: {n}")

    return 0 if ok_all else 1


def print_summary(results: list[RunResult], dry_run: bool = False) -> None:
    print()
    print("=" * 92)
    print(f"{'ARCH':<12} {'MODE':<8} {'STATUS':<8} {'TIME':>7} {'RC':>4}  {'DETAILS'}")
    print("-" * 92)
    for r in results:
        status = "DRY-RUN" if dry_run else ("PASS" if r.passed else "FAIL")
        rc_str = "-" if r.exit_code is None else str(r.exit_code)
        print(
            f"{r.arch:<12} {r.mode:<8} {status:<8} {r.elapsed_s:6.2f}s {rc_str:>4}  {r.reason}"
        )
        if dry_run and r.cmd:
            print(f"  CMD: {shlex.join(r.cmd)}")
        elif not dry_run:
            print(f"  LOG: {r.log_path}")
        for note in r.notes:
            print(f"  NOTE: {note}")
    print("=" * 92)
    n_pass = sum(1 for r in results if r.passed)
    print(f"Summary: {n_pass}/{len(results)} passed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Automated multi-arch QEMU 11.1.3 runner for R20."
    )
    ap.add_argument(
        "--arches",
        default=",".join(ALL_ARCHES),
        help="Comma-separated architectures to test (default: x86_64,aarch64,riscv64,loongarch64).",
    )
    ap.add_argument(
        "--mode",
        choices=("bringup", "smoke", "bench"),
        default="smoke",
        help="Execution mode (default: smoke).",
    )
    ap.add_argument(
        "--smp",
        type=int,
        default=2,
        help="Number of vCPUs per guest (default: 2).",
    )
    ap.add_argument(
        "--memory",
        default="512M",
        help="Guest RAM size (default: 512M).",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=45,
        help="Per-architecture timeout in seconds (default: 45).",
    )
    ap.add_argument(
        "--with-disks",
        action="store_true",
        help="Attach ext4.img and fat32.img via VirtIO block devices (snapshot-protected).",
    )
    ap.add_argument(
        "--with-net",
        action="store_true",
        help="Attach VirtIO network device with QEMU user-mode networking.",
    )
    ap.add_argument(
        "--with-gpu",
        action="store_true",
        help="Attach VirtIO GPU, keyboard, and mouse devices.",
    )
    ap.add_argument(
        "--kernel-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Directory containing kernel images (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument(
        "--kernel",
        type=Path,
        default=None,
        help="Explicit kernel path (valid when --arches names a single architecture).",
    )
    ap.add_argument(
        "--initrd-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Directory containing initramfs-<arch>.cpio (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument(
        "--no-initrd",
        action="store_true",
        help="Do not pass -initrd to QEMU.",
    )
    ap.add_argument(
        "--disks-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Directory containing ext4.img and fat32.img (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument(
        "--copy-disks",
        action="store_true",
        help="Use private per-run copies of ext4.img/fat32.img instead of QEMU snapshot=on.",
    )
    ap.add_argument(
        "--verify-fsck",
        action="store_true",
        help="Run post-QEMU host e2fsck -fn / fsck.fat -n & persist readback (enabled by default for smoke --with-disks).",
    )
    ap.add_argument(
        "--no-verify-fsck",
        action="store_true",
        help="Disable automatic post-QEMU fsck gate in smoke mode.",
    )
    ap.add_argument(
        "--require-persist",
        action="store_true",
        help="Fail the fsck gate if /r20_persist.txt or PERSIST.TXT is absent.",
    )
    ap.add_argument(
        "--require-wayland",
        action="store_true",
        help="Require R20_WAYLAND_DESKTOP_OK with non_zero_px > 0 and client_rc=0 in smoke mode.",
    )
    ap.add_argument(
        "--no-mq",
        action="store_true",
        help="Disable VirtIO Multi-Queue flags (num-queues=4 / mq=on).",
    )
    ap.add_argument(
        "--blk-queues",
        type=int,
        default=4,
        help="VirtIO-Blk num-queues when MQ is enabled (default: 4).",
    )
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Directory for serial logs (default: {DEFAULT_LOG_DIR}).",
    )
    ap.add_argument(
        "--append",
        default="",
        help="Extra arguments appended to kernel command line.",
    )
    ap.add_argument(
        "--expect",
        action="append",
        default=[],
        help="Custom expected serial marker (may be repeated).",
    )
    ap.add_argument(
        "--no-debug-exit",
        action="store_true",
        help="Disable isa-debug-exit device on x86_64.",
    )
    ap.add_argument(
        "--parallel",
        action="store_true",
        help="Run selected architectures concurrently.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print constructed QEMU command lines without launching QEMU.",
    )
    ap.add_argument(
        "--validate-qemu",
        action="store_true",
        help="Validate QEMU CLI flags for all selected arches using synthetic ELF/Image payloads.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    if not arches:
        print("ERROR: --arches cannot be empty", file=sys.stderr)
        return 2
    for arch in arches:
        if arch not in ALL_ARCHES:
            print(
                f"ERROR: unsupported arch {arch!r} (valid: {', '.join(ALL_ARCHES)})",
                file=sys.stderr,
            )
            return 2

    if args.kernel is not None and len(arches) != 1:
        print("ERROR: --kernel can only be used with a single arch in --arches", file=sys.stderr)
        return 2

    if args.validate_qemu:
        return validate_qemu_cli(arches, args)

    results: list[RunResult]
    if args.parallel and len(arches) > 1 and not args.dry_run:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(arches)) as pool:
            futs = {pool.submit(run_single_arch, a, args): a for a in arches}
            by_arch: dict[str, RunResult] = {}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                by_arch[res.arch] = res
            results = [by_arch[a] for a in arches]
    else:
        results = [run_single_arch(a, args) for a in arches]

    print_summary(results, dry_run=args.dry_run)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
