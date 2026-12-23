#!/usr/bin/env python3
"""Pure-Python SVR4 newc cpio initramfs generator for R20.

Generates deterministic SVR4 newc (070701) cpio initramfs archives at:
  build/initramfs-<arch>.cpio
for x86_64, aarch64, riscv64, and loongarch64.

Zero external dependencies (Python standard library only).
"""

from __future__ import annotations

import argparse
import os
import stat
import sys
from pathlib import Path
from typing import Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"
DEFAULT_BUSYBOX_ROOT = DEFAULT_BUILD_DIR / "busybox"

ARCHES = ("x86_64", "aarch64", "riscv64", "loongarch64")

# Required busybox applets + useful POSIX/network/diagnostic utilities verified
# present in prebuilt static musl busybox binaries.
BIN_SYMLINKS = (
    # Core required by spec
    "sh",
    "echo",
    "ls",
    "cat",
    "mkdir",
    "mount",
    "umount",
    "uname",
    "ps",
    "sleep",
    "true",
    "false",
    "poweroff",
    "grep",
    "wc",
    "head",
    "dd",
    "touch",
    "rm",
    "mv",
    "cp",
    # Extra standard shell & diagnostic utilities
    "ash",
    "awk",
    "basename",
    "chmod",
    "chroot",
    "cmp",
    "cut",
    "date",
    "df",
    "diff",
    "dirname",
    "dmesg",
    "du",
    "env",
    "expr",
    "find",
    "free",
    "halt",
    "hexdump",
    "hostname",
    "id",
    "ifconfig",
    "ip",
    "kill",
    "ln",
    "md5sum",
    "mknod",
    "mktemp",
    "nc",
    "nproc",
    "ping",
    "printf",
    "pwd",
    "readlink",
    "realpath",
    "reboot",
    "rmdir",
    "sed",
    "seq",
    "sha256sum",
    "sort",
    "stat",
    "sync",
    "tail",
    "tee",
    "test",
    "[",
    "tr",
    "uniq",
    "uptime",
    "usleep",
    "which",
    "xargs",
    "yes",
)

SBIN_SYMLINKS = (
    "poweroff",
    "reboot",
    "halt",
    "ifconfig",
    "ip",
)

INIT_SCRIPT = """#!/bin/sh
# R20 initramfs /init - automated smoke, bench, bringup, and interactive entry.

export PATH=/bin:/sbin:/usr/bin:/usr/sbin
export HOME=/root

# Ensure standard virtual filesystems are mounted (ignore if kernel pre-mounted).
[ -d /proc ] || mkdir -p /proc
[ -d /sys ]  || mkdir -p /sys
[ -d /dev ]  || mkdir -p /dev
[ -d /tmp ]  || mkdir -p /tmp
[ -d /mnt/ext4 ]  || mkdir -p /mnt/ext4
[ -d /mnt/fat32 ] || mkdir -p /mnt/fat32

[ -e /proc/cmdline ] || mount -t proc proc /proc 2>/dev/null || true
[ -e /sys/kernel ]   || mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t tmpfs tmpfs /tmp 2>/dev/null || true

# Parse mode and flags from env or /proc/cmdline.
MODE="${R20_MODE:-}"
REQUIRE_DISKS="${R20_DISKS:-0}"
REQUIRE_PROBE="${R20_REQUIRE_PROBE:-0}"
REQUIRE_DYN="${R20_REQUIRE_DYN:-0}"
REQUIRE_WAYLAND="${R20_REQUIRE_WAYLAND:-0}"

if [ -r /proc/cmdline ]; then
    CMDLINE="$(cat /proc/cmdline 2>/dev/null || true)"
    for tok in $CMDLINE; do
        case "$tok" in
            r20.mode=*)    [ -n "$MODE" ] || MODE="${tok#r20.mode=}" ;;
            mode=*)        [ -n "$MODE" ] || MODE="${tok#mode=}" ;;
            r20.disks=*)   REQUIRE_DISKS="${tok#r20.disks=}" ;;
            r20.probe=*)   REQUIRE_PROBE="${tok#r20.probe=}" ;;
            r20.dyn=*)     REQUIRE_DYN="${tok#r20.dyn=}" ;;
            r20.wayland=*) REQUIRE_WAYLAND="${tok#r20.wayland=}" ;;
        esac
    done
fi
[ -n "$MODE" ] || MODE="smoke"

echo "R20_USERSPACE_READY"
echo "[init] mode=$MODE disks=$REQUIRE_DISKS probe=$REQUIRE_PROBE dyn=$REQUIRE_DYN wayland=$REQUIRE_WAYLAND"

if [ "$MODE" = "interactive" ]; then
    echo "============================================================"
    echo " R20 Pure-Rust OS — Interactive Shell"
    echo " Commands: /bin/r20-probe --smoke | /bin/r20-probe --bench"
    echo "           /bin/r20-wl-compositor --self-test | poweroff"
    echo "============================================================"
    echo "R20_INTERACTIVE_SHELL"
    exec /bin/sh
fi

if [ "$MODE" = "gui" ]; then
    echo "============================================================"
    echo " R20 Pure-Rust OS — Wayland Desktop GUI Mode"
    echo "============================================================"
    export XDG_RUNTIME_DIR=/tmp
    if [ -x /bin/r20-wl-compositor ]; then
        echo "[init] launching /bin/r20-wl-compositor --self-test on VirtIO-GPU..."
        /bin/r20-wl-compositor --self-test
        echo "[init] Wayland desktop scanout preserved on VirtIO-GPU."
    else
        echo "[WARN] /bin/r20-wl-compositor not present in initramfs"
    fi
    echo "------------------------------------------------------------"
    echo " Tips: run '/bin/r20-wl-compositor --self-test' to re-render,"
    echo "       '/bin/r20-probe --smoke' for 15-suite self-test,"
    echo "       or 'poweroff' to shut down cleanly."
    echo "------------------------------------------------------------"
    echo "R20_INTERACTIVE_SHELL"
    exec /bin/sh
fi

FAIL=0
pass() { echo "[PASS] $1"; }
fail() { echo "[FAIL] $1"; FAIL=$((FAIL + 1)); }

# 1. echo self-check
ECHO_OUT="$(echo "r20_echo_ok")"
if [ "$ECHO_OUT" = "r20_echo_ok" ]; then
    pass "busybox echo"
else
    fail "busybox echo (got: $ECHO_OUT)"
fi

# 2. pipe self-check
PIPE_CNT="$(printf "alpha\\nr20_pipe_ok\\nomega\\n" | grep "r20_pipe_ok" | wc -l)"
PIPE_CNT="$(echo "$PIPE_CNT" | tr -d ' \\t')"
if [ "$PIPE_CNT" = "1" ]; then
    pass "busybox pipe (printf|grep|wc)"
else
    fail "busybox pipe (expected 1, got: $PIPE_CNT)"
fi

# 3. fork/exec & exit-status self-check
UNAME_OUT="$(uname -a 2>/dev/null || true)"
if true && ! false && [ -n "$UNAME_OUT" ]; then
    pass "fork/exec/subshell ($UNAME_OUT)"
else
    fail "fork/exec/subshell"
fi

# 4. /tmp file ops (touch, cp, mv, cat, rm)
TMPF="/tmp/r20_init_check.txt"
TMPF2="/tmp/r20_init_check2.txt"
echo "r20_tmp_payload" > "$TMPF"
cp "$TMPF" "$TMPF2"
mv "$TMPF2" "${TMPF}.moved"
TMP_GOT="$(cat "${TMPF}.moved" 2>/dev/null || true)"
rm -f "$TMPF" "${TMPF}.moved"
if [ "$TMP_GOT" = "r20_tmp_payload" ]; then
    pass "/tmp file operations"
else
    fail "/tmp file operations (got: $TMP_GOT)"
fi

# 5. /proc self-check
if [ -d /proc ] && ( [ -r /proc/cmdline ] || [ -r /proc/uptime ] || [ -r /proc/meminfo ] || [ -d /proc/self ] ); then
    pass "/proc filesystem"
else
    if [ "$MODE" = "bringup" ]; then
        echo "[SKIP] /proc not mounted yet in bringup mode"
    else
        fail "/proc filesystem missing expected entries"
    fi
fi

# 6. /dev self-check
if [ -c /dev/null ] || [ -e /dev/null ]; then
    echo "discard" > /dev/null 2>/dev/null
    if [ $? -eq 0 ]; then
        pass "/dev/null write"
    else
        fail "/dev/null write failed"
    fi
else
    if [ "$MODE" = "bringup" ]; then
        echo "[SKIP] /dev/null absent in bringup mode"
    else
        fail "/dev/null missing"
    fi
fi

if [ -e /dev/zero ]; then
    ZERO_BYTES="$(dd if=/dev/zero bs=16 count=1 2>/dev/null | wc -c | tr -d ' \\t')"
    if [ "$ZERO_BYTES" = "16" ]; then
        pass "/dev/zero read (16B)"
    else
        fail "/dev/zero read (expected 16B, got: $ZERO_BYTES)"
    fi
fi

# 7. /mnt/ext4 and /mnt/fat32 checks (auto-mount /dev/vda and /dev/vdb if present)
if [ ! -f /mnt/ext4/hello.txt ] && [ -e /dev/vda ]; then
    mount -t ext4 /dev/vda /mnt/ext4 2>/dev/null || mount /dev/vda /mnt/ext4 2>/dev/null || true
fi
if [ ! -f /mnt/fat32/HELLO.TXT ] && [ ! -f /mnt/fat32/hello.txt ] && [ -e /dev/vdb ]; then
    mount -t vfat /dev/vdb /mnt/fat32 2>/dev/null || mount -t fat32 /dev/vdb /mnt/fat32 2>/dev/null || mount /dev/vdb /mnt/fat32 2>/dev/null || true
fi

if [ "$REQUIRE_DISKS" = "1" ] || [ -f /mnt/ext4/hello.txt ]; then
    EXT4_HELLO="$(cat /mnt/ext4/hello.txt 2>/dev/null || true)"
    EXT4_NESTED="$(cat /mnt/ext4/dir/nested.txt 2>/dev/null || true)"
    EXT4_LARGE_SZ="$(wc -c < /mnt/ext4/large.bin 2>/dev/null | tr -d ' \\t' || true)"
    if [ "$EXT4_HELLO" = "Hello from R20 ext4!" ] && [ "$EXT4_NESTED" = "nested ext4 ok" ] && [ "$EXT4_LARGE_SZ" = "65536" ]; then
        pass "/mnt/ext4 read check (hello.txt, dir/nested.txt, large.bin=65536B)"
    else
        fail "/mnt/ext4 check (hello='$EXT4_HELLO' nested='$EXT4_NESTED' large='$EXT4_LARGE_SZ')"
    fi
else
    echo "[SKIP] /mnt/ext4 not attached"
fi

FAT_HELLO_PATH=""
if [ -f /mnt/fat32/HELLO.TXT ]; then
    FAT_HELLO_PATH="/mnt/fat32/HELLO.TXT"
elif [ -f /mnt/fat32/hello.txt ]; then
    FAT_HELLO_PATH="/mnt/fat32/hello.txt"
fi
FAT_LFN_PATH=""
if [ -f /mnt/fat32/LONGFILENAME.TXT ]; then
    FAT_LFN_PATH="/mnt/fat32/LONGFILENAME.TXT"
elif [ -f /mnt/fat32/longfilename.txt ]; then
    FAT_LFN_PATH="/mnt/fat32/longfilename.txt"
fi

if [ "$REQUIRE_DISKS" = "1" ] || [ -n "$FAT_HELLO_PATH" ]; then
    FAT_HELLO="$(cat "$FAT_HELLO_PATH" 2>/dev/null || true)"
    FAT_LFN="$(cat "$FAT_LFN_PATH" 2>/dev/null || true)"
    if [ -n "$FAT_HELLO" ] && [ -n "$FAT_LFN" ]; then
        pass "/mnt/fat32 read check (HELLO.TXT + LONGFILENAME.TXT)"
    else
        fail "/mnt/fat32 check (hello='$FAT_HELLO' lfn='$FAT_LFN')"
    fi
else
    echo "[SKIP] /mnt/fat32 not attached"
fi

# 8. Optional dynamic ELF (PT_INTERP /lib/r20-ld.so -> /bin/r20-dyn-hello)
if [ "$MODE" != "bench" ]; then
    if [ -x /bin/r20-dyn-hello ]; then
        echo "[init] running /bin/r20-dyn-hello (PT_INTERP dynamic ELF)"
        DYN_OUT="$(/bin/r20-dyn-hello 2>&1)"
        DYN_RC=$?
        [ -n "$DYN_OUT" ] && echo "$DYN_OUT"
        if [ "$DYN_RC" -eq 0 ] && echo "$DYN_OUT" | grep -q "R20_DYN_ELF_OK"; then
            pass "dynamic ELF (/bin/r20-dyn-hello via /lib/r20-ld.so)"
        else
            fail "dynamic ELF (/bin/r20-dyn-hello rc=$DYN_RC)"
        fi
    elif [ "$REQUIRE_DYN" = "1" ]; then
        fail "/bin/r20-dyn-hello missing (required by r20.dyn=1)"
    fi
fi

# 9. Optional /bin/r20-probe execution
if [ -x /bin/r20-probe ]; then
    if [ "$MODE" = "bench" ]; then
        echo "[init] running /bin/r20-probe --bench"
        if /bin/r20-probe --bench; then
            pass "r20-probe --bench"
        else
            fail "r20-probe --bench exited non-zero"
        fi
    else
        echo "[init] running /bin/r20-probe --smoke"
        if /bin/r20-probe --smoke; then
            pass "r20-probe --smoke"
        else
            fail "r20-probe --smoke exited non-zero"
        fi
    fi
else
    if [ "$REQUIRE_PROBE" = "1" ] || [ "$MODE" = "bench" ]; then
        fail "/bin/r20-probe missing (required for mode=$MODE)"
    else
        echo "[SKIP] /bin/r20-probe not present in initramfs"
    fi
fi

# 10. Optional Wayland wire-protocol compositor + client self-test (smoke mode)
if [ "$MODE" = "smoke" ]; then
    if [ -x /bin/r20-wl-compositor ]; then
        echo "[init] running /bin/r20-wl-compositor --self-test"
        export XDG_RUNTIME_DIR=/tmp
        /bin/r20-wl-compositor --self-test > /tmp/r20_wl.out 2>&1
        WL_RC=$?
        cat /tmp/r20_wl.out 2>/dev/null || true
        if [ "$WL_RC" -eq 0 ] && grep -q "R20_WAYLAND_DESKTOP_OK" /tmp/r20_wl.out; then
            pass "wayland desktop (/bin/r20-wl-compositor + /bin/r20-wl-client)"
        else
            fail "wayland desktop (/bin/r20-wl-compositor rc=$WL_RC)"
        fi
        rm -f /tmp/r20_wl.out
    elif [ "$REQUIRE_WAYLAND" = "1" ]; then
        fail "/bin/r20-wl-compositor missing (required by r20.wayland=1)"
    fi
fi

if [ "$FAIL" -eq 0 ]; then
    echo "R20_ALL_TESTS_PASSED"
else
    echo "R20_TESTS_FAILED count=$FAIL"
fi

sync 2>/dev/null || true
poweroff -f 2>/dev/null || poweroff 2>/dev/null || halt -f 2>/dev/null || true
sleep 1 2>/dev/null || true
"""


class NewcCpioWriter:
    """Deterministic SVR4 newc (070701) cpio archive builder."""

    MAGIC = b"070701"

    def __init__(self) -> None:
        self._chunks: list[bytes] = []
        self._ino = 1
        self._seen: set[str] = set()

    @staticmethod
    def _pad4(length: int) -> bytes:
        rem = length & 3
        return b"" if rem == 0 else b"\x00" * (4 - rem)

    @staticmethod
    def _clean_name(path: str) -> str:
        clean = path.lstrip("/")
        if not clean:
            raise ValueError("empty cpio entry path")
        return clean

    def _emit_entry(
        self,
        name: str,
        mode: int,
        data: bytes = b"",
        nlink: int = 1,
        ino: int | None = None,
        rdevmajor: int = 0,
        rdevminor: int = 0,
    ) -> None:
        name_bytes = name.encode("utf-8") + b"\x00"
        namesize = len(name_bytes)
        filesize = len(data)
        entry_ino = self._ino if ino is None else ino
        if ino is None:
            self._ino += 1

        header = (
            self.MAGIC
            + f"{entry_ino:08x}".encode("ascii")
            + f"{mode:08x}".encode("ascii")
            + b"00000000"  # uid
            + b"00000000"  # gid
            + f"{nlink:08x}".encode("ascii")
            + b"00000000"  # mtime (deterministic)
            + f"{filesize:08x}".encode("ascii")
            + b"00000000"  # devmajor
            + b"00000000"  # devminor
            + f"{rdevmajor:08x}".encode("ascii")
            + f"{rdevminor:08x}".encode("ascii")
            + f"{namesize:08x}".encode("ascii")
            + b"00000000"  # check (0 for 070701)
        )
        assert len(header) == 110

        self._chunks.append(header)
        self._chunks.append(name_bytes)
        self._chunks.append(self._pad4(110 + namesize))
        if filesize:
            self._chunks.append(data)
            self._chunks.append(self._pad4(filesize))

    def add_dir(self, path: str, mode: int = 0o755) -> None:
        clean = self._clean_name(path)
        if clean in self._seen:
            return
        self._seen.add(clean)
        self._emit_entry(clean, stat.S_IFDIR | (mode & 0o7777), nlink=2)

    def add_file(self, path: str, data: bytes, mode: int = 0o644) -> None:
        clean = self._clean_name(path)
        if clean in self._seen:
            raise ValueError(f"duplicate cpio entry: {clean}")
        self._seen.add(clean)
        self._emit_entry(clean, stat.S_IFREG | (mode & 0o7777), data=data, nlink=1)

    def add_symlink(self, path: str, target: str) -> None:
        clean = self._clean_name(path)
        if clean in self._seen:
            raise ValueError(f"duplicate cpio entry: {clean}")
        self._seen.add(clean)
        # POSIX/SVR4 cpio stores symlink target bytes without trailing NUL.
        self._emit_entry(
            clean,
            stat.S_IFLNK | 0o777,
            data=target.encode("utf-8"),
            nlink=1,
        )

    def add_chardev(self, path: str, major: int, minor: int, mode: int = 0o666) -> None:
        clean = self._clean_name(path)
        if clean in self._seen:
            return
        self._seen.add(clean)
        self._emit_entry(
            clean,
            stat.S_IFCHR | (mode & 0o7777),
            nlink=1,
            rdevmajor=major,
            rdevminor=minor,
        )

    def finalize(self) -> bytes:
        self._emit_entry("TRAILER!!!", 0, data=b"", nlink=1, ino=0)
        raw = b"".join(self._chunks)
        # Pad to 512-byte block boundary (standard cpio convention).
        rem = len(raw) % 512
        if rem:
            raw += b"\x00" * (512 - rem)
        return raw


def verify_newc_cpio(path: Path) -> list[tuple[str, int, int]]:
    """Pure-Python SVR4 newc cpio parser to verify archive integrity."""
    data = path.read_bytes()
    pos = 0
    entries: list[tuple[str, int, int]] = []
    saw_trailer = False

    while pos + 110 <= len(data):
        magic = data[pos : pos + 6]
        if magic != b"070701":
            raise ValueError(
                f"{path}: invalid cpio magic at offset {pos:#x}: {magic!r}"
            )
        fields = [
            int(data[pos + 6 + i * 8 : pos + 6 + (i + 1) * 8], 16) for i in range(13)
        ]
        mode = fields[1]
        filesize = fields[6]
        namesize = fields[11]
        name_start = pos + 110
        name_end = name_start + namesize
        if name_end > len(data):
            raise ValueError(f"{path}: truncated filename at offset {pos:#x}")
        name_raw = data[name_start:name_end]
        if not name_raw.endswith(b"\x00"):
            raise ValueError(f"{path}: filename missing NUL terminator at {pos:#x}")
        name = name_raw[:-1].decode("utf-8")
        data_start = (name_end + 3) & ~3
        data_end = data_start + filesize
        if data_end > len(data):
            raise ValueError(f"{path}: truncated file data for {name!r}")
        if name == "TRAILER!!!":
            saw_trailer = True
            break
        entries.append((name, mode, filesize))
        pos = (data_end + 3) & ~3

    if not saw_trailer:
        raise ValueError(f"{path}: missing TRAILER!!! entry")
    return entries


def build_initramfs(
    arch: str,
    out_path: Path,
    busybox_path: Path,
    probe_path: Path | None = None,
    ld_path: Path | None = None,
    dyn_path: Path | None = None,
    wl_compositor_path: Path | None = None,
    wl_client_path: Path | None = None,
    extra_files: Iterable[tuple[str, Path, int]] = (),
) -> Path:
    if not busybox_path.is_file():
        raise FileNotFoundError(f"busybox binary not found for {arch}: {busybox_path}")

    cpio = NewcCpioWriter()

    # Standard root filesystem directories
    for d, mode in (
        ("bin", 0o755),
        ("sbin", 0o755),
        ("lib", 0o755),
        ("dev", 0o755),
        ("etc", 0o755),
        ("proc", 0o755),
        ("sys", 0o755),
        ("tmp", 0o1777),
        ("mnt", 0o755),
        ("mnt/ext4", 0o755),
        ("mnt/fat32", 0o755),
        ("root", 0o700),
        ("var", 0o755),
        ("var/tmp", 0o1777),
        ("usr", 0o755),
        ("usr/bin", 0o755),
        ("usr/sbin", 0o755),
    ):
        cpio.add_dir(d, mode)

    # /bin/busybox
    busybox_bytes = busybox_path.read_bytes()
    cpio.add_file("bin/busybox", busybox_bytes, mode=0o755)

    # Standard busybox symlinks
    for applet in sorted(set(BIN_SYMLINKS)):
        cpio.add_symlink(f"bin/{applet}", "/bin/busybox")
    for applet in sorted(set(SBIN_SYMLINKS)):
        cpio.add_symlink(f"sbin/{applet}", "/bin/busybox")

    # Optional r20-probe binary
    included_probe = False
    if probe_path is not None and probe_path.is_file():
        cpio.add_file("bin/r20-probe", probe_path.read_bytes(), mode=0o755)
        included_probe = True

    # Optional PT_INTERP dynamic linker (/lib/r20-ld.so) and test binary (/bin/r20-dyn-hello)
    included_ld = False
    if ld_path is not None and ld_path.is_file():
        cpio.add_file("lib/r20-ld.so", ld_path.read_bytes(), mode=0o755)
        included_ld = True

    included_dyn = False
    if dyn_path is not None and dyn_path.is_file():
        cpio.add_file("bin/r20-dyn-hello", dyn_path.read_bytes(), mode=0o755)
        included_dyn = True

    # Optional Wayland wire-protocol compositor & client binaries
    included_wl_comp = False
    if wl_compositor_path is not None and wl_compositor_path.is_file():
        cpio.add_file("bin/r20-wl-compositor", wl_compositor_path.read_bytes(), mode=0o755)
        included_wl_comp = True

    included_wl_client = False
    if wl_client_path is not None and wl_client_path.is_file():
        cpio.add_file("bin/r20-wl-client", wl_client_path.read_bytes(), mode=0o755)
        included_wl_client = True

    # Minimal /etc files
    cpio.add_file("etc/passwd", b"root:x:0:0:root:/root:/bin/sh\n", mode=0o644)
    cpio.add_file("etc/group", b"root:x:0:\n", mode=0o644)
    cpio.add_file("etc/hostname", b"r20\n", mode=0o644)
    cpio.add_file("etc/hosts", b"127.0.0.1 localhost r20\n::1 localhost\n", mode=0o644)
    cpio.add_file("etc/resolv.conf", b"nameserver 10.0.2.3\n", mode=0o644)
    cpio.add_file(
        "etc/profile",
        b"export PATH=/bin:/sbin:/usr/bin:/usr/sbin\nexport HOME=/root\n",
        mode=0o644,
    )

    # Extra user-specified files (dst_path, src_path, mode)
    for dst, src, mode in extra_files:
        if not src.is_file():
            raise FileNotFoundError(f"extra file not found: {src}")
        cpio.add_file(dst, src.read_bytes(), mode=mode)

    # /init shell script
    cpio.add_file("init", INIT_SCRIPT.encode("utf-8"), mode=0o755)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    archive_bytes = cpio.finalize()
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(archive_bytes)
    os.replace(tmp_path, out_path)

    entries = verify_newc_cpio(out_path)
    probe_note = "yes" if included_probe else "no"
    ld_note = "yes" if included_ld else "no"
    dyn_note = "yes" if included_dyn else "no"
    wl_note = (
        "yes"
        if (included_wl_comp and included_wl_client)
        else ("partial" if (included_wl_comp or included_wl_client) else "no")
    )
    print(
        f"[mk_initramfs] {arch:12s} -> {out_path} "
        f"({len(archive_bytes):,} bytes, {len(entries)} entries, "
        f"probe={probe_note}, ld={ld_note}, dyn={dyn_note}, wl={wl_note})"
    )
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build SVR4 newc cpio initramfs images for R20."
    )
    ap.add_argument(
        "--arch",
        default="all",
        help="Target arch (x86_64, aarch64, riscv64, loongarch64, comma list, or 'all').",
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Output build directory (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument(
        "--busybox-root",
        type=Path,
        default=None,
        help=(
            "Directory containing <arch>/busybox "
            f"(default: $R20_BUSYBOX_ROOT, {DEFAULT_BUSYBOX_ROOT}, or sibling A20OS/user/build)."
        ),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Explicit output path (only valid when building a single arch).",
    )
    ap.add_argument(
        "--probe",
        type=Path,
        default=None,
        help="Explicit path to r20-probe binary (defaults to <build-dir>/r20-probe-<arch>).",
    )
    ap.add_argument(
        "--ld",
        type=Path,
        default=None,
        help="Explicit path to PT_INTERP dynamic linker (defaults to <build-dir>/r20-ld-<arch>).",
    )
    ap.add_argument(
        "--dyn",
        type=Path,
        default=None,
        help="Explicit path to dynamic ELF guest binary (defaults to <build-dir>/r20-dyn-<arch>).",
    )
    ap.add_argument(
        "--wl-compositor",
        type=Path,
        default=None,
        help="Explicit path to Wayland compositor binary (defaults to <build-dir>/r20-wl-compositor-<arch>).",
    )
    ap.add_argument(
        "--wl-client",
        type=Path,
        default=None,
        help="Explicit path to Wayland client binary (defaults to <build-dir>/r20-wl-client-<arch>).",
    )
    ap.add_argument(
        "--verify-only",
        type=Path,
        default=None,
        help="Verify an existing cpio archive instead of building.",
    )
    return ap.parse_args(argv)


def resolve_busybox_path(arch: str, explicit_root: Path | None, build_dir: Path) -> Path:
    if explicit_root is not None:
        return explicit_root / arch / "busybox"
    env_root = os.environ.get("R20_BUSYBOX_ROOT")
    if env_root:
        return Path(env_root) / arch / "busybox"
    candidates = (
        build_dir / "busybox" / arch / "busybox",
        DEFAULT_BUSYBOX_ROOT / arch / "busybox",
        R20_ROOT.parent / "A20OS" / "user" / "build" / arch / "busybox",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_only is not None:
        entries = verify_newc_cpio(args.verify_only)
        print(f"OK: {args.verify_only} ({len(entries)} entries)")
        return 0

    if args.arch == "all":
        arches = list(ARCHES)
    else:
        arches = [a.strip() for a in args.arch.split(",") if a.strip()]
        for a in arches:
            if a not in ARCHES:
                print(f"ERROR: unsupported arch {a!r} (valid: {', '.join(ARCHES)})", file=sys.stderr)
                return 2

    if args.out is not None and len(arches) != 1:
        print("ERROR: --out can only be used with a single --arch", file=sys.stderr)
        return 2

    for arch in arches:
        out_path = args.out or (args.build_dir / f"initramfs-{arch}.cpio")
        busybox_path = resolve_busybox_path(arch, args.busybox_root, args.build_dir)
        probe_path = args.probe or (args.build_dir / f"r20-probe-{arch}")
        ld_path = args.ld or (args.build_dir / f"r20-ld-{arch}")
        dyn_path = args.dyn or (args.build_dir / f"r20-dyn-{arch}")
        wl_comp_path = args.wl_compositor or (args.build_dir / f"r20-wl-compositor-{arch}")
        wl_client_path = args.wl_client or (args.build_dir / f"r20-wl-client-{arch}")
        build_initramfs(
            arch,
            out_path,
            busybox_path,
            probe_path=probe_path,
            ld_path=ld_path,
            dyn_path=dyn_path,
            wl_compositor_path=wl_comp_path,
            wl_client_path=wl_client_path,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
