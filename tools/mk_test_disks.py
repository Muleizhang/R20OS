#!/usr/bin/env python3
"""Generate deterministic ext4 and FAT32 test disk images for R20.

Outputs:
  r20/build/ext4.img  (16 MiB, ext4, 4 KiB blocks)
    - /hello.txt       = "Hello from R20 ext4!\\n"
    - /dir/nested.txt  = "nested ext4 ok\\n"
    - /large.bin       = 64 KiB deterministic patterned data
  r20/build/fat32.img (34 MiB, FAT32)
    - /HELLO.TXT       = "Hello from R20 FAT32!\\n"
    - /LONGFILENAME.TXT = "Long filename FAT32 ok!\\n"

Zero external Python dependencies (uses host mkfs.ext4, mkfs.fat, mcopy/mdir/debugfs).
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"

EXT4_SIZE_BYTES = 16 * 1024 * 1024   # 16 MiB
FAT32_SIZE_BYTES = 34 * 1024 * 1024  # 34 MiB
LARGE_BIN_SIZE = 64 * 1024           # 64 KiB

EXT4_HELLO_CONTENT = b"Hello from R20 ext4!\n"
EXT4_NESTED_CONTENT = b"nested ext4 ok\n"
FAT32_HELLO_CONTENT = b"Hello from R20 FAT32!\n"
FAT32_LFN_CONTENT = b"Long filename FAT32 ok!\n"


def make_large_pattern(size: int = LARGE_BIN_SIZE) -> bytes:
    """Create deterministic 64 KiB patterned data (64-byte records with block index)."""
    out = bytearray(size)
    rec = 64
    for off in range(0, size, rec):
        block_idx = off // rec
        header = f"R20BLK{block_idx:04x}:".encode("ascii")
        out[off : off + len(header)] = header
        for j in range(len(header), min(rec, size - off)):
            if j == rec - 1:
                out[off + j] = ord("\n")
            else:
                out[off + j] = 0x30 + ((block_idx + j) % 64)
    return bytes(out)


def find_tool(names: tuple[str, ...]) -> str | None:
    search_dirs = [
        "/usr/sbin",
        "/sbin",
        "/usr/bin",
        "/bin",
        "/usr/local/sbin",
        "/usr/local/bin",
    ]
    for name in names:
        found = shutil.which(name)
        if found:
            return found
        for d in search_dirs:
            cand = Path(d) / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return proc


def build_ext4_image(out_path: Path, verify: bool = True) -> Path:
    mkfs_ext4 = find_tool(("mkfs.ext4", "mke2fs"))
    if not mkfs_ext4:
        raise RuntimeError("mkfs.ext4 not found on host")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_img = out_path.with_suffix(".img.tmp")

    with tempfile.TemporaryDirectory(prefix="r20-ext4-stage-") as stage_str:
        stage = Path(stage_str)
        (stage / "hello.txt").write_bytes(EXT4_HELLO_CONTENT)
        (stage / "dir").mkdir(parents=True, exist_ok=True)
        (stage / "dir" / "nested.txt").write_bytes(EXT4_NESTED_CONTENT)
        (stage / "large.bin").write_bytes(make_large_pattern())

        # Create sparse/zeroed 16 MiB image
        with open(tmp_img, "wb") as f:
            f.truncate(EXT4_SIZE_BYTES)

        # 4 KiB block size, extents enabled, deterministic UUID, populate via -d
        run_cmd(
            [
                mkfs_ext4,
                "-F",
                "-q",
                "-b",
                "4096",
                "-L",
                "R20_EXT4",
                "-U",
                "52323045-5854-4434-8000-000000000001",
                "-d",
                str(stage),
                str(tmp_img),
            ]
        )

    os.replace(tmp_img, out_path)

    if verify:
        verify_ext4_image(out_path)

    print(f"[mk_test_disks] ext4  -> {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def verify_ext4_image(img_path: Path) -> None:
    size = img_path.stat().st_size
    if size != EXT4_SIZE_BYTES:
        raise RuntimeError(f"ext4 image wrong size: {size} != {EXT4_SIZE_BYTES}")
    # Check ext4 superblock magic 0xEF53 at offset 1024 + 0x38
    with open(img_path, "rb") as f:
        f.seek(1024 + 0x38)
        magic = struct.unpack("<H", f.read(2))[0]
    if magic != 0xEF53:
        raise RuntimeError(f"ext4 image bad superblock magic: {magic:#x}")

    debugfs = find_tool(("debugfs",))
    if debugfs:
        expected = {
            "/hello.txt": EXT4_HELLO_CONTENT,
            "/dir/nested.txt": EXT4_NESTED_CONTENT,
            "/large.bin": make_large_pattern(),
        }
        with tempfile.TemporaryDirectory(prefix="r20-ext4-verify-") as vd:
            for guest_path, want in expected.items():
                out_file = Path(vd) / Path(guest_path).name
                run_cmd([debugfs, "-R", f"dump {guest_path} {out_file}", str(img_path)])
                got = out_file.read_bytes()
                if got != want:
                    raise RuntimeError(
                        f"ext4 verify mismatch for {guest_path}: "
                        f"got {len(got)}B, expected {len(want)}B"
                    )


def _fat32_lfn_checksum(short_name_11: bytes) -> int:
    chk = 0
    for b in short_name_11:
        chk = (((chk & 1) << 7) + (chk >> 1) + b) & 0xFF
    return chk


def _write_fat32_files_pure_python(
    img_path: Path, files: list[tuple[str, bytes]]
) -> None:
    """Minimal pure-Python FAT32 root-directory file writer (fallback if mcopy absent)."""
    buf = bytearray(img_path.read_bytes())
    bps, spc, rsvd, nfats = struct.unpack_from("<HBHB", buf, 11)
    fat_sz_32, _, _, root_clus = struct.unpack_from("<IHHI", buf, 36)
    fat_start = rsvd * bps
    data_start = (rsvd + nfats * fat_sz_32) * bps
    clus_bytes = bps * spc

    def clus_off(c: int) -> int:
        return data_start + (c - 2) * clus_bytes

    def set_fat(c: int, val: int) -> None:
        for fi in range(nfats):
            off = fat_start + fi * fat_sz_32 * bps + c * 4
            struct.pack_into("<I", buf, off, val & 0x0FFFFFFF)

    def get_fat(c: int) -> int:
        return struct.unpack_from("<I", buf, fat_start + c * 4)[0] & 0x0FFFFFFF

    next_free = root_clus + 1

    def alloc_chain(n_clusters: int) -> int:
        nonlocal next_free
        if n_clusters == 0:
            return 0
        chain: list[int] = []
        while len(chain) < n_clusters:
            while get_fat(next_free) != 0:
                next_free += 1
            chain.append(next_free)
            next_free += 1
        for idx, c in enumerate(chain):
            set_fat(c, chain[idx + 1] if idx + 1 < len(chain) else 0x0FFFFFFF)
        return chain[0]

    # Collect existing non-empty root directory entries
    root_off = clus_off(root_clus)
    dir_slot = 0
    while dir_slot * 32 < clus_bytes and buf[root_off + dir_slot * 32] != 0:
        dir_slot += 1

    short_counter = 1
    for name, payload in files:
        n_clus = (len(payload) + clus_bytes - 1) // clus_bytes if payload else 0
        first_clus = alloc_chain(n_clus)
        # Write payload into allocated cluster chain
        cur = first_clus
        pos = 0
        while cur and pos < len(payload):
            chunk = payload[pos : pos + clus_bytes]
            off = clus_off(cur)
            buf[off : off + len(chunk)] = chunk
            pos += len(chunk)
            nxt = get_fat(cur)
            cur = 0 if nxt >= 0x0FFFFFF8 else nxt

        # Build 8.3 short name and optional VFAT LFN entries
        stem, dot, ext = name.partition(".")
        needs_lfn = len(stem) > 8 or len(ext) > 3 or name != name.upper()
        if not needs_lfn:
            short11 = (stem.upper().ljust(8)[:8] + ext.upper().ljust(3)[:3]).encode("ascii")
        else:
            prefix = "".join(c for c in stem.upper() if c.isalnum())[:6]
            s8 = f"{prefix}~{short_counter}".ljust(8)[:8]
            short_counter += 1
            short11 = (s8 + ext.upper().ljust(3)[:3]).encode("ascii")
            chk = _fat32_lfn_checksum(short11)
            # Encode UTF-16LE LFN chunks (13 chars each) in reverse order
            chars = list(name) + ["\x00"]
            while len(chars) % 13 != 0:
                chars.append("\uffff")
            n_lfn = len(chars) // 13
            for seq in range(n_lfn, 0, -1):
                chunk13 = chars[(seq - 1) * 13 : seq * 13]
                ord_byte = seq | (0x40 if seq == n_lfn else 0)
                u16 = [ord(ch) for ch in chunk13]
                lfn_entry = bytearray(32)
                lfn_entry[0] = ord_byte
                struct.pack_into("<5H", lfn_entry, 1, *u16[0:5])
                lfn_entry[11] = 0x0F
                lfn_entry[12] = 0
                lfn_entry[13] = chk
                struct.pack_into("<6H", lfn_entry, 14, *u16[5:11])
                struct.pack_into("<H", lfn_entry, 26, 0)
                struct.pack_into("<2H", lfn_entry, 28, *u16[11:13])
                buf[root_off + dir_slot * 32 : root_off + (dir_slot + 1) * 32] = lfn_entry
                dir_slot += 1

        # 8.3 directory entry
        entry = bytearray(32)
        entry[0:11] = short11
        entry[11] = 0x20  # ATTR_ARCHIVE
        struct.pack_into("<H", entry, 20, (first_clus >> 16) & 0xFFFF)
        struct.pack_into("<H", entry, 26, first_clus & 0xFFFF)
        struct.pack_into("<I", entry, 28, len(payload))
        buf[root_off + dir_slot * 32 : root_off + (dir_slot + 1) * 32] = entry
        dir_slot += 1

    img_path.write_bytes(bytes(buf))


def build_fat32_image(out_path: Path, verify: bool = True) -> Path:
    mkfs_fat = find_tool(("mkfs.fat", "mkfs.vfat", "mkdosfs"))
    if not mkfs_fat:
        raise RuntimeError("mkfs.fat not found on host")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_img = out_path.with_suffix(".img.tmp")

    with open(tmp_img, "wb") as f:
        f.truncate(FAT32_SIZE_BYTES)

    # Deterministic volume ID + label
    run_cmd([mkfs_fat, "-F", "32", "-n", "R20FAT32", "-i", "52323031", str(tmp_img)])

    files = [
        ("HELLO.TXT", FAT32_HELLO_CONTENT),
        ("LONGFILENAME.TXT", FAT32_LFN_CONTENT),
    ]

    mcopy = find_tool(("mcopy",))
    if mcopy:
        env = dict(os.environ, MTOOLS_SKIP_CHECK="1")
        with tempfile.TemporaryDirectory(prefix="r20-fat32-stage-") as stage_str:
            stage = Path(stage_str)
            for fname, payload in files:
                src = stage / fname
                src.write_bytes(payload)
                run_cmd([mcopy, "-i", str(tmp_img), str(src), f"::/{fname}"], env=env)
    else:
        _write_fat32_files_pure_python(tmp_img, files)

    os.replace(tmp_img, out_path)

    if verify:
        verify_fat32_image(out_path)

    print(f"[mk_test_disks] fat32 -> {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def verify_fat32_image(img_path: Path) -> None:
    size = img_path.stat().st_size
    if size != FAT32_SIZE_BYTES:
        raise RuntimeError(f"fat32 image wrong size: {size} != {FAT32_SIZE_BYTES}")
    with open(img_path, "rb") as f:
        bpb = f.read(512)
    if bpb[510:512] != b"\x55\xaa":
        raise RuntimeError("fat32 image missing 0x55AA boot signature")
    if bpb[82:90] != b"FAT32   ":
        raise RuntimeError(f"fat32 image unexpected fs type: {bpb[82:90]!r}")

    mcopy = find_tool(("mcopy",))
    mdir = find_tool(("mdir",))
    env = dict(os.environ, MTOOLS_SKIP_CHECK="1")
    if mdir:
        res = run_cmd([mdir, "-i", str(img_path), "-b", "::/"], env=env)
        listing = res.stdout
        for fname in ("HELLO.TXT", "LONGFILENAME.TXT"):
            if fname not in listing:
                raise RuntimeError(f"fat32 verify: {fname} not found in mdir output:\n{listing}")
    if mcopy:
        expected = {
            "HELLO.TXT": FAT32_HELLO_CONTENT,
            "LONGFILENAME.TXT": FAT32_LFN_CONTENT,
        }
        with tempfile.TemporaryDirectory(prefix="r20-fat32-verify-") as vd:
            for fname, want in expected.items():
                dst = Path(vd) / fname
                run_cmd([mcopy, "-i", str(img_path), f"::/{fname}", str(dst)], env=env)
                got = dst.read_bytes()
                if got != want:
                    raise RuntimeError(
                        f"fat32 verify mismatch for {fname}: got {got!r}, expected {want!r}"
                    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate ext4 (16 MiB) and FAT32 (34 MiB) test disk images for R20."
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Output build directory (default: {DEFAULT_BUILD_DIR}).",
    )
    ap.add_argument("--ext4-only", action="store_true", help="Only build ext4.img.")
    ap.add_argument("--fat32-only", action="store_true", help="Only build fat32.img.")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-creation verification.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    verify = not args.no_verify
    if not args.fat32_only:
        build_ext4_image(args.build_dir / "ext4.img", verify=verify)
    if not args.ext4_only:
        build_fat32_image(args.build_dir / "fat32.img", verify=verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
