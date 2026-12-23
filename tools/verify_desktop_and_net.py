#!/usr/bin/env python3
"""End-to-end Layer 3 + Layer 4 verification harness for R20 Desktop & SLIRP Networking.

Runs a live x86_64 KVM QEMU guest booting directly from a writable (non-snapshot) copy of
`r20/build/desktop-x86_64.img` (Debian 13 trixie / glibc 2.41) and verifies:
  1. Real 4 MiB host HTTP download over QEMU SLIRP (`10.0.2.2`) with exact SHA256 match.
  2. Real outbound HTTPS (`curl`) + `apt-get update` + `r20-pkg install` local `.deb` (`hello`).
  3. Real `seatd` + `labwc` (wlroots 0.18) + `yambar` + `foot` (live `/dev/pts/N`) +
     `galculator` (GTK3 Wayland) + `XWayland` (`xdpyinfo` + `xclock`) + `firefox-esr`.
  4. QMP `screendump` PPM -> PNG capture & pixel diversity check (top bar, wallpaper, windows).
  5. Live QMP absolute pointer move/click (`virtio-tablet-pci`) + `Alt+Return` keyboard shortcut
     (`virtio-keyboard-pci`), verifying `labwc` spawns a 2nd `foot` window, executes `ls`, runs
     Firefox ESR SpiderMonkey JS + live HTTPS, and visibly updates framebuffer pixels.
  6. Clean `sync && poweroff -f` followed by host `e2fsck -fn` CLEAN check and `debugfs` verification
     of persisted `/var/log/r20-desktop-smoke.txt` and `/usr/bin/hello` on the writable ext4 image.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import re
import shutil
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent


def ppm_to_rgb(ppm_path: Path) -> tuple[int, int, bytes]:
    raw = ppm_path.read_bytes()
    assert raw.startswith(b"P6"), f"expected P6 PPM, got {raw[:16]!r}"
    i = 2
    tokens: list[bytes] = []
    while len(tokens) < 3:
        while i < len(raw) and raw[i] in b" \t\r\n":
            i += 1
        if raw[i : i + 1] == b"#":
            while i < len(raw) and raw[i] != ord("\n"):
                i += 1
            continue
        start = i
        while i < len(raw) and raw[i] not in b" \t\r\n":
            i += 1
        tokens.append(raw[start:i])
    i += 1  # single whitespace byte after maxval
    w, h, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    assert maxval == 255, f"unexpected maxval={maxval}"
    rgb = raw[i : i + w * h * 3]
    assert len(rgb) == w * h * 3, f"truncated PPM: got {len(rgb)} bytes for {w}x{h}"
    return w, h, rgb


def write_png(png_path: Path, w: int, h: int, rgb: bytes) -> None:
    rows = bytearray()
    stride = w * 3
    for y in range(h):
        rows.append(0)
        rows.extend(rgb[y * stride : (y + 1) * stride])

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 6))
        + chunk(b"IEND", b"")
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(png)


def analyze_frame(w: int, h: int, rgb: bytes) -> dict[str, float | int]:
    total = w * h
    non_black = 0
    colors: set[tuple[int, int, int]] = set()
    top_bar_colors: set[tuple[int, int, int]] = set()
    stride = w * 3
    # Sample every 2nd pixel for speed (~256k pixels)
    sampled = 0
    for y in range(0, h, 2):
        row_off = y * stride
        for x in range(0, w, 2):
            off = row_off + x * 3
            px = (rgb[off], rgb[off + 1], rgb[off + 2])
            sampled += 1
            if px != (0, 0, 0):
                non_black += 1
            if len(colors) < 50000:
                colors.add(px)
            if y < 28 and len(top_bar_colors) < 5000:
                top_bar_colors.add(px)
    return {
        "width": w,
        "height": h,
        "total_pixels": total,
        "non_black_pct": round(100.0 * non_black / max(sampled, 1), 2),
        "distinct_colors": len(colors),
        "topbar_distinct_colors": len(top_bar_colors),
    }


def diff_frames(rgb1: bytes, rgb2: bytes) -> int:
    assert len(rgb1) == len(rgb2)
    changed = 0
    # Compare every 4th pixel for speed
    for i in range(0, len(rgb1), 12):
        if rgb1[i : i + 3] != rgb2[i : i + 3]:
            changed += 1
    return changed * 4


class QmpClient:
    def __init__(self, sock_path: str, timeout: float = 15.0) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.sock.connect(sock_path)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        self.buf = b""
        greeting = self._recv_json()
        assert "QMP" in greeting, f"unexpected QMP greeting: {greeting}"
        resp = self.cmd("qmp_capabilities")
        assert "return" in resp, f"qmp_capabilities failed: {resp}"

    def _recv_json(self) -> dict:
        while b"\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("QMP closed")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def cmd(self, execute: str, arguments: dict | None = None) -> dict:
        payload: dict = {"execute": execute}
        if arguments is not None:
            payload["arguments"] = arguments
        self.sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        while True:
            msg = self._recv_json()
            if "return" in msg or "error" in msg:
                return msg

    def close(self) -> None:
        self.sock.close()


def start_payload_server(payload: bytes) -> tuple[socketserver.TCPServer, int, list[str]]:
    js_hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/js-ping"):
                js_hits.append(self.path)
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/js-test.html"):
                html = (
                    "<!doctype html><html><head><meta charset='utf-8'>"
                    "<title>R20 Firefox 1080p JS Test</title>"
                    "<style>body{background:#0b1220;color:#e2e8f0;font-family:sans-serif;padding:48px;}"
                    "h1{color:#38bdf8;font-size:44px;}"
                    ".card{background:#1e293b;border:2px solid #38bdf8;border-radius:14px;padding:28px;font-size:26px;}"
                    ".ok{color:#4ade80;font-weight:bold;font-size:32px;}</style></head><body>"
                    "<h1>R20 Pure-Rust OS — Firefox ESR on Debian 13 Wayland 1080p</h1>"
                    "<div class='card'><div id='status' class='ok'>WAITING FOR JS...</div>"
                    "<div id='info'></div></div><script>"
                    "const sum=[10,20,30,40].reduce((a,b)=>a+b,0);"
                    "document.getElementById('status').textContent='SPIDERMONKEY JS OK! sum='+sum+' ('+window.innerWidth+'x'+window.innerHeight+')';"
                    "document.getElementById('info').textContent=navigator.userAgent;"
                    "fetch('/js-ping?sum='+sum+'&w='+window.innerWidth+'&h='+window.innerHeight).catch(()=>{});"
                    "</script></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    class ReusableServer(socketserver.TCPServer):
        allow_reuse_address = True

    srv = ReusableServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, js_hits


SHIFT_MAP = {
    ":": "semicolon", "&": "7", ">": "dot", "_": "minus", "!": "1",
    "?": "slash", "+": "equal", "|": "backslash", "$": "4", "*": "8",
    "(": "9", ")": "0", '"': "apostrophe", "<": "comma",
}
PLAIN_MAP = {
    " ": "spc", ".": "dot", "-": "minus", "/": "slash", "=": "equal",
    "\n": "ret", ";": "semicolon", ",": "comma", "'": "apostrophe",
}


def qmp_type_text(qmp: QmpClient, text: str, hold_ms: int = 2) -> None:
    for ch in text:
        if ch in PLAIN_MAP:
            keys = [PLAIN_MAP[ch]]
        elif ch in SHIFT_MAP:
            keys = ["shift", SHIFT_MAP[ch]]
        elif "A" <= ch <= "Z":
            keys = ["shift", ch.lower()]
        else:
            keys = [ch]
        qmp.cmd(
            "send-key",
            {"keys": [{"type": "qcode", "data": k} for k in keys], "hold-time": hold_ms},
        )
        time.sleep(0.012)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--screenshot",
        default=str(R20_ROOT / "build" / "r20_labwc_desktop.png"),
        help="Output PNG path for initial desktop screenshot",
    )
    ap.add_argument(
        "--screenshot-after-input",
        default=str(R20_ROOT / "build" / "r20_labwc_after_input.png"),
        help="Output PNG path after live QMP input injection",
    )
    ap.add_argument(
        "--screenshot-firefox-js",
        default=str(R20_ROOT / "build" / "r20_firefox_js.png"),
        help="Output PNG path for Firefox ESR SpiderMonkey JS test page",
    )
    ap.add_argument(
        "--screenshot-firefox-https",
        default=str(R20_ROOT / "build" / "r20_firefox_https.png"),
        help="Output PNG path for Firefox ESR live HTTPS example.com page",
    )
    ap.add_argument("--hold", type=int, default=26, help="Desktop hold seconds for QMP capture + input + Firefox")
    ap.add_argument("--timeout", type=int, default=120, help="Overall QEMU timeout seconds")
    args = ap.parse_args()

    kernel = R20_ROOT / "build" / "r20-x86_64.elf"
    initrd = R20_ROOT / "build" / "initramfs-x86_64.cpio"
    src_img = R20_ROOT / "build" / "desktop-x86_64.img"
    for p in (kernel, initrd, src_img):
        if not p.exists():
            print(f"[verify] ERROR: missing {p}", file=sys.stderr)
            return 2

    # 1. Generate deterministic 4 MiB payload + local HTTP server reachable via SLIRP 10.0.2.2
    payload_4m = bytes(((i * 131 + (i >> 8) * 17) & 0xFF) for i in range(4 * 1024 * 1024))
    expected_sha256 = hashlib.sha256(payload_4m).hexdigest()
    srv, http_port, js_hits = start_payload_server(payload_4m)
    print(f"[verify] 4 MiB host HTTP server listening on 127.0.0.1:{http_port} (sha256={expected_sha256[:16]}...)")

    with tempfile.TemporaryDirectory(prefix="r20-desktop-verify-") as tmpdir:
        tmp = Path(tmpdir)
        rw_img = tmp / "desktop-rw.img"
        qmp_sock = tmp / "qmp.sock"
        serial_log = tmp / "serial.log"
        ppm1 = tmp / "frame1.ppm"
        ppm2 = tmp / "frame2.ppm"
        ppm3 = tmp / "frame3.ppm"
        ppm4 = tmp / "frame4.ppm"

        shutil.copy2(src_img, rw_img)

        append = (
            f"r20.mode=desktop-smoke root=/dev/vda r20.disks=1 r20.net=1 r20.gpu=1 "
            f"r20.desktop_hold={args.hold} "
            f"r20.host_http=http://10.0.2.2:{http_port}/payload4m.bin "
            f"r20.expect_input=1"
        )
        cmd = [
            "qemu-system-x86_64",
            "-machine", "q35",
            "-enable-kvm",
            "-cpu", "host",
            "-m", "8G",
            "-smp", "4",
            "-no-reboot",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
            "-display", "none",
            "-serial", f"file:{serial_log}",
            "-qmp", f"unix:{qmp_sock},server=on,wait=off",
            "-vga", "none",
            "-kernel", str(kernel),
            "-initrd", str(initrd),
            "-append", append,
            # Real WRITABLE ext4 root (NO snapshot=on!) to test post-shutdown e2fsck -fn
            "-drive", f"file={rw_img},if=none,format=raw,id=blk0",
            "-device", "virtio-blk-pci,drive=blk0,num-queues=4",
            "-netdev", "user,id=net0",
            "-device", "virtio-net-pci,netdev=net0,mq=on,vectors=10",
            "-device", "virtio-gpu-pci,xres=1920,yres=1080",
            "-device", "virtio-keyboard-pci",
            "-device", "virtio-tablet-pci",
        ]

        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        qmp: QmpClient | None = None
        try:
            qmp = QmpClient(str(qmp_sock), timeout=15.0)
            # Wait until guest reports all desktop windows are visible on screen
            deadline = t0 + args.timeout
            visible = False
            while time.monotonic() < deadline:
                if serial_log.exists():
                    txt = serial_log.read_text(errors="replace")
                    if "R20_DESKTOP_WINDOWS_VISIBLE" in txt:
                        visible = True
                        break
                if proc.poll() is not None:
                    break
                time.sleep(0.2)

            if not visible:
                print("[verify] ERROR: guest did not reach R20_DESKTOP_WINDOWS_VISIBLE", file=sys.stderr)
                if serial_log.exists():
                    print(serial_log.read_text(errors="replace"))
                return 1

            # Give apps 0.8s to finish initial frame commit, then capture Screenshot #1
            time.sleep(0.8)
            r1 = qmp.cmd("screendump", {"filename": str(ppm1)})
            assert "return" in r1, f"screendump #1 failed: {r1}"
            w1, h1, rgb1 = ppm_to_rgb(ppm1)
            stats1 = analyze_frame(w1, h1, rgb1)
            write_png(Path(args.screenshot), w1, h1, rgb1)
            print(f"[verify] Screenshot #1 saved -> {args.screenshot} | stats={stats1}")

            # Inject live VirtIO-Tablet absolute pointer move + click AND VirtIO-Keyboard Alt+Return!
            qmp.cmd(
                "input-send-event",
                {
                    "events": [
                        {"type": "abs", "data": {"axis": "x", "value": 18000}},
                        {"type": "abs", "data": {"axis": "y", "value": 14000}},
                    ]
                },
            )
            time.sleep(0.15)
            qmp.cmd(
                "input-send-event",
                {"events": [{"type": "btn", "data": {"down": True, "button": "left"}}]},
            )
            time.sleep(0.08)
            qmp.cmd(
                "input-send-event",
                {"events": [{"type": "btn", "data": {"down": False, "button": "left"}}]},
            )
            time.sleep(0.2)
            # Press Alt+Return (labwc rc.xml launches a new `foot` terminal window!)
            qmp.cmd(
                "input-send-event",
                {"events": [{"type": "key", "data": {"down": True, "key": {"type": "qcode", "data": "alt"}}}]},
            )
            time.sleep(0.06)
            qmp.cmd(
                "input-send-event",
                {"events": [{"type": "key", "data": {"down": True, "key": {"type": "qcode", "data": "ret"}}}]},
            )
            time.sleep(0.06)
            qmp.cmd(
                "input-send-event",
                {"events": [{"type": "key", "data": {"down": False, "key": {"type": "qcode", "data": "ret"}}}]},
            )
            time.sleep(0.06)
            qmp.cmd(
                "input-send-event",
                {"events": [{"type": "key", "data": {"down": False, "key": {"type": "qcode", "data": "alt"}}}]},
            )
            print("[verify] Injected live QMP tablet move/click + Alt+Return keybind into guest")

            # Wait 1.5s for the newly spawned interactive foot window to open, type `ls`, then capture Screenshot #2
            time.sleep(1.5)
            qmp_type_text(qmp, "ls -la / && echo R20_INTERACTIVE_FOOT_LS_OK >/dev/console\n")
            time.sleep(1.2)
            r2 = qmp.cmd("screendump", {"filename": str(ppm2)})
            assert "return" in r2, f"screendump #2 failed: {r2}"
            w2, h2, rgb2 = ppm_to_rgb(ppm2)
            stats2 = analyze_frame(w2, h2, rgb2)
            changed_px = diff_frames(rgb1, rgb2)
            write_png(Path(args.screenshot_after_input), w2, h2, rgb2)
            print(
                f"[verify] Screenshot #2 saved -> {args.screenshot_after_input} | "
                f"stats={stats2} | changed_pixels_after_input={changed_px}"
            )

            # Launch real upstream Firefox ESR from interactive foot -> verify SpiderMonkey JS + live HTTPS!
            qmp_type_text(qmp, f"r20-firefox http://10.0.2.2:{http_port}/js-test.html >/tmp/ff.log 2>&1 &\n")
            ff_t0 = time.monotonic()
            while time.monotonic() - ff_t0 < 15.0:
                if js_hits:
                    break
                time.sleep(0.25)
            print(f"[verify] Firefox JS callback ({time.monotonic() - ff_t0:.1f}s): {js_hits}")
            time.sleep(1.5)
            r3 = qmp.cmd("screendump", {"filename": str(ppm3)})
            assert "return" in r3, f"screendump #3 failed: {r3}"
            w3, h3, rgb3 = ppm_to_rgb(ppm3)
            write_png(Path(args.screenshot_firefox_js), w3, h3, rgb3)
            print(f"[verify] Screenshot #3 (Firefox JS) saved -> {args.screenshot_firefox_js} ({w3}x{h3})")

            # Navigate Firefox via Ctrl+L to real external HTTPS https://example.com
            qmp.cmd(
                "send-key",
                {"keys": [{"type": "qcode", "data": "ctrl"}, {"type": "qcode", "data": "l"}], "hold-time": 12},
            )
            time.sleep(0.35)
            qmp_type_text(qmp, "https://example.com\n")
            time.sleep(5.5)
            r4 = qmp.cmd("screendump", {"filename": str(ppm4)})
            assert "return" in r4, f"screendump #4 failed: {r4}"
            w4, h4, rgb4 = ppm_to_rgb(ppm4)
            ff_diff_px = diff_frames(rgb3, rgb4)
            write_png(Path(args.screenshot_firefox_https), w4, h4, rgb4)
            print(
                f"[verify] Screenshot #4 (Firefox HTTPS) saved -> {args.screenshot_firefox_https} "
                f"({w4}x{h4}, diff_vs_js={ff_diff_px})"
            )

            # Wait for clean guest shutdown
            rem = max(5.0, deadline - time.monotonic())
            proc.wait(timeout=rem)
        finally:
            if qmp is not None:
                try:
                    qmp.close()
                except Exception:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            srv.shutdown()

        elapsed = time.monotonic() - t0
        log_text = serial_log.read_text(errors="replace") if serial_log.exists() else ""
        print("\n=== GUEST SERIAL LOG ===")
        print(log_text)
        print("=== END GUEST SERIAL LOG ===\n")

        # Verify all guest assertions
        failures: list[str] = []
        if "R20_DESKTOP_SMOKE_OK" not in log_text or "R20_ALL_TESTS_PASSED" not in log_text:
            failures.append("missing R20_DESKTOP_SMOKE_OK / R20_ALL_TESTS_PASSED")
        if f"sha256={expected_sha256}" not in log_text:
            failures.append(f"4 MiB SLIRP host HTTP sha256 mismatch (expected {expected_sha256})")
        if "live QMP Alt+Return input received by labwc" not in log_text:
            failures.append("live QMP Alt+Return input did not trigger labwc foot launch")
        if "R20_INTERACTIVE_FOOT_LS_OK" not in log_text:
            failures.append("interactive foot terminal failed to execute live `ls` command")
        if not js_hits or not any("sum=100" in h for h in js_hits):
            failures.append(f"Firefox ESR SpiderMonkey JS callback did not arrive (js_hits={js_hits})")
        if stats1["width"] != 1920 or stats1["height"] != 1080:
            failures.append(f"unexpected framebuffer size {stats1['width']}x{stats1['height']} (expected 1920x1080)")
        if stats1["non_black_pct"] < 50.0 or stats1["distinct_colors"] < 64:
            failures.append(f"screenshot #1 lacks desktop content: {stats1}")
        if changed_px < 1000:
            failures.append(f"framebuffer did not visibly change after QMP input (changed={changed_px})")
        if ff_diff_px < 5000:
            failures.append(f"Firefox HTTPS navigation did not visibly render new page (diff={ff_diff_px})")

        # Post-shutdown RW ext4 e2fsck -fn check + persisted file verification
        fsck = subprocess.run(["e2fsck", "-fn", str(rw_img)], capture_output=True, text=True)
        print(f"[verify] post-shutdown e2fsck -fn rc={fsck.returncode}: {fsck.stdout.strip()} {fsck.stderr.strip()}")
        if fsck.returncode != 0:
            failures.append(f"post-shutdown e2fsck -fn failed (rc={fsck.returncode})")

        persisted = subprocess.run(
            ["debugfs", "-R", "cat /var/log/r20-desktop-smoke.txt", str(rw_img)],
            capture_output=True,
            text=True,
        )
        persisted_txt = persisted.stdout.strip()
        print(f"[verify] persisted ext4 record: {persisted_txt!r}")
        if "R20_EXT4_PERSIST_OK fail=0" not in persisted_txt:
            failures.append(f"persisted ext4 marker missing or failed: {persisted_txt!r}")

        persisted_deb = subprocess.run(
            ["debugfs", "-R", "stat /usr/bin/hello", str(rw_img)],
            capture_output=True,
            text=True,
        )
        if "Type: regular" not in persisted_deb.stdout:
            failures.append(f"persisted .deb binary /usr/bin/hello missing on ext4 image: {persisted_deb.stdout.strip()!r}")
        else:
            print("[verify] persisted .deb binary /usr/bin/hello verified on ext4 image")

        if failures:
            print(f"[verify] FAILED ({len(failures)} issues) in {elapsed:.2f}s:", file=sys.stderr)
            for f in failures:
                print(f"  - {f}", file=sys.stderr)
            return 1

        print(f"[verify] ALL LAYER 3 + LAYER 4 CHECKS PASSED in {elapsed:.2f}s!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
