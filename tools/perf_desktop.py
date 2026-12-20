#!/usr/bin/env python3
"""Comprehensive stage-by-stage performance profiler for R20 1080p Desktop + Firefox 136.

Measures exact wall-clock timing AND `/proc/r20_perf` kernel telemetry deltas across:
  1. Disk I/O: cold & warm sequential read of /usr/lib/firefox/libxul.so
  2. Network: 16 MiB SLIRP host HTTP throughput + real external HTTPS (google.com) breakdown
  3. Firefox 136 cold startup -> local heavy 8000px rich page load (DOMContentLoaded / rAF)
  4. Firefox 136 live scrolling (30 wheel events via QMP + JS rAF FPS & scroll lag)
  5. Firefox 136 live 1080p window dragging (40 steps @ 60 Hz via QMP)
  6. Firefox 136 real external https://www.google.com/ navigation & render
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import verify_desktop_and_net as vdn  # noqa: E402


HEAVY_HTML = b"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>R20 Perf Heavy Page</title>
<style>
  body { margin: 0; font-family: sans-serif; background: #0d1117; color: #e6edf3; }
  header { position: sticky; top: 0; background: #161b22; padding: 14px 24px; border-bottom: 1px solid #30363d; z-index: 10; display: flex; justify-content: space-between; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; padding: 20px; }
  .card { background: linear-gradient(135deg, #161b22, #1f2937); border: 1px solid #30363d; border-radius: 10px; padding: 16px; min-height: 140px; box-shadow: 0 4px 12px rgba(0,0,0,0.35); }
  .card h3 { margin: 0 0 8px 0; color: #58a6ff; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; background: #238636; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div><b>R20 Heavy Scroll/Paint Benchmark</b></div>
  <div id="hud">booting...</div>
</header>
<div class="grid" id="grid"></div>
<script>
const tStart = performance.now();
const grid = document.getElementById('grid');
const frag = document.createDocumentFragment();
for (let i = 0; i < 120; i++) {
  const c = document.createElement('div');
  c.className = 'card';
  c.innerHTML = '<h3>Card #' + i + ' <span class="badge">LIVE</span></h3>'
    + '<p>Lorem ipsum dolor sit amet, consectetur adipiscing elit. R20 Pure-Rust OS Wayland 1080p performance stress block #' + i + '.</p>'
    + '<svg width="180" height="28"><rect x="0" y="4" width="' + (40 + (i*17)%130) + '" height="18" rx="4" fill="#38bdf8"/></svg>';
  frag.appendChild(c);
}
grid.appendChild(frag);
const domMs = Math.round(performance.now() - tStart);

let frames = 0;
let lastRaf = performance.now();
let rafGaps = [];
let scrollEvents = 0;
let maxScrollY = 0;

function onRaf(now) {
  frames++;
  const gap = now - lastRaf;
  if (frames > 2) rafGaps.push(Math.round(gap));
  lastRaf = now;
  document.getElementById('hud').textContent =
    'dom=' + domMs + 'ms frames=' + frames + ' scrollY=' + Math.round(window.scrollY) + ' ev=' + scrollEvents;
  if (frames === 3) {
    fetch('/event?kind=heavy_ready&dom_ms=' + domMs + '&w=' + window.innerWidth + '&h=' + window.innerHeight).catch(()=>{});
  }
  requestAnimationFrame(onRaf);
}
requestAnimationFrame(onRaf);

window.addEventListener('scroll', () => {
  scrollEvents++;
  if (window.scrollY > maxScrollY) maxScrollY = Math.round(window.scrollY);
}, { passive: true });

window.addEventListener('keydown', (e) => {
  if (e.key === 'F9') {
    const recent = rafGaps.slice(-40);
    const avgGap = recent.length ? Math.round(recent.reduce((a,b)=>a+b,0)/recent.length) : 0;
    const maxGap = recent.length ? Math.max(...recent) : 0;
    const fps = avgGap > 0 ? Math.round(1000 / avgGap) : 0;
    fetch('/event?kind=scroll_stats&scroll_ev=' + scrollEvents
      + '&max_y=' + maxScrollY + '&frames=' + frames
      + '&avg_gap_ms=' + avgGap + '&max_gap_ms=' + maxGap + '&fps=' + fps).catch(()=>{});
  }
});
</script>
</body>
</html>
"""


def parse_perf_text(txt: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            out[parts[0]] = int(parts[1])
    return out


def diff_perf(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    d: dict[str, int] = {}
    for k, v in b.items():
        if k in ("ticks_hz", "cpus"):
            d[k] = v
        else:
            d[k] = v - a.get(k, 0)
    return d


def format_phase_report(name: str, wall_s: float, d: dict[str, int]) -> str:
    cpus = max(d.get("cpus", 4), 1)
    wall_us = max(d.get("uptime_us", int(wall_s * 1_000_000)), 1)
    total_cpu_us = wall_us * cpus
    idle_us = d.get("idle_hlt_us", 0)
    busy_pct = max(0.0, min(100.0 * cpus, 100.0 * (total_cpu_us - idle_us) / max(wall_us, 1)))

    # Top syscall buckets by time
    buckets = [
        "read_write", "futex", "epoll_poll", "ioctl", "mm_ops", "net_io",
        "proc_clone", "fs_meta", "clock_time", "ipc_pipe_sig", "sched_yield", "other"
    ]
    sys_list = []
    for b in buckets:
        c = d.get(f"sys_{b}_cnt", 0)
        u = d.get(f"sys_{b}_us", 0)
        if c > 0 or u > 0:
            sys_list.append((u, c, b))
    sys_list.sort(reverse=True)
    top_sys = ", ".join(f"{b}:{u/1000:.1f}ms({c})" for u, c, b in sys_list[:5])

    blk_r_mb = d.get("blk_read_bytes", 0) / (1024 * 1024)
    blk_w_mb = d.get("blk_write_bytes", 0) / (1024 * 1024)
    net_rx_mb = d.get("net_rx_bytes", 0) / (1024 * 1024)
    net_tx_mb = d.get("net_tx_bytes", 0) / (1024 * 1024)
    mpx = d.get("drm_transfer_pixels", 0) / 1_000_000.0

    lines = [
        f"--- PHASE: {name} (wall={wall_s:.2f}s, guest_dt={wall_us/1e6:.2f}s, busy_cpu={busy_pct:.0f}%/{cpus*100}%) ---",
        f"  SYSCALLS: total={d.get('sys_total_cnt',0)} ({d.get('sys_total_us',0)/1000:.1f}ms) | top: {top_sys}",
        f"  MM/TLB  : pf={d.get('pf_total',0)} ({d.get('pf_us',0)/1000:.1f}ms) [anon={d.get('pf_anon',0)} file={d.get('pf_file',0)} cow={d.get('pf_cow',0)}] | tlb_shoot={d.get('tlb_shootdowns',0)} ({d.get('tlb_shootdown_us',0)/1000:.1f}ms)",
        f"  DISK/FS : blk_rd={d.get('blk_read_ops',0)} ops {blk_r_mb:.1f}MiB ({d.get('blk_read_us',0)/1000:.1f}ms) | blk_wr={d.get('blk_write_ops',0)} ops {blk_w_mb:.2f}MiB ({d.get('blk_write_us',0)/1000:.1f}ms) | flush={d.get('blk_flush_ops',0)} ({d.get('blk_flush_us',0)/1000:.1f}ms)",
        f"  EXT4    : blk_hit/miss={d.get('ext4_blk_hits',0)}/{d.get('ext4_blk_misses',0)} | mmap_hit/miss={d.get('ext4_mmap_hits',0)}/{d.get('ext4_mmap_misses',0)} | inodes={d.get('ext4_inode_reads',0)} | rd_calls={d.get('ext4_read_calls',0)} ({d.get('ext4_read_us',0)/1000:.1f}ms)",
        f"  NET     : rx={d.get('net_rx_pkts',0)} pkts {net_rx_mb:.2f}MiB | tx={d.get('net_tx_pkts',0)} pkts {net_tx_mb:.2f}MiB (wait={d.get('net_tx_wait_us',0)/1000:.1f}ms) | poll={d.get('net_poll_calls',0)} ({d.get('net_poll_us',0)/1000:.1f}ms) | retx={d.get('tcp_retransmits',0)} ooo={d.get('tcp_ooo_pkts',0)}",
        f"  GPU/INP : atomic={d.get('drm_atomic_commits',0)} [full={d.get('drm_full_flushes',0)} part={d.get('drm_partial_flushes',0)}] xfer={mpx:.1f}MPx | present={d.get('gpu_present_calls',0)} ({d.get('gpu_present_us',0)/1000:.1f}ms) | inp_ev={d.get('input_events',0)} polls={d.get('input_poll_calls',0)} ({d.get('input_poll_us',0)/1000:.1f}ms)",
        f"  SCHED/IO: csw={d.get('ctx_switches',0)} | io_wake={d.get('io_wake_calls',0)} calls -> {d.get('io_wake_tasks',0)} tasks woken | epoll_loops={d.get('epoll_loops',0)} (empty={d.get('epoll_empty_loops',0)}) | poll_loops={d.get('poll_loops',0)}",
    ]
    return "\n".join(lines)


def send_wheel(qmp: vdn.QmpClient, clicks: int) -> None:
    # Relative wheel axis via QMP input-send-event (virtio-tablet/mouse wheel)
    qmp.cmd(
        "input-send-event",
        {
            "events": [
                {"type": "rel", "data": {"axis": "wheel", "value": clicks}},
            ]
        },
    )


def send_btn(qmp: vdn.QmpClient, button: str, down: bool) -> None:
    qmp.cmd(
        "input-send-event",
        {"events": [{"type": "btn", "data": {"down": down, "button": button}}]},
    )


def send_abs(qmp: vdn.QmpClient, x_px: int, y_px: int, w: int = 1920, h: int = 1080) -> None:
    ax = max(0, min(32767, int(x_px * 32767 / max(w - 1, 1))))
    ay = max(0, min(32767, int(y_px * 32767 / max(h - 1, 1))))
    qmp.cmd(
        "input-send-event",
        {
            "events": [
                {"type": "abs", "data": {"axis": "x", "value": ax}},
                {"type": "abs", "data": {"axis": "y", "value": ay}},
            ]
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--skip-google", action="store_true")
    args = ap.parse_args()

    kernel = R20_ROOT / "build" / "r20-x86_64.elf"
    initrd = R20_ROOT / "build" / "initramfs-x86_64.cpio"
    img = R20_ROOT / "build" / "desktop-x86_64.img"
    for p in (kernel, initrd, img):
        if not p.is_file():
            print(f"[perf] missing {p}", file=sys.stderr)
            return 2

    payload_16m = bytes(((i * 131 + 17) & 0xFF) for i in range(65536)) * 256  # 16 MiB
    snaps: dict[str, dict[str, int]] = {}
    snap_times: dict[str, float] = {}
    events: list[tuple[float, str]] = []
    stage_signals: dict[str, threading.Event] = {}
    guest_metrics: dict[str, str] = {}
    lock = threading.Lock()

    def get_ev(name: str) -> threading.Event:
        with lock:
            if name not in stage_signals:
                stage_signals[name] = threading.Event()
            return stage_signals[name]

    host_go_scroll = threading.Event()
    host_go_drag = threading.Event()
    host_go_google = threading.Event()
    host_go_done = threading.Event()

    bench_script_holder: list[bytes] = [b""]

    class PerfHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/bench.sh":
                data = bench_script_holder[0]
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/payload16m.bin":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload_16m)))
                self.end_headers()
                self.wfile.write(payload_16m)
            elif self.path.startswith("/heavy.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(HEAVY_HTML)))
                self.end_headers()
                self.wfile.write(HEAVY_HTML)
            elif self.path.startswith("/event?"):
                with lock:
                    events.append((time.monotonic(), self.path))
                if "kind=heavy_ready" in self.path:
                    get_ev("heavy_ready").set()
                elif "kind=scroll_stats" in self.path:
                    guest_metrics["scroll_stats"] = self.path
                    get_ev("scroll_stats").set()
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path.startswith("/wait/"):
                gate = self.path.split("/wait/", 1)[1]
                ev = {
                    "scroll": host_go_scroll,
                    "drag": host_go_drag,
                    "google": host_go_google,
                    "done": host_go_done,
                }.get(gate)
                if ev is not None:
                    ev.wait(timeout=90.0)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"go")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen).decode("utf-8", "replace")
            if self.path.startswith("/snap/"):
                name = self.path.split("/snap/", 1)[1]
                with lock:
                    snaps[name] = parse_perf_text(body)
                    snap_times[name] = time.monotonic()
                get_ev(f"snap:{name}").set()
            elif self.path.startswith("/metric/"):
                name = self.path.split("/metric/", 1)[1]
                with lock:
                    guest_metrics[name] = body.strip()
                get_ev(f"metric:{name}").set()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer(("127.0.0.1", 0), PerfHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    bench_script = f"""#!/bin/sh
HOST="http://10.0.2.2:{port}"
snap() {{ curl -sS -X POST --data-binary @/proc/r20_perf "$HOST/snap/$1" >/dev/null; }}
metric() {{ printf '%s' "$2" | curl -sS -X POST --data-binary @- "$HOST/metric/$1" >/dev/null; }}

# Phase 1: Cold & Warm Disk Read of libxul.so
snap p0_start
T0=$(awk '{{print $1}}' /proc/uptime)
LIBXUL_SZ=$(stat -c %s /usr/lib/firefox/libxul.so 2>/dev/null || echo 0)
dd if=/usr/lib/firefox/libxul.so of=/dev/null bs=1048576 2>/tmp/dd_cold.log
T1=$(awk '{{print $1}}' /proc/uptime)
snap p1_disk_cold
metric disk_cold "sz=$LIBXUL_SZ t0=$T0 t1=$T1"

dd if=/usr/lib/firefox/libxul.so of=/dev/null bs=1048576 2>/tmp/dd_warm.log
T2=$(awk '{{print $1}}' /proc/uptime)
snap p1b_disk_warm
metric disk_warm "sz=$LIBXUL_SZ t1=$T1 t2=$T2"

# Phase 2a: 16 MiB Host HTTP throughput over SLIRP
SLIRP_OUT=$(curl -sS -o /dev/null -w 'total=%{{time_total}} speed=%{{speed_download}} size=%{{size_download}}' "$HOST/payload16m.bin")
snap p2a_net_slirp
metric net_slirp "$SLIRP_OUT"

# Phase 2b: Real external Google HTTPS via curl
GOOGLE_OUT=$(curl -sS -o /dev/null --max-time 25 -w 'code=%{{http_code}} dns=%{{time_namelookup}} conn=%{{time_connect}} tls=%{{time_appconnect}} ttfb=%{{time_starttransfer}} total=%{{time_total}} speed=%{{speed_download}} size=%{{size_download}}' https://www.google.com/ 2>&1)
metric net_google "$GOOGLE_OUT"
snap p2b_net_google

# Phase 3: Launch Firefox 136 -> heavy.html
export MOZ_ENABLE_WAYLAND=1
export MOZ_DISABLE_CONTENT_SANDBOX=1
export MOZ_DISABLE_RDD_SANDBOX=1
export MOZ_DISABLE_GMP_SANDBOX=1
export MOZ_DISABLE_SOCKET_PROCESS_SANDBOX=1
export MOZ_DISABLE_UTILITY_SANDBOX=1
export WAYLAND_DISPLAY="${{WAYLAND_DISPLAY:-wayland-0}}"
export XDG_RUNTIME_DIR="${{XDG_RUNTIME_DIR:-/tmp/xdg-root}}"
firefox --new-instance "$HOST/heavy.html" >/tmp/ff_perf.log 2>&1 &
FF_PID=$!

# Wait for host to finish Phase 3 (heavy_ready) and signal Phase 4 (scroll)
curl -sS "$HOST/wait/scroll" >/dev/null
snap p3_ff_load

# Wait for host to finish Phase 4 (scroll) and signal Phase 5 (drag)
curl -sS "$HOST/wait/drag" >/dev/null
snap p4_ff_scroll

# Wait for host to finish Phase 5 (drag) and signal Phase 6 (google)
curl -sS "$HOST/wait/google" >/dev/null
snap p5_ff_drag

# Wait for host to finish Phase 6 (google) and shut down
curl -sS "$HOST/wait/done" >/dev/null
snap p6_ff_google

kill -TERM $FF_PID 2>/dev/null || true
sleep 0.3
poweroff -f
""".encode("utf-8")
    bench_script_holder[0] = bench_script

    with tempfile.TemporaryDirectory(prefix="r20-perf-") as tmpdir:
        qmp_sock = os.path.join(tmpdir, "qmp.sock")
        cmd = [
            "qemu-system-x86_64",
            "-machine", "q35",
            "-enable-kvm", "-cpu", "host",
            "-smp", "4",
            "-m", "3G",
            "-no-reboot",
            "-vga", "none",
            "-display", "none",
            "-serial", "stdio",
            "-monitor", "none",
            "-qmp", f"unix:{qmp_sock},server,nowait",
            "-kernel", str(kernel),
            "-initrd", str(initrd),
            "-append", "r20.mode=desktop root=/dev/vda r20.disks=1 r20.net=1 r20.gpu=1",
            "-drive", f"file={img},if=none,format=raw,snapshot=on,id=blk0",
            "-device", "virtio-blk-pci,drive=blk0,num-queues=4",
            "-netdev", "user,id=net0",
            "-device", "virtio-net-pci,netdev=net0,mq=on,vectors=10",
            "-device", "virtio-gpu-pci,xres=1920,yres=1080",
            "-device", "virtio-keyboard-pci",
            "-device", "virtio-tablet-pci",
        ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        serial_lines: list[str] = []
        labwc_ready = threading.Event()

        def reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                serial_lines.append(line.rstrip("\r\n"))
                if "launching labwc" in line:
                    labwc_ready.set()

        t_reader = threading.Thread(target=reader, daemon=True)
        t_reader.start()

        try:
            qmp = vdn.QmpClient(qmp_sock, timeout=15.0)
            assert labwc_ready.wait(timeout=15.0), "labwc did not start"
            time.sleep(2.2)

            # Open foot terminal via Alt+Return and run host bench.sh
            qmp.cmd("send-key", {"keys": [{"type": "qcode", "data": "alt"}, {"type": "qcode", "data": "ret"}]})
            time.sleep(0.8)
            vdn.qmp_type_text(qmp, f"curl -s http://10.0.2.2:{port}/bench.sh | sh\n")

            # Wait for Phase 1 & 2 to complete
            assert get_ev("snap:p2b_net_google").wait(timeout=120.0), "Phase 1/2 timed out"
            t_ff_start = time.monotonic()
            print(f"[perf] Phase 1 (Disk Cold): {guest_metrics.get('disk_cold')}")
            print(f"[perf] Phase 1b (Disk Warm): {guest_metrics.get('disk_warm')}")
            print(f"[perf] Phase 2a (SLIRP 16M): {guest_metrics.get('net_slirp')}")
            print(f"[perf] Phase 2b (curl Google): {guest_metrics.get('net_google')}")

            # Wait for Firefox heavy_ready event
            assert get_ev("heavy_ready").wait(timeout=45.0), "Firefox heavy.html timed out"
            t_ff_ready = time.monotonic()
            ff_load_s = t_ff_ready - t_ff_start
            print(f"[perf] Phase 3 (Firefox -> heavy.html ready): {ff_load_s:.2f}s | {[e[1] for e in events if 'heavy_ready' in e[1]]}")

            # Trigger p3 snapshot
            host_go_scroll.set()
            assert get_ev("snap:p3_ff_load").wait(timeout=10.0)

            # Phase 4: Scroll test (30 mouse wheel ticks + 6 PageDowns)
            t_scr0 = time.monotonic()
            send_abs(qmp, 960, 540)
            time.sleep(0.1)
            send_btn(qmp, "left", True)
            send_btn(qmp, "left", False)
            time.sleep(0.1)
            for _ in range(20):
                send_wheel(qmp, -1)
                time.sleep(0.033)
            for _ in range(8):
                qmp.cmd("send-key", {"keys": [{"type": "qcode", "data": "pgdn"}]})
                time.sleep(0.08)
            time.sleep(0.4)
            qmp.cmd("send-key", {"keys": [{"type": "qcode", "data": "f9"}]})
            get_ev("scroll_stats").wait(timeout=6.0)
            t_scr1 = time.monotonic()
            print(f"[perf] Phase 4 (Firefox scroll): {t_scr1 - t_scr0:.2f}s | {guest_metrics.get('scroll_stats', 'no-js-stats')}")

            host_go_drag.set()
            assert get_ev("snap:p4_ff_scroll").wait(timeout=10.0)

            # Phase 5: 1080p Firefox window drag (40 steps @ 60 Hz via Alt+LeftDrag inside Firefox)
            # Start centered inside Firefox (960, 420), drag around, and return to (960, 420) so
            # Firefox ends centered cleanly; press Escape afterwards so Alt never opens the menu bar!
            t_drag0 = time.monotonic()
            send_abs(qmp, 960, 420)
            time.sleep(0.05)
            qmp.cmd("input-send-event", {"events": [{"type": "key", "data": {"down": True, "key": {"type": "qcode", "data": "alt"}}}]})
            time.sleep(0.02)
            send_btn(qmp, "left", True)
            step_latencies = []
            for i in range(40):
                st0 = time.monotonic()
                if i < 20:
                    x = 960 + (i - 10) * 14
                    y = 420 + (i % 8) * 14
                else:
                    x = 960 + (30 - i) * 14
                    y = 420 + ((39 - i) % 8) * 14
                send_abs(qmp, x, y)
                st1 = time.monotonic()
                step_latencies.append((st1 - st0) * 1000.0)
                time.sleep(0.016)
            send_abs(qmp, 960, 420)
            time.sleep(0.02)
            send_btn(qmp, "left", False)
            time.sleep(0.02)
            qmp.cmd("input-send-event", {"events": [{"type": "key", "data": {"down": False, "key": {"type": "qcode", "data": "alt"}}}]})
            time.sleep(0.05)
            qmp.cmd("send-key", {"keys": [{"type": "qcode", "data": "esc"}]})
            time.sleep(0.25)
            t_drag1 = time.monotonic()
            print(f"[perf] Phase 5 (Firefox 1080p 40-step drag): {t_drag1 - t_drag0:.2f}s (avg QMP step={sum(step_latencies)/len(step_latencies):.2f}ms)")

            host_go_google.set()
            assert get_ev("snap:p5_ff_drag").wait(timeout=10.0)

            # Phase 6: Navigate Firefox to https://www.google.com/
            t_g0 = time.monotonic()
            if not args.skip_google:
                ppm_before = Path(tmpdir) / "before_google.ppm"
                qmp.cmd("screendump", {"filename": str(ppm_before)})
                _, _, rgb_before = vdn.ppm_to_rgb(ppm_before)

                # Focus Firefox content cleanly, dismiss any menu, then Ctrl+L -> type URL -> Enter
                send_abs(qmp, 960, 540)
                send_btn(qmp, "left", True)
                send_btn(qmp, "left", False)
                time.sleep(0.1)
                qmp.cmd("send-key", {"keys": [{"type": "qcode", "data": "esc"}]})
                time.sleep(0.05)
                qmp.cmd("input-send-event", {"events": [{"type": "key", "data": {"down": True, "key": {"type": "qcode", "data": "ctrl"}}}]})
                time.sleep(0.02)
                qmp.cmd("input-send-event", {"events": [{"type": "key", "data": {"down": True, "key": {"type": "qcode", "data": "l"}}}]})
                time.sleep(0.02)
                qmp.cmd("input-send-event", {"events": [{"type": "key", "data": {"down": False, "key": {"type": "qcode", "data": "l"}}}]})
                time.sleep(0.02)
                qmp.cmd("input-send-event", {"events": [{"type": "key", "data": {"down": False, "key": {"type": "qcode", "data": "ctrl"}}}]})
                time.sleep(0.15)
                vdn.qmp_type_text(qmp, "https://www.google.com/\n")

                # Poll screendump every 1.0s to detect first paint & stabilization (up to 25s)
                first_change_s = None
                prev_rgb = rgb_before
                stable_count = 0
                last_w, last_h = 1920, 1080
                for sec in range(1, 26):
                    time.sleep(1.0)
                    ppm_cur = Path(tmpdir) / f"google_{sec}.ppm"
                    qmp.cmd("screendump", {"filename": str(ppm_cur)})
                    last_w, last_h, rgb_cur = vdn.ppm_to_rgb(ppm_cur)
                    diff_vs_before = vdn.diff_frames(rgb_before, rgb_cur)
                    diff_vs_prev = vdn.diff_frames(prev_rgb, rgb_cur)
                    if first_change_s is None and diff_vs_before > 200000:
                        first_change_s = round(time.monotonic() - t_g0, 2)
                    if first_change_s is not None and diff_vs_prev < 5000:
                        stable_count += 1
                        if stable_count >= 2:
                            break
                    else:
                        stable_count = 0
                    prev_rgb = rgb_cur
                t_g1 = time.monotonic()
                if args.json_out:
                    vdn.write_png(args.json_out.with_suffix(".google.png"), last_w, last_h, prev_rgb)
                print(f"[perf] Phase 6 (Firefox -> https://www.google.com/): first_paint={first_change_s}s, settled={t_g1 - t_g0:.2f}s")

            host_go_done.set()
            get_ev("snap:p6_ff_google").wait(timeout=15.0)
            proc.wait(timeout=10.0)
        finally:
            if proc.poll() is None:
                proc.kill()
            srv.shutdown()

    print("\n================ KERNEL /proc/r20_perf BREAKDOWN ================")
    pairs = [
        ("1. Disk Cold (libxul.so)", "p0_start", "p1_disk_cold"),
        ("1b. Disk Warm (libxul.so)", "p1_disk_cold", "p1b_disk_warm"),
        ("2a. Net SLIRP 16MiB HTTP", "p1b_disk_warm", "p2a_net_slirp"),
        ("2b. Net curl Google HTTPS", "p2a_net_slirp", "p2b_net_google"),
        ("3. Firefox Load heavy.html", "p2b_net_google", "p3_ff_load"),
        ("4. Firefox Scroll 28 events", "p3_ff_load", "p4_ff_scroll"),
        ("5. Firefox 1080p 40-step Drag", "p4_ff_scroll", "p5_ff_drag"),
        ("6. Firefox Load Google.com", "p5_ff_drag", "p6_ff_google"),
    ]
    report_json: dict = {"metrics": guest_metrics, "phases": {}}
    for label, k1, k2 in pairs:
        if k1 in snaps and k2 in snaps:
            d = diff_perf(snaps[k1], snaps[k2])
            wt = snap_times[k2] - snap_times[k1]
            print(format_phase_report(label, wt, d))
            report_json["phases"][label] = {"wall_s": round(wt, 3), "delta": d}

    if args.json_out:
        args.json_out.write_text(json.dumps(report_json, indent=2))
        print(f"\n[perf] JSON report saved to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
