#!/usr/bin/env python3
"""Automated multi-arch SMP stress runner for R20 under QEMU 11.1.3.

Executes N consecutive QEMU smoke/fork/clone+futex iterations across selected
architectures, failing immediately on ANY SIGSEGV, ELR=0x0, panic, hang/timeout,
or missing marker, and emits a structured pass/fail report.

Zero external Python dependencies (standard library only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"
DEFAULT_LOG_DIR = DEFAULT_BUILD_DIR / "logs"

sys.path.insert(0, str(SCRIPT_DIR))
import qemu_smoke  # noqa: E402

ALL_ARCHES = qemu_smoke.ALL_ARCHES

FATAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SIGSEGV", re.compile(r"Segmentation fault|SIGSEGV", re.IGNORECASE)),
    ("ELR=0x0", re.compile(r"ELR=0x0+(?:\s|$)|EL1 fatal sync exception")),
    ("PANIC", re.compile(r"KERNEL PANIC|R20_PANIC|panicked at")),
    ("UNHANDLED_FAULT", re.compile(r"unhandled user fault")),
    ("TEST_FAIL", re.compile(r"R20_TESTS_FAILED|\[FAIL\]|\[PROBE FAIL\]")),
)


@dataclass
class IterResult:
    arch: str
    run_idx: int
    passed: bool
    reason: str
    elapsed_s: float
    exit_code: int | None
    fail_log: Path | None = None


@dataclass
class ArchSummary:
    arch: str
    requested: int
    completed: int = 0
    passed: int = 0
    failed: int = 0
    durations: list[float] = field(default_factory=list)
    first_failure: IterResult | None = None


def build_stress_cmd(arch: str, args: argparse.Namespace) -> list[str]:
    kernel = qemu_smoke.find_kernel(arch, args.kernel_dir, None)
    if kernel is None:
        raise FileNotFoundError(f"kernel not found for {arch} in {args.kernel_dir}")
    initrd = args.initrd_dir / f"initramfs-{arch}.cpio"
    if not initrd.is_file():
        raise FileNotFoundError(f"initramfs missing: {initrd}")

    ext4 = args.disks_dir / "ext4.img"
    fat32 = args.disks_dir / "fat32.img"
    with_disks = not args.no_disks and ext4.is_file() and fat32.is_file()

    cmd, _notes = qemu_smoke.build_qemu_command(
        arch=arch,
        kernel=kernel,
        initrd=initrd,
        mode=args.mode,
        smp=args.smp,
        memory=args.memory,
        with_disks=with_disks,
        with_net=not args.no_net,
        with_gpu=not args.no_gpu,
        ext4_img=ext4 if with_disks else None,
        fat32_img=fat32 if with_disks else None,
        extra_append=args.append,
        isa_debug_exit=True,
        use_snapshot=True,
        use_mq=not args.no_mq,
        blk_queues=4,
    )

    if arch == "x86_64" and args.kvm:
        if os.access("/dev/kvm", os.R_OK | os.W_OK):
            # Replace `-cpu max` with `-enable-kvm -cpu host`
            if "-cpu" in cmd:
                i = cmd.index("-cpu")
                cmd[i : i + 2] = ["-enable-kvm", "-cpu", "host"]
            else:
                cmd.insert(1, "-enable-kvm")
        else:
            raise RuntimeError("--kvm requested but /dev/kvm is not accessible")

    return cmd


def run_one_iteration(
    arch: str,
    run_idx: int,
    cmd: list[str],
    args: argparse.Namespace,
    stop_event: threading.Event,
) -> IterResult:
    if stop_event.is_set():
        return IterResult(arch, run_idx, False, "cancelled after earlier failure", 0.0, None)

    t0 = time.monotonic()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    os.set_blocking(proc.stdout.fileno(), False)
    captured = bytearray()
    deadline = t0 + args.timeout

    while True:
        try:
            chunk = proc.stdout.read(16384)
        except BlockingIOError:
            chunk = b""
        if chunk:
            captured.extend(chunk)
        rc = proc.poll()
        if rc is not None:
            while True:
                try:
                    rest = proc.stdout.read(16384)
                except BlockingIOError:
                    break
                if not rest:
                    break
                captured.extend(rest)
            break
        if stop_event.is_set() and args.fail_fast:
            proc.kill()
            proc.wait()
            return IterResult(arch, run_idx, False, "aborted (fail-fast)", time.monotonic() - t0, None)
        if time.monotonic() >= deadline:
            timed_out = True
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            break
        time.sleep(0.03)

    elapsed = time.monotonic() - t0
    rc = proc.returncode
    text = captured.decode("utf-8", errors="replace")

    fail_reason: str | None = None
    for tag, pat in FATAL_PATTERNS:
        if pat.search(text):
            fail_reason = f"fatal marker: {tag}"
            break

    if fail_reason is None and timed_out:
        fail_reason = f"timeout/hang after {args.timeout}s"

    if fail_reason is None:
        required = (
            ["R20_USERSPACE_READY", "R20_ALL_TESTS_PASSED"]
            if args.mode in ("smoke", "bench")
            else ["R20_BRINGUP_OK"]
        )
        missing = [m for m in required if m not in text]
        if missing:
            fail_reason = f"missing markers: {', '.join(missing)}"

    if fail_reason is None and args.mode == "smoke" and args.require_wayland:
        ok, err, _ = qemu_smoke.validate_wayland_desktop_log(text, require_wayland=True)
        if not ok:
            fail_reason = err

    if fail_reason is None:
        valid_rcs = qemu_smoke.clean_exit_codes(arch, isa_debug_exit=True)
        if rc not in valid_rcs:
            fail_reason = f"unexpected QEMU exit code {rc} (expected {sorted(valid_rcs)})"

    if fail_reason is not None:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        fail_log = args.log_dir / f"stress-fail-{arch}-run{run_idx}.log"
        fail_log.write_text(
            f"# CMD: {shlex.join(cmd)}\n# FAIL: {fail_reason}\n# RC: {rc}\n\n{text}",
            encoding="utf-8",
        )
        if args.fail_fast:
            stop_event.set()
        return IterResult(arch, run_idx, False, fail_reason, elapsed, rc, fail_log)

    return IterResult(arch, run_idx, True, "ok", elapsed, rc)


def write_report(
    summaries: list[ArchSummary],
    args: argparse.Namespace,
    total_elapsed: float,
) -> None:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# R20 SMP Stress Test Report",
        "",
        f"- Generated: `{now_utc}`",
        f"- Mode: `{args.mode}` | SMP: `{args.smp}` | Runs/arch: `{args.runs}` | Parallel: `{args.parallel}` | KVM: `{args.kvm}`",
        f"- Wall time: `{total_elapsed:.2f}s`",
        "",
        "| Arch | Passed / Completed / Target | Avg (s) | Max (s) | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    json_arches = {}
    for s in summaries:
        avg_s = (sum(s.durations) / len(s.durations)) if s.durations else 0.0
        max_s = max(s.durations) if s.durations else 0.0
        if s.failed == 0 and s.passed == s.requested:
            st = "PASS"
        elif s.first_failure is not None:
            st = f"FAIL at run #{s.first_failure.run_idx}: {s.first_failure.reason} (`{s.first_failure.fail_log}`)"
        else:
            st = "ABORTED"
        lines.append(
            f"| `{s.arch}` | {s.passed} / {s.completed} / {s.requested} | {avg_s:.2f} | {max_s:.2f} | {st} |"
        )
        json_arches[s.arch] = {
            "requested": s.requested,
            "completed": s.completed,
            "passed": s.passed,
            "failed": s.failed,
            "avg_s": round(avg_s, 3),
            "max_s": round(max_s, 3),
            "first_failure": (
                {
                    "run_idx": s.first_failure.run_idx,
                    "reason": s.first_failure.reason,
                    "log": str(s.first_failure.fail_log),
                }
                if s.first_failure
                else None
            ),
        }
    lines.append("")
    args.report.write_text("\n".join(lines), encoding="utf-8")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "generated_utc": now_utc,
                    "mode": args.mode,
                    "smp": args.smp,
                    "runs": args.runs,
                    "kvm": args.kvm,
                    "wall_s": round(total_elapsed, 3),
                    "arches": json_arches,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Automated multi-arch SMP QEMU stress runner for R20."
    )
    ap.add_argument("--runs", type=int, default=100, help="Iterations per architecture (default: 100).")
    ap.add_argument(
        "--arches",
        default=",".join(ALL_ARCHES),
        help="Comma-separated architectures (default: x86_64,aarch64,riscv64,loongarch64).",
    )
    ap.add_argument("--smp", type=int, default=4, help="vCPUs per guest (default: 4).")
    ap.add_argument("--memory", default="512M", help="Guest RAM (default: 512M).")
    ap.add_argument(
        "--mode",
        choices=("bringup", "smoke", "bench"),
        default="smoke",
        help="QEMU test mode per iteration (default: smoke).",
    )
    ap.add_argument("--kvm", action="store_true", help="Enable KVM on x86_64 (-enable-kvm -cpu host).")
    ap.add_argument("--parallel", type=int, default=4, help="Max concurrent QEMU workers (default: 4).")
    ap.add_argument("--timeout", type=int, default=30, help="Per-iteration timeout seconds (default: 30).")
    ap.add_argument("--no-fail-fast", dest="fail_fast", action="store_false", help="Continue all runs even after a failure.")
    ap.set_defaults(fail_fast=True)
    ap.add_argument("--require-wayland", action="store_true", help="Require R20_WAYLAND_DESKTOP_OK with non_zero_px > 0.")
    ap.add_argument("--no-disks", action="store_true", help="Do not attach ext4/fat32 disks.")
    ap.add_argument("--no-net", action="store_true", help="Do not attach VirtIO-Net.")
    ap.add_argument("--no-gpu", action="store_true", help="Do not attach VirtIO-GPU/Input.")
    ap.add_argument("--no-mq", action="store_true", help="Disable VirtIO Multi-Queue flags.")
    ap.add_argument("--append", default="", help="Extra kernel cmdline arguments.")
    ap.add_argument("--kernel-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--initrd-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--disks-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    ap.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_LOG_DIR / "smp_stress_report.md",
        help="Markdown report output path.",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    for a in arches:
        if a not in ALL_ARCHES:
            print(f"ERROR: unsupported arch {a!r}", file=sys.stderr)
            return 2
    if args.runs < 1:
        print("ERROR: --runs must be >= 1", file=sys.stderr)
        return 2

    cmds: dict[str, list[str]] = {}
    for a in arches:
        cmds[a] = build_stress_cmd(a, args)

    summaries = {a: ArchSummary(a, args.runs) for a in arches}
    stop_event = threading.Event()
    t0 = time.monotonic()

    print(
        f"[smp_stress] starting {args.runs} run(s) x {len(arches)} arch(es) "
        f"(smp={args.smp}, mode={args.mode}, kvm={args.kvm}, parallel={args.parallel}, "
        f"fail_fast={args.fail_fast})",
        flush=True,
    )

    work = [(a, i) for i in range(1, args.runs + 1) for a in arches]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futs = [
            pool.submit(run_one_iteration, a, idx, cmds[a], args, stop_event)
            for a, idx in work
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res.reason.startswith(("cancelled", "aborted")):
                continue
            s = summaries[res.arch]
            s.completed += 1
            s.durations.append(res.elapsed_s)
            if res.passed:
                s.passed += 1
                if s.completed == args.runs or s.completed % 10 == 0 or args.runs <= 10:
                    print(
                        f"  [PASS] {res.arch:<12s} {s.passed:3d}/{args.runs} "
                        f"(last={res.elapsed_s:.2f}s)",
                        flush=True,
                    )
            else:
                s.failed += 1
                if s.first_failure is None:
                    s.first_failure = res
                print(
                    f"  [FAIL] {res.arch:<12s} run #{res.run_idx}: {res.reason} "
                    f"(log: {res.fail_log})",
                    flush=True,
                )

    total_elapsed = time.monotonic() - t0
    ordered = [summaries[a] for a in arches]
    write_report(ordered, args, total_elapsed)

    print()
    print("=" * 84)
    print(f"{'ARCH':<12} {'PASS/DONE/REQ':>15} {'AVG':>7} {'MAX':>7}  {'STATUS'}")
    print("-" * 84)
    all_ok = True
    for s in ordered:
        avg_s = (sum(s.durations) / len(s.durations)) if s.durations else 0.0
        max_s = max(s.durations) if s.durations else 0.0
        ok = s.failed == 0 and s.passed == s.requested
        if not ok:
            all_ok = False
        status = "PASS" if ok else f"FAIL ({s.first_failure.reason if s.first_failure else 'incomplete'})"
        print(
            f"{s.arch:<12} {s.passed:4d}/{s.completed:4d}/{s.requested:<4d} "
            f"{avg_s:6.2f}s {max_s:6.2f}s  {status}"
        )
    print("=" * 84)
    print(f"Report written: {args.report} (wall={total_elapsed:.2f}s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
