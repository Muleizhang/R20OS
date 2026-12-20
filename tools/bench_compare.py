#!/usr/bin/env python3
"""Aggregate R20 microbenchmark logs into a Markdown comparison report.

Parses lines of the form:
  BENCH <name>=<value> <unit>
from r20/build/logs/*-bench.log and generates r20/build/bench_report.md.

Zero external Python dependencies (standard library only).
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"
DEFAULT_LOG_DIR = DEFAULT_BUILD_DIR / "logs"
DEFAULT_REPORT = DEFAULT_BUILD_DIR / "bench_report.md"

ARCH_ORDER = ("x86_64", "aarch64", "riscv64", "loongarch64")

# Match: BENCH <name>=<value> <unit> (tolerates \r and optional trailing commentary)
BENCH_RE = re.compile(
    r"^\s*BENCH\s+([A-Za-z0-9_.\-/]+)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9_/%.\-]+)"
)


def parse_bench_log(log_path: Path) -> dict[str, tuple[list[float], str]]:
    """Return {metric_name: ([samples...], unit)} from a single bench log."""
    metrics: dict[str, list[float]] = defaultdict(list)
    units: dict[str, str] = {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.replace("\r", "").strip()
        m = BENCH_RE.match(line)
        if not m:
            continue
        name, val_str, unit = m.group(1), m.group(2), m.group(3)
        metrics[name].append(float(val_str))
        units.setdefault(name, unit)
    return {k: (vals, units[k]) for k, vals in metrics.items()}


def format_val(samples: list[float]) -> str:
    if not samples:
        return "-"
    val = statistics.mean(samples)
    if val >= 1000.0 and abs(val - round(val)) < 1e-6:
        s = f"{int(round(val)):,}"
    elif abs(val - round(val)) < 1e-6:
        s = f"{int(round(val))}"
    elif val >= 100.0:
        s = f"{val:,.1f}"
    else:
        s = f"{val:.2f}"
    if len(samples) > 1:
        s += f" (n={len(samples)})"
    return s


def is_lower_better(unit: str) -> bool:
    u = unit.lower()
    return any(tok in u for tok in ("ns", "us", "ms", "sec", "s/", "cycles", "ticks"))


def format_delta(cur: float, base: float, unit: str) -> str:
    if base == 0:
        return "n/a"
    if is_lower_better(unit):
        ratio = base / cur if cur > 0 else float("inf")
        pct = ((cur - base) / base) * 100.0
        return f"{pct:+.1f}% ({ratio:.2f}x)"
    else:
        ratio = cur / base
        pct = ((cur - base) / base) * 100.0
        return f"{pct:+.1f}% ({ratio:.2f}x)"


def collect_logs(log_dir: Path, glob_pattern: str = "*-bench.log") -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not log_dir.is_dir():
        return found
    for p in sorted(log_dir.glob(glob_pattern)):
        if not p.is_file():
            continue
        stem = p.name
        if stem.endswith("-bench.log"):
            arch = stem[: -len("-bench.log")]
        else:
            arch = p.stem
        found[arch] = p
    return found


def ordered_arches(keys: set[str]) -> list[str]:
    ordered = [a for a in ARCH_ORDER if a in keys]
    extras = sorted(k for k in keys if k not in ARCH_ORDER)
    return ordered + extras


def parse_baseline_json(json_path: Path) -> dict[str, dict[str, tuple[list[float], str]]]:
    """Load baseline metrics from a bench_compare --json-out file."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    by_arch: dict[str, dict[str, tuple[list[float], str]]] = defaultdict(dict)
    for name, meta in data.get("metrics", {}).items():
        unit = str(meta.get("unit", ""))
        for arch, val_obj in meta.get("values", {}).items():
            samples = val_obj.get("samples")
            if samples:
                by_arch[arch][name] = ([float(x) for x in samples], unit)
            elif "mean" in val_obj:
                by_arch[arch][name] = ([float(val_obj["mean"])], unit)
    return dict(by_arch)


def generate_report(
    log_dir: Path,
    out_path: Path,
    baseline_dir: Path | None = None,
    baseline_json: Path | None = None,
    json_out: Path | None = None,
) -> int:
    logs = collect_logs(log_dir)
    parsed: dict[str, dict[str, tuple[list[float], str]]] = {}
    metric_order: list[str] = []
    metric_units: dict[str, str] = {}

    for arch in ordered_arches(set(logs.keys())):
        data = parse_bench_log(logs[arch])
        parsed[arch] = data
        for name, (_vals, unit) in data.items():
            if name not in metric_units:
                metric_order.append(name)
                metric_units[name] = unit

    baseline_parsed: dict[str, dict[str, tuple[list[float], str]]] = {}
    baseline_label: str | None = None
    if baseline_json is not None and baseline_json.is_file():
        baseline_parsed = parse_baseline_json(baseline_json)
        baseline_label = str(baseline_json)
    elif baseline_dir is not None:
        base_logs = collect_logs(baseline_dir)
        for arch, path in base_logs.items():
            baseline_parsed[arch] = parse_bench_log(path)
        if base_logs:
            baseline_label = str(baseline_dir)

    arches = ordered_arches(set(parsed.keys()) | set(baseline_parsed.keys()))
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# R20 Microbenchmark Report",
        "",
        f"- Generated: `{now_utc}`",
        f"- Log directory: `{log_dir}`",
        f"- Architectures found: {', '.join(f'`{a}`' for a in arches) if arches else '_none_'}",
    ]
    if baseline_label:
        lines.append(f"- Baseline: `{baseline_label}` (delta & speedup ratio `>1.00x` = faster)")
    lines.append("")

    if not metric_order:
        lines.extend(
            [
                "> No `BENCH <name>=<value> <unit>` records found in "
                f"`{log_dir}/*-bench.log`.",
                "",
                "Run `python3 r20/tools/qemu_smoke.py --mode bench` after building "
                "kernels and `r20-probe` to populate benchmark logs.",
                "",
            ]
        )
    else:
        header_cols = ["Benchmark", "Unit"] + arches
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("| " + " | ".join(["---", "---"] + ["---:" for _ in arches]) + " |")
        for name in metric_order:
            unit = metric_units[name]
            row = [f"`{name}`", unit]
            for arch in arches:
                rec = parsed.get(arch, {}).get(name)
                cell = format_val(rec[0]) if rec else "-"
                base_rec = baseline_parsed.get(arch, {}).get(name)
                if rec and base_rec and base_rec[0]:
                    cur_mean = statistics.mean(rec[0])
                    base_mean = statistics.mean(base_rec[0])
                    cell += f" ({format_delta(cur_mean, base_mean, unit)})"
                row.append(cell)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        lines.append("## Source Logs")
        lines.append("")
        for arch in arches:
            if arch in logs:
                count = len(parsed.get(arch, {}))
                lines.append(f"- `{arch}`: `{logs[arch]}` ({count} metrics)")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")

    if json_out is not None:
        summary = {
            "generated_utc": now_utc,
            "log_dir": str(log_dir),
            "metrics": {
                name: {
                    "unit": metric_units[name],
                    "values": {
                        arch: {
                            "mean": statistics.mean(parsed[arch][name][0]),
                            "min": min(parsed[arch][name][0]),
                            "max": max(parsed[arch][name][0]),
                            "samples": parsed[arch][name][0],
                        }
                        for arch in arches
                        if name in parsed.get(arch, {})
                    },
                }
                for name in metric_order
            },
        }
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[bench_compare] parsed {len(logs)} log(s), {len(metric_order)} metric(s) -> {out_path}"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Parse BENCH lines from r20/build/logs/*-bench.log into bench_report.md."
    )
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Directory containing *-bench.log files (default: {DEFAULT_LOG_DIR}).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_REPORT,
        help=f"Output Markdown report path (default: {DEFAULT_REPORT}).",
    )
    ap.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Optional directory of baseline *-bench.log files for delta/speedup comparison.",
    )
    ap.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional JSON baseline file (e.g. r20/build/bench_baseline_p2.json) for before-vs-after speedups.",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to also write structured JSON benchmark data.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return generate_report(
        log_dir=args.log_dir,
        out_path=args.out,
        baseline_dir=args.baseline_dir,
        baseline_json=args.baseline_json,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
