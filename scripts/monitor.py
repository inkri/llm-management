"""Sample host resource usage over time and save to CSV/JSON.

Records CPU, RAM and disk utilisation for a fixed number of samples at a
configurable interval. When an NVIDIA GPU and ``nvidia-smi`` are available,
GPU utilisation, VRAM, temperature and power are sampled too. Useful for
correlating resource pressure with benchmark or soak runs.

Run it alongside a load/soak test to see whether the machine has headroom.

Examples:
    python scripts/monitor.py
    python scripts/monitor.py --samples 60 --interval 2
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

from common import (
    REPORTS_DIR,
    configure_logging,
    load_settings,
    utc_now_iso,
    write_json,
)

GPU_QUERY = (
    "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Sample host CPU/RAM/disk (and GPU) usage.")
    parser.add_argument("--samples", type=int, default=30, help="Number of samples to collect.")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between samples.")
    parser.add_argument("--disk-path", default="C:\\", help="Filesystem path for disk usage on Windows.")
    parser.add_argument("--csv", type=Path, default=REPORTS_DIR / "system_metrics.csv", help="CSV output path.")
    parser.add_argument("--json", type=Path, default=REPORTS_DIR / "system_metrics_summary.json", help="Summary JSON path.")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU sampling.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    if args.interval <= 0:
        parser.error("--interval must be > 0")
    return args


def sample_gpu() -> Optional[Dict[str, Any]]:
    """Return the first GPU's metrics via ``nvidia-smi``, or ``None`` if unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        output = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return None

    first_line = output.stdout.strip().splitlines()[0] if output.stdout.strip() else ""
    if not first_line:
        return None

    parts = [part.strip() for part in first_line.split(",")]
    try:
        return {
            "gpu_util_percent": float(parts[0]),
            "gpu_mem_used_mb": float(parts[1]),
            "gpu_mem_total_mb": float(parts[2]),
            "gpu_temp_c": float(parts[3]),
            "gpu_power_w": float(parts[4]),
        }
    except (ValueError, IndexError):
        return None


def main() -> int:
    """Collect samples, write CSV + summary JSON, and return an exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)

    rows: List[Dict[str, Any]] = []
    logger.info("Collecting %d sample(s) every %.2fs", args.samples, args.interval)

    for index in range(args.samples):
        cpu = psutil.cpu_percent(interval=args.interval)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(args.disk_path)

        row: Dict[str, Any] = {
            "timestamp_utc": utc_now_iso(),
            "cpu_percent": cpu,
            "ram_used_gb": round(memory.used / 1024**3, 2),
            "ram_percent": memory.percent,
            "disk_used_percent": disk.percent,
        }
        if not args.no_gpu:
            gpu = sample_gpu()
            if gpu:
                row.update(gpu)

        rows.append(row)
        logger.info("Sample %d/%d: %s", index + 1, args.samples, row)

    _write_csv(args.csv, rows)
    summary = _summarise(rows)
    write_json(args.json, {"timestamp_utc": utc_now_iso(), "samples": len(rows), "summary": summary})

    logger.info("Summary: %s", summary)
    logger.info("Metrics CSV: %s | summary JSON: %s", args.csv, args.json)
    return 0


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write sampled rows to CSV using the union of all row keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarise(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Return average/max for each numeric metric present in the samples."""
    numeric_keys = [
        "cpu_percent",
        "ram_used_gb",
        "ram_percent",
        "disk_used_percent",
        "gpu_util_percent",
        "gpu_mem_used_mb",
        "gpu_temp_c",
        "gpu_power_w",
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for key in numeric_keys:
        values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        if values:
            summary[key] = {
                "avg": round(sum(values) / len(values), 2),
                "max": round(max(values), 2),
            }
    return summary


if __name__ == "__main__":
    sys.exit(main())
