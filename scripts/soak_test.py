"""Soak-test inference stability under sustained concurrent load.

Fires requests at the gateway continuously for a fixed duration (optionally
with multiple workers) and reports success/failure counts, success rate,
throughput and latency distribution. Designed to surface memory growth,
timeouts and degradation over time. Handles ``Ctrl+C`` gracefully, always
writing a report before exit.

Run ``scripts/monitor.py`` alongside it to capture resource usage.

Examples:
    python scripts/soak_test.py --duration 300
    python scripts/soak_test.py --duration 600 --concurrency 4 --mlflow
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from common import (
    REPORTS_DIR,
    Settings,
    build_session,
    configure_logging,
    load_settings,
    summarise,
    utc_now_iso,
    write_json,
)

PROMPT = "Explain neural networks briefly."


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Soak-test inference stability over time.")
    parser.add_argument("--gateway-url", default=settings.gateway_url, help="FastAPI gateway base URL.")
    parser.add_argument("--duration", type=float, default=300.0, help="Test duration in seconds.")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of concurrent workers.")
    parser.add_argument("--prompt", default=PROMPT, help="Prompt used for every request.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "soak_results.json", help="JSON report path.")
    parser.add_argument("--mlflow", action="store_true", help="Log the run to MLflow.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be > 0")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    return args


def main() -> int:
    """Run the soak test and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)
    settings = load_settings()
    url = f"{args.gateway_url}/generate"

    stop_event = threading.Event()
    latencies: List[float] = []
    failures: Dict[str, int] = {}
    success = 0
    lock = threading.Lock()

    def handle_signal(_signum: int, _frame: Any) -> None:
        logger.warning("Interrupt received; finishing current requests...")
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)

    def worker() -> None:
        nonlocal success
        session = build_session()
        while not stop_event.is_set():
            start = time.perf_counter()
            try:
                response = session.post(url, json={"prompt": args.prompt}, timeout=settings.request_timeout)
                response.raise_for_status()
                elapsed = time.perf_counter() - start
                with lock:
                    latencies.append(elapsed)
                    success += 1
            except requests.RequestException as error:
                with lock:
                    key = type(error).__name__
                    failures[key] = failures.get(key, 0) + 1

    logger.info(
        "Soak test: %.0fs, concurrency %d", args.duration, args.concurrency
    )
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    wall_start = time.perf_counter()
    for thread in threads:
        thread.start()

    deadline = wall_start + args.duration
    while time.perf_counter() < deadline and not stop_event.is_set():
        time.sleep(0.2)

    stop_event.set()
    for thread in threads:
        thread.join(timeout=settings.request_timeout + 5)

    wall_time = time.perf_counter() - wall_start
    total = success + sum(failures.values())
    success_rate = success / total if total else 0.0
    latency_stats = summarise(latencies)

    summary = {
        "duration_sec": round(wall_time, 2),
        "concurrency": args.concurrency,
        "total_requests": total,
        "success": success,
        "failed": sum(failures.values()),
        "success_rate": round(success_rate, 4),
        "throughput_req_per_sec": round(success / wall_time, 3) if wall_time > 0 else 0.0,
        "latency_sec": latency_stats,
        "failures_by_type": failures,
    }

    report = {"timestamp_utc": utc_now_iso(), "model": settings.model, "summary": summary}
    write_json(args.output, report)

    logger.info("Soak summary: %s", summary)
    logger.info("Report written to %s", args.output)

    if args.mlflow:
        _log_to_mlflow(settings, summary, args.output, logger)

    return 0 if summary["failed"] == 0 else 1


def _log_to_mlflow(settings: Settings, summary: Dict[str, Any], report_path: Path, logger: Any) -> None:
    """Log soak-test summary and report to MLflow."""
    try:
        import mlflow

        from mlflow_utils import configure_mlflow, log_model_identity, log_report

        configure_mlflow(settings)
        with mlflow.start_run(run_name="soak-test"):
            mlflow.log_params({
                "duration_sec": summary["duration_sec"],
                "concurrency": summary["concurrency"],
            })
            log_model_identity(settings)
            latency = summary["latency_sec"]
            mlflow.log_metrics({
                "total_requests": summary["total_requests"],
                "failed": summary["failed"],
                "success_rate": summary["success_rate"],
                "throughput_req_per_sec": summary["throughput_req_per_sec"],
                "mean_latency_sec": latency["mean"],
                "p95_latency_sec": latency["p95"],
                "p99_latency_sec": latency["p99"],
            })
            mlflow.set_tags({"run_type": "soak", "task": "local_llm_inference"})
            log_report(report_path)
        logger.info("Logged soak run to MLflow")
    except Exception as error:  # noqa: BLE001 - tracking must not break the test
        logger.warning("MLflow logging skipped: %s", error)


if __name__ == "__main__":
    sys.exit(main())
