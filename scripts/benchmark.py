"""Benchmark inference latency and generation throughput.

Performs optional warm-up requests, then measures ``--requests`` calls to the
gateway (sequentially or with a thread pool) and reports latency distribution
(mean/min/max/P50/P95/P99), throughput and per-request token speed. Results are
written as JSON and CSV; with ``--mlflow`` they are also logged as a run.

Concurrency is bounded by ``--concurrency``; keep it low on laptop-class GPUs
because the runtime may serialise requests.

Examples:
    python scripts/benchmark.py
    python scripts/benchmark.py --requests 50 --warmup 3 --concurrency 4 --mlflow
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import requests

from common import (
    REPORTS_DIR,
    Settings,
    build_session,
    configure_logging,
    fetch_ollama_models,
    find_model_info,
    load_settings,
    summarise,
    utc_now_iso,
    write_json,
)

PROMPT = "Explain artificial intelligence in approximately 100 words."


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Benchmark inference latency and throughput.")
    parser.add_argument("--gateway-url", default=settings.gateway_url, help="FastAPI gateway base URL.")
    parser.add_argument("--requests", type=int, default=10, help="Measured request count.")
    parser.add_argument("--warmup", type=int, default=1, help="Warm-up requests (not measured).")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel workers (1 = sequential).")
    parser.add_argument("--prompt", default=PROMPT, help="Prompt used for every request.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "benchmark_results.json", help="JSON report path.")
    parser.add_argument("--csv", type=Path, default=REPORTS_DIR / "benchmark_requests.csv", help="Per-request CSV path.")
    parser.add_argument("--mlflow", action="store_true", help="Log the run to MLflow.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be >= 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    return args


def run_request(session: requests.Session, url: str, prompt: str, timeout: float, index: int) -> Dict[str, Any]:
    """Execute one request and return its per-request measurements."""
    start = time.perf_counter()
    response = session.post(url, json={"prompt": prompt}, timeout=timeout)
    response.raise_for_status()
    latency = time.perf_counter() - start
    data = response.json()

    output_tokens = int(data.get("output_tokens", 0))
    generation_seconds = float(data.get("generation_time_ns", 0)) / 1e9
    tokens_per_sec = output_tokens / generation_seconds if generation_seconds > 0 else 0.0

    return {
        "request": index,
        "client_latency_sec": round(latency, 4),
        "output_tokens": output_tokens,
        "generation_time_sec": round(generation_seconds, 4),
        "generation_tokens_per_sec": round(tokens_per_sec, 2),
    }


def main() -> int:
    """Run the benchmark and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)
    settings = load_settings()
    url = f"{args.gateway_url}/generate"
    session = build_session()

    for index in range(1, args.warmup + 1):
        try:
            run_request(session, url, args.prompt, settings.request_timeout, -index)
            logger.info("Warm-up %d/%d complete", index, args.warmup)
        except requests.RequestException as error:
            logger.error("Warm-up request failed: %s", error)
            return 2

    logger.info(
        "Measuring %d request(s) at concurrency %d", args.requests, args.concurrency
    )

    failures: List[str] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        try:
            row = run_request(session, url, args.prompt, settings.request_timeout, index)
            with lock:
                rows.append(row)
        except (requests.RequestException, ValueError, KeyError) as error:
            with lock:
                failures.append(f"request {index}: {error}")

    rows: List[Dict[str, Any]] = []
    wall_start = time.perf_counter()

    if args.concurrency == 1:
        for index in range(1, args.requests + 1):
            worker(index)
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            list(executor.map(worker, range(1, args.requests + 1)))

    wall_time = time.perf_counter() - wall_start

    if not rows:
        logger.error("All requests failed; nothing to summarise")
        return 3

    latencies = [row["client_latency_sec"] for row in rows]
    speeds = [row["generation_tokens_per_sec"] for row in rows if row["generation_tokens_per_sec"] > 0]
    latency_stats = summarise(latencies)

    summary = {
        "requests_measured": len(rows),
        "requests_failed": len(failures),
        "concurrency": args.concurrency,
        "wall_time_sec": round(wall_time, 3),
        "throughput_req_per_sec": round(len(rows) / wall_time, 3) if wall_time > 0 else 0.0,
        "latency_sec": latency_stats,
        "mean_generation_tokens_per_sec": round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
    }

    report = {
        "timestamp_utc": utc_now_iso(),
        "model": settings.model,
        "prompt": args.prompt,
        "summary": summary,
        "requests": rows,
        "failures": failures,
    }
    write_json(args.output, report)
    _write_csv(args.csv, rows)

    logger.info("Benchmark summary: %s", summary)
    logger.info("Reports: %s and %s", args.output, args.csv)

    if args.mlflow:
        _log_to_mlflow(settings, summary, args.warmup, args.output, logger)

    return 0 if not failures else 4


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write per-request measurements to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["request", "client_latency_sec", "output_tokens", "generation_time_sec", "generation_tokens_per_sec"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _log_to_mlflow(
    settings: Settings,
    summary: Dict[str, Any],
    warmup: int,
    report_path: Path,
    logger: Any,
) -> None:
    """Log benchmark metrics, config and report artifact to MLflow."""
    try:
        import mlflow

        from mlflow_utils import configure_mlflow, log_model_identity, log_report

        session = build_session()
        model_info = None
        try:
            model_info = find_model_info(fetch_ollama_models(session, settings.ollama_url), settings.model)
        except requests.RequestException:
            logger.warning("Could not fetch model digest for MLflow identity")

        configure_mlflow(settings)
        with mlflow.start_run(run_name="benchmark"):
            mlflow.log_params({
                "requests": summary["requests_measured"],
                "concurrency": summary["concurrency"],
                "warmup": warmup,
            })
            log_model_identity(settings, model_info)
            latency = summary["latency_sec"]
            mlflow.log_metrics({
                "requests_failed": summary["requests_failed"],
                "throughput_req_per_sec": summary["throughput_req_per_sec"],
                "mean_latency_sec": latency["mean"],
                "p50_latency_sec": latency["p50"],
                "p95_latency_sec": latency["p95"],
                "p99_latency_sec": latency["p99"],
                "mean_generation_tokens_per_sec": summary["mean_generation_tokens_per_sec"],
            })
            mlflow.set_tags({"run_type": "benchmark", "task": "local_llm_inference"})
            log_report(report_path)
        logger.info("Logged benchmark run to MLflow")
    except Exception as error:  # noqa: BLE001 - tracking must not break benchmarking
        logger.warning("MLflow logging skipped: %s", error)


if __name__ == "__main__":
    sys.exit(main())
