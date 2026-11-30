"""Evaluate model answer quality against a golden JSONL dataset.

Each dataset line is a JSON object with a ``prompt`` and a ``check`` keyword
(optionally ``expected``). A case passes when the ``check`` phrase appears in
the model response (case-insensitive). Results are written to a JSON report
and, with ``--mlflow``, logged as an MLflow run (metrics, params, artifact).

The script returns a non-zero exit code when the pass rate falls below
``--min-pass-rate``, so it can gate a release pipeline.

Examples:
    python scripts/evaluate.py
    python scripts/evaluate.py --mlflow --min-pass-rate 0.9
    python scripts/evaluate.py --dataset data/eval.jsonl --output reports/eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from common import (
    PROJECT_ROOT,
    REPORTS_DIR,
    Settings,
    build_session,
    configure_logging,
    fetch_ollama_models,
    find_model_info,
    load_settings,
    utc_now_iso,
    write_json,
)

DEFAULT_DATASET = PROJECT_ROOT / "data" / "eval.jsonl"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Evaluate model quality on a golden dataset.")
    parser.add_argument("--gateway-url", default=settings.gateway_url, help="FastAPI gateway base URL.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="JSONL dataset path.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "evaluation_results.json", help="Report path.")
    parser.add_argument("--min-pass-rate", type=float, default=0.0, help="Fail (exit 1) if pass rate below this (0-1).")
    parser.add_argument("--mlflow", action="store_true", help="Log the run to MLflow.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    return parser.parse_args()


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    """Parse and validate a JSONL evaluation dataset.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the dataset is empty or has no valid cases.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    cases: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error
            if "prompt" not in item or "check" not in item:
                raise ValueError(f"Line {line_number} must contain 'prompt' and 'check'")
            cases.append(item)

    if not cases:
        raise ValueError(f"No evaluation cases found in {path}")
    return cases


def evaluate_case(session: requests.Session, url: str, case: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    """Run one case and return a result record."""
    prompt = case["prompt"]
    check = str(case["check"])
    try:
        start = time.perf_counter()
        response = session.post(url, json={"prompt": prompt}, timeout=timeout)
        response.raise_for_status()
        latency = time.perf_counter() - start
        answer = response.json().get("response", "")
        return {
            "prompt": prompt,
            "expected": case.get("expected", ""),
            "check": check,
            "actual": answer,
            "passed": check.casefold() in answer.casefold(),
            "latency_sec": round(latency, 3),
            "error": None,
        }
    except (requests.RequestException, ValueError, KeyError) as error:
        return {
            "prompt": prompt,
            "expected": case.get("expected", ""),
            "check": check,
            "actual": "",
            "passed": False,
            "latency_sec": None,
            "error": str(error),
        }


def main() -> int:
    """Run the evaluation and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)
    settings = load_settings()

    try:
        cases = load_dataset(args.dataset)
    except (FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 2

    logger.info("Loaded %d evaluation case(s) from %s", len(cases), args.dataset)
    session = build_session()

    results = [evaluate_case(session, f"{args.gateway_url}/generate", case, settings.request_timeout) for case in cases]

    total = len(results)
    passed = sum(1 for row in results if row["passed"])
    failed = total - passed
    pass_rate = passed / total if total else 0.0
    latencies = [row["latency_sec"] for row in results if row["latency_sec"] is not None]

    summary = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "keyword_pass_rate": round(pass_rate, 4),
        "avg_latency_sec": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "min_pass_rate": args.min_pass_rate,
    }
    report = {"timestamp_utc": utc_now_iso(), "model": settings.model, "summary": summary, "results": results}
    write_json(args.output, report)

    logger.info("Evaluation: %d/%d passed (%.2f%%)", passed, total, pass_rate * 100)
    logger.info("Report written to %s", args.output)

    if args.mlflow:
        _log_to_mlflow(settings, summary, args.dataset.name, args.output, logger)

    if pass_rate < args.min_pass_rate:
        logger.error("Pass rate %.2f%% is below threshold %.2f%%", pass_rate * 100, args.min_pass_rate * 100)
        return 1
    return 0


def _log_to_mlflow(
    settings: Settings,
    summary: Dict[str, Any],
    dataset_name: str,
    report_path: Path,
    logger: Any,
) -> None:
    """Log evaluation metrics, params and the report artifact to MLflow."""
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
        with mlflow.start_run(run_name="evaluation"):
            mlflow.log_params({
                "dataset": dataset_name,
                "evaluation_method": "keyword_match",
                "total_cases": summary["total"],
            })
            log_model_identity(settings, model_info)
            mlflow.log_metrics({
                "evaluation_total": summary["total"],
                "evaluation_passed": summary["passed"],
                "evaluation_failed": summary["failed"],
                "keyword_pass_rate": summary["keyword_pass_rate"],
                "avg_latency_sec": summary["avg_latency_sec"],
            })
            mlflow.set_tags({"run_type": "evaluation", "task": "local_llm_inference"})
            log_report(report_path)
        logger.info("Logged evaluation run to MLflow")
    except Exception as error:  # noqa: BLE001 - tracking must not break evaluation
        logger.warning("MLflow logging skipped: %s", error)


if __name__ == "__main__":
    sys.exit(main())
