"""Smoke-test the local LLM stack.

Verifies, in order, that the Ollama server is reachable, that the configured
model is installed, and that a single inference request returns non-empty
text. This is a fast pre-flight check to run before evaluation, benchmarking
or bringing the gateway up. Exits non-zero on any failure so it can gate CI.

Examples:
    python scripts/check_model.py
    python scripts/check_model.py --model qwen2.5:1.5b --json reports/check.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests

from common import (
    build_session,
    configure_logging,
    fetch_ollama_models,
    find_model_info,
    load_settings,
    utc_now_iso,
    write_json,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Smoke-test the local LLM stack.")
    parser.add_argument("--ollama-url", default=settings.ollama_url, help="Ollama base URL.")
    parser.add_argument("--model", default=settings.model, help="Model tag to verify.")
    parser.add_argument("--timeout", type=float, default=settings.request_timeout, help="Inference timeout (s).")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write a JSON report.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    return parser.parse_args()


def main() -> int:
    """Run the smoke test and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)
    session = build_session()

    report: Dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "ollama_url": args.ollama_url,
        "model": args.model,
        "checks": {},
        "passed": False,
    }

    try:
        models = fetch_ollama_models(session, args.ollama_url)
    except requests.RequestException as error:
        logger.error("Ollama unreachable at %s: %s", args.ollama_url, error)
        report["checks"]["server"] = {"ok": False, "error": str(error)}
        _emit(report, args.json, logger)
        return 1

    report["checks"]["server"] = {"ok": True}
    logger.info("Ollama server reachable; %d model(s) installed", len(models))

    model_info = find_model_info(models, args.model)
    if model_info is None:
        logger.error("Model %s not found. Run: ollama pull %s", args.model, args.model)
        report["checks"]["model"] = {"ok": False}
        _emit(report, args.json, logger)
        return 2

    report["checks"]["model"] = {
        "ok": True,
        "digest": model_info.get("digest"),
        "size_bytes": model_info.get("size"),
        "details": model_info.get("details", {}),
    }
    logger.info(
        "Model %s available (digest=%s, size=%s bytes)",
        args.model,
        model_info.get("digest", "unknown"),
        model_info.get("size", "unknown"),
    )

    start = time.perf_counter()
    try:
        response = session.post(
            f"{args.ollama_url}/api/chat",
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": "Reply with a one-sentence definition of AI."}],
                "stream": False,
            },
            timeout=args.timeout,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        logger.error("Inference failed: %s", error)
        report["checks"]["inference"] = {"ok": False, "error": str(error)}
        _emit(report, args.json, logger)
        return 3

    elapsed = time.perf_counter() - start
    answer = (data.get("message") or {}).get("content", "").strip()

    inference_ok = bool(answer)
    report["checks"]["inference"] = {
        "ok": inference_ok,
        "latency_sec": round(elapsed, 3),
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "sample": answer[:200],
    }

    if not inference_ok:
        logger.error("Inference returned an empty response")
        _emit(report, args.json, logger)
        return 4

    report["passed"] = True
    logger.info(
        "Inference OK: %.2fs, %d output tokens",
        elapsed,
        data.get("eval_count", 0),
    )
    _emit(report, args.json, logger)
    logger.info("ALL CHECKS PASSED")
    return 0


def _emit(report: Dict[str, Any], json_path: Path | None, logger: Any) -> None:
    """Optionally persist the report and log a concise summary."""
    if json_path is not None:
        write_json(json_path, report)
        logger.info("Report written to %s", json_path)


if __name__ == "__main__":
    sys.exit(main())
