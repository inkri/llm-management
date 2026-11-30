"""Verify MLflow connectivity and log real model identity.

Confirms the tracking server is reachable, that an experiment can be created
or selected, and that a run can record real metadata about the locally
installed Ollama model (name, digest, size, quantisation). No fabricated
metrics are logged - this is a connectivity/identity smoke test.

Start the MLflow server first (see ``RUNBOOK.md``), then run:
    python scripts/mlflow_test.py
    python scripts/mlflow_test.py --tracking-uri http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import sys

import requests

from common import (
    build_session,
    configure_logging,
    fetch_ollama_models,
    find_model_info,
    load_settings,
    utc_now_iso,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Verify MLflow connectivity and log model identity.")
    parser.add_argument("--tracking-uri", default=settings.mlflow_tracking_uri, help="MLflow tracking URI.")
    parser.add_argument("--experiment", default=settings.mlflow_experiment, help="MLflow experiment name.")
    parser.add_argument("--model", default=settings.model, help="Model tag to record identity for.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    return parser.parse_args()


def main() -> int:
    """Run the connectivity test and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)

    try:
        import mlflow
    except ImportError:
        logger.error("mlflow is not installed. Run: pip install mlflow")
        return 2

    settings = load_settings()

    try:
        model_info = find_model_info(
            fetch_ollama_models(build_session(), settings.ollama_url),
            args.model,
        )
    except requests.RequestException as error:
        logger.warning("Ollama unreachable, recording model name only: %s", error)
        model_info = None

    try:
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name="mlflow-connectivity-test"):
            from mlflow_utils import log_model_identity

            log_model_identity(settings, model_info)
            mlflow.set_tags({
                "environment": "local",
                "project": "local-llm-engineering",
                "run_type": "connectivity-test",
                "timestamp_utc": utc_now_iso(),
            })
            mlflow.log_text(
                "MLflow connectivity test. Records real model identity only; "
                "no fabricated metrics are logged.",
                "notes.txt",
            )
    except Exception as error:  # noqa: BLE001 - report any tracking failure
        logger.error("MLflow test failed: %s", error)
        return 1

    logger.info("MLflow OK: experiment '%s' on %s", args.experiment, args.tracking_uri)
    if model_info:
        logger.info(
            "Logged model identity: %s (digest=%s)",
            args.model,
            model_info.get("digest", "unknown"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
