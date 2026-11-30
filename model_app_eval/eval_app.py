"""Application-level evaluation for the LLM-backed classifier apps.

Runs a labeled dataset through the sentiment or classification app and reports
task-level metrics: accuracy, macro/weighted F1, per-class precision/recall/F1,
a confusion matrix, parse-failure rate and average latency. Optionally logs the
run to MLflow. Exits non-zero when accuracy falls below ``--min-accuracy``.

This evaluates the *application outcome* (did the app return the right label),
complementing the model-level ``eval_model.py``.

Examples:
    python model_app_eval/eval_app.py --task sentiment
    python model_app_eval/eval_app.py --task classification --min-accuracy 0.8 --mlflow
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app_common import (
    SENTIMENT_LABELS,
    TOPIC_LABELS,
    build_session,
    classify_sentiment,
    classify_topic,
    configure_logging,
    load_settings,
    utc_now_iso,
    write_json,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

DATASETS = {
    "sentiment": DATA_DIR / "sentiment_eval.jsonl",
    "classification": DATA_DIR / "classification_eval.jsonl",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Application-level evaluation for LLM classifiers.")
    parser.add_argument("--task", choices=("sentiment", "classification"), required=True, help="App to evaluate.")
    parser.add_argument("--dataset", type=Path, default=None, help="JSONL dataset (defaults per task).")
    parser.add_argument("--labels", default=",".join(TOPIC_LABELS), help="Allowed labels (classification only).")
    parser.add_argument("--output", type=Path, default=None, help="Report path (defaults per task).")
    parser.add_argument("--min-accuracy", type=float, default=0.0, help="Fail (exit 1) below this accuracy.")
    parser.add_argument("--mlflow", action="store_true", help="Log the run to MLflow.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    args = parser.parse_args()
    if args.dataset is None:
        args.dataset = DATASETS[args.task]
    if args.output is None:
        args.output = REPORTS_DIR / f"app_eval_{args.task}.json"
    return args


def load_dataset(path: Path, labels: Sequence[str]) -> List[Dict[str, Any]]:
    """Load and validate a labeled dataset.

    Raises:
        FileNotFoundError: If the dataset does not exist.
        ValueError: On invalid JSON, missing fields, or labels outside ``labels``.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    allowed = set(labels)
    cases: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error
            if "text" not in item or "label" not in item:
                raise ValueError(f"Line {line_number} must contain 'text' and 'label'")
            if item["label"] not in allowed:
                raise ValueError(f"Line {line_number} label {item['label']!r} not in {sorted(allowed)}")
            cases.append(item)

    if not cases:
        raise ValueError(f"No cases found in {path}")
    return cases


def classification_metrics(
    y_true: List[str],
    y_pred: List[Optional[str]],
    labels: Sequence[str],
) -> Dict[str, Any]:
    """Compute classification metrics, treating invalid predictions as errors.

    Returns accuracy, macro/weighted F1, per-class precision/recall/F1/support,
    a confusion matrix (rows = true, columns = predicted + ``<invalid>``) and
    parse-failure statistics.
    """
    total = len(y_true)
    correct = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred)
    accuracy = correct / total if total else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if p == label and t != label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(labels) if labels else 0.0
    weighted_f1 = (
        sum(v["f1"] * v["support"] for v in per_class.values()) / total if total else 0.0
    )

    columns = list(labels) + ["<invalid>"]
    confusion = {truth: {col: 0 for col in columns} for truth in labels}
    for truth, pred in zip(y_true, y_pred):
        column = pred if pred in labels else "<invalid>"
        if truth in confusion:
            confusion[truth][column] += 1

    parse_failures = sum(1 for pred in y_pred if pred is None)
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "parse_failures": parse_failures,
        "parse_failure_rate": round(parse_failures / total, 4) if total else 0.0,
    }


def main() -> int:
    """Run the app evaluation and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)
    settings = load_settings()
    session = build_session()

    if args.task == "sentiment":
        labels: Tuple[str, ...] = SENTIMENT_LABELS
        classify = lambda text: classify_sentiment(session, settings, text)  # noqa: E731
    else:
        labels = tuple(label.strip() for label in args.labels.split(",") if label.strip())
        if not labels:
            logger.error("No labels provided")
            return 2
        classify = lambda text: classify_topic(session, settings, text, labels)  # noqa: E731

    try:
        cases = load_dataset(args.dataset, labels)
    except (FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 2

    logger.info("Evaluating %s app on %d case(s)", args.task, len(cases))

    y_true: List[str] = []
    y_pred: List[Optional[str]] = []
    latencies: List[float] = []
    results: List[Dict[str, Any]] = []

    for case in cases:
        try:
            outcome = classify(case["text"])
            predicted = outcome["label"]
            latency = outcome["latency_sec"]
            raw = outcome.get("raw", "")
            latencies.append(latency)
        except Exception as error:  # noqa: BLE001 - record and continue
            predicted, latency, raw = None, None, ""
            logger.warning("App call failed: %s", error)

        y_true.append(case["label"])
        y_pred.append(predicted)
        results.append({
            "text": case["text"],
            "expected": case["label"],
            "predicted": predicted,
            "correct": predicted == case["label"],
            "latency_sec": latency,
            "raw": (raw or "")[:200],
        })

    metrics = classification_metrics(y_true, y_pred, labels)
    metrics["avg_latency_sec"] = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    metrics["min_accuracy"] = args.min_accuracy

    report = {
        "timestamp_utc": utc_now_iso(),
        "task": args.task,
        "model": settings.model,
        "labels": list(labels),
        "summary": metrics,
        "results": results,
    }
    write_json(args.output, report)

    logger.info(
        "%s: accuracy=%.2f%% macro_f1=%.3f parse_failure_rate=%.2f%%",
        args.task, metrics["accuracy"] * 100, metrics["macro_f1"], metrics["parse_failure_rate"] * 100,
    )
    logger.info("Report written to %s", args.output)

    if args.mlflow:
        _log_to_mlflow(settings, args.task, metrics, list(labels), args.dataset.name, args.output, logger)

    if metrics["accuracy"] < args.min_accuracy:
        logger.error("Accuracy %.2f%% below threshold %.2f%%", metrics["accuracy"] * 100, args.min_accuracy * 100)
        return 1
    return 0


def _log_to_mlflow(
    settings: Any,
    task: str,
    metrics: Dict[str, Any],
    labels: List[str],
    dataset_name: str,
    report_path: Path,
    logger: Any,
) -> None:
    """Log app-eval metrics, params and report artifact to MLflow."""
    try:
        import mlflow

        from mlflow_utils import configure_mlflow, log_model_identity, log_report

        configure_mlflow(settings)
        with mlflow.start_run(run_name=f"app-eval-{task}"):
            mlflow.log_params({
                "task": task,
                "dataset": dataset_name,
                "labels": ",".join(labels),
            })
            log_model_identity(settings)
            mlflow.log_metrics({
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "parse_failure_rate": metrics["parse_failure_rate"],
                "avg_latency_sec": metrics["avg_latency_sec"],
            })
            mlflow.set_tags({"run_type": "app_eval", "task": task})
            log_report(report_path)
        logger.info("Logged app-eval run to MLflow")
    except Exception as error:  # noqa: BLE001 - tracking must not break evaluation
        logger.warning("MLflow logging skipped: %s", error)


if __name__ == "__main__":
    sys.exit(main())
