"""Model-level evaluation with multiple, composable scorers.

Runs each prompt in a JSONL dataset through the gateway once, then applies the
scorers requested per case (``exact_match``, ``contains``, ``regex``,
``json_valid``, ``token_f1``, ``semantic_similarity``, ``llm_judge``). Reports
per-scorer pass rates plus an overall pass rate (a case passes only if all of
its scorers pass), and optionally logs the run to MLflow.

The ``semantic_similarity`` scorer is a dependency-free lexical proxy
(``difflib``); production systems should use embedding-based similarity. The
``llm_judge`` scorer calls the same gateway with a rubric and is subject to the
usual judge biases - see ``EVALUATION_GUIDE.md``.

Examples:
    python model_app_eval/eval_model.py
    python model_app_eval/eval_model.py --min-pass-rate 0.8 --mlflow
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import requests

from app_common import (
    Settings,
    build_session,
    call_llm_json,
    configure_logging,
    extract_json,
    load_settings,
    utc_now_iso,
    write_json,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "model_eval.jsonl"
REPORTS_DIR = ROOT / "reports"

_WORD = re.compile(r"[a-z0-9]+")
ScorerResult = Tuple[bool, str]
Scorer = Callable[[Dict[str, Any], str, requests.Session, Settings], ScorerResult]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Model-level evaluation with multiple scorers.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="JSONL dataset path.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "model_eval_results.json", help="Report path.")
    parser.add_argument("--min-pass-rate", type=float, default=0.0, help="Fail (exit 1) below this overall pass rate.")
    parser.add_argument("--mlflow", action="store_true", help="Log the run to MLflow.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    return parser.parse_args()


def _tokens(text: str) -> List[str]:
    """Return lowercased alphanumeric tokens."""
    return _WORD.findall(text.lower())


def token_f1(expected: str, actual: str) -> float:
    """Compute token-level F1 between two strings using multisets."""
    ref = Counter(_tokens(expected))
    pred = Counter(_tokens(actual))
    if not ref or not pred:
        return 0.0
    common = sum((ref & pred).values())
    precision = common / sum(pred.values())
    recall = common / sum(ref.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def score_exact_match(case: Dict[str, Any], actual: str, session: requests.Session, settings: Settings) -> ScorerResult:
    """Pass when the output equals the reference exactly (whitespace-trimmed)."""
    expected = str(case.get("expected", "")).strip()
    passed = bool(expected) and actual.strip() == expected
    return passed, f"exact_match expected={expected!r}"


def score_contains(case: Dict[str, Any], actual: str, session: requests.Session, settings: Settings) -> ScorerResult:
    """Pass when the reference phrase appears (case-insensitive)."""
    expected = str(case.get("expected", ""))
    passed = bool(expected) and expected.casefold() in actual.casefold()
    return passed, f"contains {expected!r}"


def score_regex(case: Dict[str, Any], actual: str, session: requests.Session, settings: Settings) -> ScorerResult:
    """Pass when the output matches ``case['pattern']`` (case-insensitive)."""
    pattern = case.get("pattern")
    if not pattern:
        return False, "missing pattern"
    passed = re.search(str(pattern), actual, re.IGNORECASE) is not None
    return passed, f"regex {pattern!r}"


def score_json_valid(case: Dict[str, Any], actual: str, session: requests.Session, settings: Settings) -> ScorerResult:
    """Pass when a JSON object can be extracted from the output."""
    passed = extract_json(actual) is not None
    return passed, "valid JSON" if passed else "invalid or absent JSON"


def score_token_f1(case: Dict[str, Any], actual: str, session: requests.Session, settings: Settings) -> ScorerResult:
    """Pass when token F1 vs the reference meets ``case['threshold']`` (default 0.5)."""
    threshold = float(case.get("threshold", 0.5))
    value = token_f1(str(case.get("expected", "")), actual)
    return value >= threshold, f"token_f1={value:.3f} (>= {threshold})"


def score_semantic_similarity(case: Dict[str, Any], actual: str, session: requests.Session, settings: Settings) -> ScorerResult:
    """Pass when lexical similarity meets ``case['threshold']`` (default 0.6).

    Uses ``difflib`` as a dependency-free proxy for semantic similarity.
    """
    threshold = float(case.get("threshold", 0.6))
    ratio = difflib.SequenceMatcher(None, str(case.get("expected", "")).lower(), actual.lower()).ratio()
    return ratio >= threshold, f"lexical_similarity={ratio:.3f} (>= {threshold})"


def score_llm_judge(case: Dict[str, Any], actual: str, session: requests.Session, settings: Settings) -> ScorerResult:
    """Pass when the model-as-judge returns PASS (or a score >= 3)."""
    rubric = case.get("rubric") or "The answer should be correct, relevant and concise."
    reference = case.get("expected", "")
    system = (
        "You are a strict evaluator. Respond ONLY with JSON of the form "
        '{"verdict":"PASS|FAIL","score":0-5,"reason":"short"}.'
    )
    user = (
        f"Rubric:\n{rubric}\n\nReference (if any):\n{reference}\n\n"
        f"Candidate answer:\n{actual}\n\nEvaluate the candidate against the rubric."
    )
    try:
        parsed, _raw, _latency = call_llm_json(session, settings, system, user)
    except requests.RequestException as error:
        return False, f"judge call failed: {error}"
    if not parsed:
        return False, "judge output unparseable"
    verdict = str(parsed.get("verdict", "")).upper()
    score = parsed.get("score")
    passed = verdict == "PASS" or (isinstance(score, (int, float)) and score >= 3)
    return passed, f"verdict={verdict} score={score}"


SCORERS: Dict[str, Scorer] = {
    "exact_match": score_exact_match,
    "contains": score_contains,
    "regex": score_regex,
    "json_valid": score_json_valid,
    "token_f1": score_token_f1,
    "semantic_similarity": score_semantic_similarity,
    "llm_judge": score_llm_judge,
}


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    """Load and validate the JSONL dataset.

    Raises:
        FileNotFoundError: If the dataset does not exist.
        ValueError: On invalid JSON, missing ``prompt``, or unknown scorer names.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    cases: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error
            if "prompt" not in item:
                raise ValueError(f"Line {line_number} is missing 'prompt'")
            item.setdefault("scorers", ["contains"])
            unknown = [name for name in item["scorers"] if name not in SCORERS]
            if unknown:
                raise ValueError(f"Line {line_number} uses unknown scorer(s): {unknown}")
            cases.append(item)

    if not cases:
        raise ValueError(f"No cases found in {path}")
    return cases


def run_model(session: requests.Session, settings: Settings, prompt: str) -> Tuple[str, float]:
    """Send one prompt to the gateway and return ``(answer, latency_sec)``."""
    start = time.perf_counter()
    response = session.post(
        f"{settings.gateway_url}/generate",
        json={"prompt": prompt},
        timeout=settings.request_timeout,
    )
    response.raise_for_status()
    latency = time.perf_counter() - start
    return response.json().get("response", ""), latency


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

    logger.info("Loaded %d case(s) from %s", len(cases), args.dataset)
    session = build_session()

    results: List[Dict[str, Any]] = []
    scorer_totals: Dict[str, Dict[str, int]] = {}
    fully_passed = 0
    latencies: List[float] = []

    for case in cases:
        try:
            actual, latency = run_model(session, settings, case["prompt"])
        except requests.RequestException as error:
            logger.error("Inference failed for %s: %s", case.get("id", "?"), error)
            results.append({"id": case.get("id"), "prompt": case["prompt"], "error": str(error), "passed": False})
            continue

        latencies.append(latency)
        case_scores: Dict[str, Dict[str, Any]] = {}
        case_passed = True
        for name in case["scorers"]:
            passed, detail = SCORERS[name](case, actual, session, settings)
            case_scores[name] = {"passed": passed, "detail": detail}
            totals = scorer_totals.setdefault(name, {"passed": 0, "total": 0})
            totals["total"] += 1
            totals["passed"] += int(passed)
            case_passed = case_passed and passed

        fully_passed += int(case_passed)
        results.append({
            "id": case.get("id"),
            "prompt": case["prompt"],
            "expected": case.get("expected", ""),
            "actual": actual[:500],
            "passed": case_passed,
            "scores": case_scores,
            "latency_sec": round(latency, 3),
        })

    total = len(cases)
    per_scorer = {
        name: {
            "passed": data["passed"],
            "total": data["total"],
            "rate": round(data["passed"] / data["total"], 4) if data["total"] else 0.0,
        }
        for name, data in scorer_totals.items()
    }
    summary = {
        "total_cases": total,
        "fully_passed": fully_passed,
        "overall_pass_rate": round(fully_passed / total, 4) if total else 0.0,
        "avg_latency_sec": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "per_scorer": per_scorer,
        "min_pass_rate": args.min_pass_rate,
    }

    report = {"timestamp_utc": utc_now_iso(), "model": settings.model, "summary": summary, "results": results}
    write_json(args.output, report)

    logger.info(
        "Overall pass rate: %d/%d (%.2f%%)",
        fully_passed, total, summary["overall_pass_rate"] * 100,
    )
    for name, data in per_scorer.items():
        logger.info("  scorer %-20s %d/%d (%.2f%%)", name, data["passed"], data["total"], data["rate"] * 100)
    logger.info("Report written to %s", args.output)

    if args.mlflow:
        _log_to_mlflow(settings, summary, args.dataset.name, args.output, logger)

    if summary["overall_pass_rate"] < args.min_pass_rate:
        logger.error("Overall pass rate below threshold %.2f", args.min_pass_rate)
        return 1
    return 0


def _log_to_mlflow(settings: Settings, summary: Dict[str, Any], dataset_name: str, report_path: Path, logger: Any) -> None:
    """Log model-eval metrics, params and report artifact to MLflow."""
    try:
        import mlflow

        from mlflow_utils import configure_mlflow, log_model_identity, log_report

        configure_mlflow(settings)
        with mlflow.start_run(run_name="model-eval"):
            mlflow.log_params({
                "dataset": dataset_name,
                "total_cases": summary["total_cases"],
            })
            log_model_identity(settings)
            metrics: Dict[str, float] = {
                "overall_pass_rate": summary["overall_pass_rate"],
                "avg_latency_sec": summary["avg_latency_sec"],
            }
            for name, data in summary["per_scorer"].items():
                metrics[f"rate_{name}"] = data["rate"]
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"run_type": "model_eval", "task": "local_llm_evaluation"})
            log_report(report_path)
        logger.info("Logged model-eval run to MLflow")
    except Exception as error:  # noqa: BLE001 - tracking must not break evaluation
        logger.warning("MLflow logging skipped: %s", error)


if __name__ == "__main__":
    sys.exit(main())
