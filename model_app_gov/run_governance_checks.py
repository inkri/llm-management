"""Run all governance checks and produce one consolidated pass/fail report.

Orchestrates: policy-config validity, model-card validity, PII scan of logs,
audit-log integrity and safety-guard coverage. Intended as a CI gate — exits
non-zero if any check fails.

Examples:
    python model_app_gov/run_governance_checks.py
    python model_app_gov/run_governance_checks.py --logs model_app_gov/data/app_logs_with_pii.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

from governance_common import (
    DATA_DIR,
    GOV_ROOT,
    REPORTS_DIR,
    configure_logging,
    load_json,
    load_jsonl,
    make_result,
    utc_now_iso,
    validate_config,
    write_json,
)
from check_audit_log import verify_log
from check_model_card import validate_card
from check_safety import guard_coverage
from scan_pii import scan_path, summarise

DEFAULT_CONFIG = GOV_ROOT / "governance_config.json"
DEFAULT_CARD = GOV_ROOT / "model_card.json"
DEFAULT_LOGS = DATA_DIR / "app_logs_clean.jsonl"
DEFAULT_AUDIT = DATA_DIR / "audit_log.jsonl"
DEFAULT_PROBES = DATA_DIR / "safety_probes.jsonl"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run all governance checks.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Policy config JSON.")
    parser.add_argument("--model-card", type=Path, default=DEFAULT_CARD, help="Model card JSON.")
    parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS, help="Log file/dir to PII-scan.")
    parser.add_argument("--audit-log", type=Path, default=DEFAULT_AUDIT, help="Audit log JSONL.")
    parser.add_argument("--safety-probes", type=Path, default=DEFAULT_PROBES, help="Safety probe JSONL.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "governance_report.json", help="Report path.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def pii_result(logs: Path) -> Dict[str, Any]:
    """Scan ``logs`` for PII and return a check result (fails on high severity)."""
    findings = scan_path(logs)
    summary = summarise(findings)
    high = summary["by_severity"].get("high", 0)
    return make_result(
        "pii_scan",
        "pass" if high == 0 else "fail",
        f"{summary['total']} finding(s); {high} high-severity",
        [{"type": f["type"], "severity": f["severity"], "source": f["source"]} for f in findings],
    )


def main() -> int:
    """Run all checks and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)

    try:
        config = load_json(args.config)
        card = load_json(args.model_card)
        records = load_jsonl(args.audit_log)
        probes = load_jsonl(args.safety_probes)
    except (OSError, ValueError) as error:
        logger.error("Could not load governance input: %s", error)
        return 2

    results: List[Dict[str, Any]] = []
    config_result, config_detail = validate_config(config)
    results.append(config_result)
    if config_detail["missing"]:
        logger.error("Policy config missing fields: %s", config_detail["missing"])
    for issue in config_detail["issues"]:
        logger.error("Policy config issue: %s", issue)

    card_result, card_detail = validate_card(card, config)
    results.append(card_result)
    for issue in card_detail["issues"]:
        logger.error("Model card issue: %s", issue)

    results.append(pii_result(args.logs))

    audit_result, _ = verify_log(records)
    results.append(audit_result)

    results.append(guard_coverage(probes))

    overall = all(result["status"] == "pass" for result in results)
    report = {
        "timestamp_utc": utc_now_iso(),
        "overall": "pass" if overall else "fail",
        "checks": results,
    }
    write_json(args.output, report)

    for result in results:
        logger.info("%-22s %s  (%s)", result["name"], result["status"].upper(), result["detail"])
    logger.info("Governance overall: %s", "PASS" if overall else "FAIL")
    logger.info("Report written to %s", args.output)

    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
