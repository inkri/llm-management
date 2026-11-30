"""Validate a model card against governance requirements and policy config.

Checks required fields, risk tier, approval status/date, and (when a policy
config is supplied) that the model is approved and the risk tier is consistent.
Writes a JSON report and exits non-zero on any failure, so it can gate CI.

Examples:
    python model_app_gov/check_model_card.py
    python model_app_gov/check_model_card.py --card model_app_gov/model_card.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from governance_common import (
    APPROVAL_STATUSES,
    GOV_ROOT,
    REPORTS_DIR,
    RISK_TIERS,
    configure_logging,
    load_json,
    make_result,
    utc_now_iso,
    write_json,
)

DEFAULT_CARD = GOV_ROOT / "model_card.json"
DEFAULT_CONFIG = GOV_ROOT / "governance_config.json"

REQUIRED_FIELDS = (
    "model_name",
    "model_version",
    "model_digest",
    "provider",
    "license",
    "intended_use",
    "out_of_scope_use",
    "risk_tier",
    "data_classification",
    "owner",
    "approval_status",
    "last_reviewed",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Validate a model card for governance.")
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD, help="Model card JSON path.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Policy config JSON path.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "model_card_check.json", help="Report path.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def validate_card(
    card: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate ``card`` and return ``(result, detail)``."""
    missing = [field for field in REQUIRED_FIELDS if str(card.get(field, "")).strip() == ""]
    issues: list[str] = []

    risk = card.get("risk_tier")
    if risk not in RISK_TIERS:
        issues.append(f"risk_tier '{risk}' not in {list(RISK_TIERS)}")

    status = card.get("approval_status")
    if status not in APPROVAL_STATUSES:
        issues.append(f"approval_status '{status}' not in {list(APPROVAL_STATUSES)}")
    if status == "approved" and not str(card.get("approval_date", "")).strip():
        issues.append("approved card is missing approval_date")

    if config:
        approved = config.get("approved_models", [])
        name = card.get("model_name")
        version = card.get("model_version")
        if name not in approved and version not in approved:
            issues.append(f"model '{name}' not in policy approved_models {approved}")
        policy_risk = config.get("risk_tier")
        if policy_risk and risk != policy_risk:
            issues.append(f"card risk_tier '{risk}' != policy risk_tier '{policy_risk}'")

    passed = not missing and not issues
    findings: list[Dict[str, Any]] = []
    if missing:
        findings.append({"type": "missing_fields", "fields": missing})
    if issues:
        findings.append({"type": "issues", "issues": issues})

    result = make_result(
        "model_card",
        "pass" if passed else "fail",
        "model card valid" if passed else "model card has problems",
        findings,
    )
    return result, {"missing": missing, "issues": issues}


def main() -> int:
    """Validate the model card and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)

    try:
        card = load_json(args.card)
        config = load_json(args.config) if args.config.is_file() else None
    except (OSError, json.JSONDecodeError) as error:
        logger.error("Could not load input: %s", error)
        return 2

    result, detail = validate_card(card, config)
    report = {
        "timestamp_utc": utc_now_iso(),
        "card": str(args.card),
        "config": str(args.config) if config else None,
        "result": result,
        "detail": detail,
    }
    write_json(args.output, report)

    logger.info("Model card: %s (%s)", result["status"].upper(), result["detail"])
    if detail["missing"]:
        logger.error("Missing fields: %s", detail["missing"])
    for issue in detail["issues"]:
        logger.error("Issue: %s", issue)

    print(json.dumps(report, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
