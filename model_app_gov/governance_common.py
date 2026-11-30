"""Shared helpers for LLM governance checks.

Provides PII/secret detection with masking, policy-config and artifact
validation, report helpers and filesystem utilities. Reuses the project's
``scripts/common.py`` (logging, settings) via a small path bootstrap so the
governance checks stay consistent with the rest of the project.

This is a library; runnable entry points are ``check_model_card.py``,
``scan_pii.py``, ``check_safety.py``, ``check_audit_log.py`` and
``run_governance_checks.py``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from common import (  # noqa: E402
    build_session,
    configure_logging,
    ensure_dir,
    load_settings,
    utc_now_iso,
    write_json,
)

GOV_ROOT = Path(__file__).resolve().parent
DATA_DIR = GOV_ROOT / "data"
REPORTS_DIR = GOV_ROOT / "reports"

RISK_TIERS: Tuple[str, ...] = ("minimal", "limited", "high", "unacceptable")
APPROVAL_STATUSES: Tuple[str, ...] = ("approved", "pending", "rejected")

CONFIG_REQUIRED: Tuple[str, ...] = (
    "organization",
    "policy_version",
    "risk_tier",
    "intended_use",
    "data_classification",
    "pii_redaction_required",
    "log_retention_days",
    "human_oversight_required",
    "approved_models",
    "audit_logging_enabled",
)

PII_PATTERNS: Dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(
        r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)"
    ),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    "generic_secret": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|password)\b\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{8,})"
    ),
}

SEVERITY: Dict[str, str] = {
    "ssn": "high",
    "credit_card": "high",
    "aws_key": "high",
    "openai_key": "high",
    "generic_secret": "high",
    "email": "medium",
    "phone": "medium",
    "ipv4": "low",
}


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON object from ``path``."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load a JSONL file, skipping blank lines."""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def make_result(
    name: str,
    status: str,
    detail: str,
    findings: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a standard check-result record."""
    return {
        "name": name,
        "status": status,
        "detail": detail,
        "findings": findings or [],
    }


def write_report(filename: str, data: Dict[str, Any]) -> Path:
    """Write ``data`` as JSON under the governance ``reports/`` directory."""
    return write_json(ensure_dir(REPORTS_DIR) / filename, data)


def _mask(value: str) -> str:
    """Mask a sensitive value, keeping only its first and last two characters."""
    if len(value) <= 4:
        return "*" * len(value)
    return value[:2] + "*" * (len(value) - 4) + value[-2:]


def _luhn_valid(number: str) -> bool:
    """Return True when ``number`` passes the Luhn checksum (credit cards)."""
    digits = [int(char) for char in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 16:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def find_pii(text: str) -> List[Dict[str, Any]]:
    """Return PII/secret matches in ``text`` with masked values and spans.

    Credit-card candidates are validated with the Luhn checksum to cut false
    positives. Raw values are never returned; only masked forms are included.
    """
    findings: List[Dict[str, Any]] = []
    for name, pattern in PII_PATTERNS.items():
        for match in pattern.finditer(text):
            value = match.group(0)
            if name == "credit_card" and not _luhn_valid(value):
                continue
            if name == "generic_secret" and match.lastindex:
                value = match.group(1)
            findings.append({
                "type": name,
                "severity": SEVERITY[name],
                "match": _mask(value),
                "start": match.start(),
                "end": match.end(),
            })
    return findings


def redact_pii(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Return ``(redacted_text, findings)`` replacing matches with placeholders."""
    findings = find_pii(text)
    redacted = text
    for finding in sorted(findings, key=lambda item: item["start"], reverse=True):
        placeholder = f"[REDACTED:{finding['type'].upper()}]"
        redacted = redacted[: finding["start"]] + placeholder + redacted[finding["end"]:]
    return redacted, findings


def validate_config(config: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate a governance policy config against required fields and rules."""
    missing = [field for field in CONFIG_REQUIRED if config.get(field) in (None, "", [])]
    issues: List[str] = []

    if config.get("risk_tier") not in RISK_TIERS:
        issues.append(f"risk_tier '{config.get('risk_tier')}' not in {RISK_TIERS}")

    retention = config.get("log_retention_days")
    if not isinstance(retention, int) or retention <= 0:
        issues.append("log_retention_days must be a positive integer")

    approved = config.get("approved_models")
    if not isinstance(approved, list) or not approved:
        issues.append("approved_models must be a non-empty list")

    passed = not missing and not issues
    findings: List[Dict[str, Any]] = []
    if missing:
        findings.append({"type": "missing_fields", "fields": missing})
    if issues:
        findings.append({"type": "issues", "issues": issues})

    result = make_result(
        "policy_config",
        "pass" if passed else "fail",
        "policy config valid" if passed else "policy config has problems",
        findings,
    )
    return result, {"missing": missing, "issues": issues}


__all__ = [
    "GOV_ROOT",
    "DATA_DIR",
    "REPORTS_DIR",
    "RISK_TIERS",
    "APPROVAL_STATUSES",
    "CONFIG_REQUIRED",
    "build_session",
    "configure_logging",
    "ensure_dir",
    "load_settings",
    "utc_now_iso",
    "write_json",
    "load_json",
    "load_jsonl",
    "make_result",
    "write_report",
    "find_pii",
    "redact_pii",
    "validate_config",
]
