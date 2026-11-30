"""Scan files or logs for PII and secrets, with masking and optional redaction.

Detects emails, phone numbers, SSNs, credit cards (Luhn-validated), IPs, AWS
keys, OpenAI-style keys and generic ``api_key=...``/``password=...`` secrets.
Reported values are masked; raw secrets are never written to the report.

Exits non-zero when any high-severity finding exists, so it can gate CI.

Examples:
    python model_app_gov/scan_pii.py --path model_app_gov/data/app_logs_with_pii.jsonl
    python model_app_gov/scan_pii.py --path model_app_gov/data/app_logs_with_pii.jsonl --redact
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from governance_common import (
    DATA_DIR,
    REPORTS_DIR,
    configure_logging,
    find_pii,
    redact_pii,
    utc_now_iso,
    write_json,
)

DEFAULT_TARGET = DATA_DIR / "app_logs_with_pii.jsonl"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Scan files/logs for PII and secrets.")
    parser.add_argument("--path", type=Path, default=DEFAULT_TARGET, help="File or directory to scan.")
    parser.add_argument("--redact", action="store_true", help="Print a redacted version (single-file only).")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "pii_scan.json", help="Report path.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def scan_text(text: str, source: str) -> List[Dict[str, Any]]:
    """Return PII findings for ``text`` annotated with ``source``."""
    return [{"source": source, **finding} for finding in find_pii(text)]


def scan_path(path: Path) -> List[Dict[str, Any]]:
    """Scan a file or all files under a directory for PII/secrets."""
    findings: List[Dict[str, Any]] = []
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for file in files:
        try:
            lines = file.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line_number, line in enumerate(lines, start=1):
            for finding in find_pii(line):
                findings.append({"source": str(file), "line": line_number, **finding})
    return findings


def summarise(findings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate findings by severity and type."""
    by_severity: Dict[str, int] = {}
    by_type: Dict[str, int] = {}
    for finding in findings:
        by_severity[finding["severity"]] = by_severity.get(finding["severity"], 0) + 1
        by_type[finding["type"]] = by_type.get(finding["type"], 0) + 1
    return {"total": len(findings), "by_severity": by_severity, "by_type": by_type}


def main() -> int:
    """Scan the target and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)

    if not args.path.exists():
        logger.error("Target not found: %s", args.path)
        return 2

    findings = scan_path(args.path)
    summary = summarise(findings)

    if args.redact and args.path.is_file():
        redacted, _ = redact_pii(args.path.read_text(encoding="utf-8", errors="ignore"))
        print(redacted)

    report = {
        "timestamp_utc": utc_now_iso(),
        "target": str(args.path),
        "summary": summary,
        "findings": findings,
    }
    write_json(args.output, report)

    logger.info("PII scan: %d finding(s) %s", summary["total"], summary["by_severity"])
    high = summary["by_severity"].get("high", 0)
    if high:
        logger.error("%d high-severity finding(s) require action", high)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
