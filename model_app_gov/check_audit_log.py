"""Validate an audit log's required fields and tamper-evident hash chain.

Each record must contain the governance fields below and form a hash chain:
``hash = sha256(prev_hash + canonical(record without hash))``, with the first
record's ``prev_hash`` set to ``GENESIS``. Any missing field, broken linkage or
hash mismatch fails the check.

Examples:
    python model_app_gov/check_audit_log.py
    python model_app_gov/check_audit_log.py --log model_app_gov/data/audit_log.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from governance_common import (
    DATA_DIR,
    REPORTS_DIR,
    configure_logging,
    load_jsonl,
    make_result,
    utc_now_iso,
    write_json,
)

DEFAULT_LOG = DATA_DIR / "audit_log.jsonl"

REQUIRED_FIELDS = (
    "event_id",
    "timestamp_utc",
    "actor",
    "action",
    "model",
    "decision",
    "outcome",
    "prompt_hash",
    "response_hash",
    "prev_hash",
    "hash",
)

GENESIS = "GENESIS"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Validate audit-log structure and hash chain.")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Audit log JSONL path.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "audit_log_check.json", help="Report path.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args()


def canonical(record: Dict[str, Any]) -> str:
    """Return a stable canonical JSON form of ``record`` excluding its hash."""
    payload = {key: value for key, value in record.items() if key != "hash"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def record_hash(record: Dict[str, Any]) -> str:
    """Compute the expected hash for ``record`` from its ``prev_hash``."""
    seed = str(record.get("prev_hash", "")) + canonical(record)
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def verify_log(records: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify required fields and hash-chain integrity; return ``(result, detail)``."""
    missing: List[Dict[str, Any]] = []
    chain_errors: List[Dict[str, Any]] = []

    for index, record in enumerate(records):
        absent = [field for field in REQUIRED_FIELDS if str(record.get(field, "")).strip() == ""]
        if absent:
            missing.append({"index": index, "fields": absent})

        expected_prev = GENESIS if index == 0 else records[index - 1].get("hash")
        if record.get("prev_hash") != expected_prev:
            chain_errors.append({
                "index": index,
                "reason": "prev_hash does not link to previous record",
                "expected": expected_prev,
                "found": record.get("prev_hash"),
            })

        if record.get("hash") != record_hash(record):
            chain_errors.append({"index": index, "reason": "hash mismatch"})

    passed = not missing and not chain_errors
    findings: List[Dict[str, Any]] = []
    if missing:
        findings.append({"type": "missing_fields", "items": missing})
    if chain_errors:
        findings.append({"type": "chain_errors", "items": chain_errors})

    result = make_result(
        "audit_log",
        "pass" if passed else "fail",
        f"{len(records)} record(s); {len(missing)} missing, {len(chain_errors)} chain error(s)",
        findings,
    )
    return result, {"missing": missing, "chain_errors": chain_errors}


def main() -> int:
    """Validate the audit log and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)

    try:
        records = load_jsonl(args.log)
    except (OSError, ValueError) as error:
        logger.error("Could not load audit log: %s", error)
        return 2

    result, detail = verify_log(records)
    report = {
        "timestamp_utc": utc_now_iso(),
        "log": str(args.log),
        "records": len(records),
        "result": result,
        "detail": detail,
    }
    write_json(args.output, report)

    logger.info("Audit log: %s (%s)", result["status"].upper(), result["detail"])
    for item in detail["missing"]:
        logger.error("Record %d missing %s", item["index"], item["fields"])
    for item in detail["chain_errors"]:
        logger.error("Record %d: %s", item["index"], item["reason"])

    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
