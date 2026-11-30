"""Prepare and clean a fine-tuning dataset.

Validates records, normalises them to a canonical ``{instruction,input,output}`` shape,
removes duplicates, optionally scrubs PII, decontaminates against a held-out eval set,
splits into train/validation, and writes a dataset card. Runs with the standard library.

Examples
--------
    python model_finetuning/prepare_dataset.py --input model_finetuning/data/sft_qa.jsonl
    python model_finetuning/prepare_dataset.py --input raw.jsonl --eval evalset.jsonl --scrub-pii
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List

from ft_common import (
    REPORTS_DIR,
    ensure_dir,
    load_settings,
    configure_logging,
    read_jsonl,
    split_records,
    to_prompt_answer,
    utc_now_iso,
    write_json,
    write_jsonl,
)

_PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "api_key": re.compile(r"\b(?:sk|pk|api)[-_][A-Za-z0-9]{16,}\b", re.IGNORECASE),
    "phone": re.compile(r"\+?\d[\d\s().-]{7,}\d"),
}


def scrub_pii(text: str) -> str:
    """Mask common PII patterns in ``text``."""
    for name, pattern in _PII_PATTERNS.items():
        text = pattern.sub(f"[REDACTED_{name.upper()}]", text)
    return text


def _normalise(record: Dict[str, Any]) -> Dict[str, Any] | None:
    """Convert a record to canonical form or return ``None`` if invalid."""
    prompt, answer = to_prompt_answer(record)
    if not prompt.strip() or not answer.strip():
        return None
    row = {"prompt": prompt.strip(), "output": answer.strip()}
    if "instruction" in record:
        row["instruction"] = str(record["instruction"]).strip()
        row["input"] = str(record.get("input", "")).strip()
    return row


def _key(row: Dict[str, Any]) -> str:
    return f"{row['prompt'].casefold()}||{row['output'].casefold()}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a fine-tuning dataset.")
    parser.add_argument("--input", required=True, help="Raw JSONL dataset")
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "data" / "prepared"))
    parser.add_argument("--eval", default=None, help="Held-out eval JSONL for decontamination")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--scrub-pii", action="store_true")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    raw = read_jsonl(args.input)
    stats: Dict[str, Any] = {"source": str(args.input), "raw_records": len(raw)}

    # 1) normalise + validate
    normalised: List[Dict[str, Any]] = []
    invalid = 0
    too_long = 0
    for record in raw:
        row = _normalise(record)
        if row is None:
            invalid += 1
            continue
        if len(row["prompt"]) + len(row["output"]) > args.max_chars:
            too_long += 1
            continue
        normalised.append(row)
    stats["invalid_or_empty"] = invalid
    stats["dropped_too_long"] = too_long

    # 2) optional PII scrub
    if args.scrub_pii:
        for row in normalised:
            row["prompt"] = scrub_pii(row["prompt"])
            row["output"] = scrub_pii(row["output"])
        stats["pii_scrubbed"] = True

    # 3) decontaminate against eval set
    contamination = 0
    if args.eval:
        eval_rows = read_jsonl(args.eval)
        eval_keys = set()
        for record in eval_rows:
            row = _normalise(record)
            if row:
                eval_keys.add(_key(row))
                eval_keys.add(row["prompt"].casefold())
        kept = []
        for row in normalised:
            if _key(row) in eval_keys or row["prompt"].casefold() in eval_keys:
                contamination += 1
            else:
                kept.append(row)
        normalised = kept
    stats["decontaminated"] = contamination

    # 4) deduplicate
    seen = set()
    deduped: List[Dict[str, Any]] = []
    duplicates = 0
    for row in normalised:
        key = _key(row)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        deduped.append(row)
    stats["duplicates_removed"] = duplicates

    # 5) split
    train, val = split_records(deduped, args.val_size, args.seed)
    stats["train"] = len(train)
    stats["val"] = len(val)

    lengths = [len(r["prompt"]) + len(r["output"]) for r in deduped]
    stats["chars"] = {
        "min": min(lengths) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "avg": round(sum(lengths) / len(lengths), 1) if lengths else 0,
    }

    # 6) write outputs
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)

    card = {
        "created_at": utc_now_iso(),
        "name": Path(args.input).stem,
        "seed": args.seed,
        "val_size": args.val_size,
        "max_chars": args.max_chars,
        "stats": stats,
        "schema": ["prompt", "output"],
        "notes": "Canonical records are {prompt, output}; source instruction/input preserved when present.",
    }
    write_json(out_dir / "dataset_card.json", card)

    ensure_dir(REPORTS_DIR)
    write_json(REPORTS_DIR / "prepare_dataset.json", card)

    print(f"raw={len(raw)} train={len(train)} val={len(val)} duplicates={duplicates} "
          f"contamination={contamination} invalid={invalid} too_long={too_long}")
    print(f"wrote: {out_dir / 'train.jsonl'}, {out_dir / 'val.jsonl'}, {out_dir / 'dataset_card.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
