"""Prompt-based adaptation baseline: zero-shot vs few-shot, before/after.

The cheapest "fine-tuning alternative". It uses examples from a training pool as
in-context demonstrations and measures whether few-shot prompting improves quality over
zero-shot on a held-out set. Runs against the gateway, or fully offline with ``--dry-run``.

Examples
--------
    python model_finetuning/finetune_prompt_baseline.py --dry-run
    python model_finetuning/finetune_prompt_baseline.py --k 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, List

from ft_common import (
    DATA_DIR,
    REPORTS_DIR,
    build_session,
    configure_logging,
    ensure_dir,
    load_settings,
    read_jsonl,
    score,
    split_records,
    stub_generate,
    summarise,
    to_eval_case,
    utc_now_iso,
    write_json,
)


def _make_generator(dry_run: bool) -> Callable[[str], str]:
    if dry_run:
        return lambda prompt: stub_generate(prompt)

    settings = load_settings()
    session = build_session()

    def generate(prompt: str) -> str:
        response = session.post(f"{settings.gateway_url}/generate", json={"prompt": prompt})
        response.raise_for_status()
        return str(response.json().get("response", ""))

    return generate


def _few_shot_prompt(examples: List[Dict[str, Any]], user: str) -> str:
    blocks = []
    for example in examples:
        q, a = to_eval_case(example)
        blocks.append(f"Example:\nQ: {q}\nA: {a}")
    blocks.append(f"Q: {user}\nA:")
    return "\n\n".join(blocks)


def _run(cases, build_prompt: Callable[[str], str], generate: Callable[[str], str]) -> Dict[str, Any]:
    scored: List[Dict[str, float]] = []
    samples: List[Dict[str, Any]] = []
    for user, expected in cases:
        actual = generate(build_prompt(user))
        row = score(expected, actual)
        scored.append(row)
        samples.append({"prompt": user, "expected": expected, "actual": actual, **row})
    return {"metrics": summarise(scored), "samples": samples[:5], "n": len(cases)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-shot vs few-shot prompt baseline.")
    parser.add_argument("--data", default=str(DATA_DIR / "sft_qa.jsonl"))
    parser.add_argument("--k", type=int, default=3, help="Few-shot examples")
    parser.add_argument("--limit", type=int, default=0, help="Cap eval cases (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Use an offline stub generator")
    parser.add_argument("--output", default=str(REPORTS_DIR / "prompt_baseline_report.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    configure_logging(args.log_level or load_settings().log_level)

    rows = read_jsonl(args.data)
    train_pool, eval_rows = split_records(rows, val_size=0.3, seed=args.seed)
    if args.limit > 0:
        eval_rows = eval_rows[: args.limit]
    examples = train_pool[: args.k]
    cases = [to_eval_case(r) for r in eval_rows]

    if not cases:
        raise SystemExit("No evaluation cases; provide a larger dataset.")

    generate = _make_generator(args.dry_run)
    before = _run(cases, lambda user: user, generate)
    after = _run(cases, lambda user: _few_shot_prompt(examples, user), generate)

    report = {
        "created_at": utc_now_iso(),
        "dataset": args.data,
        "mode": "dry-run" if args.dry_run else "gateway",
        "k": args.k,
        "n_eval": len(cases),
        "before_zero_shot": before["metrics"],
        "after_few_shot": after["metrics"],
        "delta": {
            metric: round(after["metrics"][metric] - before["metrics"][metric], 4)
            for metric in before["metrics"]
        },
        "samples": {"zero_shot": before["samples"], "few_shot": after["samples"]},
    }
    ensure_dir(REPORTS_DIR)
    write_json(Path(args.output), report)

    print(f"mode={report['mode']} k={args.k} eval={len(cases)}")
    print(f"{'metric':<14}{'zero-shot':>12}{'few-shot':>12}{'delta':>10}")
    for metric in ("exact_match", "contains", "token_f1"):
        print(
            f"{metric:<14}{before['metrics'][metric]:>12.3f}"
            f"{after['metrics'][metric]:>12.3f}{report['delta'][metric]:>+10.3f}"
        )
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
