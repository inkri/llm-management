"""Before/after evaluation of two model tags through Ollama.

Compares a **base** model against a **tuned** (LoRA-merged, DPO, or quantized) tag on
the same held-out prompts with fixed decoding, reporting quality metrics and latency so
you can judge whether the change is worth deploying. Optional MLflow logging.

Examples
--------
    python model_finetuning/evaluate_finetune.py --check
    python model_finetuning/evaluate_finetune.py --tuned-model mymodel-q4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from ft_common import (
    DATA_DIR,
    REPORTS_DIR,
    build_session,
    configure_logging,
    ensure_dir,
    load_settings,
    read_jsonl,
    score,
    summarise,
    to_eval_case,
    utc_now_iso,
    write_json,
)
from common import fetch_ollama_models, find_model_info


def _generate(session, ollama_url: str, model: str, prompt: str, timeout: float) -> Tuple[str, float]:
    start = time.perf_counter()
    response = session.post(
        f"{ollama_url}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    latency = time.perf_counter() - start
    return str((response.json().get("message") or {}).get("content", "")), latency


def _run(model: str, cases: List[Tuple[str, str]], generate: Callable[[str], Tuple[str, float]]) -> Dict[str, Any]:
    scored: List[Dict[str, float]] = []
    latencies: List[float] = []
    for user, expected in cases:
        actual, latency = generate(user)
        scored.append(score(expected, actual))
        latencies.append(latency)
    metrics = summarise(scored)
    metrics["latency_mean_sec"] = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    return {"model": model, "n": len(cases), "metrics": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description="Before/after evaluation of two Ollama model tags.")
    parser.add_argument("--base-model", default=None, help="Defaults to LLM_MODEL")
    parser.add_argument("--tuned-model", required=False, help="Fine-tuned/quantized tag to compare")
    parser.add_argument("--data", default=str(DATA_DIR / "sft_qa.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--check", action="store_true", help="Verify both models exist and exit")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--output", default=str(REPORTS_DIR / "finetune_eval.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)
    base_model = args.base_model or settings.model
    session = build_session()

    if args.check or not args.tuned_model:
        models = fetch_ollama_models(session, settings.ollama_url)
        names = [m.get("name", "") for m in models]
        found_base = find_model_info(models, base_model) is not None
        found_tuned = bool(args.tuned_model) and find_model_info(models, args.tuned_model) is not None
        print(f"available: {names}")
        print(f"base  {base_model:<30} {'present' if found_base else 'MISSING'}")
        if args.tuned_model:
            print(f"tuned {args.tuned_model:<30} {'present' if found_tuned else 'MISSING'}")
        else:
            print("tuned (not provided; pass --tuned-model)")
        if not args.tuned_model:
            return 0
        return 0 if (found_base and found_tuned) else 2

    cases = [to_eval_case(r) for r in read_jsonl(args.data)]
    if args.limit > 0:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No evaluation cases found.")

    def make_generator(model: str) -> Callable[[str], Tuple[str, float]]:
        return lambda prompt: _generate(session, settings.ollama_url, model, prompt, settings.request_timeout)

    before = _run(base_model, cases, make_generator(base_model))
    after = _run(args.tuned_model, cases, make_generator(args.tuned_model))

    metric_names = ("exact_match", "contains", "token_f1")
    report = {
        "created_at": utc_now_iso(),
        "dataset": args.data,
        "n_cases": len(cases),
        "before_base": before,
        "after_tuned": after,
        "delta": {
            **{name: round(after["metrics"][name] - before["metrics"][name], 4) for name in metric_names},
            "latency_mean_sec": round(
                after["metrics"]["latency_mean_sec"] - before["metrics"]["latency_mean_sec"], 3
            ),
        },
    }
    ensure_dir(REPORTS_DIR)
    write_json(Path(args.output), report)

    if args.mlflow:
        try:
            import mlflow
            from mlflow_utils import configure_mlflow, log_model_identity

            configure_mlflow(settings)
            with mlflow.start_run(run_name="finetune-before-after"):
                log_model_identity(settings, find_model_info(fetch_ollama_models(session, settings.ollama_url), base_model))
                mlflow.log_param("tuned_model", args.tuned_model)
                mlflow.log_param("n_cases", len(cases))
                for name in metric_names:
                    mlflow.log_metric(f"base_{name}", before["metrics"][name])
                    mlflow.log_metric(f"tuned_{name}", after["metrics"][name])
                mlflow.log_metric("tuned_latency_mean_sec", after["metrics"]["latency_mean_sec"])
                mlflow.log_artifact(args.output)
        except Exception as error:  # noqa: BLE001 - tracking is optional
            print(f"MLflow logging skipped: {error}")

    print(f"base  {base_model}")
    print(f"tuned {args.tuned_model}")
    print(f"{'metric':<18}{'base':>10}{'tuned':>10}{'delta':>10}")
    for name in metric_names:
        print(f"{name:<18}{before['metrics'][name]:>10.3f}{after['metrics'][name]:>10.3f}"
              f"{report['delta'][name]:>+10.3f}")
    print(f"{'latency_sec':<18}{before['metrics']['latency_mean_sec']:>10.3f}"
          f"{after['metrics']['latency_mean_sec']:>10.3f}{report['delta']['latency_mean_sec']:>+10.3f}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
