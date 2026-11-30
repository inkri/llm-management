"""Agent evaluation: no-tools baseline vs tool-using agent.

Runs the same tasks through two agents and measures task success, whether the expected
tool was called, tool-call count, latency and tokens. This is the agentic equivalent of
a before/after test: it shows what tools actually add, and where the model fails.

Example
-------
    python llm_agents/evaluate_agents.py
    python llm_agents/evaluate_agents.py --limit 3 --model qwen2.5:1.5b
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_common import (
    DATA_DIR,
    REPORTS_DIR,
    build_model,
    configure_logging,
    ensure_dir,
    load_settings,
    read_jsonl,
    run_and_summarise,
    utc_now_iso,
    write_json,
)
from local_tools import calculator, lookup_policy, search_tickets

CONFIGS = {
    "no_tools": {
        "tools": [],
        "instructions": ["Answer from your own knowledge. Do not claim to call tools."],
        "prompt_suffix": "",
    },
    "with_tools": {
        "tools": [calculator, lookup_policy, search_tickets],
        "instructions": [
            "Use tools instead of guessing.",
            "lookup_policy for policy, search_tickets for tickets, calculator for arithmetic.",
        ],
        "prompt_suffix": "\n\nYou must call the named tool before answering. Do not answer from memory.",
    },
}


def _score(task: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    content = str(summary.get("content") or "").lower()
    keywords = [str(k).lower() for k in task.get("expect_keywords", [])]
    success = bool(content) and all(k in content for k in keywords)
    called = [str(call.get("name")) for call in summary.get("tool_calls", [])]
    expected = task.get("expect_tool")
    return {
        "success": success,
        "tool_called": expected in called if expected else None,
        "tools_used": called,
        "latency_sec": summary.get("duration_sec"),
        "tokens": (summary.get("tokens") or {}).get("total", 0),
    }


def _evaluate(name: str, config: Dict[str, Any], tasks: List[Dict[str, Any]], model_id: Optional[str]) -> Dict[str, Any]:
    from agno.agent import Agent

    agent = Agent(
        name=f"Eval-{name}",
        telemetry=False,
        model=build_model(model_id),
        tools=config["tools"],
        instructions=config["instructions"],
    )
    rows: List[Dict[str, Any]] = []
    for task in tasks:
        prompt = task["task"] + config.get("prompt_suffix", "")
        summary = run_and_summarise(agent, prompt)
        rows.append({"task": task["task"], **{"config": name}, **_score(task, summary), "error": summary.get("error")})

    n = len(rows)
    tool_tasks = [r for r in rows if r["tool_called"] is not None]
    return {
        "config": name,
        "n_tasks": n,
        "success_rate": round(sum(1 for r in rows if r["success"]) / n, 3) if n else 0.0,
        "tool_accuracy": round(sum(1 for r in tool_tasks if r["tool_called"]) / len(tool_tasks), 3) if tool_tasks else None,
        "avg_tools_used": round(sum(len(r["tools_used"]) for r in rows) / n, 2) if n else 0.0,
        "avg_latency_sec": round(sum((r["latency_sec"] or 0.0) for r in rows) / n, 2) if n else 0.0,
        "avg_tokens": round(sum(r["tokens"] for r in rows) / n, 1) if n else 0.0,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate no-tools vs tool-using agents.")
    parser.add_argument("--data", default=str(DATA_DIR / "agent_eval.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=None, help="Ollama model id (default: LLM_MODEL)")
    parser.add_argument("--output", default=str(REPORTS_DIR / "agent_eval.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    tasks = read_jsonl(args.data)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    results = [_evaluate(name, config, tasks, args.model) for name, config in CONFIGS.items()]

    print(f"model={args.model or settings.model} tasks={len(tasks)}")
    print(f"{'config':<12}{'success':>9}{'tool_acc':>10}{'tools/task':>12}{'latency':>10}{'tokens':>9}")
    for result in results:
        tool_acc = "-" if result["tool_accuracy"] is None else f"{result['tool_accuracy']:.2f}"
        print(
            f"{result['config']:<12}{result['success_rate']:>9.2f}{tool_acc:>10}"
            f"{result['avg_tools_used']:>12.2f}{result['avg_latency_sec']:>9.2f}s{result['avg_tokens']:>9.0f}"
        )

    print("\nper task (success base -> tooled):")
    base = {r["task"]: r for r in results[0]["rows"]}
    tooled = {r["task"]: r for r in results[1]["rows"]}
    for task in base:
        b = base[task]
        t = tooled.get(task, {})
        print(f"  [{'Y' if b['success'] else 'n'} -> {'Y' if t.get('success') else 'n'}] {task[:70]}")

    report = {
        "created_at": utc_now_iso(),
        "model": args.model or settings.model,
        "n_tasks": len(tasks),
        "results": results,
    }
    ensure_dir(Path(args.output).parent)
    write_json(Path(args.output), report)
    print(f"\nreport: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
