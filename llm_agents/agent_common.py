"""Shared helpers for the LLM agent demos.

Builds a local Ollama model for Agno, resolves paths, and turns a run output into a
plain dict (content, tool calls, token usage, latency) so demos and the evaluator can
report the same shape.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from common import (  # noqa: E402
    configure_logging,
    ensure_dir,
    load_settings,
    utc_now_iso,
    write_json,
)

AGENTS_ROOT = Path(__file__).resolve().parent
DATA_DIR = AGENTS_ROOT / "data"
SKILLS_DIR = AGENTS_ROOT / "skills"
REPORTS_DIR = AGENTS_ROOT / "reports"


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_model(model_id: str | None = None):
    """Return an Agno Ollama model pointed at the configured local server."""
    from agno.models.ollama import Ollama

    settings = load_settings()
    return Ollama(id=model_id or settings.model, host=settings.ollama_url)


def summarise_run(output: Any) -> Dict[str, Any]:
    """Convert an Agno ``RunOutput`` into a serialisable summary."""
    tools: List[Dict[str, Any]] = []
    for tool in getattr(output, "tools", None) or []:
        tools.append(
            {
                "name": getattr(tool, "tool_name", None),
                "args": getattr(tool, "tool_args", None),
                "result": getattr(tool, "result", None),
                "error": getattr(tool, "tool_call_error", None),
            }
        )

    metrics = getattr(output, "metrics", None)
    tokens = {
        "input": getattr(metrics, "input_tokens", 0) if metrics else 0,
        "output": getattr(metrics, "output_tokens", 0) if metrics else 0,
        "total": getattr(metrics, "total_tokens", 0) if metrics else 0,
    }
    duration = getattr(metrics, "duration", None) if metrics else None

    return {
        "content": getattr(output, "content", None),
        "tool_calls": tools,
        "tokens": tokens,
        "duration_sec": round(duration, 3) if duration is not None else None,
    }


def print_summary(title: str, summary: Dict[str, Any]) -> None:
    """Print a compact, human-readable summary of a run."""
    print(f"\n=== {title} ===")
    print(summary.get("content", ""))
    tools = summary.get("tool_calls") or []
    if tools:
        print("-- tool calls --")
        for tool in tools:
            print(f"  {tool['name']}({tool['args']}) -> {tool['result']}")
    print(f"-- tokens: {summary.get('tokens')} | {summary.get('duration_sec')}s --")


def run_and_summarise(agent: Any, prompt: str) -> Dict[str, Any]:
    """Run an agent/team and return a summary; surface failures as data, not crashes."""
    try:
        output = agent.run(prompt)
        return summarise_run(output)
    except Exception as error:  # noqa: BLE001 - demos should explain failures
        return {"content": None, "tool_calls": [], "tokens": {}, "duration_sec": None, "error": str(error)}
