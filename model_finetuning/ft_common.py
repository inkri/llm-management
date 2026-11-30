"""Shared helpers for the fine-tuning workflow.

Provides config bootstrap (reusing ``scripts/common.py``), JSONL IO, chat-template
formatting, lightweight text metrics, optional-dependency probing, and a deterministic
offline stub for dry runs. Heavy ML imports are intentionally lazy so this module (and
the scripts that use it) can be imported and dry-run without torch/transformers installed.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from common import (  # noqa: E402
    build_session,
    configure_logging,
    ensure_dir,
    load_settings,
    utc_now_iso,
    write_json,
)

FT_ROOT = Path(__file__).resolve().parent
DATA_DIR = FT_ROOT / "data"
ARTIFACTS_DIR = FT_ROOT / "artifacts"
REPORTS_DIR = FT_ROOT / "reports"

_WORD_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# JSONL IO
# ---------------------------------------------------------------------------
def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(obj)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Write dicts to a JSONL file, creating parent directories."""
    out = Path(path)
    ensure_dir(out.parent)
    with open(out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Record normalisation and chat templates
# ---------------------------------------------------------------------------
def to_prompt_answer(record: Dict[str, Any], system: str = "You are a helpful assistant.") -> Tuple[str, str]:
    """Return ``(prompt_text, answer_text)`` for an SFT-style record.

    Supports ``{instruction,input,output}``, ``{prompt,response}`` and
    ``{messages:[...]}`` (last assistant message is the answer).
    """
    if "messages" in record and isinstance(record["messages"], list):
        msgs = [m for m in record["messages"] if isinstance(m, dict)]
        answer = ""
        for msg in reversed(msgs):
            if msg.get("role") == "assistant":
                answer = str(msg.get("content", ""))
                break
        prompt_msgs = msgs[:-1] if answer else msgs
        return format_chat(prompt_msgs, system=system, add_generation_prompt=True), answer

    instruction = str(record.get("instruction") or record.get("prompt") or "").strip()
    extra = str(record.get("input") or "").strip()
    output = str(record.get("output") or record.get("response") or record.get("expected") or "").strip()
    user = f"{instruction}\n\n{extra}".strip() if extra else instruction
    messages = [{"role": "user", "content": user}]
    return format_chat(messages, system=system, add_generation_prompt=True), output


def format_chat(
    messages: Sequence[Dict[str, Any]],
    system: Optional[str] = None,
    add_generation_prompt: bool = False,
) -> str:
    """Render messages with a simple ChatML-like template (model-agnostic demo)."""
    parts: List[str] = []
    if system:
        parts.append(f"<|system|>\n{system}")
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        parts.append(f"<|{role}|>\n{content}")
    if add_generation_prompt:
        parts.append("<|assistant|>")
    return "\n".join(parts) + "\n"


def to_eval_case(record: Dict[str, Any]) -> Tuple[str, str]:
    """Return ``(user_prompt, expected)`` for evaluation datasets."""
    if "messages" in record and isinstance(record["messages"], list):
        prompt, expected = to_prompt_answer(record)
        # strip the trailing generation tag for a plain user-facing prompt
        return prompt, expected
    instruction = str(record.get("instruction") or record.get("prompt") or "").strip()
    extra = str(record.get("input") or "").strip()
    expected = str(record.get("output") or record.get("expected") or record.get("response") or "").strip()
    user = f"{instruction}\n\n{extra}".strip() if extra else instruction
    return user, expected


# ---------------------------------------------------------------------------
# Lightweight text metrics
# ---------------------------------------------------------------------------
def _tokens(text: str) -> List[str]:
    return _WORD_RE.findall(str(text).lower())


def exact_match(expected: str, actual: str) -> float:
    return 1.0 if str(expected).strip().casefold() == str(actual).strip().casefold() else 0.0


def contains(expected: str, actual: str) -> float:
    exp = str(expected).strip().casefold()
    return 1.0 if exp and exp in str(actual).casefold() else 0.0


def token_f1(expected: str, actual: str) -> float:
    """Word-level F1 between expected and actual text."""
    exp = _tokens(expected)
    act = _tokens(actual)
    if not exp and not act:
        return 1.0
    if not exp or not act:
        return 0.0
    common: Dict[str, int] = {}
    for tok in exp:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in act:
        if common.get(tok, 0) > 0:
            overlap += 1
            common[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(act)
    recall = overlap / len(exp)
    return 2 * precision * recall / (precision + recall)


SCORERS: Dict[str, Callable[[str, str], float]] = {
    "exact_match": exact_match,
    "contains": contains,
    "token_f1": token_f1,
}


def score(expected: str, actual: str) -> Dict[str, float]:
    """Return all standard scores for a single pair."""
    return {name: fn(expected, actual) for name, fn in SCORERS.items()}


def summarise(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Average each metric across scored rows."""
    if not rows:
        return {name: 0.0 for name in SCORERS}
    return {name: round(sum(r[name] for r in rows) / len(rows), 4) for name in SCORERS}


# ---------------------------------------------------------------------------
# Optional dependency probing
# ---------------------------------------------------------------------------
def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def missing_modules(names: Sequence[str]) -> List[str]:
    """Return the subset of ``names`` that is not importable."""
    return [name for name in names if not module_available(name)]


# ---------------------------------------------------------------------------
# Offline stub for dry runs (no model/gateway required)
# ---------------------------------------------------------------------------
def stub_generate(prompt: str, expected: str = "") -> str:
    """Deterministic placeholder generator used by ``--dry-run`` paths.

    It intentionally returns a generic reply so before/after harnesses exercise the
    full pipeline without pretending to be a real model.
    """
    return "I don't have enough information to answer that."


def split_records(
    rows: Sequence[Dict[str, Any]],
    val_size: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically split rows into ``(train, val)``."""
    data = list(rows)
    random.Random(seed).shuffle(data)
    if not data:
        return [], []
    n_val = max(1, int(round(len(data) * val_size))) if val_size > 0 else 0
    n_val = min(n_val, len(data))
    return data[n_val:], data[:n_val]
