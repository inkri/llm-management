"""Shared helpers for LLM-backed applications and their evaluation.

Provides robust JSON extraction from free-form model output, label
normalisation, and thin sentiment / topic classifiers built on the local
gateway. Also makes the project's ``scripts/common.py`` utilities importable
from this folder by adding ``scripts/`` to ``sys.path``.

This module is a library: the runnable entry points are ``sentiment_app.py``,
``classification_app.py``, ``eval_model.py`` and ``eval_app.py``.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import requests  # noqa: E402

from common import (  # noqa: E402
    Settings,
    build_session,
    configure_logging,
    ensure_dir,
    load_settings,
    utc_now_iso,
    write_json,
)

SENTIMENT_LABELS: Tuple[str, ...] = ("positive", "negative", "neutral")
TOPIC_LABELS: Tuple[str, ...] = ("billing", "technical", "account", "other")

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from model output.

    Tries a direct parse first, then a regex match on the first ``{...}``
    block. Returns ``None`` when no valid JSON object is found.
    """
    if not text:
        return None
    try:
        parsed = json.loads(text.strip())
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_OBJECT.search(text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def normalise_label(value: Any, allowed: Sequence[str]) -> Optional[str]:
    """Map a raw label to one of ``allowed`` (case-insensitive), else ``None``.

    Exact matches win; otherwise a case-insensitive substring match is used so
    that outputs like ``"Positive."`` still map to ``"positive"``.
    """
    if value is None:
        return None
    text = str(value).strip().strip('"').strip("'").lower()
    for label in allowed:
        if text == label.lower():
            return label
    for label in allowed:
        if label.lower() in text:
            return label
    return None


def call_llm_json(
    session: requests.Session,
    settings: Settings,
    system_prompt: str,
    user_prompt: str,
) -> Tuple[Optional[Dict[str, Any]], str, float]:
    """Send a combined prompt to the gateway and return ``(json, raw, latency)``.

    The gateway accepts a single prompt, so the system and user instructions
    are concatenated. ``json`` is ``None`` when the output is not valid JSON.
    """
    start = time.perf_counter()
    response = session.post(
        f"{settings.gateway_url}/generate",
        json={"prompt": f"{system_prompt}\n\n{user_prompt}"},
        timeout=settings.request_timeout,
    )
    response.raise_for_status()
    latency = time.perf_counter() - start
    raw = response.json().get("response", "")
    return extract_json(raw), raw, latency


def classify_sentiment(
    session: requests.Session,
    settings: Settings,
    text: str,
) -> Dict[str, Any]:
    """Classify ``text`` sentiment into positive / negative / neutral.

    Returns a dict with ``label`` (or ``None`` on failure), ``ok``, the raw
    model output and ``latency_sec``.
    """
    system = (
        "You are a sentiment classifier. Respond ONLY with JSON of the form "
        '{"label":"positive|negative|neutral","reason":"short explanation"}.'
    )
    user = f'Classify the sentiment of this text:\n"""{text}"""'
    parsed, raw, latency = call_llm_json(session, settings, system, user)
    label = normalise_label((parsed or {}).get("label"), SENTIMENT_LABELS)
    return {"label": label, "ok": label is not None, "raw": raw, "latency_sec": round(latency, 3)}


def classify_topic(
    session: requests.Session,
    settings: Settings,
    text: str,
    labels: Sequence[str] = TOPIC_LABELS,
) -> Dict[str, Any]:
    """Classify ``text`` into one of ``labels`` (e.g. support-ticket topics)."""
    allowed = tuple(labels)
    system = (
        "You are a support-ticket classifier. Choose exactly one label from "
        f"{list(allowed)}. Respond ONLY with JSON of the form "
        '{"label":"<one of the allowed labels>"}.'
    )
    user = f'Classify this message:\n"""{text}"""'
    parsed, raw, latency = call_llm_json(session, settings, system, user)
    label = normalise_label((parsed or {}).get("label"), allowed)
    return {"label": label, "ok": label is not None, "raw": raw, "latency_sec": round(latency, 3)}


__all__ = [
    "SENTIMENT_LABELS",
    "TOPIC_LABELS",
    "Settings",
    "build_session",
    "configure_logging",
    "ensure_dir",
    "load_settings",
    "utc_now_iso",
    "write_json",
    "extract_json",
    "normalise_label",
    "call_llm_json",
    "classify_sentiment",
    "classify_topic",
]
