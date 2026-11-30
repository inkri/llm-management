"""Shared utilities for the production-grade local LLM scripts.

This module centralises everything the operational scripts (``check_model``,
``evaluate``, ``benchmark``, ``monitor``, ``soak_test`` and ``mlflow_test``)
need in common:

* Environment-driven :class:`Settings` with an optional ``.env`` loader.
* Structured logging setup.
* A :class:`requests.Session` with retry/backoff for transient failures.
* Small helpers for timestamps, directory creation, JSON writing and
  percentile calculation.

Importing this module has no side effects beyond reading ``.env`` into the
process environment the first time :func:`load_settings` is called.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
REPORTS_DIR: Path = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class Settings:
    """Resolved runtime configuration.

    Values are populated from environment variables (and an optional
    ``.env`` file at the project root) by :func:`load_settings`.
    """

    gateway_url: str
    ollama_url: str
    model: str
    request_timeout: float
    mlflow_tracking_uri: str
    mlflow_experiment: str
    log_level: str


def _load_env_file(path: Path) -> None:
    """Load ``KEY=VALUE`` pairs from ``path`` into ``os.environ``.

    Existing environment variables are never overwritten. Missing files and
    malformed lines are ignored silently so the loader stays optional.
    """
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def load_settings() -> Settings:
    """Build a :class:`Settings` instance from the environment.

    Also loads the project ``.env`` file (if present) before reading values.
    """
    _load_env_file(PROJECT_ROOT / ".env")

    return Settings(
        gateway_url=os.getenv("LLM_GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/"),
        ollama_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        model=os.getenv("LLM_MODEL", "qwen2.5:1.5b"),
        request_timeout=float(os.getenv("LLM_TIMEOUT", "180")),
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        mlflow_experiment=os.getenv("MLFLOW_EXPERIMENT", "Local-LLM-Inference"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logging once and return a logger for the caller.

    Args:
        level: Log level name (for example ``"INFO"`` or ``"DEBUG"``).

    Returns:
        A configured :class:`logging.Logger` named after the calling module.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    return logging.getLogger("llm")


def build_session(total_retries: int = 3, backoff: float = 0.5) -> requests.Session:
    """Return a ``requests`` session that retries transient HTTP failures.

    Args:
        total_retries: Maximum retry attempts per request.
        backoff: Exponential backoff factor between retries, in seconds.

    Returns:
        A :class:`requests.Session` with mounted HTTP/HTTPS adapters.
    """
    retry = Retry(
        total=total_retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=16,
        pool_maxsize=16,
    )
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (second precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any) -> Path:
    """Serialise ``data`` as pretty JSON to ``path``, creating parents."""
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    return path


def percentile(values: List[float], pct: float) -> float:
    """Return the ``pct`` percentile of ``values`` using linear interpolation.

    Args:
        values: Numeric samples (order does not matter).
        pct: Percentile in the range 0-100.

    Returns:
        The interpolated percentile, or ``0.0`` when ``values`` is empty.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def summarise(values: List[float]) -> Dict[str, float]:
    """Return common descriptive statistics for ``values``.

    Keys returned: ``count``, ``mean``, ``min``, ``max``, ``p50``, ``p95``,
    ``p99``. All values are floats; ``count`` is a float for uniformity.
    """
    if not values:
        return {
            "count": 0.0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
        }
    return {
        "count": float(len(values)),
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


def fetch_ollama_models(
    session: requests.Session,
    ollama_url: str,
    timeout: float = 10,
) -> List[Dict[str, Any]]:
    """Return the list of locally available Ollama models."""
    response = session.get(f"{ollama_url}/api/tags", timeout=timeout)
    response.raise_for_status()
    return response.json().get("models", [])


def find_model_info(
    models: List[Dict[str, Any]],
    model: str,
) -> Optional[Dict[str, Any]]:
    """Find the metadata entry matching ``model`` by exact tag or prefix.

    Returns ``None`` when no match exists.
    """
    for entry in models:
        name = entry.get("name", "")
        if name == model or name.startswith(f"{model}"):
            return entry
    return None
