"""MLflow helpers for the local LLM project.

Thin, reusable wrappers around MLflow so that evaluation, benchmark, soak and
connectivity scripts all log a consistent set of parameters, metrics, tags
and artifacts. MLflow is imported lazily so scripts that do not use tracking
keep working even if the package is unavailable.

All helpers assume an MLflow tracking server is running; see ``RUNBOOK.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from common import Settings, ensure_dir


def configure_mlflow(settings: Settings) -> None:
    """Point MLflow at the configured tracking URI and experiment."""
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)


def log_model_identity(
    settings: Settings,
    model_info: Optional[Dict[str, Any]] = None,
) -> None:
    """Log the model name, runtime and (when available) its immutable digest.

    Args:
        settings: Active settings (provides model name and runtime defaults).
        model_info: Optional Ollama model metadata, e.g. from
            :func:`common.find_model_info`.
    """
    import mlflow

    params: Dict[str, Any] = {
        "model_name": settings.model,
        "runtime": "Ollama",
    }
    if model_info:
        params["model_digest"] = model_info.get("digest", "unknown")
        params["model_size_bytes"] = int(model_info.get("size", 0))
        details = model_info.get("details") or {}
        for key in ("family", "parameter_size", "quantization_level"):
            if details.get(key):
                params[f"model_{key}"] = details[key]

    mlflow.log_params(params)


def log_json_artifact(
    data: Any,
    filename: str,
    output_dir: Path,
) -> Path:
    """Write ``data`` to ``output_dir/filename`` and log it as an MLflow artifact."""
    import mlflow

    output_dir = ensure_dir(Path(output_dir))
    path = output_dir / filename
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    mlflow.log_artifact(str(path))
    return path


def log_report(path: Path) -> None:
    """Log an existing report file as an MLflow artifact."""
    import mlflow

    mlflow.log_artifact(str(path))
