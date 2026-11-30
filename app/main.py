"""FastAPI gateway for the local LLM runtime.

Exposes a stable HTTP interface over Ollama so client applications never talk
to the model runtime directly. Configuration is environment-driven, requests
are validated, upstream failures are mapped to clear HTTP status codes, and
each request is logged with latency and token usage.

Endpoints:
    GET  /health   - reports gateway and Ollama reachability.
    POST /generate - sends a prompt to the model and returns the answer.

Run (from the project root):
    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import os
import time

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("llm.gateway")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
REQUEST_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "180"))

app = FastAPI(title="Local LLM Gateway", version="2.0.0")


class InferenceRequest(BaseModel):
    """A single inference request."""

    prompt: str = Field(min_length=1, max_length=12000, description="User prompt to send to the model.")


@app.get("/health")
def health() -> dict:
    """Return gateway health and whether Ollama is reachable."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
        return {"status": "healthy", "ollama": "available", "model": MODEL}
    except requests.RequestException as error:
        logger.warning("Health check failed: %s", error)
        raise HTTPException(status_code=503, detail="Ollama unavailable")


@app.post("/generate")
def generate(request: InferenceRequest) -> dict:
    """Generate a completion for ``request.prompt`` via Ollama."""
    start = time.perf_counter()

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": request.prompt}],
                "stream": False,
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        logger.error("Inference request failed: %s", error)
        raise HTTPException(status_code=502, detail="Inference request failed")

    latency = time.perf_counter() - start
    answer = (data.get("message") or {}).get("content", "")

    if not answer.strip():
        logger.error("Model returned an empty response")
        raise HTTPException(status_code=502, detail="Empty model response")

    output_tokens = data.get("eval_count", 0)
    logger.info(
        "Generated %d output tokens in %.2fs", output_tokens, latency
    )

    return {
        "model": MODEL,
        "response": answer,
        "latency_sec": round(latency, 3),
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": output_tokens,
        "generation_time_ns": data.get("eval_duration", 0),
    }
