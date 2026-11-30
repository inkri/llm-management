
import requests
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Local LLM Gateway")

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:1.5b"


class InferenceRequest(BaseModel):
    prompt: str


# --------------------------------
# 1. Health check
# --------------------------------

@app.get("/health")
def health():

    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5
        )

        response.raise_for_status()

        return {
            "status": "healthy",
            "model": MODEL
        }

    except requests.RequestException:
        raise HTTPException(
            status_code=503,
            detail="Ollama unavailable"
        )


# --------------------------------
# 2. Generate response
# --------------------------------

@app.post("/generate")
def generate(request: InferenceRequest):

    start = time.perf_counter()

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": request.prompt
                    }
                ],
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

    except requests.RequestException as e:
        raise HTTPException(
            status_code=502,
            detail=str(e)
        )

    latency = time.perf_counter() - start

    answer = data.get(
        "message", {}
    ).get("content", "")

    if not answer.strip():
        raise HTTPException(
            status_code=502,
            detail="Empty model response"
        )

    return {
        "model": MODEL,
        "response": answer,
        "latency_sec": round(latency, 3),
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "generation_time_ns": data.get("eval_duration", 0)
    }
