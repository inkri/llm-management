# Local LLM Engineering — Practical Setup, Testing, Evaluation, Monitoring & MLflow

**Project:** `local-llm-engineering`  
**Environment:** Windows 11, VS Code, Python 3.11, Ollama, Qwen 2.5 1.5B  
**Hardware:** NVIDIA RTX 4050 Laptop GPU (6 GB VRAM), approximately 24 GB system RAM  
**Goal:** Learn the engineering lifecycle of a locally served LLM: setup, inference, API serving, quality evaluation, performance benchmarking, infrastructure monitoring, experiment tracking, model identity/version management, and production readiness.

> **Working principle:** Start with a small model and a simple local stack. Measure real results before adding complexity. Do not treat illustrative values as measured results.

---

## 1. Project scope and learning outcomes

By completing this project, you should be able to:

1. Download and run a local LLM.
2. Inspect model availability, runtime state and hardware usage.
3. Expose inference through a FastAPI gateway.
4. Write automated functional/API tests.
5. Evaluate response quality against a repeatable golden dataset.
6. Benchmark latency, generation speed, throughput and concurrency.
7. Monitor CPU, RAM, GPU, VRAM, disk and service health.
8. Run load and soak tests.
9. Use MLflow to track experiments, parameters, metrics, tags and artifacts.
10. Record model identity and compare model configurations/versions.
11. Understand the difference between MLflow Tracking, Model Registry and GenAI tracing.
12. Plan a move from a laptop prototype to a central on-prem GPU server.

### Current project status

This status reflects the work completed in the conversation, not an assumption that every script has been run successfully.

| Area | Current status |
|---|---|
| Python virtual environment and project folder | Set up |
| Ollama + Qwen 2.5 1.5B | Previously used for local inference |
| FastAPI `/health` and `/generate` | Implemented |
| Pytest API tests | **2 tests passed**; latest reported run took 314.18 seconds |
| Evaluation dataset | Initially missing; creation instructions provided; verify that `data/eval.jsonl` now exists |
| `evaluate.py` | Updated with robust path resolution and basic error handling; successful run not yet confirmed |
| Benchmarking | Basic script/concepts introduced; confirm actual run and results |
| CPU/RAM/disk monitoring | Basic script introduced; confirm actual run |
| GPU monitoring | `nvidia-smi` commands provided; confirm capture |
| Locust/load and soak testing | Scripts/approach introduced; execution not confirmed |
| MLflow server and first test run | Setup instructions provided; **not yet confirmed as successfully run** |
| MLflow integration with evaluation, benchmark and inference | Pending |
| Model Registry / deployable model registration | Pending; requires a suitable model artifact/workflow |

---

## 2. Laptop environment and prerequisites

Your current laptop is suitable for learning local inference and lightweight engineering checks. The 6 GB VRAM constraint is important: start with small models and do not assume a 7B/8B model or QLoRA training will fit comfortably.

### Tools

| Tool | Purpose |
|---|---|
| VS Code | Editor and terminal |
| Python 3.11 | Scripts, API, tests and monitoring |
| Ollama | Local model runtime and model management |
| Qwen 2.5 1.5B | Initial local instruction model |
| FastAPI + Uvicorn | Inference gateway |
| Requests / HTTPX | HTTP communication and API tests |
| Pytest | Automated tests |
| Pandas / psutil | Metrics and system monitoring |
| Locust | Concurrent load testing |
| MLflow | Experiment tracking, artifacts and model lifecycle metadata |
| NVIDIA `nvidia-smi` | GPU diagnostics and metrics |

Optional tools such as Claude Code or Git Bash can help with development workflows, but they are not required to run or evaluate the local LLM.

### Verify installations

Open PowerShell in VS Code:

```powershell
python --version
ollama --version
nvidia-smi
```

If Ollama is already running as a Windows background service, you do not need to start another `ollama serve` process. If a command reports that port `11434` is already in use, first check whether the Ollama service is already active.

---

## 3. Create or verify the project structure

From the parent directory:

```powershell
mkdir local-llm-engineering
cd local-llm-engineering

python -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

If the project folder already exists, do not create a second nested project folder. Open the existing `local-llm-engineering` folder in VS Code and activate its environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### Recommended structure

```text
local-llm-engineering/
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── scripts/
│   ├── check_model.py
│   ├── evaluate.py
│   ├── benchmark.py
│   ├── monitor.py
│   ├── soak_test.py
│   ├── compare_models.py
│   ├── mlflow_test.py
│   └── mlflow_utils.py
│
├── tests/
│   └── test_api.py
│
├── data/
│   └── eval.jsonl
│
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

MLflow will also create local tracking database/artifact directories when configured. Keep generated databases, artifacts, virtual environments and local secrets out of Git.

### `requirements.txt`

```text
fastapi
uvicorn
requests
httpx
pydantic
psutil
pandas
pytest
mlflow
locust
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify key packages:

```powershell
python -c "import fastapi, requests, pytest, mlflow; print('Dependencies OK')"
```

### Suggested `.gitignore`

```gitignore
venv/
__pycache__/
.pytest_cache/
.env
mlflow.db
mlartifacts/
system_metrics.csv
gpu_metrics.csv
reports/
```

If you later want to version selected reports or evaluation datasets, remove those specific paths from `.gitignore`.

---

## 4. Download and inspect the model

Use Qwen 2.5 1.5B as the initial model:

```powershell
ollama pull qwen2.5:1.5b
```

Run an interactive session:

```powershell
ollama run qwen2.5:1.5b
```

Example prompt:

```text
Explain machine learning in five points.
```

Exit the interactive session with `/bye`.

Inspect the local model/runtime:

```powershell
ollama list
ollama ps
nvidia-smi
```

| Command | What it tells you |
|---|---|
| `ollama list` | Models downloaded locally |
| `ollama ps` | Models currently loaded and runtime allocation |
| `nvidia-smi` | GPU utilization, VRAM, temperature and processes |

**Important:** Having an NVIDIA GPU does not guarantee that all model computation runs on the GPU. Ollama may use GPU, CPU or a combination. Observe the runtime output and `nvidia-smi`.

### Core inference concepts

- **Model weights:** Parameters loaded to perform generation.
- **Tokenizer:** Converts text to/from token IDs.
- **Prompt/template:** Defines how instructions and conversation messages are formatted.
- **Prefill:** Processes the input prompt.
- **Decode:** Generates output tokens sequentially.
- **KV cache:** Stores attention keys/values to avoid recomputing the entire prior context at every decode step.
- **Quantization:** Reduces weight precision/storage and may reduce memory use, with possible quality/performance trade-offs.
- **Context window:** Maximum input-plus-conversation context the model/runtime can process.

---

## 5. Check Ollama and model availability

Create `scripts/check_model.py`:

```python
import time
import requests

BASE_URL = "http://127.0.0.1:11434"
MODEL = "qwen2.5:1.5b"

# 1. Check Ollama server
try:
    response = requests.get(
        f"{BASE_URL}/api/tags",
        timeout=10
    )
    response.raise_for_status()
    print("Ollama server: HEALTHY")
except requests.RequestException as error:
    raise SystemExit(f"Ollama is unavailable: {error}")

# 2. Check model availability
models = response.json().get("models", [])
model_names = [item.get("name", "") for item in models]

if not any(name == MODEL or name.startswith(MODEL + ":") for name in model_names):
    raise SystemExit(
        f"Model {MODEL} not found. Run: ollama pull {MODEL}"
    )

print(f"Model available: {MODEL}")

# 3. Run one inference request
start = time.perf_counter()

result = requests.post(
    f"{BASE_URL}/api/chat",
    json={
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "Explain AI in one sentence."}
        ],
        "stream": False
    },
    timeout=180
)

result.raise_for_status()
elapsed = time.perf_counter() - start

data = result.json()
answer = data.get("message", {}).get("content", "")

if not answer.strip():
    raise SystemExit("Inference returned an empty answer.")

print("Inference: SUCCESS")
print("Answer:", answer)
print(f"Request elapsed: {elapsed:.2f} seconds")
print("Prompt tokens:", data.get("prompt_eval_count"))
print("Output tokens:", data.get("eval_count"))
print("Model generation duration (ns):", data.get("eval_duration"))
```

Run:

```powershell
python scripts/check_model.py
```

This checks the Ollama server, model inventory and one direct inference request. It is a smoke test, not a quality or performance evaluation.

---

## 6. Build the FastAPI inference gateway

The gateway gives client applications one stable API rather than requiring each application to call Ollama directly.

Create `app/main.py`:

```python
import time
import requests

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Local LLM Gateway")

OLLAMA_URL = "http://127.0.0.1:11434"
MODEL = "qwen2.5:1.5b"


class InferenceRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)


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
            "ollama": "available",
            "model": MODEL
        }

    except requests.RequestException as error:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama unavailable: {error}"
        )


@app.post("/generate")
def generate(request: InferenceRequest):
    start = time.perf_counter()

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": request.prompt}
                ],
                "stream": False
            },
            timeout=180
        )
        response.raise_for_status()

    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Inference request failed: {error}"
        )

    data = response.json()
    message = data.get("message", {}).get("content", "")

    if not message:
        raise HTTPException(
            status_code=502,
            detail="Model returned an empty response"
        )

    return {
        "model": MODEL,
        "response": message,
        "latency_sec": time.perf_counter() - start,
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "prompt_eval_duration_ns": data.get("prompt_eval_duration", 0),
        "generation_time_ns": data.get("eval_duration", 0)
    }
```

Start the server from the project root:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- Swagger: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>

Example `/generate` body:

```json
{
  "prompt": "Explain neural networks in simple terms."
}
```

### What the endpoints mean

| Endpoint | Purpose |
|---|---|
| `GET /health` | Checks whether the API can reach Ollama |
| `POST /generate` | Sends a prompt to the model and returns its response |
| `/docs` | Interactive Swagger API documentation |

The `latency_sec` value is end-to-end time measured by the API handler. `generation_time_ns` is Ollama's reported generation/decode duration. These are different measurements.

---

## 7. Functional and automated API testing

Create `tests/test_api.py`:

```python
import requests

BASE_URL = "http://127.0.0.1:8000"


def test_health():
    response = requests.get(
        f"{BASE_URL}/health",
        timeout=10
    )

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_inference():
    response = requests.post(
        f"{BASE_URL}/generate",
        json={"prompt": "What is deep learning?"},
        timeout=180
    )

    assert response.status_code == 200

    result = response.json()

    assert result["response"].strip()
    assert result["latency_sec"] > 0
    assert result["output_tokens"] > 0
```

Keep the FastAPI server running in one terminal. In another terminal:

```powershell
pytest -v
```

### What pytest tests here

- API is reachable.
- API can reach Ollama.
- A valid prompt is accepted.
- The model returns non-empty text.
- Expected response fields are present and basic timing/token values are valid.

The reported project run was:

```text
tests/test_api.py::test_health PASSED
tests/test_api.py::test_inference PASSED

2 passed in 314.18s
```

This is a successful functional test run. The long duration is worth investigating with separate timing measurements; it is not itself proof of a performance defect.

Add later: invalid/empty prompt, oversized input, model unavailable, Ollama timeout, malformed response, authentication and rate-limit tests.

---

## 8. Build the evaluation dataset

Create the `data` folder and file if they do not exist:

```powershell
New-Item -ItemType Directory -Force -Path data
New-Item -ItemType File -Force -Path data/eval.jsonl
```

Paste one JSON object per line into `data/eval.jsonl`:

```json
{"prompt":"What is machine learning?","expected":"Machine learning enables systems to learn from data.","check":"learn from data"}
{"prompt":"What is Python?","expected":"Python is a programming language.","check":"programming language"}
{"prompt":"What is deep learning?","expected":"Deep learning uses neural networks.","check":"neural networks"}
{"prompt":"What is an LLM?","expected":"LLM means Large Language Model.","check":"language model"}
```

Each line is a separate JSON object. Do not wrap all records in a JSON array and do not add commas between lines.

Verify the file:

```powershell
Get-ChildItem data
Get-Content data/eval.jsonl
```

### What is a golden dataset?

A golden dataset is a reviewed collection of representative prompts and expected outcomes. Keep a stable held-out set for comparing model configurations. Do not use the same examples for tuning and final evaluation if you want a meaningful estimate of generalization.

---

## 9. Model quality evaluation

Create `scripts/evaluate.py`:

```python
import json
import requests

from pathlib import Path

URL = "http://127.0.0.1:8000/generate"
TIMEOUT = 180

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "eval.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports"

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Evaluation dataset not found: {DATASET_PATH}\n"
        "Create data/eval.jsonl first."
    )

REPORT_DIR.mkdir(exist_ok=True)

results = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            print(f"Invalid JSON at line {line_number}: {error}")
            continue

        required = {"prompt", "check"}
        if not required.issubset(item):
            print(f"Skipping line {line_number}: missing {required - set(item)}")
            continue

        try:
            response = requests.post(
                URL,
                json={"prompt": item["prompt"]},
                timeout=TIMEOUT
            )
            response.raise_for_status()

            answer = response.json()["response"]
            passed = item["check"].casefold() in answer.casefold()

            results.append({
                "prompt": item["prompt"],
                "expected": item.get("expected", ""),
                "check": item["check"],
                "actual": answer,
                "passed": passed,
                "error": None
            })

        except (requests.RequestException, KeyError, ValueError) as error:
            results.append({
                "prompt": item["prompt"],
                "expected": item.get("expected", ""),
                "check": item["check"],
                "actual": "",
                "passed": False,
                "error": str(error)
            })

for index, result in enumerate(results, start=1):
    print(f"\nTest {index}")
    print("Prompt:", result["prompt"])
    print("Expected:", result["expected"])
    print("Actual:", result["actual"])
    print("Passed:", result["passed"])
    if result["error"]:
        print("Error:", result["error"])

total = len(results)
passed_count = sum(row["passed"] for row in results)
failed_count = total - passed_count
accuracy = passed_count / total if total else 0.0

summary = {
    "total": total,
    "passed": passed_count,
    "failed": failed_count,
    "keyword_pass_rate": accuracy
}

report_path = REPORT_DIR / "evaluation_results.json"
with open(report_path, "w", encoding="utf-8") as file:
    json.dump(
        {"summary": summary, "results": results},
        file,
        indent=2,
        ensure_ascii=False
    )

print("\n========== EVALUATION SUMMARY ==========")
print("Total:", total)
print("Passed:", passed_count)
print("Failed:", failed_count)
print("Keyword pass rate:", f"{accuracy:.2%}")
print("Report:", report_path)
```

Run:

```powershell
python scripts/evaluate.py
```

### What this evaluation measures

This first version uses keyword matching:

\[
\text{Keyword pass rate} =
\frac{\text{checks passed}}{\text{checks executed}}
\]

It only confirms that a required keyword/phrase appears in the response. It does **not** prove factual correctness, completeness or semantic equivalence. For example, a correct answer using a synonym can fail this check.

### Evaluation concepts to add progressively

| Metric / check | Meaning | Suitable use |
|---|---|---|
| Exact match | Output exactly matches reference | Short factual/structured outputs |
| Accuracy | Correct predictions / total examples | Classification |
| Precision | Correct positive predictions / predicted positives | Classification/extraction |
| Recall | Correct positive predictions / actual positives | Classification/extraction |
| F1 | Harmonic mean of precision and recall | Classification/extraction |
| ROUGE / BLEU | Text overlap with reference | Limited reference-based text tasks |
| Semantic similarity | Similarity of meaning | Candidate/reference comparison; not proof of truth |
| Faithfulness / groundedness | Whether claims are supported by provided context | RAG |
| Hallucination review | Unsupported or fabricated claims | Open-ended answers/RAG |
| JSON/schema validity | Output follows required schema | Structured generation |
| Human review | Expert judgment against rubric | High-impact evaluation |

For structured extraction, calculate field-level precision, recall and F1. For open-ended answers, combine reference-based metrics, factual/groundedness checks and human review. Keep evaluation prompts, dataset version/hash, model identity and evaluation code version with each run.

---

## 10. Inference performance benchmarking

### Metrics to understand

| Metric | Meaning |
|---|---|
| End-to-end latency | Time from client request to complete response |
| TTFT | Time to first generated token |
| Time per output token | Decode duration divided by generated tokens |
| Tokens/sec | Output tokens generated per second |
| Throughput | Requests/sec or tokens/sec served over a defined interval |
| P50 | Median latency |
| P95 | 95th percentile latency; 95% of measured requests are at or below it |
| P99 | 99th percentile latency |

**Important:** A non-streaming API call cannot directly measure TTFT. To measure TTFT, enable streaming and record the time to the first content chunk/token. Also distinguish client-observed latency from model generation duration.

Create `scripts/benchmark.py`:

```python
import json
import statistics
import time
import requests

from pathlib import Path

URL = "http://127.0.0.1:8000/generate"
PROMPT = "Explain artificial intelligence in approximately 100 words."
REQUESTS = 10
TIMEOUT = 180

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

latencies = []
generation_speeds = []
rows = []

for index in range(REQUESTS):
    start = time.perf_counter()

    response = requests.post(
        URL,
        json={"prompt": PROMPT},
        timeout=TIMEOUT
    )
    response.raise_for_status()

    client_latency = time.perf_counter() - start
    data = response.json()

    output_tokens = data.get("output_tokens", 0)
    generation_ns = data.get("generation_time_ns", 0)

    generation_seconds = generation_ns / 1e9
    tokens_per_second = (
        output_tokens / generation_seconds
        if generation_seconds > 0 else 0
    )

    latencies.append(client_latency)
    if tokens_per_second > 0:
        generation_speeds.append(tokens_per_second)

    rows.append({
        "request": index + 1,
        "client_latency_sec": client_latency,
        "output_tokens": output_tokens,
        "generation_time_sec": generation_seconds,
        "generation_tokens_per_sec": tokens_per_second
    })

def percentile(values, percentile_value):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile_value / 100)
    return ordered[index]

summary = {
    "request_count": len(latencies),
    "mean_latency_sec": statistics.mean(latencies) if latencies else 0,
    "min_latency_sec": min(latencies) if latencies else 0,
    "max_latency_sec": max(latencies) if latencies else 0,
    "p50_latency_sec": percentile(latencies, 50),
    "p95_latency_sec": percentile(latencies, 95),
    "mean_generation_tokens_per_sec": (
        statistics.mean(generation_speeds) if generation_speeds else 0
    )
}

report_path = REPORT_DIR / "benchmark_results.json"
with open(report_path, "w", encoding="utf-8") as file:
    json.dump(
        {"summary": summary, "requests": rows},
        file,
        indent=2
    )

print("\n========== BENCHMARK SUMMARY ==========")
for key, value in summary.items():
    print(f"{key}: {value}")

print("Report:", report_path)
```

Run:

```powershell
python scripts/benchmark.py
```

**Interpretation:** This is a small sequential baseline benchmark. Ten requests are not enough for a reliable production P95/SLA. Run more repetitions, warm up the model, record the prompt/output lengths, and separate cold-start from warm inference. The simple percentile function is an approximate nearest-rank-style calculation, not a full statistical analysis.

---

## 11. CPU, RAM and disk monitoring

Create `scripts/monitor.py`:

```python
import csv
import time
import psutil

from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = REPORT_DIR / "system_metrics.csv"
SAMPLES = 30
INTERVAL_SECONDS = 1

rows = []

for _ in range(SAMPLES):
    cpu_percent = psutil.cpu_percent(interval=INTERVAL_SECONDS)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage("C:\\")

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_percent": cpu_percent,
        "ram_used_gb": round(memory.used / 1024**3, 2),
        "ram_percent": memory.percent,
        "disk_used_percent": disk.percent
    }

    rows.append(row)
    print(row)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSystem metrics saved to: {OUTPUT_FILE}")
```

Run:

```powershell
python scripts/monitor.py
```

This records CPU, RAM and disk utilization once per second for 30 samples. It is a basic local snapshot, not a continuous production monitoring service.

### GPU monitoring

In another terminal:

```powershell
nvidia-smi -l 2
```

Capture selected GPU metrics to a CSV:

```powershell
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv -l 2 -f reports/gpu_metrics.csv
```

Press `Ctrl+C` to stop.

| Metric | Why it matters |
|---|---|
| CPU utilization | Detect CPU bottlenecks |
| RAM used / percent | Detect system memory pressure |
| GPU utilization | Understand accelerator workload |
| VRAM used | Understand model/runtime memory usage |
| Temperature / power | Detect thermal/power constraints |
| Disk usage | Ensure model/artifact storage capacity |
| KV cache | Context length and concurrency can increase memory demand |

The `nvidia-smi` CSV command is NVIDIA-specific. If Ollama uses CPU offloading, low GPU utilization may be expected.

---

## 12. Load testing with Locust

A single sequential request does not tell you how the service behaves with multiple users.

Create `locustfile.py` in the project root:

```python
from locust import HttpUser, task, between


class LLMUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def generate(self):
        self.client.post(
            "/generate",
            json={"prompt": "Explain machine learning in simple terms."},
            timeout=180
        )
```

Start Locust:

```powershell
locust -f locustfile.py --host http://127.0.0.1:8000
```

Open <http://127.0.0.1:8089>.

Start with 1 user, then 5, then 10. Record:

- Requests/sec.
- Response time and P50/P95.
- Failure count/rate.
- Concurrent users.
- CPU/RAM/GPU/VRAM during the run.

Ollama may queue or serialize some requests. More concurrent users do not necessarily mean higher throughput. Increase concurrency gradually and stop if the laptop becomes unstable.

---

## 13. Soak testing

Load tests measure behavior under concurrency; soak tests measure stability over time.

Create `scripts/soak_test.py`:

```python
import time
import requests

URL = "http://127.0.0.1:8000/generate"
DURATION_SECONDS = 300
TIMEOUT = 180

start = time.perf_counter()
success = 0
failed = 0
latencies = []

while time.perf_counter() - start < DURATION_SECONDS:
    request_start = time.perf_counter()

    try:
        response = requests.post(
            URL,
            json={"prompt": "Explain neural networks briefly."},
            timeout=TIMEOUT
        )
        response.raise_for_status()
        success += 1
        latencies.append(time.perf_counter() - request_start)

    except requests.RequestException as error:
        failed += 1
        print("Request failed:", error)

print("\n========== SOAK TEST ==========")
print("Duration seconds:", round(time.perf_counter() - start, 2))
print("Successful:", success)
print("Failed:", failed)
print("Total:", success + failed)

if latencies:
    print("Average latency:", round(sum(latencies) / len(latencies), 2))
```

Run:

```powershell
python scripts/soak_test.py
```

Monitor CPU, RAM, GPU and VRAM while it runs. Look for memory growth, timeouts, model/runtime failures and rising latency. This simple test is sequential; add concurrent soak testing later.

---

# 14. MLflow — Experiment tracking for local LLM inference

This is the new project addition. MLflow should become the record of what model/configuration was tested, what data/code was used, and what quality/performance results were measured.

## 14.1 What MLflow does in this project

| MLflow capability | How we use it |
|---|---|
| Tracking server | Central endpoint for recording runs |
| Experiments | Group related LLM tests, evaluations and benchmarks |
| Runs | One execution of an evaluation, benchmark or comparison |
| Parameters | Model tag, quantization, prompt settings, test configuration |
| Metrics | Accuracy/pass rate, latency, tokens/sec, error rate, resource measurements |
| Tags | Hardware, environment, code version, dataset identity |
| Artifacts | JSON/CSV reports, evaluation data, logs, model manifest |
| Traces | Inspect individual LLM interactions using MLflow tracing features |
| Model Registry | Manage actual model artifacts and their registered versions when using a supported model artifact workflow |

### Important distinctions

- **MLflow Tracking is not model serving.** Ollama continues to load and serve the local model.
- **An Ollama tag is not automatically an MLflow model version.** Record the Ollama model name and digest as model identity metadata.
- **A manifest is not the model weights.** Logging a JSON file describing a model does not register the actual weights as a deployable model.
- **Model Registry is for model artifacts and lifecycle.** Use it when you have a real model artifact in an MLflow-supported format/workflow. For an Ollama-managed model, initially track its immutable digest, tag, configuration and manifest. Later decide how the actual model files will be packaged and registered.
- **Do not create one MLflow run per request indefinitely.** For local learning, log evaluation/benchmark batches as runs. For production inference, use application telemetry and/or tracing, then aggregate metrics into MLflow runs.

## 14.2 Install MLflow

In the activated project virtual environment:

```powershell
python -m pip install mlflow
python -c "import mlflow; print(mlflow.__version__)"
```

## 14.3 Start the local MLflow tracking server

From the project root, open a separate terminal:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Keep the server terminal open.

Open the UI:

<http://127.0.0.1:5000>

This is a local learning setup. The SQLite database stores tracking metadata; the artifact directory stores run artifacts. Back up both if you want to preserve experiment history.

If your installed MLflow version displays a deprecation warning for `--default-artifact-root`, check `mlflow server --help` and use the artifact option supported by that installed version. Keep the tracking URI and artifact destination consistent.

## 14.4 Verify tracking with one test run

Create `scripts/mlflow_test.py`:

```python
import mlflow

TRACKING_URI = "http://127.0.0.1:5000"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Local-LLM-Inference")

with mlflow.start_run(run_name="mlflow-connection-test"):
    mlflow.log_params({
        "model_name": "qwen2.5:1.5b",
        "runtime": "Ollama",
        "task": "text-generation",
        "test_type": "tracking-smoke-test"
    })

    # Demonstration values only — not measured model results.
    mlflow.log_metrics({
        "example_latency_seconds": 2.5,
        "example_tokens_per_second": 18.5
    })

    mlflow.set_tags({
        "environment": "local",
        "hardware": "RTX 4050 Laptop 6GB",
        "project": "local-llm-engineering"
    })

    mlflow.log_text(
        "This is a tracking connectivity test. Metrics are illustrative.",
        "notes.txt"
    )

print("MLflow tracking test completed.")
```

Run:

```powershell
python scripts/mlflow_test.py
```

Open the `Local-LLM-Inference` experiment in the UI. Confirm that a run exists and inspect its parameters, metrics, tags and `notes.txt` artifact.

**Do not use the example metric values in a real performance report.** They are only to verify that logging works.

## 14.5 Reusable MLflow helper

After the tracking test succeeds, create `scripts/mlflow_utils.py`:

```python
import mlflow

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Local-LLM-Inference"


def configure_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_model_identity(model_name, model_digest=None, runtime="Ollama"):
    mlflow.log_params({
        "model_name": model_name,
        "runtime": runtime
    })

    if model_digest:
        mlflow.set_tag("model_digest", model_digest)


def log_json_artifact(data, filename, output_dir):
    import json
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / filename
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    mlflow.log_artifact(str(path))
    return path
```

Use this helper in evaluation and benchmark scripts. It prevents every script from independently hardcoding MLflow setup.

## 14.6 Track the actual Ollama model identity

Ollama's local model inventory endpoint returns model metadata, including a digest. Record that digest with each experiment so that two runs can be tied to the exact model content rather than relying only on a human-readable tag.

Example snippet:

```python
import requests

response = requests.get(
    "http://127.0.0.1:11434/api/tags",
    timeout=10
)
response.raise_for_status()

for model in response.json().get("models", []):
    if model.get("name", "").startswith("qwen2.5:1.5b"):
        print("Name:", model.get("name"))
        print("Digest:", model.get("digest"))
        print("Size bytes:", model.get("size"))
```

Log the selected model's name, digest, size, runtime and relevant configuration as MLflow parameters/tags. Also capture the output of `ollama show qwen2.5:1.5b` in a text artifact if useful.

A tag such as `qwen2.5:1.5b` can be repointed or updated. The digest is a stronger identity for comparing the exact model content that was tested.

## 14.7 What to log for each kind of run

### Evaluation run

| Type | Example fields |
|---|---|
| Parameters | model name, digest, dataset version, evaluator version |
| Metrics | number of cases, passed, failed, keyword pass rate |
| Artifacts | per-case JSON results, dataset copy/hash, summary report |
| Tags | task, environment, code revision |

### Benchmark run

| Type | Example fields |
|---|---|
| Parameters | model, prompt length, repetitions, warm-up count |
| Metrics | average latency, P50, P95, tokens/sec, failures |
| Artifacts | per-request timings, benchmark summary |
| Tags | hardware, runtime, cold/warm test |

### Infrastructure run

| Type | Example fields |
|---|---|
| Parameters | sample interval, test duration, model |
| Metrics | average/max CPU, RAM, GPU, VRAM, temperature |
| Artifacts | time-series CSV, system information |
| Tags | machine, OS, GPU, test type |

### Inference run

For a batch of requests, record request count, success/failure count, latency distribution, token counts and model identity. Avoid logging sensitive prompts or responses unless there is a clear data-governance reason and appropriate controls. For per-request observability, use tracing/logging with suitable redaction and retention policies.

## 14.8 Integrate MLflow into `evaluate.py`

Once `mlflow_utils.py` exists and the tracking server is running, add MLflow logging to the evaluation script.

The following is a complete replacement for `scripts/evaluate.py` that logs actual results and a JSON artifact:

```python
import json
import requests
import mlflow

from pathlib import Path
from mlflow_utils import configure_mlflow, log_model_identity

URL = "http://127.0.0.1:8000/generate"
MODEL = "qwen2.5:1.5b"
TIMEOUT = 180

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "eval.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

results = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        item = json.loads(line)

        try:
            response = requests.post(
                URL,
                json={"prompt": item["prompt"]},
                timeout=TIMEOUT
            )
            response.raise_for_status()

            answer = response.json()["response"]
            passed = item["check"].casefold() in answer.casefold()

            results.append({
                "prompt": item["prompt"],
                "expected": item.get("expected", ""),
                "check": item["check"],
                "actual": answer,
                "passed": passed,
                "error": None
            })

        except (requests.RequestException, KeyError, ValueError) as error:
            results.append({
                "prompt": item.get("prompt", ""),
                "expected": item.get("expected", ""),
                "check": item.get("check", ""),
                "actual": "",
                "passed": False,
                "error": str(error)
            })

total = len(results)
passed_count = sum(row["passed"] for row in results)
failed_count = total - passed_count
pass_rate = passed_count / total if total else 0.0

summary = {
    "total": total,
    "passed": passed_count,
    "failed": failed_count,
    "keyword_pass_rate": pass_rate
}

report_path = REPORT_DIR / "evaluation_results.json"
with open(report_path, "w", encoding="utf-8") as file:
    json.dump(
        {"summary": summary, "results": results},
        file,
        indent=2,
        ensure_ascii=False
    )

configure_mlflow()

with mlflow.start_run(run_name="qwen-evaluation"):
    mlflow.log_params({
        "model_name": MODEL,
        "dataset": str(DATASET_PATH.name),
        "evaluation_method": "keyword_match",
        "total_cases": total
    })

    log_model_identity(MODEL)

    mlflow.log_metrics({
        "evaluation_total": total,
        "evaluation_passed": passed_count,
        "evaluation_failed": failed_count,
        "keyword_pass_rate": pass_rate
    })

    mlflow.set_tags({
        "run_type": "evaluation",
        "task": "local_llm_inference"
    })

    mlflow.log_artifact(str(report_path))

print("\nEvaluation summary:", summary)
print("Report:", report_path)
print("Results logged to MLflow.")
```

Run from the project root:

```powershell
python scripts/evaluate.py
```

The `scripts` folder is automatically placed on the Python import path when this file is run as a script, so `from mlflow_utils import ...` works in this execution pattern.

## 14.9 Integrate MLflow into benchmarking

Use the same pattern in `benchmark.py`:

1. Run the benchmark and collect per-request measurements.
2. Calculate summary metrics from the real measurements.
3. Save the per-request results as JSON/CSV.
4. Start one MLflow run named, for example, `qwen-benchmark`.
5. Log model name/digest and benchmark configuration as parameters/tags.
6. Log measured mean/P50/P95 latency, generation tokens/sec, request count and failures as metrics.
7. Log the detailed report as an artifact.

Do not log guessed metrics. Log only metrics that the benchmark actually measured. Add TTFT only after implementing streaming.

## 14.10 Inference tracking and GenAI traces

There are two useful levels:

**Batch/run-level tracking**
- One run for an evaluation batch.
- One run for a benchmark.
- One run for a soak test.
- Store summaries and detailed reports as artifacts.

**Per-request tracing**
- Trace an individual API call.
- Capture model, request metadata, timing, token usage and outcome.
- Redact sensitive prompt/response content where required.
- Use MLflow's GenAI tracing features when you are ready to inspect individual LLM calls.

Do not create a separate long-lived MLflow experiment run for every HTTP request in a high-volume service. Use a telemetry/tracing design appropriate to request volume and privacy requirements, and aggregate service metrics into runs.

## 14.11 MLflow Model Registry and model versioning

Understand the difference:

| Concept | Meaning |
|---|---|
| Model name | Human-readable model family/name |
| Ollama tag | Local runtime reference, e.g. `qwen2.5:1.5b` |
| Ollama digest | Identity of the exact model content |
| MLflow run | Record of one experiment/execution |
| MLflow artifact | File saved with a run |
| Registered model | Named model entry in MLflow Registry |
| Model version | A version of a registered model artifact |

For the current Ollama-based project:

1. Record Ollama model name and digest.
2. Record runtime/configuration and hardware.
3. Log evaluation and benchmark results against that identity.
4. Save a model manifest as an artifact.
5. Compare runs by digest and metrics.

A simple manifest can contain:

```json
{
  "runtime": "Ollama",
  "model_name": "qwen2.5:1.5b",
  "model_digest": "COPY_DIGEST_FROM_OLLAMA",
  "task": "text-generation",
  "environment": "local-development"
}
```

This is metadata, not the model weights and not a deployable MLflow model.

When you later load or package a model in a supported MLflow flavor (for example, a Transformers or PyFunc workflow), you can log the actual model artifact and register that artifact. Then use registry versions, aliases/tags and approval processes as appropriate to the installed MLflow version.

### Candidate versus approved model

A practical lifecycle:

1. **Candidate:** New model/configuration is evaluated.
2. **Evaluation:** Run the golden dataset and performance benchmark.
3. **Review:** Compare quality, latency, resource use and risks.
4. **Approved:** Mark the chosen artifact/configuration as approved.
5. **Deployment:** Deploy the approved version.
6. **Rollback:** Revert to the previously approved version if checks fail.

For Ollama today, this is initially a controlled metadata and release process around a model digest. It becomes a true MLflow Registry workflow when actual model artifacts are logged and registered.

---

## 15. Model comparison and regression testing

A model update should be evaluated against the same dataset and test conditions as the previous model.

Compare:

- Exact model identity/digest.
- Prompt/template and generation settings.
- Quality metrics.
- Latency, P50/P95 and generation tokens/sec.
- CPU/RAM/GPU/VRAM.
- Error and timeout rate.

A fair comparison controls the dataset, prompt, temperature, token limits, warm-up, hardware and concurrency. Store each run in MLflow and compare runs in the UI.

The initial `compare_models.py` can call multiple Ollama model names directly. Extend it to save per-model results and log one MLflow run per model/configuration. Do not compare a warm run for one model with a cold run for another without recording that difference.

---

## 16. Prometheus and Grafana — later observability stage

MLflow is useful for experiment history and evaluation/benchmark artifacts. It is not a replacement for operational monitoring.

| Technology | Main purpose |
|---|---|
| MLflow | Experiment/run tracking, artifacts, model lifecycle, GenAI tracing |
| Prometheus | Scrape and store time-series operational metrics |
| Grafana | Dashboards and alert visualization |
| Application logs | Detailed events, errors and request diagnostics |
| Locust | Generate load and measure service behavior |

A future dashboard should include:

- Request count and requests/sec.
- Error rate and timeout count.
- P50/P95 latency.
- TTFT and tokens/sec (after streaming instrumentation).
- Active/concurrent requests and queueing.
- CPU, RAM, GPU, VRAM and temperature.
- Model/service availability.

Ollama and custom FastAPI metrics may need separate exporters/instrumentation. Do not assume every metric is exposed automatically.

---

## 17. Fine-tuning — after inference evaluation is complete

Recommended order:

1. Prompt engineering.
2. Retrieval-Augmented Generation (RAG) if the task requires external/private knowledge.
3. LoRA/QLoRA when there is a demonstrated behavior/style/task adaptation need.
4. Supervised fine-tuning (SFT), preference tuning (DPO) or distillation when justified by the use case.

| Tool | Purpose |
|---|---|
| Hugging Face Transformers | Model loading and training |
| PEFT | Parameter-efficient fine-tuning and LoRA |
| bitsandbytes | Quantization support |
| TRL | SFT and preference-training workflows |
| Datasets | Dataset preparation |

Your 6 GB VRAM is a significant constraint. Start with a small model and conservative settings; use a suitable cloud/Linux GPU if the experiment does not fit. Keep a held-out evaluation set and compare the base and fine-tuned model on the same tests.

Do not fine-tune simply to inject private knowledge. First determine whether RAG or better prompting is more appropriate.

---

## 18. Enterprise on-prem architecture

The laptop project is a learning/development environment. A future enterprise setup may look like:

```text
Users / Internal applications
            |
            v
      API Gateway
  Authentication / RBAC
            |
            v
      FastAPI service
            |
            v
   Model serving runtime
  Ollama / vLLM / other
            |
            v
       GPU server

Supporting platform services:
- Model repository / artifact storage
- MLflow Tracking Server + Registry
- Evaluation and benchmark pipeline
- Prometheus + Grafana
- Central logs and audit
- CI/CD, approval and rollback
```

| Layer | Example technology |
|---|---|
| Model repository | Hugging Face / internal object storage |
| Model execution | Ollama / llama.cpp / Transformers |
| Advanced high-throughput serving | vLLM (when model/runtime/hardware are supported) |
| API gateway | FastAPI |
| Fine-tuning | PEFT / TRL |
| Evaluation | Python / pytest / custom evaluators |
| Experiment tracking | MLflow |
| Model Registry | MLflow Model Registry |
| Load testing | Locust |
| Operational monitoring | Prometheus / Grafana |
| Deployment | Docker / Linux GPU server |

Production additionally requires authentication, authorization, secrets management, audit logging, data governance, capacity planning, security review, deployment controls and tested rollback.

---

## 19. Recommended execution checklist

Use this as the working completion tracker. Mark a task complete only after you have run it and inspected the output.

### Foundation and inference

- [ ] Verify Python, virtual environment, Ollama and GPU.
- [ ] Pull and run Qwen 2.5 1.5B.
- [ ] Run `scripts/check_model.py`.
- [ ] Start FastAPI and test `/health` and `/generate`.
- [x] Run pytest functional tests — latest reported result: 2 passed.
- [ ] Verify `data/eval.jsonl` exists.
- [ ] Run `scripts/evaluate.py` successfully and inspect the report.

### Performance and infrastructure

- [ ] Run `scripts/benchmark.py` and save actual measurements.
- [ ] Implement streaming and measure TTFT.
- [ ] Run CPU/RAM/disk monitoring.
- [ ] Capture GPU/VRAM metrics.
- [ ] Run Locust with 1, 5 and 10 users.
- [ ] Run a 5-minute soak test.
- [ ] Compare two model identities/configurations on the same dataset.

### MLflow

- [ ] Install MLflow in the project virtual environment.
- [ ] Start the local MLflow tracking server.
- [ ] Open the MLflow UI.
- [ ] Run `scripts/mlflow_test.py`.
- [ ] Verify the test run, parameters, metrics, tags and artifact in the UI.
- [ ] Capture the actual Ollama model digest.
- [ ] Integrate evaluation metrics and report artifact with MLflow.
- [ ] Integrate benchmark metrics and report artifact with MLflow.
- [ ] Integrate infrastructure/soak-test summaries with MLflow.
- [ ] Add safe inference logging/tracing and redaction.
- [ ] Compare MLflow runs and model identities.
- [ ] Learn actual model artifact logging and Registry versioning with a supported artifact format.

### Advanced / production

- [ ] Prometheus metrics endpoint/exporter.
- [ ] Grafana dashboards and alerts.
- [ ] Authentication, authorization and rate limiting.
- [ ] Model release approval and rollback.
- [ ] Containerized Linux/GPU deployment.
- [ ] Fine-tuning only after baseline evaluation is reliable.

---

## 20. Suggested learning sequence

| Stage | Focus | Outcome |
|---|---|---|
| 1 | Ollama, model inspection and inference | Understand local model execution |
| 2 | FastAPI and pytest | Working, tested inference API |
| 3 | Golden dataset and evaluation | Repeatable quality baseline |
| 4 | Benchmarking and streaming | Understand latency, TTFT and tokens/sec |
| 5 | CPU/GPU monitoring, load and soak tests | Understand resource limits and reliability |
| 6 | MLflow tracking and artifacts | Reproducible experiment history |
| 7 | Model identity, comparison and registry concepts | Controlled model lifecycle |
| 8 | Prometheus/Grafana and deployment | Operational observability and production architecture |
| 9 | RAG/fine-tuning | Adapt the model for a demonstrated use case |

**Immediate next action:** finish the MLflow smoke test and confirm that its run appears in the UI. Then integrate MLflow into the real evaluation and benchmark scripts. Do not proceed to model registration until you have decided what actual model artifact you intend to register.

---

## 21. Troubleshooting quick reference

| Symptom | Likely cause / check |
|---|---|
| `ollama` command not found | Install Ollama or check PATH; reopen terminal |
| Ollama connection refused | Check whether Ollama service is running and port 11434 is reachable |
| Model not found | Run `ollama list`; pull the exact model tag |
| FastAPI import error | Run Uvicorn from project root with venv active |
| Pytest hangs or takes a long time | Inference may be slow/cold; check Ollama, model load and request timeout |
| `data/eval.jsonl` missing | Create `data` folder/file and verify path from project root |
| JSON decode error | Ensure one valid JSON object per line in JSONL |
| MLflow UI unavailable | Confirm MLflow server terminal is still running on port 5000 |
| MLflow run not visible | Confirm tracking URI matches server and experiment name |
| GPU utilization low | Check Ollama processor allocation and `nvidia-smi`; CPU offload may be occurring |
| Out of memory | Reduce model/context/concurrency or use a smaller/quantized model |

---

## 22. Key concepts to be able to explain

At the end, you should be able to answer these questions:

1. What is the difference between model loading, prefill and decode?
2. Why are TTFT, total latency and tokens/sec different?
3. Why can a successful API response still be a poor model answer?
4. What is the difference between keyword evaluation and semantic/factual evaluation?
5. What changes when requests are concurrent?
6. Why do context length and KV cache affect memory?
7. What is the difference between GPU utilization and VRAM consumption?
8. What is an MLflow experiment versus a run?
9. What is the difference between MLflow parameters, metrics, tags and artifacts?
10. How do you identify the exact Ollama model content used in a test?
11. Why is an Ollama tag not automatically an MLflow Registry version?
12. When should you use MLflow Tracking, GenAI tracing, Prometheus and Grafana?
13. How do you compare two model versions fairly?
14. What evidence is required before approving a model for deployment?

**Final principle:** Every model change should be reproducible: identify the model, record the configuration and dataset, run the same evaluation/benchmark, capture resource use, store the results, review the trade-offs and retain a rollback path.
