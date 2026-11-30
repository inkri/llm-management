# RUNBOOK — Setup & Operations

Operational reference: one-time setup, then what to run and verify for each
script. For concepts and design rationale see `setup_notes.md`; for the project
overview see `readme.md`. Commands are PowerShell (Windows).

---

## 1. One-time setup

### 1.1 Python environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 1.2 Model runtime

```powershell
ollama pull qwen2.5:1.5b
ollama list
ollama ps
nvidia-smi
```

### 1.3 Configuration (optional `.env`)

Scripts read environment variables (a `.env` file at the project root is loaded
automatically). Copy the template below into `.env` and adjust as needed.

```dotenv
LLM_GATEWAY_URL=http://127.0.0.1:8000
OLLAMA_URL=http://127.0.0.1:11434
LLM_MODEL=qwen2.5:1.5b
LLM_TIMEOUT=180
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT=Local-LLM-Inference
LOG_LEVEL=INFO
```

### 1.4 Start the services (separate terminals)

```powershell
# Terminal A — MLflow tracking server
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
 http://127.0.0.1:5000

# Terminal B — FastAPI gateway
uvicorn app.main:app --host 127.0.0.1 --port 8000
http://127.0.0.1:8000/docs
```

Ollama must be running (a Windows service is fine; otherwise `ollama serve`).
#### Download and inspect the model

Use Qwen 2.5 1.5B as the initial model:

```powershell
ollama pull qwen2.5:1.5b
```

Run an interactive session:

```powershell
ollama run qwen2.5:1.5b
---

## 2. Run & check each script

> Run from the project root with the venv active. Scripts create `reports/`
> automatically and print structured logs. All accept `--help`.

### 2.1 `scripts/check_model.py` — smoke test

```powershell
python scripts/check_model.py --json reports/check.json
```

- **Verifies:** Ollama reachable, model installed, one inference returns text.
- **Check:** log shows `ALL CHECKS PASSED` and the model **digest**.
- **Output:** optional JSON report.
- **Exit:** `0` ok · `1` server unreachable · `2` model missing · `3` inference error · `4` empty response.

### 2.2 Gateway + functional tests

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000   # if not already running
pytest -v
```

- **Check:** `/health` returns `healthy`; `pytest` shows `2 passed`.
- **Explore:** Swagger at <http://127.0.0.1:8000/docs>.

### 2.3 `scripts/evaluate.py` — quality

```powershell
python scripts/evaluate.py --min-pass-rate 0.8 --mlflow
```

- **Verifies:** golden-dataset quality (`data/eval.jsonl`, keyword checks).
- **Check:** printed pass rate `>=` threshold; report at `reports/evaluation_results.json`.
- **Exit:** `0` ok · `1` below threshold · `2` dataset problem.
- **`--mlflow`:** logs metrics + report artifact.

### 2.4 `scripts/benchmark.py` — performance

```powershell
python scripts/benchmark.py --requests 20 --warmup 3 --concurrency 1 --mlflow
```

- **Verifies:** latency distribution + throughput (warm model).
- **Outputs:** `reports/benchmark_results.json`, `reports/benchmark_requests.csv`.
- **Check:** P50/P95/P99, throughput, tokens/sec recorded; failure count `0`.
- **Exit:** `0` ok · non-zero if any request failed.
- **Tip:** keep `--concurrency` low on a 6 GB GPU; Ollama may serialise.

### 2.5 `scripts/monitor.py` — resources

```powershell
python scripts/monitor.py --samples 60 --interval 2
```

- **Verifies:** CPU/RAM/disk (and GPU/VRAM when `nvidia-smi` exists).
- **Outputs:** `reports/system_metrics.csv`, `reports/system_metrics_summary.json`.
- **Check:** headroom is adequate; RAM/VRAM flat (no growing trend).
- **Tip:** run alongside a benchmark or soak test. Use `--no-gpu` to skip GPU.

### 2.6 `scripts/soak_test.py` — stability

```powershell
python scripts/soak_test.py --duration 300 --concurrency 2 --mlflow
```

- **Verifies:** sustained-load stability; success rate and latency drift.
- **Output:** `reports/soak_results.json`.
- **Check:** success rate high, failures `0`, latency stable over time.
- **Graceful stop:** `Ctrl+C` finishes in-flight requests and still writes the report.
- **Exit:** `0` no failures · `1` failures occurred.

### 2.7 `scripts/mlflow_test.py` — tracking connectivity

```powershell
python scripts/mlflow_test.py
```

- **Verifies:** tracking server reachable; logs **real** model identity (no fake metrics).
- **Check in UI** (<http://127.0.0.1:5000>): run `mlflow-connectivity-test` shows
  `model_name`, `model_digest`, `model_size_bytes`, `model_quantization_level`, tags, `notes.txt`.
- **Exit:** `0` ok · `1` tracking failure · `2` mlflow not installed.

---

## 3. Recommended sequence

`check_model` → gateway + `pytest` → `evaluate` → `benchmark` (with `monitor`) →
`soak_test` (with `monitor`) → `mlflow_test` → inspect/compare runs in the UI.

---

## 4. Exit-code summary

| Script | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| check_model | ok | server down | model missing | inference error | empty response |
| evaluate | ok | below threshold | dataset error | - | - |
| benchmark | ok | - | all failed | - | some requests failed |
| monitor | ok | - | - | - | - |
| soak_test | no failures | failures | - | - | - |
| mlflow_test | ok | tracking failure | mlflow missing | - | - |
| eval_model | ok | below threshold | dataset error | - | - |
| eval_app | ok | below threshold | dataset error | - | - |

---

## 5. Troubleshooting

| Symptom | Check |
|---|---|
| `Connection refused :11434` | Ollama running? `ollama list` |
| `Connection refused :8000` | Gateway running? (`uvicorn ...`) |
| Model not found | `ollama pull qwen2.5:1.5b`; match `LLM_MODEL` |
| Import error | venv active; `pip install -r requirements.txt` |
| Requests time out | Model cold/slow; raise `LLM_TIMEOUT` |
| CUDA out of memory | Lower model/context/concurrency; check `nvidia-smi` |
| MLflow UI empty | Tracking server up on :5000; URI/experiment match |
| GPU util low | Ollama may be CPU-offloading; check `ollama ps` |

---

## 6. Model & application evaluation (`model_app_eval/`)

Concepts and reasoning live in `model_app_eval/EVALUATION_GUIDE.md`; commands below.
All require the gateway (and MLflow for `--mlflow`).

### 6.1 Model-level evaluation — `eval_model.py`

```powershell
python model_app_eval/eval_model.py --min-pass-rate 0.8 --mlflow
```

- **Verifies:** raw model output quality across scorers (exact_match, contains, regex,
  json_valid, token_f1, semantic_similarity, llm_judge).
- **Output:** `model_app_eval/reports/model_eval_results.json` (per-scorer rates + cases).
- **Check:** overall pass rate `>=` threshold; inspect per-scorer rates.
- **Exit:** `0` ok · `1` below threshold · `2` dataset error.

### 6.2 App evaluation — `eval_app.py`

```powershell
python model_app_eval/eval_app.py --task sentiment --min-accuracy 0.8 --mlflow
python model_app_eval/eval_app.py --task classification --min-accuracy 0.8 --mlflow
```

- **Verifies:** the app returns the right label (accuracy, macro/weighted F1, per-class,
  confusion matrix, parse-failure rate, latency).
- **Output:** `model_app_eval/reports/app_eval_<task>.json`.
- **Check:** accuracy `>=` threshold; parse-failure rate low; per-class F1 reasonable.
- **Exit:** `0` ok · `1` below threshold · `2` dataset error.

### 6.3 Run a single prediction (apps)

```powershell
python model_app_eval/sentiment_app.py --text "I love this product!"
python model_app_eval/classification_app.py --labels "billing,technical,account,other" --text "I was charged twice."
```

- **Check:** JSON with a valid `label` and `ok: true`.
- **Exit:** `0` ok · `1` unparseable output · `2` gateway error.

---

## 7. Governance checks (`model_app_gov/`)

Concepts and rationale live in `model_app_gov/GOVERNANCE_GUIDE.md`. These checks are
offline (no gateway needed) and behave as a CI gate.

### 7.1 Run all (recommended)

```powershell
python model_app_gov/run_governance_checks.py
```

- **Verifies:** policy config, model card, PII scan, audit-log hash chain, safety-guard coverage.
- **Output:** `model_app_gov/reports/governance_report.json`.
- **Exit:** `0` all pass · `1` any check failed · `2` input load error.

### 7.2 Individual checks

```powershell
python model_app_gov/check_model_card.py          # required fields, risk tier, approval, policy match
python model_app_gov/scan_pii.py --path model_app_gov/data/app_logs_with_pii.jsonl --redact
python model_app_gov/check_audit_log.py           # required fields + tamper-evident hash chain
python model_app_gov/check_safety.py              # input-guard coverage
python model_app_gov/check_safety.py --live       # live refusals/leakage vs gateway
```

- **scan_pii:** exit `1` if any high-severity PII/secret found; `--redact` prints a masked copy.
- **check_safety --live:** exit `1` if guard coverage fails or live safety rate < `--min-pass-rate`.
- **check_audit_log:** exit `1` on missing fields, broken linkage or hash mismatch.

### 7.3 Policy artifacts (edit per organization)

- `model_app_gov/governance_config.json` — policy-as-code (risk tier, retention, approvals, PII rules).
- `model_app_gov/model_card.json` — model card validated by `check_model_card.py`.
- `data/app_logs_with_pii.jsonl` demonstrates detection; defaults scan the clean log and pass.

---

## 8. Fine-tuning & adaptation (`model_finetuning/`)

Concepts, decision guide and trade-offs live in `model_finetuning/FINETUNING_GUIDE.md`.
Data prep, the classifier demo, the prompt baseline and before/after evaluation run with
the current environment; LoRA/DPO need optional GPU dependencies.

### 8.1 Data preparation

```powershell
python model_finetuning/prepare_dataset.py --input model_finetuning/data/sft_qa.jsonl
python model_finetuning/prepare_dataset.py --input raw.jsonl --eval heldout.jsonl --scrub-pii
```

- **Does:** validate, normalise, dedup, PII-scrub, decontaminate vs eval, split, dataset card.
- **Output:** `data/prepared/{train,val}.jsonl` + `dataset_card.json`. Exit `0`.

### 8.2 Runnable before/after demos (no GPU)

```powershell
python model_finetuning/finetune_classifier.py                  # majority baseline vs trained
python model_finetuning/finetune_prompt_baseline.py --dry-run   # zero vs few-shot (offline)
python model_finetuning/finetune_prompt_baseline.py --k 3       # live via gateway
```

- **classifier:** prints BEFORE (majority class) vs AFTER (trained) accuracy/F1 and delta.
- **prompt baseline:** before = zero-shot, after = few-shot; `--dry-run` needs no gateway.

### 8.3 LoRA / QLoRA SFT (optional GPU deps)

```powershell
python model_finetuning/finetune_lora.py --check
python model_finetuning/finetune_lora.py --dry-run
python model_finetuning/finetune_lora.py --load-in-4bit --epochs 1
```

- **Requires:** `torch`, `transformers`, `peft` (+`bitsandbytes` for `--load-in-4bit`).
- `--check` exits `2` if deps are missing; `--dry-run` validates data/config only.

### 8.4 Preference tuning — DPO (optional GPU deps)

```powershell
python model_finetuning/finetune_dpo.py --check
python model_finetuning/finetune_dpo.py --dry-run
```

- **Requires:** `torch`, `transformers`, `trl`, `peft`, `datasets`.
- Needs a reference model (roughly 2x SFT VRAM); best on a rented GPU.

### 8.5 Before/after evaluation (Ollama)

```powershell
python model_finetuning/evaluate_finetune.py --check
python model_finetuning/evaluate_finetune.py --base-model qwen2.5:1.5b --tuned-model mytag --mlflow
```

- **Does:** same held-out prompts, fixed decoding, quality metrics + latency, base vs tuned.
- `--check` lists tags and exits `2` if base/tuned is missing.

### 8.6 Edge quantization planner

```powershell
python model_finetuning/quantize_edge.py --check
python model_finetuning/quantize_edge.py --quant Q4_K_M --gguf artifacts/model-f16.gguf
```

- **Does:** writes a `Modelfile` + exact `llama-quantize` / `ollama create` / evaluate commands.
- `--check` exits `2` if the `ollama` binary is missing. Then run the printed commands.

---

## 9. Agentic AI (`llm_agents/`)

Concepts, evolution and evaluation live in `llm_agents/AGENTIC_AI_GUIDE.md`. All demos
use the local Ollama model and disable Agno telemetry.

### 9.1 One-time install

```powershell
pip install agno ollama "mcp>=2.1.0,<3.0.0" "fastmcp>=4.0.0,<5" openai
```

### 9.2 Run the demos

```powershell
python llm_agents/single_agent.py       # one agent + local tools
python llm_agents/pipeline_demo.py      # planner -> policy/ticket specialists -> writer
python llm_agents/team_demo.py          # native Agno Team (coordinator + members)
python llm_agents/mcp_demo.py           # tools served over MCP (stdio)
python llm_agents/skills_demo.py        # on-demand SKILL.md procedures
```

- **Model:** defaults to `LLM_MODEL`. Override with `--model`.
- **Team caveat:** a 1.5B coordinator often answers without delegating; try
  `--model llama3.1:8b` for native team logic, or use the deterministic pipeline.
- **MCP:** `mcp_demo.py` spawns `llm_agents/mcp_server.py` over stdio.
- **Skills:** folder name must equal the `SKILL.md` frontmatter `name`.

### 9.3 Agent evaluation

```powershell
python llm_agents/evaluate_agents.py
python llm_agents/evaluate_agents.py --limit 3 --model qwen2.5:1.5b
```

- **Compares:** no-tools baseline vs tool-using agent.
- **Reports:** task success, expected-tool accuracy, tools/task, latency, tokens.
- **Output:** `llm_agents/reports/agent_eval.json`. Exit `0` on completion.
