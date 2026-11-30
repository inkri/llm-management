# Local LLM Engineering — Operations & Concepts Handbook

A hands-on reference for running, serving, evaluating, benchmarking, monitoring and
tracking a **local LLM for enterprise-style inference**. Built with a small model on a
laptop stack, but structured so the thinking scales to an on-prem GPU server.

- **Stack:** Windows 11 · Python 3.11 · Ollama · Qwen 2.5 1.5B · FastAPI · MLflow
- **Hardware:** NVIDIA RTX 4050 Laptop (6 GB VRAM, ~24 GB RAM)
- **Deep-dive notes:** see `setup_notes.md` (full tutorial) and `info_sys_llm.txt` (raw system/progress log)
- **This file:** the concise map — what is covered, what is missing, the goals, and the concepts worth mastering. No code here on purpose.

---

## 1. Goal

Demonstrate the full engineering lifecycle of a locally served LLM:

1. Serve a model through a stable API.
2. Prove it works (functional tests).
3. Prove it is *good* (quality evaluation).
4. Prove it is *fast* (performance benchmarking).
5. Prove the *machine can sustain it* (infra monitoring + resilience).
6. Prove it is *reproducible/traceable* (experiment tracking + model identity).
7. Reason about the *journey to enterprise* (security, scale, release control).

> Working principle: **start small, measure real numbers, distinguish measured results
> from illustrative placeholders, then add complexity.**

---

## 2. Status Snapshot

Legend: ✅ implemented · 🟡 partial / needs verification · ⛔ missing

| Area | Status | Notes |
|---|---|---|
| Model download / runtime (Ollama + Qwen 1.5B) | ✅ | `ollama list/ps`, GPU 100% offload observed |
| FastAPI gateway (`/health`, `/generate`) | ✅ | `app/main.py`, Swagger at `/docs` |
| Functional API tests | ✅ | `tests/test_api.py` — 2 passed (slow ~314s) |
| Golden eval dataset | ✅ | `data/eval.jsonl` (4 cases, keyword checks) |
| Quality evaluation | 🟡 | `scripts/evaluate.py` — keyword match only |
| Benchmarking | 🟡 | `scripts/benchmark.py` — sequential, no TTFT |
| CPU/RAM/disk monitoring | 🟡 | `scripts/monitor.py` — snapshot to CSV |
| GPU/VRAM monitoring | ⛔ | only `nvidia-smi` commands; no script |
| Load testing (Locust) | ⛔ | concept + `locustfile` not present |
| Soak testing | ✅ | `scripts/soak_test.py` — sequential 5 min |
| Model comparison | 🟡 | `scripts/compare_models.py` — single model only |
| MLflow connectivity | 🟡 | `scripts/mlflow_test.py` — **logs placeholder metrics** |
| MLflow integrated into eval/benchmark | ⛔ | not wired; `mlflow_utils.py` absent |
| Model identity (digest) tracking | ⛔ | concept only |
| Prometheus / Grafana | ⛔ | future stage |
| Auth / rate limiting / registry / deploy | ⛔ | enterprise roadmap |

---

## 3. Repository Map (no code)

| Path | Purpose |
|---|---|
| `app/main.py` | FastAPI gateway → proxies to Ollama; returns latency + token counts |
| `scripts/check_model.py` | Smoke test: server up, model present, one inference works |
| `scripts/evaluate.py` | Runs golden dataset, keyword PASS/FAIL, prints accuracy |
| `scripts/benchmark.py` | Sequential latency (avg/min/max/P50/P95) + tokens/sec |
| `scripts/compare_models.py` | Same prompts across model list (extend to >1 model) |
| `scripts/monitor.py` | 30× CPU/RAM/disk samples → CSV |
| `scripts/soak_test.py` | Sustained requests for 5 min; counts success/fail |
| `scripts/mlflow_test.py` | Verifies MLflow connectivity (uses dummy metrics — not real) |
| `tests/test_api.py` | Pytest integration tests (require live server) |
| `data/eval.jsonl` | Golden dataset (prompt + expected + check keyword) |
| `system_metrics.csv` | Sample output from monitor run |
| `setup_notes.md` | Full tutorial / handbook |
| `info_sys_llm.txt` | System capture + progress log |

> Gaps flagged by map: referenced-but-missing `reports/`, `locustfile.py`,
> `scripts/mlflow_utils.py`, `app/__init__.py`, `.gitignore`.

---

## 4. The Lifecycle (how the pieces connect)

```
Serve  → Test  → Evaluate  → Benchmark  → Monitor  → Resilience  → Track  → Govern
```

- **Serve:** one API abstraction over the runtime so clients don't call Ollama directly.
- **Test:** fast pass/fail that the plumbing (API ↔ Ollama ↔ model) is alive.
- **Evaluate:** is the *answer quality* acceptable on a stable golden set?
- **Benchmark:** is it *fast enough* — latency distribution + tokens/sec?
- **Monitor:** does the *hardware* have headroom (CPU/RAM/GPU/VRAM/disk)?
- **Resilience:** does it *stay stable* under load and over time?
- **Track:** is every run *reproducible* (params, metrics, artifacts, model identity)?
- **Govern:** can a model be *approved, deployed, rolled back* safely?

Each stage answers a different question. "API returned 200" ≠ "model is good" ≠ "model is fast" ≠ "system is stable."

---

## 5. Core Concepts to Master

### Inference mechanics
- **Prefill** (process input) vs **decode** (generate token-by-token) — different costs.
- **TTFT** (time to first token) vs **total latency** vs **tokens/sec** — three distinct numbers.
- **KV cache** grows with context + concurrency → drives VRAM pressure.
- **Context window** bounds input + conversation; exceeding it fails or truncates.
- **Quantization** trades memory/speed against quality; the tag hides the real config → track the **digest**.
- GPU ≠ guaranteed: Ollama may split CPU/GPU; verify with `ollama ps` + `nvidia-smi`.

### Evaluation
- Keyword match only proves a phrase appears — **not** correctness/completeness.
- Escalation ladder: exact match → accuracy/precision/recall/F1 → ROUGE/BLEU → semantic similarity → **groundedness/faithfulness** (RAG) → hallucination review → schema validity → human review.
- Keep a **held-out** set; version the dataset; separate tuning data from final eval.

### Performance
- Report a **distribution** (P50/P95/P99), never a single run.
- Distinguish **cold start** vs **warm**; warm up before measuring.
- Separate client-observed latency from runtime-reported generation duration.
- Throughput ≠ concurrency: Ollama may serialize/queue requests.

### Monitoring & resilience
- **GPU utilization vs VRAM** are different bottlenecks.
- Watch temperature/power for thermal throttling; disk for model/artifact storage.
- **Load** (concurrency) vs **stress** (breaking point) vs **soak** (stability over time).
- Diagnose: high latency + low GPU util → CPU offload or queueing.

### MLflow
- **MLflow Tracking ≠ serving.** Ollama keeps serving.
- **Ollama tag ≠ MLflow version.** Log name **and digest** as identity; a manifest ≠ weights.
- Know **params vs metrics vs tags vs artifacts**.
- **Run-per-batch** (eval/benchmark), not run-per-request; use **tracing** for per-request.
- **Registry** is for real model artifacts in a supported flavor — a later step.

### Enterprise
- **Tracking** (history) vs **tracing** (per-call) vs **Prometheus/Grafana** (live ops) are complementary, not interchangeable.
- Production adds: **auth, RBAC, rate limiting, secrets, audit, data governance, capacity planning, CI/CD, release approval, rollback.**
- Lifecycle: candidate → evaluate → review → approve → deploy → rollback.
- Prefer **prompting → RAG → LoRA/QLoRA → SFT/DPO** in that order; fine-tune only when justified.

---

## 6. What's Covered (evidence in repo)

- End-to-end local inference path proven working (Ollama → FastAPI → client).
- Functional tests passing (`2 passed`).
- Golden dataset with a repeatable keyword-based scorer.
- Baseline latency/P50/P95 + tokens/sec benchmark.
- Resource snapshot monitoring + a sequential soak test.
- MLflow connectivity proven (server, experiment, run, params/metrics/tags/artifact).
- Model identity captured at the human-readable tag level (`ollama list/ps`, digest available).

---

## 7. What's Missing / To Verify

- **MLflow logging is honest:** `mlflow_test.py` uses **placeholder** metrics — replace with real measured values; wire MLflow into `evaluate.py` + `benchmark.py` (add `scripts/mlflow_utils.py`).
- **Real digest capture** logged as tag for every run.
- **TTFT** via streaming (current API is non-streaming).
- **GPU/VRAM/temperature/power** metric capture script.
- **Locust load testing** (`locustfile.py`) at 1/5/10 users; record RPS + P95 + resources.
- **True model comparison** (≥2 models/digests on the same fixed conditions).
- **More eval rigor:** semantic/groundedness checks, error cases, negative tests.
- **Concurrency soak** (current soak is sequential).
- **Missing scaffolding:** `reports/`, `.gitignore`, `app/__init__.py`, `mlflow_utils.py`.
- **Observability + production:** Prometheus/Grafana, auth, rate limiting, registry, deploy/rollback.

---

## 8. Enterprise Readiness Checklist

- [ ] Every run logs real metrics + model **digest** to MLflow.
- [ ] Eval covers correctness, groundedness, schema, and negatives.
- [ ] Benchmark reports P50/P95/P99 + TTFT + tokens/sec on warm model.
- [ ] Load + soak tests with resource use captured.
- [ ] GPU/VRAM/thermal monitoring automated.
- [ ] Prometheus metrics + Grafana dashboard + alerts.
- [ ] AuthN/AuthZ, rate limiting, secrets, audit logging.
- [ ] Model release approval + tested rollback.
- [ ] Containerized Linux/GPU deployment.
- [ ] Fine-tuning only after baseline eval is reliable.

---

## 9. Run Order (pointer only)

Start Ollama (or use service) → start FastAPI gateway → run smoke check → run tests →
run evaluation → run benchmark → run monitoring alongside a load/soak run → start
MLflow server and log runs → compare runs by digest + metrics.

See `setup_notes.md` for exact commands per step.

---

## 10. Guiding Principles

- **Measure, don't guess.** Never present placeholder numbers as results.
- **Reproduce everything.** Model identity + config + dataset + code version travel with each run.
- **One change at a time.** Compare models under identical conditions.
- **Separate concerns.** Serving, quality, performance, monitoring, tracking, governance are distinct questions.
- **Keep a rollback path.** A model is not "approved" until it can be safely reverted.
