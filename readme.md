# Local LLM Engineering

A production-oriented reference for running, serving, evaluating, benchmarking,
monitoring and tracking a **locally hosted LLM for enterprise-style inference**.
Built on a laptop stack but structured so the thinking scales to an on-prem GPU server.

- **Stack:** Windows 11 · Python 3.11 · Ollama · Qwen 2.5 1.5B · FastAPI · MLflow
- **Hardware:** NVIDIA RTX 4050 Laptop (6 GB VRAM, ~24 GB RAM)

### Documentation map (no duplication)

| File | Purpose |
|---|---|
| `readme.md` (this) | Overview, status, repository map, goals |
| `RUNBOOK.md` | One-time setup + how to run and verify each script (commands) |
| `setup_notes.md` | Concepts and design rationale (no commands) |
| `model_app_eval/EVALUATION_GUIDE.md` | LLM & LLM-application evaluation techniques, with examples |
| `model_app_gov/GOVERNANCE_GUIDE.md` | LLM & LLM-application governance concepts + automated checks |
| `model_finetuning/FINETUNING_GUIDE.md` | Fine-tuning types, decision guide, data prep, quantization, edge, prompts |
| `llm_agents/AGENTIC_AI_GUIDE.md` | Agentic AI evolution, multi-agent patterns, MCP, skills, evaluation |
| `info_sys_llm.txt` | Raw environment capture and original progress log |

---

## Goal

Cover the full engineering lifecycle of a locally served LLM: **serve → test →
evaluate → benchmark → monitor → resilience → track → govern**. Each stage answers a
different question; passing one does not imply another.

> Principle: start small, measure real numbers, never present placeholders as results.

---

## Status Snapshot

Legend: ✅ production · 🟡 working, limited · ⛔ planned.

| Area | Status | Notes |
|---|---|---|
| Model runtime (Ollama + Qwen 1.5B) | ✅ | GPU offload verified via `ollama ps` / `nvidia-smi` |
| FastAPI gateway (`/health`, `/generate`) | ✅ | env-configured, validated, logged (`app/main.py`) |
| Smoke check | ✅ | `scripts/check_model.py` — server/model/inference, exit codes |
| Functional tests | ✅ | `tests/test_api.py` — 2 passed |
| Quality evaluation | ✅ | `scripts/evaluate.py` — golden JSONL, pass-rate gate, MLflow |
| Benchmarking | ✅ | `scripts/benchmark.py` — warmup, concurrency, P50/P95/P99, MLflow |
| Resource monitoring | ✅ | `scripts/monitor.py` — CPU/RAM/disk + optional GPU, CSV/JSON |
| Soak testing | ✅ | `scripts/soak_test.py` — concurrent, graceful shutdown, MLflow |
| MLflow tracking | ✅ | `scripts/mlflow_test.py` + shared `scripts/mlflow_utils.py` |
| Model identity (digest) | ✅ | logged as MLflow params |
| Fine-tuning & adaptation | 🟡 | data prep, classifier + prompt baselines, before/after eval runnable; LoRA/DPO need optional GPU deps |
| Agentic AI (Agno) | 🟡 | single agent, pipeline, MCP, skills, agent eval runnable; native Team coordination limited on 1.5B |
| Load testing (Locust) | ⛔ | concept only; no `locustfile.py` yet |
| Prometheus / Grafana | ⛔ | planned observability stage |
| Auth / rate limit / registry / deploy | ⛔ | enterprise roadmap |

---

## Repository Map

| Path | Purpose |
|---|---|
| `app/main.py` | FastAPI gateway over Ollama |
| `scripts/common.py` | Shared config, logging, retrying HTTP, report utils |
| `scripts/mlflow_utils.py` | MLflow helpers (identity, artifacts) |
| `scripts/check_model.py` | Stack smoke test |
| `scripts/evaluate.py` | Quality evaluation vs golden dataset |
| `scripts/benchmark.py` | Latency/throughput benchmark |
| `scripts/monitor.py` | Host + GPU resource sampling |
| `scripts/soak_test.py` | Sustained-load stability test |
| `scripts/mlflow_test.py` | Tracking connectivity + model identity |
| `scripts/compare_models.py` | Multi-model prompt comparison (extend to ≥2 models) |
| `tests/test_api.py` | API integration tests |
| `model_app_eval/` | LLM + app evaluation (guide, sentiment/classification apps, eval harnesses, datasets) |
| `model_app_gov/` | LLM/app governance (guide, model card, PII/safety/audit checks, CI orchestrator) |
| `model_finetuning/` | Adaptation toolkit (guide, data prep, classifier/prompt/LoRA/DPO scripts, eval, edge-quant planner) |
| `llm_agents/` | Agentic AI (guide, single agent, pipeline/team, MCP server + demo, skills, eval) |
| `data/eval.jsonl` | Golden evaluation dataset |
| `reports/` | Generated JSON/CSV reports (git-ignored) |

---

## Lifecycle

```
Serve → Test → Evaluate → Benchmark → Monitor → Resilience → Track → Adapt → Orchestrate → Govern
```

- **Serve:** one stable API over the runtime; clients never call Ollama directly.
- **Test:** plumbing is alive (API ↔ Ollama ↔ model).
- **Evaluate:** answer quality on a fixed golden set.
- **Benchmark:** latency distribution + tokens/sec under control.
- **Monitor:** hardware headroom (CPU/RAM/GPU/VRAM/disk).
- **Resilience:** stability under concurrency and over time.
- **Track:** reproducible runs (params, metrics, artifacts, model identity).
- **Adapt:** fine-tune/quantize only after a measurable baseline; verify before/after.
- **Orchestrate:** compose tool-using agents (pipeline/team) with MCP and skills.
- **Govern:** approve / deploy / roll back safely.

---

## Enterprise Readiness Checklist

- [x] Real metrics + model digest logged to MLflow.
- [x] Evaluation with a pass-rate gate.
- [x] Benchmark with percentile distribution + warmup + concurrency.
- [x] Resource monitoring with summary + optional GPU.
- [x] Concurrent soak test with graceful shutdown.
- [ ] Locust load test at 1/5/10 users (RPS + P95 + resources).
- [ ] Prometheus metrics + Grafana dashboards/alerts.
- [ ] AuthN/AuthZ, rate limiting, secrets, audit logging.
- [ ] Model release approval + tested rollback.
- [ ] Containerized Linux/GPU deployment.
- [x] Fine-tuning toolkit (data prep, classifier/prompt baselines, before/after eval).
- [x] Agentic toolkit (single agent, pipeline, MCP, skills, agent evaluation).
- [ ] LoRA/DPO training on a provisioned GPU (scripts ready; heavy deps not installed).
- [ ] Native multi-agent Team coordination on a stronger local model (scripts ready).

---

## Principles

- Measure, don't guess; separate measured results from placeholders.
- Reproduce everything: model identity + config + dataset + code version per run.
- Change one variable at a time; compare under identical conditions.
- Keep serving, quality, performance, monitoring, tracking and governance distinct.
- Always retain a rollback path before approving a model.



## Next TODO
Not yet covered (highest value first):
- RAG — chunking, embeddings, vector DB, reranking, citations.
- Agents & tool calls — function calling, MCP, multi-step orchestration.
- Security — prompt injection/jailbreak, auth, rate limits, secrets, sandboxing.
- Observability — tracing (OpenTelemetry), token/cost metrics, Prometheus/Grafana.
- Serving scale — vLLM/TGI, batching, KV/semantic caching, structured/grammar decoding.
- Model registry & CI/CD — versioning, A/B + canary, rollback automation.
- Drift & feedback loop — quality drift monitoring, human feedback, retraining.
- Eval rigor — judge bias, statistical significance, human eval, red-teaming.
- Ops/legal — licensing/provenance, data lineage, cost budgeting, long-context/memory.