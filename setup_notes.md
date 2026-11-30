# Concepts & Design Rationale

The *why* behind the project: the mental models, trade-offs and enterprise
considerations that make local-LLM management more than running a model. No
commands here — see `RUNBOOK.md`; implementation lives in `scripts/` and `app/`.

---

## 1. Inference mechanics

- **Model weights** are the parameters that generate text; **tokenizer** maps text to IDs.
- **Prefill** processes the input prompt; **decode** produces output token-by-token. They have different costs and bottlenecks.
- **KV cache** stores attention keys/values so prior context is not recomputed each decode step. It grows with **context length × concurrency** and is the usual driver of VRAM pressure.
- **Context window** bounds input + conversation; exceeding it truncates or fails.
- **Quantization** lowers weight precision to save memory/raise speed, with possible quality cost. The human tag hides this — track the immutable **digest**.
- **A GPU does not guarantee GPU execution.** The runtime may offload to CPU; verify with runtime status and `nvidia-smi`.

## 2. What "good" means (evaluation)

Keyword matching only proves a phrase appears — not correctness, completeness or
semantic equivalence. Escalate rigor as stakes rise:

| Level | Example metric | Use when |
|---|---|---|
| Exact match | equality | short factual/structured output |
| Classification | accuracy, precision, recall, F1 | labels/extraction |
| Overlap | ROUGE / BLEU | limited reference-based text |
| Semantic | embedding similarity | paraphrase comparisons (not truth) |
| Groundedness | faithfulness to context | RAG |
| Hallucination | unsupported-claim review | open-ended answers |
| Schema | JSON validity | structured generation |
| Human | rubric review | high-impact decisions |

Keep a **held-out** golden set, version it, and separate tuning data from final
evaluation to get a meaningful generalization estimate.

## 3. What "fast" means (performance semantics)

- **TTFT** (time to first token), **total latency**, and **tokens/sec** are three different numbers; a non-streaming call cannot measure TTFT.
- Report a **distribution** (P50/P95/P99), not a single run.
- Distinguish **cold start** from **warm** inference; always warm up before measuring.
- **Throughput ≠ concurrency.** Runtimes may queue/serialise; more users do not always mean more throughput.
- Separate **client-observed latency** from **runtime-reported generation duration**.

## 4. What "stable" means (monitoring & resilience)

- **GPU utilization vs VRAM** are different bottlenecks; watchdog both.
- Watch **temperature/power** for thermal throttling; **disk** for model/artifact storage.
- **Load** (concurrency), **stress** (breaking point) and **soak** (stability over time) answer different reliability questions.
- Diagnose: high latency + low GPU utilization → CPU offload or queuing. Rising memory over a soak → leak or cache growth.

## 5. Experiment tracking — the MLflow mental model

- **MLflow Tracking is not serving.** Ollama keeps serving; MLflow records.
- **Ollama tag ≠ MLflow version.** Log name **and digest**; a manifest is metadata, not weights.
- Know the four primitives: **params** (inputs/config), **metrics** (numeric outcomes), **tags** (labels/metadata), **artifacts** (files/reports).
- **Run-per-batch** for evaluation/benchmark/soak; use **tracing** for per-request observability. Never create one long-lived run per HTTP request at volume.
- **Model Registry** applies to real model artifacts in a supported flavor — a later step. Until then, govern by digest + metrics + approval.

## 6. Enterprise on-prem architecture

```
Users / apps → API gateway (auth, RBAC, rate limit) → FastAPI service
             → serving runtime (Ollama / vLLM) → GPU server

Supporting: model/artifact store · MLflow Tracking + Registry ·
evaluation & benchmark pipeline · Prometheus + Grafana · central logs/audit ·
CI/CD with approval & rollback
```

- **Tracking** (history), **tracing** (per-call), and **Prometheus/Grafana** (live ops) are complementary, not interchangeable.
- Production also needs: authentication, authorization, secrets management, audit logging, data governance, capacity planning, security review and tested rollback.
- **Release lifecycle:** candidate → evaluate → review (quality/latency/risk) → approve → deploy → rollback on failed checks.

## 7. Adapt before you train

Preferred order when the model falls short:

1. **Prompt engineering**
2. **RAG** when the need is external/private knowledge
3. **LoRA/QLoRA** for demonstrated behavior/style/task adaptation
4. **SFT / DPO / distillation** when clearly justified

Do not fine-tune merely to inject facts — prefer RAG or better prompting. 6 GB
VRAM is a hard constraint for training; use a suitable GPU when needed and always
compare base vs adapted on the same held-out set.

## 8. Key questions to be able to answer

1. Prefill vs decode — why do they have different costs?
2. Why are TTFT, total latency and tokens/sec distinct?
3. Why can a 200 OK response still be a poor answer?
4. Keyword vs semantic vs factual evaluation — when does each mislead?
5. What changes under concurrency, and why may throughput plateau?
6. How do context length and KV cache affect memory?
7. GPU utilization vs VRAM — what does each reveal?
8. MLflow experiment vs run; params vs metrics vs tags vs artifacts?
9. How do you pin the exact model content used in a test? (digest)
10. When to use Tracking vs tracing vs Prometheus/Grafana?
11. How do you compare two models fairly?
12. What evidence is required before approving a model for deployment?

**Final principle:** every model change should be reproducible — identify the
model, record config and dataset, run the same evaluation/benchmark, capture
resource use, store results, review trade-offs and retain a rollback path.
