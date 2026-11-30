# Fine-Tuning & Adaptation Guide

A decision companion for local-LLM work: what each fine-tuning type is, what it costs,
and **which one to pick for a given business need**. Rule of thumb: apply the cheapest
intervention that works, and only train when you can measure a before/after gain on a
held-out set.

---

## 1. Pick the right tool (business need → technique)

| Business need | Start with | Then escalate to | Why |
|---|---|---|---|
| Better formatting, tone, structure | Prompt engineering | Few-shot, then LoRA SFT | Training is expensive; prompts are instant |
| Teach private/domain knowledge | RAG (retrieval) | Continued pretraining (rare) | FT bakes behavior, not facts; knowledge drifts |
| Match brand voice / support language | Few-shot | LoRA/QLoRA SFT | Style is learnable from modest examples |
| Raise accuracy on a labeled task | Prompt + few-shot | Classifier head or SFT, then DPO | Measure with task metrics |
| Align preferences (helpful/safe/concise) | Prompt + safety rules | SFT then DPO/ORPO | Preference tuning assumes a good SFT base |
| Fit small/fast on edge devices | Quantization (PTQ) | Distillation, smaller model | Quantizing is cheaper than training |
| New language / heavy jargon | Continued pretraining | SFT on domain tasks | Domain adaptation then task tuning |
| Strict JSON / tool-call output | Prompt + schema + constrained decoding | SFT on structured examples | Training reduces parse failures |
| Large proprietary corpus Q&A | RAG | Distill behavior | RAG avoids retraining per doc update |

**Golden rule:** if a prompt or RAG solves it, do not fine-tune. Fine-tuning changes
*behavior and style reliably*; RAG changes *knowledge cheaply*. Use both together for
best quality.

---

## 2. Adaptation options that are not training (try first)

| Option | Changes | Data needed | Latency cost | When to use |
|---|---|---|---|---|
| Prompt engineering | Instructions, format, schema | None | None | Always the first step |
| Few-shot / in-context | Examples in the prompt | 3–10 examples | Higher (longer prompt) | Style/format with little data |
| RAG | Injected retrieved context | A document store | Retrieval + longer context | Fresh/private facts |
| Constrained decoding | Output syntax | A schema/grammar | Slight | Guaranteed JSON/tool calls |

---

## 3. Fine-tuning types

| Type | What it changes | Data | Cost / VRAM (1.5B) | Best for | Cautions |
|---|---|---|---|---|---|
| **Full fine-tuning** | All weights | Thousands of pairs | High (needs 24GB+) | Max quality, large budget | Overkill locally; catastrophic forgetting |
| **Instruction tuning (SFT)** | Behavior via demonstrations | 100s–10Ks `{instruction, output}` | Moderate | Teaching tasks/format | Garbage-in-garbage-out |
| **LoRA** | Small low-rank adapters | Same as SFT | Low (~6–8GB for 1.5B) | Most local projects | Rank/LR tuning; merge before deploy |
| **QLoRA** | LoRA on 4-bit base | Same as SFT | Lowest (~4–6GB) | Small GPUs, bigger models | Slight quality loss; slower |
| **PEFT variants** (adapters, prefix/prompt tuning) | Tiny inserted params | Same as SFT | Low | Multi-task adapter swapping | Tooling support varies |
| **Preference tuning** (DPO/ORPO/RLHF) | Ranking of outputs | `{prompt, chosen, rejected}` | Moderate–high | Helpfulness/safety/verbosity | Needs a solid SFT model first |
| **Continued pretraining** | Broad language/domain distribution | Large raw corpus | High | New language/jargon | Expensive; risk of forgetting |
| **Distillation** | Student learns teacher outputs | Teacher generations | Medium | Cheaper/smaller deployment | Teacher quality caps student |
| **Classification head** | Task head on embeddings | Labeled text | Very low | Intent/routing/sentiment | Not generative; task-specific |

**Practical default for this repo (6GB laptop GPU):** QLoRA on a 1.5B model, or a
classifier head for narrow tasks. Full FT and preference tuning belong on rented GPUs.

---

## 4. Data preparation (the highest-leverage step)

Quality beats quantity. 500 clean, consistent examples usually beat 5,000 noisy ones.

### Formats (JSONL, one object per line)

```json
{"instruction": "Classify the message.", "input": "I was charged twice.", "output": "billing"}
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
{"prompt": "Explain refunds.", "chosen": "Clear, concise answer.", "rejected": "Rambling answer."
}
{"text": "App crashes on upload.", "label": "technical"}
```

- **SFT / instruction:** `instruction` + optional `input` + `output` (or `messages`).
- **Preference:** `prompt` + `chosen` + `rejected` (for DPO/ORPO).
- **Classification:** `text` + `label`.

### Checklist

1. **Schema consistency** — one format, fixed field names, no empty outputs.
2. **Deduplicate** — exact and near-duplicate rows inflate metrics.
3. **Decontaminate** — remove training rows that leak into the eval set.
4. **Balance** — cap over-represented labels/tasks; report the distribution.
5. **Length control** — drop or truncate extreme outliers; respect `max_seq_len`.
6. **Chat template** — format with the model's own template; mask prompt tokens so loss
   is computed on the answer only.
7. **Splits** — train/validation (and a locked test set) with a fixed seed.
8. **Privacy/licensing** — scrub PII, confirm consent and license before training.
9. **Dataset card** — record source, size, labels, splits, and known gaps.

`prepare_dataset.py` automates: validation, dedup, PII scrubbing, decontamination,
splitting, and a dataset card.

---

## 5. Improving accuracy, response quality, and local-data understanding

| Lever | Effect | Notes |
|---|---|---|
| Better data curation | Largest gains | Clean, consistent, representative examples |
| Eval-driven iteration | Prevents regressions | Fixed held-out set, same decoding params |
| Learning rate | Stability | Start ~1e-4 (LoRA), lower for full FT |
| Epochs + early stopping | Avoid overfitting | Usually 1–3 epochs for SFT |
| LoRA rank/alpha + target modules | Capacity | Raise rank for harder tasks; tune modules |
| Loss masking on answers | Cleaner learning | Compute loss only on completion tokens |
| Curriculum / ordering | Faster convergence | Easy → hard, or grouped by task |
| RAG hybrid | Fresh knowledge | FT for behavior, RAG for facts |
| Distillation | Cost/latency | Train a small student on a strong teacher |
| Guardrail metrics | Quality safety | Track refusal/leak/hallucination alongside accuracy |

**Local data understanding** comes from *representative* examples (real user phrasing,
domain vocabulary, edge cases) plus retrieval for facts — not from volume alone.

---

## 6. Quantization (quality vs size vs speed)

| Method | When | Formats | Notes |
|---|---|---|---|
| **PTQ** (post-training) | Default | GGUF, GPTQ, AWQ, bitsandbytes | No retraining; fast to apply |
| **QAT** (quantization-aware) | Max quality at low bits | Framework-specific | Requires training; best for INT4/INT2 |

| Precision | Approx size (1.5B) | Quality | Use |
|---|---|---|---|
| FP16 | ~3 GB | Reference | GPU serving |
| Q8_0 | ~1.6 GB | Near-lossless | Quality-first edge |
| Q5_K_M | ~1.1 GB | Very good | Balanced default |
| Q4_K_M | ~0.9 GB | Good | **Common edge default** |
| Q3_K_M | ~0.7 GB | Noticeable loss | Tight RAM |
| Q2_K | ~0.5 GB | Degraded | Last resort |

**Always re-evaluate after quantization** on the same held-out set; quality can drop
unevenly across tasks. Then measure latency and VRAM to confirm the trade is worth it.

---

## 7. Deployment on edge

Pipeline: **fine-tune → merge adapter → convert to GGUF → quantize → serve (llama.cpp
or Ollama) → evaluate → monitor.**

| Constraint | Recommendation |
|---|---|
| 4–8 GB RAM/VRAM | 1–3B model, Q4_K_M, short context |
| CPU-only | Small model + Q4; expect higher latency |
| Low latency | Quantize + limit context + stream tokens |
| Offline/privacy | Fully local, no external calls |
| Many devices | LoRA adapters per task, one base model |

Edge cautions: thermal throttling, cold-start time, limited context, and no GPU means
throughput drops — benchmark on the target device, not the dev laptop.

---

## 8. Prompts and fine-tuning together

- **Prompts define the contract** (role, format, refusal rules, schema); keep them in
  version control and reuse them at train and inference time.
- **Few-shot examples** are the cheapest way to shift style before training.
- **SFT bakes in behavior** that prompts cannot guarantee (strict format, tone, tool use).
- **Do not fine-tune for facts**; use RAG so knowledge stays current.
- At inference, keep the same system prompt/template used during training.

---

## 9. Before/after evaluation protocol

1. Freeze a **held-out test set** and never train on it.
2. Fix **decoding parameters** (temperature, top_p, max tokens) for both runs.
3. Score **task metrics** (exact/contains/token-F1/JSON-valid) plus a **quality judge**.
4. Track **guardrails** (refusal correctness, leakage, hallucination rate).
5. Measure **latency, tokens/sec, VRAM/RAM** — quality is only half the decision.
6. Report deltas with sample sizes; small sets are noisy.

`evaluate_finetune.py` runs this for two model tags (base vs tuned vs quantized).

---

## 10. Local hardware reality (RTX 4050 6GB)

- **Feasible:** QLoRA/LoRA on 1.5B, classifier heads, prompt baselines, GGUF inference.
- **Not feasible locally:** full fine-tuning of ≥1.5B, preference tuning at scale,
  continued pretraining. Use a rented GPU; ship a quantized model back.
- Prefer **adapters + one base model** to save disk and VRAM on edge.

---

## 11. Script map

| Script | Purpose | Needs |
|---|---|---|
| `prepare_dataset.py` | Validate, dedup, scrub, decontaminate, split, dataset card | stdlib |
| `finetune_prompt_baseline.py` | Zero-shot vs few-shot (prompt adaptation) before/after | gateway or `--dry-run` |
| `finetune_classifier.py` | Classification-head fine-tune, before/after metrics | scikit-learn (installed) |
| `finetune_lora.py` | LoRA/QLoRA SFT training; `--check`/`--dry-run` | torch, transformers, peft |
| `finetune_dpo.py` | Preference tuning (DPO); `--check`/`--dry-run` | torch, transformers, trl, peft |
| `evaluate_finetune.py` | Before/after eval of two model tags | Ollama |
| `quantize_edge.py` | Build Modelfile + quantization plan, verify tooling | Ollama / llama.cpp |

---

## 12. Checklist

- [ ] Confirmed prompt/RAG cannot solve it before training.
- [ ] Dataset validated, deduped, decontaminated, balanced, PII-scrubbed.
- [ ] Correct chat template + loss masking.
- [ ] Locked held-out test set and fixed decoding params.
- [ ] Baseline (before) metrics recorded.
- [ ] Adapter trained, merged, quantized, and re-evaluated.
- [ ] Latency/VRAM measured on target hardware.
- [ ] Model card + dataset card updated; rollback path defined.
