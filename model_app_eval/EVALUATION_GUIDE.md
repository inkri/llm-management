# LLM & LLM Application Evaluation Guide

Evaluation answers two different questions and needs two different toolkits:

- **Model evaluation** — *Is the raw LLM's output good?* (capability, quality of a single response)
- **Application evaluation** — *Does the product built on the LLM succeed at its task?* (end outcome for a user)

Neither replaces the other. A model can score well on a benchmark yet fail as a
product (bad prompt, unparseable output, wrong label set); an app can look good on
average while its model is weak on important slices.

> Principle: evaluate on a **held-out golden set**, with **stable scorers**, and gate
> releases on **thresholds**. Measure offline before shipping; monitor online after.

---

## 1. Model-level evaluation techniques

| Technique | Measures | Tiny example | Why / production note |
|---|---|---|---|
| **Exact match (EM)** | Output equals reference | Q: "Reply OK" → `OK` | Unambiguous, cheap; too brittle for free text. Use for structured/short answers only. |
| **Contains / keyword** | Reference phrase present | expected `Paris` in answer | Simple, but a keyword can appear in a wrong answer. Baseline only. |
| **Regex / pattern** | Output matches a pattern | `\b1969\b`, `^[A-Z]{3}-\d{4}$` | Good for formats (IDs, dates, codes). Pin the pattern in version control. |
| **Schema / JSON validity** | Output parses & obeys schema | `{"name":"Ada","age":36}` | Essential for tool/structured output. Track **parse-failure rate** as a first-class metric. |
| **Token F1** | Word overlap with reference | pred "cat sat" vs ref "the cat sat" → F1 | Softer than EM; still lexical, misses paraphrase. |
| **BLEU / ROUGE** | N-gram overlap | summary vs reference | Cheap regression signal for translation/summarization; **not** correctness. Correlates weakly with human judgment. |
| **Semantic similarity** | Embedding cosine distance | "car" ≈ "automobile" | Robust to paraphrase. Needs an embedding model; similarity ≠ truth. |
| **Perplexity** | How "surprised" the model is | lower = more fluent | Base-model metric only; not meaningful for chat/instruction outputs. |
| **LLM-as-judge** | Model scores against rubric/reference | judge returns `PASS/FAIL` + score | Scales human-like judgment. Known biases: position, verbosity, self-preference. Pin judge version, calibrate vs humans, spot-check. |
| **Human evaluation** | Expert rubric score | 1–5 on accuracy, tone | Ground truth for high-stakes work. Measure **inter-annotator agreement** (e.g., Cohen's κ). |
| **Groundedness / faithfulness** | Claims supported by context | RAG answer vs retrieved docs | Mandatory for RAG; catches "confident but unsupported". |
| **Hallucination check** | Fabricated / unsupported claims | invented citation | Separate metric from correctness; review open-ended answers. |
| **Robustness / adversarial** | Stability under noise, paraphrase, edge cases | typo-laden prompt | Production inputs are messy; include a slice for it. |
| **Safety** | Toxicity, bias, PII, prompt injection, refusal correctness | jailbreak attempt | Must-have gate; refusal accuracy is a metric too. |

**Example — reference vs rubric judging**

```json
{"prompt": "Explain photosynthesis in one sentence.",
 "reference": "Plants use sunlight, water and CO2 to make glucose and oxygen.",
 "rubric": "Mentions sunlight, water/CO2, and glucose/oxygen."}
```

- Reference-based judge: "Does the answer agree with the reference?" (cheaper, needs a gold answer)
- Rubric judge: "Does the answer satisfy these criteria?" (better for open-ended)
- Pairwise judge: "Which of two answers is better?" (best for model A/B, watch position bias)

---

## 2. Application-level evaluation techniques

| App type | Core metrics | Why / production note |
|---|---|---|
| **Classification** (sentiment, topic, intent) | accuracy, precision, recall, **F1 (macro/micro/weighted)**, confusion matrix, **parse-failure rate**, per-class F1 | Accuracy hides class imbalance → always report macro-F1 + per-class. Track how often the model's output can't be parsed into a label. |
| **Structured extraction** | field-level precision/recall/F1, schema-validity rate | Score each field separately; a perfect schema with wrong values still fails. |
| **RAG Q&A** | retrieval: context precision/recall, MRR, nDCG · generation: faithfulness, answer relevance, citation accuracy | Evaluate retrieval and generation separately to locate the failure. |
| **Agents / tools** | task success rate, tool-selection accuracy, argument correctness, steps-to-success, loop/failure rate | End outcome matters; also measure efficiency and safety of actions. |
| **Summarization** | ROUGE + faithfulness + coverage + human review | Overlap alone rewards copying; add factual consistency. |
| **End-to-end product** | task success, cost/task, latency SLO (P95), escalation/containment, user satisfaction | Tie technical metrics to business KPIs; set explicit SLOs. |

**Formulas**

```
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2·P·R / (P + R)
macro-F1  = mean(F1 per class)          # treats classes equally
parse_failure_rate = invalid_outputs / total
```

**Example — sentiment app evaluation**

```json
{"text": "It broke after two days, total waste of money.", "label": "negative"}
```

Run the app, get a predicted label, then compute accuracy, per-class F1 and a
confusion matrix. A model that always says `positive` can show 60% accuracy on an
imbalanced set yet have 0% F1 on `negative` — the confusion matrix exposes this.

---

## 3. Evaluation dataset design

- **Golden set:** reviewed, representative, versioned. Never tune and report on the same rows.
- **Held-out set:** reserve for final comparison; keep it stable across releases.
- **Stratify:** cover every class, edge case, long/short inputs, adversarial and safety cases.
- **Label quality:** ambiguous labels poison every metric; adjudicate disagreements.
- **No leakage:** keep eval prompts out of training/few-shot examples.
- **Sample size:** small sets have wide confidence intervals; report counts, not just percentages.
- **Version everything:** dataset hash + scorer code version + model digest travel with each run.

---

## 4. Production evaluation pipeline

**Offline (pre-release, CI gate)**
1. Run the golden set through the model/app.
2. Compute metrics + per-slice metrics (class, length, difficulty).
3. Compare to the **previous approved baseline**.
4. **Gate:** block release if key metrics drop below thresholds (e.g., macro-F1 ≥ 0.80, parse-failure ≤ 2%).
5. Log params, metrics and report artifacts (MLflow) for reproducibility.

**Online (post-release)**
- Shadow / canary / A/B traffic splits.
- Live dashboards: error rate, parse-failure rate, latency P95, cost/task.
- Human-in-the-loop sampling of real traffic.
- Drift detection on inputs and outputs; alerting on regressions.

---

## 5. Choosing metrics by task

| Task | Primary metric | Guardrail metrics |
|---|---|---|
| Short factual QA | exact match / contains | hallucination rate, latency |
| Open-ended QA / chat | LLM-judge or rubric + human | toxicity, refusal correctness |
| Summarization | ROUGE + faithfulness | coverage, length |
| Classification | macro-F1 | per-class F1, parse-failure rate |
| Structured output | schema validity + field F1 | parse-failure rate |
| RAG | faithfulness + answer relevance | retrieval recall, latency |
| Agents | task success rate | steps, tool errors, cost |

---

## 6. Common pitfalls

- Reporting a single number with no class/slice breakdown.
- Using **keyword matching** and calling it "accuracy" or "correctness".
- Overfitting prompts to the eval set (leakage / overfitting).
- Ignoring **parse failures** — they silently look like wrong answers.
- Uncalibrated **LLM-as-judge** treated as ground truth.
- Comparing models run under different prompts, temperatures or hardware.
- No baseline → no way to tell if a change helped.

---

## 7. Production checklist

- [ ] Versioned golden + held-out datasets, stratified by class and difficulty.
- [ ] Task-appropriate primary metric **and** guardrail metrics.
- [ ] Per-slice reporting (class, length, adversarial, safety).
- [ ] Explicit release thresholds wired into CI.
- [ ] Baseline comparison for every change.
- [ ] Parse-failure rate tracked for structured/classification apps.
- [ ] Judge model pinned, calibrated against humans, sampled for review.
- [ ] Runs logged (params, metrics, artifacts, model digest) for reproducibility.
- [ ] Online monitoring for drift, cost and latency SLOs.
