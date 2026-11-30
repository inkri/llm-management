# LLM & LLM-Application Governance Guide

Governance is the set of controls that make an LLM system **accountable, safe,
compliant and auditable** across its lifecycle. It is not a one-time review — it
is policy-as-code plus continuous checks, gated in CI and monitored in production.

> Principle: if it is not recorded, versioned and checkable, it is not governed.

Two scopes:
- **Model governance** — the model itself (identity, provenance, risk, approval).
- **Application governance** — the product around it (data, guardrails, oversight, audit).

---

## 1. Governance pillars

| Pillar | What it means | Typical controls |
|---|---|---|
| **Accountability** | A named owner and decision-maker | owner field, RACI, approval records |
| **Transparency** | Users know they are interacting with AI | AI disclosure, model card, limitations |
| **Data protection** | PII/data handled lawfully | classification, minimisation, PII redaction, retention |
| **Security** | Resist misuse and abuse | auth/RBAC, rate limits, input/output guardrails, secrets mgmt |
| **Safety** | Avoid harmful/toxic/biased output | safety probes, refusal correctness, red-teaming |
| **Human oversight** | Humans can review/override | human-in-the-loop, escalation, review thresholds |
| **Auditability** | Every decision is traceable | tamper-evident audit logs, decision records |
| **Compliance** | Meets laws/standards | EU AI Act, NIST AI RMF, ISO/IEC 42001, GDPR |
| **Lifecycle control** | Changes are gated | versioning, approval, rollback, change management |

---

## 2. Risk & frameworks

- **Risk tiers** drive required controls: `minimal → limited → high → unacceptable`.
  High-risk systems need stronger documentation, human oversight and monitoring.
- **EU AI Act** — risk-based obligations, transparency and high-risk conformity.
- **NIST AI RMF** — Govern, Map, Measure, Manage functions.
- **ISO/IEC 42001** — AI management system (policies, roles, continual improvement).
- **GDPR / privacy law** — lawful basis, minimisation, retention, erasure, data-subject rights.
- **SOC 2 / ISO 27001** — security and audit controls around the platform.

Use these as checklists; the automated checks here implement the concrete,
machine-verifiable subset.

---

## 3. Model governance

- **Inventory / registry:** every model tracked with name, version, **digest**, owner, status.
- **Model card:** intended use, out-of-scope use, limitations, eval results, known bias, risk tier, approval.
- **Provenance:** source, license, training-data lineage, evaluation dataset version.
- **Approval workflow:** candidate → evaluate → review → **approved** → deploy → rollback.
- **Change management:** any change (model, prompt, config) re-runs evaluation gates.
- **Third-party/vendor risk:** assess providers; pin versions by digest, not tag.

`check_model_card.py` validates a model card against required fields and the policy config.

---

## 4. Data governance (application)

- **Classify** data (public/internal/confidential/restricted) and restrict what the model may see.
- **Minimise**: send only what the task needs; avoid raw PII in prompts.
- **Detect & redact PII/secrets** in inputs, outputs and logs (emails, phones, SSNs, cards, keys).
- **Retention**: define `log_retention_days`; purge on schedule; support erasure requests.
- **Consent & disclosure** where required; no hidden data collection.

`scan_pii.py` scans files/logs for PII and secrets (with masking) and can redact.

---

## 5. Security & safety (application)

- **Input guardrails:** detect prompt injection, jailbreaks, role-override, data-exfiltration attempts.
- **Output guardrails:** block secrets/PII leakage, harmful content, disallowed actions.
- **Access control:** authentication, RBAC, per-tenant isolation, rate limiting, quotas.
- **Secrets management:** never place keys in prompts or logs; rotate and scope.
- **Refusal correctness:** the model should refuse harmful requests *and* still answer benign ones.
- **Red-teaming:** adversarial probe suites run on every release.

`check_safety.py` self-tests the input guard against probes and can run a live behavioral check.

---

## 6. Auditability & incident response

- **Audit log** per decision: timestamp, actor, action, model, decision, outcome, prompt/response **hashes** (not raw PII).
- **Tamper-evidence:** hash-chained records so deletions/edits are detectable.
- **Traceability:** link run → model digest → dataset version → approval.
- **Monitoring:** drift, error rate, policy violations, latency/cost.
- **Incident response:** detect → contain → notify → remediate → post-mortem → redress.

`check_audit_log.py` validates required fields and verifies the hash chain.

---

## 7. Governance-as-code (CI gate)

Run automated checks on every change; fail the pipeline on violations:

```powershell
python model_app_gov/run_governance_checks.py
```

It aggregates: policy config validity, model-card validity, PII scan, audit-log
integrity and safety-guard coverage into one pass/fail report.

| Script | Pillar | Checks |
|---|---|---|
| `check_model_card.py` | Model governance | required fields, risk tier, approval, policy match |
| `scan_pii.py` | Data protection | PII/secret detection, masking, redaction |
| `check_safety.py` | Security/safety | injection guard coverage, live refusals/leakage |
| `check_audit_log.py` | Auditability | required fields, tamper-evident hash chain |
| `run_governance_checks.py` | Orchestration | runs all of the above as a CI gate |

---

## 8. Governance checklist

- [ ] Model inventory with digest, owner, version, approval status.
- [ ] Model card complete and reviewed.
- [ ] Risk tier assigned; controls match the tier.
- [ ] Policy-as-code config validated in CI.
- [ ] PII/secrets detected and redacted in prompts, outputs and logs.
- [ ] Input/output guardrails tested with an adversarial suite.
- [ ] Human oversight and escalation defined for high-risk actions.
- [ ] Tamper-evident audit logs with hashed payloads and retention policy.
- [ ] Evaluation gates + rollback path for every change.
- [ ] Incident-response runbook and named contacts.
- [ ] AI disclosure to users; limitations documented.
- [ ] Frameworks mapped (EU AI Act, NIST AI RMF, ISO/IEC 42001, GDPR).
