# Agentic AI — Concepts, Evolution & Evaluation

How we got from a single prompt to systems that plan, call tools, remember, and
collaborate. Use this to pick the simplest design that meets a business need, then
evaluate it honestly.

---

## 1. What "agentic AI" means and why we need it

A plain LLM maps text → text. An **agent** wraps a model in a loop:

```
goal → plan → act (tool) → observe result → update → repeat → answer
```

**Agentic AI** = one or more agents that pursue goals with autonomy, using tools,
memory and planning, and that can **coordinate** to finish work a single call cannot:
multi-step research, ticket triage, data pipelines, coding, ops automation.

**Why the shift:** LLMs alone cannot take actions, cannot access fresh/private data,
cannot guarantee multi-step correctness, and cannot remember beyond a context window.
Agents add tools (actions), retrieval/memory (knowledge), planning (decomposition) and
verification (self-checking).

> Use agents when the task is **multi-step, tool-using, and goal-driven**. For a single
> factual answer, a prompt or RAG is cheaper and more reliable.

---

## 2. Evolution timeline

| Era | Technique | What changed | Limitation that pushed the next step |
|---|---|---|---|
| 2017–19 | Transformer, BERT/GPT-2 | Strong language models | No task following / control |
| 2020 | GPT-3 **in-context / few-shot** | Steer with examples | No actions, no tools |
| 2020+ | **RAG** | Inject retrieved private/fresh knowledge | Knowledge ≠ action |
| 2022 | **Chain-of-Thought (CoT)** | Explicit reasoning improves accuracy | Reasoning is internal, no world interaction |
| 2022 | **ReAct** (Reason + Act) | Interleave thoughts, tool calls, observations | Needs reliable tool calling |
| 2022 | **Toolformer / InstructGPT + RLHF** | Models learn to call APIs; align to instructions | Tool schemas not standard |
| 2023 | **Function / tool calling** (native APIs) | Structured JSON tool calls | Single-turn, brittle multi-step |
| 2023 | **Autonomous agents** (AutoGPT, BabyAGI) | Plan-and-execute loops | Loops, cost, safety failures |
| 2023 | **Multi-agent** (AutoGen, CrewAI, LangGraph) | Roles + collaboration | Coordination overhead |
| 2024 | **MCP** (Model Context Protocol) | Standard client/server for tools & data | Adoption, security |
| 2024 | **Computer use / UI agents** | Agents click and type | Reliability, permissions |
| 2025 | **A2A / agent protocols**, AgentOS | Agent-to-agent interoperability | Governance, identity |
| 2025–26 | **Agentic AI + Skills + memory + sandboxes** | Long-running, reusable know-how, safe execution | Evaluation, observability, cost |
| Ongoing | **Guardrails, HITL, evals, tracing** | Make autonomy safe and measurable | — |

**Often missed but essential:** memory (short/long term), planning & reflection,
structured outputs, observability/tracing, human-in-the-loop approvals, sandboxing,
cost budgets, and agent evaluation (not just answer quality).

---

## 3. Anatomy of an agent

| Part | What it is | In this repo |
|---|---|---|
| **Model** | The reasoning engine | Local Ollama `qwen2.5:1.5b` |
| **Prompts** | System message, role, instructions, output format | `instructions=[...]` per agent |
| **Tools** | Callable functions with names, docstrings, typed args | `local_tools.py` |
| **MCP** | Tools/resources served by another process | `mcp_server.py` + `mcp_demo.py` |
| **Skills** | Packaged procedures loaded on demand | `skills/refund-handling/SKILL.md` |
| **Memory** | Conversation + long-term recall | session state, vector store (extend) |
| **Planning** | Decompose goal, pick steps | planner agent |
| **Guardrails** | Limits, validation, approvals | allow-lists, HITL (extend) |

---

## 4. Multi-agent patterns

| Pattern | How it works | Use when | Risk |
|---|---|---|---|
| **Pipeline / workflow** | Fixed order: planner → specialists → writer | Deterministic, auditable tasks | Less flexible |
| **Supervisor / coordinator** | Leader delegates and merges results | Mixed-skill tasks | Leader quality decides all |
| **Router** | Pick one specialist per request | Clear intent categories | Misrouting |
| **Hierarchical** | Teams of teams | Large domains | Cost, latency |
| **Debate / reflection** | Agents critique or verify each other | High-stakes accuracy | Token cost |
| **Swarm / handoff** | Agents pass control dynamically | Open-ended workflows | Hard to debug |

**Key lesson from this repo:** the *coordinator's model capability matters*. A 1.5B model
often answers itself instead of delegating; a deterministic pipeline is more reliable on
small models, while a stronger model (e.g. 8B+) makes native `Team` coordination viable.

---

## 5. When to use what (decision guide)

| Need | Start with | Escalate to |
|---|---|---|
| One factual answer | Prompt | Few-shot / RAG |
| Private/fresh knowledge | RAG | Agent + retrieval tool |
| One external action | Single tool call | Agent loop |
| Multi-step task | Pipeline of agents | Supervisor team |
| Many intents/roles | Router | Hierarchical team |
| Long-running work | Agent + memory + checkpoints | Queue + HITL approvals |
| Reusable procedures | Prompt | **Skills** |
| Cross-process tools | Local functions | **MCP** |

---

## 6. MCP (Model Context Protocol)

A standard way to expose tools, resources and prompts to any agent.

- **Client** = the agent runtime (Agno `MCPTools`).
- **Server** = your tool process (`mcp_server.py`), over **stdio** or **HTTP**.
- **Primitives:** tools (functions), resources (data), prompts (templates).
- **Why:** write a tool once, reuse across agents/languages/vendors; decouple tools from
  the model runtime.
- **Security:** treat servers as untrusted code, allow-list tools, sandbox, authenticate
  remote servers, audit calls.

In this repo: `mcp_server.py` exposes `lookup_policy` and `search_tickets`; `mcp_demo.py`
discovers and calls them via `MCPTools(server_params=StdioServerParameters(...))`.

---

## 7. Skills

A **skill** is a folder with `SKILL.md` (YAML frontmatter + instructions) that teaches a
procedure. The agent loads it on demand via `get_skill_instructions`, keeping the base
prompt small (**progressive disclosure**).

- Good for: refund handling, onboarding, compliance steps, internal playbooks.
- Version them like code; scope them to the right agent; combine with tools.
- In this repo: `skills/refund-handling/SKILL.md`, loaded by `skills_demo.py`.

---

## 8. Prompts, tools and outputs

- **Prompts:** role + constraints + output format + refusal rules. Be explicit about
  when to use tools and what "done" looks like.
- **Tool descriptions are prompts:** the docstring and type hints decide whether the model
  calls the tool correctly. Keep tools small, named clearly, with typed args.
- **Structured outputs:** use schemas/JSON for downstream steps; validate before acting.
- **Context budget:** summarize history, retrieve only relevant memory, cap tool output.

---

## 9. Evaluation (the part most projects skip)

Evaluate at the level you built. A good answer that used the wrong tool is still a failure.

| Level | What to measure |
|---|---|
| **Prompting** | Answer quality: exact/contains/token-F1, LLM-judge, human review |
| **Tool calling** | Tool selection accuracy, argument accuracy, result usage, error recovery |
| **Single agent** | Task success, steps used, latency, tokens/cost, loops |
| **Multi-agent** | Handoff correctness, coordination efficiency, conflict resolution, global success |
| **Agentic AI** | Long-horizon reliability, safety/oversight, cost per task, regression rate |

**Practical harness (`evaluate_agents.py`):** runs tasks against a no-tools baseline and
a tool-using agent, scoring keyword success, expected-tool usage, tool count, latency and
tokens. Extend with LLM-as-judge and trajectory checks for production.

**Also track:** failure taxonomy (wrong tool, bad args, hallucinated result, loop),
safety (prompt injection, data leakage), and reproducibility (model identity, prompts,
tool versions).

---

## 10. Failure modes & guardrails

| Failure | Symptom | Guardrail |
|---|---|---|
| Wrong tool | Plausible answer, no call | Tool descriptions, force tool, evals |
| Bad arguments | Tool errors | Typed schemas, validation, retries |
| Loops / runaway | Many steps, high cost | Max iterations, budgets, timeouts |
| Hallucinated results | Claims not in tool output | Cite tool output, verifier agent |
| Prompt injection | Agent obeys untrusted text | Separate instructions/data, allow-lists |
| Unsafe actions | Sends/deletes money | HITL approval, sandbox, least privilege |
| Context overflow | Truncated reasoning | Summarize, compress, retrieve |

---

## 11. Frameworks (pick one, know the concepts)

| Framework | Strength | Note |
|---|---|---|
| **Agno** (this repo) | Fast agents/teams, MCP, skills, AgentOS | Local-model friendly |
| **LangGraph** | Explicit graph/state, control | Steeper learning curve |
| **CrewAI** | Role-based crews | Great for prototypes |
| **AutoGen** | Conversational multi-agent | Research-oriented |
| **OpenAI Agents SDK** | Handoffs, guardrails, tracing | Cloud-leaning |
| **Semantic Kernel** | Enterprise/.NET integration | Microsoft ecosystem |

---

## 12. Practical demos in this folder

Install (one time):

```powershell
pip install agno ollama "mcp>=2.1.0,<3.0.0" "fastmcp>=4.0.0,<5" openai
```

| Script | Demonstrates | Run |
|---|---|---|
| `single_agent.py` | Prompt + local tools | `python llm_agents/single_agent.py` |
| `pipeline_demo.py` | Planner → specialists → writer | `python llm_agents/pipeline_demo.py` |
| `team_demo.py` | Agno `Team` coordinator (needs a capable model) | `python llm_agents/team_demo.py` |
| `mcp_demo.py` | Tools over MCP (stdio server) | `python llm_agents/mcp_demo.py` |
| `skills_demo.py` | On-demand `SKILL.md` procedures | `python llm_agents/skills_demo.py` |
| `evaluate_agents.py` | No-tools vs tool-using, with metrics | `python llm_agents/evaluate_agents.py --limit 3` |

**Model note:** `qwen2.5:1.5b` is fast and good enough for single agents and pipelines,
but weak at coordinating a `Team`. For native team coordination use a stronger model,
e.g. `--model llama3.1:8b` (slower on a 6GB GPU).

---

## 13. Checklist

- [ ] Confirmed the task is truly multi-step/tool-using (else use prompt/RAG).
- [ ] Clear goal, instructions, output schema, and refusal rules.
- [ ] Tools small, typed, well-described; MCP for cross-process reuse.
- [ ] Skills for reusable procedures; memory/context budget defined.
- [ ] Guardrails: max steps, timeouts, allow-lists, HITL for risky actions.
- [ ] Observability: trace steps, tools, tokens, latency, cost.
- [ ] Evaluation: task success + tool accuracy + trajectory + safety.
- [ ] Rollback: prompt/tool/model versions pinned and reversible.
