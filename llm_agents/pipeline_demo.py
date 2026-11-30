"""Deterministic multi-agent pipeline: planner -> specialists -> writer.

Agno ``Team`` lets the model decide delegation, which small local models often skip.
This pipeline instead wires agents explicitly in Python so the collaboration is
reliable and easy to study: each stage is a separate agent with its own prompt and
tools, and outputs are passed forward by code.

Example
-------
    python llm_agents/pipeline_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from agent_common import (
    REPORTS_DIR,
    build_model,
    configure_logging,
    ensure_dir,
    load_settings,
    print_summary,
    run_and_summarise,
    utc_now_iso,
    write_json,
)
from local_tools import lookup_policy, search_tickets


def main() -> int:
    parser = argparse.ArgumentParser(description="Planner -> specialists -> writer pipeline.")
    parser.add_argument("--model", default=None, help="Ollama model id (default: LLM_MODEL)")
    parser.add_argument("--task", default="A customer says their refund is late and wants to know the policy and ticket status.")
    parser.add_argument("--output", default=str(REPORTS_DIR / "pipeline_run.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    from agno.agent import Agent

    model = build_model(args.model)
    planner = Agent(
        name="Planner",
        telemetry=False,
        role="Break the request into research subtasks.",
        model=model,
        instructions=["List the subtasks needed to answer. Maximum three short lines. No tool use."],
    )
    policy_agent = Agent(
        name="Policy Researcher",
        telemetry=False,
        role="Answer policy questions from the local policy store.",
        model=model,
        tools=[lookup_policy],
        instructions=[
            "Immediately call lookup_policy with topic='refund'. Do not ask the user anything.",
            "Return only the policy facts.",
        ],
    )
    ticket_agent = Agent(
        name="Ticket Researcher",
        telemetry=False,
        role="Find relevant support tickets.",
        model=model,
        tools=[search_tickets],
        instructions=[
            "Immediately call search_tickets with a plain string query such as query='refund'.",
            "The query argument must be a string, never an object.",
            "Return ticket ids, subjects and statuses only.",
        ],
    )
    writer = Agent(
        name="Writer",
        telemetry=False,
        role="Combine research into a final customer answer.",
        model=model,
        instructions=["Write a concise, empathetic answer using only the provided research. Mention ticket ids."],
    )

    stages: Dict[str, Any] = {}

    plan = run_and_summarise(planner, f"Task: {args.task}")
    stages["plan"] = plan
    print_summary("1. Planner", plan)

    policy = run_and_summarise(policy_agent, "Call lookup_policy(topic='refund') now.")
    stages["policy"] = policy
    print_summary("2. Policy Researcher", policy)

    tickets = run_and_summarise(ticket_agent, "Call search_tickets(query='refund') now.")
    stages["tickets"] = tickets
    print_summary("3. Ticket Researcher", tickets)

    brief = (
        f"Customer task:\n{args.task}\n\n"
        f"Plan:\n{plan.get('content')}\n\n"
        f"Policy research:\n{policy.get('content')}\n\n"
        f"Ticket research:\n{tickets.get('content')}\n\n"
        "Write the final answer now."
    )
    final = run_and_summarise(writer, brief)
    stages["final"] = final
    print_summary("4. Writer (final answer)", final)

    report = {
        "created_at": utc_now_iso(),
        "model": args.model or settings.model,
        "task": args.task,
        "stages": stages,
    }
    ensure_dir(Path(args.output).parent)
    write_json(Path(args.output), report)
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
