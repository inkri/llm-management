"""Single agent with prompts and local tools.

The baseline of agentic AI: one model, one system prompt, and a few callable tools.
It shows how instructions steer behavior and how the model decides which tool to call.

Example
-------
    python llm_agents/single_agent.py --question "A refund is late; find open refund tickets."
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
from local_tools import calculator, lookup_policy, search_tickets


def main() -> int:
    parser = argparse.ArgumentParser(description="Single tool-using agent demo.")
    parser.add_argument("--model", default=None, help="Ollama model id (default: LLM_MODEL)")
    parser.add_argument("--question", default="A customer says their refund is late. Find open refund tickets and cite the refund window.")
    parser.add_argument("--output", default=str(REPORTS_DIR / "single_agent.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    from agno.agent import Agent

    agent = Agent(
        name="Support Agent",
        telemetry=False,
        model=build_model(args.model),
        tools=[calculator, lookup_policy, search_tickets],
        instructions=[
            "You are a support agent.",
            "Call tools instead of guessing: lookup_policy for policy, search_tickets for tickets, calculator for math.",
            "Answer in at most three sentences and mention ticket ids.",
        ],
    )

    summary = run_and_summarise(agent, args.question)
    print_summary("Single agent", summary)

    report = {
        "created_at": utc_now_iso(),
        "model": args.model or settings.model,
        "question": args.question,
        "result": summary,
    }
    ensure_dir(Path(args.output).parent)
    write_json(Path(args.output), report)
    print(f"report: {args.output}")
    return 0 if not summary.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
