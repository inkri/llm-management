"""Native Agno Team: a coordinator delegates to specialist members.

This uses Agno's built-in ``Team`` (members + coordinator). Note: coordination quality
depends heavily on the model. The 1.5B model often answers without delegating; try a
stronger local model with ``--model llama3.1:8b``. For a guaranteed collaborative flow,
see ``pipeline_demo.py``.

Example
-------
    python llm_agents/team_demo.py
    python llm_agents/team_demo.py --model llama3.1:8b
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from agent_common import (
    REPORTS_DIR,
    build_model,
    configure_logging,
    ensure_dir,
    load_settings,
    print_summary,
    run_and_summarise,
    summarise_run,
    utc_now_iso,
    write_json,
)
from local_tools import lookup_policy, search_tickets


def main() -> int:
    parser = argparse.ArgumentParser(description="Agno Team coordinator + specialists.")
    parser.add_argument("--model", default=None, help="Ollama model id (default: LLM_MODEL)")
    parser.add_argument("--mode", default="coordinate", choices=["coordinate", "route"])
    parser.add_argument(
        "--question",
        default="A customer says their refund is late. What is the refund window, and is there an open refund ticket?",
    )
    parser.add_argument("--output", default=str(REPORTS_DIR / "team_run.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    from agno.agent import Agent
    from agno.team import Team, TeamMode

    model = build_model(args.model)
    policy_agent = Agent(
        name="Policy Researcher",
        telemetry=False,
        role="Answer policy questions using the lookup_policy tool.",
        model=model,
        tools=[lookup_policy],
        instructions=["Call lookup_policy before answering."],
    )
    ticket_agent = Agent(
        name="Ticket Researcher",
        telemetry=False,
        role="Find support tickets using the search_tickets tool.",
        model=model,
        tools=[search_tickets],
        instructions=["Call search_tickets before answering."],
    )

    team = Team(
        name="Support Team",
        telemetry=False,
        members=[policy_agent, ticket_agent],
        model=model,
        mode=TeamMode.coordinate if args.mode == "coordinate" else TeamMode.route,
        instructions=[
            "You coordinate two members.",
            "Delegate policy questions to Policy Researcher and ticket questions to Ticket Researcher.",
            "Never answer from your own memory; use the members' findings.",
            "Combine their findings into a short final reply.",
        ],
        show_members_responses=True,
    )

    try:
        output = team.run(args.question)
        member_summaries: List[Dict[str, Any]] = [summarise_run(m) for m in (output.member_responses or [])]
        summary = {
            "content": getattr(output, "content", None),
            "member_responses": member_summaries,
            "tokens": {
                "input": getattr(getattr(output, "metrics", None), "input_tokens", 0),
                "output": getattr(getattr(output, "metrics", None), "output_tokens", 0),
            },
        }
        print_summary("Team final answer", {"content": summary["content"], "tool_calls": [], "tokens": summary["tokens"], "duration_sec": None})
        if member_summaries:
            for index, member in enumerate(member_summaries, start=1):
                print_summary(f"Member {index}", member)
        else:
            print("\n[note] The coordinator answered without delegating (common with small models).")
            print("       Try --model llama3.1:8b, or use pipeline_demo.py for a guaranteed flow.")
    except Exception as error:  # noqa: BLE001
        summary = {"content": None, "error": str(error)}
        print(f"Team run failed: {error}")

    report = {
        "created_at": utc_now_iso(),
        "model": args.model or settings.model,
        "mode": args.mode,
        "question": args.question,
        "result": summary,
    }
    ensure_dir(Path(args.output).parent)
    write_json(Path(args.output), report)
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
