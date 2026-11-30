"""Agent with Skills: packaged instructions loaded on demand.

A skill is a folder with a ``SKILL.md`` (YAML frontmatter + instructions). Agno exposes
``get_skill_instructions`` so the agent fetches the full procedure only when a task
matches, keeping the base prompt small. Skills are reusable, versionable know-how.

Example
-------
    python llm_agents/skills_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from agent_common import (
    REPORTS_DIR,
    SKILLS_DIR,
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
    parser = argparse.ArgumentParser(description="Agent with on-demand Skills.")
    parser.add_argument("--model", default=None, help="Ollama model id (default: LLM_MODEL)")
    parser.add_argument(
        "--question",
        default="A customer says their refund is late. Follow the refund-handling skill and answer.",
    )
    parser.add_argument("--output", default=str(REPORTS_DIR / "skills_run.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    from agno.agent import Agent
    from agno.skills import LocalSkills, Skills

    skills = Skills(loaders=[LocalSkills(str(SKILLS_DIR))])
    skill_names: List[str] = list(getattr(skills, "_skills", {}).keys())
    print(f"skills available: {skill_names}")

    agent = Agent(
        name="Skilled Support Agent",
        telemetry=False,
        model=build_model(args.model),
        skills=skills,
        tools=[lookup_policy, search_tickets],
        instructions=[
            "When a task matches a skill, load it with get_skill_instructions first.",
            "Then follow the skill's steps using your tools.",
        ],
    )

    summary = run_and_summarise(agent, args.question)
    print_summary("Skills agent", summary)

    report: Dict[str, Any] = {
        "created_at": utc_now_iso(),
        "model": args.model or settings.model,
        "skills": skill_names,
        "question": args.question,
        "result": summary,
    }
    ensure_dir(Path(args.output).parent)
    write_json(Path(args.output), report)
    print(f"report: {args.output}")
    return 0 if not summary.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
