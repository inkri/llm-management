"""Agent using tools exposed over MCP (Model Context Protocol).

A small MCP server (``mcp_server.py``) exposes ``lookup_policy`` and ``search_tickets``
over stdio. Agno's ``MCPTools`` discovers them and the agent calls them like any other
tool. MCP is how agents share tools across processes, languages and vendors.

Example
-------
    python llm_agents/mcp_demo.py
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List

from agent_common import (
    AGENTS_ROOT,
    REPORTS_DIR,
    build_model,
    configure_logging,
    ensure_dir,
    load_settings,
    print_summary,
    summarise_run,
    utc_now_iso,
    write_json,
)
from local_tools import calculator

MCP_SERVER = AGENTS_ROOT / "mcp_server.py"


async def _run(args: argparse.Namespace) -> Dict[str, Any]:
    from agno.agent import Agent
    from agno.tools.mcp import MCPTools
    from mcp.client.stdio import StdioServerParameters

    params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER)])
    mcp_tools = MCPTools(server_params=params, timeout_seconds=60)

    async with mcp_tools:
        discovered: List[str] = list(mcp_tools.get_functions().keys())
        print(f"MCP tools discovered: {discovered}")

        agent = Agent(
            name="MCP Support Agent",
            telemetry=False,
            model=build_model(args.model),
            tools=[mcp_tools, calculator],
            instructions=[
                "You must use the MCP tools to answer questions about policy or tickets.",
                "Never answer from memory. Use calculator for arithmetic.",
            ],
        )
        output = await agent.arun(args.question)
        summary = summarise_run(output)
        summary["mcp_tools"] = discovered
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent + MCP tools over stdio.")
    parser.add_argument("--model", default=None, help="Ollama model id (default: LLM_MODEL)")
    parser.add_argument(
        "--question",
        default="Use search_tickets to list every escalated support ticket id.",
    )
    parser.add_argument("--output", default=str(REPORTS_DIR / "mcp_run.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(args.log_level or settings.log_level)

    try:
        summary = asyncio.run(_run(args))
    except Exception as error:  # noqa: BLE001
        summary = {"content": None, "tool_calls": [], "tokens": {}, "duration_sec": None, "error": str(error)}
        print(f"MCP demo failed: {error}")

    print_summary("MCP agent", summary)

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
