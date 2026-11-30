"""A tiny MCP server exposing the same local support tools over stdio.

Run directly (it will wait for an MCP client):

    python llm_agents/mcp_server.py

It is consumed by ``mcp_demo.py`` through Agno's ``MCPTools``.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from local_tools import lookup_policy, search_tickets

server = MCPServer(
    name="support-tools",
    instructions="Local support tools: policy lookup and ticket search.",
)
server.add_tool(lookup_policy)
server.add_tool(search_tickets)


if __name__ == "__main__":
    server.run(transport="stdio")
