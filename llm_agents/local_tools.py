"""Local Python tools exposed to the agents.

Each function has a docstring and type hints so Agno can build a tool schema
automatically. They read only local files, so the demos work fully offline.
"""

from __future__ import annotations

import ast
import json
import operator
from pathlib import Path
from typing import Any, Callable, Dict

DATA_DIR = Path(__file__).resolve().parent / "data"

_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression (+ - * / ** %) and return the result."""
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
    except Exception as error:  # noqa: BLE001 - return errors to the model
        return f"Error: {error}"
    return str(int(result)) if result.is_integer() else str(result)


def lookup_policy(topic: str) -> str:
    """Look up a company policy by topic keyword (refund, shipping, warranty, privacy, discount)."""
    policies = json.loads((DATA_DIR / "policies.json").read_text(encoding="utf-8"))
    key = topic.strip().lower()
    if key in policies:
        return policies[key]
    for name, text in policies.items():
        if name in key or key in text.lower():
            return text
    return "Policy not found. Available topics: " + ", ".join(policies)


def search_tickets(query: str) -> str:
    """Search sample support tickets for a keyword and return the matching tickets."""
    words = [w for w in query.lower().split() if len(w) > 2]
    matches = []
    for line in (DATA_DIR / "tickets.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ticket = json.loads(line)
        haystack = f"{ticket['subject']} {ticket['body']} {ticket['status']}".lower()
        if not words or any(word in haystack for word in words):
            matches.append(ticket)
    if not matches:
        return "No matching tickets."
    return json.dumps(matches, indent=2)
