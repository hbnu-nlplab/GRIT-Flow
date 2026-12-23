"""CodeGraph (Cai et al., arXiv 2408.13863; github.com/HKUST-KnowComp/CodeGraph) adapted to InstructOSM.

CodeGraph prompts the LLM with exemplars to write a Python program that
computes the answer, and executes it with an interpreter. The original encodes
small synthetic graphs as text inside the prompt, so the program can rebuild the
edge list. City-scale InstructOSM graphs do not fit in the context window, so
the program receives the graph through the same operators as the workflow
methods (route_plan, poi2node, node2poi) and a graph_id instead of an edge list.

Adaptation choices (documented in README.md):
- One-shot prompting with a single hand-written exemplar taken from the
  validation split (a shortest-path query), following CodeGraph's default
  one-shot setting. The exemplar shows the operator calls and the answer format
  only; it contains no task-specific strategy for POI tasks.
- The generated program is checked statically and executed with a restricted
  set of builtins, a 40 s per-query timeout as in the original experiments.
"""
from __future__ import annotations

import ast
import asyncio
import json
import math
import re
from types import SimpleNamespace
from typing import Any

from common import OUTPUT_SCHEMA, TOOL_DOCS, strip_code_fence

INSTRUCTION = """Write a piece of Python code that answers the request about a city road network.
Define `async def solve(tools, graph_id):` and return the answer from it.
The road graph is not given as text. Access it only through these async tools, called as `await tools.<name>(graph_id, ...)`:
{tools}
{schema}
You may use the modules json, math, and re, which are already available. Do not import anything.
Enclose the code with # CODE START and # CODE END.
"""

EXEMPLAR_Q = "Identify the closest driving route by distance from St. Peter's Church Vere Street to Away."
EXEMPLAR_CODE = '''# CODE START
async def solve(tools, graph_id):
    start = await tools.poi2node(graph_id, "St. Peter's Church Vere Street", limit=1)
    end = await tools.poi2node(graph_id, "Away", limit=1)
    start_node = start["nearest_nodes"][0]["node_id"]
    end_node = end["nearest_nodes"][0]["node_id"]
    route = await tools.route_plan(graph_id, start_node, end_node, optimize_by="length")
    ans = {"node_sequence": [node["id"] for node in route["node_sequence"]]}
    return ans
# CODE END'''

SAFE_BUILTINS = {
    name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
    for name in (
        "abs all any bool dict enumerate filter float int isinstance len list map max min "
        "next range reversed round set sorted str sum tuple zip Exception ValueError KeyError "
        "IndexError TypeError"
    ).split()
}
SAFE_BUILTINS["print"] = lambda *a, **k: None
BANNED_ATTRS = {"format", "format_map", "mro"}
SAFE_MODULES = {
    "json": SimpleNamespace(loads=json.loads, dumps=json.dumps),
    "math": SimpleNamespace(**{k: getattr(math, k) for k in (
        "sqrt", "inf", "isfinite", "isinf", "isnan", "floor", "ceil", "fabs", "pi",
        "radians", "degrees", "sin", "cos", "atan2", "hypot", "log", "exp")}),
    "re": SimpleNamespace(search=re.search, match=re.match, fullmatch=re.fullmatch,
                          findall=re.findall, sub=re.sub, split=re.split, escape=re.escape,
                          IGNORECASE=re.IGNORECASE, I=re.I),
}
BANNED_NAMES = {"eval", "exec", "compile", "open", "globals", "locals", "vars", "getattr",
                "setattr", "delattr", "input", "breakpoint", "help", "memoryview", "type", "object"}


class CodeRejected(Exception):
    pass


def check_code(code: str) -> ast.Module:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise CodeRejected("import or scope statement")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in BANNED_ATTRS):
            raise CodeRejected(f"attribute {node.attr}")
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            raise CodeRejected(f"banned name {node.id}")
    if not any(isinstance(n, ast.AsyncFunctionDef) and n.name == "solve" for n in tree.body):
        raise CodeRejected("no async solve()")
    return tree


class BudgetedTools:
    """Proxy that exposes only the three operators and caps the number of calls."""

    # No effective tool-call cap; the 40 s per-query timeout bounds the work.
    def __init__(self, tools, max_calls: int = 1_000_000):
        self._t, self._left = tools, max_calls

    def _spend(self):
        self._left -= 1
        if self._left < 0:
            raise RuntimeError("tool-call budget exceeded")

    async def route_plan(self, graph_id, start_node, end_node, optimize_by="travel_time", avoid_highway=None):
        self._spend()
        return await self._t.route_plan(graph_id, start_node, end_node, optimize_by=optimize_by, avoid_highway=avoid_highway)

    async def poi2node(self, graph_id, name, limit=5):
        self._spend()
        return await self._t.poi2node(graph_id, name, limit=limit)

    async def node2poi(self, graph_id, node_id, limit=5):
        self._spend()
        return await self._t.node2poi(graph_id, node_id, limit=limit)


def build_prompt(instruction: str, graph_id: str) -> str:
    head = INSTRUCTION.format(tools=TOOL_DOCS, schema=OUTPUT_SCHEMA)
    return (f"{head}\nQ: {EXEMPLAR_Q}\n{EXEMPLAR_CODE}\n\n"
            f"Q: {instruction}\n(graph_id is \"{graph_id}\")\n")


def extract_code(text: str) -> str:
    m = re.search(r"#\s*CODE START(.*?)#\s*CODE END", text, re.S)
    return m.group(1) if m else strip_code_fence(text)


async def run_codegraph(sample: dict[str, Any], llm, tools, timeout: float = 40.0) -> dict[str, Any]:
    text = await llm.complete(build_prompt(sample["instruction"], sample["graph_id"]))
    code = extract_code(text)
    try:
        tree = check_code(code)
    except (SyntaxError, CodeRejected) as exc:
        return {"error": f"code rejected ({type(exc).__name__}: {exc})"}
    env: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, **SAFE_MODULES}
    exec(compile(tree, "<codegraph>", "exec"), env)  # noqa: S102 - restricted globals, AST-checked
    try:
        ans = await asyncio.wait_for(env["solve"](BudgetedTools(tools), sample["graph_id"]), timeout)
    except Exception as exc:
        return {"error": f"program failed ({type(exc).__name__}: {str(exc)[:80]})"}
    if isinstance(ans, str):
        try:
            ans = json.loads(ans)
        except ValueError:
            return {"error": "non-JSON answer"}
    return ans if isinstance(ans, dict) else {"error": "non-dict answer"}
