"""GraphTool-Instruction (Wang et al., arXiv 2412.12152) adapted to InstructOSM.

GTI decomposes a query into graph extraction, tool name identification, and tool
parameter extraction, then executes one tool and returns its output. For graphs
that exceed the context window (EL-Graph), GTI passes a file path instead of the
graph text, and the tool loads the graph from that path. InstructOSM graphs are
all large, so the graph_id plays the role of the file path, and graph
extraction reduces to reading it from the query.

Adaptation choices (documented in README.md):
- Tool set: RoutePlan, POI2Node, Node2POI, with the same implementation as the
  workflow methods.
- Place names in the extracted parameters are grounded to graph nodes with
  POI2Node, because GTI tools take node identifiers.
- Exactly one task tool is executed per query, as in GTI. Its output is mapped
  to the answer schema without further reasoning.
"""
from __future__ import annotations

import json
from typing import Any

from common import TOOL_DOCS, first_node, parse_json, poi_to_answer

TASK_INSTRUCTION = """You are given a graph reasoning request about a city road network and a set of graph tools.
Choose the single tool that solves the request.

Tools:
{tools}
Request: {instruction}

Answer with the tool name only (RoutePlan, POI2Node, or Node2POI)."""

PARAM_INSTRUCTION = {
    "RoutePlan": """Extract the parameters of RoutePlan from the request.
Return JSON {{"start_name": place name of the start, "end_name": place name of the destination, "optimize_by": "travel_time" or "length", "avoid_highway": null or a list of OSM highway classes such as ["primary"]}}.

Request: {instruction}""",
    "POI2Node": """Extract the parameters of POI2Node from the request.
Return JSON {{"name": the place name to resolve, "limit": an integer}}.

Request: {instruction}""",
    "Node2POI": """Extract the parameters of Node2POI from the request.
Return JSON {{"source_name": the place name around which to search, "limit": an integer between 1 and 10000}}.

Request: {instruction}""",
}


def _tool_name(text: str) -> str | None:
    for name in ("RoutePlan", "POI2Node", "Node2POI"):
        if name.lower() in text.lower():
            return name
    return None


async def run_gti(sample: dict[str, Any], llm, tools) -> dict[str, Any]:
    graph_id = sample["graph_id"]  # graph extraction: the graph is referenced by id
    instruction = sample["instruction"]
    tool = _tool_name(await llm.complete(TASK_INSTRUCTION.format(tools=TOOL_DOCS, instruction=instruction)))
    if tool is None:
        return {"error": "no tool identified"}
    params = parse_json(await llm.complete(PARAM_INSTRUCTION[tool].format(instruction=instruction))) or {}

    if tool == "RoutePlan":
        s = first_node(await tools.poi2node(graph_id, str(params.get("start_name", "")), limit=1))
        e = first_node(await tools.poi2node(graph_id, str(params.get("end_name", "")), limit=1))
        if not s or not e:
            return {"error": "place not found"}
        avoid = params.get("avoid_highway") or None
        if isinstance(avoid, str):
            avoid = [avoid]
        opt = params.get("optimize_by") if params.get("optimize_by") in ("travel_time", "length") else "travel_time"
        route = await tools.route_plan(graph_id, s, e, optimize_by=opt, avoid_highway=avoid)
        if not route:
            return {"error": "no route"}
        return {"node_sequence": [n["id"] for n in route["node_sequence"]]}

    if tool == "POI2Node":
        r = await tools.poi2node(graph_id, str(params.get("name", "")), limit=_limit(params.get("limit"), 5))
        poi = (r or {}).get("poi")
        return poi_to_answer(poi) if poi else {"error": "place not found"}

    src = first_node(await tools.poi2node(graph_id, str(params.get("source_name", "")), limit=1))
    if not src:
        return {"error": "place not found"}
    r = await tools.node2poi(graph_id, src, limit=_limit(params.get("limit"), 5))
    pois = [poi_to_answer(p) for p in (r or {}).get("nearest_pois", [])]
    if not pois:
        return {"error": "no POI"}
    # The single tool output is returned as is; the evaluator reads the key of the task.
    return {**pois[0], "reachable_pois": pois}


def _limit(value: Any, default: int) -> int:
    try:
        return max(1, min(10000, int(value)))
    except (TypeError, ValueError):
        return default
