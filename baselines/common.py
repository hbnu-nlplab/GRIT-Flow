"""Shared pieces for the tool-based GTI and CodeGraph baselines.

Both baselines use the same graphs, POI index, and deterministic operators as
AFlow and GRIT-Flow (scripts.operators.InstructOSMTools). No graph is
serialized into any prompt. The executor is gpt-4o-mini at temperature 0.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from benchmarks.metrics import extract_json_object

# Answer schema shown to both baselines. Workflow methods learn the schema from
# reference answers in their failure logs; the baselines have no such channel,
# so the keys the evaluator reads are stated explicitly.
OUTPUT_SCHEMA = """Return the answer as one JSON object. Use the keys that match the request.
- Routing (shortest path, a route through a waypoint, or a route that avoids a road class):
  {"node_sequence": ["<graph node id>", ...]}  the full path from the start node to the end node.
- Nearest place of a category:
  {"nearest_node": "<graph node id of the place>", "poi_display_name": "...", "poi_osm_type": "...", "poi_osm_id": ...}
- Places of a category reachable within a driving-time budget:
  {"reachable_pois": [{"poi_display_name": "...", "nearest_node": "...", "poi_osm_type": "...", "poi_osm_id": ...}, ...]}
"""

TOOL_DOCS = """RoutePlan: route_plan(graph_id, start_node, end_node, optimize_by="travel_time" or "length", avoid_highway=None or a list of OSM highway classes) -> {"node_sequence": [{"id": node id, ...}, ...], "total_cost", "total_length_m", "total_travel_time_min"} or None. Computes a cost-optimal path between two graph nodes.
POI2Node: poi2node(graph_id, name, limit=5) -> {"poi": {"display_name", "category_key", "category_value", "nearest_node", "osm_type", "osm_id", ...}, "nearest_nodes": [{"node_id", "distance_m"}, ...]}. Resolves a place name to its POI record and nearby graph nodes.
Node2POI: node2poi(graph_id, node_id, limit=5) -> {"nearest_pois": [{"display_name", "category_key", "category_value", "nearest_node", "osm_type", "osm_id", "distance_m"}, ...]}. Returns POIs ordered by straight-line distance from a graph node (limit up to 10000).
"""


@dataclass
class Usage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failures: int = 0

    def cost(self, in_rate: float = 0.15, out_rate: float = 0.60) -> float:
        return (self.input_tokens * in_rate + self.output_tokens * out_rate) / 1e6


class Executor:
    """Minimal async chat client (gpt-4o-mini, temperature 0)."""

    def __init__(self, model: str = "gpt-4o-mini", timeout: float = 120.0):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=os.environ["BASELINE_API_KEY"], max_retries=2, timeout=timeout)
        self.model = model
        self.usage = Usage()

    async def complete(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        self.usage.requests += 1
        try:
            r = await self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0
            )
        except Exception as exc:  # keep the key out of any message
            self.usage.failures += 1
            raise RuntimeError(f"executor request failed ({type(exc).__name__})") from None
        if r.usage:
            self.usage.input_tokens += r.usage.prompt_tokens or 0
            self.usage.output_tokens += r.usage.completion_tokens or 0
        return r.choices[0].message.content or ""


def parse_json(text: str) -> dict[str, Any] | None:
    return extract_json_object(text)


def strip_code_fence(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def first_node(poi2node_result: dict[str, Any] | None) -> str | None:
    if not poi2node_result:
        return None
    nodes = poi2node_result.get("nearest_nodes") or []
    if nodes:
        return str(nodes[0].get("node_id"))
    poi = poi2node_result.get("poi") or {}
    return str(poi["nearest_node"]) if poi.get("nearest_node") else None


def poi_to_answer(poi: dict[str, Any]) -> dict[str, Any]:
    return {
        "poi_display_name": poi.get("display_name"),
        "nearest_node": poi.get("nearest_node"),
        "poi_osm_type": poi.get("osm_type"),
        "poi_osm_id": poi.get("osm_id"),
    }


def problem_text(sample: dict[str, Any]) -> str:
    return json.dumps(
        {"graph_id": sample["graph_id"], "instruction": sample["instruction"]}, ensure_ascii=False
    )
