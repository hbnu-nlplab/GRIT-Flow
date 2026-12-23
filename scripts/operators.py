from __future__ import annotations

import asyncio
from typing import Any, Sequence

from .runtime import ResourceManager


OPERATOR_CATALOG: dict[str, dict[str, str]] = {
    "Custom": {
        "description": "Parse or reason over an instruction with the executor LLM.",
        "interface": "await llm.custom(input: str, instruction: str = '') -> str",
    },
    "ScEnsemble": {
        "description": (
            "Vote among 1-26 candidate strings and return the selected solution."
        ),
        "interface": (
            "await llm.sc_ensemble(solutions: list[str], problem: str) -> str"
        ),
    },
    "RoutePlan": {
        "description": "Compute a deterministic shortest path on the named graph.",
        "interface": (
            "await tools.route_plan(graph_id: str, start_node: str, end_node: str, "
            "optimize_by: str = 'travel_time', avoid_highway: list[str] | None = None) "
            "-> dict | None"
        ),
    },
    "POI2Node": {
        "description": (
            "Resolve a named POI to stable OSM identity and nearby graph nodes."
        ),
        "interface": (
            "await tools.poi2node(graph_id: str, name: str, limit: int = 5) -> dict"
        ),
    },
    "Node2POI": {
        "description": (
            "Return POIs ordered by geodesic distance from a graph node."
        ),
        "interface": (
            "await tools.node2poi(graph_id: str, node_id: str, limit: int = 5) -> dict"
        ),
    },
}

OPERATOR_DESCRIPTIONS = "\n".join(
    f"{name}: {details['interface']}. {details['description']}"
    for name, details in OPERATOR_CATALOG.items()
) + (
    "\nThe three deterministic tools are async at the workflow boundary and return "
    "JSON-compatible values.\n"
)


class InstructOSMTools:
    """Graph-id-aware async facade exposed to generated workflows."""

    __slots__ = ("_resources",)

    def __init__(self, resources: ResourceManager):
        self._resources = resources

    async def route_plan(
        self,
        graph_id: str,
        start_node: str,
        end_node: str,
        optimize_by: str = "travel_time",
        avoid_highway: Sequence[str] | None = None,
    ) -> dict[str, Any] | None:
        return await asyncio.to_thread(
            lambda: self._resources.get_runner(str(graph_id)).route_plan(
                start_node=str(start_node),
                end_node=str(end_node),
                optimize_by=optimize_by,
                avoid_highway=avoid_highway,
            )
        )

    async def poi2node(
        self, graph_id: str, name: str, limit: int = 5
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            lambda: self._resources.get_runner(str(graph_id)).poi2node(
                name=name,
                limit=limit,
            )
        )

    async def node2poi(
        self, graph_id: str, node_id: str, limit: int = 5
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            lambda: self._resources.get_runner(str(graph_id)).node2poi(
                node_id=str(node_id),
                limit=limit,
            )
        )

    @staticmethod
    def descriptions() -> str:
        return OPERATOR_DESCRIPTIONS
