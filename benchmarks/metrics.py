from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import networkx as nx

from scripts.runtime import highway_values, normalize_text


ROUTE_TASKS = {"shortest_path", "waypoint_routing", "constrained_routing"}
PAPER_TASK_ORDER = (
    "shortest_path",
    "waypoint_routing",
    "constrained_routing",
    "nearest_poi_search",
    "time_budget_reachability",
)

# Relative tolerance for accepting a feasible route as cost-optimal. The
# prediction and the gold route are costed by the same function on the same
# graph, so the tolerance only absorbs floating-point summation noise between
# distinct routes of equal cost.
ROUTE_OPTIMALITY_RTOL = 1e-6


@dataclass(slots=True)
class SampleResult:
    task_type: str
    optimization_score: float
    exact: bool
    parsed: bool
    route_valid: bool | None = None
    route_feasible: bool | None = None
    route_optimal: bool | None = None
    cost_error_ratio: float | None = None
    route_overlap_f1: float | None = None
    poi_accuracy: float | None = None
    set_f1: float | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if value is None:
        return None
    text = str(value).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            text = match.group(0)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _node_ids(value: Any) -> list[str]:
    result = []
    for item in value or []:
        if isinstance(item, dict):
            item = item.get("id", item.get("node_id"))
        if item is not None:
            result.append(str(item))
    return result


def _edge_choices(graph: nx.Graph, u: str, v: str) -> list[dict[str, Any]]:
    if not graph.has_edge(u, v):
        return []
    data = graph[u][v]
    if graph.is_multigraph():
        return list(data.values())
    return [data]


def _path_cost(
    graph: nx.Graph,
    path: Sequence[str],
    *,
    weight: str,
    avoid_highway: str | None = None,
) -> float | None:
    total = 0.0
    for u, v in zip(path, path[1:]):
        choices = _edge_choices(graph, u, v)
        if avoid_highway:
            choices = [
                data
                for data in choices
                if avoid_highway not in highway_values(data.get("highway"))
            ]
        if not choices:
            return None
        total += min(float(data.get(weight, float("inf"))) for data in choices)
    return total


def _contains_in_order(path: Sequence[str], required: Sequence[str]) -> bool:
    cursor = 0
    for node in path:
        if cursor < len(required) and node == required[cursor]:
            cursor += 1
    return cursor == len(required)


def _edge_length(graph: nx.Graph, u: str, v: str) -> float | None:
    values = []
    for data in _edge_choices(graph, u, v):
        try:
            values.append(float(data["length_m"]))
        except (KeyError, TypeError, ValueError):
            continue
    return min(values) if values else None


def _route_overlap_f1(
    graph: nx.Graph, predicted: Sequence[str], gold: Sequence[str]
) -> float:
    """Length-weighted F1 between the directed edges of two node sequences.

    Edge mass is the physical length (minimum over parallel edges), whatever
    the routing objective. Unit weights are used only when a length is missing
    or every edge on a route has zero length.
    """

    predicted_edges = Counter(zip(predicted, predicted[1:]))
    gold_edges = Counter(zip(gold, gold[1:]))
    if not predicted_edges or not gold_edges:
        return 0.0
    shared = predicted_edges & gold_edges
    if not shared:
        return 0.0
    lengths = {
        edge: _edge_length(graph, *edge)
        for edge in predicted_edges.keys() | gold_edges.keys()
    }

    def mass(edges: Counter, weighted: bool) -> float:
        return sum(
            (float(lengths[edge]) if weighted else 1.0) * count
            for edge, count in edges.items()
        )

    weighted = all(value is not None and value >= 0 for value in lengths.values())
    if weighted and (mass(predicted_edges, True) <= 0 or mass(gold_edges, True) <= 0):
        weighted = False
    shared_mass = mass(shared, weighted)
    precision = shared_mass / mass(predicted_edges, weighted)
    recall = shared_mass / mass(gold_edges, weighted)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _poi_identity(item: Any) -> tuple[Any, ...] | None:
    if isinstance(item, str):
        normalized = normalize_text(item)
        return ("name", normalized) if normalized else None
    if not isinstance(item, dict):
        return None
    osm_type = item.get("poi_osm_type", item.get("osm_type"))
    osm_id = item.get("poi_osm_id", item.get("osm_id"))
    if osm_type not in (None, "") and osm_id not in (None, ""):
        return ("osm", str(osm_type), str(osm_id))
    node = item.get("nearest_node")
    name = item.get("poi_display_name", item.get("display_name"))
    normalized = normalize_text(str(name or ""))
    if node not in (None, ""):
        return ("node", str(node), normalized)
    return ("name", normalized) if normalized else None


def score_prediction(
    graph: nx.Graph | None,
    sample: dict[str, Any],
    prediction: dict[str, Any] | str | None,
) -> SampleResult:
    parsed = extract_json_object(prediction)
    task_type = str(sample["type"])
    answer = dict(sample.get("answer") or {})
    if parsed is None:
        if task_type in ROUTE_TASKS:
            return SampleResult(
                task_type,
                0.0,
                False,
                False,
                route_valid=False,
                route_feasible=False,
                route_optimal=False,
                cost_error_ratio=1.0,
                route_overlap_f1=0.0,
            )
        return SampleResult(task_type, 0.0, False, False)

    if task_type in ROUTE_TASKS:
        if graph is None:
            raise ValueError("a graph is required for route metrics")
        predicted_path = _node_ids(parsed.get("node_sequence"))
        gold_path = _node_ids(answer.get("node_sequence"))
        valid = len(predicted_path) >= 2 and all(
            graph.has_edge(u, v) for u, v in zip(predicted_path, predicted_path[1:])
        )
        exact = predicted_path == gold_path
        optimized_by = answer.get("optimized_by")
        weight = "length_m" if optimized_by == "length" else "travel_time_min"
        avoided = None
        constraint_satisfied = True
        if task_type == "constrained_routing":
            avoided = str((answer.get("constraint") or {}).get("value") or "") or None
            if avoided and valid:
                constraint_satisfied = all(
                    any(
                        avoided not in highway_values(data.get("highway"))
                        for data in _edge_choices(graph, u, v)
                    )
                    for u, v in zip(predicted_path, predicted_path[1:])
                )
        waypoint_satisfied = True
        if task_type == "waypoint_routing":
            waypoints = [str(node) for node in answer.get("waypoint_nodes") or []]
            waypoint_satisfied = _contains_in_order(predicted_path, waypoints)
        endpoints_match = (
            valid
            and len(gold_path) >= 2
            and predicted_path[0] == gold_path[0]
            and predicted_path[-1] == gold_path[-1]
        )
        feasible = (
            valid and endpoints_match and waypoint_satisfied and constraint_satisfied
        )

        # Shaped search reward. It keeps the original absolute gap against the
        # reported gold cost so that archived optimization runs stay comparable.
        predicted_cost = (
            _path_cost(graph, predicted_path, weight=weight) if valid else None
        )
        gold_cost = float(answer.get("total_cost") or 0.0)
        if predicted_cost is None or gold_cost <= 0:
            legacy_gap = 1.0
        else:
            legacy_gap = min(1.0, abs(predicted_cost - gold_cost) / gold_cost)
        score = 0.0 if not valid else min(0.99, 0.2 + 0.8 * (1.0 - legacy_gap))
        if not waypoint_satisfied:
            score *= 0.3
        if task_type == "constrained_routing" and not constraint_satisfied:
            score *= 0.3
        if exact:
            score = 1.0

        # Publication metrics. The gold sequence is re-costed with the same
        # function as the prediction, so equal-cost alternatives count as
        # optimal; the rounded reported cost is only a fallback.
        reference_cost = (
            _path_cost(graph, gold_path, weight=weight, avoid_highway=avoided)
            if len(gold_path) >= 2
            else None
        )
        if reference_cost is None:
            reference_cost = gold_cost
        task_cost = (
            _path_cost(graph, predicted_path, weight=weight, avoid_highway=avoided)
            if feasible
            else None
        )
        if task_cost is None:
            gap = 1.0
        elif reference_cost > 0:
            gap = min(1.0, max(0.0, task_cost - reference_cost) / reference_cost)
        else:
            gap = 0.0 if task_cost <= 0 else 1.0
        optimal = task_cost is not None and task_cost <= reference_cost + (
            ROUTE_OPTIMALITY_RTOL * abs(reference_cost)
        )
        overlap = (
            _route_overlap_f1(graph, predicted_path, gold_path) if valid else 0.0
        )
        return SampleResult(
            task_type=task_type,
            optimization_score=score,
            exact=exact,
            parsed=True,
            route_valid=valid,
            route_feasible=feasible,
            route_optimal=optimal,
            cost_error_ratio=gap,
            route_overlap_f1=overlap,
            details={
                "endpoints_match": endpoints_match,
                "waypoint_satisfied": waypoint_satisfied,
                "constraint_satisfied": constraint_satisfied,
                "predicted_cost": predicted_cost,
                "gold_cost": gold_cost,
                "task_cost": task_cost,
                "reference_gold_cost": reference_cost,
                "legacy_cost_error_ratio": legacy_gap,
            },
        )

    if task_type == "nearest_poi_search":
        gold_node = answer.get("nearest_node")
        predicted_node = parsed.get("nearest_node")
        if gold_node not in (None, ""):
            exact = str(predicted_node) == str(gold_node)
        else:
            exact = normalize_text(str(parsed.get("poi_display_name") or "")) == normalize_text(
                str(answer.get("poi_display_name") or "")
            )
        return SampleResult(
            task_type, float(exact), exact, True, poi_accuracy=float(exact)
        )

    if task_type != "time_budget_reachability":
        raise ValueError(f"unsupported task type: {task_type}")
    gold = {
        identity
        for item in answer.get("reachable_pois") or []
        if (identity := _poi_identity(item)) is not None
    }
    predicted = {
        identity
        for item in parsed.get("reachable_pois") or []
        if (identity := _poi_identity(item)) is not None
    }
    if not gold and not predicted:
        f1 = 1.0
    else:
        overlap = len(gold & predicted)
        precision = overlap / len(predicted) if predicted else 0.0
        recall = overlap / len(gold) if gold else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return SampleResult(
        task_type,
        f1,
        gold == predicted,
        True,
        set_f1=f1,
        details={"gold_count": len(gold), "predicted_count": len(predicted)},
    )


def aggregate_metrics(results: Iterable[SampleResult]) -> dict[str, Any]:
    rows = list(results)
    if not rows:
        return {"optimization_score": 0.0, "paper_macro": None, "tasks": {}}
    tasks: dict[str, dict[str, Any]] = {}
    for task_type in sorted({row.task_type for row in rows}):
        group = [row for row in rows if row.task_type == task_type]
        task: dict[str, Any] = {
            "count": len(group),
            "optimization_score": sum(row.optimization_score for row in group) / len(group),
        }
        if task_type in ROUTE_TASKS:
            task["route_accuracy"] = sum(bool(row.route_optimal) for row in group) / len(group)
            task["cost_error_percent"] = (
                sum(float(row.cost_error_ratio or 0.0) for row in group) / len(group) * 100.0
            )
            # Supplementary route diagnostics; not part of the paper macro.
            task["route_validity"] = sum(bool(row.route_valid) for row in group) / len(group)
            task["route_feasibility"] = sum(bool(row.route_feasible) for row in group) / len(group)
            task["exact_match"] = sum(bool(row.exact) for row in group) / len(group)
            task["route_overlap_f1"] = (
                sum(float(row.route_overlap_f1 or 0.0) for row in group) / len(group)
            )
        elif task_type == "nearest_poi_search":
            task["poi_accuracy"] = sum(float(row.poi_accuracy or 0.0) for row in group) / len(group)
        else:
            task["f1"] = sum(float(row.set_f1 or 0.0) for row in group) / len(group)
        tasks[task_type] = task

    components: list[float] = []
    for task_type in PAPER_TASK_ORDER:
        if task_type not in tasks:
            break
        key = (
            "route_accuracy"
            if task_type in ROUTE_TASKS
            else "poi_accuracy"
            if task_type == "nearest_poi_search"
            else "f1"
        )
        components.append(float(tasks[task_type][key]))
    paper_macro = sum(components) / 5 if len(components) == 5 else None
    return {
        "optimization_score": sum(row.optimization_score for row in rows) / len(rows),
        "paper_macro": paper_macro,
        "tasks": tasks,
    }
