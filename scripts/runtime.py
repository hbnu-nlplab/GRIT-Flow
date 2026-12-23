from __future__ import annotations

import ast
import json
import math
import os
import re
import stat
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import networkx as nx


MAX_GRAPHML_BYTES = 512 * 1024 * 1024
MAX_POI_INDEX_BYTES = 512 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 1024 * 1024
MAX_POI_RESULTS = 10_000
GRAPH_ID_PATTERN = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*_(small|medium|large)$")


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").casefold()
    value = re.sub(r"[_/]", " ", value)
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def _float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(result) else result


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    result = _float(value, float("nan"))
    return None if math.isnan(result) else result


def highway_values(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        return tuple(str(item) for item in value if str(item))
    text = str(value).strip()
    if text.startswith(("[", "(")):
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = None
        if isinstance(parsed, (list, tuple, set)):
            return tuple(str(item) for item in parsed if str(item))
    return (text,) if text else ()


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_000.0
    lat1_r, lon1_r = math.radians(lat1), math.radians(lon1)
    lat2_r, lon2_r = math.radians(lat2), math.radians(lon2)
    dlat, dlon = lat2_r - lat1_r, lon2_r - lon1_r
    value = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(value))


@dataclass(slots=True, frozen=True)
class PoiRecord:
    display_name: str
    aliases: tuple[str, ...]
    category_key: str
    category_value: str
    nearest_node: str
    nearest_node_distance_m: float | None
    poi_lat: float | None
    poi_lon: float | None
    osm_type: str
    osm_id: Any


def load_graphml(path: Path) -> nx.MultiDiGraph:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"GraphML path must be a regular, non-symlink file: {path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    with os.fdopen(os.open(path, flags), "rb") as handle:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"GraphML path must be a regular file: {path}")
        if metadata.st_size > MAX_GRAPHML_BYTES:
            raise ValueError(f"GraphML file exceeds {MAX_GRAPHML_BYTES} bytes: {path}")
        overlap = b""
        scanned = 0
        while chunk := handle.read(1024 * 1024):
            scanned += len(chunk)
            if scanned > MAX_GRAPHML_BYTES:
                raise ValueError(
                    f"GraphML file exceeds {MAX_GRAPHML_BYTES} bytes: {path}"
                )
            probe = (overlap + chunk).upper().replace(b"\x00", b"")
            if b"<!DOCTYPE" in probe or b"<!ENTITY" in probe:
                raise ValueError(
                    f"GraphML DTD/entity declarations are not allowed: {path}"
                )
            overlap = (overlap + chunk)[-32:]
        handle.seek(0)
        raw = nx.read_graphml(handle)
    graph = nx.MultiDiGraph()
    for node, data in raw.nodes(data=True):
        graph.add_node(
            str(node),
            x=_optional_float(data.get("x")),
            y=_optional_float(data.get("y")),
            highway=data.get("highway"),
            street_count=int(_float(data.get("street_count"), 0.0)),
        )
    if raw.is_multigraph():
        edges = raw.edges(keys=True, data=True)
    else:
        edges = ((u, v, 0, data) for u, v, data in raw.edges(data=True))
    for u, v, key, data in edges:
        graph.add_edge(
            str(u),
            str(v),
            key=str(key),
            travel_time_min=_float(
                data.get("travel_time_min", data.get("weight", 1.0)), 1.0
            ),
            length_m=_float(data.get("length_m", data.get("length", 0.0))),
            highway=data.get("highway"),
            name=data.get("name"),
            osmid=data.get("osmid"),
            lanes=data.get("lanes"),
            maxspeed=data.get("maxspeed"),
            oneway=data.get("oneway"),
            speed_kmh=_optional_float(data.get("speed_kmh")),
        )
    return graph


def load_pois(path: Path) -> list[PoiRecord]:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"POI index must be a regular, non-symlink file: {path}")
    records: list[PoiRecord] = []
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    with os.fdopen(os.open(path, flags), "r", encoding="utf-8") as handle:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"POI index must be a regular file: {path}")
        if metadata.st_size > MAX_POI_INDEX_BYTES:
            raise ValueError(f"POI index exceeds {MAX_POI_INDEX_BYTES} bytes: {path}")
        bytes_read = 0
        for line in handle:
            line_bytes = len(line.encode("utf-8"))
            bytes_read += line_bytes
            if bytes_read > MAX_POI_INDEX_BYTES:
                raise ValueError(f"POI index exceeds {MAX_POI_INDEX_BYTES} bytes: {path}")
            if not line.strip():
                continue
            if line_bytes > MAX_JSONL_LINE_BYTES:
                raise ValueError(f"POI JSONL line exceeds {MAX_JSONL_LINE_BYTES} bytes")
            row = json.loads(line)
            display_name = str(row.get("display_name") or "").strip()
            nearest_node = str(row.get("nearest_node") or "").strip()
            if not display_name or not nearest_node:
                continue
            aliases = tuple(
                dict.fromkeys(
                    [display_name, *(str(alias) for alias in row.get("aliases") or [])]
                )
            )
            records.append(
                PoiRecord(
                    display_name=display_name,
                    aliases=aliases,
                    category_key=str(row.get("category_key") or ""),
                    category_value=str(row.get("category_value") or ""),
                    nearest_node=nearest_node,
                    nearest_node_distance_m=_optional_float(
                        row.get("nearest_node_distance_m")
                    ),
                    poi_lat=_optional_float(row.get("poi_lat")),
                    poi_lon=_optional_float(row.get("poi_lon")),
                    osm_type=str(row.get("osm_type") or ""),
                    osm_id=row.get("osm_id"),
                )
            )
    return records


class InstructOSMToolRunner:
    def __init__(self, graph: nx.MultiDiGraph, pois: Sequence[PoiRecord]):
        self.graph = graph
        self.pois = list(pois)
        self._aliases: dict[str, list[PoiRecord]] = {}
        for poi in self.pois:
            for alias in poi.aliases:
                normalized = normalize_text(alias)
                if normalized:
                    self._aliases.setdefault(normalized, []).append(poi)

    @classmethod
    def from_graph(
        cls, graph: nx.Graph, pois: Sequence[PoiRecord]
    ) -> "InstructOSMToolRunner":
        if isinstance(graph, nx.MultiDiGraph):
            normalized = graph.copy()
        else:
            normalized = nx.MultiDiGraph()
            normalized.add_nodes_from((str(node), data) for node, data in graph.nodes(data=True))
            for u, v, data in graph.edges(data=True):
                normalized_data = dict(data)
                normalized_data["length_m"] = _float(
                    data.get("length_m", data.get("length", 0.0))
                )
                normalized_data["travel_time_min"] = _float(
                    data.get("travel_time_min", data.get("weight", 1.0)), 1.0
                )
                normalized.add_edge(str(u), str(v), **normalized_data)
        return cls(normalized, pois)

    def route_plan(
        self,
        start_node: str,
        end_node: str,
        optimize_by: str = "travel_time",
        avoid_highway: Sequence[str] | None = None,
    ) -> dict[str, Any] | None:
        start_node, end_node = str(start_node), str(end_node)
        weight = (
            "travel_time_min"
            if optimize_by in {"travel_time", "time"}
            else "length_m"
            if optimize_by in {"length", "distance"}
            else None
        )
        if weight is None:
            raise ValueError(f"unsupported optimize_by: {optimize_by}")
        if isinstance(avoid_highway, str):
            avoid_highway = [avoid_highway]
        avoided = {str(value) for value in avoid_highway or ()}
        view = nx.subgraph_view(
            self.graph,
            filter_edge=lambda u, v, key: not (
                set(highway_values(self.graph[u][v][key].get("highway"))) & avoided
            ),
        )
        try:
            _, path = nx.bidirectional_dijkstra(view, start_node, end_node, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

        edges: list[dict[str, Any]] = []
        for u, v in zip(path, path[1:]):
            choices = [
                data
                for _, data in self.graph[u][v].items()
                if not (set(highway_values(data.get("highway"))) & avoided)
            ]
            if not choices:
                return None
            selected = min(choices, key=lambda data: float(data.get(weight, math.inf)))
            edges.append(selected)

        node_sequence = [
            {
                "id": str(node),
                "x": self.graph.nodes[node].get("x"),
                "y": self.graph.nodes[node].get("y"),
                "highway": self.graph.nodes[node].get("highway"),
                "street_count": self.graph.nodes[node].get("street_count"),
            }
            for node in path
        ]
        edge_sequence = [
            {
                "u": str(u),
                "v": str(v),
                "osmid": data.get("osmid"),
                "highway": data.get("highway"),
                "name": data.get("name"),
                "lanes": data.get("lanes"),
                "maxspeed": data.get("maxspeed"),
                "oneway": data.get("oneway"),
                "length_m": round(float(data.get("length_m", 0.0)), 4),
                "travel_time_min": round(
                    float(data.get("travel_time_min", 0.0)), 6
                ),
                "speed_kmh": data.get("speed_kmh"),
            }
            for (u, v), data in zip(zip(path, path[1:]), edges)
        ]
        total_length = sum(float(data.get("length_m", 0.0)) for data in edges)
        total_time = sum(float(data.get("travel_time_min", 0.0)) for data in edges)
        return {
            "node_sequence": node_sequence,
            "edge_sequence": edge_sequence,
            "total_cost": round(total_time if weight == "travel_time_min" else total_length, 6),
            "total_length_m": round(total_length, 4),
            "total_travel_time_min": round(total_time, 6),
        }

    def _resolve_poi(self, name: str) -> PoiRecord | None:
        normalized = normalize_text(name)
        exact = self._aliases.get(normalized)
        if exact:
            return exact[0]
        scored: list[tuple[int, str, PoiRecord]] = []
        for alias, pois in self._aliases.items():
            if alias and (alias in normalized or normalized in alias):
                for poi in pois:
                    scored.append((len(alias), poi.display_name, poi))
        return max(scored, default=(0, "", None), key=lambda item: (item[0], item[1]))[2]

    def poi2node(self, name: str, limit: int = 5) -> dict[str, Any]:
        if not 1 <= limit <= MAX_POI_RESULTS:
            raise ValueError(f"limit must be in [1, {MAX_POI_RESULTS}]")
        poi = self._resolve_poi(name)
        if poi is None:
            return {"poi": None, "nearest_nodes": [], "count": 0}
        nearest: list[tuple[float, str]] = []
        if poi.nearest_node in self.graph:
            nearest.append((poi.nearest_node_distance_m or 0.0, poi.nearest_node))
        if limit > len(nearest) and poi.poi_lat is not None and poi.poi_lon is not None:
            existing = {node for _, node in nearest}
            distances = []
            for node, data in self.graph.nodes(data=True):
                if str(node) in existing or data.get("x") is None or data.get("y") is None:
                    continue
                distances.append(
                    (
                        haversine_m(
                            poi.poi_lat,
                            poi.poi_lon,
                            float(data["y"]),
                            float(data["x"]),
                        ),
                        str(node),
                    )
                )
            nearest.extend(sorted(distances)[: max(0, limit - len(nearest))])
        rows = [
            {
                "node_id": node,
                "x": self.graph.nodes[node].get("x"),
                "y": self.graph.nodes[node].get("y"),
                "distance_m": round(distance, 3),
            }
            for distance, node in nearest[:limit]
        ]
        return {"poi": self._poi_dict(poi), "nearest_nodes": rows, "count": len(rows)}

    def node2poi(self, node_id: str, limit: int = 5) -> dict[str, Any]:
        node_id = str(node_id)
        if not 1 <= limit <= MAX_POI_RESULTS:
            raise ValueError(f"limit must be in [1, {MAX_POI_RESULTS}]")
        if node_id not in self.graph:
            return {"node": None, "nearest_pois": [], "count": 0}
        node = self.graph.nodes[node_id]
        if node.get("x") is None or node.get("y") is None:
            return {"node": {"node_id": node_id}, "nearest_pois": [], "count": 0}
        distances: list[tuple[float, str, str, PoiRecord]] = []
        for poi in self.pois:
            if poi.poi_lat is None or poi.poi_lon is None:
                continue
            distance = haversine_m(
                float(node["y"]), float(node["x"]), poi.poi_lat, poi.poi_lon
            )
            distances.append(
                (distance, poi.osm_type, str(poi.osm_id), poi)
            )
        selected = sorted(distances)[:limit]
        rows = []
        for distance, _, _, poi in selected:
            row = self._poi_dict(poi)
            row["distance_m"] = round(distance, 3)
            rows.append(row)
        return {
            "node": {"node_id": node_id, "x": node.get("x"), "y": node.get("y")},
            "nearest_pois": rows,
            "count": len(rows),
        }

    @staticmethod
    def _poi_dict(poi: PoiRecord) -> dict[str, Any]:
        return {
            "display_name": poi.display_name,
            "aliases": list(poi.aliases),
            "category_key": poi.category_key,
            "category_value": poi.category_value,
            "nearest_node": poi.nearest_node,
            "nearest_node_distance_m": poi.nearest_node_distance_m,
            "poi_lat": poi.poi_lat,
            "poi_lon": poi.poi_lon,
            "osm_type": poi.osm_type,
            "osm_id": poi.osm_id,
        }


class ResourceManager:
    def __init__(self, maps_root: Path):
        self.maps_root = Path(maps_root).resolve()
        self._graphs: dict[str, nx.MultiDiGraph] = {}
        self._pois: dict[str, list[PoiRecord]] = {}
        self._runners: dict[str, InstructOSMToolRunner] = {}
        self._lock = threading.RLock()

    @staticmethod
    def split_graph_id(graph_id: str) -> tuple[str, str]:
        if not GRAPH_ID_PATTERN.fullmatch(graph_id):
            raise ValueError(f"unsafe or unsupported graph_id: {graph_id}")
        for scale in ("small", "medium", "large"):
            suffix = f"_{scale}"
            if graph_id.endswith(suffix):
                return graph_id[: -len(suffix)], scale
        raise ValueError(f"unsupported graph_id: {graph_id}")

    def paths(self, graph_id: str) -> tuple[Path, Path]:
        city, scale = self.split_graph_id(graph_id)
        root = (self.maps_root / city / scale).resolve()
        if not root.is_relative_to(self.maps_root):
            raise ValueError(f"graph_id resolves outside maps_root: {graph_id}")
        return (
            self._resource_file(root / "graph.graphml", graph_id),
            self._resource_file(root / "poi_index.jsonl", graph_id),
        )

    def _resource_file(self, path: Path, graph_id: str) -> Path:
        if path.is_symlink():
            raise ValueError(f"resource symlinks are not allowed for graph_id: {graph_id}")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(self.maps_root) or not resolved.is_file():
            raise ValueError(f"resource resolves outside maps_root: {graph_id}")
        return resolved

    def get_graph(self, graph_id: str) -> nx.MultiDiGraph:
        with self._lock:
            if graph_id not in self._graphs:
                graph_path, _ = self.paths(graph_id)
                self._graphs[graph_id] = load_graphml(graph_path)
            return self._graphs[graph_id]

    def get_pois(self, graph_id: str) -> list[PoiRecord]:
        with self._lock:
            if graph_id not in self._pois:
                _, poi_path = self.paths(graph_id)
                self._pois[graph_id] = load_pois(poi_path)
            return self._pois[graph_id]

    def get_runner(self, graph_id: str) -> InstructOSMToolRunner:
        with self._lock:
            if graph_id not in self._runners:
                self._runners[graph_id] = InstructOSMToolRunner(
                    self.get_graph(graph_id), self.get_pois(graph_id)
                )
            return self._runners[graph_id]
