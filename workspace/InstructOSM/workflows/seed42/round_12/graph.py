"""Adapted copy of the workflow selected at optimization round 12.

This file intentionally keeps the generated algorithm and its constants intact.
Only the dependency injection boundary has been changed for the standalone
``grit_flow`` loader: ``llm``, graph-bound ``tools``, and ``prompts`` are passed
to the constructor.
"""

import json
import re


class Workflow:
    def __init__(self, llm, tools, prompts):
        self.llm = llm
        self.tools = tools
        self.prompts = prompts

    def matches_category(self, poi: dict, target_category: str) -> bool:
        """Match POI category with OSM-aware logic using explicit tag mappings."""
        target = target_category.lower().strip()
        category_key = poi.get("category_key", "").lower()
        category_value = poi.get("category_value", "").lower()

        osm_mappings = {
            "park": [
                ("leisure", "park"),
                ("leisure", "garden"),
                ("leisure", "nature_reserve"),
            ],
            "restaurant": [("amenity", "restaurant")],
            "bank": [("amenity", "bank")],
            "dentist": [("amenity", "dentist")],
            "fast_food": [("amenity", "fast_food")],
            "place_of_worship": [("amenity", "place_of_worship")],
            "school": [("amenity", "school")],
            "hospital": [("amenity", "hospital"), ("amenity", "clinic")],
            "cafe": [("amenity", "cafe")],
            "pharmacy": [("amenity", "pharmacy")],
            "library": [("amenity", "library")],
            "parking": [("amenity", "parking")],
            "fuel": [("amenity", "fuel")],
            "atm": [("amenity", "atm")],
            "post_office": [("amenity", "post_office")],
            "police": [("amenity", "police")],
            "fire_station": [("amenity", "fire_station")],
            "pub": [("amenity", "pub")],
            "bar": [("amenity", "bar")],
            "cinema": [("amenity", "cinema")],
            "theatre": [("amenity", "theatre")],
            "museum": [("tourism", "museum")],
            "hotel": [("tourism", "hotel")],
            "supermarket": [("shop", "supermarket")],
            "convenience": [("shop", "convenience")],
        }

        if target in osm_mappings:
            for key, value in osm_mappings[target]:
                if category_key == key and category_value == value:
                    return True

        target_variants = [target, target.rstrip("s"), target + "s"]
        for variant in target_variants:
            if re.search(r"\b" + re.escape(variant) + r"\b", category_value):
                return True

        return False

    async def __call__(self, problem: str):
        """Solve one JSON-encoded InstructOSM problem."""
        problem_data = json.loads(problem)
        graph_id = problem_data["graph_id"]
        instruction = problem_data["instruction"]

        response_text = await self.llm.complete(
            self.prompts.CLASSIFY_PROMPT
            + f"Graph ID: {graph_id}\nInstruction: {instruction}"
        )
        response_text = response_text.strip()

        conversational_indicators = [
            "to find",
            "you can",
            "please",
            "i can",
            "would be",
            "here are",
            "follow these",
            "help me",
            "determine a",
        ]
        if any(
            indicator in response_text.lower()[:100]
            for indicator in conversational_indicators
        ):
            raise ValueError(
                "LLM returned conversational text instead of JSON. "
                f"Response: {response_text[:200]}"
            )

        try:
            params = json.loads(response_text)
        except json.JSONDecodeError:
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()

            try:
                params = json.loads(response_text)
            except json.JSONDecodeError:
                json_match = re.search(
                    r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response_text
                )
                if json_match:
                    params = json.loads(json_match.group(0))
                else:
                    raise ValueError(
                        "Failed to parse classification output as JSON: "
                        f"{response_text[:200]}"
                    )

        problem_type = params["problem_type"]
        required_fields = {
            "poi_reachability": ["start_poi", "poi_category", "budget_min"],
            "nearest_poi": ["start_poi", "poi_category"],
            "constrained_route": ["start_poi", "end_poi"],
            "waypoint_route": ["start_poi", "waypoint_poi", "end_poi"],
            "simple_route": ["start_poi", "end_poi"],
        }
        missing = [
            field
            for field in required_fields[problem_type]
            if params.get(field) is None
        ]
        if missing:
            raise ValueError(f"Missing required fields for {problem_type}: {missing}")

        if problem_type == "nearest_poi":
            start_poi_result = await self.tools.poi2node(
                graph_id, params["start_poi"], limit=1
            )
            if not start_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['start_poi']}")
            start_node = start_poi_result["nearest_nodes"][0]["node_id"]

            nearby_pois = await self.tools.node2poi(
                graph_id, start_node, limit=10000
            )
            max_search_radius_m = 5000
            filtered_pois = [
                poi
                for poi in nearby_pois["nearest_pois"]
                if poi["distance_m"] <= max_search_radius_m
            ]
            matching_pois = [
                poi
                for poi in filtered_pois
                if self.matches_category(poi, params["poi_category"])
            ]

            if not matching_pois:
                raise ValueError(
                    f"No {params['poi_category']} found within "
                    f"{max_search_radius_m}m of {params['start_poi']}"
                )

            nearest_poi = None
            min_travel_time = float("inf")

            for poi in matching_pois:
                poi_nodes = await self.tools.poi2node(
                    graph_id, poi["display_name"], limit=1
                )
                if poi_nodes["nearest_nodes"]:
                    target_node = poi_nodes["nearest_nodes"][0]["node_id"]
                    route = await self.tools.route_plan(
                        graph_id,
                        start_node,
                        target_node,
                        optimize_by="travel_time",
                    )
                    if route and route["total_travel_time_min"] < min_travel_time:
                        min_travel_time = route["total_travel_time_min"]
                        nearest_poi = {
                            "poi_display_name": poi["display_name"],
                            "nearest_node": target_node,
                            "distance_m": poi["distance_m"],
                            "category_key": poi["category_key"],
                            "category_value": poi["category_value"],
                            "travel_time_min": route["total_travel_time_min"],
                            "optimized_by": "travel_time",
                            "poi_osm_type": poi["osm_type"],
                            "poi_osm_id": poi["osm_id"],
                        }

            if nearest_poi is None:
                raise ValueError(
                    f"No {params['poi_category']} found near {params['start_poi']}"
                )
            result = nearest_poi

        elif problem_type == "poi_reachability":
            start_poi_result = await self.tools.poi2node(
                graph_id, params["start_poi"], limit=1
            )
            if not start_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['start_poi']}")
            start_node = start_poi_result["nearest_nodes"][0]["node_id"]

            nearby_pois = await self.tools.node2poi(
                graph_id, start_node, limit=10000
            )
            max_search_radius_m = 5000
            filtered_pois = [
                poi
                for poi in nearby_pois["nearest_pois"]
                if poi["distance_m"] <= max_search_radius_m
            ]
            matching_pois = [
                poi
                for poi in filtered_pois
                if self.matches_category(poi, params["poi_category"])
            ]

            if not matching_pois:
                raise ValueError(
                    f"No {params['poi_category']} found within "
                    f"{max_search_radius_m}m of {params['start_poi']}"
                )

            reachable_pois = []
            for poi in matching_pois:
                poi_nodes = await self.tools.poi2node(
                    graph_id, poi["display_name"], limit=1
                )
                if poi_nodes["nearest_nodes"]:
                    target_node = poi_nodes["nearest_nodes"][0]["node_id"]
                    route = await self.tools.route_plan(
                        graph_id,
                        start_node,
                        target_node,
                        optimize_by="travel_time",
                    )
                    if route and route["total_travel_time_min"] <= params["budget_min"]:
                        reachable_pois.append(
                            {
                                "poi_display_name": poi["display_name"],
                                "nearest_node": target_node,
                                "travel_time_min": route["total_travel_time_min"],
                                "poi_osm_type": poi["osm_type"],
                                "poi_osm_id": poi["osm_id"],
                            }
                        )

            result = {
                "budget_min": params["budget_min"],
                "poi_category": params["poi_category"],
                "reachable_pois": sorted(
                    reachable_pois, key=lambda item: item["travel_time_min"]
                ),
                "count": len(reachable_pois),
            }

        elif problem_type == "constrained_route":
            start_poi_result = await self.tools.poi2node(
                graph_id, params["start_poi"], limit=1
            )
            end_poi_result = await self.tools.poi2node(
                graph_id, params["end_poi"], limit=1
            )
            if not start_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['start_poi']}")
            if not end_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['end_poi']}")
            start_node = start_poi_result["nearest_nodes"][0]["node_id"]
            end_node = end_poi_result["nearest_nodes"][0]["node_id"]

            optimize_by = (
                "length"
                if any(
                    keyword in instruction.lower()
                    for keyword in ["shortest", "by distance", "minimum distance"]
                )
                else "travel_time"
            )
            route = await self.tools.route_plan(
                graph_id,
                start_node,
                end_node,
                optimize_by=optimize_by,
                avoid_highway=params.get("avoid_highway"),
            )
            if route is None:
                raise ValueError(f"No route found between {start_node} and {end_node}")

            result = {
                "node_sequence": [node["id"] for node in route["node_sequence"]],
                "total_length_m": route["total_length_m"],
                "total_travel_time_min": route["total_travel_time_min"],
                "total_cost": route["total_cost"],
                "constraint": {
                    "type": "exclude_highway",
                    "value": (
                        params.get("avoid_highway", ["primary"])[0]
                        if params.get("avoid_highway")
                        else "primary"
                    ),
                },
            }
            if optimize_by == "length":
                result["optimized_by"] = "length"

        elif problem_type == "waypoint_route":
            start_poi_result = await self.tools.poi2node(
                graph_id, params["start_poi"], limit=1
            )
            waypoint_poi_result = await self.tools.poi2node(
                graph_id, params["waypoint_poi"], limit=1
            )
            end_poi_result = await self.tools.poi2node(
                graph_id, params["end_poi"], limit=1
            )

            if not start_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['start_poi']}")
            if not waypoint_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['waypoint_poi']}")
            if not end_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['end_poi']}")

            start_node = start_poi_result["nearest_nodes"][0]["node_id"]
            waypoint_node = waypoint_poi_result["nearest_nodes"][0]["node_id"]
            end_node = end_poi_result["nearest_nodes"][0]["node_id"]
            optimize_by = (
                "length"
                if any(
                    keyword in instruction.lower()
                    for keyword in ["shortest", "by distance", "minimum distance"]
                )
                else "travel_time"
            )

            route1 = await self.tools.route_plan(
                graph_id, start_node, waypoint_node, optimize_by=optimize_by
            )
            route2 = await self.tools.route_plan(
                graph_id, waypoint_node, end_node, optimize_by=optimize_by
            )
            if route1 is None or route2 is None:
                raise ValueError("No route found for waypoint journey")

            node_sequence = [
                node["id"] for node in route1["node_sequence"]
            ] + [node["id"] for node in route2["node_sequence"][1:]]
            result = {
                "node_sequence": node_sequence,
                "waypoint_nodes": [waypoint_node],
                "total_length_m": route1["total_length_m"]
                + route2["total_length_m"],
                "total_travel_time_min": route1["total_travel_time_min"]
                + route2["total_travel_time_min"],
                "total_cost": route1["total_cost"] + route2["total_cost"],
            }

        else:
            start_poi_result = await self.tools.poi2node(
                graph_id, params["start_poi"], limit=1
            )
            end_poi_result = await self.tools.poi2node(
                graph_id, params["end_poi"], limit=1
            )
            if not start_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['start_poi']}")
            if not end_poi_result.get("nearest_nodes"):
                raise ValueError(f"Could not find POI: {params['end_poi']}")
            start_node = start_poi_result["nearest_nodes"][0]["node_id"]
            end_node = end_poi_result["nearest_nodes"][0]["node_id"]

            optimize_by = (
                "length"
                if any(
                    keyword in instruction.lower()
                    for keyword in ["shortest", "by distance", "minimum distance"]
                )
                else "travel_time"
            )
            route = await self.tools.route_plan(
                graph_id, start_node, end_node, optimize_by=optimize_by
            )
            if route is None:
                raise ValueError(f"No route found between {start_node} and {end_node}")

            result = {
                "node_sequence": [node["id"] for node in route["node_sequence"]],
                "total_length_m": route["total_length_m"],
                "total_travel_time_min": route["total_travel_time_min"],
                "total_cost": route["total_cost"],
            }
            if optimize_by == "length":
                result["optimized_by"] = "length"

        return json.dumps(result, ensure_ascii=False)
