import json
import re

class Workflow:
    def __init__(self, llm, tools, prompts):
        self.llm = llm
        self.tools = tools
        self.prompts = prompts

    def parse_json_response(self, text: str) -> dict:
        cleaned = str(text or "").strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed

        raise ValueError(f"Failed to parse JSON response: {cleaned[:200]}")

    def normalize_task_type(self, raw_type: str) -> str:
        normalized = str(raw_type or "").strip().lower()
        canonical = {
            "shortest_path": "shortest_path",
            "waypoint_routing": "waypoint_routing",
            "constrained_routing": "constrained_routing",
            "nearest_poi_search": "nearest_poi_search",
            "time_budget_reachability": "time_budget_reachability",
        }
        return canonical.get(normalized, "shortest_path")

    def normalize_category(self, raw_category: str) -> str:
        text = str(raw_category or "").strip().lower()
        text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
        synonym_map = {
            "doctor": "doctors",
            "doctors": "doctors",
            "doctor_s": "doctors",
            "doctor_office": "doctors",
            "doctors_office": "doctors",
            "clinic": "doctors",
            "physician": "doctors",
            "pharmacy": "pharmacy",
            "pharmacies": "pharmacy",
            "chemist": "pharmacy",
            "drugstore": "pharmacy",
            "fast_food": "fast_food",
            "fast_food_restaurant": "fast_food",
            "fast_food_restaurants": "fast_food",
            "restaurant": "restaurant",
            "restaurants": "restaurant",
            "cafe": "cafe",
            "cafes": "cafe",
            "coffee_shop": "cafe",
            "bank": "bank",
            "banks": "bank",
            "dentist": "dentist",
            "dentists": "dentist",
            "school": "school",
            "schools": "school",
            "park": "park",
            "parks": "park",
            "pub": "pub",
            "pubs": "pub",
            "bar": "bar",
            "bars": "bar",
            "hotel": "hotel",
            "hotels": "hotel",
            "supermarket": "supermarket",
            "supermarkets": "supermarket",
            "grocery_store": "supermarket",
            "convenience": "convenience",
            "convenience_store": "convenience",
            "convenience_stores": "convenience",
            "place_of_worship": "place_of_worship",
            "places_of_worship": "place_of_worship",
            "church": "place_of_worship",
            "hospital": "hospital",
        }
        if text in synonym_map:
            return synonym_map[text]
        if text.endswith("s") and text[:-1] in synonym_map:
            return synonym_map[text[:-1]]
        return text

    def infer_category_fallback(self, instruction: str) -> str:
        lower = instruction.lower()
        patterns = [
            ("place of worship", "place_of_worship"),
            ("places of worship", "place_of_worship"),
            ("fast food", "fast_food"),
            ("fast-food", "fast_food"),
            ("convenience store", "convenience"),
            ("supermarket", "supermarket"),
            ("pharmac", "pharmacy"),
            ("dentist", "dentist"),
            ("doctor", "doctors"),
            ("restaurant", "restaurant"),
            ("school", "school"),
            ("hotel", "hotel"),
            ("cafe", "cafe"),
            ("bank", "bank"),
            ("park", "park"),
            ("pub", "pub"),
            ("bar", "bar"),
        ]
        for token, canonical in patterns:
            if token in lower:
                return canonical
        return ""

    def matches_category(self, poi: dict, target_category: str) -> bool:
        target = self.normalize_category(target_category)
        cat_key = str(poi.get("category_key") or "").strip().lower()
        cat_val = str(poi.get("category_value") or "").strip().lower()

        osm_tags = {
            "park": [("leisure", "park")],
            "restaurant": [("amenity", "restaurant")],
            "fast_food": [("amenity", "fast_food")],
            "cafe": [("amenity", "cafe")],
            "bar": [("amenity", "bar")],
            "pub": [("amenity", "pub")],
            "bank": [("amenity", "bank")],
            "pharmacy": [("amenity", "pharmacy")],
            "dentist": [("amenity", "dentist")],
            "doctors": [("amenity", "doctors")],
            "school": [("amenity", "school")],
            "place_of_worship": [("amenity", "place_of_worship")],
            "hotel": [("tourism", "hotel")],
            "supermarket": [("shop", "supermarket")],
            "convenience": [("shop", "convenience")],
            "hospital": [("amenity", "hospital"), ("amenity", "clinic")],
        }

        if target in osm_tags:
            for expected_key, expected_val in osm_tags[target]:
                if cat_key == expected_key and cat_val == expected_val:
                    return True
            return False

        return cat_val == target or cat_val == target.rstrip("s")

    def infer_shortest_path_objective(self, instruction: str, extracted: str) -> str:
        lower = instruction.lower()
        time_phrases = [
            "shortest time",
            "least time",
            "minimum time",
            "fastest",
            "quickest",
            "travel time",
        ]
        for phrase in time_phrases:
            if phrase in lower:
                return "travel_time"

        distance_phrases = [
            "shortest distance",
            "by distance",
            "minimum-distance",
            "minimum distance",
            "least distance",
            "shortest driving distance",
            "shortest path by distance",
        ]
        for phrase in distance_phrases:
            if phrase in lower:
                return "length"

        ext = str(extracted or "").strip().lower()
        if ext in ("length", "distance"):
            return "length"
        return "travel_time"

    def infer_avoid_highway(self, avoid_raw: list, instruction: str) -> list:
        valid = {"motorway", "trunk", "primary", "secondary", "tertiary"}
        lower = instruction.lower()
        for hw in ("motorway", "trunk", "primary", "secondary", "tertiary"):
            if hw in lower:
                return [hw]

        if isinstance(avoid_raw, str) and avoid_raw.strip():
            avoid_raw = [avoid_raw]
        if isinstance(avoid_raw, list):
            for item in avoid_raw:
                token = (
                    str(item or "")
                    .strip()
                    .lower()
                    .replace(" roads", "")
                    .replace(" road", "")
                    .strip()
                )
                if token.endswith("s") and token[:-1] in valid:
                    token = token[:-1]
                if token in valid:
                    return [token]
        return ["primary"]

    def extract_budget_fallback(self, raw_budget: float, instruction: str) -> float:
        if raw_budget is not None:
            return float(raw_budget)
        match = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:-|\s)?minutes?", instruction.lower()
        )
        if match:
            return float(match.group(1))
        raise ValueError("Missing time budget for time_budget_reachability")

    async def resolve_poi_node(self, graph_id: str, poi_name: str) -> str:
        if not poi_name:
            raise ValueError("Empty POI name")
        lookup = await self.tools.poi2node(graph_id, poi_name, limit=1)
        nearest_nodes = lookup.get("nearest_nodes") or []
        if nearest_nodes:
            return str(nearest_nodes[0]["node_id"])
        poi_info = lookup.get("poi")
        if isinstance(poi_info, dict) and poi_info.get("nearest_node"):
            return str(poi_info["nearest_node"])
        raise ValueError(f"Could not resolve POI: {poi_name}")

    async def solve_shortest_path(
        self, graph_id: str, params: dict, instruction: str
    ) -> dict:
        start_node = await self.resolve_poi_node(graph_id, params.get("start_poi"))
        end_node = await self.resolve_poi_node(graph_id, params.get("end_poi"))
        optimize_by = self.infer_shortest_path_objective(
            instruction, params.get("optimize_by")
        )
        route = await self.tools.route_plan(
            graph_id, start_node, end_node, optimize_by=optimize_by
        )
        if route is None:
            raise ValueError(f"No route found between {start_node} and {end_node}")
        return {
            "node_sequence": [node["id"] for node in route["node_sequence"]],
            "total_length_m": route["total_length_m"],
            "total_travel_time_min": route["total_travel_time_min"],
            "total_cost": route["total_cost"],
            "optimized_by": optimize_by,
        }

    async def solve_waypoint_routing(self, graph_id: str, params: dict) -> dict:
        start_node = await self.resolve_poi_node(graph_id, params.get("start_poi"))
        waypoint_node = await self.resolve_poi_node(
            graph_id, params.get("waypoint_poi")
        )
        end_node = await self.resolve_poi_node(graph_id, params.get("end_poi"))

        leg1 = await self.tools.route_plan(
            graph_id, start_node, waypoint_node, optimize_by="travel_time"
        )
        leg2 = await self.tools.route_plan(
            graph_id, waypoint_node, end_node, optimize_by="travel_time"
        )
        if leg1 is None or leg2 is None:
            raise ValueError("No route found for waypoint journey")

        seq1 = [node["id"] for node in leg1["node_sequence"]]
        seq2 = [node["id"] for node in leg2["node_sequence"][1:]]
        return {
            "node_sequence": seq1 + seq2,
            "waypoint_nodes": [waypoint_node],
            "total_length_m": round(
                leg1["total_length_m"] + leg2["total_length_m"], 4
            ),
            "total_travel_time_min": round(
                leg1["total_travel_time_min"] + leg2["total_travel_time_min"], 6
            ),
            "total_cost": round(leg1["total_cost"] + leg2["total_cost"], 6),
        }

    async def solve_constrained_routing(
        self, graph_id: str, params: dict, instruction: str
    ) -> dict:
        start_node = await self.resolve_poi_node(graph_id, params.get("start_poi"))
        end_node = await self.resolve_poi_node(graph_id, params.get("end_poi"))
        avoid_list = self.infer_avoid_highway(
            params.get("avoid_highway"), instruction
        )

        route = await self.tools.route_plan(
            graph_id,
            start_node,
            end_node,
            optimize_by="travel_time",
            avoid_highway=avoid_list,
        )
        if route is None:
            raise ValueError(f"No constrained route found avoiding {avoid_list}")

        return {
            "node_sequence": [node["id"] for node in route["node_sequence"]],
            "total_length_m": route["total_length_m"],
            "total_travel_time_min": route["total_travel_time_min"],
            "total_cost": route["total_cost"],
            "constraint": {
                "type": "exclude_highway",
                "value": avoid_list[0],
            },
        }

    async def solve_nearest_poi(
        self, graph_id: str, params: dict, instruction: str
    ) -> dict:
        start_node = await self.resolve_poi_node(graph_id, params.get("start_poi"))
        raw_category = params.get("poi_category") or self.infer_category_fallback(
            instruction
        )
        category = self.normalize_category(raw_category)
        nearby = await self.tools.node2poi(graph_id, start_node, limit=10000)
        all_pois = nearby.get("nearest_pois") or []

        matching = [poi for poi in all_pois if self.matches_category(poi, category)]
        if not matching:
            raise ValueError(f"No POIs matching category '{category}' found")

        best_poi = None
        best_time = float("inf")
        checked = 0
        for poi in matching:
            geodesic_m = float(poi.get("distance_m") or 0.0)
            if best_poi is not None and geodesic_m > best_time * 2200.0 + 300.0:
                break
            if checked >= 120:
                break
            checked += 1

            target_node = str(poi.get("nearest_node") or "")
            if not target_node:
                lookup = await self.tools.poi2node(
                    graph_id, poi["display_name"], limit=1
                )
                nodes = lookup.get("nearest_nodes") or []
                if not nodes:
                    continue
                target_node = str(nodes[0]["node_id"])

            route = await self.tools.route_plan(
                graph_id, start_node, target_node, optimize_by="travel_time"
            )
            if route is None:
                continue
            travel_time = float(route["total_travel_time_min"])
            if travel_time < best_time:
                best_time = travel_time
                best_poi = {
                    "poi_display_name": poi["display_name"],
                    "nearest_node": target_node,
                    "distance_m": route["total_length_m"],
                    "category_key": poi["category_key"],
                    "category_value": poi["category_value"],
                    "travel_time_min": travel_time,
                    "optimized_by": "travel_time",
                    "poi_osm_type": poi["osm_type"],
                    "poi_osm_id": poi["osm_id"],
                }

        if best_poi is None:
            raise ValueError(
                f"No reachable '{category}' found near {params.get('start_poi')}"
            )
        return best_poi

    async def solve_time_budget_reachability(
        self, graph_id: str, params: dict, instruction: str
    ) -> dict:
        start_node = await self.resolve_poi_node(graph_id, params.get("start_poi"))
        raw_category = params.get("poi_category") or self.infer_category_fallback(
            instruction
        )
        category = self.normalize_category(raw_category)
        budget_min = self.extract_budget_fallback(
            params.get("budget_min"), instruction
        )

        nearby = await self.tools.node2poi(graph_id, start_node, limit=10000)
        all_pois = nearby.get("nearest_pois") or []

        max_geodesic_m = budget_min * 2200.0 + 300.0
        candidates = [
            poi
            for poi in all_pois
            if float(poi.get("distance_m") or 0.0) <= max_geodesic_m
            and self.matches_category(poi, category)
        ]

        reachable = []
        seen_ids = set()
        for poi in candidates:
            osm_key = (str(poi.get("osm_type") or ""), str(poi.get("osm_id") or ""))
            if osm_key in seen_ids:
                continue
            seen_ids.add(osm_key)

            target_node = str(poi.get("nearest_node") or "")
            if not target_node:
                lookup = await self.tools.poi2node(
                    graph_id, poi["display_name"], limit=1
                )
                nodes = lookup.get("nearest_nodes") or []
                if not nodes:
                    continue
                target_node = str(nodes[0]["node_id"])

            route = await self.tools.route_plan(
                graph_id, start_node, target_node, optimize_by="travel_time"
            )
            if route is not None and float(route["total_travel_time_min"]) <= budget_min:
                reachable.append(
                    {
                        "poi_display_name": poi["display_name"],
                        "nearest_node": target_node,
                        "travel_time_min": route["total_travel_time_min"],
                        "poi_osm_type": poi["osm_type"],
                        "poi_osm_id": poi["osm_id"],
                    }
                )

        reachable_sorted = sorted(
            reachable, key=lambda item: item["travel_time_min"]
        )
        return {
            "budget_min": budget_min,
            "poi_category": category,
            "reachable_pois": reachable_sorted,
            "count": len(reachable_sorted),
        }

    async def __call__(self, problem: str):
        problem_data = json.loads(problem)
        graph_id = str(problem_data["graph_id"])
        instruction = str(problem_data["instruction"])

        user_input = f"Graph ID: {graph_id}\nInstruction: {instruction}"
        raw_response = await self.llm.custom(
            user_input, instruction=self.prompts.SYSTEM_PROMPT
        )

        try:
            params = self.parse_json_response(raw_response)
        except ValueError:
            repair_input = (
                f"Original instruction: {instruction}\n"
                f"Previous invalid output: {raw_response[:500]}"
            )
            repaired = await self.llm.custom(
                repair_input, instruction=self.prompts.REPAIR_JSON_PROMPT
            )
            params = self.parse_json_response(repaired)

        task_type = self.normalize_task_type(params.get("task_type"))

        if task_type == "nearest_poi_search":
            result = await self.solve_nearest_poi(graph_id, params, instruction)
        elif task_type == "time_budget_reachability":
            result = await self.solve_time_budget_reachability(
                graph_id, params, instruction
            )
        elif task_type == "constrained_routing":
            result = await self.solve_constrained_routing(
                graph_id, params, instruction
            )
        elif task_type == "waypoint_routing":
            result = await self.solve_waypoint_routing(graph_id, params)
        else:
            result = await self.solve_shortest_path(graph_id, params, instruction)

        return json.dumps(result, ensure_ascii=False)
