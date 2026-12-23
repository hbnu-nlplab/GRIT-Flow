import json
import re

class Workflow:
    def __init__(self, llm, tools, prompts):
        self.llm = llm
        self.tools = tools
        self.prompts = prompts

    def extract_json(self, raw_text: str) -> dict:
        text = str(raw_text or "").strip()
        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()

        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj

        raise ValueError(f"Unparseable LLM JSON output: {text[:200]}")

    def canonical_category(self, raw_category: str) -> str:
        token = str(raw_category or "").strip().lower()
        token = re.sub(r"[^a-z0-9]+", "_", token).strip("_")
        mapping = {
            "park": "park",
            "parks": "park",
            "restaurant": "restaurant",
            "restaurants": "restaurant",
            "fast_food": "fast_food",
            "fast_food_restaurant": "fast_food",
            "fast_food_restaurants": "fast_food",
            "fast_food_place": "fast_food",
            "cafe": "cafe",
            "cafes": "cafe",
            "coffee_shop": "cafe",
            "coffee_shops": "cafe",
            "bar": "bar",
            "bars": "bar",
            "pub": "pub",
            "pubs": "pub",
            "bank": "bank",
            "banks": "bank",
            "pharmacy": "pharmacy",
            "pharmacies": "pharmacy",
            "chemist": "pharmacy",
            "drugstore": "pharmacy",
            "dentist": "dentist",
            "dentists": "dentist",
            "dental_clinic": "dentist",
            "doctor": "doctors",
            "doctors": "doctors",
            "doctor_s": "doctors",
            "doctor_office": "doctors",
            "doctors_office": "doctors",
            "clinic": "doctors",
            "physician": "doctors",
            "school": "school",
            "schools": "school",
            "place_of_worship": "place_of_worship",
            "places_of_worship": "place_of_worship",
            "worship": "place_of_worship",
            "church": "place_of_worship",
            "hotel": "hotel",
            "hotels": "hotel",
            "supermarket": "supermarket",
            "supermarkets": "supermarket",
            "grocery_store": "supermarket",
            "convenience": "convenience",
            "convenience_store": "convenience",
            "convenience_stores": "convenience",
        }
        return mapping.get(token, token)

    def fallback_category(self, instruction: str) -> str:
        lower = instruction.lower()
        cues = [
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
        for cue, value in cues:
            if cue in lower:
                return value
        return ""

    def match_osm_poi(self, poi: dict, target_category: str) -> bool:
        target = self.canonical_category(target_category)
        key = str(poi.get("category_key") or "").lower().strip()
        val = str(poi.get("category_value") or "").lower().strip()

        expected = {
            "park": ("leisure", "park"),
            "restaurant": ("amenity", "restaurant"),
            "fast_food": ("amenity", "fast_food"),
            "cafe": ("amenity", "cafe"),
            "bar": ("amenity", "bar"),
            "pub": ("amenity", "pub"),
            "bank": ("amenity", "bank"),
            "pharmacy": ("amenity", "pharmacy"),
            "dentist": ("amenity", "dentist"),
            "doctors": ("amenity", "doctors"),
            "school": ("amenity", "school"),
            "place_of_worship": ("amenity", "place_of_worship"),
            "hotel": ("tourism", "hotel"),
            "supermarket": ("shop", "supermarket"),
            "convenience": ("shop", "convenience"),
        }
        if target in expected:
            exp_key, exp_val = expected[target]
            return key == exp_key and val == exp_val
        return val == target or val == target.rstrip("s")

    def detect_objective(self, instruction: str, hint: str) -> str:
        lower = instruction.lower()
        if (
            "shortest time" in lower
            or "least time" in lower
            or "minimum time" in lower
            or "fastest" in lower
            or "quickest" in lower
        ):
            return "travel_time"
        if "distance" in lower and (
            "shortest" in lower
            or "minimum" in lower
            or "least" in lower
            or "by distance" in lower
        ):
            return "length"
        if str(hint or "").strip().lower() in ("length", "distance"):
            return "length"
        return "travel_time"

    def detect_avoid_highways(self, raw_avoid: list, instruction: str) -> list:
        allowed = {"primary", "trunk", "motorway", "secondary", "tertiary"}
        lower = instruction.lower()
        for hw in ("motorway", "trunk", "primary", "secondary", "tertiary"):
            if hw in lower:
                return [hw]

        if isinstance(raw_avoid, str) and raw_avoid.strip():
            raw_avoid = [raw_avoid]
        if isinstance(raw_avoid, list):
            for entry in raw_avoid:
                norm = str(entry or "").strip().lower()
                norm = norm.replace(" roads", "").replace(" road", "").strip()
                if norm.endswith("s") and norm[:-1] in allowed:
                    norm = norm[:-1]
                if norm in allowed:
                    return [norm]
        return ["primary"]

    def validate_params(self, params: dict) -> list:
        task_type = str(params.get("type") or "").strip().lower()
        requirements = {
            "nearest_poi_search": ["start_poi", "poi_category"],
            "time_budget_reachability": ["start_poi", "poi_category", "budget_min"],
            "constrained_routing": ["start_poi", "end_poi"],
            "waypoint_routing": ["start_poi", "waypoint_poi", "end_poi"],
            "shortest_path": ["start_poi", "end_poi"],
        }
        if task_type not in requirements:
            return ["type"]
        return [
            field
            for field in requirements[task_type]
            if params.get(field) in (None, "")
        ]

    async def lookup_node(
        self, graph_id: str, poi_name: str, role: str, instruction: str
    ) -> str:
        candidate = str(poi_name or "").strip().strip("'\"")
        res = await self.tools.poi2node(graph_id, candidate, limit=1)
        nodes = res.get("nearest_nodes") or []
        if nodes:
            return str(nodes[0]["node_id"])
        poi_meta = res.get("poi")
        if isinstance(poi_meta, dict) and poi_meta.get("nearest_node"):
            return str(poi_meta["nearest_node"])

        if candidate.lower().startswith("the "):
            trimmed = candidate[4:].strip()
            res2 = await self.tools.poi2node(graph_id, trimmed, limit=1)
            nodes2 = res2.get("nearest_nodes") or []
            if nodes2:
                return str(nodes2[0]["node_id"])

        retry_input = (
            f"Role: {role}\nFailed POI name: {candidate}\nInstruction: {instruction}"
        )
        fixed = await self.llm.custom(
            retry_input, instruction=self.prompts.POI_RETRY_PROMPT
        )
        fixed_name = str(fixed or "").strip().strip("'\"")
        if fixed_name and fixed_name != candidate:
            res3 = await self.tools.poi2node(graph_id, fixed_name, limit=1)
            nodes3 = res3.get("nearest_nodes") or []
            if nodes3:
                return str(nodes3[0]["node_id"])

        raise ValueError(f"POI not found in {graph_id}: {candidate}")

    async def __call__(self, problem: str):
        data = json.loads(problem)
        graph_id = str(data["graph_id"])
        instruction = str(data["instruction"])

        prompt_body = f"Graph ID: {graph_id}\nInstruction: {instruction}"
        raw = await self.llm.custom(
            prompt_body, instruction=self.prompts.EXTRACTION_PROMPT
        )

        params = None
        missing = ["type"]
        try:
            params = self.extract_json(raw)
            missing = self.validate_params(params)
        except ValueError:
            params = None

        if params is None or missing:
            retry_body = (
                f"Graph ID: {graph_id}\nInstruction: {instruction}\n"
                f"Missing or invalid fields: {missing}"
            )
            retry_raw = await self.llm.custom(
                retry_body, instruction=self.prompts.FALLBACK_EXTRACT_PROMPT
            )
            params = self.extract_json(retry_raw)
            missing = self.validate_params(params)

        task_type = str(params.get("type") or "shortest_path").strip().lower()

        if task_type in ("nearest_poi_search", "time_budget_reachability") and not params.get("poi_category"):
            recovered = self.fallback_category(instruction)
            if recovered:
                params["poi_category"] = recovered
                missing = self.validate_params(params)

        if task_type == "time_budget_reachability" and params.get("budget_min") is None:
            m = re.search(
                r"(\d+(?:\.\d+)?)\s*(?:-|\s)?minutes?", instruction.lower()
            )
            if m:
                params["budget_min"] = float(m.group(1))
                missing = self.validate_params(params)

        if missing:
            raise ValueError(f"Missing required fields for {task_type}: {missing}")

        if task_type == "nearest_poi_search":
            start_node = await self.lookup_node(
                graph_id, params["start_poi"], "start_poi", instruction
            )
            category = self.canonical_category(params["poi_category"])
            nearby = await self.tools.node2poi(graph_id, start_node, limit=10000)
            matched = [
                poi
                for poi in (nearby.get("nearest_pois") or [])
                if self.match_osm_poi(poi, category)
            ]
            if not matched:
                raise ValueError(f"No {category} found near {params['start_poi']}")

            best = None
            min_time = float("inf")
            checked = 0
            for poi in matched:
                geodesic_m = float(poi.get("distance_m") or 0.0)
                if best is not None and geodesic_m > min_time * 2200.0 + 300.0:
                    break
                if checked >= 120:
                    break
                checked += 1

                target_node = str(poi.get("nearest_node") or "")
                if not target_node:
                    continue
                route = await self.tools.route_plan(
                    graph_id, start_node, target_node, optimize_by="travel_time"
                )
                if route is None:
                    continue
                t_min = float(route["total_travel_time_min"])
                if t_min < min_time:
                    min_time = t_min
                    best = {
                        "poi_display_name": poi["display_name"],
                        "nearest_node": target_node,
                        "distance_m": route["total_length_m"],
                        "category_key": poi["category_key"],
                        "category_value": poi["category_value"],
                        "travel_time_min": t_min,
                        "optimized_by": "travel_time",
                        "poi_osm_type": poi["osm_type"],
                        "poi_osm_id": poi["osm_id"],
                    }

            if best is None:
                raise ValueError(
                    f"No reachable {category} from {params['start_poi']}"
                )
            result = best

        elif task_type == "time_budget_reachability":
            start_node = await self.lookup_node(
                graph_id, params["start_poi"], "start_poi", instruction
            )
            category = self.canonical_category(params["poi_category"])
            budget_min = float(params["budget_min"])

            nearby = await self.tools.node2poi(graph_id, start_node, limit=10000)
            radius_m = budget_min * 2200.0 + 300.0
            matched = [
                poi
                for poi in (nearby.get("nearest_pois") or [])
                if float(poi.get("distance_m") or 0.0) <= radius_m
                and self.match_osm_poi(poi, category)
            ]

            reachable = []
            seen = set()
            for poi in matched:
                identity = (
                    str(poi.get("osm_type") or ""),
                    str(poi.get("osm_id") or ""),
                )
                if identity in seen:
                    continue
                seen.add(identity)

                target_node = str(poi.get("nearest_node") or "")
                if not target_node:
                    continue
                route = await self.tools.route_plan(
                    graph_id, start_node, target_node, optimize_by="travel_time"
                )
                if (
                    route is not None
                    and float(route["total_travel_time_min"]) <= budget_min
                ):
                    reachable.append(
                        {
                            "poi_display_name": poi["display_name"],
                            "nearest_node": target_node,
                            "travel_time_min": route["total_travel_time_min"],
                            "poi_osm_type": poi["osm_type"],
                            "poi_osm_id": poi["osm_id"],
                        }
                    )

            result = {
                "budget_min": budget_min,
                "poi_category": category,
                "reachable_pois": sorted(
                    reachable, key=lambda item: item["travel_time_min"]
                ),
                "count": len(reachable),
            }

        elif task_type == "constrained_routing":
            start_node = await self.lookup_node(
                graph_id, params["start_poi"], "start_poi", instruction
            )
            end_node = await self.lookup_node(
                graph_id, params["end_poi"], "end_poi", instruction
            )
            avoid_hw = self.detect_avoid_highways(
                params.get("avoid_highway"), instruction
            )

            route = await self.tools.route_plan(
                graph_id,
                start_node,
                end_node,
                optimize_by="travel_time",
                avoid_highway=avoid_hw,
            )
            if route is None:
                raise ValueError(
                    f"No route between {start_node} and {end_node} avoiding {avoid_hw}"
                )

            result = {
                "node_sequence": [node["id"] for node in route["node_sequence"]],
                "total_length_m": route["total_length_m"],
                "total_travel_time_min": route["total_travel_time_min"],
                "total_cost": route["total_cost"],
                "constraint": {
                    "type": "exclude_highway",
                    "value": avoid_hw[0],
                },
            }

        elif task_type == "waypoint_routing":
            start_node = await self.lookup_node(
                graph_id, params["start_poi"], "start_poi", instruction
            )
            waypoint_node = await self.lookup_node(
                graph_id, params["waypoint_poi"], "waypoint_poi", instruction
            )
            end_node = await self.lookup_node(
                graph_id, params["end_poi"], "end_poi", instruction
            )

            part1 = await self.tools.route_plan(
                graph_id, start_node, waypoint_node, optimize_by="travel_time"
            )
            part2 = await self.tools.route_plan(
                graph_id, waypoint_node, end_node, optimize_by="travel_time"
            )
            if part1 is None or part2 is None:
                raise ValueError("No route found through waypoint")

            combined_nodes = [node["id"] for node in part1["node_sequence"]] + [
                node["id"] for node in part2["node_sequence"][1:]
            ]
            result = {
                "node_sequence": combined_nodes,
                "waypoint_nodes": [waypoint_node],
                "total_length_m": round(
                    part1["total_length_m"] + part2["total_length_m"], 4
                ),
                "total_travel_time_min": round(
                    part1["total_travel_time_min"]
                    + part2["total_travel_time_min"],
                    6,
                ),
                "total_cost": round(part1["total_cost"] + part2["total_cost"], 6),
            }

        else:
            start_node = await self.lookup_node(
                graph_id, params["start_poi"], "start_poi", instruction
            )
            end_node = await self.lookup_node(
                graph_id, params["end_poi"], "end_poi", instruction
            )
            optimize_by = self.detect_objective(
                instruction, params.get("optimize_by")
            )

            route = await self.tools.route_plan(
                graph_id, start_node, end_node, optimize_by=optimize_by
            )
            if route is None:
                raise ValueError(
                    f"No route found between {start_node} and {end_node}"
                )

            result = {
                "node_sequence": [node["id"] for node in route["node_sequence"]],
                "total_length_m": route["total_length_m"],
                "total_travel_time_min": route["total_travel_time_min"],
                "total_cost": route["total_cost"],
                "optimized_by": optimize_by,
            }

        return json.dumps(result, ensure_ascii=False)
