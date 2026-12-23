EXTRACTION_PROMPT = """Return ONLY a single JSON object. Do not write prose, explanations, or step-by-step directions.

SCHEMA:
{
  "type": "shortest_path" | "waypoint_routing" | "constrained_routing" | "nearest_poi_search" | "time_budget_reachability",
  "start_poi": "string",
  "end_poi": "string or null",
  "waypoint_poi": "string or null",
  "poi_category": "string or null",
  "budget_min": number or null,
  "avoid_highway": ["string"] or null,
  "optimize_by": "travel_time" | "length"
}

DECISION RULES:
- Use "time_budget_reachability" whenever the instruction gives a driving time limit (e.g., "within 2 minutes", "in 4.5 minutes", "drive of 3 minutes").
- Use "nearest_poi_search" when asking for the closest/nearest POI of a category with NO time limit.
- Use "waypoint_routing" when the route must stop at or pass through an intermediate POI (waypoint_poi).
- Use "constrained_routing" when avoiding/excluding a road class; set avoid_highway to a single class such as ["primary"], ["trunk"], or ["motorway"].
- Use "shortest_path" for direct point-to-point routing.
- Set optimize_by to "length" ONLY for shortest/minimum/least distance; use "travel_time" for fastest, quickest, shortest time, or unspecified objective.
- Preserve exact POI names from the instruction (including symbols and Korean/Japanese text).
- Normalize poi_category to: "park", "restaurant", "fast_food", "cafe", "bar", "pub", "bank", "pharmacy", "dentist", "doctors", "school", "place_of_worship", "hotel", "supermarket", "convenience".

EXAMPLES:

Input: Graph ID: london_large
Instruction: What is the shortest route by distance from 101 to Fridge Centre?
{"type": "shortest_path", "start_poi": "101", "end_poi": "Fridge Centre", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": null, "optimize_by": "length"}

Input: Graph ID: london_large
Instruction: How can I drive from Swift Borough to Danilo Hair in the least time?
{"type": "shortest_path", "start_poi": "Swift Borough", "end_poi": "Danilo Hair", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Determine a driving path that goes from Parish Wines to Fashion & Glamour, making sure to stop at AHK first.
{"type": "waypoint_routing", "start_poi": "Parish Wines", "end_poi": "Fashion & Glamour", "waypoint_poi": "AHK", "poi_category": null, "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Determine a driving route from Eat Viet to Drycleaners and tailors that circumvents trunk roads.
{"type": "constrained_routing", "start_poi": "Eat Viet", "end_poi": "Drycleaners and tailors", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": ["trunk"], "optimize_by": "travel_time"}

Input: Graph ID: new_york_large
Instruction: Get me from Brookvin to L & Q 99 Cents while bypassing motorways.
{"type": "constrained_routing", "start_poi": "Brookvin", "end_poi": "L & Q 99 Cents", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": ["motorway"], "optimize_by": "travel_time"}

Input: Graph ID: seoul_large
Instruction: Can you help me find a driving route from 뮤지엄김치간 to 해와달 한복 that doesn't use primary roads?
{"type": "constrained_routing", "start_poi": "뮤지엄김치간", "end_poi": "해와달 한복", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": ["primary"], "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Look for the nearest fast food restaurant to Bottle & Basket Newsagents.
{"type": "nearest_poi_search", "start_poi": "Bottle & Basket Newsagents", "end_poi": null, "waypoint_poi": null, "poi_category": "fast_food", "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Find the closest doctor with respect to Cafe Erol.
{"type": "nearest_poi_search", "start_poi": "Cafe Erol", "end_poi": null, "waypoint_poi": null, "poi_category": "doctors", "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Which convenience stores are available to me from Which? in just 1.5 minutes of driving?
{"type": "time_budget_reachability", "start_poi": "Which?", "end_poi": null, "waypoint_poi": null, "poi_category": "convenience", "budget_min": 1.5, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: List the parks reachable from Thomas Neale within a 2-minute drive.
{"type": "time_budget_reachability", "start_poi": "Thomas Neale", "end_poi": null, "waypoint_poi": null, "poi_category": "park", "budget_min": 2.0, "avoid_highway": null, "optimize_by": "travel_time"}

Output ONLY the JSON object for:
"""

FALLBACK_EXTRACT_PROMPT = """Your previous extraction had missing or invalid fields.
Re-read the instruction carefully and output ONLY one valid JSON object matching:
{"type": "shortest_path" | "waypoint_routing" | "constrained_routing" | "nearest_poi_search" | "time_budget_reachability", "start_poi": "string", "end_poi": "string or null", "waypoint_poi": "string or null", "poi_category": "string or null", "budget_min": number or null, "avoid_highway": ["string"] or null, "optimize_by": "travel_time" | "length"}

"""

POI_RETRY_PROMPT = """Extract ONLY the exact verbatim place name for the requested role from the instruction.
Return just the place name text with no quotes, labels, or extra words.

"""
