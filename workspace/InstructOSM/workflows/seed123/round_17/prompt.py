SYSTEM_PROMPT = """You are a strict semantic parser for OpenStreetMap road-network navigation tasks.
Output ONLY one valid JSON object. Do not include explanations, markdown prose, or driving directions.

JSON SCHEMA:
{
  "task_type": "shortest_path" | "waypoint_routing" | "constrained_routing" | "nearest_poi_search" | "time_budget_reachability",
  "start_poi": "string",
  "end_poi": "string or null",
  "waypoint_poi": "string or null",
  "poi_category": "string or null",
  "budget_min": number or null,
  "avoid_highway": ["string"] or null,
  "optimize_by": "travel_time" | "length"
}

TASK CLASSIFICATION RULES:
1. "waypoint_routing": Driving from start_poi to end_poi with an intermediate stop (waypoint_poi).
2. "constrained_routing": Driving from start_poi to end_poi while avoiding/excluding a road class (e.g., primary, trunk, motorway).
3. "nearest_poi_search": Finding the single nearest/closest POI of a category from start_poi with NO time budget.
4. "time_budget_reachability": Listing all POIs of a category reachable from start_poi within a numeric driving time budget (in minutes).
5. "shortest_path": Direct route from start_poi to end_poi with no waypoint and no road-avoidance constraint.

NORMALIZATION RULES:
- Copy POI names verbatim from the instruction (preserve punctuation, spaces, and non-English characters).
- Map poi_category to one of:
  "park", "restaurant", "fast_food", "cafe", "bar", "pub", "bank", "pharmacy",
  "dentist", "doctors", "school", "place_of_worship", "hotel", "supermarket", "convenience"
  (e.g., "doctor" -> "doctors", "convenience store" -> "convenience", "fast food restaurant" -> "fast_food", "place of worship" / "places of worship" -> "place_of_worship").
- Map avoid_highway to a single lowercase singular OSM highway name in a list: ["primary"], ["trunk"], ["motorway"], or ["secondary"].
- Set optimize_by to "length" ONLY when the instruction explicitly asks for shortest/minimum/least DISTANCE; otherwise set "travel_time" (including "shortest time", "least time", "fastest", "quickest").

EXAMPLES:

Input: Graph ID: london_large
Instruction: Locate the minimum-distance driving route from Downham Pound Plus to Eel Sushi Bar.
{"task_type": "shortest_path", "start_poi": "Downham Pound Plus", "end_poi": "Eel Sushi Bar", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": null, "optimize_by": "length"}

Input: Graph ID: london_large
Instruction: How can I get from Servite RC Primary School to London School of Science & Technology in the shortest time?
{"task_type": "shortest_path", "start_poi": "Servite RC Primary School", "end_poi": "London School of Science & Technology", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Determine a driving path from Cofforte Cafe to Brit Bazar, ensuring that Kingshield Pharmacy is visited prior to reaching the destination.
{"task_type": "waypoint_routing", "start_poi": "Cofforte Cafe", "end_poi": "Brit Bazar", "waypoint_poi": "Kingshield Pharmacy", "poi_category": null, "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Chart a path from Harington Charity Shop to Ocean Blue without using trunk roads.
{"task_type": "constrained_routing", "start_poi": "Harington Charity Shop", "end_poi": "Ocean Blue", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": ["trunk"], "optimize_by": "travel_time"}

Input: Graph ID: new_york_medium
Instruction: Please route me from Immaculate Conception Parochial School to Gumpton Coffee without utilizing motorways.
{"task_type": "constrained_routing", "start_poi": "Immaculate Conception Parochial School", "end_poi": "Gumpton Coffee", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": ["motorway"], "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Identify the closest doctor from Stratford Food & Wine.
{"task_type": "nearest_poi_search", "start_poi": "Stratford Food & Wine", "end_poi": null, "waypoint_poi": null, "poi_category": "doctors", "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: london_large
Instruction: Find the closest convenience store in relation to Rod Barton.
{"task_type": "nearest_poi_search", "start_poi": "Rod Barton", "end_poi": null, "waypoint_poi": null, "poi_category": "convenience", "budget_min": null, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: seoul_medium
Instruction: Which pharmacies can I access from 타코세뇨리타 if I drive for 4 minutes?
{"task_type": "time_budget_reachability", "start_poi": "타코세뇨리타", "end_poi": null, "waypoint_poi": null, "poi_category": "pharmacy", "budget_min": 4.0, "avoid_highway": null, "optimize_by": "travel_time"}

Input: Graph ID: tokyo_small
Instruction: From Happiness, list the places of worship that are accessible within 2.5 minutes of driving.
{"task_type": "time_budget_reachability", "start_poi": "Happiness", "end_poi": null, "waypoint_poi": null, "poi_category": "place_of_worship", "budget_min": 2.5, "avoid_highway": null, "optimize_by": "travel_time"}

Parse the following input and return ONLY the JSON object:
"""

REPAIR_JSON_PROMPT = """Convert the navigation instruction into a single valid JSON object with keys:
"task_type", "start_poi", "end_poi", "waypoint_poi", "poi_category", "budget_min", "avoid_highway", "optimize_by".
Output ONLY raw JSON starting with { and ending with }.

"""
