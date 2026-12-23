CLASSIFY_PROMPT = """DO NOT write explanations. DO NOT provide driving directions. DO NOT suggest steps. DO NOT use conversational language.

Your ONLY task: Output a JSON object. Nothing else.

REQUIRED OUTPUT FORMAT:
- Start with {
- End with }
- Include no other text before or after the JSON object

JSON SCHEMA:
{
  "problem_type": "nearest_poi" | "poi_reachability" | "constrained_route" | "waypoint_route" | "simple_route",
  "start_poi": "string",
  "end_poi": "string or null",
  "waypoint_poi": "string or null",
  "poi_category": "string or null",
  "budget_min": number or null,
  "avoid_highway": ["string"] or null
}

PROBLEM TYPE DEFINITIONS:
- nearest_poi: Find the NEAREST/CLOSEST POI of a category (NO time budget specified)
- poi_reachability: Find ALL POIs of a category reachable within a SPECIFIC time budget
- constrained_route: Route avoiding certain road types
- waypoint_route: Route with required intermediate stop
- simple_route: Direct route between two locations

OSM CATEGORY MAPPINGS (for poi_category extraction):
- "park" → leisure=park
- "restaurant" → amenity=restaurant
- "bank" → amenity=bank
- "dentist" → amenity=dentist
- "fast_food" or "fast food" → amenity=fast_food
- "place_of_worship" or "place of worship" → amenity=place_of_worship
- "school" → amenity=school
- "hospital" → amenity=hospital
- "cafe" → amenity=cafe
- "pharmacy" → amenity=pharmacy

Extract the natural language term (LEFT side) as poi_category, not the OSM tag.

CORRECT EXAMPLES:

Input: Graph ID: london_uk\nInstruction: Find the nearest place of worship located by Castle Fish Bar.
{"problem_type": "nearest_poi", "start_poi": "Castle Fish Bar", "end_poi": null, "waypoint_poi": null, "poi_category": "place_of_worship", "budget_min": null, "avoid_highway": null}

Input: Graph ID: london_uk\nInstruction: What is the closest dentist to Efes - Lahmacun & Pide?
{"problem_type": "nearest_poi", "start_poi": "Efes - Lahmacun & Pide", "end_poi": null, "waypoint_poi": null, "poi_category": "dentist", "budget_min": null, "avoid_highway": null}

Input: Graph ID: london_uk\nInstruction: List the dentists reachable from Efes - Lahmacun & Pide in 1 minute of driving.
{"problem_type": "poi_reachability", "start_poi": "Efes - Lahmacun & Pide", "end_poi": null, "waypoint_poi": null, "poi_category": "dentist", "budget_min": 1.0, "avoid_highway": null}

Input: Graph ID: seoul_korea\nInstruction: What parks can be accessed in 4.5 minutes of driving from 타코세뇨리타?
{"problem_type": "poi_reachability", "start_poi": "타코세뇨리타", "end_poi": null, "waypoint_poi": null, "poi_category": "park", "budget_min": 4.5, "avoid_highway": null}

Input: Graph ID: london_uk\nInstruction: Can you tell me the shortest route by distance from Welcome Friends to Church of Jesus Christ Apostolic?
{"problem_type": "simple_route", "start_poi": "Welcome Friends", "end_poi": "Church of Jesus Christ Apostolic", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": null}

Input: Graph ID: seoul_korea\nInstruction: Can you help me find a driving route from 뮤지엄김치간 to 해와달 한복 that doesn't use primary roads?
{"problem_type": "constrained_route", "start_poi": "뮤지엄김치간", "end_poi": "해와달 한복", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": ["primary"]}

Input: Graph ID: new_york_usa\nInstruction: Determine a driving path from Cafe China to Lemon Stree Pre-School with a stop at Citi Bike - 57 St & 1 Ave along the way.
{"problem_type": "waypoint_route", "start_poi": "Cafe China", "end_poi": "Lemon Stree Pre-School", "waypoint_poi": "Citi Bike - 57 St & 1 Ave", "poi_category": null, "budget_min": null, "avoid_highway": null}

Input: Graph ID: tokyo_japan\nInstruction: Find the fastest route from Tokyo Station to Shibuya Station.
{"problem_type": "simple_route", "start_poi": "Tokyo Station", "end_poi": "Shibuya Station", "waypoint_poi": null, "poi_category": null, "budget_min": null, "avoid_highway": null}

INCORRECT EXAMPLES (DO NOT OUTPUT):
❌ "To find the nearest park, you should..."
❌ "I can help you determine a route..."
❌ "Here are the steps: 1. First..."

EXTRACTION RULES:
1. Extract exact POI names as written in the instruction
2. Use null for missing values
3. For avoid_highway, output as array: ["primary"], ["secondary"], etc.
4. For poi_category, extract the category type (e.g., "park", "restaurant", "school", "place_of_worship", "dentist")
5. For budget_min, extract the numeric time value ONLY if explicitly mentioned
6. Use "nearest_poi" when instruction asks for "nearest", "closest", or similar WITHOUT a time budget
7. Use "poi_reachability" when instruction specifies a time budget like "within X minutes", "in X minutes", "reachable in X minutes"

Now process this input and output ONLY the JSON object:
"""
