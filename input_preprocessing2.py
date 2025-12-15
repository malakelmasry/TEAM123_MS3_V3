from huggingface_hub import InferenceClient
import os
import json
import re
from dotenv import load_dotenv
from langchain.llms.base import LLM
from typing import Optional, List, Any
from pydantic import Field
from neo4j import GraphDatabase


# ==============================
#  LOAD TOKENS
# ==============================

def load_config():
    config = {}
    with open("config.txt", "r") as f:
        for line in f:
            key, value = line.strip().split("=")
            config[key] = value
    return config

config = load_config()

URI = config["URI"]
USERNAME = config["USERNAME"]
PASSWORD = config["PASSWORD"]
driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")          # from .env
HF_TOKEN2 = config["HF_TOKEN"]           # from config.txt (backup)

# ✅ Use token from config (as in your working project)
client = InferenceClient(
    model="google/gemma-2-2b-it",
    token=HF_TOKEN2
)

# ==============================
#  ✅ LANGCHAIN WRAPPER FOR GEMMA
# ==============================

class GemmaLangChainWrapper(LLM):
    client: Any = Field(...)
    max_tokens: int = 256

    @property
    def _llm_type(self) -> str:
        return "gemma_hf_api"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        response = self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        return response.choices[0].message["content"]

# ✅ Instantiate the LangChain-wrapped Gemma
gemma_llm = GemmaLangChainWrapper(client=client)

# ==============================
#  AIRLINE INTENT LABELS
# ==============================

AIRLINE_INTENTS = {
    "route_insight": 
        "Questions about specific flight routes, flights operating between airports, multi-leg journeys, aircraft types used on routes, or flight popularity.",

    "delay_analysis": 
        "Questions about delays, including average delay times, delay patterns by route, or delays affecting specific passenger groups.",

    "satisfaction_analysis": 
        "Questions about passenger satisfaction metrics such as food ratings or service quality, typically segmented by class.",

    "airport_congestion": 
        "Questions about airport traffic volume, including busiest airports, inbound or outbound congestion levels.",

    "mileage_performance": 
        "Questions about distance traveled, miles flown, fleet performance in miles, or loyalty program levels influencing travel distance."
}

AIRLINE_ENTITY_SCHEMA = {
    "flight_number": "A flight identifier such as 123, UA432, or DL202.",
    "origin_station_code": "Three-letter airport code the flight departs from, such as JFK, LAX, ORD.",
    "destination_station_code": "Three-letter airport code the flight arrives at, such as LAX, DXB, CDG.",
    "record_locator": "Booking or reservation reference code.",
    "arrival_delay_minutes": "A delay value in minutes, such as 30, 120, etc.",
    "passenger_class": "Passenger cabin class such as Economy, Business, or First.",
    "number_of_legs": "Number of flight segments in the journey.",
    "loyalty_program_level": "Loyalty membership tier such as NBK, non-elite, premier silver, premier gold, premier platinum, or premier 1k.",
    "generation": "Passenger age group restrited to one of the following; Millennial, Gen X, Boomer.",
    "fleet_type_description": "Aircraft or fleet type description.",
    "actual_flown_miles": "Number of miles actually flown.",
    "food_satisfaction_score": "Food rating score (numerical).",
    "feedback_ID": "Unique feedback identifier."
}

# ==============================
#  ✅ LLM INTENT CLASSIFIER (LANGCHAIN)
# ==============================

def classify_intent_llm(user_query: str) -> str:
    intent_guidelines = "\n".join(
        [f"- {intent}: {desc}" for intent, desc in AIRLINE_INTENTS.items()]
    )

    prompt = f"""
You are an airline analytics assistant.

Your task is to classify ONLY the intent of the user's question based on the guidelines below.

INTENT GUIDELINES:
{intent_guidelines}

IMPORTANT RULES:
- Choose exactly ONE intent.
- Return ONLY the intent label.
- Do NOT explain your choice.
- Do NOT return multiple labels.
- Use "general_insight" only if none of the others clearly apply.

User Question:
"{user_query}"
"""

    raw_output = gemma_llm(prompt).strip().lower()

    print("🔍 Raw LLM Output:", raw_output)

    if raw_output not in AIRLINE_INTENTS:
        return "general_insight"

    return raw_output

def extract_entities_llm(user_query: str) -> dict:
    entity_guidelines = "\n".join(
        [f"- {k}: {v}" for k, v in AIRLINE_ENTITY_SCHEMA.items()]
    )

    prompt = f"""
You are an airline information extraction assistant.

Your task is to extract ONLY the entities that appear in the user question and match the schema below.

ENTITY SCHEMA:
{entity_guidelines}

EXTRACTION RULES:
- Return a valid JSON object.
- Use the EXACT entity keys from the schema.
- If an entity is NOT mentioned, return it as null.
- If the question contains:
   • "from XXX" → origin_station_code = XXX
   • "to XXX" → destination_station_code = XXX
- Airport codes are ALWAYS 3 capital letters (example: LAX, JFK, ORD).
- Do NOT infer missing values.
- Do NOT add explanation.
- Do NOT return text outside the JSON object.

User Question:
"{user_query}"
"""

    raw_output = gemma_llm(prompt).strip()

    print("🔍 Raw Entity Output:", raw_output)

    # ✅ CLEAN CODE BLOCKS if present
    cleaned_output = re.sub(r"```(?:json|python)?|```", "", raw_output).strip()

    try:
        extracted_entities = json.loads(cleaned_output)
    except json.JSONDecodeError:
        print("⚠️ JSON parsing failed — returning empty schema.")
        extracted_entities = {key: None for key in AIRLINE_ENTITY_SCHEMA}
    
    query_lower = user_query.lower()

    if "economy" in query_lower:
        extracted_entities["passenger_class"] = "Economy"

    elif "business" in query_lower:
        extracted_entities["passenger_class"] = "Business"

    elif "first" in query_lower:
        extracted_entities["passenger_class"] = "First"

    return extracted_entities


# ==============================
#  USER INPUT LOOP
# ==============================

# def main():
#     print("\n✈️ Airline Graph-RAG Assistant (Gemma + LangChain)")
#     print("Type 'exit' to quit.\n")

#     while True:
#         user_query = input("Ask your airline question: ")

#         if user_query.lower() == "exit":
#             print("Goodbye!")
#             break

#         detected_intent = classify_intent_llm(user_query)

#         print("\n✅ Detected Intent:", detected_intent)
#         print("-" * 50)


def load_queries():
    queries = {}
    current_title = None
    current_query_lines = []

    with open("queries.txt", "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()

            if stripped.startswith("# Query"):
                if current_title and current_query_lines:
                    queries[current_title] = "\n".join(current_query_lines)
                current_title = stripped.lstrip("# ").strip()
                current_query_lines = []
            else:
                if stripped != "":
                    current_query_lines.append(line.rstrip())

        if current_title and current_query_lines:
            queries[current_title] = "\n".join(current_query_lines)

    return queries

QUERIES = load_queries()

INTENT_TO_QUERIES = {

    # ------------------------------------------------------
    # 1. ROUTE INSIGHT (routes, flights between airports, multi-leg, popularity)
    # ------------------------------------------------------
    "route_insight": [
        "Query P11 Route analysis: flights by route",
        "Query P1b Route flight count",
        # "Query P9 Complex multi-leg flights by route",
        "Query P10 Route insight: most common aircraft type by route",
        "Query P8 Route insight: most common number of legs by route",

        # Fallbacks (route / traffic / popularity)
        # "Query 1",     # busiest routes (origin–destination)
        # "Query 2",     # most reviewed flights
        # "Query 3",     # multi-leg flights by generation
        # "Query 15"     # worst punctuality routes
    ],

    # ------------------------------------------------------
    # 2. DELAY ANALYSIS (delays by route, class, generation)
    # ------------------------------------------------------
    "delay_analysis": [
        "Query P2 Delay analysis: average delays by route",
        "Query P7 Demographic analysis: delay by generation",

        # Fallbacks (general delay behavior)
        # "Query 4",     # avg delay per flight
        # "Query 6",     # avg delay by class
        # "Query 10",    # delay by aircraft/fleet
        # "Query 12",    # delay by generation
        # "Query 14",    # severe delays globally
        # "Query 15"     # avg delays by route (upper bound) 
    ],

    # ------------------------------------------------------
    # 3. SATISFACTION ANALYSIS (food ratings & experience)
    # ------------------------------------------------------
    "satisfaction_analysis": [
        "Query P3 Satisfaction analysis: food by class",

        # Fallbacks
        # "Query 7",     # food satisfaction by class
        # "Query 11",    # food satisfaction by aircraft
        # "Query 13"     # food satisfaction by generation
    ],

    # ------------------------------------------------------
    # 4. AIRPORT CONGESTION (busiest inbound/outbound airports)
    # ------------------------------------------------------
    "airport_congestion": [
        "Query P4 Airport congestion: inbound traffic for a specific airport",

        # Fallbacks
        # "Query 8",     # busiest departure airports
        # "Query 9"      # busiest arrival airports
    ],

    # ------------------------------------------------------
    # 5. MILEAGE PERFORMANCE (fleet miles, loyalty miles)
    # ------------------------------------------------------
    "mileage_performance": [
        "Query P5 Aircraft performance: average miles by fleet",
        "Query P6 Loyalty analysis: miles by loyalty level",

        # Fallbacks
        # "Query 5",     # avg miles by loyalty (global)
        # "Query 10"     # delay by fleet (related to performance)
    ]
}

def execute_cypher(intent, entities):
    query_titles = INTENT_TO_QUERIES.get(intent)

    if not query_titles:
        print("⚠️ No Cypher queries mapped for this intent.")
        return {}

    all_results = {}

    with driver.session() as session:
        for title in query_titles:
            query = QUERIES.get(title)

            if not query:
                print(f"⚠️ {title} not found in queries.txt")
                continue

            # 🔍 1) Find all $parameters used in this query
            param_names = set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", query))

            # 🎯 2) Build params dict: include ALL of them, even if value is None
            params = {name: entities.get(name) for name in param_names}

            try:
                if param_names:
                    print(f"▶ Running {title} with parameters: {params}")
                    result = session.run(query, params)
                else:
                    print(f"▶ Running {title} without parameters")
                    result = session.run(query)

                records = [dict(r) for r in result]
                all_results[title] = records

            except Exception as e:
                print(f"⚠️ Failed executing {title}: {e}")
                all_results[title] = []

    return all_results



# def main():
#     print("\n✈️ Airline Graph-RAG Assistant (Intent + Entity Extraction)")
#     print("Type 'exit' to quit.\n")

#     while True:
#         user_query = input("Ask your airline question: ")

#         if user_query.lower() == "exit":
#             print("Goodbye!")
#             break

#         detected_intent = classify_intent_llm(user_query)
#         extracted_entities = extract_entities_llm(user_query)

#         print("\n✅ Detected Intent:", detected_intent)
#         print("✅ Extracted Entities:")
#         for k, v in extracted_entities.items():
#             print(f"   {k} → {v}")

#         print("-" * 50)

def main():
    print("\n✈️ Airline Graph-RAG Assistant (FULL BASELINE)")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("Ask your airline question: ")

        if user_query.lower() == "exit":
            print("Goodbye!")
            break

        # ✅ 1. INTENT CLASSIFICATION
        detected_intent = classify_intent_llm(user_query)
        print("\n✅ Detected Intent:", detected_intent)

        # ✅ 2. ENTITY EXTRACTION
        extracted_entities = extract_entities_llm(user_query)
        print("✅ Extracted Entities:", extracted_entities)

        # ✅ 3. BASELINE KG RETRIEVAL (ENTITY-AWARE)
        cypher_results = execute_cypher(detected_intent, extracted_entities)

        print("\n✅ Cypher Results:")
        for query_name, records in cypher_results.items():
            print(f"\n--- Results from {query_name} ---")
            if not records:
                print("No results found.")
            else:
                for record in records:
                    print(record)

        print("-" * 60)

# # # ==============================
# #  RUN
# # ==============================

if __name__ == "__main__":
    main()
