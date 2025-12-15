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
    "route_analysis": "Questions about flight routes between airports, including listing flights between two airports, finding routes by origin only or destination only, identifying busiest routes, worst-performing routes, and routes that require multiple legs or connections.",
    "delay_analysis": "Questions about arrival delays, late flights, average delays, or extreme delay outliers.",
    "satisfaction_analysis": "Questions about passenger satisfaction, especially food ratings and service quality.",
    "airport_congestion": "Questions about the busiest airports, most inbound flights, or most outbound traffic.",
    "aircraft_performance": "Questions about fleet types, aircraft models, and their performance in delays or comfort.",
    "loyalty_analysis": "Questions about loyalty program levels and how they relate to travel behavior or distance flown.",
    "demographic_analysis": "Questions about passenger generations, age groups, and how they behave or rate flights.",
    "flight_popularity": "Questions about the most reviewed, most popular, or most frequently taken flights.",
    "general_insight": "Any general airline analytics question that does not clearly match the above categories."
}

# AIRLINE_ENTITY_SCHEMA = {
#     "flight_number": "A flight identifier such as 123, UA432, or DL202.",
#     "origin_station_code": "Three-letter airport code the flight departs from, such as JFK, LAX, ORD.",
#     "destination_station_code": "Three-letter airport code the flight arrives at, such as DXB, CDG, FRA.",
#     "record_locator": "Booking or reservation reference code.",
#     "arrival_delay_minutes": "A delay value in minutes, such as 30, 120, etc.",
#     "passenger_class": "Passenger cabin class such as Economy, Business, or First.",
#     "number_of_legs": "Number of flight segments in the journey.",
#     "loyalty_program_level": "Membership tier such as Silver, Gold, Platinum.",
#     "generation": "Passenger age group such as Gen Z, Millennials, Gen X, Baby Boomers.",
#     "fleet_type_description": "Aircraft or fleet type description.",
#     "actual_flown_miles": "Number of miles actually flown.",
#     "food_satisfaction_score": "Food rating score (numerical).",
#     "feedback_ID": "Unique feedback identifier."
# }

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

# def extract_entities_llm(user_query: str) -> dict:
#     entity_guidelines = "\n".join(
#         [f"- {k}: {v}" for k, v in AIRLINE_ENTITY_SCHEMA.items()]
#     )

#     prompt = f"""
# You are an airline information extraction assistant.

# Your task is to extract ONLY the entities that appear in the user question and match the schema below.

# ENTITY SCHEMA:
# {entity_guidelines}

# EXTRACTION RULES:
# - Return a valid Python dictionary.
# - Use the exact entity keys from the schema.
# - If an entity is NOT mentioned, return it as null.
# - Do NOT infer missing values.
# - Do NOT add explanation.
# - Do NOT return text outside the dictionary.

# User Question:
# "{user_query}"
# """

#     raw_output = gemma_llm(prompt).strip()

#     print("🔍 Raw Entity Output:", raw_output)

#     try:
#         extracted_entities = eval(raw_output)
#     except:
#         extracted_entities = {key: None for key in AIRLINE_ENTITY_SCHEMA}

#     return extracted_entities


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

    # ----------------------------
    # ROUTE & TRAFFIC ANALYSIS
    # ----------------------------
    "route_analysis": [
        "Query P1 Route analysis: flights by route",   # ✅ Flights by route (uses $origin, $destination)
        "Query P9 Complex multi-leg flights by route",
        "Query P10 Route insight: most common aircraft type by route",  # ✅ Most common aircraft type by route ($origin, $destination)
        "Query 1",    # 🔁 Fallback: busiest routes overall
        "Query 15"    # 🔁 Fallback: worst punctuality routes
    ],

    "airport_congestion": [
        "Query P4 Airport congestion: inbound traffic for a specific airport",   # ✅ Inbound traffic for a specific airport ($destination)
        "Query 8",    # 🔁 Fallback: busiest departures overall
        "Query 9"     # 🔁 Fallback: busiest arrivals overall
    ],

    "flight_popularity": [
        "Query P8 Flight popularity by flight number",   # ✅ Popularity of a specific flight ($flight_number)
        "Query 2"     # 🔁 Fallback: most reviewed flights overall
    ],

    # ----------------------------
    # DELAY ANALYSIS
    # ----------------------------
    "delay_analysis": [
        "Query P2 Delay analysis: average delays by route",  
        "Query P5 Aircraft performance: delay by fleet type"
        "Query 4",    # 🔁 Fallback: avg delay per flight (global)
        "Query 6",    # 🔁 Fallback: worst passenger class for delays
        "Query 14"    # 🔁 Fallback: severe delay risks (global)
    ],

    # ----------------------------
    # SATISFACTION ANALYSIS
    # ----------------------------
    "satisfaction_analysis": [
        "Query P3 Satisfaction analysis: food by class",   # ✅ Food satisfaction by passenger class ($passenger_class)
        "Query 7",    # 🔁 Fallback: worst food by class (global)
        "Query 13",   # 🔁 Fallback: worst food by generation (global)
        "Query 11"    # 🔁 Fallback: best onboard experience by aircraft
    ],

    # ----------------------------
    # AIRCRAFT PERFORMANCE
    # ----------------------------
    "aircraft_performance": [
        "Query P5 Aircraft performance: average miles by fleet",   # ✅ Delay by fleet type ($fleet_type_description)
        "Query 10",   # 🔁 Fallback: worst aircraft in delays
        "Query 11"    # 🔁 Fallback: best aircraft in food satisfaction
    ],

    # ----------------------------
    # LOYALTY ANALYSIS
    # ----------------------------
    "loyalty_analysis": [
        "Query P6 Loyalty analysis: miles by loyalty level",   # ✅ Miles by loyalty level ($loyalty_program_level)
        "Query 5"     # 🔁 Fallback: loyalty vs miles flown (global)
    ],

    # ----------------------------
    # DEMOGRAPHIC ANALYSIS
    # ----------------------------
    "demographic_analysis": [
        "Query P7 Demographic analysis: delay by generation",   # ✅ Delay by generation ($generation)
        "Query P8",   # ✅ Food satisfaction by generation ($generation)
        "Query 3",    # 🔁 Fallback: multi-leg flights by generation
        "Query 12",   # 🔁 Fallback: delay suffering by generation
        "Query 13"    # 🔁 Fallback: food satisfaction by generation
    ],

    # ----------------------------
    # GENERAL / SYSTEM INSIGHT
    # ----------------------------
    "general_insight": [
        "Query 1", 
        "Query 2", 
        "Query 4", 
        "Query 10", 
        "Query 14"
    ]
}




# def execute_cypher(intent, entities):
#     query_titles = INTENT_TO_QUERIES.get(intent)

#     if not query_titles:
#         print("⚠️ No Cypher queries mapped for this intent.")
#         return {}

#     all_results = {}

#     # ✅ Only keep valid (non-None) entity values
#     clean_params = {k: v for k, v in entities.items() if v is not None}

#     with driver.session() as session:
#         for title in query_titles:
#             query = QUERIES.get(title)

#             if not query:
#                 print(f"⚠️ {title} not found in queries.txt")
#                 continue

#             try:
#                 # ✅ Check if query expects parameters (uses $)
#                 if "$" in query:
#                     # ✅ If query needs parameters but none exist → skip
#                     if not clean_params:
#                         print(f"⏭️ Skipped {title} (no entities found)")
#                         continue

#                     print(f"▶ Running {title} with parameters:", clean_params)
#                     result = session.run(query, clean_params)

#                 else:
#                     # ✅ Query does NOT need parameters
#                     print(f"▶ Running {title} without parameters")
#                     result = session.run(query)

#                 records = [dict(r) for r in result]
#                 all_results[title] = records

#             except Exception as e:
#                 print(f"⚠️ Failed executing {title}: {e}")
#                 all_results[title] = []

#     return all_results

import re  # ⬅️ put this near the top of your file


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
