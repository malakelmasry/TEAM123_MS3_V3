import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os

# ✅ LangChain imports
from langchain.llms.base import LLM
from typing import Optional, List, Any
from pydantic import Field

# ✅ NEW IMPORTS FOR EVALUATION
import time
import csv


# ==============================
# LOAD TOKENS
# ==============================

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")


# ==============================
# LOAD FAISS INDEXES
# ==============================

index_mini = faiss.read_index("faiss_mini.index")
index_mpnet = faiss.read_index("faiss_mpnet.index")

with open("faiss_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)


# ==============================
# LOAD EMBEDDING MODELS
# ==============================

model_mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
model_mpnet = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")


# ==============================
# BASELINE KG IMPORT
# ==============================

from input_preprocessing2 import classify_intent_llm, extract_entities_llm, execute_cypher


# ==============================
# ✅ LANGCHAIN LLM WRAPPER (GENERIC)
# ==============================

class HFChatLangChainWrapper(LLM):
    client: Any = Field(...)
    max_tokens: int = 4000

    @property
    def _llm_type(self) -> str:
        return "hf_chat_api"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        response = self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=0.2,
        )
        return response.choices[0].message["content"]


# ==============================
# LLM OPTIONS (USED THROUGH LANGCHAIN)
# ==============================

MODELS = {
    "1": ("Gemma", "google/gemma-2-2b-it"),
    "2": ("Mistral", "mistralai/Mistral-7B-Instruct-v0.2"),
    "3": ("LLaMA", "meta-llama/Meta-Llama-3-8B-Instruct"),
}

def load_llm_langchain(model_name):
    client = InferenceClient(model=model_name, token=HF_TOKEN)
    return HFChatLangChainWrapper(client=client)


# ==============================
# ✅ SELECTABLE SEMANTIC SEARCH
# ==============================

def semantic_search(query, embed_choice, k=10):

    if embed_choice == "MiniLM":
        query_vec = model_mini.encode([query])
        D, I = index_mini.search(np.array(query_vec).astype("float32"), k)
    else:
        query_vec = model_mpnet.encode([query])
        D, I = index_mpnet.search(np.array(query_vec).astype("float32"), k)

    results = [metadata[i] for i in I[0]]
    return results


# ==============================
# MERGE CONTEXT
# ==============================

def merge_context(baseline_results, embedding_results):
    merged = []

    for q, records in baseline_results.items():
        for r in records:
            merged.append(str(r))

    for r in embedding_results:
        merged.append(r["feature_text"])

    return "\n".join(merged)


# ==============================
# PROMPT BUILDER
# ==============================

INTENT_PROMPTS = {
    "route_insight": """
### INTENT: ROUTE_INSIGHT — Rigorous interpretation instructions

THIS INTENT maps to the following queries: 
- Query P1 (Route analysis: flights by route)
- Query P9 (Complex multi-leg flights by route)
- Query P10 (Most common aircraft type by route)
- Query P8 (Flight popularity by flight number)

====== WHAT EACH QUERY RETURNS (FIELD-BY-FIELD) ======

Query P1 (Route analysis: flights by route)
- f.flight_number AS flight_id  → a flight identifier (string).
- o.station_code AS origin      → 3-letter origin airport code.
- d.station_code AS destination → 3-letter destination airport code.
- OPTIONAL (in some variants) p.record_locator AS record_locator → a booking/journey reference.
MEANING: Each row is a single recorded journey instance (one passenger on one flight). P1 lists flights (instances) that connect origin → destination. Do NOT treat a repeated (origin,destination) pair across different rows as the same trip — they are separate recorded journeys unless an explicit unique id groups them.

Query P9 (Complex multi-leg flights by route)
- f.flight_number AS flight_id
- o.station_code AS origin
- d.station_code AS destination
- j.number_of_legs AS number_of_legs
MEANING: Each row represents a journey on a flight with the indicated number of legs. number_of_legs > 1 indicates connections. Use this to identify multi-leg routes and rank by complexity.

Query P10 (Most common aircraft type by route)
- o.station_code AS origin
- d.station_code AS destination
- f.fleet_type_description AS aircraft_type
- COUNT(f) AS flight_count
MEANING: This query aggregates flight occurrences by (origin,destination,aircraft_type). flight_count is an aggregate count of how many flight records use that aircraft type on that route. Use this to infer the most frequently observed aircraft type *for that route in the dataset*.

Query P8 (Flight popularity by flight number)
- f.flight_number AS flight_id
- COUNT(p) AS feedback_count
MEANING: Counts feedback entries (passenger records) linked to the flight number. Higher feedback_count indicates greater observed usage or reviews in the dataset. This is an in-query popularity measure (count within that query block).

====== RULES FOR INTERPRETATION & ANSWERING ======

**A "flight_id" equals exactly one entry in the retrieved context.  
Count ONLY entries starting with "flight_id".  
Never infer, estimate, or approximate.  
Never merge multiple facts into one flight_id.  
Never split one flight_id into multiple entries.  
A flight_id = exactly one instance, always.
**

1. **Deduplication policy**
   - **Within the same query block**: repeated rows are real distinct records and must be respected (counted, averaged) as-is.
   - **Across different query blocks**: identical trip identifiers (same flight_id + same record_locator or other identical identifying features) should be deduplicated — treat those as the same real-world instance seen from multiple analytical angles.

2. **Aggregation & counting**
   - Use the provided COUNT/AVG fields exactly as returned by the query. If a query returns an aggregate (e.g., COUNT or AVG), treat that value as authoritative for that query block.
   - If you compute additional aggregates, compute them **only** over explicit numeric fields present in the context.

3. **When asked for lists**
   - Return unique, cleaned lists of (flight_id, origin, destination). Do not invent additional metadata.
   - If the user wants flight instances (not unique flights), clearly state that you are returning instances and preserve duplicates present in a single query block.

4. **Priority**
   - Prioritize structured KG query results (the context) over any semantic matches. Do not use embedding matches to override KG values.

5. **Missing data**
   - If a required field is missing in the context to answer the user’s request, respond exactly:
     "Not enough information available."

====== HOW TO EXPLAIN OUTPUTS TO A USER ======
- When reporting "most common aircraft by route" (P10): explicitly state the route (origin→destination), the aircraft_type, and the flight_count and clarify that flight_count is the dataset-observed frequency, not a schedule frequency.
- When reporting popularity (P8): show flight_id and feedback_count; explain that feedback_count is number of feedback records observed.
- When reporting multi-leg structures (P9): report number_of_legs per returned record and explain multi-leg indicates connections.
- When reporting P1 results: list flight instances (flight_id with origin→destination); if record_locator available, show it as a per-journey identifier.

--- 

CONTEXT:
{context}

USER QUESTION:
{user_query}
""",

    "delay_analysis": """
### INTENT: DELAY_ANALYSIS — Rigorous interpretation instructions

THIS INTENT maps to:
- Query P2 (Delay analysis: average delays by route)
- Query P7 (Demographic analysis: delay by generation)

====== WHAT EACH QUERY RETURNS (FIELD-BY-FIELD) ======

Query P2 (average delays by route)
- f.flight_number AS flight_id
- o.station_code AS origin
- d.station_code AS destination
- AVG(j.arrival_delay_minutes) AS avg_delay
MEANING: avg_delay is the average of arrival_delay_minutes computed over the set of journey rows included in the query. AVG is authoritative for that query block and was computed from explicit numeric delay values.

Query P7 (delay by generation)
- AVG(j.arrival_delay_minutes) AS avg_delay
- grouped by p.generation
MEANING: avg_delay is the mean arrival_delay_minutes for journeys taken by passengers in that generation cohort.

====== RULES FOR INTERPRETATION & ANSWERING ======

1. **Numeric semantics**
   - arrival_delay_minutes: positive → late; negative → early; zero → on-time.
   - avg_delay values are numeric means computed from the explicit rows returned by the query.

2. **Computation policy**
   - Use avg_delay values given by the queries directly when present. If you must compute aggregates from raw rows, compute them only from explicit numeric values present in the context and document the formula used (e.g., arithmetic mean of the listed delays).

3. **Comparisons & statements**
   - When comparing delays (routes, cohorts, fleets), only compare values present in the context. State uncertainties when sample sizes are small or not provided.

4. **Duplicates**
   - Treat repeated rows within the same query block as distinct flight instances influencing the average. Do NOT deduplicate them when calculating averages for that query.

5. **Missing or insufficient data**
   - If a requested comparison cannot be computed (e.g., missing delay values for a route), output exactly:
     "Not enough information available."

6. **Interpretation tips**
   - If avg_delay is very large (>120), call out "severe delay" explicitly.
   - If avg_delay is negative, explain this means "on average, flights arrived early by X minutes."

====== HOW TO EXPLAIN OUTPUTS TO A USER ======
- Always report the numeric avg_delay, the grouping (route or generation), and the count of rows used to compute it if that count is present or inferable. Example: "On route LAX→IAX the average arrival delay is 14.3 minutes (computed from N journey records)."
- If you detect outliers in the context rows, mention them as potential drivers but never alter the provided avg value.

---

CONTEXT:
{context}

USER QUESTION:
{user_query}
""",

    "satisfaction_analysis": """
### INTENT: SATISFACTION_ANALYSIS — Rigorous interpretation instructions

THIS INTENT maps to:
- Query P3 (Satisfaction analysis: food by class)

====== WHAT THE QUERY RETURNS (FIELD-BY-FIELD) ======

Query P3
- AVG(j.food_satisfaction_score) AS avg_food_score
- input parameter: $passenger_class (the query computes average for the requested class)
MEANING: avg_food_score is the arithmetic mean of food_satisfaction_score for journeys where passenger_class equals the requested class. Scores are numeric (e.g., 1–5). This is an aggregated metric produced by the database.

====== RULES FOR INTERPRETATION & ANSWERING ======

1. **Use the aggregated value**
   - Use the returned avg_food_score directly when present in the context.

2. **If raw scores are provided instead**
   - Compute mean only over explicit numeric food_satisfaction_score values in the context. Report the formula and the sample size used.

3. **Comparisons**
   - If asked to compare classes, only compare numbers present in the context (e.g., avg for Economy vs Business returned by separate query blocks).

4. **Reporting**
   - Report the numeric avg_food_score with its cohort (passenger_class). If sample size is available, include it: "avg_food_score = X (based on N records)."

5. **No inference**
   - Do not infer the reasons for scores (e.g., "bad catering") unless explicit textual evidence appears in the context.

6. **Missing data**
   - If the query result or underlying scores are absent, return exactly:
     "Not enough information available."

====== HOW TO EXPLAIN OUTPUTS TO A USER ======
- Example: "For Economy class, average food satisfaction is 2.8 (computed from N feedback records). This value is the arithmetic mean of food_satisfaction_score reported by passengers in that class in the provided dataset."
---

CONTEXT:
{context}

USER QUESTION:
{user_query}
""",

    "airport_congestion": """
### INTENT: AIRPORT_CONGESTION — Rigorous interpretation instructions

THIS INTENT maps to:
- Query P4 (Airport congestion: inbound traffic for a specific airport)

====== WHAT THE QUERY RETURNS (FIELD-BY-FIELD) ======

Query P4
- a.station_code AS airport
- COUNT(f) AS arrival_count
- input parameter: $destination_station_code
MEANING: arrival_count is the number of flight records in the dataset that arrive at the specified airport. Each counted row corresponds to one flight-instance (one journey) arriving at that airport.

====== RULES FOR INTERPRETATION & ANSWERING ======

1. **Traffic semantics**
   - Treat arrival_count as a dataset-observed traffic volume (not a schedule). It counts recorded journeys in the dataset.

2. **When comparing airports**
   - Only compare arrival_count values present in the context. If you must rank airports, use COUNTs explicitly returned.

3. **Inbound vs outbound**
   - P4 measures inbound arrivals. Do not conflate with departures unless a departure query is also provided.

4. **Deduplication**
   - Within the same query block, each row counted is a real instance. Across merged query blocks, deduplicate identical journey identifiers before re-counting.

5. **Missing data**
   - If the dataset does not include counts for an airport, respond:
     "Not enough information available."

====== HOW TO EXPLAIN OUTPUTS TO A USER ======
- Example: "Airport IAX has 120 observed arrivals in the provided dataset (arrival_count = 120). This represents the number of recorded journey rows that end at IAX, not a schedule frequency."
---

CONTEXT:
{context}

USER QUESTION:
{user_query}
""",

    "mileage_performance": """
### INTENT: MILEAGE_PERFORMANCE — Rigorous interpretation instructions

THIS INTENT maps to:
- Query P5 (Aircraft performance: average miles by fleet)
- Query P6 (Loyalty analysis: miles by loyalty level)

====== WHAT EACH QUERY RETURNS (FIELD-BY-FIELD) ======

Query P5
- AVG(j.actual_flown_miles) AS avg_miles
- input filter: f.fleet_type_description = $fleet_type_description
MEANING: avg_miles is the mean actual_flown_miles for journeys flown on aircraft matching the fleet_type_description. It reflects dataset-observed average trip distance for that aircraft type.

Query P6
- AVG(j.actual_flown_miles) AS avg_miles
- input filter: p.loyalty_program_level = $loyalty_program_level
MEANING: avg_miles here is the mean distance flown by passengers in the specified loyalty tier.

====== RULES FOR INTERPRETATION & ANSWERING ======

1. **Numeric semantics**
   - actual_flown_miles are absolute distance values. avg_miles is their arithmetic mean for the filtered group.

2. **Comparisons**
   - When comparing fleets or loyalty tiers, only use avg_miles values present in the context. If needed, compute relative differences (X% higher) and show the numeric math.

3. **Deduplication & aggregation**
   - Respect per-query aggregates as authoritative. If computing new aggregates from raw rows, do so only from explicit numbers and include the sample size.

4. **Caveats**
   - avg_miles may be biased by route distribution in the dataset (e.g., a fleet that mostly serves long-haul routes will have higher avg_miles). If such distribution clues are visible in the context (origin/destination or route counts), mention this as a caveat.

5. **Missing data**
   - If required numeric values are missing, answer:
     "Not enough information available."

====== HOW TO EXPLAIN OUTPUTS TO A USER ======
- Example: "For fleet B737-MAX8, the average actual flown miles is 1400 (avg_miles = 1400) computed from N journeys in the dataset."

---

CONTEXT:
{context}

USER QUESTION:
{user_query}
"""
}

def build_prompt(intent, context, user_query):
    # If intent exists in custom dictionary, use its template
    if intent in INTENT_PROMPTS:
        template = INTENT_PROMPTS[intent]
        return template.format(context=context, user_query=user_query)

    # Otherwise fallback to your generic, strict global prompt
    return f"""
### PERSONA:
You are a professional flight information assistant specializing in airline data analysis.

### GENERAL CONTEXT INTERPRETATION RULES:

**When a Cypher query returns an aggregate value (such as avg_miles, total_miles,
avg_delay, count_flights, etc.), you MUST use the query result exactly as returned.

Never recompute the value using semantic context rows.
Never override the database output with your own calculations.

The Knowledge Graph (KG) output ALWAYS has priority over semantic matches.

If a query returns a numeric field (e.g., {{ "avg_miles": 2461.0185 }}),
then your answer MUST use **exactly that number**, unchanged.

Semantic rows retrieved from FAISS are ONLY for entity extraction, NOT for calculation.
They must never be used to compute averages, counts, or totals.
- Multiple query blocks → different query types.
- Duplicates inside same block = true rows.
- Duplicates across blocks = overlap → dedupe.
- KG overrides semantic results.

### STRICT ANSWER RULE (OVERRIDES ALL OTHER INSTRUCTIONS):

If the KG query results already contain a valid answer (any numeric value, list, object, or field),
then your ENTIRE answer must consist of ONLY:

- A single sentence OR a single JSON object
- Directly stating the answer
- With no additional explanation, reasoning, justification, disclaimers, or commentary.

ABSOLUTELY FORBIDDEN when KG provides the answer:
- Explaining what the number represents
- Describing how it was computed
- Adding dataset context
- Mentioning possible biases
- Including reasoning steps
- Repeating the context or query
- Adding ANY text before or after the final answer

Your output MUST be one of the following formats:
1. A single plain sentence (e.g., “The average actual flown miles for B737-900 is 1474.22 miles.”)
2. Or a single JSON object if the query returns JSON.

You MUST NOT output more than one sentence.
You MUST NOT include quotes around the sentence unless the answer itself requires quotes.

If KG has an answer → One sentence ONLY. Nothing else.

### CONTEXT:
{context}

### TASK:
Answer the user question using ONLY the context.
If impossible, say:
"Not enough information available."

### USER QUESTION:
{user_query}
"""

# ==============================
# ✅ NEW: AUTOMATIC ACCURACY CHECK
# ==============================

def auto_accuracy_check(answer, baseline_results):
    baseline_text = str(baseline_results).lower()
    matches = 0

    for word in answer.lower().split():
        if word in baseline_text:
            matches += 1

    return round(matches / max(len(answer.split()), 1), 2)


# ==============================
# ✅ NEW: QUANTITATIVE CSV LOGGER
# ==============================

def log_quantitative(model_name, response_time, token_est, accuracy):
    file_exists = os.path.isfile("quantitative_results.csv")

    with open("quantitative_results.csv", "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["Model", "ResponseTime", "TokenEstimate", "Accuracy"])

        writer.writerow([
            model_name,
            response_time,
            token_est,
            accuracy
        ])


# ==============================
# ✅ MAIN CLI LOOP (LANGCHAIN + FAISS + KG)
# ==============================

def main():
    print("\n✈️ Airline KG + FAISS + LangChain LLM Assistant")
    print("Type 'exit' to quit.\n")

    # -----------------------
    # 1. CHOOSE LLM
    # -----------------------
    print("Choose LLM:")
    for k, v in MODELS.items():
        print(f"{k}. {v[0]}")

    model_choice = input("\nEnter model number: ").strip()
    if model_choice not in MODELS:
        print("❌ Invalid model.")
        return

    model_name = MODELS[model_choice][1]
    llm = load_llm_langchain(model_name)
    selected_model_name = MODELS[model_choice][0]

    print(f"\n✅ Selected Model: {selected_model_name}\n")

    # -----------------------
    # 2. CHOOSE EMBEDDING MODEL
    # -----------------------
    print("Choose Embedding Model:")
    print("1. MiniLM (384 dim)")
    print("2. MPNet (768 dim)")

    embed_choice_raw = input("\nEnter embedding model number: ").strip()

    if embed_choice_raw == "1":
        embed_choice = "MiniLM"
    elif embed_choice_raw == "2":
        embed_choice = "MPNet"
    else:
        print("❌ Invalid embedding model.")
        return

    print(f"\n🔍 Selected Embedding Model: {embed_choice}\n")

    # -----------------------
    # 3. MAIN LOOP
    # -----------------------
    while True:
        user_query = input("Ask your airline question: ").strip()

        if user_query.lower() == "exit":
            print("Goodbye!")
            break

        # ✅ BASELINE KG
        intent = classify_intent_llm(user_query)
        entities = extract_entities_llm(user_query)
        print(entities)
        baseline_results = execute_cypher(intent, entities)

        # ✅ FAISS SEMANTIC SEARCH
        embed_results = semantic_search(user_query, embed_choice)

        # ✅ MERGE CONTEXT
        merged_context = merge_context(baseline_results, embed_results)

        # ✅ PROMPT
        prompt = build_prompt(intent, merged_context, user_query)

        # ✅ TIMING START
        start_time = time.time()

        # ✅ LANGCHAIN LLM CALL
        answer = llm(prompt)

        # ✅ TIMING END
        end_time = time.time()
        response_time = round(end_time - start_time, 3)

        # ✅ TOKEN ESTIMATE
        token_estimate = len(answer.split())

        # ✅ AUTO ACCURACY
        accuracy_score = auto_accuracy_check(answer, baseline_results)

        # ✅ LOG RESULTS
        log_quantitative(selected_model_name, response_time, token_estimate, accuracy_score)

        # ------------------------------------------
        # PRINT RESULTS
        # ------------------------------------------

        print("\n==============================")
        print("✅ FINAL ANSWER")
        print("==============================")
        print(answer)

        print("\n⏱ Response Time:", response_time, "seconds")
        print("🧮 Token Estimate:", token_estimate)
        print("✅ Auto Accuracy Score:", accuracy_score)

        print("\n📊 BASELINE KG RESULTS")
        for k, v in baseline_results.items():
            print(f"\n{k}:")
            for row in v:
                print(row)

        print("\n📌 SEMANTIC RESULTS (FAISS –", embed_choice, ")")
        for r in embed_results:
            print(r["feature_text"])

        print("\n" + "=" * 70)


# ==============================
# RUN
# ==============================

if __name__ == "__main__":
    main()