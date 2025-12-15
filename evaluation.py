import json
import pickle
import time
import re
import faiss
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from llm import (
    MODELS,
    load_llm_langchain,
    semantic_search,
    merge_context,
    build_prompt
)
from input_preprocessing2 import execute_cypher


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
# LOAD EVALUATION QUESTIONS
# ==============================

with open("evaluation_questions.json", "r") as f:
    TEST_CASES = json.load(f)

# ==============================
# SIMPLE NORMALIZATION
# ==============================

def normalize(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()

# ==============================
# ACCURACY CHECK (string-based)
# ==============================

def extract_numbers(text):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", str(text))]

def normalize_text(text):
    return normalize(text)

def contains_expected(predicted, expected):
    """Exact containment check (string or list items)."""
    pred_norm = normalize_text(predicted)

    if isinstance(expected, list):
        hits = 0
        for item in expected:
            if str(item).lower() in pred_norm:
                hits += 1
        return hits / len(expected) if expected else 0.0

    return 1.0 if str(expected).lower() in pred_norm else 0.0

def numeric_similarity(pred, exp):
    if exp == 0:
        return 1.0 if pred == 0 else 0.0
    return max(0.0, 1 - abs(pred - exp) / abs(exp))

def text_overlap_similarity(predicted, expected):
    p = set(normalize_text(predicted).split())
    e = set(normalize_text(expected).split())
    if not p or not e:
        return 0.0
    return len(p & e) / len(e)

def compute_similarity(predicted, expected):
    """
    Returns similarity score in [0, 1]
    Priority:
    1. Exact containment
    2. List coverage
    3. Numeric similarity
    4. Text overlap
    """

    # 1️⃣ Exact containment / list coverage
    containment_score = contains_expected(predicted, expected)
    if containment_score > 0:
        return round(containment_score, 3)

    # 2️⃣ Numeric similarity
    pred_nums = extract_numbers(predicted)
    exp_nums = extract_numbers(expected)

    if len(exp_nums) == 1 and len(pred_nums) >= 1:
        return round(numeric_similarity(pred_nums[0], exp_nums[0]), 3)

    # 3️⃣ Text overlap fallback
    return round(text_overlap_similarity(predicted, expected), 3)

# ==============================
# ESTIMATE TOKEN USAGE (approx)
# ==============================

def estimate_tokens(text):
    return int(len(text.split()) * 1.3)

# ==============================
# COST ESTIMATION (HF rough)
# ==============================

COST_PER_1K_TOKENS = {
    "Gemma": 0.0001,
    "Mistral": 0.0002,
    "LLaMA": 0.00025
}

# ==============================
# EVALUATION LOOP
# ==============================

results = []

for model_key, (model_label, model_name) in MODELS.items():
    print(f"\n🔍 Evaluating model: {model_label}")

    llm = load_llm_langchain(model_name)

    for test in TEST_CASES:
        question = test["question"]
        intent = test["intent"]
        entities = test["entities"]
        expected_answer = test["answer"]

        # --- KG retrieval ---
        baseline_results = execute_cypher(intent, entities)
        # --- Embedding retrieval ---
        embed_results = semantic_search(question, "MiniLM")
        # --- Hybrid context (KG only for fair eval) ---
        context = merge_context(baseline_results, embed_results ) # add embeddings and comparison between both embeddings

        # --- Prompt ---
        prompt = build_prompt(intent, context, question)

        # --- LLM call ---
        start = time.time()
        response = llm(prompt)
        response_time = round(time.time() - start, 3)

        # --- Metrics ---
        accuracy = compute_similarity(response, expected_answer)
        token_usage = estimate_tokens(prompt + response)
        cost = round((token_usage / 1000) * COST_PER_1K_TOKENS[model_label], 6)

        results.append({
            "model": model_label,
            "question": question,
            "intent": intent,

            # 🔍 Ground truth vs model output
            "expected_answer": expected_answer,
            "llm_answer": response,

            # 📊 Quantitative metrics
            "accuracy_score": accuracy,
            "response_time_sec": response_time,
            "tokens_used": token_usage,
            "estimated_cost_usd": cost
        })


# ==============================
# SAVE RESULTS
# ==============================

with open("evaluation_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ Evaluation completed. Results saved to evaluation_results.json")
