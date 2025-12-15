import streamlit as st
import time

# Import your backend logic from llm.py
from llm import (
    MODELS,
    load_llm_langchain,
    semantic_search,
    merge_context,
    build_prompt,
)
from input_preprocessing2 import classify_intent_llm, extract_entities_llm, execute_cypher

st.set_page_config(page_title="✈️ Hybrid Travel Assistant (Graph-RAG)", layout="wide")

st.title("✈️ Hybrid Travel Assistant – Graph‑RAG Demo")
st.caption("Knowledge Graph + FAISS embeddings + LLM reasoning")

# ==============================
# SIDEBAR CONTROLS
# ==============================

st.sidebar.header("⚙️ Configuration")

# LLM selection
llm_label_to_key = {v[0]: k for k, v in MODELS.items()}
llm_choice_label = st.sidebar.selectbox(
    "Select LLM",
    options=list(llm_label_to_key.keys())
)
llm_choice = llm_label_to_key[llm_choice_label]
model_name = MODELS[llm_choice][1]
llm = load_llm_langchain(model_name)

# Embedding model selection
embedding_choice = st.sidebar.selectbox(
    "Select Embedding Model",
    options=["MiniLM", "MPNet"]
)

# Retrieval method selection
retrieval_method = st.sidebar.radio(
    "Retrieval Method",
    options=["Baseline KG only", "Embeddings only", "Hybrid (KG + Embeddings)"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Purpose:**\nCompare retrieval strategies and LLM behavior in a transparent Graph‑RAG pipeline.")

# ==============================
# USER QUERY INPUT
# ==============================

st.subheader("🧠 Ask a Travel / Airline Question")
user_query = st.text_input("Enter your question", placeholder="e.g., Which flights operate from LAX to IAX?")

run_button = st.button("Run Query")

# ==============================
# MAIN EXECUTION
# ==============================

if run_button and user_query:

    # --- KG retrieval ---
    intent = classify_intent_llm(user_query)
    entities = extract_entities_llm(user_query)

    baseline_results = {}
    if retrieval_method in ["Baseline KG only", "Hybrid (KG + Embeddings)"]:
        baseline_results = execute_cypher(intent, entities)

    # --- Embedding retrieval ---
    embedding_results = []
    if retrieval_method in ["Embeddings only", "Hybrid (KG + Embeddings)"]:
        embedding_results = semantic_search(user_query, embedding_choice)

    # --- Merge context ---
    merged_context = merge_context(baseline_results, embedding_results)

    # --- Build prompt ---
    prompt = build_prompt(intent, merged_context, user_query)

    # --- LLM call ---
    start_time = time.time()
    answer = llm(prompt)
    response_time = round(time.time() - start_time, 3)

    # ==============================
    # OUTPUT SECTIONS
    # ==============================

    st.markdown("---")
    st.subheader("✅ Final LLM Answer")
    st.write(answer)
    st.caption(f"Response time: {response_time} seconds | Model: {llm_choice_label}")

    # ------------------------------
    st.markdown("---")
    st.subheader("📊 Knowledge Graph Retrieved Context")

    if baseline_results:
        for query_name, rows in baseline_results.items():
            with st.expander(query_name):
                if rows:
                    st.json(rows)
                else:
                    st.info("No rows returned")
    else:
        st.info("KG retrieval was not selected.")

    # ------------------------------
    st.markdown("---")
    st.subheader("📌 Semantic (FAISS) Retrieved Context")

    if embedding_results:
        for r in embedding_results:
            st.code(r.get("feature_text", ""))
    else:
        st.info("Embedding retrieval was not selected.")

    # ------------------------------
    st.markdown("---")
    st.subheader("🧾 Cypher Queries Executed")

    if baseline_results:
        for q in baseline_results.keys():
            st.code(q, language="cypher")
    else:
        st.info("No Cypher queries executed.")

    # ------------------------------
    st.markdown("---")
    st.subheader("🧪 Debug / Transparency")
    st.markdown("**Detected Intent:**")
    st.code(intent)

    st.markdown("**Extracted Entities:**")
    st.json(entities)

    with st.expander("🔎 Full Prompt Sent to LLM"):
        st.text(prompt)

# ==============================
# FOOTER
# ==============================

st.markdown("---")
st.caption("Hybrid Travel Assistant – Graph‑RAG | KG + FAISS + HuggingFace Inference API")
