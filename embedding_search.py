import faiss
import pickle
from sentence_transformers import SentenceTransformer

# ==============================
# LOAD MODELS
# ==============================

model_mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
model_mpnet = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

print("✅ Models loaded")

# ==============================
# LOAD FAISS INDEXES
# ==============================

index_mini = faiss.read_index("faiss_mini.index")
index_mpnet = faiss.read_index("faiss_mpnet.index")

with open("faiss_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

print("✅ FAISS indexes & metadata loaded")

# ==============================
# SEARCH FUNCTIONS
# ==============================

def search_faiss(index, query_vector, k=10):
    D, I = index.search(query_vector, k)
    results = []
    for idx, score in zip(I[0], D[0]):
        results.append({
            "score": float(score),
            "feedback_ID": metadata[idx]["feedback_ID"],
            "text": metadata[idx]["feature_text"]
        })
    return results

# ==============================
# MAIN COMPARISON LOOP
# ==============================

def main():
    print("\n✈️ Airline Semantic Search (FAISS: MiniLM vs MPNet)")
    print("Type 'exit' to quit\n")

    while True:
        user_query = input("Enter your airline question: ")

        if user_query.lower() == "exit":
            print("Goodbye!")
            break

        # ✅ Encode input
        q_mini = model_mini.encode([user_query])
        q_mpnet = model_mpnet.encode([user_query])

        print("\n✅ MiniLM Vector Size:", q_mini.shape[1])
        print("✅ MPNet Vector Size:", q_mpnet.shape[1])

        # ✅ Search both
        mini_results = search_faiss(index_mini, q_mini)
        mpnet_results = search_faiss(index_mpnet, q_mpnet)

        # ✅ Display MiniLM Results
        print("\n==============================")
        print("🔎 MiniLM Semantic Results")
        print("==============================")
        for r in mini_results:
            print(f"Score: {r['score']:.4f}")
            print(f"Feedback ID: {r['feedback_ID']}")
            print(f"Text: {r['text'][:600]}...")
            print("-" * 100)

        # ✅ Display MPNet Results
        print("\n==============================")
        print("🔎 MPNet Semantic Results")
        print("==============================")
        for r in mpnet_results:
            print(f"Score: {r['score']:.4f}")
            print(f"Feedback ID: {r['feedback_ID']}")
            print(f"Text: {r['text'][:600]}...")
            print("-" * 100)

        print("\n✅ FAISS Comparison Complete")
        print("=" * 200)

# ==============================
# RUN
# ==============================

if __name__ == "__main__":
    main()
