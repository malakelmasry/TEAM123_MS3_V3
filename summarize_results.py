import json
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# LOAD RESULTS
# ==============================

with open("evaluation_results.json", "r") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# ------------------------------
# Detect accuracy column safely
# ------------------------------

if "accuracy" in df.columns:
    ACC_COL = "accuracy"
elif "similarity" in df.columns:
    ACC_COL = "similarity"
elif "accuracy_score" in df.columns:
    ACC_COL = "accuracy_score"
else:
    raise ValueError("No accuracy/similarity column found")

# ==============================
# SUMMARY TABLE (AVERAGES)
# ==============================

summary = df.groupby("model").agg(
    avg_accuracy=(ACC_COL, "mean"),
    avg_response_time=("response_time_sec", "mean"),
    avg_tokens=("tokens_used", "mean")
).reset_index()

print("\n📊 MODEL COMPARISON SUMMARY\n")
print(summary)

summary.to_csv("model_comparison.csv", index=False)

# ==============================
# FUNCTION TO SAVE TABLE IMAGE
# ==============================

def save_table_image(df, title, filename):
    fig, ax = plt.subplots(figsize=(len(df.columns) * 2.2, len(df) * 0.6 + 2))
    ax.axis("off")
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)
    plt.title(title, pad=20)
    plt.savefig(filename, bbox_inches="tight")
    plt.close()

# ==============================
# PER-QUESTION TABLES
# ==============================

# Pivot tables
accuracy_table = df.pivot(
    index="question",
    columns="model",
    values=ACC_COL
)

response_time_table = df.pivot(
    index="question",
    columns="model",
    values="response_time_sec"
)

tokens_table = df.pivot(
    index="question",
    columns="model",
    values="tokens_used"
)

# ==============================
# SAVE TABLE IMAGES
# ==============================

save_table_image(
    summary.round(4),
    "Model Comparison Summary (Averages)",
    "table_model_summary.png"
)

save_table_image(
    accuracy_table.round(4),
    "Accuracy / Similarity per Question",
    "table_accuracy_per_question.png"
)

save_table_image(
    response_time_table.round(4),
    "Response Time (seconds) per Question",
    "table_response_time_per_question.png"
)

save_table_image(
    tokens_table.round(0),
    "Token Usage per Question",
    "table_tokens_per_question.png"
)

print("✅ All table images generated successfully.")
