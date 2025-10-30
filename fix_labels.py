# fix_labels.py
import pandas as pd
from collections import Counter

# ✅ Load the augmented dataset
df = pd.read_csv("conditions_augmented.csv")


print(f"🔍 Original dataset loaded with {len(df)} rows")
print("🧾 Columns:", list(df.columns))

# ✅ Step 1: Standardize column names (in case they vary)
df.columns = [c.strip().lower() for c in df.columns]

# Expecting columns like "text" and "label"
if "text" not in df.columns or "label" not in df.columns:
    raise ValueError("❌ CSV must have 'text' and 'label' columns.")

# ✅ Step 2: Define label normalization mapping
label_map = {
    "respiratory": "Respiratory infection",
    "resp": "Respiratory infection",
    "cough": "Respiratory infection",
    "cold": "Respiratory infection",
    "gastro": "Gastrointestinal issue",
    "stomach": "Gastrointestinal issue",
    "nausea": "Gastrointestinal issue",
    "vomit": "Gastrointestinal issue",
    "cardiac": "Cardiac issue",
    "heart": "Cardiac issue",
    "bp": "Cardiac issue",
    "neuro": "Neurological issue",
    "headache": "Neurological issue",
    "dizzy": "Neurological issue",
    "general": "General viral infection",
    "fever": "General viral infection",
    "viral": "General viral infection",
}

# ✅ Step 3: Apply normalization
def normalize_label(label):
    if not isinstance(label, str):
        return "General viral infection"
    label = label.lower()
    for key, value in label_map.items():
        if key in label:
            return value
    return "General viral infection"

df["clean_label"] = df["label"].apply(normalize_label)

# ✅ Step 4: Display summary
print("✅ Cleaned label distribution:")
print(Counter(df["clean_label"]))

# ✅ Step 5: Save clean dataset
clean_path = "clean_conditions.csv"
df_clean = df[["text", "clean_label"]].rename(columns={"clean_label": "label"})
df_clean.to_csv(clean_path, index=False, encoding="utf-8")

print(f"💾 Clean dataset saved as {clean_path} ({len(df_clean)} rows)")
