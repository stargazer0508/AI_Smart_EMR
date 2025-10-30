# train_finetuned_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import torch
import os

# --- Step 1: Paths & setup ---
MODEL_NAME = "medicalai/ClinicalBERT"
DATA_PATH = "clean_conditions.csv"
OUTPUT_DIR = "./results_clean"

# --- Step 2: Load data ---
print("📂 Loading clean dataset...")
df = pd.read_csv(DATA_PATH)

# Make sure it has proper columns
if "text" not in df.columns or "label" not in df.columns:
    raise ValueError("❌ CSV must have columns: text, label")

# --- Step 3: Encode labels ---
unique_labels = sorted(df["label"].unique())
label2id = {label: i for i, label in enumerate(unique_labels)}
id2label = {i: label for label, i in label2id.items()}

print(f"✅ Found {len(unique_labels)} labels:", unique_labels)

df["label_id"] = df["label"].map(label2id)

# --- Step 4: Split dataset ---
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label_id"])

# --- Step 5: Convert to Hugging Face Dataset ---
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# --- Step 6: Tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

# Rename label_id to labels (so Trainer computes loss correctly)
train_dataset = train_dataset.rename_column("label_id", "labels")
val_dataset = val_dataset.rename_column("label_id", "labels")

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])


# --- Step 7: Load model ---
print("🧠 Loading ClinicalBERT model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(unique_labels),
    id2label=id2label,
    label2id=label2id
)

# --- Step 8: Training Arguments ---
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",           # new key name (after 4.45)
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=20,
    load_best_model_at_end=True,
)

# --- Step 9: Trainer ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

# --- Step 10: Train model ---
print("🚀 Starting fine-tuning on clean bilingual data...")
trainer.train()

# --- Step 11: Save model ---
model.save_pretrained(os.path.join(OUTPUT_DIR, "final_finetuned"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_finetuned"))

print("✅ Training complete! Model saved at:", os.path.join(OUTPUT_DIR, "final_finetuned"))
print("✅ Labels mapping:", id2label)
