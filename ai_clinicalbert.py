# ai_clinicalbert.py

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import torch
import os

# ✅ Load fine-tuned ClinicalBERT model
MODEL_PATH = os.path.join("results_clean", "final_finetuned")

print(f"✅ Loading fine-tuned ClinicalBERT model from: {MODEL_PATH}")

# Load config directly from model
config = AutoConfig.from_pretrained(MODEL_PATH)
id2label = config.id2label  # {0: 'Cardiac issue', ...}
label2id = config.label2id

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, config=config)

def analyze_with_clinicalbert(text: str):
    """Run text through your fine-tuned ClinicalBERT and return diagnosis + confidence."""
    if not text or not text.strip():
        return {"diagnosis": "Unknown condition", "confidence": 0.0}

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    confidence, pred_class = torch.max(probs, dim=1)
    
    # ✅ Fetch human-readable label from model config
    label = id2label.get(pred_class.item(), "Unknown condition")

    return {
        "diagnosis": label,
        "confidence": round(confidence.item(), 3),
        "ai_suggestion": suggest_treatment(label)
    }

def suggest_treatment(label: str):
    """Generate human-readable treatment suggestions."""
    suggestions = {
        "Cardiac issue": "Possible angina or hypertension → Suggest ECG and BP monitoring.",
        "Gastrointestinal issue": "May indicate acid reflux or gastritis → Recommend antacids, hydration, or abdominal scan.",
        "General viral infection": "Likely mild viral fever → Rest, fluids, and paracetamol advised.",
        "Neurological issue": "Possible migraine or nerve pain → Suggest neuro consult and imaging if persistent.",
        "Respiratory infection": "Could be bronchitis or flu → Suggest chest X-ray and antibiotics if bacterial.",
    }
    return suggestions.get(label, "Further clinical evaluation recommended.")
