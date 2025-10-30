# clinical_analysis.py
from transformers import pipeline

# 🧠 Load zero-shot classification model
print("⚙️ Loading zero-shot model (facebook/bart-large-mnli)… this may take a minute.")
zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# Our medical categories
LABELS = [
    "Infection",
    "Respiratory issue",
    "Cardiac issue",
    "Digestive issue",
    "Musculoskeletal issue",
    "General / Non-specific"
]

# Friendly treatment suggestions
SUGGESTIONS = {
    "Infection": "Likely viral/bacterial. Suggest CBC test, hydration, and rest.",
    "Respiratory issue": "Possible bronchitis or throat infection. Recommend chest X-ray or antibiotics if persistent.",
    "Cardiac issue": "Possible angina or high BP. Suggest ECG, cardiac enzymes test.",
    "Digestive issue": "Possible gastritis or IBS. Suggest antacids, soft diet, hydration.",
    "Musculoskeletal issue": "Could be strain or arthritis. Suggest mild pain relief and rest.",
    "General / Non-specific": "No clear cause detected. Advise rest and observation."
}

def analyze_medical_text(text: str):
    """
    Analyze free-text (from doctor consultation or transcription)
    and predict a likely diagnosis category + suggestion.
    """
    if not text or not text.strip():
        return {"error": "No input text provided."}

    try:
        result = zero_shot(text, LABELS)
        best_label = result["labels"][0]
        best_score = round(result["scores"][0], 3)

        suggestion = SUGGESTIONS.get(best_label, "Further evaluation advised.")
        return {
            "diagnosis": best_label,
            "confidence": best_score,
            "ai_suggestion": suggestion
        }

    except Exception as e:
        print("⚠️ Zero-shot model error:", e)
        return {"error": str(e)}
