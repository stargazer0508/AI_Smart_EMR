# ai_insights.py
import joblib

# Load model (only once)
model = joblib.load("ai_model.pkl")

def generate_ai_insight(name: str, age: int, condition: str) -> str:
    """
    Use trained ML model to generate AI insights.
    """
    try:
        prediction = model.predict([condition])[0]
        return f"{name} ({age} yrs): {prediction}"
    except Exception as e:
        return f"Could not generate AI insight. Error: {str(e)}"
