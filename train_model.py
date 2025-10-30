# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib

# 1. Load dataset from CSV
df = pd.read_csv("conditions.csv")

# Debug: show a preview
print("✅ Training data preview:")
print(df.head())

# 2. Create pipeline: TF-IDF + Naive Bayes
model = make_pipeline(TfidfVectorizer(), MultinomialNB())

# 3. Train model
model.fit(df["condition"], df["insight"])

# 4. Save model
joblib.dump(model, "ai_model.pkl")

print("✅ Model trained and saved as ai_model.pkl")
