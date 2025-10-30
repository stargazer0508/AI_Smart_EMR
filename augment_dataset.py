import pandas as pd
from deep_translator import GoogleTranslator
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from tqdm import tqdm
import random
import time

# Initialize translator
translator = GoogleTranslator(source='en', target='te')

def mix_telugu_english(text, telugu_text):
    """
    Create Telugu-English mixed variations to simulate real doctor speech.
    Example: 'stomach pain' + 'కడుపు నొప్పి' → 'stomach lo pain undi'
    """
    patterns = [
        f"{text} undi",                  # fever undi
        f"{text} vundi",                 # fever vundi
        f"{text} sir",                   # fever sir
        f"{text} lo pain undi",          # pain lo undi
        f"{text} ledu",                  # no {text}
        f"{telugu_text} pain undi",      # కడుపు నొప్పి pain undi
        f"{text} and {telugu_text}",     # stomach pain and కడుపు నొప్పి
        f"{telugu_text} vundi",          # జ్వరం వుంది
    ]
    return random.choice(patterns)

def augment_dataset(input_csv="conditions.csv", output_csv="conditions_augmented.csv"):
    """
    Expands your dataset by generating Telugu-English mixed consultation texts.
    Input:  conditions.csv (with columns: text, label)
    Output: conditions_augmented.csv (augmented bilingual data)
    """
    print("🌐 Starting bilingual data augmentation...")
    df = pd.read_csv(input_csv)
    augmented_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        text, label = row["text"], row["label"]

        try:
            # Translate English → Telugu
            translated = translator.translate(text)
            time.sleep(0.5)  # to avoid rate limits
        except Exception as e:
            print(f"⚠️ Translation failed for '{text}' → {e}")
            continue

        # Create Telugu-English mixed variants
        for _ in range(3):  # generate 3 variants per line
            mixed_text = mix_telugu_english(text, translated)
            augmented_rows.append({"text": mixed_text, "label": label})

        # Add original English text as well
        augmented_rows.append({"text": text, "label": label})

    # Build dataframe
    aug_df = pd.DataFrame(augmented_rows)
    aug_df.drop_duplicates(subset="text", inplace=True)
    aug_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"✅ Augmented dataset saved as '{output_csv}' with {len(aug_df)} samples.")
    print("🎯 Example rows:\n", aug_df.head())

if __name__ == "__main__":
    augment_dataset()
