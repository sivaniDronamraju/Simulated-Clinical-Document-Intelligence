import pandas as pd
import os


RAW_PATH = "data/raw/structured_medical_records.csv"
OUTPUT_PATH = "data/processed/clinical_notes.csv"


 
# Load Data
 
def load_data():
    return pd.read_csv(RAW_PATH)


 
# Clean Text
 
def clean_text(text):
    return str(text).replace("\n", " ").strip()


 
# Extract Diagnosis
 
def extract_diagnosis(text: str) -> str:
    text = str(text)

    if "Diagnosis:" in text:
        try:
            return text.split("Diagnosis:")[1].split("\n")[0].strip()
        except:
            return ""

    return ""


 
# Derive Label
 
def derive_label(diagnosis: str, full_text: str) -> str:
    text = (diagnosis + " " + full_text).lower()

    if any(k in text for k in ["sepsis", "infection", "pneumonia"]):
        return "infection"

    elif any(k in text for k in ["heart", "cardiac", "coronary"]):
        return "cardiovascular"

    elif any(k in text for k in ["stroke", "brain", "seizure"]):
        return "neurology"

    elif any(k in text for k in ["fracture", "trauma", "injury"]):
        return "trauma"

    elif any(k in text for k in ["hepatitis", "liver"]):
        return "liver"

    else:
        return "other"


 
# Main Pipeline

def main():
    # Load
    df = load_data()
    print("Loaded:", df.shape)

    # Extract diagnosis
    df["diagnosis"] = df["medical_report"].apply(extract_diagnosis)

    # Generate labels
    df["label"] = df.apply(
        lambda row: derive_label(row["diagnosis"], row["medical_report"]),
        axis=1
    )

    # Clean text
    df["clinical_note"] = df["medical_report"].apply(clean_text)

    # Final dataset
    final_df = df[["subject_id", "hadm_id", "clinical_note", "label"]]

    # Save
    os.makedirs("data/processed", exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)

    print("\nSaved dataset to:", OUTPUT_PATH)
    print("Final shape:", final_df.shape)

    # Label distribution (important check)
    print("\nLabel Distribution:")
    print(final_df["label"].value_counts())


if __name__ == "__main__":
    main()