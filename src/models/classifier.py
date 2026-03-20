import os
import json
import pandas as pd
from datetime import datetime
from tqdm import tqdm
from transformers import pipeline
 
# CONFIG 
INPUT_PATH = "data/processed/clinical_notes_nlp.csv"
OUTPUT_PATH = "data/processed/clinical_notes_classified.csv"
LOG_PATH = "logs/inference_logs.jsonl"
METADATA_PATH = "metadata/model_metadata.json"

MODEL_NAME = "facebook/bart-large-mnli"

LABELS = [
    "infection",
    "cardiovascular",
    "neurology",
    "trauma",
    "liver",
    "other"
]
 
# INIT MODEL 
print("Loading model...")
classifier = pipeline(
    "zero-shot-classification",
    model=MODEL_NAME,
    device=-1  # CPU
)
 
# LOAD DATA 
print("Loading dataset...")
df = pd.read_csv(INPUT_PATH)

# Rename for clarity
df = df.rename(columns={"label": "true_label"})
 
# CREATE LOG FILE 
os.makedirs("logs", exist_ok=True)
 
# CLASSIFICATION FUNCTION 
def classify_text(text):
    result = classifier(
        text,
        candidate_labels=LABELS,
        truncation=True
    )
    return result["labels"][0], result["scores"][0]

 
# RUN INFERENCE 
print("Running inference...")

predictions = []
confidences = []

with open(LOG_PATH, "w") as log_file:
    for _, row in tqdm(df.iterrows(), total=len(df)):
        text = str(row["clean_text"])

        pred_label, confidence = classify_text(text)

        predictions.append(pred_label)
        confidences.append(confidence)

        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "subject_id": int(row["subject_id"]),
            "hadm_id": int(row["hadm_id"]),
            "true_label": row["true_label"],
            "prediction": pred_label,
            "confidence": float(confidence)
        }

        log_file.write(json.dumps(log_entry) + "\n")
 
# SAVE OUTPUT 
df["predicted_label"] = predictions
df["confidence"] = confidences

output_df = df[
    ["subject_id", "hadm_id", "clean_text", "true_label", "predicted_label", "confidence"]
]

os.makedirs("data/processed", exist_ok=True)
output_df.to_csv(OUTPUT_PATH, index=False)

print(f"Saved predictions to {OUTPUT_PATH}")
 
# SAVE METADATA 
metadata = {
    "model_name": MODEL_NAME,
    "task": "zero-shot classification",
    "labels": LABELS,
    "dataset_size": len(df),
    "version": "v0.4.0",
    "timestamp": datetime.utcnow().isoformat()
}

os.makedirs("metadata", exist_ok=True)

with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=4)

print("Metadata saved.")