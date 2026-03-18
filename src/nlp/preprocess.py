import os
import logging
import pandas as pd
 
# CONFIG 
INPUT_PATH = "data/processed/clinical_notes.csv"
OUTPUT_PATH = "data/processed/clinical_notes_nlp.csv"
MAX_CHAR_LENGTH = 2000

 
# LOGGING SETUP 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

 
# LOAD DATA 
def load_data(path: str) -> pd.DataFrame:
    logging.info(f"Loading dataset from {path}")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    df = pd.read_csv(path)
    logging.info(f"Loaded dataset shape: {df.shape}")
    
    return df

 
# TEXT CLEANING 
def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""

    # Lowercase
    text = text.lower()

    # Remove newlines
    text = text.replace("\n", " ")

    # Normalize whitespace
    text = " ".join(text.split())

    return text

 
# TRUNCATION 
def truncate_text(text: str, max_length: int = MAX_CHAR_LENGTH) -> str:
    if len(text) > max_length:
        return text[:max_length]
    return text

 
# PREPROCESS PIPELINE 
def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    logging.info("Starting NLP preprocessing...")

    df = df.copy()

    # Clean text
    df["clean_text"] = df["clinical_note"].apply(clean_text)

    # Truncate text
    df["clean_text"] = df["clean_text"].apply(truncate_text)

    logging.info("Text cleaning and truncation complete.")

    return df

 
# SAVE DATA 
def save_data(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    df.to_csv(path, index=False)
    logging.info(f"Saved processed dataset to {path}")
    logging.info(f"Final shape: {df.shape}")

 
# MAIN EXECUTION 
def main():
    df = load_data(INPUT_PATH)

    df_processed = preprocess_dataframe(df)

    save_data(df_processed, OUTPUT_PATH)


if __name__ == "__main__":
    main()