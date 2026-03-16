import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

FILES = [
    "ADMISSIONS.csv",
    "PATIENTS.csv",
    "LABEVENTS.csv",
    "D_LABITEMS.csv",
    "structured_medical_records.csv"
]


def explore_dataset(file_name):
    file_path = DATA_DIR / file_name

    df = pd.read_csv(file_path)

    print(f"\n--- {file_name} ---")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nSample rows:")
    print(df.head())
    print("\nMissing values:")
    print(df.isnull().sum().sort_values(ascending=False).head())


def main():
    for file in FILES:
        explore_dataset(file)


if __name__ == "__main__":
    main()