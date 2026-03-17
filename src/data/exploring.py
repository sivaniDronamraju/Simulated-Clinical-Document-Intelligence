import pandas as pd

df = pd.read_csv("data/raw/structured_medical_records.csv")

# 1. Look at a few full reports (not truncated)
for i in range(3):
    print("\n" + "="*50)
    print(df.loc[i, "medical_report"][:1000])  # first 1000 chars

# 2. Check how many notes per admission
counts = df.groupby(["subject_id", "hadm_id"]).size()
print("\nMax notes per admission:", counts.max())
print("Average notes per admission:", counts.mean())

# 3. Look at one admission with multiple notes
multi = counts[counts > 1].index[0]
sample = df[(df.subject_id == multi[0]) & (df.hadm_id == multi[1])]

print("\n--- MULTI NOTE SAMPLE ---")
for txt in sample["medical_report"].head(3):
    print("\n--- NOTE ---")
    print(txt[:500])



sample = df[(df.subject_id == 10076) & (df.hadm_id == 198503)]

print(sample[["adm_date", "adm_time"]].head(10))