import sys

import pandas as pd

dataset = sys.argv[1]

df = pd.read_csv(f"data/processed/{dataset}_sequences.csv", dtype=str)
if dataset == "hdfs":
    df = df.sort_values("StartTimestamp", kind="stable")
else:
    df = df.sort_values(["StartTimestamp", "WindowId"], key=lambda col: col.astype(int), kind="stable")

n_train = int(len(df) * 0.70)
n_val = int(len(df) * 0.15)
splits = {
    "train": df.iloc[:n_train],
    "val": df.iloc[n_train:n_train + n_val],
    "test": df.iloc[n_train + n_val:],
}

for name, part in splits.items():
    part.to_csv(f"data/processed/{dataset}_{name}.csv", index=False)
    print(f"{name}: {len(part)} sekwencji, {100 * (part['Label'] == '1').mean():.2f}% anomalii")
