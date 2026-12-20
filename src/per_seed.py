import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate import count_vector, load_split

rows = []
for dataset in ["hdfs", "bgl"]:
    train, test = load_split(dataset, "train"), load_split(dataset, "test")
    y = test["Label"].values
    novel = ~test["EventSequence"].map(count_vector).isin(set(train["EventSequence"].drop_duplicates().map(count_vector))).values
    for path in sorted(glob.glob(f"data/results/*/scores/{dataset}_*.csv")):
        if path.endswith(".partial.csv"):
            continue
        name = os.path.basename(path)[len(dataset) + 1:-4]
        match = re.search(r"_s(\d+)$", name)
        scores = pd.read_csv(path, dtype={"EventSequence": str}).set_index("EventSequence")["Score"]
        s = test["EventSequence"].map(scores).values.astype(float)
        if np.isnan(s).any():
            print(f"UWAGA: brak wyników dla {int(np.isnan(s).sum())} sekwencji w {path}, pomijam")
            continue
        rows.append({
            "Dataset": dataset, "Experiment": path.split("/")[2], "Run": name[:match.start()] if match else name,
            "Seed": int(match.group(1)) if match else None,
            "PR_AUC_all": average_precision_score(y, s), "PR_AUC_novel": average_precision_score(y[novel], s[novel]),
        })

df = pd.DataFrame(rows)
df.to_csv("data/results/per_seed.csv", index=False)
summary = df.groupby(["Dataset", "Experiment", "Run"])["PR_AUC_all"].agg(["count", "mean", "std", "min", "max"]).round(4)
summary.to_csv("data/results/per_seed_summary.csv")
print(summary.to_string())
