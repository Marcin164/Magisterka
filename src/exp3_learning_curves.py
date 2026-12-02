import os
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline

from evaluate import count_vector, load_split
from prompts import load_templates

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FRACTIONS = [0.01, 0.1, 0.3, 1.0]
SEEDS = [0, 1, 2]
COLORS = {"tfidf-lr": "#0b0b0b", "opt-125m_full": "#1baf7a"}
LABELS = {"tfidf-lr": "TF-IDF+LR", "opt-125m_full": "OPT-125M pełny FT"}


def llm_path(dataset, fraction, seed):
    if fraction == 1.0:
        return f"data/results/exp2/scores/{dataset}_opt-125m_full_s{seed}.csv"
    return f"data/results/exp3/scores/{dataset}_opt-125m_full_f{fraction}_s{seed}.csv"


rows = []
for dataset in ["hdfs", "bgl"]:
    train, test = load_split(dataset, "train"), load_split(dataset, "test")
    unique_train = (train.groupby("EventSequence")["Label"].mean() > 0.5).astype(int).reset_index()
    novel = ~test["EventSequence"].map(count_vector).isin(set(unique_train["EventSequence"].map(count_vector))).values
    y = test["Label"].values
    templates = load_templates(dataset)
    test_words = test["EventSequence"].map(lambda s: " ".join(templates[e] for e in s.split()))
    for fraction in FRACTIONS:
        for seed in SEEDS:
            part = unique_train.sample(round(fraction * len(unique_train)), random_state=seed)
            detector = make_pipeline(TfidfVectorizer(), LogisticRegression(class_weight="balanced", max_iter=5000))
            detector.fit(part["EventSequence"].map(lambda s: " ".join(templates[e] for e in s.split())), part["Label"])
            results = {"tfidf-lr": detector.decision_function(test_words)}
            if os.path.exists(llm_path(dataset, fraction, seed)):
                scores = pd.read_csv(llm_path(dataset, fraction, seed), dtype={"EventSequence": str}).set_index("EventSequence")["Score"]
                results["opt-125m_full"] = test["EventSequence"].map(scores).values
            for method, s in results.items():
                rows.append({
                    "Dataset": dataset, "Method": method, "Fraction": fraction, "TrainRows": len(part),
                    "TrainAnomalies": int(part["Label"].sum()), "Seed": seed,
                    "PR_AUC": average_precision_score(y, s), "PR_AUC_novel": average_precision_score(y[novel], s[novel]),
                })
            print(rows[-1], flush=True)

df = pd.DataFrame(rows)
Path("data/results/exp3/figures").mkdir(parents=True, exist_ok=True)
df.to_csv("data/results/exp3/learning_curves.csv", index=False)
summary = df.groupby(["Dataset", "Method", "Fraction", "TrainRows"])[["PR_AUC", "PR_AUC_novel"]].agg(["mean", "std", "count"])
print(summary.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, dataset in zip(axes, ["hdfs", "bgl"]):
    for method, color in COLORS.items():
        part = df[(df["Dataset"] == dataset) & (df["Method"] == method)].groupby("Fraction")
        if part.ngroups == 0:
            continue
        mean, std, n = part["PR_AUC"].mean(), part["PR_AUC"].std().fillna(0), part["TrainRows"].mean()
        ax.errorbar(n, mean, yerr=std, color=color, marker="o", linewidth=2, capsize=3, label=LABELS[method])
        novel_mean = part["PR_AUC_novel"].mean()
        ax.plot(n, novel_mean, color=color, marker="o", linewidth=1, linestyle="--", alpha=0.6, label=f"{LABELS[method]}, nowe wzorce")
    ax.set_xscale("log")
    ax.set_xlabel("Liczba unikalnych sekwencji treningowych")
    ax.set_ylabel("PR-AUC (test)")
    ax.set_title(f"{dataset.upper()}: krzywe uczenia")
    ax.grid(True, color="#e6e5e0")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
fig.savefig("data/results/exp3/figures/learning_curves.png", dpi=200, bbox_inches="tight")
