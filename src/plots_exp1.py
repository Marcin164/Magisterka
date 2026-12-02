import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from evaluate import count_vector, load_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = {"p1": "#2a78d6", "p2": "#eb6834", "p3": "#1baf7a", "lora": "#eda100"}
MARKERS = {"p1": "o", "p2": "s", "p3": "^", "lora": "D"}
LABELS = {"p1": "zero-shot P1", "p2": "zero-shot P2", "p3": "zero-shot P3", "lora": "LoRA"}
MODELS = {"opt-125m": "#2a78d6", "opt-350m": "#eb6834", "opt-1.3b": "#1baf7a", "opt-2.7b": "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
PARAMETERS = {"opt-125m": 125.2e6, "opt-350m": 331.2e6, "opt-1.3b": 1.3e9, "opt-2.7b": 2.7e9, "bert-base": 109.5e6}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlecolor": INK, "axes.titlesize": 11, "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
out = Path("data/results/exp1/figures")
out.mkdir(parents=True, exist_ok=True)


def pr_auc_vs_size(dataset):
    df = pd.read_csv(f"data/results/exp1/metrics_{dataset}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, scope, title in zip(axes, ["all", "novel"], ["Cały test", "Nowe wzorce"]):
        part = df[df["Scope"] == scope]
        for strategy, color in SERIES.items():
            rows = part[part["Run"].str.startswith("opt") & part["Run"].str.endswith("_" + strategy)].copy()
            if rows.empty:
                continue
            rows["Params"] = rows["Run"].str.split("_").str[0].map(PARAMETERS)
            rows = rows.sort_values("Params")
            ax.errorbar(rows["Params"], rows["PR_AUC"], yerr=[rows["PR_AUC"] - rows["PR_AUC_lo"], rows["PR_AUC_hi"] - rows["PR_AUC"]],
                        color=color, marker=MARKERS[strategy], markersize=6, linewidth=2, capsize=3, label=LABELS[strategy])
        bert = part[part["Run"] == "bert-base_lora"]
        if len(bert):
            ax.errorbar(PARAMETERS["bert-base"], bert["PR_AUC"], yerr=[bert["PR_AUC"] - bert["PR_AUC_lo"], bert["PR_AUC_hi"] - bert["PR_AUC"]],
                        color="#6250d6", marker="P", markersize=8, capsize=3, label="BERT LoRA")
        random_level = part[part["Run"] == "control-random"]["Anomalies"].iloc[0] / part["N"].iloc[0]
        ax.axhline(random_level, color=MUTED, linewidth=1, linestyle="--", label=f"losowy ({random_level:.3f})")
        length = part[part["Run"] == "control-length"]
        if len(length):
            ax.axhline(length["PR_AUC"].iloc[0], color=INK, linewidth=1, linestyle=":", label=f"sama długość ({length['PR_AUC'].iloc[0]:.3f})")
        ax.set_xscale("log")
        ax.set_xlabel("Liczba parametrów")
        ax.set_ylabel("PR-AUC")
        ax.set_title(f"{dataset.upper()}: {title} (n={part['N'].iloc[0]}, anomalii {part['Anomalies'].iloc[0]})")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.savefig(out / f"pr_auc_vs_size_{dataset}.png")


def cost_vs_size():
    df = pd.read_csv("data/results/exp1/cost.csv")
    df = df[df["Model"].str.startswith("opt")].copy()
    df["Params"] = df["Model"].map(PARAMETERS)
    df["Device"] = df["Device"].replace({"cuda": "A100", "Tesla T4": "T4"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for dataset, color, marker in [("hdfs", "#2a78d6", "o"), ("bgl", "#eb6834", "s")]:
        for device, style in [("A100", "-"), ("T4", "--")]:
            rows = df[(df["Dataset"] == dataset) & (df["Device"] == device)].sort_values("Params")
            axes[0].plot(rows["Params"], rows["MsPerSequence"] / 1000, color=color, marker=marker, markersize=6, linewidth=2, linestyle=style, label=f"{dataset.upper()}, {device} (śr. {rows['MeanTokens'].iloc[0]:.0f} tokenów)")
    rows = df[(df["Dataset"] == "hdfs") & (df["Device"] == "A100")].sort_values("Params")
    axes[1].plot(rows["Params"], rows["PeakGB"], color="#2a78d6", marker="o", markersize=6, linewidth=2)
    axes[0].set_ylabel("Sekundy na sekwencję")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Czas wnioskowania zero-shot (batch 1)")
    axes[1].set_ylabel("Szczytowa pamięć [GB]")
    axes[1].set_title("Szczytowa pamięć")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Liczba parametrów")
    fig.savefig(out / "cost_vs_size.png")


def curves_and_histograms(dataset):
    val = load_split(dataset, "val")
    test = load_split(dataset, "test")
    fig_pr, ax_pr = plt.subplots(figsize=(5.5, 4))
    keys = [m for m in MODELS if Path(f"data/results/exp1/scores/{dataset}_{m}_p1.csv").exists()]
    fig_hist, axes = plt.subplots(1, max(len(keys), 1), figsize=(3.2 * max(len(keys), 1), 3), squeeze=False)
    for ax, key in zip(axes[0], keys):
        scores = pd.read_csv(f"data/results/exp1/scores/{dataset}_{key}_p1.csv", dtype={"EventSequence": str}).set_index("EventSequence")["Score"]
        s = test["EventSequence"].map(scores).values
        y = test["Label"].values
        precision, recall, _ = precision_recall_curve(y, s)
        ax_pr.plot(recall, precision, color=MODELS[key], linewidth=2, label=key)
        bins = np.linspace(s.min(), s.max(), 40)
        ax.hist(s[y == 0], bins=bins, density=True, histtype="step", color="#2a78d6", linewidth=2, label="normalne")
        ax.hist(s[y == 1], bins=bins, density=True, histtype="step", color="#eb6834", linewidth=2, label="anomalie")
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_title(key)
        ax.set_xlabel("Wynik (P1)")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("Gęstość")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{dataset.upper()}: krzywe PR, zero-shot P1")
    ax_pr.legend(fontsize=8)
    fig_pr.savefig(out / f"pr_curves_{dataset}.png")
    fig_hist.savefig(out / f"score_hist_{dataset}.png")


for dataset in sys.argv[1:]:
    pr_auc_vs_size(dataset)
    curves_and_histograms(dataset)
if Path("data/results/exp1/cost.csv").exists():
    cost_vs_size()
