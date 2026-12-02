from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STRATEGIES = {"p1": "zero-shot P1", "fewshot": "few-shot", "lora": "LoRA", "full": "pełny FT", "ia3": "IA³"}
COLORS = {"p1": "#2a78d6", "fewshot": "#6250d6", "lora": "#eda100", "full": "#1baf7a", "ia3": "#eb6834"}
MODELS = ["opt-125m", "opt-350m", "opt-1.3b", "opt-2.7b", "bert-base"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlecolor": INK, "axes.titlesize": 11, "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
out = Path("data/results/exp2/figures")
out.mkdir(parents=True, exist_ok=True)


def strategies():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    width = 0.16
    for ax, dataset in zip(axes, ["hdfs", "bgl"]):
        df = pd.read_csv(f"data/results/exp2/metrics_{dataset}.csv")
        df = df[df["Scope"] == "all"].set_index("Run")
        for i, (strategy, label) in enumerate(STRATEGIES.items()):
            x, y, lo, hi = [], [], [], []
            for m, model in enumerate(MODELS):
                run = f"{model}_{strategy}"
                if run in df.index:
                    x.append(m + (i - 2) * width)
                    y.append(df.loc[run, "PR_AUC"])
                    lo.append(df.loc[run, "PR_AUC"] - df.loc[run, "PR_AUC_lo"])
                    hi.append(df.loc[run, "PR_AUC_hi"] - df.loc[run, "PR_AUC"])
            ax.bar(x, y, width, yerr=[lo, hi], color=COLORS[strategy], label=label, capsize=2, error_kw={"elinewidth": 0.8})
        ax.axhline(df.loc["baseline-tfidf-lr", "PR_AUC"], color=INK, linewidth=1, linestyle=":", label="TF-IDF+LR (wszystkie wiersze)")
        ax.axhline(df.loc["baseline-tfidf-lr-unique", "PR_AUC"], color=INK, linewidth=1, linestyle="-.", label="TF-IDF+LR (unikalne)")
        random_level = df.loc["control-random", "Anomalies"] / df.loc["control-random", "N"]
        ax.axhline(random_level, color=MUTED, linewidth=1, linestyle="--", label="losowy")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS)
        ax.set_title(f"{dataset.upper()}: strategie adaptacji")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("PR-AUC")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    fig.savefig(out / "strategies.png")


def quality_vs_params():
    cost = pd.read_csv("data/results/exp2/cost_table.csv")
    part = cost[(cost["Dataset"] == "bgl") & cost["Method"].isin(["lora", "full", "ia3"])].drop_duplicates(["Model", "Method"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for method in ["lora", "full", "ia3"]:
        rows = part[part["Method"] == method]
        ax.scatter(rows["TrainableParams"], rows["PR_AUC"], color=COLORS[method], s=45, label=STRATEGIES[method], zorder=3)
        for _, row in rows.iterrows():
            ax.annotate(row["Model"], (row["TrainableParams"], row["PR_AUC"]), fontsize=7, color=MUTED, xytext=(4, 3), textcoords="offset points")
    metrics = pd.read_csv("data/results/exp2/metrics_bgl.csv").query("Scope == 'all'").set_index("Run")["PR_AUC"]
    ax.axhline(metrics["baseline-tfidf-lr"], color=INK, linewidth=1, linestyle=":", label=f"TF-IDF+LR, wszystkie wiersze ({metrics['baseline-tfidf-lr']:.3f})")
    ax.axhline(metrics["baseline-tfidf-lr-unique"], color=INK, linewidth=1, linestyle="-.", label=f"TF-IDF+LR, unikalne ({metrics['baseline-tfidf-lr-unique']:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("Liczba trenowanych parametrów")
    ax.set_ylabel("PR-AUC")
    ax.set_title("BGL: jakość a liczba trenowanych parametrów")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(out / "quality_vs_params_bgl.png")


strategies()
quality_vs_params()
