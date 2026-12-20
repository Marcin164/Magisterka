import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

N_BOOTSTRAP = 2000
PRACTICAL = 0.01
OPT_ORDER = ["opt-125m", "opt-350m", "opt-1.3b", "opt-2.7b"]
MODELS = OPT_ORDER + ["bert-base"]
SIZE_PAIRS = list(zip(OPT_ORDER, OPT_ORDER[1:])) + [("opt-125m", "opt-2.7b"), ("bert-base", "opt-125m")]
STRATEGY_PAIRS = [("p1", "fewshot"), ("fewshot", "lora"), ("lora", "full"), ("lora", "ia3")]
EXP2_STRATEGIES = ["p1", "fewshot", "lora", "full", "ia3"]
BASELINES = ["baseline-tfidf-lr", "baseline-tfidf-lr-unique", "baseline-lr", "baseline-rf", "baseline-keyword"]


def count_vector(sequence):
    return " ".join(sorted(sequence.split()))


def best_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return thresholds[np.argmax(f1[:-1])]


def best_f1(y, scores):
    precision, recall, _ = precision_recall_curve(y, scores)
    return np.max(2 * precision * recall / (precision + recall + 1e-12))


def prf(y, predicted):
    tp = np.sum(predicted & (y == 1))
    fp = np.sum(predicted & (y == 0))
    fn = np.sum(~predicted & (y == 1))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def load_split(dataset, name):
    df = pd.read_csv(f"data/processed/{dataset}_{name}.csv", dtype=str)
    df["Label"] = df["Label"].astype(int)
    df["NumEvents"] = df["NumEvents"].astype(int)
    return df


def load_runs(dataset, val, test, folders):
    runs = {}
    for folder in folders:
        for path in sorted(glob.glob(f"data/results/{folder}/scores/{dataset}_*.csv")):
            if path.endswith(".partial.csv"):
                continue
            name = os.path.basename(path)[len(dataset) + 1:-4]
            scores = pd.read_csv(path, dtype={"EventSequence": str}).set_index("EventSequence")["Score"]
            run = re.sub(r"_s\d+$", "", name)
            runs.setdefault(run, []).append((val["EventSequence"].map(scores).values, test["EventSequence"].map(scores).values))
    rng = np.random.default_rng(42)
    runs["control-random"] = [(rng.random(len(val)), rng.random(len(test)))]
    if dataset == "hdfs":
        runs["control-length"] = [(-val["NumEvents"].values.astype(float), -test["NumEvents"].values.astype(float))]
    return runs


def evaluate_scope(dataset, scope, y_val, y_test, mask, runs):
    y = y_test[mask]
    n = len(y)
    rng = np.random.default_rng(42)
    samples = {run: {"pr": [], "f1": []} for run in runs}
    thresholds = {run: [best_threshold(y_val, val_scores) for val_scores, _ in seeds] for run, seeds in runs.items()}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        for run, seeds in runs.items():
            pr, f1 = [], []
            for (_, test_scores), thr in zip(seeds, thresholds[run]):
                s = test_scores[mask][idx]
                pr.append(average_precision_score(y[idx], s))
                f1.append(prf(y[idx], s >= thr)[2])
            samples[run]["pr"].append(np.mean(pr))
            samples[run]["f1"].append(np.mean(f1))

    rows = []
    for run, seeds in runs.items():
        values = []
        for (_, test_scores), thr in zip(seeds, thresholds[run]):
            s = test_scores[mask]
            precision, recall, f1 = prf(y, s >= thr)
            values.append((average_precision_score(y, s), roc_auc_score(y, s), precision, recall, f1, best_f1(y, s), thr))
        pr_auc, roc, precision, recall, f1, best, thr = np.mean(values, axis=0)
        rows.append({
            "Dataset": dataset, "Scope": scope, "Run": run, "Seeds": len(seeds), "N": n, "Anomalies": int(y.sum()),
            "PR_AUC": pr_auc,
            "PR_AUC_lo": np.percentile(samples[run]["pr"], 2.5),
            "PR_AUC_hi": np.percentile(samples[run]["pr"], 97.5),
            "ROC_AUC": roc, "Threshold": thr, "Precision": precision, "Recall": recall, "F1": f1,
            "F1_lo": np.percentile(samples[run]["f1"], 2.5),
            "F1_hi": np.percentile(samples[run]["f1"], 97.5),
            "BestF1_diagnostic": best,
        })
    return rows, samples


def compare(dataset, scope, rows, samples, pairs):
    base = {r["Run"]: r["PR_AUC"] for r in rows}
    out = []
    for a, b in pairs:
        if a not in samples or b not in samples:
            continue
        delta = np.array(samples[b]["pr"]) - np.array(samples[a]["pr"])
        lo, hi = np.percentile(delta, [0.5, 99.5])
        out.append({
            "Dataset": dataset, "Scope": scope, "A": a, "B": b,
            "Delta_PR_AUC": base[b] - base[a], "Delta_lo99": lo, "Delta_hi99": hi,
            "Significant": lo > 0 or hi < 0, "Practical": abs(base[b] - base[a]) >= PRACTICAL,
        })
    return out


def apply_criterion(pairs):
    df = pd.DataFrame(pairs)
    if df.empty:
        return df
    df["Smaller"] = df["A"].str.split("_").str[0]
    df["Bigger"] = df["B"].str.split("_").str[0]
    df["Strategy"] = df["A"].str.split("_").str[1]
    verdicts = []
    for _, row in df.iterrows():
        same = df[(df["Scope"] == row["Scope"]) & (df["Smaller"] == row["Smaller"]) & (df["Bigger"] == row["Bigger"])]
        same = same[same["Strategy"].isin(["p1", "p2", "p3"])]
        if row["Strategy"] == "p1":
            verdicts.append(bool(row["Significant"]) and len(same) == 3 and np.sign(same["Delta_PR_AUC"]).nunique() == 1)
        elif row["Strategy"] in ["p2", "p3"]:
            verdicts.append(None)
        else:
            verdicts.append(bool(row["Significant"]))
    df["MeetsCriterion"] = verdicts
    return df


if __name__ == "__main__":
    dataset = sys.argv[1]
    exp = sys.argv[2] if len(sys.argv) > 2 else "exp1"
    train, val, test = (load_split(dataset, name) for name in ["train", "val", "test"])
    train_vectors = set(train["EventSequence"].drop_duplicates().map(count_vector))
    novel = ~test["EventSequence"].map(count_vector).isin(train_vectors).values
    if exp == "exp1":
        runs = load_runs(dataset, val, test, ["exp1"])
        strategies = sorted({run.split("_", 1)[1] for run in runs if "_" in run})
        pairs = [(f"{small}_{strategy}", f"{big}_{strategy}") for strategy in strategies for small, big in SIZE_PAIRS]
    else:
        runs = load_runs(dataset, val, test, ["exp1", "exp2"])
        runs = {run: seeds for run, seeds in runs.items() if "_" not in run or run.split("_", 1)[1] in EXP2_STRATEGIES}
        pairs = [(f"{model}_{a}", f"{model}_{b}") for model in MODELS for a, b in STRATEGY_PAIRS]
        pairs += [(baseline, f"{model}_{method}") for model in MODELS for baseline in BASELINES for method in ["lora", "full"]]
    print("przebiegi:", {run: len(seeds) for run, seeds in runs.items()})

    all_rows, all_pairs = [], []
    y_val, y_test = val["Label"].values, test["Label"].values
    for scope, mask in [("all", np.ones(len(test), dtype=bool)), ("novel", novel)]:
        rows, samples = evaluate_scope(dataset, scope, y_val, y_test, mask, runs)
        all_rows += rows
        all_pairs += compare(dataset, scope, rows, samples, pairs)
        print(f"{scope} gotowe", flush=True)

    comparisons = apply_criterion(all_pairs) if exp == "exp1" else pd.DataFrame(all_pairs)
    pd.DataFrame(all_rows).to_csv(f"data/results/{exp}/metrics_{dataset}.csv", index=False)
    comparisons.to_csv(f"data/results/{exp}/comparisons_{dataset}.csv", index=False)
    print(pd.DataFrame(all_rows)[["Scope", "Run", "N", "Anomalies", "PR_AUC", "PR_AUC_lo", "PR_AUC_hi", "ROC_AUC", "Precision", "Recall", "F1"]].round(3).to_string())
    print(comparisons.round(3).to_string())
