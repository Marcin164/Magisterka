from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from prompts import build_prompt_ids, events_text, load_templates

LIMIT = 512


def count_vector(sequence):
    return " ".join(sorted(sequence.split()))


def visible_lines(sequence, templates, tokenizer):
    used = tokenizer("")["input_ids"]
    total = len(used)
    for i, event in enumerate(sequence.split(), 1):
        total += len(tokenizer(f"{i}. {templates[event]}\n", add_special_tokens=False)["input_ids"])
        if total > LIMIT:
            return i - 1
    return len(sequence.split())


def bgl_line_labels():
    labels = []
    with open("data/raw/BGL.log", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split(maxsplit=9)
            if len(parts) == 10:
                labels.append(parts[0] != "-")
    return labels


opt = AutoTokenizer.from_pretrained("facebook/opt-125m")
bert = AutoTokenizer.from_pretrained("bert-base-uncased")
split_rows, length_rows = [], []

for dataset in ["hdfs", "bgl"]:
    templates = load_templates(dataset)
    parts = {name: pd.read_csv(f"data/processed/{dataset}_{name}.csv", dtype=str) for name in ["train", "val", "test"]}
    train_vectors = set(parts["train"]["EventSequence"].drop_duplicates().map(count_vector))
    for name, df in parts.items():
        df["Anomaly"] = df["Label"] == "1"
        df["Novel"] = ~df["EventSequence"].map(count_vector).isin(train_vectors)
        split_rows.append({
            "Dataset": dataset,
            "Split": name,
            "Rows": len(df),
            "Anomalies": int(df["Anomaly"].sum()),
            "AnomalyPct": round(100 * df["Anomaly"].mean(), 2),
            "UniqueSequences": df["EventSequence"].nunique(),
            "NovelRows": int(df["Novel"].sum()),
            "NovelAnomalies": int((df["Novel"] & df["Anomaly"]).sum()),
            "NumEventsMedianNormal": df.loc[~df["Anomaly"], "NumEvents"].astype(int).median(),
            "NumEventsMedianAnomaly": df.loc[df["Anomaly"], "NumEvents"].astype(int).median(),
        })

    unique = pd.concat([parts["val"], parts["test"]])["EventSequence"].drop_duplicates()
    prompt_tokens = unique.map(lambda s: len(build_prompt_ids(dataset, "p1", s, templates, opt)))
    opt_tokens = unique.map(lambda s: len(opt(events_text(s, templates))["input_ids"]))
    bert_tokens = unique.map(lambda s: len(bert(events_text(s, templates))["input_ids"]))
    test = parts["test"]
    for name, tokens in [("opt_prompt_p1", prompt_tokens), ("opt_events", opt_tokens), ("bert_events", bert_tokens)]:
        lookup = dict(zip(unique, tokens))
        test_tokens = test["EventSequence"].map(lookup)
        length_rows.append({
            "Dataset": dataset,
            "Input": name,
            "UniqueSequences": len(tokens),
            "Median": tokens.median(),
            "P95": tokens.quantile(0.95),
            "Max": tokens.max(),
            "UniqueOver512": round((tokens > LIMIT).mean(), 4),
            "TestRowsOver512": round((test_tokens > LIMIT).mean(), 4),
            "TestAnomaliesOver512": round((test_tokens[test["Anomaly"]] > LIMIT).mean(), 4),
            "TestRowsMedian": test_tokens.median(),
        })

    if dataset == "bgl":
        labels = bgl_line_labels()
        for name in ["val", "test"]:
            df = parts[name][parts[name]["Anomaly"]]
            for tok_name, tok in [("opt", opt), ("bert", bert)]:
                lost = 0
                for window_id, sequence in zip(df["WindowId"].astype(int), df["EventSequence"]):
                    kept = visible_lines(sequence, templates, tok)
                    if not any(labels[window_id * 20:window_id * 20 + kept]):
                        lost += 1
                print(f"bgl {name} {tok_name}: anomalii {len(df)}, bez widocznej anomalnej linii przy limicie {LIMIT}: {lost} ({100 * lost / len(df):.1f}%)")

Path("data/results/exp1").mkdir(parents=True, exist_ok=True)
pd.DataFrame(split_rows).to_csv("data/results/exp1/input_splits.csv", index=False)
pd.DataFrame(length_rows).to_csv("data/results/exp1/input_lengths.csv", index=False)
print(pd.DataFrame(split_rows).to_string())
print(pd.DataFrame(length_rows).to_string())
