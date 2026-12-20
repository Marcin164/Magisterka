import time

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

THRESHOLDS = [0.3, 0.4, 0.5, 0.6]
WINDOW_SIZE = 20
MASKS = [
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(R\d{2}-M\d-N[0-9A-Fa-f](?:-[A-Za-z]:J\d{2}-U\d{2})?)((?=[^A-Za-z0-9])|$)", "LOC"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})((?=[^A-Za-z0-9])|$)", "IP"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(([0-9a-fA-F]{2,}:){3,}([0-9a-fA-F]{2,}))((?=[^A-Za-z0-9])|$)", "ID"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(0x[a-f0-9A-F]+)((?=[^A-Za-z0-9])|$)", "HEX"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)([\-\+]?\d+)((?=[^A-Za-z0-9])|$)", "NUM"),
]

contents, labels, timestamps = [], [], []
with open("data/raw/BGL.log", encoding="utf-8", errors="ignore") as f:
    for line in f:
        parts = line.rstrip("\n").split(maxsplit=9)
        if len(parts) < 10:
            continue
        labels.append(0 if parts[0] == "-" else 1)
        timestamps.append(int(parts[1]))
        contents.append(parts[9])
print(f"wczytano {len(contents)} linii", flush=True)

rows = []
for threshold in THRESHOLDS:
    start_time = time.time()
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = threshold
    cfg.masking_instructions = MASKS
    miner = TemplateMiner(config=cfg)
    events = [miner.add_log_message(c)["cluster_id"] for c in contents]

    windows = pd.DataFrame([
        {"WindowId": window_id, "StartTimestamp": timestamps[start], "EventSequence": " ".join(map(str, events[start:start + WINDOW_SIZE])), "Label": int(any(labels[start:start + WINDOW_SIZE]))}
        for window_id, start in enumerate(range(0, len(events), WINDOW_SIZE))
    ]).sort_values(["StartTimestamp", "WindowId"], kind="stable")
    n_train, n_val = int(len(windows) * 0.70), int(len(windows) * 0.15)
    train, test = windows.iloc[:n_train], windows.iloc[n_train + n_val:]
    y = test["Label"].values

    train_templates = set(" ".join(train["EventSequence"]).split())
    unseen = test["EventSequence"].map(lambda s: any(e not in train_templates for e in s.split())).values
    row = {
        "SimTh": threshold, "Templates": len(miner.drain.clusters), "TemplatesInTrain": len(train_templates),
        "TestWindowsUnseenPct": round(100 * unseen.mean(), 2), "TestAnomaliesUnseenPct": round(100 * unseen[y == 1].mean(), 2),
    }

    vectorizer = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False).fit(train["EventSequence"])
    x_train, x_test = vectorizer.transform(train["EventSequence"]), vectorizer.transform(test["EventSequence"])
    models = {
        "lr": LogisticRegression(class_weight="balanced", max_iter=5000),
        "dt": DecisionTreeClassifier(class_weight="balanced", random_state=0),
        "svm": LinearSVC(class_weight="balanced", max_iter=10000),
    }
    for name, model in models.items():
        model.fit(x_train, train["Label"])
        scores = model.predict_proba(x_test)[:, 1] if name == "dt" else model.decision_function(x_test)
        row[f"PR_AUC_{name}"] = round(average_precision_score(y, scores), 4)
    row["Minutes"] = round((time.time() - start_time) / 60, 1)
    rows.append(row)
    print(row, flush=True)

pd.DataFrame(rows).to_csv("data/results/parsing_sensitivity.csv", index=False)
print(pd.DataFrame(rows).to_string())
