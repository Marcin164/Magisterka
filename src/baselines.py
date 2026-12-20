import itertools
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from prompts import load_templates

dataset = sys.argv[1]
Path("data/results/exp2/scores").mkdir(parents=True, exist_ok=True)

train = pd.read_csv(f"data/processed/{dataset}_train.csv", usecols=["EventSequence", "Label"], dtype={"EventSequence": str})
val = pd.read_csv(f"data/processed/{dataset}_val.csv", usecols=["EventSequence", "Label"], dtype={"EventSequence": str})
test = pd.read_csv(f"data/processed/{dataset}_test.csv", usecols=["EventSequence"], dtype=str)
unique_train = (train.groupby("EventSequence")["Label"].mean() > 0.5).astype(int).reset_index()
sequences = pd.concat([val["EventSequence"], test["EventSequence"]]).drop_duplicates()
templates = load_templates(dataset)


def to_words(sequence):
    return " ".join(templates[event] for event in sequence.split())


def dense(x):
    return x.toarray()


def event_counts():
    return CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)


KEYWORDS = ["error", "exception", "fail", "fatal", "critical", "severe", "corrupt", "panic", "abort"]
RF_GRID = {"n_estimators": [100, 300], "max_depth": [None, 20], "min_samples_leaf": [1, 5], "max_features": ["sqrt", None]}


class KeywordRule:
    def fit(self, x, y=None):
        self.flagged = {e for e, text in templates.items() if any(k in text.lower() for k in KEYWORDS)}
        return self

    def score(self, x):
        return np.array([int(any(e in self.flagged for e in s.split())) for s in x])


def tune_rf(x_train, y_train):
    vectorizer = event_counts().fit(x_train)
    x_fit, x_val = vectorizer.transform(x_train), vectorizer.transform(val["EventSequence"])
    best = None
    for values in itertools.product(*RF_GRID.values()):
        params = dict(zip(RF_GRID, values))
        forest = RandomForestClassifier(class_weight="balanced", random_state=0, n_jobs=-1, **params).fit(x_fit, y_train)
        ap = average_precision_score(val["Label"], forest.predict_proba(x_val)[:, 1])
        print("rf", params, round(ap, 4), flush=True)
        if best is None or ap > best[0]:
            best = (ap, params, forest)
    print(f"rf najlepsze ({dataset}):", best[1], "PR-AUC walidacja:", round(best[0], 4), flush=True)
    return make_pipeline(vectorizer, best[2])


models = {
    "pca": make_pipeline(event_counts(), FunctionTransformer(dense), PCA(n_components=0.95, random_state=0)),
    "lr": make_pipeline(event_counts(), LogisticRegression(class_weight="balanced", max_iter=5000)),
    "dt": make_pipeline(event_counts(), DecisionTreeClassifier(class_weight="balanced", random_state=0)),
    "svm": make_pipeline(event_counts(), LinearSVC(class_weight="balanced", max_iter=10000)),
    "tfidf-lr": make_pipeline(TfidfVectorizer(), LogisticRegression(class_weight="balanced", max_iter=5000)),
    "tfidf-lr-unique": make_pipeline(TfidfVectorizer(), LogisticRegression(class_weight="balanced", max_iter=5000)),
    "keyword": KeywordRule(),
    "rf": None,
}
names = sys.argv[2:] or list(models)


def score(name, model, x):
    if name == "pca":
        counts = model[:-1].transform(x)
        pca = model[-1]
        return ((counts - pca.inverse_transform(pca.transform(counts))) ** 2).sum(axis=1)
    if name == "keyword":
        return model.score(x)
    if name in ["dt", "rf"]:
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


cost = []
for name in names:
    model = models[name]
    data = unique_train if name == "tfidf-lr-unique" else train
    x_train = data["EventSequence"].map(to_words) if name.startswith("tfidf") else data["EventSequence"]
    x_eval = sequences.map(to_words) if name.startswith("tfidf") else sequences
    start = time.time()
    if name == "rf":
        model = tune_rf(x_train, data["Label"])
    else:
        model.fit(x_train, data["Label"])
    train_seconds = time.time() - start
    start = time.time()
    scores = score(name, model, x_eval)
    eval_seconds = time.time() - start
    pd.DataFrame({"EventSequence": sequences.values, "Score": scores}).to_csv(f"data/results/exp2/scores/{dataset}_baseline-{name}.csv", index=False)
    cost.append({
        "Dataset": dataset, "Method": f"baseline-{name}", "Device": "cpu", "TrainRows": len(data),
        "TrainSeconds": train_seconds, "MsPerSequence": 1000 * eval_seconds / len(sequences), "SizeKB": len(pickle.dumps(model)) / 1000,
    })
    print(cost[-1], flush=True)

path = "data/results/exp2/baseline_cost.csv"
old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["Dataset", "Method"])
old = old[(old["Dataset"] != dataset) | ~old["Method"].isin([f"baseline-{name}" for name in names])]
pd.concat([old, pd.DataFrame(cost)]).to_csv(path, index=False)
