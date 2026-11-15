"""
Baseline'y (PCA, LogisticRegression, DecisionTree, LinearSVC) dla okien BGL — ta sama
metodologia co dla HDFS (src/baseline_statistical.py, src/baseline_classical.py):

    - cechy: wektor zliczeń "bag of events" (jeden wymiar na szablon z bgl_templates.csv),
    - PCA: dopasowane na całym train, anomaly score = błąd rekonstrukcji, próg = maks. F1 na val,
    - LR / DT / LinearSVC: class_weight='balanced', hiperparametr (C / max_depth) wybrany na
      val po F1, ta sama siatka co dla HDFS,
    - test użyty raz, na końcu; dodatkowo metryki na oknach z NOWYM wzorcem (wektor cech
      niewidziany w treningu) — tak jak dla HDFS.

Różnica techniczna: BGL ma 1123 szablony (HDFS: 47), więc cechy budowane są jako macierz
rzadka CSR (gęsta float64 dla 165 tys. okien zajęłaby ~1.5 GB); PCA dostaje macierz gęstą
float32. Wyniki: data/results/baseline_bgl_metrics.csv.

Czas treningu jest jednym z mierzonych kosztów — uruchamiać na bezczynnym komputerze.

Uruchomienie:
    .venv/bin/python -u src/baseline_bgl.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_statistical as bs  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = BASE_DIR / "data" / "results" / "baseline_bgl_metrics.csv"
PREDICTIONS_OUTPUT_PATH = BASE_DIR / "data" / "results" / "baseline_bgl_predictions.csv"
RANDOM_STATE = 42


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / f"bgl_{name}.csv", dtype={"EventSequence": str})
    df["Label"] = df["Label"].astype(int)
    return df


def build_features(df: pd.DataFrame, n_events: int) -> csr_matrix:
    seqs = df["EventSequence"].str.split()
    lengths = seqs.str.len().to_numpy()
    cols = np.fromiter((int(t) - 1 for s in seqs for t in s), dtype=np.int64, count=int(lengths.sum()))
    rows = np.repeat(np.arange(len(df)), lengths)
    X = csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(df), n_events))
    X.sum_duplicates()
    return X


def row_keys(X: csr_matrix) -> list[bytes]:
    """Hashowalny klucz wektora cech (indeksy + wartości niezerowe) — bez zamiany na gęste krotki."""
    return [X.indices[X.indptr[i]:X.indptr[i + 1]].tobytes() + X.data[X.indptr[i]:X.indptr[i + 1]].tobytes()
            for i in range(X.shape[0])]


def metrics(y: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    pr_auc = average_precision_score(y, scores) if y.sum() else float("nan")
    return {"Precision": p, "Recall": r, "F1": f1, "PR_AUC": pr_auc, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def main() -> None:
    n_events = len(pd.read_csv(PROCESSED_DIR / "bgl_templates.csv"))
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    X_tr, X_va, X_te = (build_features(d, n_events) for d in (train, val, test))
    y_tr, y_va, y_te = (d["Label"].to_numpy() for d in (train, val, test))
    print(f"Cechy: {n_events} wymiarów | train {X_tr.shape[0]} | val {X_va.shape[0]} | test {X_te.shape[0]}")

    seen = set(row_keys(X_tr))
    novel = np.array([k not in seen for k in row_keys(X_te)])
    print(f"Unikalnych wektorów cech w train: {len(seen)} | okna testowe z nowym wzorcem: "
          f"{novel.sum()} / {len(novel)} (anomalii: {y_te[novel].sum()})")

    import bgl_data
    test_ids = "w" + test["WindowId"].astype(str)
    eval_masks = {name: test_ids.isin(set(df["BlockId"])).to_numpy()
                  for name, df in bgl_data.load_eval_sets().items() if name != "val1200"}
    rows, pred_rows = [], []

    def record(name: str, hyper: str, train_time: float, y_pred: np.ndarray, scores: np.ndarray) -> None:
        scopes = {"full_test": np.ones_like(novel), "novel_patterns": novel, **eval_masks}
        for scope, mask in scopes.items():
            m = metrics(y_te[mask], y_pred[mask], scores[mask])
            rows.append({"Model": name, "Scope": scope, "N": int(mask.sum()), "Anomalies": int(y_te[mask].sum()),
                         "Hyperparam": hyper, "TrainTime_s": train_time, **m})
        for scope, mask in eval_masks.items():
            pred_rows.append(pd.DataFrame({"Model": name, "Scope": scope, "BlockId": test_ids[mask].to_numpy(),
                                           "TrueLabel": y_te[mask], "PredictedLabel": y_pred[mask], "Score": scores[mask]}))
        full = rows[-len(scopes)]
        print(f"{name:18} {hyper:16} test: P={full['Precision']:.4f} R={full['Recall']:.4f} F1={full['F1']:.4f} "
              f"PR-AUC={full['PR_AUC']:.4f} | nowe wzorce F1={rows[-len(scopes) + 1]['F1']:.4f} | "
              f"test1200 F1={rows[-2]['F1']:.4f} novel1200 F1={rows[-1]['F1']:.4f} | trening {train_time:.1f}s")

    # --- PCA ---
    t0 = time.perf_counter()
    pca = PCA(n_components=bs.PCA_VARIANCE_THRESHOLD, svd_solver="full", random_state=RANDOM_STATE).fit(X_tr.toarray())
    pca_time = time.perf_counter() - t0
    s_va = bs.reconstruction_error(pca, X_va.toarray())
    s_te = bs.reconstruction_error(pca, X_te.toarray())
    thr, *_ = bs.pick_threshold_maximizing_f1(y_va, s_va)
    record("PCA", f"k={pca.n_components_}", pca_time, (s_te >= thr).astype(int), s_te)

    # --- klasyczne ML: wybór hiperparametru na val, potem jednorazowa ewaluacja na test ---
    def select_and_fit(name, grid, make, score_fn):
        best = max(grid, key=lambda h: f1_score(y_va, make(h).fit(X_tr, y_tr).predict(X_va), zero_division=0))
        t0 = time.perf_counter()
        model = make(best).fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0
        record(name, f"{grid_name[name]}={best}", train_time, model.predict(X_te), score_fn(model, X_te))

    grid_name = {"LogisticRegression": "C", "DecisionTree": "max_depth", "LinearSVC": "C"}
    select_and_fit("LogisticRegression", [0.01, 0.1, 1.0, 10.0],
                   lambda c: LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
                   lambda m, X: m.predict_proba(X)[:, 1])
    select_and_fit("DecisionTree", [3, 5, 8, 12, None],
                   lambda d: DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=RANDOM_STATE),
                   lambda m, X: m.predict_proba(X)[:, 1])
    select_and_fit("LinearSVC", [0.01, 0.1, 1.0, 10.0],
                   lambda c: LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE, dual="auto"),
                   lambda m, X: m.decision_function(X))

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_PATH, index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    print(f"\nZapisano: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
