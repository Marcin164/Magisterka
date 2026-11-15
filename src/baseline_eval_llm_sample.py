"""
Ewaluacja baseline'ów (PCA, LogisticRegression, DecisionTree, LinearSVC) na DOKŁADNIE
tej samej próbce N=1200 z hdfs_test.csv, na której oceniane są eksperymenty LLM
(BlockId z data/results/llm_zeroshot_opt125m_predictions.csv).

DLACZEGO: baseline'y raportowano na pełnym hdfs_test.csv (86 260 wierszy), a LLM-y na
próbce 1200 — tabela porównawcza mieszałaby więc dwa różne zbiory ewaluacyjne.

Modele są odtwarzane z hiperparametrami wybranymi wcześniej na val (patrz
src/baseline_classical.py i src/baseline_statistical.py), a skrypt najpierw sprawdza,
czy wynik na pełnym teście zgadza się z zapisanym — środowisko zmieniło się od tamtego
przebiegu (Python 3.12, numpy 1.26 zamiast 3.14/numpy 2.x), więc ewentualna rozbieżność
jest jawnie raportowana zamiast przemilczana.

Dodatkowo raportowany jest zakres "novel_patterns_89": wiersze testowe, których wektor
cech nie wystąpił w treningu (ten sam zbiór co w src/eval_novel_patterns.py) — jedyny
fragment testu sprawdzający uogólnianie, a nie zapamiętywanie.

Uruchomienie:
    .venv/bin/python src/baseline_eval_llm_sample.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_classical as bc  # noqa: E402
import baseline_statistical as bs  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "data" / "results"
SAMPLE_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv"
OUTPUT_PATH = RESULTS_DIR / "baseline_on_llm_sample_metrics.csv"
PREDICTIONS_OUTPUT_PATH = RESULTS_DIR / "baseline_on_llm_sample_predictions.csv"

# Hiperparametry wybrane wcześniej na val (patrz data/results/baseline_classical_metrics.csv
# i notatki w src/baseline_classical.py).
LR_C = 10.0
DT_MAX_DEPTH = None
SVC_C = 1.0
RANDOM_STATE = bc.RANDOM_STATE
REPRODUCTION_TOL = 1e-6


def metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "Precision": precision, "Recall": recall, "F1": f1,
        "PR_AUC": average_precision_score(y_true, scores),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def check_against_saved(name: str, full: dict, saved_row: pd.Series) -> None:
    diffs = {c: abs(full[c] - saved_row[c]) for c in ["Precision", "Recall", "F1", "PR_AUC"]}
    worst = max(diffs.values())
    if worst <= REPRODUCTION_TOL:
        print(f"[{name}] Pełny test odtwarza zapisane metryki (max różnica {worst:.1e}).")
    else:
        print(
            f"[{name}] UWAGA: pełny test NIE odtwarza zapisanych metryk co do {REPRODUCTION_TOL} "
            f"(różnice: {', '.join(f'{k}={v:.2e}' for k, v in diffs.items())}) — prawdopodobnie "
            f"zmiana środowiska (numpy/scipy). Metryki na próbce liczone są w obecnym środowisku."
        )


def main() -> None:
    sample_ids = set(pd.read_csv(SAMPLE_PATH, dtype={"BlockId": str})["BlockId"])

    train_df = bc.load_split(bc.TRAIN_PATH)
    val_df = bc.load_split(bc.VAL_PATH)
    test_df = bc.load_split(bc.TEST_PATH)
    in_sample = test_df["BlockId"].isin(sample_ids).to_numpy()
    assert in_sample.sum() == len(sample_ids) == 1200, f"Próbka nie pokrywa się z hdfs_test.csv: {in_sample.sum()}"

    y_train = train_df["Label"].astype(int).to_numpy()
    y_val = val_df["Label"].astype(int).to_numpy()
    y_test = test_df["Label"].astype(int).to_numpy()
    print(f"Próbka LLM w teście: {in_sample.sum()} wierszy, anomalii: {y_test[in_sample].sum()}")

    event_ids = bc.load_event_ids()
    X_train = bc.build_feature_matrix(train_df, event_ids)
    X_test = bc.build_feature_matrix(test_df, event_ids)
    novel = bc.novel_pattern_mask(X_test, bc.unique_feature_vectors(X_train))
    print(f"Nowe wzorce w teście: {novel.sum()} wierszy, anomalii: {y_test[novel].sum()}")

    saved_classical = pd.read_csv(bc.OUTPUT_PATH).set_index("Model")
    saved_pca = pd.read_csv(bs.OUTPUT_PATH).iloc[0]
    rows, pred_rows = [], []

    def record(name: str, y_pred: np.ndarray, scores: np.ndarray, saved_row: pd.Series) -> None:
        full = metrics(y_test, y_pred, scores)
        check_against_saved(name, full, saved_row)
        sub = metrics(y_test[in_sample], y_pred[in_sample], scores[in_sample])
        rows.append({"Model": name, "Scope": "full_test_86260", **full})
        rows.append({"Model": name, "Scope": "llm_sample_1200", **sub})
        nov = metrics(y_test[novel], y_pred[novel], scores[novel])
        rows.append({"Model": name, "Scope": "novel_patterns_89", **nov})
        for scope, mask in (("llm_sample_1200", in_sample), ("novel_patterns_89", novel)):
            pred_rows.append(pd.DataFrame({"Model": name, "Scope": scope, "BlockId": test_df["BlockId"][mask].to_numpy(),
                                           "TrueLabel": y_test[mask], "PredictedLabel": y_pred[mask], "Score": scores[mask]}))

    # --- PCA: dokładnie jak w baseline_statistical.py (próg dobrany na val) ---
    n_events = bs.load_event_dictionary(bs.TEMPLATES_PATH)
    X_train_pca = bs.build_feature_matrix(train_df, n_events)
    X_val_pca = bs.build_feature_matrix(val_df, n_events)
    X_test_pca = bs.build_feature_matrix(test_df, n_events)
    pca = PCA(n_components=bs.PCA_VARIANCE_THRESHOLD, svd_solver="full", random_state=42).fit(X_train_pca)
    scores_val = bs.reconstruction_error(pca, X_val_pca)
    scores_test = bs.reconstruction_error(pca, X_test_pca)
    threshold, *_ = bs.pick_threshold_maximizing_f1(y_val, scores_val)
    record("PCA", (scores_test >= threshold).astype(int), scores_test, saved_pca)

    # --- Klasyczne ML: te same ustawienia co baseline_classical.py ---
    lr = LogisticRegression(C=LR_C, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE).fit(X_train, y_train)
    record("LogisticRegression", lr.predict(X_test), lr.predict_proba(X_test)[:, 1], saved_classical.loc["LogisticRegression"])

    dt = DecisionTreeClassifier(max_depth=DT_MAX_DEPTH, class_weight="balanced", random_state=RANDOM_STATE).fit(X_train, y_train)
    record("DecisionTree", dt.predict(X_test), dt.predict_proba(X_test)[:, 1], saved_classical.loc["DecisionTree"])

    svc = LinearSVC(C=SVC_C, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE, dual="auto").fit(X_train, y_train)
    record("LinearSVC", svc.predict(X_test), svc.decision_function(X_test), saved_classical.loc["LinearSVC"])

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_PATH, index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    print(f"\nZapisano: {OUTPUT_PATH}\n")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
