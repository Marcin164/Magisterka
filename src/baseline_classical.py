"""
Klasyczne baseline'y ML (nadzorowane) dla wykrywania anomalii w sekwencjach zdarzeń HDFS.

Modele: LogisticRegression, DecisionTreeClassifier, LinearSVC (wszystkie z class_weight='balanced'
ze względu na silny niebalans klas, ~3% anomalii w train).

Cechy: wektor zliczeń "bag of events" o długości 47 (jeden wymiar na EventId ze słownika
hdfs_templates.csv) — standardowa reprezentacja używana w klasycznych baseline'ach dla tego
zadania (np. loglizer).

Podział chronologiczny (train/val/test) jest już gotowy w plikach wejściowych i NIE jest tu
zmieniany. Dobór hiperparametrów odbywa się WYŁĄCZNIE na val. Zbiór test jest użyty raz, na
samym końcu, tylko do raportowania finalnych metryk.

Uruchomienie:
    .venv/bin/python src/baseline_classical.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "data" / "results"

TRAIN_PATH = PROCESSED_DIR / "hdfs_train.csv"
VAL_PATH = PROCESSED_DIR / "hdfs_val.csv"
TEST_PATH = PROCESSED_DIR / "hdfs_test.csv"
TEMPLATES_PATH = PROCESSED_DIR / "hdfs_templates.csv"

OUTPUT_PATH = RESULTS_DIR / "baseline_classical_metrics.csv"

RANDOM_STATE = 42


def load_event_ids() -> list[int]:
    """Wczytuje słownik EventId z hdfs_templates.csv (47 unikalnych szablonów Drain3)."""
    templates = pd.read_csv(TEMPLATES_PATH)
    event_ids = sorted(templates["EventId"].astype(int).unique().tolist())
    return event_ids


def build_feature_matrix(df: pd.DataFrame, event_ids: list[int]) -> np.ndarray:
    """
    Buduje macierz cech "bag of events": dla każdego wiersza wektor zliczeń o długości
    len(event_ids), gdzie wymiar i = liczba wystąpień event_ids[i] w EventSequence.
    """
    index = {eid: i for i, eid in enumerate(event_ids)}
    n_rows = len(df)
    n_features = len(event_ids)
    X = np.zeros((n_rows, n_features), dtype=np.float64)

    for row_i, seq_str in enumerate(df["EventSequence"].astype(str).values):
        tokens = seq_str.split()
        for tok in tokens:
            eid = int(tok)
            col = index.get(eid)
            if col is not None:
                X[row_i, col] += 1.0
            # Jeśli w sekwencji pojawi się EventId spoza słownika (nie powinno się zdarzyć,
            # bo słownik pochodzi z tego samego przebiegu Drain3), po prostu je ignorujemy
            # zamiast wywalać błąd — to nie zmienia semantyki "bag of events".

    return X


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"BlockId": str, "EventSequence": str})
    return df


def unique_feature_vectors(X: np.ndarray) -> set[tuple[float, ...]]:
    """Zbiór unikalnych wektorów cech (jako krotki, żeby były hashowalne)."""
    return {tuple(row) for row in X}


def novel_pattern_mask(X_test: np.ndarray, train_vectors: set[tuple[float, ...]]) -> np.ndarray:
    """
    True dla wierszy testowych, których wektor cech "bag of events" NIE wystąpił
    ani razu w treningu — czyli genuinie nowy wzorzec zliczeń, a nie coś, co model
    mógł po prostu "zapamiętać" z treningu. Reprezentacja 47-wymiarowa ma bardzo
    niską kardynalność (patrz komentarz w main()), więc większość wierszy testowych
    ma wektor identyczny z jakimś z treningu — ten podzbiór mierzy realną
    generalizację, nie odczyt z zapamiętanej tabeli wzorców.
    """
    return np.array([tuple(row) not in train_vectors for row in X_test])


def evaluate_on_test(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    novel_mask: np.ndarray,
) -> dict:
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    pr_auc = average_precision_score(y_true, scores)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"\n=== {name} ===")
    print("Macierz pomyłek (wiersze=prawda [0,1], kolumny=predykcja [0,1]):")
    print(cm)
    tn, fp, fn, tp = cm.ravel()
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"Precision (anomalia=1): {precision:.4f}")
    print(f"Recall    (anomalia=1): {recall:.4f}")
    print(f"F1        (anomalia=1): {f1:.4f}")
    print(f"PR-AUC:                 {pr_auc:.4f}")

    if recall == 0.0:
        print(
            f"UWAGA: recall=0 dla modelu {name} — model nigdy nie wykrywa anomalii mimo "
            f"class_weight='balanced'. To sygnał problemu, wymaga zbadania."
        )

    result = {
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "PR_AUC": pr_auc,
    }

    # Ostrzejsza, uczciwsza metryka: wydajność WYŁĄCZNIE na wierszach testowych,
    # których wektor cech nie wystąpił w treningu (patrz novel_pattern_mask) — bo
    # przy tylko 557 unikalnych wektorach cech w całym train+test, nagłówkowe
    # metryki powyżej w dużej mierze odzwierciedlają odczyt z zapamiętanej tabeli
    # znanych wzorców, nie generalizację do nowych.
    n_novel = int(novel_mask.sum())
    if n_novel > 0:
        y_true_novel, y_pred_novel = y_true[novel_mask], y_pred[novel_mask]
        precision_novel = precision_score(y_true_novel, y_pred_novel, pos_label=1, zero_division=0)
        recall_novel = recall_score(y_true_novel, y_pred_novel, pos_label=1, zero_division=0)
        f1_novel = f1_score(y_true_novel, y_pred_novel, pos_label=1, zero_division=0)
        n_novel_anomaly = int(y_true_novel.sum())
        print(
            f"\n--- Podzbiór 'nowy wzorzec' (wektor cech niewidziany w treningu): "
            f"n={n_novel}, w tym anomalii={n_novel_anomaly} ---"
        )
        print(f"Precision_novel: {precision_novel:.4f}")
        print(f"Recall_novel:    {recall_novel:.4f}")
        print(f"F1_novel:        {f1_novel:.4f}")
    else:
        precision_novel = recall_novel = f1_novel = float("nan")
        n_novel_anomaly = 0
        print("\n--- Podzbiór 'nowy wzorzec': brak takich wierszy w teście ---")

    result.update(
        {
            "N_novel": n_novel,
            "N_novel_anomaly": n_novel_anomaly,
            "Precision_novel": precision_novel,
            "Recall_novel": recall_novel,
            "F1_novel": f1_novel,
        }
    )
    return result


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Wczytywanie słownika EventId z hdfs_templates.csv...")
    event_ids = load_event_ids()
    n_features = len(event_ids)
    print(f"Liczba unikalnych EventId (wymiarów cech): {n_features}")

    print("\nWczytywanie danych (train/val/test)...")
    t0 = time.time()
    train_df = load_split(TRAIN_PATH)
    val_df = load_split(VAL_PATH)
    test_df = load_split(TEST_PATH)
    print(f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}  "
          f"(wczytano w {time.time() - t0:.1f}s)")

    print("\nBudowanie macierzy cech 'bag of events'...")
    t0 = time.time()
    X_train = build_feature_matrix(train_df, event_ids)
    X_val = build_feature_matrix(val_df, event_ids)
    X_test = build_feature_matrix(test_df, event_ids)
    print(f"X_train={X_train.shape}  X_val={X_val.shape}  X_test={X_test.shape}  "
          f"(zbudowano w {time.time() - t0:.1f}s)")

    y_train = train_df["Label"].astype(int).values
    y_val = val_df["Label"].astype(int).values
    y_test = test_df["Label"].astype(int).values

    print(f"\nRozkład klas: train anomalii={y_train.mean()*100:.2f}%  "
          f"val anomalii={y_val.mean()*100:.2f}%  test anomalii={y_test.mean()*100:.2f}%")

    # Analiza kardynalności cech: reprezentacja "bag of events" (47 wymiarów) ma
    # bardzo mało unikalnych wektorów względem liczby wierszy, więc znaczna część
    # zbioru testowego to wektory cech IDENTYCZNE z czymś już widzianym w treningu.
    # Dla takich wierszy klasyfikator efektywnie robi odczyt z zapamiętanej tabeli,
    # nie generalizuje — dlatego osobno raportujemy metryki na podzbiorze wierszy
    # testowych z genuinie NOWYM wzorcem cech (patrz evaluate_on_test).
    print("\nAnaliza kardynalności cech 'bag of events'...")
    train_vectors = unique_feature_vectors(X_train)
    test_vectors = unique_feature_vectors(X_test)
    novel_mask = novel_pattern_mask(X_test, train_vectors)
    print(f"Unikalnych wektorów cech w train: {len(train_vectors)} (na {len(X_train)} wierszy)")
    print(f"Unikalnych wektorów cech w test:  {len(test_vectors)} (na {len(X_test)} wierszy)")
    print(
        f"Wiersze testowe z NOWYM wzorcem (niewidzianym w train): {novel_mask.sum()} / {len(X_test)} "
        f"({100 * novel_mask.mean():.2f}%)"
    )

    results = []

    # ------------------------------------------------------------------
    # 1) Logistic Regression
    # ------------------------------------------------------------------
    # Dobór C na val: kilka kandydatów, wybieramy najlepszy F1(anomalia) na val.
    print("\n--- Dobór hiperparametru C dla LogisticRegression na val ---")
    best_c, best_val_f1 = None, -1.0
    for c in [0.01, 0.1, 1.0, 10.0]:
        clf = LogisticRegression(
            C=c, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, pos_label=1, zero_division=0)
        print(f"  C={c:<6} val F1(anomalia)={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1, best_c = val_f1, c
    print(f"Wybrano C={best_c} (val F1={best_val_f1:.4f})")

    t0 = time.time()
    lr = LogisticRegression(
        C=best_c, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
    )
    lr.fit(X_train, y_train)
    lr_train_time = time.time() - t0
    lr_pred = lr.predict(X_test)
    lr_scores = lr.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate_on_test("LogisticRegression", y_test, lr_pred, lr_scores, novel_mask)
    lr_metrics["TrainTime_s"] = lr_train_time
    results.append(lr_metrics)
    print(f"Czas treningu LogisticRegression: {lr_train_time:.2f}s")

    # ------------------------------------------------------------------
    # 2) Decision Tree
    # ------------------------------------------------------------------
    print("\n--- Dobór hiperparametru max_depth dla DecisionTreeClassifier na val ---")
    best_depth, best_val_f1 = None, -1.0
    for depth in [3, 5, 8, 12, None]:
        clf = DecisionTreeClassifier(
            max_depth=depth, class_weight="balanced", random_state=RANDOM_STATE
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, pos_label=1, zero_division=0)
        print(f"  max_depth={str(depth):<6} val F1(anomalia)={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1, best_depth = val_f1, depth
    print(f"Wybrano max_depth={best_depth} (val F1={best_val_f1:.4f})")

    t0 = time.time()
    dt = DecisionTreeClassifier(
        max_depth=best_depth, class_weight="balanced", random_state=RANDOM_STATE
    )
    dt.fit(X_train, y_train)
    dt_train_time = time.time() - t0
    dt_pred = dt.predict(X_test)
    dt_scores = dt.predict_proba(X_test)[:, 1]
    dt_metrics = evaluate_on_test("DecisionTree", y_test, dt_pred, dt_scores, novel_mask)
    dt_metrics["TrainTime_s"] = dt_train_time
    results.append(dt_metrics)
    print(f"Czas treningu DecisionTree: {dt_train_time:.2f}s")

    # ------------------------------------------------------------------
    # 3) Linear SVC
    # ------------------------------------------------------------------
    print("\n--- Dobór hiperparametru C dla LinearSVC na val ---")
    best_c_svc, best_val_f1 = None, -1.0
    for c in [0.01, 0.1, 1.0, 10.0]:
        clf = LinearSVC(
            C=c, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE, dual="auto"
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, pos_label=1, zero_division=0)
        print(f"  C={c:<6} val F1(anomalia)={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1, best_c_svc = val_f1, c
    print(f"Wybrano C={best_c_svc} (val F1={best_val_f1:.4f})")

    t0 = time.time()
    svc = LinearSVC(
        C=best_c_svc, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE, dual="auto"
    )
    svc.fit(X_train, y_train)
    svc_train_time = time.time() - t0
    svc_pred = svc.predict(X_test)
    svc_scores = svc.decision_function(X_test)  # LinearSVC nie ma predict_proba
    svc_metrics = evaluate_on_test("LinearSVC", y_test, svc_pred, svc_scores, novel_mask)
    svc_metrics["TrainTime_s"] = svc_train_time
    results.append(svc_metrics)
    print(f"Czas treningu LinearSVC: {svc_train_time:.2f}s")

    # ------------------------------------------------------------------
    # Zapis wyników
    # ------------------------------------------------------------------
    out_df = pd.DataFrame(
        results,
        columns=[
            "Model", "Precision", "Recall", "F1", "PR_AUC", "TrainTime_s",
            "N_novel", "N_novel_anomaly", "Precision_novel", "Recall_novel", "F1_novel",
        ],
    )
    out_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nZapisano wyniki do: {OUTPUT_PATH}")
    print(out_df.to_string(index=False))

    # Kontrola sanity: recall nie może być zerowy/bliski zeru dla żadnego modelu.
    low_recall = out_df[out_df["Recall"] < 0.05]
    if not low_recall.empty:
        print(
            "\nOSTRZEŻENIE: poniższe modele mają recall < 0.05 dla klasy anomalia mimo "
            "class_weight='balanced' — wymaga to dalszego zbadania:"
        )
        print(low_recall.to_string(index=False))
    else:
        print("\nSanity check OK: żaden model nie ma recall bliskiego zeru dla klasy anomalia.")


if __name__ == "__main__":
    main()
