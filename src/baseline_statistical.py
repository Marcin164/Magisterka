"""
Statystyczny baseline: wykrywanie anomalii metodą PCA (Principal Component
Analysis) na wektorach zliczeń zdarzeń ("bag of events") dla logów HDFS.

Metoda pochodzi z pracy, która stworzyła ten zbiór danych:
    W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan,
    "Detecting Large-Scale System Problems by Mining Console Logs",
    SOSP 2009.

Idea oryginalnej metody (w skrócie):
    1. Każda sesja (tu: blok HDFS) jest reprezentowana jako wektor liczby
       wystąpień każdego typu zdarzenia (event count vector).
    2. Na macierzy tych wektorów dopasowuje się PCA, uzyskując dwie
       podprzestrzenie: "normalną" (kilka pierwszych głównych składowych,
       tłumaczących większość wariancji normalnego ruchu) oraz "anomalii"
       (pozostałe składowe/reszta).
    3. Dla każdej próbki liczy się tzw. statystykę Q (squared prediction
       error, SPE) - kwadrat normy rzutu wektora na podprzestrzeń anomalii
       (czyli błąd rekonstrukcji po odrzuceniu głównych składowych).
       Im większy błąd, tym bardziej "nietypowy" wzorzec zdarzeń.
    4. Próg dla Q wyznacza się analitycznie ze wzoru opartego o rozkład
       chi-kwadrat (Jackson & Mudholkar, 1979), przy założonym poziomie
       istotności alpha.

UPROSZCZENIA względem oryginału (jawnie, żeby nie sugerować dokładnej
reprodukcji):
    a) Używamy `sklearn.decomposition.PCA`, która centruje dane (odejmuje
       średnią kolumnową) przed wyznaczeniem składowych głównych.
       Oryginalna metoda Xu et al. pracuje na NIEcentrowanej macierzy
       kowariancji (X^T X / (n-1) liczonej wprost na surowych zliczeniach).
       To standardowa praktyka przy PCA i nie zmienia sensu metody
       (błąd rekonstrukcji nadal mierzy, jak bardzo dana próbka odstaje od
       dominujących wzorców), ale nie jest bit-w-bit tą samą procedurą.
    b) Nie skalujemy cech (bez StandardScaler) - pracujemy na surowych
       zliczeniach, tak jak w oryginalnej metodzie i w popularnym toolkicie
       `loglizer`. Oznacza to, że zdarzenia o dużej wariancji zliczeń będą
       silniej wpływać na główne składowe - to zamierzone, zgodne z metodą
       źródłową, a nie błąd.
    c) Liczbę zachowanych składowych ("podprzestrzeń normalna") wybieramy
       przez próg skumulowanej wariancji wyjaśnionej (n_components=0.95),
       zamiast np. metody selekcji z oryginalnej pracy. To odpowiednik tego,
       co robi domyślnie `loglizer` (n_components=0.95).
    d) PRÓG KLASYFIKACJI: zamiast analitycznego wzoru na Q_alpha (który
       zakłada, że reszty PCA mają w przybliżeniu rozkład zgodny z
       założeniami chi-kwadrat - założenie wątpliwe dla mocno skośnych
       zliczeń zdarzeń w logach), wybieramy próg EMPIRYCZNIE na zbiorze
       walidacyjnym (hdfs_val.csv), jako próg maksymalizujący F1 dla klasy
       anomalia. Jest to prostsze, w pełni zgodne z metodologicznym
       wymogiem "próg dobieramy na val, nie na test", i nie opiera się na
       założeniach rozkładu, które i tak byłyby tu przybliżeniem.
    e) Zgodnie z poleceniem, PCA dopasowujemy na WSZYSTKICH próbkach
       treningowych (nie tylko normalnych) - to również standardowe
       podejście stosowane w `loglizer` dla tej metody: przy odsetku
       anomalii rzędu kilku procent PCA i tak "uczy się" głównie na
       dominującym, normalnym wzorcu ruchu.

Reprezentacja cech ("bag of events"):
    Dla każdego wiersza (bloku) budujemy wektor długości 47 (tyle, ile
    unikalnych EventId w data/processed/hdfs_templates.csv), gdzie i-ty
    wymiar to liczba wystąpień EventId=i+1 w kolumnie EventSequence danego
    wiersza. Słownik cech (kolejność wymiarów) jest wyznaczany raz, ze
    zbioru szablonów, i używany identycznie dla train/val/test.

Uwaga o wycieku danych:
    hdfs_test.csv jest używany WYŁĄCZNIE raz, na samym końcu, do policzenia
    finalnych metryk. Próg oraz liczba składowych PCA są ustalane wyłącznie
    na podstawie hdfs_train.csv / hdfs_val.csv.
"""

import os
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "data", "results")

TRAIN_PATH = os.path.join(PROCESSED_DIR, "hdfs_train.csv")
VAL_PATH = os.path.join(PROCESSED_DIR, "hdfs_val.csv")
TEST_PATH = os.path.join(PROCESSED_DIR, "hdfs_test.csv")
TEMPLATES_PATH = os.path.join(PROCESSED_DIR, "hdfs_templates.csv")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "baseline_statistical_metrics.csv")

# Poziom wariancji wyjaśnionej, jaki ma pokrywać "podprzestrzeń normalna" PCA.
# Odpowiednik domyślnej wartości używanej w toolkicie loglizer dla tej metody.
PCA_VARIANCE_THRESHOLD = 0.95


def load_event_dictionary(templates_path):
    templates = pd.read_csv(templates_path)
    event_ids = sorted(templates["EventId"].tolist())
    n_events = len(event_ids)
    expected = list(range(1, n_events + 1))
    if event_ids != expected:
        raise ValueError(
            "Nieoczekiwany zbiór EventId w hdfs_templates.csv - oczekiwano "
            f"ciągu 1..{n_events} bez dziur, otrzymano: {event_ids}"
        )
    return n_events


def build_feature_matrix(df, n_events):
    sequences = df["EventSequence"].str.split()
    row_lengths = sequences.str.len().to_numpy()
    total_tokens = int(row_lengths.sum())

    all_tokens = np.fromiter(
        (int(tok) for seq in sequences for tok in seq),
        dtype=np.int64,
        count=total_tokens,
    )
    row_ids = np.repeat(np.arange(len(df)), row_lengths)
    col_ids = all_tokens - 1

    if col_ids.min() < 0 or col_ids.max() >= n_events:
        raise ValueError(
            f"[1, {n_events}]: min={all_tokens.min()}, max={all_tokens.max()}"
        )

    data = np.ones(total_tokens, dtype=np.float64)
    matrix = coo_matrix(
        (data, (row_ids, col_ids)), shape=(len(df), n_events)
    ).tocsr()
    return matrix.toarray()


def reconstruction_error(pca, X):
    X_reconstructed = pca.inverse_transform(pca.transform(X))
    residual = X - X_reconstructed
    return np.sum(residual ** 2, axis=1)


def pick_threshold_maximizing_f1(y_val, scores_val):
    precisions, recalls, thresholds = precision_recall_curve(y_val, scores_val)
    f1s = np.where(
        (precisions + recalls) > 0,
        2 * precisions * recalls / (precisions + recalls + 1e-12),
        0.0,
    )
    best_idx = int(np.argmax(f1s[:-1]))
    return thresholds[best_idx], precisions[best_idx], recalls[best_idx], f1s[best_idx]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Wczytywanie słownika cech (EventId -> kolumna) z hdfs_templates.csv...")
    n_events = load_event_dictionary(TEMPLATES_PATH)
    print(f"  Liczba unikalnych EventId (wymiar wektora cech): {n_events}")

    print("Wczytywanie danych train/val/test...")
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)
    print(f"  train: {len(train_df)} wierszy, val: {len(val_df)}, test: {len(test_df)}")

    print("Budowanie macierzy cech 'bag of events'...")
    X_train = build_feature_matrix(train_df, n_events)
    X_val = build_feature_matrix(val_df, n_events)
    X_test = build_feature_matrix(test_df, n_events)
    y_train = train_df["Label"].to_numpy()
    y_val = val_df["Label"].to_numpy()
    y_test = test_df["Label"].to_numpy()
    print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")
    print(
        f"  Odsetek anomalii - train: {y_train.mean():.4f}, "
        f"val: {y_val.mean():.4f}, test: {y_test.mean():.4f}"
    )

    # --- Krok 1: dopasowanie PCA na CAŁYM zbiorze treningowym (normalne + anomalie) ---
    print(
        f"\nDopasowywanie PCA (n_components={PCA_VARIANCE_THRESHOLD}, "
        "próg skumulowanej wariancji wyjaśnionej) na hdfs_train.csv..."
    )
    pca = PCA(n_components=PCA_VARIANCE_THRESHOLD, svd_solver="full", random_state=42)

    train_start = time.perf_counter()
    pca.fit(X_train)
    train_time_s = time.perf_counter() - train_start

    print(
        f"  Wybrana liczba głównych składowych ('podprzestrzeń normalna'): "
        f"{pca.n_components_} / {n_events}"
    )
    print(
        f"  Skumulowana wariancja wyjaśniona: "
        f"{np.sum(pca.explained_variance_ratio_):.4f}"
    )
    print(f"  Czas dopasowania PCA: {train_time_s:.4f} s")

    # --- Krok 2: anomaly score = błąd rekonstrukcji (SPE / statystyka Q) ---
    print("\nLiczenie błędu rekonstrukcji (anomaly score) dla val i test...")
    scores_val = reconstruction_error(pca, X_val)
    scores_test = reconstruction_error(pca, X_test)

    # --- Krok 3: dobór progu WYŁĄCZNIE na val (maksymalizacja F1) ---
    threshold, val_precision, val_recall, val_f1 = pick_threshold_maximizing_f1(
        y_val, scores_val
    )
    print(
        f"  Próg wybrany na val (maks. F1): {threshold:.6f} "
        f"(val Precision={val_precision:.4f}, Recall={val_recall:.4f}, F1={val_f1:.4f})"
    )

    # --- Krok 4: JEDNORAZOWA ewaluacja na hdfs_test.csv ---
    print("\nEwaluacja na hdfs_test.csv (jednorazowo, finalne metryki)...")
    y_pred_test = (scores_test >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred_test, pos_label=1, average="binary", zero_division=0
    )
    pr_auc = average_precision_score(y_test, scores_test)

    cm = confusion_matrix(y_test, y_pred_test, labels=[0, 1])
    print("Macierz pomyłek (wiersze = prawdziwa etykieta, kolumny = predykcja):")
    print("                 pred=0 (normalny)   pred=1 (anomalia)")
    print(f"  true=0 (norm.)      {cm[0, 0]:>8d}            {cm[0, 1]:>8d}")
    print(f"  true=1 (anomalia)   {cm[1, 0]:>8d}            {cm[1, 1]:>8d}")

    print("\nFinalne metryki (hdfs_test.csv, klasa anomalia=1):")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  TrainTime_s (dopasowanie PCA): {train_time_s:.4f}")

    # --- Zapis wyniku ---
    result_row = pd.DataFrame(
        [
            {
                "Model": "PCA",
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "PR_AUC": pr_auc,
                "TrainTime_s": train_time_s,
            }
        ]
    )
    result_row.to_csv(OUTPUT_PATH, index=False)
    print(f"\nZapisano wynik do: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
