"""
Ewaluacja konfiguracji LLM na wierszach testowych z NOWYM wzorcem zdarzeń — takim,
którego wektor zliczeń "bag of events" nie wystąpił ani razu w hdfs_train.csv.

DLACZEGO: kanoniczna próbka N=1200 zawiera tylko 1 taki wiersz (i 0 anomalii wśród
nich), więc nie sprawdza uogólniania na nowe typy awarii — a to jest kluczowe pytanie
pracy (czy LLM, czytając tekst logów, uogólnia lepiej niż model na zliczeniach). Na
pełnym teście takich wierszy jest 89, w tym 12 anomalii. Klasyczne modele spadają tu
z F1≈0.999 do 0.857–0.909 (patrz src/baseline_classical.py).

Zbiór zapisywany jest jako data/processed/hdfs_test_novel_patterns.csv, żeby kolejne
eksperymenty (np. fine-tuning) oceniać na DOKŁADNIE tych samych wierszach.

Reguły decyzyjne raportowane obok siebie:
    - raw:  score > 0 (jak w oryginalnych eksperymentach),
    - val:  score >= próg dobrany na walidacji (data/results/llm_valthreshold_metrics.csv,
            jeśli plik istnieje).

UWAGA: 12 anomalii to bardzo mało — metryki są tu silnie zaszumione (jedna anomalia
więcej lub mniej zmienia Recall o ~8 pp.).

Uruchomienie:
    .venv/bin/python -u src/eval_novel_patterns.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_classical as bc  # noqa: E402
from llm_calibrate import check_reproduction, score_prompt  # noqa: E402
from llm_configs import RESULTS_DIR, iter_configs  # noqa: E402

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
NOVEL_SET_PATH = PROCESSED_DIR / "hdfs_test_novel_patterns.csv"
VAL_THRESHOLD_PATH = RESULTS_DIR / "llm_valthreshold_metrics.csv"
METRICS_OUTPUT_PATH = RESULTS_DIR / "llm_novel_patterns_metrics.csv"


def build_novel_set() -> pd.DataFrame:
    event_ids = bc.load_event_ids()
    train_df = bc.load_split(bc.TRAIN_PATH)
    test_df = bc.load_split(bc.TEST_PATH)
    seen = bc.unique_feature_vectors(bc.build_feature_matrix(train_df, event_ids))
    mask = bc.novel_pattern_mask(bc.build_feature_matrix(test_df, event_ids), seen)
    novel = test_df[mask].reset_index(drop=True)
    novel["Label"] = novel["Label"].astype(int)
    novel.to_csv(NOVEL_SET_PATH, index=False)
    print(f"Zbiór nowych wzorców: {len(novel)} wierszy, {novel['Label'].sum()} anomalii -> {NOVEL_SET_PATH}")
    return novel


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"Precision": p, "Recall": r, "F1": f1, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def main() -> None:
    novel = build_novel_set()
    val_thresholds = {}
    if VAL_THRESHOLD_PATH.exists():
        val_thresholds = pd.read_csv(VAL_THRESHOLD_PATH).set_index("Model")["ValThreshold"].to_dict()
    else:
        print(f"Brak {VAL_THRESHOLD_PATH.name} — raportuję tylko regułę 'raw' (score > 0).")

    rows = []
    for cfg, model, tok in iter_configs():
        print(f"\n===== {cfg.name} =====")
        if hasattr(cfg.build_prompt, "demo_block_ids"):
            assert not (cfg.build_prompt.demo_block_ids & set(novel["BlockId"])), "Demonstracje pokrywają się ze zbiorem nowych wzorców!"
        n_ids, a_ids = cfg.module.print_candidate_tokenization(tok)
        check_reproduction(cfg.module, model, tok, pd.read_csv(cfg.test_predictions_path, dtype={"BlockId": str}),
                           cfg.build_prompt, n_ids, a_ids, cfg.name)

        records = []
        for row in novel.itertuples(index=False):
            lp_n, lp_a = score_prompt(cfg.module, model, tok, cfg.build_prompt(row.EventSequence.split()), n_ids, a_ids)
            records.append({"BlockId": row.BlockId, "TrueLabel": int(row.Label), "AnomalyScore": lp_a - lp_n,
                            "LogProbNormal": lp_n, "LogProbAnomaly": lp_a})
        preds = pd.DataFrame(records)
        preds.to_csv(RESULTS_DIR / f"llm_novel_{cfg.slug}_predictions.csv", index=False)

        y, s = preds["TrueLabel"].to_numpy(), preds["AnomalyScore"].to_numpy()
        pr_auc = average_precision_score(y, s)
        rules = [("raw (score>0)", None, (s > 0).astype(int))]
        if cfg.name in val_thresholds:
            thr = val_thresholds[cfg.name]
            rules.append(("val-threshold", thr, (s >= thr).astype(int)))
        for rule, thr, y_pred in rules:
            m = metrics(y, y_pred)
            rows.append({"Model": cfg.name, "Rule": rule, "Threshold": thr, "N": len(y), "Anomalies": int(y.sum()),
                         **m, "PR_AUC": pr_auc})
            print(f"  {rule:15} P={m['Precision']:.3f} R={m['Recall']:.3f} F1={m['F1']:.3f} "
                  f"(TP={m['TP']} FP={m['FP']} FN={m['FN']}) | PR-AUC={pr_auc:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(METRICS_OUTPUT_PATH, index=False)
    print(f"\nZapisano: {METRICS_OUTPUT_PATH}\n")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
