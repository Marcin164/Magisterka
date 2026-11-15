"""
Dobór progu decyzyjnego dla eksperymentów LLM na zbiorze WALIDACYJNYM — tą samą regułą
co w baseline PCA (src/baseline_statistical.py: pick_threshold_maximizing_f1, predykcja
anomalii gdy score >= próg).

DLACZEGO: dotychczasowe eksperymenty LLM używały stałego, niestrojonego progu 0
(log P(anomalous) > log P(normal)), podczas gdy PCA miało próg dobrany na val — tabela
porównawcza nie była uczciwa. Kalibracja bez etykiet (src/llm_calibrate.py) okazała się
na tym zadaniu krucha, więc stosujemy standardowe podejście z etykietami walidacyjnymi.

PROCEDURA (dla każdej konfiguracji: OPT-125M zero-shot, OPT-125M few-shot K=4,
OPT-350M zero-shot):
    1. Próbka N=1200 z hdfs_val.csv z zachowaniem naturalnego odsetka anomalii
       (ta sama funkcja stratified_sample i random_state co dla testu) — WSPÓLNA dla
       wszystkich konfiguracji.
    2. Scoring dokładnie tym samym promptem/modelem co oryginał (funkcje importowane
       z oryginalnych skryptów; kontrola zgodności na 5 przykładach z testu).
    3. Próg = maksimum F1 na val.
    4. Ten próg stosowany do JUŻ ZAPISANYCH score'ów testowych (test nie jest liczony
       ponownie i nie wpływa na wybór progu).

Postęp zapisywany co CHECKPOINT_EVERY przykładów do *.partial.csv — przerwany przebieg
wznawia się od miejsca przerwania, a ukończone konfiguracje są pomijane.

Uruchomienie:
    .venv/bin/python -u src/llm_val_threshold.py            # pełny przebieg (~1.7 h CPU)
    .venv/bin/python -u src/llm_val_threshold.py --limit 5  # szybki test, nic nie zapisuje
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_statistical as bs  # noqa: E402
import llm_fewshot_opt125m as fs125  # noqa: E402
import llm_zeroshot_opt125m as zs125  # noqa: E402
import llm_zeroshot_opt350m as zs350  # noqa: E402
from llm_calibrate import check_reproduction, score_prompt  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
VAL_PATH = BASE_DIR / "data" / "processed" / "hdfs_val.csv"
RESULTS_DIR = BASE_DIR / "data" / "results"
METRICS_OUTPUT_PATH = RESULTS_DIR / "llm_valthreshold_metrics.csv"

N_VAL = 1200
CHECKPOINT_EVERY = 50


def load_val_sample() -> pd.DataFrame:
    df = pd.read_csv(VAL_PATH, dtype={"BlockId": str, "EventSequence": str})
    df["Label"] = df["Label"].astype(int)
    print("Próbka walidacyjna (komunikat poniżej dotyczy hdfs_val.csv, nie testu):")
    return zs125.stratified_sample(df, N_VAL, zs125.RANDOM_STATE)


def score_val_sample(name, slug, module, model, tokenizer, build_prompt, sample, limit):
    normal_ids, anomaly_ids = module.print_candidate_tokenization(tokenizer)
    final_path = RESULTS_DIR / f"llm_val_{slug}_predictions.csv"
    partial_path = RESULTS_DIR / f"llm_val_{slug}_predictions.partial.csv"

    if limit is None and final_path.exists():
        print(f"[{name}] Znaleziono ukończony plik {final_path.name} — pomijam scoring.")
        return pd.read_csv(final_path, dtype={"BlockId": str})

    records = []
    if limit is None and partial_path.exists():
        records = pd.read_csv(partial_path, dtype={"BlockId": str}).to_dict("records")
        print(f"[{name}] Wznawiam od zapisanego postępu: {len(records)} przykładów już policzonych.")
    done = {r["BlockId"] for r in records}
    todo = sample[~sample["BlockId"].isin(done)]
    if limit is not None:
        todo = todo.iloc[:limit]

    t_start = time.time()
    for i, row in enumerate(todo.itertuples(index=False), start=1):
        lp_n, lp_a = score_prompt(module, model, tokenizer, build_prompt(row.EventSequence.split()), normal_ids, anomaly_ids)
        records.append({
            "BlockId": row.BlockId, "TrueLabel": int(row.Label),
            "AnomalyScore": lp_a - lp_n, "LogProbNormal": lp_n, "LogProbAnomaly": lp_a,
        })
        if limit is None and len(records) % CHECKPOINT_EVERY == 0:
            pd.DataFrame(records).to_csv(partial_path, index=False)
        if i % 100 == 0 or i == len(todo):
            rate = (time.time() - t_start) / i
            print(f"[{name}] {len(records)}/{len(sample) if limit is None else len(records)} | "
                  f"{rate:.2f} s/przykład | pozostało ~{rate * (len(todo) - i) / 60:.1f} min", flush=True)

    df = pd.DataFrame(records)
    if limit is None:
        assert len(df) == len(sample) and set(df["BlockId"]) == set(sample["BlockId"])
        df.to_csv(final_path, index=False)
        partial_path.unlink(missing_ok=True)
    return df


def evaluate(name, val_df, test_preds_path) -> dict:
    y_val = val_df["TrueLabel"].to_numpy().astype(int)
    s_val = val_df["AnomalyScore"].to_numpy()
    threshold, val_p, val_r, val_f1 = bs.pick_threshold_maximizing_f1(y_val, s_val)

    test = pd.read_csv(test_preds_path, dtype={"BlockId": str})
    y_test = test["TrueLabel"].to_numpy().astype(int)
    s_test = test["AnomalyScore"].to_numpy()
    y_pred = (s_test >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    row = {
        "Model": name, "N_val": len(val_df), "Val_anomalies": int(y_val.sum()),
        "ValThreshold": float(threshold), "Val_Precision": float(val_p), "Val_Recall": float(val_r),
        "Val_F1": float(val_f1), "Val_PR_AUC": average_precision_score(y_val, s_val),
        "Precision": p, "Recall": r, "F1": f1, "PR_AUC": average_precision_score(y_test, s_test),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }
    print(f"[{name}] próg z val = {threshold:+.4f} (val F1={val_f1:.4f}) -> test: "
          f"P={p:.4f} R={r:.4f} F1={f1:.4f} (TP={tp} FP={fp} FN={fn} TN={tn})")
    return row


def main(limit: int | None) -> None:
    val_sample = load_val_sample()
    test_ids = set(pd.read_csv(RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv", dtype={"BlockId": str})["BlockId"])
    assert not (set(val_sample["BlockId"]) & test_ids), "Próbka walidacyjna pokrywa się z testową!"
    template_map = zs125.load_event_templates()
    rows = []

    def save_rows():
        if limit is None and rows:
            pd.DataFrame(rows).to_csv(METRICS_OUTPUT_PATH, index=False)

    # --- OPT-125M (jeden model dla zero-shot i few-shot) ---
    model, tok = zs125.load_model_and_tokenizer()

    zs_budget = (zs125.MAX_PROMPT_TOKENS
                 - len(tok(zs125.PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
                 - len(tok(zs125.PROMPT_SUFFIX, add_special_tokens=False)["input_ids"]))

    def build_zs125(events):
        return zs125.PROMPT_PREFIX + zs125.build_sequence_text(events, template_map, tok, zs_budget)[0] + zs125.PROMPT_SUFFIX

    test_path = RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv"
    n_ids, a_ids = zs125.print_candidate_tokenization(tok)
    check_reproduction(zs125, model, tok, pd.read_csv(test_path, dtype={"BlockId": str}), build_zs125, n_ids, a_ids, "OPT-125M-zeroshot")
    val_df = score_val_sample("OPT-125M-zeroshot", "zeroshot_opt125m", zs125, model, tok, build_zs125, val_sample, limit)
    if limit is None:
        rows.append(evaluate("OPT-125M-zeroshot", val_df, test_path))
        save_rows()

    demos = fs125.select_demonstrations(fs125.load_train_data(), fs125.RANDOM_STATE)
    assert not ({d["BlockId"] for d in demos} & set(val_sample["BlockId"])), "Demonstracje pokrywają się z próbką val!"
    fewshot_prefix = fs125.build_fewshot_prefix(demos, fs125.load_event_templates(), tok)
    fs_budget = (fs125.MAX_PROMPT_TOKENS_FEWSHOT
                 - len(tok(fewshot_prefix, add_special_tokens=True)["input_ids"])
                 - len(tok(fs125.QUESTION_SUFFIX, add_special_tokens=False)["input_ids"]))

    def build_fs125(events):
        return fewshot_prefix + fs125.build_sequence_text(events, template_map, tok, fs_budget)[0] + fs125.QUESTION_SUFFIX

    test_path = RESULTS_DIR / "llm_fewshot_opt125m_predictions.csv"
    check_reproduction(fs125, model, tok, pd.read_csv(test_path, dtype={"BlockId": str}), build_fs125, n_ids, a_ids, "OPT-125M-fewshot-k4")
    val_df = score_val_sample("OPT-125M-fewshot-k4", "fewshot_opt125m", fs125, model, tok, build_fs125, val_sample, limit)
    if limit is None:
        rows.append(evaluate("OPT-125M-fewshot-k4", val_df, test_path))
        save_rows()
    del model

    # --- OPT-350M zero-shot ---
    model, tok = zs350.load_model_and_tokenizer()
    zs350_budget = (zs350.MAX_PROMPT_TOKENS
                    - len(tok(zs350.PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
                    - len(tok(zs350.PROMPT_SUFFIX, add_special_tokens=False)["input_ids"]))

    def build_zs350(events):
        return zs350.PROMPT_PREFIX + zs350.build_sequence_text(events, template_map, tok, zs350_budget)[0] + zs350.PROMPT_SUFFIX

    test_path = RESULTS_DIR / "llm_zeroshot_opt350m_predictions.csv"
    n_ids, a_ids = zs350.print_candidate_tokenization(tok)
    check_reproduction(zs350, model, tok, pd.read_csv(test_path, dtype={"BlockId": str}), build_zs350, n_ids, a_ids, "OPT-350M-zeroshot")
    val_df = score_val_sample("OPT-350M-zeroshot", "zeroshot_opt350m", zs350, model, tok, build_zs350, val_sample, limit)
    if limit is None:
        rows.append(evaluate("OPT-350M-zeroshot", val_df, test_path))
        save_rows()
        print(f"\nZapisano: {METRICS_OUTPUT_PATH}\n")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="szybki test na N przykładach (bez zapisu plików)")
    main(parser.parse_args().limit)
