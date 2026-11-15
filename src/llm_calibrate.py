"""
Kalibracja kontekstowa (contextual calibration; Zhao i in. 2021, "Calibrate Before Use:
Improving Few-Shot Performance of Language Models") dla wszystkich dotychczasowych
eksperymentów LLM na kanonicznej próbce N=1200:
    - OPT-125M zero-shot   (src/llm_zeroshot_opt125m.py)
    - OPT-125M few-shot K=4 (src/llm_fewshot_opt125m.py)
    - OPT-350M zero-shot   (src/llm_zeroshot_opt350m.py)

DLACZEGO: decyzja "log P(anomalous) > log P(normal)" zakłada, że model nie ma
żadnej wrodzonej preferencji dla któregoś słowa-etykiety. To założenie nie
trzyma się dla małych modeli bazowych: OPT-350M preferuje " anomalous" już dla
promptu bez żadnej treści logu (stąd degeneracja "zawsze anomalia"), a few-shot
na OPT-125M przesuwa preferencję przez skład demonstracji (label bias).

METODA (Zhao i in.): w miejsce tekstu sekwencji zdarzeń wstawiamy treść
"content-free", liczymy rozkład modelu na dwóch etykietach p_cf, i przeskalowujemy
każdą predykcję przez diag(p_cf)^-1. Dla dwóch klas jest to dokładnie równoważne
odjęciu stałej od zapisanego AnomalyScore:
    score_skalibrowany = (log P_A - log P_N) - (log p_cf_A - log p_cf_N)
Kalibracja NIE używa żadnych etykiet (ani testowych, ani walidacyjnych).

KONSEKWENCJA: przesunięcie o stałą nie zmienia kolejności przykładów, więc PR-AUC
jest identyczne przed i po kalibracji — kalibracja naprawia wyłącznie PRÓG decyzji,
nie zdolność modelu do rankingu. Skrypt to jawnie sprawdza.

WARIANTY (ustalone z góry, przed obejrzeniem wyników kalibracji):
    - PRIMARY: zestaw content-free z pracy Zhao i in. — "N/A", "[MASK]" oraz pusta
      sekwencja, każda w tym samym formacie numerowanej listy co prawdziwe zdarzenia;
      rozkłady p_cf uśredniane po trzech wejściach (jak w oryginalnej pracy).
    - SENSITIVITY: 13 linii "N/A" (13 = mediana długości sekwencji normalnej) —
      raportowane wyłącznie jako test wrażliwości na wybór treści content-free,
      NIE jako wynik główny.

Uruchomienie:
    .venv/bin/python src/llm_calibrate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_fewshot_opt125m as fs125  # noqa: E402
import llm_zeroshot_opt125m as zs125  # noqa: E402
import llm_zeroshot_opt350m as zs350  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "data" / "results"
METRICS_OUTPUT_PATH = RESULTS_DIR / "llm_calibrated_metrics.csv"
PREDICTIONS_OUTPUT_PATH = RESULTS_DIR / "llm_calibrated_predictions.csv"

CONTENT_FREE_PRIMARY = ["1. N/A\n", "1. [MASK]\n", ""]
SENSITIVITY_N_LINES = 13
CONTENT_FREE_SENSITIVITY = ["".join(f"{i}. N/A\n" for i in range(1, SENSITIVITY_N_LINES + 1))]

# Ile zapisanych przykładów przeliczyć ponownie jako kontrolę zgodności z oryginalnym
# przebiegiem (ten sam model, ten sam szablon promptu, te same demonstracje).
N_REPRODUCTION_CHECKS = 5
REPRODUCTION_ATOL = 1e-4


def score_prompt(module, model, tokenizer, prompt_text: str, normal_ids, anomaly_ids) -> tuple[float, float]:
    prompt_ids = torch.tensor(
        [tokenizer(prompt_text, add_special_tokens=True)["input_ids"]], device=module.DEVICE
    )
    lp_normal = module.sequence_log_prob(model, prompt_ids, normal_ids)
    lp_anomaly = module.sequence_log_prob(model, prompt_ids, anomaly_ids)
    return lp_normal, lp_anomaly


def content_free_offset(
    module, model, tokenizer, prefix: str, suffix: str, cf_texts: list[str], normal_ids, anomaly_ids
) -> tuple[float, list[dict]]:
    """Zwraca log(p_cf_A) - log(p_cf_N), gdzie p_cf to rozkład na dwóch etykietach
    uśredniony po wejściach content-free (uśrednianie prawdopodobieństw, jak u Zhao i in.)."""
    probs = []
    details = []
    for text in cf_texts:
        lp_n, lp_a = score_prompt(module, model, tokenizer, prefix + text + suffix, normal_ids, anomaly_ids)
        p = torch.softmax(torch.tensor([lp_n, lp_a], dtype=torch.float64), dim=0).numpy()
        probs.append(p)
        details.append({"content_free_text": text, "log_p_normal": lp_n, "log_p_anomalous": lp_a, "diff": lp_a - lp_n})
    p_avg = np.mean(probs, axis=0)
    return float(np.log(p_avg[1]) - np.log(p_avg[0])), details


def check_reproduction(module, model, tokenizer, preds: pd.DataFrame, build_prompt, normal_ids, anomaly_ids, name: str) -> None:
    """Przelicza kilka zapisanych przykładów od zera i wymaga zgodności log-prawdopodobieństw
    z oryginalnym przebiegiem — gwarancja, że szablon promptu i model są identyczne."""
    test_df = module.load_test_data().set_index("BlockId")
    for block_id in preds["BlockId"].iloc[:N_REPRODUCTION_CHECKS]:
        events = test_df.loc[block_id, "EventSequence"].split()
        lp_n, lp_a = score_prompt(module, model, tokenizer, build_prompt(events), normal_ids, anomaly_ids)
        saved = preds.loc[preds["BlockId"] == block_id].iloc[0]
        if not (abs(lp_n - saved["LogProbNormal"]) < REPRODUCTION_ATOL and abs(lp_a - saved["LogProbAnomaly"]) < REPRODUCTION_ATOL):
            raise SystemExit(
                f"[{name}] Brak zgodności z oryginalnym przebiegiem dla {block_id}: "
                f"przeliczone ({lp_n:.6f}, {lp_a:.6f}) vs zapisane "
                f"({saved['LogProbNormal']:.6f}, {saved['LogProbAnomaly']:.6f}). "
                f"Szablon promptu, demonstracje albo model różnią się od oryginału — przerywam."
            )
    print(f"[{name}] Kontrola zgodności OK: {N_REPRODUCTION_CHECKS} przykładów odtworzonych co do {REPRODUCTION_ATOL}.")


def metrics_for(scores: np.ndarray, y_true: np.ndarray) -> dict:
    y_pred = (scores > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "PR_AUC": average_precision_score(y_true, scores),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def calibrate_config(name: str, module, preds_path: Path, metrics_path: Path, prefix: str, suffix: str, build_prompt, model, tokenizer) -> tuple[list[dict], pd.DataFrame]:
    print(f"\n===== {name} =====")
    normal_ids, anomaly_ids = module.print_candidate_tokenization(tokenizer)
    preds = pd.read_csv(preds_path, dtype={"BlockId": str})

    check_reproduction(module, model, tokenizer, preds, build_prompt, normal_ids, anomaly_ids, name)

    y_true = preds["TrueLabel"].to_numpy().astype(int)
    raw_scores = preds["AnomalyScore"].to_numpy()

    offset_primary, details_primary = content_free_offset(module, model, tokenizer, prefix, suffix, CONTENT_FREE_PRIMARY, normal_ids, anomaly_ids)
    offset_sens, details_sens = content_free_offset(module, model, tokenizer, prefix, suffix, CONTENT_FREE_SENSITIVITY, normal_ids, anomaly_ids)
    for d in details_primary + details_sens:
        print(f"  content-free {d['content_free_text'][:30]!r:34} -> log P(anom) - log P(norm) = {d['diff']:+.4f}")
    print(f"  Offset PRIMARY     = {offset_primary:+.4f}")
    print(f"  Offset SENSITIVITY = {offset_sens:+.4f}")

    rows = []
    for variant, offset in [("raw", 0.0), ("calibrated_primary", offset_primary), ("calibrated_sensitivity_13xNA", offset_sens)]:
        m = metrics_for(raw_scores - offset, y_true)
        rows.append({"Model": name, "Variant": variant, "ContentFreeOffset": offset, "N_samples": len(preds), **m})

    raw_row = rows[0]
    saved = pd.read_csv(metrics_path).iloc[0]
    for col in ["Precision", "Recall", "F1", "PR_AUC"]:
        assert abs(raw_row[col] - saved[col]) < 1e-9, f"[{name}] Wariant 'raw' nie odtwarza zapisanego {col}: {raw_row[col]} vs {saved[col]}"
    for r in rows[1:]:
        assert abs(r["PR_AUC"] - raw_row["PR_AUC"]) < 1e-12, f"[{name}] PR-AUC zmieniło się po kalibracji — przesunięcie o stałą nie powinno zmieniać rankingu."
    print(f"[{name}] Wariant 'raw' odtwarza zapisane metryki; PR-AUC niezmienione po kalibracji (zgodnie z oczekiwaniem).")

    per_example = pd.DataFrame(
        {
            "Model": name,
            "BlockId": preds["BlockId"],
            "TrueLabel": y_true,
            "AnomalyScore_raw": raw_scores,
            "AnomalyScore_calibrated": raw_scores - offset_primary,
            "PredictedLabel_raw": (raw_scores > 0).astype(int),
            "PredictedLabel_calibrated": (raw_scores - offset_primary > 0).astype(int),
        }
    )
    return rows, per_example


def main() -> None:
    template_map = zs125.load_event_templates()
    all_rows, all_preds = [], []

    # --- OPT-125M: jeden model dla zero-shot i few-shot ---
    print("Wczytywanie facebook/opt-125m...")
    model_125, tok_125 = zs125.load_model_and_tokenizer()

    zs_prefix_len = len(tok_125(zs125.PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
    zs_suffix_len = len(tok_125(zs125.PROMPT_SUFFIX, add_special_tokens=False)["input_ids"])
    zs125_budget = zs125.MAX_PROMPT_TOKENS - zs_prefix_len - zs_suffix_len

    def build_zs125(events):
        seq_text, _ = zs125.build_sequence_text(events, template_map, tok_125, zs125_budget)
        return zs125.PROMPT_PREFIX + seq_text + zs125.PROMPT_SUFFIX

    rows, preds = calibrate_config(
        "OPT-125M-zeroshot", zs125,
        RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv", RESULTS_DIR / "llm_zeroshot_opt125m_metrics.csv",
        zs125.PROMPT_PREFIX, zs125.PROMPT_SUFFIX, build_zs125, model_125, tok_125,
    )
    all_rows += rows
    all_preds.append(preds)

    demos = fs125.select_demonstrations(fs125.load_train_data(), fs125.RANDOM_STATE)
    fewshot_prefix = fs125.build_fewshot_prefix(demos, fs125.load_event_templates(), tok_125)
    fs_prefix_len = len(tok_125(fewshot_prefix, add_special_tokens=True)["input_ids"])
    fs_suffix_len = len(tok_125(fs125.QUESTION_SUFFIX, add_special_tokens=False)["input_ids"])
    fs_budget = fs125.MAX_PROMPT_TOKENS_FEWSHOT - fs_prefix_len - fs_suffix_len

    def build_fs125(events):
        seq_text, _ = fs125.build_sequence_text(events, template_map, tok_125, fs_budget)
        return fewshot_prefix + seq_text + fs125.QUESTION_SUFFIX

    rows, preds = calibrate_config(
        "OPT-125M-fewshot-k4", fs125,
        RESULTS_DIR / "llm_fewshot_opt125m_predictions.csv", RESULTS_DIR / "llm_fewshot_opt125m_metrics.csv",
        fewshot_prefix, fs125.QUESTION_SUFFIX, build_fs125, model_125, tok_125,
    )
    all_rows += rows
    all_preds.append(preds)
    del model_125

    # --- OPT-350M zero-shot ---
    print("\nWczytywanie facebook/opt-350m...")
    model_350, tok_350 = zs350.load_model_and_tokenizer()
    zs350_prefix_len = len(tok_350(zs350.PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
    zs350_suffix_len = len(tok_350(zs350.PROMPT_SUFFIX, add_special_tokens=False)["input_ids"])
    zs350_budget = zs350.MAX_PROMPT_TOKENS - zs350_prefix_len - zs350_suffix_len

    def build_zs350(events):
        seq_text, _ = zs350.build_sequence_text(events, template_map, tok_350, zs350_budget)
        return zs350.PROMPT_PREFIX + seq_text + zs350.PROMPT_SUFFIX

    rows, preds = calibrate_config(
        "OPT-350M-zeroshot", zs350,
        RESULTS_DIR / "llm_zeroshot_opt350m_predictions.csv", RESULTS_DIR / "llm_zeroshot_opt350m_metrics.csv",
        zs350.PROMPT_PREFIX, zs350.PROMPT_SUFFIX, build_zs350, model_350, tok_350,
    )
    all_rows += rows
    all_preds.append(preds)

    out = pd.DataFrame(all_rows)
    out.to_csv(METRICS_OUTPUT_PATH, index=False)
    pd.concat(all_preds, ignore_index=True).to_csv(PREDICTIONS_OUTPUT_PATH, index=False)

    print(f"\nZapisano: {METRICS_OUTPUT_PATH}")
    print(f"Zapisano: {PREDICTIONS_OUTPUT_PATH}\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
