"""
Zbiorcza tabela wyników HDFS z 95% przedziałami ufności (bootstrap) — wszystkie metody
na TYCH SAMYCH przykładach:
    - test1200: kanoniczna próbka 1200 bloków z hdfs_test.csv (16 anomalii),
    - novel89:  89 bloków testowych z nowym wzorcem zdarzeń (12 anomalii).

Reguły decyzyjne: baseline'y — jak w oryginalnych skryptach (PCA: próg z val; LR/DT/SVC:
predict); LLM (zero-shot, few-shot, fine-tuning) — score >= próg dobrany na walidacji.
PR-AUC nie zależy od progu.

DLACZEGO PRZEDZIAŁY UFNOŚCI: przy 16 (test1200) i 12 (novel89) anomaliach pojedyncza
anomalia zmienia Recall o 6–8 pp., więc same wartości punktowe przeszacowują pewność
porównań. Bootstrap: losowanie przykładów ze zwracaniem (B=2000, ziarno 42), przedział
percentylowy 95%. Różnice względem regresji logistycznej liczone są na SPAROWANYCH
próbach (te same wylosowane przykłady dla obu metod) — jeśli przedział różnicy zawiera 0,
różnica nie jest istotna na tym zbiorze.

Wejście: pliki *_predictions.csv w data/results/ (brakujące metody są pomijane).
Wyjście: data/results/summary_hdfs.csv, data/results/summary_hdfs_diffs.csv.

Uruchomienie:
    .venv/bin/python src/results_table.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

RESULTS_DIR = Path(__file__).resolve().parent.parent / "data" / "results"
B = 2000
SEED = 42
REFERENCE = "LogisticRegression"
LLM_PROMPTING = {  # nazwa metody -> (plik predykcji test1200, slug predykcji novel89)
    "OPT-125M-zeroshot": ("llm_zeroshot_opt125m_predictions.csv", "zeroshot_opt125m"),
    "OPT-125M-fewshot-k4": ("llm_fewshot_opt125m_predictions.csv", "fewshot_opt125m"),
    "OPT-350M-zeroshot": ("llm_zeroshot_opt350m_predictions.csv", "zeroshot_opt350m"),
}


def collect() -> dict[tuple[str, str], pd.DataFrame]:
    """(metoda, zakres) -> DataFrame[BlockId, y, y_pred, score, group]."""
    out = {}
    base = pd.read_csv(RESULTS_DIR / "baseline_on_llm_sample_predictions.csv", dtype={"BlockId": str})
    scope_map = {"llm_sample_1200": "test1200", "novel_patterns_89": "novel89"}
    for (model, scope), g in base.groupby(["Model", "Scope"]):
        out[(model, scope_map[scope])] = pd.DataFrame({"BlockId": g["BlockId"], "y": g["TrueLabel"],
                                                       "y_pred": g["PredictedLabel"], "score": g["Score"], "group": "baseline"})

    thr_path = RESULTS_DIR / "llm_valthreshold_metrics.csv"
    thresholds = pd.read_csv(thr_path).set_index("Model")["ValThreshold"].to_dict() if thr_path.exists() else {}
    for name, (test_file, slug) in LLM_PROMPTING.items():
        if name not in thresholds:
            print(f"Pomijam {name}: brak progu z walidacji w {thr_path.name}")
            continue
        for scope, path in (("test1200", RESULTS_DIR / test_file), ("novel89", RESULTS_DIR / f"llm_novel_{slug}_predictions.csv")):
            if not path.exists():
                print(f"Pomijam {name}/{scope}: brak {path.name}")
                continue
            p = pd.read_csv(path, dtype={"BlockId": str})
            out[(name, scope)] = pd.DataFrame({"BlockId": p["BlockId"], "y": p["TrueLabel"],
                                               "y_pred": (p["AnomalyScore"] >= thresholds[name]).astype(int),
                                               "score": p["AnomalyScore"], "group": "LLM prompting"})

    runs = []
    if (RESULTS_DIR / "llm_finetune_metrics.csv").exists():
        runs.append(pd.read_csv(RESULTS_DIR / "llm_finetune_metrics.csv"))
    runs += [pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("llm_ft_*_metrics.csv"))]
    if runs:
        ft = pd.concat(runs, ignore_index=True).drop_duplicates("Run", keep="last")
        for r in ft.itertuples(index=False):
            group = "LLM zero-shot (GPU)" if r.Mode == "zeroshot" else "LLM fine-tuning"
            for scope in ("test1200", "novel89"):
                path = RESULTS_DIR / f"llm_ft_{r.Run}_{scope}_predictions.csv"
                if not path.exists():
                    continue
                p = pd.read_csv(path, dtype={"BlockId": str})
                out[(f"FT:{r.Run}", scope)] = pd.DataFrame({"BlockId": p["BlockId"], "y": p["TrueLabel"],
                                                            "y_pred": (p["AnomalyScore"] >= r.ValThreshold).astype(int),
                                                            "score": p["AnomalyScore"], "group": group})
    return out


def point_metrics(y: np.ndarray, y_pred: np.ndarray, s: np.ndarray) -> np.ndarray:
    tp = int(((y_pred == 1) & (y == 1)).sum())
    fp = int(((y_pred == 1) & (y == 0)).sum())
    fn = int(((y_pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else np.nan
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    ap = average_precision_score(y, s) if y.sum() else np.nan
    return np.array([p, r, f1, ap])


def main() -> None:
    data = collect()
    rng = np.random.default_rng(SEED)
    rows, diff_rows = [], []
    for scope in ("test1200", "novel89"):
        methods = {m: d.sort_values("BlockId").reset_index(drop=True) for (m, s), d in data.items() if s == scope}
        ids = methods[REFERENCE]["BlockId"].to_numpy()
        for m, d in methods.items():
            assert (d["BlockId"].to_numpy() == ids).all(), f"{m}/{scope}: inne przykłady niż w {REFERENCE}"
        n = len(ids)
        boot_idx = rng.integers(0, n, size=(B, n))
        boot = {}
        for m, d in methods.items():
            y, yp, s = d["y"].to_numpy(), d["y_pred"].to_numpy(), d["score"].to_numpy()
            boot[m] = np.array([point_metrics(y[i], yp[i], s[i]) for i in boot_idx])
            point = point_metrics(y, yp, s)
            lo, hi = np.nanpercentile(boot[m], 2.5, axis=0), np.nanpercentile(boot[m], 97.5, axis=0)
            row = {"Method": m, "Group": d["group"].iloc[0], "Scope": scope, "N": n, "Anomalies": int(y.sum())}
            for k, name in enumerate(["Precision", "Recall", "F1", "PR_AUC"]):
                row[name], row[f"{name}_lo"], row[f"{name}_hi"] = point[k], lo[k], hi[k]
            rows.append(row)
        for m in methods:
            if m == REFERENCE:
                continue
            d = boot[m] - boot[REFERENCE]
            for k, name in ((2, "F1"), (3, "PR_AUC")):
                lo, hi = np.nanpercentile(d[:, k], [2.5, 97.5])
                diff_rows.append({"Method": m, "Scope": scope, "Metric": name, "Reference": REFERENCE,
                                  "Diff": np.nanmean(d[:, k]), "Diff_lo": lo, "Diff_hi": hi,
                                  "Significant": not (lo <= 0 <= hi)})

    summary = pd.DataFrame(rows)
    diffs = pd.DataFrame(diff_rows)
    summary.to_csv(RESULTS_DIR / "summary_hdfs.csv", index=False)
    diffs.to_csv(RESULTS_DIR / "summary_hdfs_diffs.csv", index=False)

    fmt = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.2f}–{r[k + '_hi']:.2f}]"
    for scope in ("test1200", "novel89"):
        part = summary[summary["Scope"] == scope]
        print(f"\n=== {scope}: N={part['N'].iloc[0]}, anomalii={part['Anomalies'].iloc[0]} (95% CI, bootstrap B={B}) ===")
        for _, r in part.iterrows():
            print(f"{r['Method']:38} {r['Group']:20} F1={fmt(r, 'F1')}  PR-AUC={fmt(r, 'PR_AUC')}  "
                  f"P={r['Precision']:.3f} R={r['Recall']:.3f}")
    print(f"\nZapisano: {RESULTS_DIR / 'summary_hdfs.csv'}, {RESULTS_DIR / 'summary_hdfs_diffs.csv'}")


if __name__ == "__main__":
    main()
