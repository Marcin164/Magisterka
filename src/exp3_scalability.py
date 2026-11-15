"""
Eksperyment 3 — skalowalność, wydajność i zasoby (HDFS, CPU).

CZĘŚĆ A — przepustowość w zależności od wolumenu logów (1K / 10K / 100K / 1M linii):
    A1. parsowanie (bez odczytu z dysku): pierwsze N linii HDFS.log -> Drain3 (ta sama konfiguracja co
        src/prepare.py: sim_th=0.4, maska BLKLIST) + grupowanie w sesje po blk_id;
    A2. detekcja: tyle sesji, ile powstało z N linii, przepuszczone przez każdą metodę
        (budowa cech + predykcja). Sesje brane z hdfs_test.csv — sesje z A1 są urwane na
        granicy N linii i mają inną numerację szablonów niż wytrenowane modele, więc do
        pomiaru detekcji użycie gotowych, spójnych sesji jest uczciwsze; koszt end-to-end
        = A1 + A2.
    A3. LLM (OPT-125M zero-shot, CPU): opóźnienie zmierzone na 200 sesjach (pojedynczo,
        jak w oryginalnym eksperymencie, i w batchach po 16), czas dla większych wolumenów
        EKSTRAPOLOWANY liniowo (koszt LLM jest liniowy w liczbie sesji). Pomiary GPU
        pochodzą z przebiegów na Colabie (EvalTime_s_per_example w llm_finetune_metrics.csv).

CZĘŚĆ B — krzywe uczenia baseline'ów: trening na stratyfikowanych podpróbkach wierszy
    hdfs_train.csv (1K / 10K / 100K / wszystkie), te same hiperparametry co w
    src/baseline_classical.py, ewaluacja na test1200, novel89 i pełnym teście.

CZĘŚĆ C — zasoby: szczytowy RAM każdego etapu (każdy pomiar w OSOBNYM procesie, żeby etapy
    nie wpływały na siebie; raportowany ru_maxrss oraz RSS zaraz po importach) i rozmiar
    wytrenowanych modeli na dysku (joblib).

WAŻNE: uruchamiać na bezczynnym komputerze — każdy równoległy proces zawyża czasy.

Wyniki: data/results/exp3_throughput.csv, exp3_learning_curves.csv, exp3_model_sizes.csv.

Uruchomienie:
    .venv/bin/python -u src/exp3_scalability.py            # wszystko (~15–20 min)
    .venv/bin/python -u src/exp3_scalability.py --quick    # szybki test (małe N, bez zapisu)
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_LOG = BASE_DIR / "data" / "raw" / "HDFS.log"
RESULTS_DIR = BASE_DIR / "data" / "results"
MODELS_DIR = BASE_DIR / "data" / "models" / "baselines"
SEED = 42
LINE_COUNTS = [1_000, 10_000, 100_000, 1_000_000]
TRAIN_SIZES = [1_000, 10_000, 100_000, None]  # None = cały hdfs_train.csv
LLM_SESSIONS = 200
REPEATS = 3


def rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


# ============================================================================ procesy-robotnicy

def worker_parse(n_lines: int) -> dict:
    from drain3 import TemplateMiner
    from drain3.masking import MaskingInstruction
    from drain3.template_miner_config import TemplateMinerConfig

    header = re.compile(r"^(\d{6}) (\d{6}) \d+ [A-Z]+ [^:]+: (.*)$")
    blk = re.compile(r"blk_-?\d+")
    with open(RAW_LOG, encoding="utf-8", errors="ignore") as f:
        lines = [next(f) for _ in range(n_lines)]
    base_rss = rss_mb()

    times = []
    for _ in range(REPEATS):
        cfg = TemplateMinerConfig()
        cfg.drain_sim_th = 0.4
        cfg.masking_instructions = [MaskingInstruction(r"(?:blk_-?\d+\s+){1,}blk_-?\d+", "BLKLIST")]
        miner = TemplateMiner(config=cfg)
        sessions = defaultdict(list)
        t0 = time.perf_counter()
        for line in lines:
            m = header.match(line.rstrip("\n"))
            if not m:
                continue
            content = m.group(3)
            blocks = set(blk.findall(content))
            if not blocks:
                continue
            eid = miner.add_log_message(content)["cluster_id"]
            for b in blocks:
                sessions[b].append(eid)
        times.append(time.perf_counter() - t0)
    t = sorted(times)[len(times) // 2]
    return {"stage": "parse_drain3", "method": "Drain3", "n_lines": n_lines, "n_sessions": len(sessions),
            "n_templates": len(miner.drain.clusters), "time_s": t, "lines_per_s": n_lines / t,
            "rss_after_imports_mb": base_rss, "peak_rss_mb": peak_rss_mb(), "extrapolated": False}


def worker_detect(method: str, n_sessions: int, n_lines: int) -> dict:
    import joblib
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baseline_classical as bc
    import baseline_statistical as bs

    test = bc.load_split(bc.TEST_PATH)
    replace = n_sessions > len(test)
    sessions = test.sample(n=n_sessions, replace=replace, random_state=SEED)
    bundle = joblib.load(MODELS_DIR / f"{method}.joblib")
    base_rss = rss_mb()

    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        X = bs.build_feature_matrix(sessions, len(bundle["event_ids"]))  # wektorowo; te same kolumny co bc
        if method == "PCA":
            pred = (bs.reconstruction_error(bundle["model"], X) >= bundle["threshold"]).astype(int)
        else:
            pred = bundle["model"].predict(X)
        times.append(time.perf_counter() - t0)
    t = sorted(times)[len(times) // 2]
    return {"stage": "detect", "method": method, "n_lines": n_lines, "n_sessions": n_sessions, "time_s": t,
            "sessions_per_s": n_sessions / t, "latency_ms_per_session": 1000 * t / n_sessions,
            "rss_after_imports_mb": base_rss, "peak_rss_mb": peak_rss_mb(), "extrapolated": False,
            "n_anomalies_predicted": int(np.asarray(pred).sum())}


def worker_llm(batch_size: int, n_sessions: int) -> dict:
    import pandas as pd
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import llm_zeroshot_opt125m as zs125
    from llm_configs import _zero_shot_builder

    torch.manual_seed(SEED)
    test = pd.read_csv(zs125.TEST_PATH, dtype={"BlockId": str, "EventSequence": str})
    sessions = test.sample(n=n_sessions, random_state=SEED)
    model, tok = zs125.load_model_and_tokenizer()
    model.eval()
    build = _zero_shot_builder(zs125, tok, zs125.load_event_templates())
    base_rss = rss_mb()
    prompts = [build(s.split()) for s in sessions["EventSequence"]]

    t0 = time.perf_counter()
    if batch_size == 1:
        n_ids, a_ids = (torch.tensor([tok(c, add_special_tokens=False)["input_ids"]]) for c in (zs125.NORMAL_CANDIDATE, zs125.ANOMALY_CANDIDATE))
        for p in prompts:
            ids = torch.tensor([tok(p, add_special_tokens=True)["input_ids"]])
            zs125.sequence_log_prob(model, ids, n_ids)
            zs125.sequence_log_prob(model, ids, a_ids)
    else:
        import llm_finetune as ft
        df = sessions.assign(Label=sessions["Label"].astype(int))
        ft.score(model, tok, build, df, torch.device("cpu"), batch_size, f"benchmark b={batch_size}")
    t = time.perf_counter() - t0
    return {"stage": "detect", "method": f"OPT-125M-zeroshot (CPU, batch {batch_size})", "n_sessions": n_sessions,
            "time_s": t, "sessions_per_s": n_sessions / t, "latency_ms_per_session": 1000 * t / n_sessions,
            "rss_after_imports_mb": base_rss, "peak_rss_mb": peak_rss_mb(), "extrapolated": False}


# ============================================================================ proces główny

def run_worker(*args) -> dict:
    out = subprocess.run([sys.executable, __file__, "--worker", *map(str, args)], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"Robotnik {args} zakończył się błędem:\n{out.stderr[-3000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def fit_and_save_baselines() -> list[dict]:
    """Trenuje baseline'y na pełnym train (hiperparametry z baseline_classical.py) i zapisuje
    je do joblib — robotnicy detekcji je wczytują, a rozmiar pliku to koszt przechowywania."""
    import joblib
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baseline_classical as bc
    import baseline_statistical as bs

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    event_ids = bc.load_event_ids()
    train, val = bc.load_split(bc.TRAIN_PATH), bc.load_split(bc.VAL_PATH)
    X_tr, X_va = bc.build_feature_matrix(train, event_ids), bc.build_feature_matrix(val, event_ids)
    y_tr, y_va = train["Label"].astype(int).to_numpy(), val["Label"].astype(int).to_numpy()

    pca = PCA(n_components=bs.PCA_VARIANCE_THRESHOLD, svd_solver="full", random_state=42).fit(X_tr)
    thr, *_ = bs.pick_threshold_maximizing_f1(y_va, bs.reconstruction_error(pca, X_va))
    bundles = {
        "PCA": {"model": pca, "threshold": thr},
        "LogisticRegression": {"model": LogisticRegression(C=10.0, class_weight="balanced", max_iter=2000, random_state=42).fit(X_tr, y_tr)},
        "DecisionTree": {"model": DecisionTreeClassifier(max_depth=None, class_weight="balanced", random_state=42).fit(X_tr, y_tr)},
        "LinearSVC": {"model": LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42, dual="auto").fit(X_tr, y_tr)},
    }
    sizes = []
    for name, b in bundles.items():
        b["event_ids"] = event_ids
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(b, path)
        sizes.append({"Model": name, "File": path.name, "SizeOnDisk_KB": path.stat().st_size / 1024})
    return sizes


def learning_curves(train_sizes) -> list[dict]:
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baseline_classical as bc
    import baseline_statistical as bs

    event_ids = bc.load_event_ids()
    train, val, test = bc.load_split(bc.TRAIN_PATH), bc.load_split(bc.VAL_PATH), bc.load_split(bc.TEST_PATH)
    X_va, X_te = bc.build_feature_matrix(val, event_ids), bc.build_feature_matrix(test, event_ids)
    y_va, y_te = val["Label"].astype(int).to_numpy(), test["Label"].astype(int).to_numpy()
    sample_ids = set(pd.read_csv(RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv", dtype={"BlockId": str})["BlockId"])
    in_sample = test["BlockId"].isin(sample_ids).to_numpy()
    X_full_tr = bc.build_feature_matrix(train, event_ids)
    novel = bc.novel_pattern_mask(X_te, bc.unique_feature_vectors(X_full_tr))
    scopes = {"full_test": np.ones(len(test), bool), "test1200": in_sample, "novel89": novel}

    rows = []
    for n in train_sizes:
        if n is None or n >= len(train):
            sub = train
        else:  # stratyfikowana podpróbka z zachowaniem odsetka anomalii
            rate = train["Label"].mean()
            n_anom = max(1, int(round(n * rate)))
            sub = pd.concat([train[train["Label"] == 1].sample(n=n_anom, random_state=SEED),
                             train[train["Label"] == 0].sample(n=n - n_anom, random_state=SEED)])
        X = bc.build_feature_matrix(sub, event_ids)
        y = sub["Label"].astype(int).to_numpy()
        n_unique = len(bc.unique_feature_vectors(X))
        models = {
            "PCA": lambda: PCA(n_components=bs.PCA_VARIANCE_THRESHOLD, svd_solver="full", random_state=42),
            "LogisticRegression": lambda: LogisticRegression(C=10.0, class_weight="balanced", max_iter=2000, random_state=42),
            "DecisionTree": lambda: DecisionTreeClassifier(max_depth=None, class_weight="balanced", random_state=42),
            "LinearSVC": lambda: LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42, dual="auto"),
        }
        for name, make in models.items():
            t0 = time.perf_counter()
            model = make().fit(X) if name == "PCA" else make().fit(X, y)
            train_time = time.perf_counter() - t0
            if name == "PCA":
                thr, *_ = bs.pick_threshold_maximizing_f1(y_va, bs.reconstruction_error(model, X_va))
                scores = bs.reconstruction_error(model, X_te)
                pred = (scores >= thr).astype(int)
            else:
                pred = model.predict(X_te)
                scores = model.decision_function(X_te) if name == "LinearSVC" else model.predict_proba(X_te)[:, 1]
            for scope, mask in scopes.items():
                rows.append({"Model": name, "N_train": len(sub), "N_train_anomalies": int(y.sum()),
                             "N_train_unique_vectors": n_unique, "Scope": scope,
                             "F1": f1_score(y_te[mask], pred[mask], zero_division=0),
                             "PR_AUC": average_precision_score(y_te[mask], scores[mask]), "TrainTime_s": train_time})
            print(f"  krzywa uczenia: {name:18} N_train={len(sub):>7} | F1 test1200={rows[-2]['F1']:.3f} "
                  f"novel89={rows[-1]['F1']:.3f} full={rows[-3]['F1']:.3f} | trening {train_time:.2f}s", flush=True)
    return rows


def main(quick: bool) -> None:
    import pandas as pd
    line_counts = [1_000, 10_000] if quick else LINE_COUNTS

    print("Trenowanie i zapis baseline'ów (joblib)...", flush=True)
    sizes = fit_and_save_baselines()

    rows = []
    for n in line_counts:
        r = run_worker("parse", n)
        rows.append(r)
        print(f"A1 parsowanie {n:>9} linii: {r['time_s']:.2f}s ({r['lines_per_s']:,.0f} linii/s) -> "
              f"{r['n_sessions']} sesji | szczyt RAM {r['peak_rss_mb']:.0f} MB", flush=True)
        for method in ("PCA", "LogisticRegression", "DecisionTree", "LinearSVC"):
            d = run_worker("detect", method, max(1, r["n_sessions"]), n)
            rows.append(d)
            print(f"A2   detekcja {method:18} {d['n_sessions']:>6} sesji: {d['time_s']:.4f}s "
                  f"({d['latency_ms_per_session']:.4f} ms/sesję) | szczyt RAM {d['peak_rss_mb']:.0f} MB", flush=True)

    llm_rows = []
    for bsz in ((1,) if quick else (1, 16)):
        r = run_worker("llm", bsz, 10 if quick else LLM_SESSIONS)
        llm_rows.append(r)
        rows.append(r)
        print(f"A3 {r['method']}: {r['latency_ms_per_session']:.0f} ms/sesję | szczyt RAM {r['peak_rss_mb']:.0f} MB", flush=True)
    for r in llm_rows:  # ekstrapolacja na wolumeny z A1
        for p in (x for x in rows if x["stage"] == "parse_drain3"):
            rows.append({**r, "n_lines": p["n_lines"], "n_sessions": p["n_sessions"],
                         "time_s": r["latency_ms_per_session"] / 1000 * p["n_sessions"], "extrapolated": True})

    curves = learning_curves([1_000, 10_000] if quick else TRAIN_SIZES)

    if quick:
        print("Tryb --quick: nic nie zapisuję.")
        return
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "exp3_throughput.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS_DIR / "exp3_learning_curves.csv", index=False)
    pd.DataFrame(sizes).to_csv(RESULTS_DIR / "exp3_model_sizes.csv", index=False)
    print(f"Zapisano: exp3_throughput.csv, exp3_learning_curves.csv, exp3_model_sizes.csv w {RESULTS_DIR}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        kind = sys.argv[2]
        if kind == "parse":
            result = worker_parse(int(sys.argv[3]))
        elif kind == "detect":
            result = worker_detect(sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        else:
            result = worker_llm(int(sys.argv[3]), int(sys.argv[4]))
        print(json.dumps(result))
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--quick", action="store_true")
        main(ap.parse_args().quick)
