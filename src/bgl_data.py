"""
Dane i szablon promptu dla eksperymentów LLM na BGL (BlueGene/L).

Prompt ma tę samą budowę co dla HDFS (src/llm_zeroshot_opt125m.py) — zmienia się tylko
opis systemu w pierwszym zdaniu i jednostka ("window" zamiast "sequence of a block"),
a słowa-etykiety i scoring są identyczne. Moduł udostępnia te same nazwy
(PROMPT_PREFIX, PROMPT_SUFFIX, MAX_PROMPT_TOKENS, build_sequence_text, ...), więc
pasuje do llm_configs._zero_shot_builder.

Zbiory ewaluacyjne (zapisywane raz, potem wczytywane — WSZYSTKIE metody oceniane na tych
samych oknach):
    - val1200:   1200 okien z bgl_val.csv, naturalny odsetek anomalii (do wyboru progu),
    - test1200:  1200 okien z bgl_test.csv, naturalny odsetek anomalii (~102 anomalie),
    - novel1200: 1200 okien z bgl_test.csv zawierających >=1 szablon NIEOBECNY w treningu
                 (naturalny odsetek anomalii w tej grupie, ~10.8%) — test uogólniania na
                 nowe typy zdarzeń, których modele na zliczeniach nie mogą się nauczyć.

Okna mają kolumnę BlockId = "w<WindowId>" (wspólny identyfikator ze skryptami HDFS).

Uruchomienie (tworzy pliki zbiorów ewaluacyjnych):
    .venv/bin/python src/bgl_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_zeroshot_opt125m as zs125  # noqa: E402

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TEMPLATES_PATH = PROCESSED_DIR / "bgl_templates.csv"
EVAL_PATHS = {name: PROCESSED_DIR / f"bgl_eval_{name}.csv" for name in ("val1200", "test1200", "novel1200")}
N_EVAL = 1200
RANDOM_STATE = 42

MAX_PROMPT_TOKENS = 1024
PROMPT_PREFIX = (
    "You are analyzing a window of log events from a supercomputer (IBM BlueGene/L).\n"
    "Each event below is listed in chronological order.\n\n"
    "Event sequence:\n"
)
PROMPT_SUFFIX = zs125.PROMPT_SUFFIX
NORMAL_CANDIDATE = zs125.NORMAL_CANDIDATE
ANOMALY_CANDIDATE = zs125.ANOMALY_CANDIDATE
build_sequence_text = zs125.build_sequence_text
print_candidate_tokenization = zs125.print_candidate_tokenization
DEVICE = zs125.DEVICE


def load_event_templates() -> dict[int, str]:
    t = pd.read_csv(TEMPLATES_PATH)
    return dict(zip(t["EventId"].astype(int), t["Template"].astype(str)))


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / f"bgl_{name}.csv", dtype={"EventSequence": str})
    df["Label"] = df["Label"].astype(int)
    df["BlockId"] = "w" + df["WindowId"].astype(str)
    return df


def build_eval_sets() -> dict[str, pd.DataFrame]:
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    seen = set()
    for s in train["EventSequence"]:
        seen.update(s.split())
    has_unseen = test["EventSequence"].map(lambda s: any(e not in seen for e in s.split()))
    sets = {
        "val1200": zs125.stratified_sample(val, N_EVAL, RANDOM_STATE),
        "test1200": zs125.stratified_sample(test, N_EVAL, RANDOM_STATE),
        "novel1200": zs125.stratified_sample(test[has_unseen], N_EVAL, RANDOM_STATE),
    }
    for name, df in sets.items():
        df.to_csv(EVAL_PATHS[name], index=False)
        print(f"{name}: {len(df)} okien, {df['Label'].sum()} anomalii -> {EVAL_PATHS[name]}")
    return sets


def load_eval_sets() -> dict[str, pd.DataFrame]:
    if not all(p.exists() for p in EVAL_PATHS.values()):
        return build_eval_sets()
    out = {}
    for name, path in EVAL_PATHS.items():
        df = pd.read_csv(path, dtype={"BlockId": str, "EventSequence": str})
        df["Label"] = df["Label"].astype(int)
        out[name] = df
    return out


if __name__ == "__main__":
    build_eval_sets()
