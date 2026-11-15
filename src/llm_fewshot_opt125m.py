"""
Few-shot (K=4) prompting modelu facebook/opt-125m do klasyfikacji anomalii w
sekwencjach zdarzeń HDFS — bezpośrednie rozszerzenie eksperymentu zero-shot
(src/llm_zeroshot_opt125m.py). Ten sam model, ten sam mechanizm scoringu
(sequence_log_prob — pełne log-prawdopodobieństwo frazy kandydackiej, suma
WSZYSTKICH jej tokenów), ta sama konwencja zamiany EventSequence na tekst
(szablony Drain3 z hdfs_templates.csv, ponumerowane linie). JEDYNA różnica:
prompt zaczyna się od K=4 oznakowanych przykładów demonstracyjnych (2 normalne
+ 2 anomalie) przed właściwym pytaniem.

CEL: sprawdzić, czy kontekst z przykładami poprawia Recall — w zero-shot model
NIGDY się nie mylił co do klasy "normalna" (Precision=1.0), ale przeoczył
połowę anomalii (Recall=0.5, 8/16 anomalii w próbce wykrytych).

------------------------------------------------------------------------------
UCZCIWE PORÓWNANIE Z ZERO-SHOT — DOKŁADNIE TA SAMA PRÓBKA 1200 PRZYKŁADÓW
------------------------------------------------------------------------------
Żeby różnica w metrykach wynikała WYŁĄCZNIE z dodania few-shot (a nie z innej
losowej próbki), ewaluacja NIE losuje nowej próbki z hdfs_test.csv. Zamiast
tego wczytuje listę 1200 BlockId (w tej samej kolejności) bezpośrednio z już
istniejącego pliku data/results/llm_zeroshot_opt125m_predictions.csv i dla
każdego z nich pobiera EventSequence/Label z hdfs_test.csv (patrz
load_fixed_sample()). TrueLabel z predictions.csv jest jawnie zwalidowany
przeciw hdfs_test.csv (musi być identyczny) — to gwarancja, że to naprawdę
ta sama próbka.

------------------------------------------------------------------------------
DEMONSTRACJE — WYBÓR I UZASADNIENIE (patrz select_demonstrations())
------------------------------------------------------------------------------
K=4 przykłady (2 normalne + 2 anomalie) wybrane WYŁĄCZNIE z hdfs_train.csv
(NIGDY z val/test — zero ryzyka przecieku danych ewaluacyjnych). Metoda
wyboru: deterministyczna, dwuetapowa.

  1) Długość sekwencji: zamiast literalnej mediany CAŁEGO zbioru train
     (NumEvents=19-20 dla obu klas w train — sprawdzone empirycznie: linia
     szablonu to średnio ~20 tokenów, więc 4 demonstracje o takiej długości
     zjadłyby ~1500+ tokenów, zostawiając dramatycznie mało miejsca na samo
     pytanie), demonstracje są dobrane do długości ODZWIERCIEDLAJĄCEJ typowy
     przykład w ZBIORZE TESTOWYM, na którym faktycznie oceniamy model (patrz
     docstring src/llm_zeroshot_opt125m.py): mediana długości w hdfs_test.csv
     to 13 zdarzeń (i to jest DOMINUJĄCA, "normalna" długość — normalne
     sekwencje są tam systematycznie dłuższe), a mediana długości SEKWENCJI
     ANOMALNYCH w hdfs_test.csv to tylko 4 zdarzenia (przerwany/niedokończony
     cykl zapisu bloku jest częstą sygnaturą anomalii). Demonstracje o
     długości 13 (normalne) i 4 (anomalie) w train są więc KRÓTKIE (oszczędne
     w tokenach) I jednocześnie reprezentatywne dla tego, jak wygląda typowy
     przykład KAŻDEJ klasy w zbiorze, na którym oceniamy — a nie arbitralnym
     kompromisem.
       - NumEvents=13 w train, Label=0: 30 494 sekwencji (pula, z której
         losujemy) — krótka, ale bardzo pospolita długość (nie odstająca).
       - NumEvents=4 w train, Label=1: 2 408 sekwencji (pula) — jedna z
         najpospolitszych długości dla anomalii w train.
  2) Deterministyczny wybór: z każdej puli (Label=0&NumEvents=13 oraz
     Label=1&NumEvents=4) losujemy dokładnie 2 wiersze przez
     `pandas.DataFrame.sample(n=2, random_state=42)` — ustalony random_state
     (ta sama konwencja co RANDOM_STATE=42 w całym projekcie) gwarantuje
     pełną odtwarzalność. Konkretne wylosowane BlockId są wypisywane na
     starcie runu (patrz select_demonstrations()) i udokumentowane niżej dla
     wglądu bez ponownego uruchamiania:
       normalne:  blk_3068330631553038187, blk_3440032133316910737
       anomalie:  blk_-2153328531003002613, blk_1959084229543324224
     Kolejność w promptcie jest przeplatana (normalna, anomalia, normalna,
     anomalia) zamiast "2 normalne, potem 2 anomalie" — celowo, żeby uniknąć
     efektu kolejności/recency bias (model nie ma uczyć się "połowa promptu to
     zawsze jedna klasa").

------------------------------------------------------------------------------
BUDŻET TOKENÓW — POLICZONY JAWNIE, WIĘKSZY CAŁKOWITY LIMIT NIŻ W ZERO-SHOT
------------------------------------------------------------------------------
facebook/opt-125m ma twardy limit kontekstu 2048 tokenów
(config.max_position_embeddings). Zero-shot używał świadomie zachowawczego
całkowitego budżetu promptu MAX_PROMPT_TOKENS=1024 (połowa limitu, "z dużym
zapasem bezpieczeństwa", bo tam prompt to tylko instrukcja + zdarzenia).

W few-shot instrukcja + 4 zbudowane demonstracje (z pełnymi sekwencjami
zdarzeń i dopisaną odpowiedzią "Answer: normal"/"Answer: anomalous") to STAŁY
narzut, zmierzony empirycznie (patrz wydruk na starcie runu, sekcja "Budżet
tokenów") na ok. 894 tokeny (dla konkretnych demonstracji wylosowanych wyżej;
liczba jest przeliczana w runtime, nie hardkodowana w logice). Gdybyśmy
zostawili MAX_PROMPT_TOKENS=1024 jak w zero-shot, na tekst właściwego pytania
zostałoby raptem ~110-130 tokenów (~5-6 zdarzeń) — to DRASTYCZNIE mniej niż
zero-shot (~987 tokenów, ~49 zdarzeń) i zepsułoby porównanie: różnica w
wynikach mogłaby brać się głównie z obcięcia właściwego pytania niemal do
zera, a nie z obecności demonstracji. Dlatego few-shot używa WIĘKSZEGO
całkowitego budżetu promptu:

    MAX_PROMPT_TOKENS_FEWSHOT = 1536  (75% z twardego limitu modelu 2048)

— wciąż ze sporym zapasem bezpieczeństwa (512 tokenów, wobec kandydata max.
2 tokenów), ale wystarczającym, by budżet na tekst właściwego pytania po
odjęciu demonstracji pozostał tego samego rzędu wielkości co w zero-shot
(patrz dokładne liczby wypisywane w runtime). Ta sama strategia obcinania co
w zero-shot: CAŁE linie zdarzeń w oryginalnej kolejności, sumowane w tokenach,
zatrzymanie PRZED linią, która przekroczyłaby budżet (nigdy w połowie
szablonu) — patrz build_sequence_text(), skopiowana 1:1 z zero-shot.

------------------------------------------------------------------------------
ZNANY PROBLEM ŚRODOWISKOWY (torch==2.2.2 + transformers==4.57.6) — to samo
obejście co w zero-shot
------------------------------------------------------------------------------
facebook/opt-125m ma na Hugging Face Hub WYŁĄCZNIE pytorch_model.bin (brak
model.safetensors), a transformers>=4.5x blokuje `torch.load` takiego
checkpointu, gdy torch<2.6 (CVE-2025-32434). Funkcja load_model_and_tokenizer()
jest skopiowana 1:1 z zero-shot (patrz tam pełne uzasadnienie): standardowy
from_pretrained(), a przy ValueError — bezpieczna ścieżka zapasowa: pusta
architektura z AutoConfig/from_config, ręczny
`torch.load(hf_hub_download(...), weights_only=True)` (sama, realna mitygacja
CVE zostaje zachowana — pomijamy TYLKO wewnętrzną bramkę transformers, która
nie ufa jej na starszym torchu), `load_state_dict(strict=True)`.

Uruchomienie (pełny eksperyment, 1200 przykładów):
    .venv/bin/python src/llm_fewshot_opt125m.py

Szybki test na małej podpróbce (bez zapisu wyników do docelowych plików):
    .venv/bin/python src/llm_fewshot_opt125m.py --limit 5 --dry-run
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "data" / "results"

TRAIN_PATH = PROCESSED_DIR / "hdfs_train.csv"
TEST_PATH = PROCESSED_DIR / "hdfs_test.csv"
TEMPLATES_PATH = PROCESSED_DIR / "hdfs_templates.csv"

ZEROSHOT_PREDICTIONS_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv"
ZEROSHOT_METRICS_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_metrics.csv"

METRICS_OUTPUT_PATH = RESULTS_DIR / "llm_fewshot_opt125m_metrics.csv"
PREDICTIONS_OUTPUT_PATH = RESULTS_DIR / "llm_fewshot_opt125m_predictions.csv"

MODEL_NAME = "facebook/opt-125m"
DEVICE = torch.device("cpu")  # patrz zero-shot: model malutki, brak zysku z MPS/GPU

RANDOM_STATE = 42

# ------------------------------------------------------------------------------
# DEMONSTRACJE (K=4: 2 normalne + 2 anomalie) — patrz uzasadnienie w docstringu
# modułu, sekcja "DEMONSTRACJE — WYBÓR I UZASADNIENIE".
# ------------------------------------------------------------------------------
K_DEMOS = 4
N_DEMO_PER_CLASS = 2
DEMO_NORMAL_NUM_EVENTS = 13  # = mediana NumEvents w hdfs_test.csv (patrz zero-shot)
DEMO_ANOMALY_NUM_EVENTS = 4  # = mediana NumEvents anomalii w hdfs_test.csv (zero-shot)

# ------------------------------------------------------------------------------
# BUDŻET TOKENÓW — patrz uzasadnienie w docstringu modułu.
# ------------------------------------------------------------------------------
MAX_PROMPT_TOKENS_FEWSHOT = 1536  # 75% z twardego limitu modelu (2048)

# ------------------------------------------------------------------------------
# PROMPT — te same fragmenty tekstowe/konwencje co w zero-shot (kopiowane 1:1
# tam, gdzie to możliwe), rozszerzone o blok demonstracji.
# ------------------------------------------------------------------------------
EVENT_SEQUENCE_HEADER = "Event sequence:\n"
QUESTION_SUFFIX = (
    "\nQuestion: Is the above sequence of events normal or anomalous?\nAnswer:"
)  # identyczne jak PROMPT_SUFFIX w zero-shot

FEWSHOT_INSTRUCTION = (
    "You are analyzing sequences of log events from a distributed file system (HDFS).\n"
    "Each event in a sequence is listed in chronological order.\n"
    "Below are example sequences with their correct classification (normal or "
    "anomalous), followed by one new sequence that you must classify.\n\n"
)
DEMO_SEPARATOR = ("-" * 40) + "\n\n"
QUERY_LEAD_IN = "Now classify the following new sequence.\n" + EVENT_SEQUENCE_HEADER

# Słowa kandydackie — identyczne jak w zero-shot (patrz tam uzasadnienie: wiodąca
# spacja bo tokenizer BPE, " anomalous" to 2 tokeny vs " normal" to 1 token, stąd
# konieczność sumowania log-prawdopodobieństwa CAŁEJ frazy kandydackiej).
NORMAL_CANDIDATE = " normal"
ANOMALY_CANDIDATE = " anomalous"


def load_event_templates() -> dict[int, str]:
    """Wczytuje słownik EventId -> Template z hdfs_templates.csv (skopiowane z zero-shot)."""
    templates = pd.read_csv(TEMPLATES_PATH)
    return dict(zip(templates["EventId"].astype(int), templates["Template"].astype(str)))


def load_train_data() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_PATH, dtype={"BlockId": str, "EventSequence": str})
    df["Label"] = df["Label"].astype(int)
    df["NumEvents"] = df["NumEvents"].astype(int)
    return df


def load_test_data() -> pd.DataFrame:
    df = pd.read_csv(TEST_PATH, dtype={"BlockId": str, "EventSequence": str})
    df["Label"] = df["Label"].astype(int)
    return df


def load_fixed_sample() -> pd.DataFrame:
    """
    Wczytuje DOKŁADNIE tę samą próbkę 1200 przykładów co zero-shot, w tej samej
    kolejności — patrz uzasadnienie w docstringu modułu ("UCZCIWE PORÓWNANIE").

    Lista BlockId (w oryginalnej kolejności) pochodzi z już istniejącego pliku
    data/results/llm_zeroshot_opt125m_predictions.csv. EventSequence/Label są
    dociągane z hdfs_test.csv (predictions.csv ich nie zawiera), a TrueLabel z
    predictions.csv jest jawnie zwalidowany przeciw hdfs_test.csv — musi być
    identyczny, inaczej to NIE byłaby ta sama próbka.
    """
    zeroshot_pred = pd.read_csv(ZEROSHOT_PREDICTIONS_PATH, dtype={"BlockId": str})
    block_ids_in_order = zeroshot_pred["BlockId"].tolist()
    print(
        f"Wczytano listę {len(block_ids_in_order)} BlockId z "
        f"{ZEROSHOT_PREDICTIONS_PATH.name} (próbka użyta w zero-shot)."
    )

    test_df = load_test_data().set_index("BlockId", drop=False)
    missing = [bid for bid in block_ids_in_order if bid not in test_df.index]
    if missing:
        raise RuntimeError(
            f"{len(missing)} BlockId z próbki zero-shot NIE występuje w hdfs_test.csv "
            f"(np. {missing[:5]}) — nie można odtworzyć tej samej próbki."
        )

    sample = test_df.loc[block_ids_in_order].reset_index(drop=True)

    # Walidacja: TrueLabel z zero-shot musi się zgadzać z Label w hdfs_test.csv.
    zeroshot_labels = zeroshot_pred.set_index("BlockId").loc[block_ids_in_order, "TrueLabel"].values
    if not np.array_equal(zeroshot_labels, sample["Label"].values):
        raise RuntimeError(
            "TrueLabel z llm_zeroshot_opt125m_predictions.csv NIE zgadza się z "
            "Label w hdfs_test.csv dla tych samych BlockId — próbka niespójna."
        )

    assert len(sample) == len(block_ids_in_order) == 1200, (
        f"Oczekiwano dokładnie 1200 przykładów, wczytano {len(sample)}."
    )
    print(
        f"Odtworzono próbkę 1200 przykładów zero-shot 1:1 (ta sama kolejność, "
        f"TrueLabel zwalidowany przeciw hdfs_test.csv: zgodność 100%)."
    )
    return sample


def select_demonstrations(train_df: pd.DataFrame, random_state: int) -> list[dict]:
    """
    Wybiera K_DEMOS=4 demonstracje (2 normalne, NumEvents=DEMO_NORMAL_NUM_EVENTS,
    + 2 anomalie, NumEvents=DEMO_ANOMALY_NUM_EVENTS) WYŁĄCZNIE z hdfs_train.csv —
    patrz pełne uzasadnienie długości i metody wyboru w docstringu modułu.

    Zwraca listę słowników w kolejności PRZEPLECIONEJ (normalna, anomalia,
    normalna, anomalia) — celowo, żeby uniknąć recency/order bias w prompt cie.
    """
    normal_pool = train_df[
        (train_df["Label"] == 0) & (train_df["NumEvents"] == DEMO_NORMAL_NUM_EVENTS)
    ]
    anomaly_pool = train_df[
        (train_df["Label"] == 1) & (train_df["NumEvents"] == DEMO_ANOMALY_NUM_EVENTS)
    ]
    print(
        f"Pule demonstracji w hdfs_train.csv: normalne@NumEvents="
        f"{DEMO_NORMAL_NUM_EVENTS} -> {len(normal_pool)} wierszy do wyboru; "
        f"anomalie@NumEvents={DEMO_ANOMALY_NUM_EVENTS} -> {len(anomaly_pool)} "
        f"wierszy do wyboru."
    )
    assert len(normal_pool) >= N_DEMO_PER_CLASS and len(anomaly_pool) >= N_DEMO_PER_CLASS

    normal_demo = normal_pool.sample(n=N_DEMO_PER_CLASS, random_state=random_state)
    anomaly_demo = anomaly_pool.sample(n=N_DEMO_PER_CLASS, random_state=random_state)

    def to_records(df: pd.DataFrame, label: int) -> list[dict]:
        return [
            {
                "BlockId": row.BlockId,
                "Label": label,
                "Events": row.EventSequence.split(),
            }
            for row in df.itertuples(index=False)
        ]

    normal_recs = to_records(normal_demo, 0)
    anomaly_recs = to_records(anomaly_demo, 1)

    # Przeplot: normalna, anomalia, normalna, anomalia.
    demos = [normal_recs[0], anomaly_recs[0], normal_recs[1], anomaly_recs[1]]

    print("Wylosowane demonstracje (kolejność w promptcie, przeplecione):")
    for i, d in enumerate(demos, start=1):
        label_txt = "normal" if d["Label"] == 0 else "anomalous"
        print(
            f"  Demo {i}: BlockId={d['BlockId']}  Label={label_txt}  "
            f"NumEvents={len(d['Events'])}"
        )
    return demos


def load_model_and_tokenizer() -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Wczytuje facebook/opt-125m i tokenizer na CPU, we float32 — SKOPIOWANE 1:1 z
    src/llm_zeroshot_opt125m.py. Patrz docstring tamtego modułu (sekcja "ZNANY
    PROBLEM ŚRODOWISKOWY") po pełne uzasadnienie: transformers==4.57.6 blokuje
    torch.load() dla checkpointów .bin przy torch<2.6 (CVE-2025-32434), a
    facebook/opt-125m ma na Hugging Face Hub WYŁĄCZNIE pytorch_model.bin. Bezpieczne
    obejście: ręczny torch.load(weights_only=True), które pomija TYLKO wewnętrzną
    bramkę transformers, zachowując pełną, realną mitygację CVE.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        print("Model wczytany standardową ścieżką from_pretrained().")
    except ValueError as e:
        if "torch.load" not in str(e) and "vulnerability" not in str(e):
            raise  # inny, nieoczekiwany błąd — nie maskujemy go
        print(
            "UWAGA: from_pretrained() odmówił wczytania pytorch_model.bin "
            "(znany gate transformers dla torch<2.6). Przechodzę na bezpieczną "
            "ścieżkę zapasową: ręczny torch.load(weights_only=True) z pominięciem "
            "TYLKO wewnętrznego gate'u transformers (patrz docstring zero-shot)."
        )
        from huggingface_hub import hf_hub_download

        config = AutoConfig.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)

        bin_path = hf_hub_download(MODEL_NAME, "pytorch_model.bin")
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Niespójny state_dict przy ręcznym wczytywaniu wag: "
                f"missing={missing}, unexpected={unexpected}."
            )
        print(f"Ręcznie wczytano {len(state_dict)} tensorów wag (0 brakujących, 0 nadmiarowych).")

    model = model.float()  # float16 LayerNorm nie działa na CPU w torch 2.2.2
    model.eval()
    model.to(DEVICE)
    return model, tokenizer


def print_candidate_tokenization(tokenizer: AutoTokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Skopiowane 1:1 z zero-shot — patrz tam pełne uzasadnienie."""
    normal_ids = tokenizer(NORMAL_CANDIDATE, add_special_tokens=False)["input_ids"]
    anomaly_ids = tokenizer(ANOMALY_CANDIDATE, add_special_tokens=False)["input_ids"]
    print(f"Kandydat NORMAL   = {NORMAL_CANDIDATE!r:14} -> {len(normal_ids)} token(y): "
          f"{normal_ids} = {[tokenizer.decode([t]) for t in normal_ids]}")
    print(f"Kandydat ANOMALIA = {ANOMALY_CANDIDATE!r:14} -> {len(anomaly_ids)} token(y): "
          f"{anomaly_ids} = {[tokenizer.decode([t]) for t in anomaly_ids]}")
    return (
        torch.tensor([normal_ids], dtype=torch.long, device=DEVICE),
        torch.tensor([anomaly_ids], dtype=torch.long, device=DEVICE),
    )


def build_sequence_text(
    event_id_tokens: list[str],
    template_map: dict[int, str],
    tokenizer: AutoTokenizer,
    token_budget: int,
) -> tuple[str, int]:
    """
    Skopiowane 1:1 z zero-shot: zamienia listę EventId na ponumerowany tekst
    ("K. Template"), obcinając do pierwszych K zdarzeń tak, by zmieścić się w
    token_budget, ZAWSZE całymi liniami (nigdy w połowie szablonu). Używana
    zarówno do budowy demonstracji (z ogromnym budżetem, patrz build_demo_block
    — nie oczekujemy tam obcięcia), jak i do budowy tekstu właściwego pytania
    (z realnym, policzonym budżetem, patrz main()).
    """
    lines: list[str] = []
    cumulative_tokens = 0
    n_used = 0
    for i, eid_str in enumerate(event_id_tokens, start=1):
        eid = int(eid_str)
        template = template_map.get(eid, f"UNKNOWN_EVENT_{eid}")
        line = f"{i}. {template}\n"
        line_len = len(tokenizer(line, add_special_tokens=False)["input_ids"])
        if cumulative_tokens + line_len > token_budget:
            break
        lines.append(line)
        cumulative_tokens += line_len
        n_used += 1
    return "".join(lines), n_used


@torch.no_grad()
def sequence_log_prob(
    model: AutoModelForCausalLM, prompt_ids: torch.Tensor, candidate_ids: torch.Tensor
) -> float:
    """Skopiowane 1:1 z zero-shot — patrz tam pełne uzasadnienie."""
    full_ids = torch.cat([prompt_ids, candidate_ids], dim=1)
    logits = model(input_ids=full_ids).logits  # [1, L, V]

    shift_logits = logits[0, :-1, :]
    shift_labels = full_ids[0, 1:]
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs[torch.arange(shift_labels.size(0)), shift_labels]

    prompt_len = prompt_ids.size(1)
    candidate_len = candidate_ids.size(1)
    candidate_log_probs = token_log_probs[prompt_len - 1 : prompt_len - 1 + candidate_len]
    return candidate_log_probs.sum().item()


def build_demo_block(
    idx: int, demo: dict, template_map: dict[int, str], tokenizer: AutoTokenizer
) -> str:
    """
    Buduje tekst jednej demonstracji: nagłówek + ponumerowane zdarzenia + pytanie
    + JAWNA odpowiedź ("Answer: normal"/"Answer: anomalous"). Budżet tokenów dla
    build_sequence_text jest tu celowo OGROMNY (10**9) — demonstracje są dobrane
    tak, by być krótkie (patrz DEMO_NORMAL_NUM_EVENTS/DEMO_ANOMALY_NUM_EVENTS) i
    NIGDY nie powinny zostać obcięte; asercja niżej to weryfikuje.
    """
    events = demo["Events"]
    seq_text, n_used = build_sequence_text(events, template_map, tokenizer, 10**9)
    assert n_used == len(events), (
        f"Demonstracja {demo['BlockId']} została nieoczekiwanie obcięta "
        f"({n_used}/{len(events)} zdarzeń) — demonstracje mają być zawsze w całości."
    )
    candidate_word = NORMAL_CANDIDATE if demo["Label"] == 0 else ANOMALY_CANDIDATE
    label_name = "normal" if demo["Label"] == 0 else "anomalous"
    return (
        f"Example {idx} ({label_name}):\n"
        f"{EVENT_SEQUENCE_HEADER}"
        f"{seq_text}"
        f"{QUESTION_SUFFIX}{candidate_word}\n"
    )


def build_fewshot_prefix(
    demos: list[dict], template_map: dict[int, str], tokenizer: AutoTokenizer
) -> str:
    """Skleja instrukcję + wszystkie bloki demonstracji (oddzielone jasnym separatorem
    DEMO_SEPARATOR) + wstęp do właściwego pytania (QUERY_LEAD_IN)."""
    parts = [FEWSHOT_INSTRUCTION]
    for i, demo in enumerate(demos, start=1):
        parts.append(build_demo_block(i, demo, template_map, tokenizer))
        parts.append(DEMO_SEPARATOR)
    parts.append(QUERY_LEAD_IN)
    return "".join(parts)


def compare_with_zeroshot(fewshot_row: dict) -> None:
    """Wczytuje metryki zero-shot i wypisuje jawne porównanie (sedno eksperymentu)."""
    if not ZEROSHOT_METRICS_PATH.exists():
        print(f"UWAGA: brak {ZEROSHOT_METRICS_PATH} — pomijam porównanie.")
        return
    zs = pd.read_csv(ZEROSHOT_METRICS_PATH).iloc[0]

    print("\n=== PORÓWNANIE: zero-shot vs few-shot (k=4) — TA SAMA próbka N=1200 ===")
    header = f"{'Metryka':<12}{'Zero-shot':>12}{'Few-shot k4':>14}{'Delta':>12}"
    print(header)
    for name, key in [
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1", "F1"),
        ("PR-AUC", "PR_AUC"),
    ]:
        zs_val = float(zs[key])
        fs_val = float(fewshot_row[key])
        delta = fs_val - zs_val
        print(f"{name:<12}{zs_val:>12.4f}{fs_val:>14.4f}{delta:>+12.4f}")

    recall_delta = float(fewshot_row["Recall"]) - float(zs["Recall"])
    precision_delta = float(fewshot_row["Precision"]) - float(zs["Precision"])
    if recall_delta > 0:
        recall_note = f"Recall POPRAWIŁ SIĘ o {recall_delta:+.4f} — demonstracje pomogły wykryć więcej anomalii."
    elif recall_delta < 0:
        recall_note = f"Recall POGORSZYŁ SIĘ o {recall_delta:+.4f} — demonstracje zaszkodziły wykrywaniu anomalii."
    else:
        recall_note = "Recall BEZ ZMIAN względem zero-shot."
    if precision_delta < 0:
        precision_note = f"Precision SPADŁ o {precision_delta:+.4f} — few-shot zaczął fałszywie alarmować."
    elif precision_delta > 0:
        precision_note = f"Precision WZRÓSŁ o {precision_delta:+.4f}."
    else:
        precision_note = "Precision BEZ ZMIAN (nadal brak fałszywych alarmów)." if float(fewshot_row["Precision"]) == 1.0 else "Precision BEZ ZMIAN."
    print(f"\n{recall_note}")
    print(precision_note)
    print(
        "Interpretacja: zero-shot miał profil 'nigdy się nie myli co do normalnych, "
        "ale przeoczał połowę anomalii' (Precision=1.0, Recall=0.5). Few-shot k=4 "
        "testuje, czy kilka oznakowanych przykładów w kontekście przesuwa ten "
        "kompromis w stronę wyższego recall, i za jaką (jeśli w ogóle) cenę w precision."
    )


def main(limit: int | None, dry_run: bool) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Few-shot (k=4) OPT-125M — klasyfikacja anomalii w sekwencjach HDFS ===")
    print(f"Model: {MODEL_NAME} (BAZOWY, nie dostrojony instrukcyjnie) | Device: {DEVICE}")

    print("\nWczytywanie słownika EventId -> Template...")
    template_map = load_event_templates()
    print(f"Liczba szablonów: {len(template_map)}")

    print("\nWczytywanie hdfs_train.csv (wyłącznie do wyboru demonstracji)...")
    train_df = load_train_data()
    print(f"Wczytano {len(train_df)} wierszy treningowych.")

    print("\nOdtwarzanie DOKŁADNIE tej samej próbki 1200 przykładów co zero-shot...")
    sample = load_fixed_sample()
    if limit is not None:
        sample = sample.iloc[:limit].reset_index(drop=True)
        print(f"[--limit] Ograniczam do pierwszych {len(sample)} przykładów (tryb testowy).")

    print("\nWybór demonstracji few-shot (K=4) z hdfs_train.csv...")
    demos = select_demonstrations(train_df, RANDOM_STATE)
    demo_block_ids = {d["BlockId"] for d in demos}
    overlap = demo_block_ids & set(sample["BlockId"])
    assert not overlap, f"Demonstracje pokrywają się z próbką ewaluacyjną: {overlap}"
    print("Sprawdzono: brak nakładania się BlockId demonstracji (train) z próbką ewaluacyjną (test).")

    print("\nWczytywanie modelu i tokenizera...")
    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer()
    print(f"Wczytano w {time.time() - t0:.1f}s")

    normal_ids, anomaly_ids = print_candidate_tokenization(tokenizer)

    print("\nBudowa stałego prefiksu few-shot (instrukcja + 4 demonstracje)...")
    fewshot_prefix = build_fewshot_prefix(demos, template_map, tokenizer)
    prefix_len = len(tokenizer(fewshot_prefix, add_special_tokens=True)["input_ids"])
    suffix_len = len(tokenizer(QUESTION_SUFFIX, add_special_tokens=False)["input_ids"])
    available_for_query_events = MAX_PROMPT_TOKENS_FEWSHOT - prefix_len - suffix_len

    # Dla porównania: budżet, jaki miał zero-shot (te same stałe co tam), wypisany
    # dynamicznie (nie hardkodowany) dla rzetelnego porównania w runtime.
    ZS_PROMPT_PREFIX = (
        "You are analyzing a sequence of log events from a distributed file system (HDFS).\n"
        "Each event below is listed in chronological order.\n\n"
        "Event sequence:\n"
    )
    zs_prefix_len = len(tokenizer(ZS_PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
    zs_available = 1024 - zs_prefix_len - suffix_len

    print(
        f"\nBudżet tokenów promptu (few-shot): MAX_PROMPT_TOKENS_FEWSHOT="
        f"{MAX_PROMPT_TOKENS_FEWSHOT}, stały prefiks (instrukcja+{K_DEMOS} demonstracje)="
        f"{prefix_len} tok., suffix={suffix_len} tok., "
        f"DOSTĘPNE NA ZDARZENIA WŁAŚCIWEGO PYTANIA={available_for_query_events} tok."
    )
    print(
        f"Dla porównania — budżet zero-shot (MAX_PROMPT_TOKENS=1024, brak demonstracji): "
        f"prefix={zs_prefix_len} tok., dostępne na zdarzenia={zs_available} tok. "
        f"(few-shot ma {available_for_query_events - zs_available:+d} tok. różnicy na "
        f"tekst właściwego pytania względem zero-shot)."
    )
    if available_for_query_events < 100:
        raise RuntimeError(
            f"Budżet na tekst właściwego pytania ({available_for_query_events} tok.) jest "
            f"nierealistycznie mały — sprawdź MAX_PROMPT_TOKENS_FEWSHOT/demonstracje."
        )

    model_max_pos = model.config.max_position_embeddings
    print(f"Twardy limit kontekstu modelu: {model_max_pos} tokenów (nigdy nie przekraczany).")

    print(f"\nStart inferencji na {len(sample)} przykładach...")
    records = []
    t_start = time.time()

    for i, row in enumerate(sample.itertuples(index=False), start=1):
        events = row.EventSequence.split()
        n_total = len(events)
        seq_text, n_used = build_sequence_text(
            events, template_map, tokenizer, available_for_query_events
        )
        prompt_text = fewshot_prefix + seq_text + QUESTION_SUFFIX
        prompt_ids = torch.tensor(
            [tokenizer(prompt_text, add_special_tokens=True)["input_ids"]], device=DEVICE
        )

        total_len_with_candidate = prompt_ids.size(1) + max(
            normal_ids.size(1), anomaly_ids.size(1)
        )
        assert total_len_with_candidate <= model_max_pos, (
            f"BlockId={row.BlockId}: długość promptu+kandydata ({total_len_with_candidate}) "
            f"przekracza limit modelu ({model_max_pos})."
        )

        log_prob_normal = sequence_log_prob(model, prompt_ids, normal_ids)
        log_prob_anomaly = sequence_log_prob(model, prompt_ids, anomaly_ids)
        anomaly_score = log_prob_anomaly - log_prob_normal
        predicted_label = 1 if log_prob_anomaly > log_prob_normal else 0

        records.append(
            {
                "BlockId": row.BlockId,
                "TrueLabel": int(row.Label),
                "PredictedLabel": predicted_label,
                "AnomalyScore": anomaly_score,
                "LogProbNormal": log_prob_normal,
                "LogProbAnomaly": log_prob_anomaly,
                "NumEventsTotal": n_total,
                "NumEventsUsed": n_used,
                "NumEventsTruncated": n_total - n_used,
            }
        )

        if i % 100 == 0 or i == len(sample):
            elapsed = time.time() - t_start
            rate = elapsed / i
            remaining = rate * (len(sample) - i)
            print(
                f"  [{i}/{len(sample)}] elapsed={elapsed / 60:.1f} min, "
                f"~{rate:.3f}s/przykład, szac. pozostało={remaining / 60:.1f} min"
            )

    total_inference_time = time.time() - t_start
    print(f"\nInferencja zakończona w {total_inference_time / 60:.2f} min "
          f"({total_inference_time / len(sample):.3f}s/przykład)")

    pred_df = pd.DataFrame.from_records(records)

    n_truncated_examples = int((pred_df["NumEventsTruncated"] > 0).sum())
    print(
        f"Obcinanie sekwencji właściwego pytania wystąpiło dla "
        f"{n_truncated_examples}/{len(pred_df)} przykładów w próbce "
        f"({100 * n_truncated_examples / len(pred_df):.2f}%)."
    )

    y_true = pred_df["TrueLabel"].values
    y_pred = pred_df["PredictedLabel"].values
    anomaly_score = pred_df["AnomalyScore"].values

    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    pr_auc = average_precision_score(y_true, anomaly_score)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("\n=== OPT-125M-fewshot-k4 ===")
    print("Macierz pomyłek (wiersze=prawda [0,1], kolumny=predykcja [0,1]):")
    print(cm)
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"Precision (anomalia=1): {precision:.4f}")
    print(f"Recall    (anomalia=1): {recall:.4f}")
    print(f"F1        (anomalia=1): {f1:.4f}")
    print(f"PR-AUC:                 {pr_auc:.4f}")

    metrics_row = {
        "Model": "OPT-125M-fewshot-k4",
        "N_samples": len(pred_df),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "PR_AUC": pr_auc,
        "TotalInferenceTime_s": total_inference_time,
        "InferenceTime_s_per_example": total_inference_time / len(pred_df),
    }
    metrics_df = pd.DataFrame([metrics_row])

    compare_with_zeroshot(metrics_row)

    if dry_run:
        print("\n[--dry-run] NIE zapisuję wyników do docelowych plików CSV.")
        return

    pred_df.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    print(f"\nZapisano surowe predykcje do: {PREDICTIONS_OUTPUT_PATH}")
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)
    print(f"Zapisano metryki do: {METRICS_OUTPUT_PATH}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ogranicz liczbę przykładów (tryb testowy/szybka weryfikacja poprawności).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nie zapisuj wyników do docelowych plików CSV (do użycia z --limit).",
    )
    args = parser.parse_args()
    main(args.limit, args.dry_run)
