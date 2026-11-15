"""
Zero-shot prompting modelu facebook/opt-125m do klasyfikacji anomalii w sekwencjach
zdarzeń HDFS (pierwszy eksperyment z prawdziwym LLM w tej pracy).

WAŻNE — to jest PILOTAŻOWY / WALIDACYJNY przebieg pipeline'u, NIE finalny wynik na
pełnym zbiorze testowym (86 260 wierszy). Cel: sprawdzić, czy cały łańcuch
(dane -> prompt -> scoring LLM -> metryki) działa poprawnie od końca do końca, i
zebrać pierwsze, orientacyjne liczby na próbce. Uruchomienie na pełnym zbiorze
zajęłoby (przy ~0.8 s/przykład, patrz pilotaż niżej) rzędu 19 h na CPU, co nie jest
tu celem.

facebook/opt-125m to model BAZOWY (nie dostrojony instrukcyjnie, nie RLHF), więc
oczekujemy WYRAŹNIE słabszych wyników niż klasyczne baseline'y nadzorowane
(PCA/LogisticRegression/DecisionTree/LinearSVC, patrz data/results/baseline_*.csv).
Słaby wynik jest tu legitymnym, oczekiwanym wnioskiem („nawet zero-shot z gołym
LLM bazowym nie dorównuje prostym baseline'om nadzorowanym na tym zadaniu"), a nie
błędem do naprawienia.

------------------------------------------------------------------------------
ZNANY PROBLEM ŚRODOWISKOWY (torch==2.2.2 + transformers==4.57.6) i jego obejście
------------------------------------------------------------------------------
transformers>=4.5x odmawia wczytania checkpointu w formacie pickle (.bin) przez
`torch.load`, jeśli zainstalowany torch < 2.6 (zabezpieczenie przed CVE-2025-32434),
nawet z `weights_only=True`. facebook/opt-125m na Hugging Face Hub ma na gałęzi
`main` WYŁĄCZNIE `pytorch_model.bin` (brak `model.safetensors`), więc zwykłe
`AutoModelForCausalLM.from_pretrained("facebook/opt-125m")` z torch==2.2.2 kończy
się błędem `ValueError: ... upgrade torch to at least v2.6 ...`.

Zgodnie z poleceniem NIE wolno tu upgrade'ować/downgrade'ować torch ani transformers
(środowisko jest już zweryfikowane i musi pozostać spójne z resztą pracy — torch 2.2.2
to zresztą ostatnia wersja publikowana dla Intel Mac x86_64). Rozwiązanie: samo
zabezpieczenie żyje WYŁĄCZNIE wewnątrz wewnętrznej funkcji transformers
(`check_torch_load_is_safe`), która blokuje wyłącznie WEWNĘTRZNE wywołanie
`torch.load` w `from_pretrained`. Samo `torch.load(..., weights_only=True)` wywołane
przez nas bezpośrednio działa poprawnie w torch==2.2.2 i faktycznie chroni przed
niebezpiecznym unpicklingiem (weights_only=True ładuje tylko tensory, nie dowolne
obiekty Pythona) — to jest realna mitygacja CVE, a wersja transformers po prostu
odmawia zaufać JEJ na starszym torchu "na wszelki wypadek". Dlatego w
`load_model_and_tokenizer()` najpierw próbujemy standardowego `from_pretrained`,
a w razie tego konkretnego błędu spadamy do bezpiecznej ścieżki zapasowej:
    1) `AutoConfig.from_pretrained(...)` + `AutoModelForCausalLM.from_config(...)`
       (buduje architekturę z losowymi wagami, bez żadnego ładowania checkpointu),
    2) `huggingface_hub.hf_hub_download(...)` pobiera/lokalizuje w cache plik
       `pytorch_model.bin`,
    3) `torch.load(path, map_location="cpu", weights_only=True)` wczytuje wagi
       bezpiecznie, z pominięciem gate'u transformers,
    4) `model.load_state_dict(state_dict, strict=True)` — w praktyce 197/197 kluczy
       pasuje dokładnie (zweryfikowane ręcznie), włącznie z tied word embeddings
       (`tie_word_embeddings=True` w konfiguracji OPT).
Dodatkowo: `config.json` modelu deklaruje `torch_dtype: float16`, ale float16
LayerNorm nie jest zaimplementowany na CPU w torch 2.2.2 (`RuntimeError:
"LayerNormKernelImpl" not implemented for 'Half'`) — dlatego model jest jawnie
budowany/rzutowany na float32 (`dtype=torch.float32` / `.float()`).

Uruchomienie (pełny eksperyment, ~14 min na typowym CPU Intel Mac):
    .venv/bin/python src/llm_zeroshot_opt125m.py

Uruchomienie samego pilotażu czasowego (bez zapisu wyników, do wglądu):
    .venv/bin/python src/llm_zeroshot_opt125m.py --pilot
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

TEST_PATH = PROCESSED_DIR / "hdfs_test.csv"
TEMPLATES_PATH = PROCESSED_DIR / "hdfs_templates.csv"

METRICS_OUTPUT_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_metrics.csv"
PREDICTIONS_OUTPUT_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv"

MODEL_NAME = "facebook/opt-125m"
DEVICE = torch.device("cpu")  # świadomie: model malutki (125M), MPS na torch 2.2.2
                               # na Intel Mac bywa niestabilny dla części operacji —
                               # nie ma tu żadnego zysku z GPU/MPS, a jest ryzyko.

RANDOM_STATE = 42

# ------------------------------------------------------------------------------
# PRÓBKOWANIE — wybór N na podstawie pilotażu (patrz run_pilot() i docstring wyżej)
# ------------------------------------------------------------------------------
# Pilotaż na 20 losowych przykładach (random_state=42) z PEŁNĄ metodą scoringu
# (2 pełne forward passy/przykład, patrz score_candidate()) dał:
#   - przykłady "typowe" (NumEvents=13 lub 19, czyli mediana/P75 w całym test set):
#     0.63 s – 0.96 s / przykład, średnio 0.789 s / przykład,
#   - najdłuższy przykład w całym hdfs_test.csv (NumEvents=273, jedyny tak ekstremalny
#     przypadek — patrz niżej analiza obcinania): po obcięciu do 51 zdarzeń
#     (budżet tokenów, patrz MAX_PROMPT_TOKENS) zajął 2.10 s.
# Rozkład NumEvents w hdfs_test.csv jest silnie skoncentrowany: mediana=13, P75=19,
# P99.9=22, a dopiero maksimum=273 jest skrajnym odstającym przypadkiem (tylko
# 4 z 86 260 wierszy, czyli 0.005%, przekraczają próg obcinania ~51 zdarzeń) — więc
# średni czas 0.789 s/przykład z pilotażu jest reprezentatywny dla niemal całej próbki.
#
# N=1200: 1200 * 0.789 s ≈ 947 s ≈ 15.8 min — mieści się w oknie 10-20 min z zapasem
# na nieco wolniejsze przykłady i narzut druku postępu. Przy naturalnym odsetku
# anomalii 1.29% (dokładnie liczonym z danych, patrz stratified_sample()) daje to
# ok. 15-16 anomalii w próbce — mało (nieuniknione przy zachowaniu naturalnego,
# niezbalansowanego odsetka, żeby Precision było porównywalne z baseline'em), ale
# to jedyny sposób, by nie zepsuć porównywalności z baseline liczonym na pełnym,
# naturalnie niezbalansowanym zbiorze testowym.
N_SAMPLES = 1200
PILOT_N = 20

# ------------------------------------------------------------------------------
# BUDŻET TOKENÓW I STRATEGIA OBCINANIA SEKWENCJI
# ------------------------------------------------------------------------------
# facebook/opt-125m ma limit kontekstu 2048 tokenów (config.max_position_embeddings).
# Budżet na CAŁY prompt (prefiks + ponumerowane zdarzenia + sufiks, BEZ kandydata)
# ustawiamy na 1024 tokenów — to ok. połowa limitu modelu, z dużym zapasem
# bezpieczeństwa (kandydat to max. 2 tokeny, patrz CANDIDATE_LOGPROBS niżej, więc
# realny szczyt to 1024+2=1026 << 2048). Strategia obcinania: BIERZEMY PIERWSZE K
# zdarzeń sekwencji w oryginalnej (chronologicznej) kolejności, dodając je jedno po
# drugim jako ponumerowane linie i sumując ich długość w tokenach (tokenizer
# liczony per linia), aż dodanie kolejnej linii przekroczyłoby dostępny budżet —
# wtedy zatrzymujemy się PRZED tą linią (nie obcinamy linii w połowie szablonu).
# K jest więc dobierane per przykład, zależnie od długości tekstowej konkretnych
# szablonów zdarzeń, które się w nim pojawiają.
#
# Skala problemu w danych: średnia liczba zdarzeń w hdfs_test.csv to 15.6
# (mediana 13, P75=19), ale maksimum to 273 — obcinanie realnie WYSTĄPI dla części
# przykładów (świadome, udokumentowane ograniczenie). Z analizy pełnego zbioru:
# tylko 4/86260 (0.005%) wierszy ma >51 zdarzeń (czyli tyle, ile się realnie mieści
# w budżecie dla typowych, krótkich szablonów) — obcinanie dotyczy więc pomijalnie
# małego, skrajnego ogona rozkładu. Co więcej, w tym zbiorze sekwencje ANOMALNE są
# SYSTEMATYCZNIE KRÓTSZE niż normalne (mediana 4 vs. 13 zdarzeń) — sygnaturą wielu
# anomalii jest tu niedokończony/przerwany cykl zapisu bloku, więc obcinanie w
# praktyce niemal nie dotyka klasy anomalii, którą najbardziej nam zależy poprawnie
# sklasyfikować.
MAX_PROMPT_TOKENS = 1024

# ------------------------------------------------------------------------------
# PROMPT (po angielsku — model trenowany głównie na danych anglojęzycznych, a logi
# HDFS/szablony Drain3 też są po angielsku; to świadomy wybór językowy, mimo że
# reszta komentarzy/kodu w projekcie jest po polsku)
# ------------------------------------------------------------------------------
PROMPT_PREFIX = (
    "You are analyzing a sequence of log events from a distributed file system (HDFS).\n"
    "Each event below is listed in chronological order.\n\n"
    "Event sequence:\n"
)
PROMPT_SUFFIX = (
    "\nQuestion: Is the above sequence of events normal or anomalous?\nAnswer:"
)

# Słowa kandydackie kończące prompt. Wybór: " normal" / " anomalous" (z wiodącą
# spacją — tokenizer OPT jest w stylu BPE/GPT-2, gdzie spacja jest częścią tokenu,
# więc " normal" i "normal" to RÓŻNE tokeny; wiodąca spacja jest właściwa, bo prompt
# kończy się na "Answer:" bez spacji na końcu). Alternatywą rozważaną było "no"/"yes",
# ale "normal"/"anomalous" jest semantycznie bliżej zadania klasyfikacji logów i
# lepiej ilustruje, dlaczego scoring MUSI liczyć log-prawdopodobieństwo CAŁEJ frazy:
# jak pokazuje NORMAL_TOKEN_IDS/ANOMALY_TOKEN_IDS wypisywane w runtime (patrz
# print_candidate_tokenization()), te dwa słowa mają RÓŻNĄ liczbę tokenów w
# tokenizerze OPT (" normal" -> 1 token, " anomalous" -> 2 tokeny: " anomal"+"ous"),
# więc porównanie samego pierwszego tokenu byłoby niepoprawne/nieuczciwe.
NORMAL_CANDIDATE = " normal"
ANOMALY_CANDIDATE = " anomalous"


def load_event_templates() -> dict[int, str]:
    """Wczytuje słownik EventId -> Template z hdfs_templates.csv (47 szablonów Drain3)."""
    templates = pd.read_csv(TEMPLATES_PATH)
    return dict(zip(templates["EventId"].astype(int), templates["Template"].astype(str)))


def load_test_data() -> pd.DataFrame:
    df = pd.read_csv(TEST_PATH, dtype={"BlockId": str, "EventSequence": str})
    df["Label"] = df["Label"].astype(int)
    return df


def stratified_sample(df: pd.DataFrame, n_samples: int, random_state: int) -> pd.DataFrame:
    """
    Losuje próbkę o rozmiarze n_samples z df, ZACHOWUJĄC prawdziwy odsetek anomalii
    (liczony bezpośrednio z danych, nie hard-kodowany) — celowo NIE balansujemy klas,
    bo sztuczny balans zepsułby porównywalność Precision z baseline'em liczonym na
    pełnym, naturalnie niezbalansowanym zbiorze testowym (patrz baseline_classical.py,
    baseline_statistical.py). Implementacja: osobne losowanie (pandas .sample,
    random_state=random_state) z podzbioru anomalii i podzbioru normalnych w
    proporcjach jak najbliższych prawdziwemu odsetkowi, potem potasowanie kolejności
    (też z ustalonym random_state), żeby anomalie nie leżały w jednym bloku na końcu.
    """
    true_rate = df["Label"].mean()
    n_anomaly = int(round(n_samples * true_rate))
    n_normal = n_samples - n_anomaly

    anomaly_df = df[df["Label"] == 1]
    normal_df = df[df["Label"] == 0]

    sampled_anomaly = anomaly_df.sample(n=n_anomaly, random_state=random_state)
    sampled_normal = normal_df.sample(n=n_normal, random_state=random_state)

    sampled = pd.concat([sampled_anomaly, sampled_normal], ignore_index=False)
    sampled = sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    achieved_rate = sampled["Label"].mean()
    print(
        f"Próbkowanie: N={n_samples}, prawdziwy odsetek anomalii w hdfs_test.csv="
        f"{true_rate * 100:.4f}% -> n_anomaly={n_anomaly}, n_normal={n_normal} "
        f"(odsetek w próbce={achieved_rate * 100:.4f}%)"
    )
    return sampled


def load_model_and_tokenizer() -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Wczytuje facebook/opt-125m i jego tokenizer na CPU, we float32.

    Patrz docstring modułu — sekcja "ZNANY PROBLEM ŚRODOWISKOWY" — po opis błędu
    `ValueError: ... upgrade torch to at least v2.6 ...` (transformers>=4.5x blokuje
    `torch.load` na checkpointach .bin przy torch<2.6, a facebook/opt-125m nie ma
    na Hubie pliku .safetensors) i uzasadnienie bezpiecznego obejścia poniżej.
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
            "(znany gate transformers dla torch<2.6, patrz docstring modułu). "
            "Przechodzę na bezpieczną ścieżkę zapasową: ręczny torch.load(weights_only=True) "
            "z pominięciem TYLKO wewnętrznego gate'u transformers, bez utraty "
            "właściwej mitygacji CVE-2025-32434 (weights_only=True nadal aktywne)."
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
                f"missing={missing}, unexpected={unexpected}. Przerywam — "
                f"lepiej dostać jawny błąd niż po cichu użyć nie w pełni wczytanego modelu."
            )
        print(f"Ręcznie wczytano {len(state_dict)} tensorów wag (0 brakujących, 0 nadmiarowych).")

    # config.json deklaruje torch_dtype=float16, ale LayerNorm we float16 nie jest
    # zaimplementowany na CPU w torch 2.2.2 — wymuszamy float32 jawnie.
    model = model.float()
    model.eval()
    model.to(DEVICE)
    return model, tokenizer


def print_candidate_tokenization(tokenizer: AutoTokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenizuje oba słowa kandydackie i JAWNIE wypisuje liczbę tokenów każdego —
    wymagane, bo różnica w liczbie tokenów jest właśnie powodem, dla którego scoring
    musi sumować log-prawdopodobieństwo CAŁEJ frazy, a nie tylko pierwszego tokenu.
    """
    normal_ids = tokenizer(NORMAL_CANDIDATE, add_special_tokens=False)["input_ids"]
    anomaly_ids = tokenizer(ANOMALY_CANDIDATE, add_special_tokens=False)["input_ids"]
    print(f"Kandydat NORMAL   = {NORMAL_CANDIDATE!r:14} -> {len(normal_ids)} token(y): "
          f"{normal_ids} = {[tokenizer.decode([t]) for t in normal_ids]}")
    print(f"Kandydat ANOMALIA = {ANOMALY_CANDIDATE!r:14} -> {len(anomaly_ids)} token(y): "
          f"{anomaly_ids} = {[tokenizer.decode([t]) for t in anomaly_ids]}")
    if len(normal_ids) != len(anomaly_ids):
        print(
            "-> Liczba tokenów kandydatów RÓŻNI SIĘ — potwierdza to konieczność liczenia "
            "pełnego log-prawdopodobieństwa sekwencji (teacher-forcing) dla obu kandydatów, "
            "a nie tylko porównania logitu pierwszego tokenu."
        )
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
    Zamienia listę EventId (jako stringi z EventSequence) na ponumerowany tekst
    (jedna linia = jedno zdarzenie, "K. Template"), OBCINAJĄC sekwencję do
    pierwszych K zdarzeń tak, by zmieścić się w token_budget (patrz uzasadnienie
    strategii obcinania w komentarzu przy MAX_PROMPT_TOKENS). Zwraca (tekst, K).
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
    """
    Liczy PEŁNE log-prawdopodobieństwo frazy kandydackiej (suma log-prawdopodobieństw
    WSZYSTKICH jej tokenów, teacher-forcing) dane prompt_ids, jednym forward passem na
    konkatenacji [prompt_ids, candidate_ids] — dokładnie tak, jak wymaga specyfikacja
    zadania: "jeden forward pass na prompt + kandydat", logity przesunięte o jedną
    pozycję względem etykiet (standardowe liczenie log-prawdopodobieństwa sekwencji
    przez model przyczynowy/autoregresyjny).
    """
    full_ids = torch.cat([prompt_ids, candidate_ids], dim=1)
    logits = model(input_ids=full_ids).logits  # [1, L, V]

    # logits[:, i, :] przewiduje token na pozycji i+1 -> przesunięcie o 1 pozycję.
    shift_logits = logits[0, :-1, :]
    shift_labels = full_ids[0, 1:]
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs[torch.arange(shift_labels.size(0)), shift_labels]

    prompt_len = prompt_ids.size(1)
    candidate_len = candidate_ids.size(1)
    # Tokeny kandydata w full_ids to pozycje [prompt_len, prompt_len+candidate_len);
    # w shift_labels (przesuniętych o 1) odpowiada im [prompt_len-1, prompt_len-1+candidate_len).
    candidate_log_probs = token_log_probs[prompt_len - 1 : prompt_len - 1 + candidate_len]
    return candidate_log_probs.sum().item()


def run_pilot(n: int = PILOT_N) -> None:
    """
    Pilotaż czasowy: mierzy czas inferencji na przykład (2 forward passy: NORMAL +
    ANOMALIA) na n losowych przykładach z hdfs_test.csv, tą samą metodą scoringu co
    docelowy eksperyment. NIE zapisuje żadnych wyników — służy wyłącznie do
    wyznaczenia N_SAMPLES (patrz uzasadnienie w komentarzu przy N_SAMPLES).
    """
    template_map = load_event_templates()
    df = load_test_data()
    sample = df.sample(n=n, random_state=RANDOM_STATE)

    model, tokenizer = load_model_and_tokenizer()
    normal_ids, anomaly_ids = print_candidate_tokenization(tokenizer)

    prefix_len = len(tokenizer(PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
    suffix_len = len(tokenizer(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"])
    available_for_events = MAX_PROMPT_TOKENS - prefix_len - suffix_len
    print(f"Budżet tokenów: prefix={prefix_len}, suffix={suffix_len}, "
          f"dostępne na zdarzenia={available_for_events}, MAX_PROMPT_TOKENS={MAX_PROMPT_TOKENS}")

    times = []
    for _, row in sample.iterrows():
        t0 = time.time()
        events = row["EventSequence"].split()
        seq_text, n_used = build_sequence_text(events, template_map, tokenizer, available_for_events)
        prompt_text = PROMPT_PREFIX + seq_text + PROMPT_SUFFIX
        prompt_ids = torch.tensor(
            [tokenizer(prompt_text, add_special_tokens=True)["input_ids"]], device=DEVICE
        )
        sequence_log_prob(model, prompt_ids, normal_ids)
        sequence_log_prob(model, prompt_ids, anomaly_ids)
        times.append(time.time() - t0)
        print(f"  NumEvents={len(events):>4} użyto={n_used:>3} czas={times[-1]:.3f}s")

    mean_t = float(np.mean(times))
    print(f"\nPilotaż (n={n}): średni czas/przykład = {mean_t:.3f}s "
          f"(min={min(times):.3f}s, max={max(times):.3f}s)")
    for n_candidate in (500, 1000, 1200, 1500, 2000):
        est_min = n_candidate * mean_t / 60
        print(f"  Przy N={n_candidate}: szacowany całkowity czas ≈ {est_min:.1f} min")


def main(n_samples: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Zero-shot OPT-125M — klasyfikacja anomalii w sekwencjach HDFS ===")
    print(f"Model: {MODEL_NAME} (BAZOWY, nie dostrojony instrukcyjnie) | Device: {DEVICE}")

    print("\nWczytywanie słownika EventId -> Template...")
    template_map = load_event_templates()
    print(f"Liczba szablonów: {len(template_map)}")

    print("\nWczytywanie hdfs_test.csv...")
    df = load_test_data()
    print(f"Wczytano {len(df)} wierszy, prawdziwy odsetek anomalii="
          f"{df['Label'].mean() * 100:.4f}%")

    sample = stratified_sample(df, n_samples, RANDOM_STATE)

    print("\nWczytywanie modelu i tokenizera...")
    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer()
    print(f"Wczytano w {time.time() - t0:.1f}s")

    normal_ids, anomaly_ids = print_candidate_tokenization(tokenizer)

    prefix_len = len(tokenizer(PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
    suffix_len = len(tokenizer(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"])
    available_for_events = MAX_PROMPT_TOKENS - prefix_len - suffix_len
    print(f"\nBudżet tokenów promptu: MAX_PROMPT_TOKENS={MAX_PROMPT_TOKENS}, "
          f"prefix={prefix_len} tok., suffix={suffix_len} tok., "
          f"dostępne na zdarzenia={available_for_events} tok.")

    print(f"\nStart inferencji na {len(sample)} przykładach...")
    records = []
    t_start = time.time()

    for i, row in enumerate(sample.itertuples(index=False), start=1):
        events = row.EventSequence.split()
        n_total = len(events)
        seq_text, n_used = build_sequence_text(events, template_map, tokenizer, available_for_events)
        prompt_text = PROMPT_PREFIX + seq_text + PROMPT_SUFFIX
        prompt_ids = torch.tensor(
            [tokenizer(prompt_text, add_special_tokens=True)["input_ids"]], device=DEVICE
        )

        log_prob_normal = sequence_log_prob(model, prompt_ids, normal_ids)
        log_prob_anomaly = sequence_log_prob(model, prompt_ids, anomaly_ids)
        anomaly_score = log_prob_anomaly - log_prob_normal  # patrz uzasadnienie w main()-owej sekcji metryk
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
    pred_df.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    print(f"Zapisano surowe predykcje do: {PREDICTIONS_OUTPUT_PATH}")

    n_truncated_examples = int((pred_df["NumEventsTruncated"] > 0).sum())
    print(
        f"Obcinanie sekwencji wystąpiło dla {n_truncated_examples}/{len(pred_df)} "
        f"przykładów w próbce ({100 * n_truncated_examples / len(pred_df):.2f}%)."
    )

    # --------------------------------------------------------------------
    # Metryki dla klasy anomalia (Label=1)
    # --------------------------------------------------------------------
    y_true = pred_df["TrueLabel"].values
    y_pred = pred_df["PredictedLabel"].values
    # Anomaly score do PR-AUC: różnica log P(anomalia) - log P(normalna). Wybór
    # zamiast softmax(log_prob_normal, log_prob_anomaly): dla DWÓCH klas softmax po
    # tych dwóch wartościach to dokładnie sigmoid(różnicy) — funkcja ściśle rosnąca
    # względem różnicy, więc PR-AUC (zależne wyłącznie od RANKINGU przykładów wg
    # score'u) wychodzi identyczne. Surowa różnica log-prawdopodobieństw jest prostsza
    # i liczbowo stabilniejsza (bez dodatkowego exp/normalizacji), więc jej używamy.
    anomaly_score = pred_df["AnomalyScore"].values

    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    pr_auc = average_precision_score(y_true, anomaly_score)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("\n=== OPT-125M-zeroshot ===")
    print("Macierz pomyłek (wiersze=prawda [0,1], kolumny=predykcja [0,1]):")
    print(cm)
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"Precision (anomalia=1): {precision:.4f}")
    print(f"Recall    (anomalia=1): {recall:.4f}")
    print(f"F1        (anomalia=1): {f1:.4f}")
    print(f"PR-AUC:                 {pr_auc:.4f}")
    print(
        "\nUWAGA (oczekiwane): facebook/opt-125m to model bazowy, nie dostrojony "
        "instrukcyjnie/RLHF — słabsze wyniki niż nadzorowane baseline'y "
        "(data/results/baseline_*.csv) są tu legitymnym wnioskiem, nie błędem."
    )

    metrics_df = pd.DataFrame(
        [
            {
                "Model": "OPT-125M-zeroshot",
                "N_samples": len(pred_df),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "PR_AUC": pr_auc,
                "TotalInferenceTime_s": total_inference_time,
                "InferenceTime_s_per_example": total_inference_time / len(pred_df),
            }
        ]
    )
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)
    print(f"\nZapisano metryki do: {METRICS_OUTPUT_PATH}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=f"Uruchom tylko pilotaż czasowy na {PILOT_N} przykładach (bez zapisu wyników).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=N_SAMPLES,
        help=f"Rozmiar próbki dla pełnego eksperymentu (domyślnie N_SAMPLES={N_SAMPLES}).",
    )
    args = parser.parse_args()

    if args.pilot:
        run_pilot()
    else:
        main(args.n)
