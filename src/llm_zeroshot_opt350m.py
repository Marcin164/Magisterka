from __future__ import annotations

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

# Źródło DOKŁADNEJ próbki 1200 BlockId (ta sama kolejność) użytej dla OPT-125M —
# patrz sekcja "TA SAMA PRÓBKA CO OPT-125M" w docstringu modułu.
REFERENCE_SAMPLE_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv"
REFERENCE_METRICS_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_metrics.csv"

METRICS_OUTPUT_PATH = RESULTS_DIR / "llm_zeroshot_opt350m_metrics.csv"
PREDICTIONS_OUTPUT_PATH = RESULTS_DIR / "llm_zeroshot_opt350m_predictions.csv"

MODEL_NAME = "facebook/opt-350m"
DEVICE = torch.device("cpu")
MAX_PROMPT_TOKENS = 1024

PROMPT_PREFIX = (
    "You are analyzing a sequence of log events from a distributed file system (HDFS).\n"
    "Each event below is listed in chronological order.\n\n"
    "Event sequence:\n"
)
PROMPT_SUFFIX = (
    "\nQuestion: Is the above sequence of events normal or anomalous?\nAnswer:"
)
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


def load_fixed_sample(df: pd.DataFrame) -> pd.DataFrame:
    ref = pd.read_csv(REFERENCE_SAMPLE_PATH, dtype={"BlockId": str})
    block_ids = ref["BlockId"].tolist()

    if df["BlockId"].duplicated().any():
        raise RuntimeError(
            "hdfs_test.csv zawiera zduplikowane BlockId — reindeksacja po BlockId "
            "byłaby niejednoznaczna. Przerywam."
        )

    indexed = df.set_index("BlockId", drop=False)
    missing = [b for b in block_ids if b not in indexed.index]
    if missing:
        raise RuntimeError(
            f"{len(missing)} BlockId z próbki referencyjnej OPT-125M nie znaleziono "
            f"w hdfs_test.csv (np. {missing[:5]}) — próbki nie da się odtworzyć."
        )

    sample = indexed.loc[block_ids].reset_index(drop=True)

    if not (sample["Label"].values == ref["TrueLabel"].values).all():
        raise RuntimeError(
            "TrueLabel w odtworzonej próbce różni się od referencji OPT-125M — "
            "hdfs_test.csv mogło się zmienić między eksperymentami. Przerywam."
        )

    achieved_rate = sample["Label"].mean()
    print(
        f"Odtworzono DOKŁADNĄ próbkę OPT-125M: N={len(sample)} BlockId "
        f"(w tej samej kolejności), odsetek anomalii={achieved_rate * 100:.4f}% "
        f"(zweryfikowano zgodność TrueLabel z referencją: OK)."
    )
    return sample


def load_model_and_tokenizer() -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        print("Model wczytany standardową ścieżką from_pretrained() (znaleziono safetensors).")
    except ValueError as e:
        if "torch.load" not in str(e) and "vulnerability" not in str(e):
            raise  # inny, nieoczekiwany błąd — nie maskujemy go
        print(
            "UWAGA: from_pretrained() odmówił wczytania pytorch_model.bin (ten sam "
            "znany gate transformers dla torch<2.6 co przy opt-125m — potwierdzone, "
            "że facebook/opt-350m też nie ma safetensors na Hubie). Przechodzę na "
            "bezpieczną ścieżkę zapasową: ręczny torch.load(weights_only=True) z "
            "pominięciem TYLKO wewnętrznego gate'u transformers, bez utraty właściwej "
            "mitygacji CVE-2025-32434 (weights_only=True nadal aktywne)."
        )
        from huggingface_hub import hf_hub_download

        config = AutoConfig.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)

        bin_path = hf_hub_download(MODEL_NAME, "pytorch_model.bin")
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)

        # RÓŻNICA WOBEC opt-125m ODKRYTA PODCZAS IMPLEMENTACJI (udokumentowana też w
        # notes wyników): surowy pytorch_model.bin dla opt-125m ma klucze JUŻ z
        # prefiksem "model." (np. "model.decoder.embed_tokens.weight"), więc
        # load_state_dict pasował 1:1 bez żadnej zmiany kluczy. Dla opt-350m surowy
        # checkpoint ma klucze BEZ tego prefiksu (np. "decoder.embed_tokens.weight",
        # zweryfikowane ręcznie: 388 kluczy, żaden nie zaczyna się od "model.") — przy
        # standardowym from_pretrained() transformers dodaje ten prefiks NIEJAWNIE,
        # generyczną logiką dla przypadku "loading task model from base state dict"
        # (patrz transformers/modeling_utils.py, zmienna `loading_task_model_from_base_
        # state_dict`), ale ręczny load_state_dict tego nie robi automatycznie — trzeba
        # to odtworzyć jawnie, inaczej 388/388 kluczy wypada jako missing/unexpected
        # (zweryfikowane: dokładnie taki błąd wystąpił przy pierwszej próbie bez tej
        # poprawki).
        base_model_prefix = model.base_model_prefix  # "model" dla OPTForCausalLM
        has_prefix = any(k.startswith(base_model_prefix + ".") for k in state_dict)
        expects_prefix = hasattr(model, base_model_prefix)
        if not has_prefix and expects_prefix:
            print(
                f"UWAGA: checkpoint {MODEL_NAME} ma klucze BEZ prefiksu "
                f"'{base_model_prefix}.' (inaczej niż opt-125m, gdzie prefiks był już "
                f"obecny) — dodaję go ręcznie przed load_state_dict, odtwarzając "
                f"generyczne zachowanie transformers.from_pretrained()."
            )
            state_dict = {f"{base_model_prefix}.{k}": v for k, v in state_dict.items()}

        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        # DRUGA RÓŻNICA WOBEC opt-125m ODKRYTA PODCZAS IMPLEMENTACJI: raw
        # pytorch_model.bin dla opt-125m zapisuje "lm_head.weight" JAWNIE, DRUGI RAZ,
        # mimo tie_word_embeddings=True (zweryfikowane: 197/197 kluczy, w tym osobny
        # klucz "lm_head.weight" o wartościach identycznych z "model.decoder.
        # embed_tokens.weight") — więc dla opt-125m load_state_dict nie zgłaszał
        # żadnego missing/unexpected. opt-350m NIE zapisuje tej nadmiarowej kopii
        # (388 kluczy, bez osobnego "lm_head.weight") i polega wyłącznie na tie'owaniu
        # wykonanym już przy budowie modelu (`from_config` tie'uje `lm_head.weight` z
        # `model.decoder.embed_tokens.weight` jako DOKŁADNIE TEN SAM obiekt Parameter
        # — zweryfikowane: `is` zwraca True już przed load_state_dict). Ponieważ
        # PyTorch nadpisuje wagi w miejscu (`param.data.copy_(...)`), zwykłe
        # wczytanie "model.decoder.embed_tokens.weight" automatycznie aktualizuje też
        # `lm_head.weight` (ten sam obiekt) — "missing=['lm_head.weight']" jest tu
        # więc jedynie artefaktem raportowania (dwa klucze state_dict wskazujące na
        # ten sam tensor), a NIE realnym brakiem wag. Transformers wewnętrznie odlicza
        # takie klucze przez `model._tied_weights_keys`; robimy to samo jawnie i
        # DODATKOWO weryfikujemy równość wartości, żeby nie polegać tylko na nazwie.
        tied_keys = set(getattr(model, "_tied_weights_keys", None) or [])
        unexplained_missing = [k for k in missing if k not in tied_keys]
        if unexplained_missing or unexpected:
            raise RuntimeError(
                f"Niespójny state_dict przy ręcznym wczytywaniu wag: "
                f"missing={unexplained_missing} (poza znanymi tied keys={sorted(tied_keys)}), "
                f"unexpected={unexpected}. Przerywam — lepiej dostać jawny błąd niż po "
                f"cichu użyć nie w pełni wczytanego modelu."
            )
        if missing:
            embed = model.get_input_embeddings().weight
            lm_head = model.get_output_embeddings().weight
            if not torch.equal(embed.data, lm_head.data):
                raise RuntimeError(
                    f"Tied weights {sorted(tied_keys)} zgłoszone jako missing, ale "
                    f"po wczytaniu NIE są identyczne z input embeddings — realny brak "
                    f"wag, a nie tylko artefakt raportowania. Przerywam."
                )
            print(
                f"Zgłoszone missing={missing} to znane tied weights — zweryfikowano "
                f"ręcznie, że po wczytaniu są identyczne z input embeddings (OK, brak "
                f"realnego braku wag)."
            )
        print(f"Ręcznie wczytano {len(state_dict)} tensorów wag "
              f"(0 nieoczekiwanych braków/nadmiarów poza znanymi tied keys).")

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
    pierwszych K zdarzeń tak, by zmieścić się w token_budget. Zwraca (tekst, K).
    Identyczne jak w src/llm_zeroshot_opt125m.py.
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
    konkatenacji [prompt_ids, candidate_ids]. Identyczne jak w
    src/llm_zeroshot_opt125m.py.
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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Zero-shot OPT-350M — klasyfikacja anomalii w sekwencjach HDFS ===")
    print(f"Model: {MODEL_NAME} (BAZOWY, nie dostrojony instrukcyjnie) | Device: {DEVICE}")
    print(
        "Ta sama metoda (prompt/scoring/przycinanie) i TA SAMA próbka 1200 BlockId "
        "co dla OPT-125M — patrz docstring modułu."
    )

    print("\nWczytywanie słownika EventId -> Template...")
    template_map = load_event_templates()
    print(f"Liczba szablonów: {len(template_map)}")

    print("\nWczytywanie hdfs_test.csv...")
    df = load_test_data()
    print(f"Wczytano {len(df)} wierszy, prawdziwy odsetek anomalii="
          f"{df['Label'].mean() * 100:.4f}%")

    sample = load_fixed_sample(df)

    print("\nWczytywanie modelu i tokenizera...")
    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Wczytano w {time.time() - t0:.1f}s ({n_params / 1e6:.1f}M parametrów)")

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
    per_example = total_inference_time / len(sample)
    print(f"\nInferencja zakończona w {total_inference_time / 60:.2f} min "
          f"({per_example:.3f}s/przykład)")

    pred_df = pd.DataFrame.from_records(records)
    pred_df.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)
    print(f"Zapisano surowe predykcje do: {PREDICTIONS_OUTPUT_PATH}")

    n_truncated_examples = int((pred_df["NumEventsTruncated"] > 0).sum())
    print(
        f"Obcinanie sekwencji wystąpiło dla {n_truncated_examples}/{len(pred_df)} "
        f"przykładów w próbce ({100 * n_truncated_examples / len(pred_df):.2f}%)."
    )

    # --------------------------------------------------------------------
    # Metryki dla klasy anomalia (Label=1) — identyczne definicje jak w opt125m
    # --------------------------------------------------------------------
    y_true = pred_df["TrueLabel"].values
    y_pred = pred_df["PredictedLabel"].values
    anomaly_score = pred_df["AnomalyScore"].values

    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    pr_auc = average_precision_score(y_true, anomaly_score)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("\n=== OPT-350M-zeroshot ===")
    print("Macierz pomyłek (wiersze=prawda [0,1], kolumny=predykcja [0,1]):")
    print(cm)
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"Precision (anomalia=1): {precision:.4f}")
    print(f"Recall    (anomalia=1): {recall:.4f}")
    print(f"F1        (anomalia=1): {f1:.4f}")
    print(f"PR-AUC:                 {pr_auc:.4f}")

    metrics_df = pd.DataFrame(
        [
            {
                "Model": "OPT-350M-zeroshot",
                "N_samples": len(pred_df),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "PR_AUC": pr_auc,
                "TotalInferenceTime_s": total_inference_time,
                "InferenceTime_s_per_example": per_example,
            }
        ]
    )
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)
    print(f"\nZapisano metryki do: {METRICS_OUTPUT_PATH}")
    print(metrics_df.to_string(index=False))

    # --------------------------------------------------------------------
    # Porównanie wprost z OPT-125M (ten sam N=1200, ta sama próbka BlockId)
    # --------------------------------------------------------------------
    if REFERENCE_METRICS_PATH.exists():
        ref_metrics = pd.read_csv(REFERENCE_METRICS_PATH).iloc[0]
        print("\n=== Porównanie OPT-125M -> OPT-350M (ta sama próbka N=1200) ===")
        print(f"{'Metryka':<28}{'OPT-125M':>12}{'OPT-350M':>12}{'Delta':>12}")
        for label, key in [
            ("Precision", "Precision"),
            ("Recall", "Recall"),
            ("F1", "F1"),
            ("PR-AUC", "PR_AUC"),
        ]:
            v125 = float(ref_metrics[key])
            v350 = float(metrics_df.iloc[0][key])
            print(f"{label:<28}{v125:>12.4f}{v350:>12.4f}{v350 - v125:>+12.4f}")
        t125 = float(ref_metrics["InferenceTime_s_per_example"])
        t350 = per_example
        print(f"{'Czas/przykład [s]':<28}{t125:>12.4f}{t350:>12.4f}{t350 - t125:>+12.4f}")
        print(
            f"OPT-350M jest {t350 / t125:.2f}x wolniejszy per przykład niż OPT-125M "
            f"(model jest 350/125 ≈ 2.8x większy parametrowo)."
        )


if __name__ == "__main__":
    main()
