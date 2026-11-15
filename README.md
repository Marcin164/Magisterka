# Wykrywanie anomalii w logach systemów rozproszonych za pomocą LLM

Kod części praktycznej pracy magisterskiej *„Zastosowanie dużych modeli językowych do wykrywania
anomalii w logach systemów rozproszonych”*. Zbiory danych: **HDFS_v1** i **BGL** z LogHub.

Pipeline: surowe logi → parsowanie (Drain3) → sekwencje zdarzeń → podział chronologiczny →
baseline'y (PCA, regresja logistyczna, drzewo decyzyjne, liniowy SVM) i modele językowe
(OPT-125M / 350M / 1.3B: zero-shot, few-shot, fine-tuning LoRA i pełny) → ewaluacja i analiza.

---

## 1. Środowisko

| | |
|---|---|
| Python | **3.12** (PyTorch nie publikuje paczek dla 3.14) |
| Lokalnie (Intel Mac, CPU) | `torch==2.2.2` — ostatnia wersja z paczkami dla macOS x86_64; stąd `numpy<2` i `transformers<5` |
| Colab (GPU) | torch z Colaba + `transformers==4.57.6`, `peft==0.21.2` (patrz `colab/`) |

```bash
brew install python@3.12
$(brew --prefix python@3.12)/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Wszystkie polecenia uruchamiać z katalogu głównego projektu przez `.venv/bin/python`.

**Znane obejście:** modele `facebook/opt-125m` i `opt-350m` mają na Hugging Face tylko pliki `.bin`,
a `transformers` blokuje ich wczytanie przy `torch<2.6` (zabezpieczenie CVE-2025-32434). Skrypty
wczytują wagi ręcznie przez `torch.load(..., weights_only=True)` — sama ochrona zostaje zachowana.

## 2. Dane

Surowe logi nie są w repozytorium (HDFS.log ma 1.5 GB). Źródło: LogHub, Zenodo, record 8196385.

| Plik do pobrania | Co z niego trafia do `data/raw/` |
|---|---|
| `HDFS_v1.zip` | `HDFS.log` (11 175 629 linii), `preprocessed/anomaly_label.csv` → `anomaly_label.csv` |
| `BGL.zip` | `BGL.log` (4 747 963 linii; etykieta to pierwszy token linii, `-` = normalna) |

Cytowanie: Xu i in., SOSP 2009 (HDFS); Oliner i Stearley, DSN 2007 (BGL); Zhu i in., ISSRE 2023 (LogHub).

## 3. Kolejność uruchamiania

### Dane

| Krok | Skrypt | Wynik |
|---|---|---|
| Parsowanie HDFS (~4 min) | `src/preparation/parse_hdfs.py` | `data/processed/hdfs_sequences.csv`, `hdfs_templates.csv` |
| Podział HDFS | `src/preparation/split.py hdfs` | `hdfs_{train,val,test}.csv` |
| Parsowanie BGL (~10 min) | `src/preparation/parse_bgl.py` | `bgl_sequences.csv`, `bgl_templates.csv` |
| Podział BGL | `src/preparation/split.py bgl` | `bgl_{train,val,test}.csv` |

### Baseline'y

| Skrypt | Opis |
|---|---|
| `src/baseline_statistical.py` | PCA (metoda z pracy Xu i in.), próg z walidacji |
| `src/baseline_classical.py` | LR / DT / LinearSVC, hiperparametry z walidacji, metryki na nowych wzorcach |
| `src/baseline_eval_llm_sample.py` | te same baseline'y na próbce LLM (1200) i na 89 nowych wzorcach |
| `src/baseline_bgl.py` | baseline'y dla BGL (ta sama metodologia) |

### Modele językowe (HDFS)

| Skrypt | Opis |
|---|---|
| `src/llm_zeroshot_opt125m.py`, `src/llm_zeroshot_opt350m.py` | zero-shot na próbce 1200 (CPU) |
| `src/llm_fewshot_opt125m.py` | few-shot K=4 (demonstracje z train) |
| `src/llm_calibrate.py` | kalibracja kontekstowa (Zhao i in. 2021) — analiza |
| `src/llm_val_threshold.py` | dobór progu na walidacji dla zero-/few-shot |
| `src/eval_novel_patterns.py` | ewaluacja na 89 blokach z nowym wzorcem zdarzeń |
| `src/llm_finetune.py` | fine-tuning (`--mode lora/full`) i zero-shot na GPU (`--mode zeroshot`), modele `opt-125m/350m/1.3b` |
| `src/bert_finetune.py` | fine-tuning BERT (`--mode full/lora`, domyślnie `bert-base-uncased`) — porównanie enkoder vs dekoder; HDFS i BGL (`--dataset`) |

Fine-tuning i większe modele uruchamia się na Colabie: `colab/pack_for_colab.sh` tworzy paczkę,
`colab/finetune_colab.ipynb` zawiera wszystkie przebiegi (instrukcja w pierwszej komórce).

### Analiza

| Skrypt | Opis |
|---|---|
| `src/results_table.py` | zbiorcza tabela z 95% przedziałami ufności (bootstrap) i różnicami sparowanymi; `--dataset hdfs` lub `bgl` |
| `src/exp3_scalability.py` | Eksperyment 3: przepustowość 1K–1M linii, krzywe uczenia, zasoby (uruchamiać na bezczynnym komputerze) |

Wszystkie wyniki trafiają do `data/results/` (pliki `*_metrics.csv` i `*_predictions.csv`).

## 4. Kluczowe decyzje metodologiczne

1. **Podział chronologiczny 70/15/15** (nie losowy) — losowy podział na HDFS przecieka niemal
   identyczne sesje między train i test (krytyka m.in. Le i Zhang). Ten sam podział dla wszystkich metod.
2. **Wspólna próbka ewaluacyjna LLM:** 1200 bloków z testu z naturalnym odsetkiem anomalii (16),
   lista w `data/results/llm_zeroshot_opt125m_predictions.csv`. Pełny test (86 260) liczony tylko
   dla konfiguracji finalnych (koszt CPU ~18 h na konfigurację).
3. **Klasyfikacja LLM:** porównanie pełnego log-prawdopodobieństwa słów-etykiet `" normal"`
   vs `" anomalous"` (suma po wszystkich tokenach — słowa mają różną liczbę tokenów).
4. **Próg decyzji z walidacji** dla wszystkich metod opartych na score (PCA i LLM), ta sama reguła
   (maksimum F1 na val, `score >= próg`). Kalibracja bez etykiet okazała się na tym zadaniu krucha.
5. **Nowe wzorce:** reprezentacja „bag of events” ma bardzo niską kardynalność (~550 unikalnych
   wektorów na 400 tys. wierszy), więc większość testu to wzorce widziane w treningu. 89 bloków
   testowych z nowym wzorcem (`data/processed/hdfs_test_novel_patterns.csv`) mierzy uogólnianie.
6. **Fine-tuning na unikalnych sekwencjach:** 402 542 wiersze treningowe to tylko 17 460 różnych
   sekwencji; trening na unikalnych skraca go ~23×. Strata liczona tylko na tokenach słowa-etykiety,
   tym samym promptem i tym samym scoringiem co zero-shot.
7. **Przedziały ufności:** przy 16 / 12 anomaliach wartości punktowe są mocno zaszumione — wnioski
   opierać na przedziałach z `summary_hdfs.csv` i różnicach z `summary_hdfs_diffs.csv`.

## 5. Struktura repozytorium

```
src/            kod (opis wyżej); src/_archive/ — pierwszy prototyp parsera
colab/          notebook i skrypt pakujący dla Google Colab
data/raw/       surowe logi (poza repozytorium)
data/processed/ dane po parsowaniu i podziale (w repozytorium tylko małe pliki definiujące ewaluację)
data/results/   metryki i predykcje wszystkich eksperymentów
data/models/    wagi modeli (poza repozytorium)
```
