# %%
import csv
from pathlib import Path
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.masking import MaskingInstruction

RAW = Path("data/raw")
OUT = Path("data/processed"); OUT.mkdir(parents=True, exist_ok=True)

# Rozmiar okna (liczba zdarzeń/linii) używanego do agregacji sekwencji BGL.
# Zbiór BGL nie ma naturalnego identyfikatora sesji (jak blk_id w HDFS),
# więc okna o stałym rozmiarze budujemy sztucznie, w kolejności występowania w pliku.
WINDOW_SIZE = 20

# Własna, niezależna instancja TemplateMiner — NIE współdzielona z parserem HDFS (src/prepare.py).
cfg = TemplateMinerConfig()

# ZDIAGNOZOWANY PROBLEM: unikalne identyfikatory sprzętowe (numery seryjne, adresy
# MAC/IP, kody węzłów/szaf typu "R02-M1-N0-C:J12-U11") pojawiające się w treści
# komunikatów BGL nie były maskowane przed tokenizacją Drain3, więc każda unikalna
# wartość tworzyła osobny "szablon" (Occurrences=1), mimo że strukturalnie chodzi
# o ten sam typ zdarzenia. Poniższe maski są nakładane na treść komunikatu ZANIM
# Drain3 zrobi tokenizację/klastrowanie (mechanizm: cfg.masking_instructions,
# zweryfikowany w drain3/template_miner_config.py i drain3/masking.py).
#
# Pierwsze cztery wzorce (IP, ID, HEX, NUM) są zaadaptowane 1:1 z przykładowego,
# przetestowanego zestawu z komentarza na końcu pliku drain3/masking.py (biblioteka
# instalowana w /Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/
# site-packages/drain3/masking.py) — nie są wymyślone od zera. Piąty wzorzec (LOC)
# to własna maska dopasowana do formatu kodów węzłów/szaf BGL, potwierdzonego
# przeglądem próbki data/raw/BGL.log (grep na polu Node/NodeRepeat oraz na treści
# komunikatów, np. linia z "PrepareForService ... mLctn(R25-M1-N2) ...").
cfg.masking_instructions = [
    # Własna maska: kody węzłów/szaf BGL, np. "R25-M1-N2" lub "R02-M1-N0-C:J12-U11".
    # Format potwierdzony na data/raw/BGL.log: Rxx-My-Nz[-L:Jaa-Ubb], gdzie z to
    # cyfra szesnastkowa (0-9A-Fa-f, np. "NE", "ND", "Nf"), a L to litera modułu
    # (obserwowano C i I). Kody te występują nie tylko w polu Node, ale też wewnątrz
    # treści wielu różnych typów komunikatów (PrepareForService, ciod: In packet
    # from node, itd.), więc ich zamaskowanie generalizuje wiele typów zdarzeń naraz,
    # a nie tylko jeden. Umieszczona przed maskami ogólnymi (IP/ID/HEX/NUM), żeby
    # w pełni "zająć" te tokeny, zanim spróbują ich dopasować wzorce bardziej ogólne.
    MaskingInstruction(
        r"((?<=[^A-Za-z0-9])|^)(R\d{2}-M\d-N[0-9A-Fa-f](?:-[A-Za-z]:J\d{2}-U\d{2})?)((?=[^A-Za-z0-9])|$)",
        "LOC",
    ),
    # Adresy IP, np. "mIp(10.2.2.80)", "socket to 172.16.96.116:33569".
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})((?=[^A-Za-z0-9])|$)", "IP"),
    # Identyfikatory złożone z 3+ grup hex rozdzielonych dwukropkiem — łapie adresy
    # MAC-podobne, np. "mLp(FF:F2:9F:16:CF:0F:00:0D:60:E9:30:F0)".
    # UWAGA: oryginalny przykład z masking.py używa TYLKO małych liter [0-9a-f] —
    # w BGL wartości mLp są zapisane WIELKIMI literami, więc rozszerzono klasę
    # znaków o [A-F], inaczej maska w ogóle by się nie dopasowała (sprawdzone
    # empirycznie: bez tej poprawki mLp zostawało prawie w całości niezamaskowane).
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(([0-9a-fA-F]{2,}:){3,}([0-9a-fA-F]{2,}))((?=[^A-Za-z0-9])|$)", "ID"),
    # Wartości szesnastkowe z prefiksem 0x, np. "mask 0x05", "dcr 0x0157".
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(0x[a-f0-9A-F]+)((?=[^A-Za-z0-9])|$)", "HEX"),
    # Samodzielne liczby całkowite (na końcu, żeby nie "zjadła" cyfr będących
    # częścią wzorców powyżej), np. "Service Action 310", "core.2275".
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)([\-\+]?\d+)((?=[^A-Za-z0-9])|$)", "NUM"),
]

# Wybór progu drain_sim_th (eksperyment na data/raw/BGL.log, próbka 2k linii, RAZEM
# z maskami powyżej): przetestowano 0.3 / 0.4 / 0.5.
#   - 0.3 (bardziej permisywny): 100 szablonów / 23 singletony — pozornie lepiej,
#     ALE ręczna inspekcja bgl_templates.csv pokazała błędne scalanie ewidentnie
#     różnych typów zdarzeń w jeden nadmiernie ogólny szablon, np.:
#       "data storage interrupt" (30) + "data address: <HEX>" (8)
#       + "data address space...<NUM>" (5)  ->  "data <*> <*>" (43)
#     oraz analogicznie "debug interrupt enable...<NUM>" + "debug wait enable...<NUM>"
#     -> "debug <*> <*>", i "instruction address..." / "machine check..." — czyli
#     regresja jakości szablonów (gorsza niż zostawienie singletonów). ODRZUCONE.
#   - 0.4 i 0.5 dają IDENTYCZNY wynik na tej próbce: 105 szablonów / 31 singletonów —
#     CZYLI BEZ ZMIANY liczby singletonów względem stanu sprzed dodania masek (też
#     105/31). Maski same w sobie nie generują żadnej regresji (te same duże/dobrze
#     działające klastry co bez masek, np. Occurrences>50, pozostają nietknięte) i
#     realnie POPRAWIAJĄ TREŚĆ wielu szablonów (np. numery seryjne/MAC/IP/kody węzłów
#     są teraz abstrahowane jako <ID>/<IP>/<LOC> zamiast literalnych wartości), ale NIE
#     redukują liczby singletonów na tej małej próbce. Zweryfikowano niezależnie
#     (świeży rerun, liczenie bezpośrednio z bgl_templates.csv): pozostałe 31
#     singletonów to w większości typy komunikatów występujące dokładnie RAZ w całej
#     próbce 2000 linii — żadne maskowanie wartości tego nie naprawi, bo nie ma
#     drugiego wystąpienia do połączenia (spodziewana poprawa dopiero na pełnym,
#     ~4.7-mln-liniowym zbiorze BGL, gdzie te same typy zdarzeń będą się powtarzać).
#     Dodatkowo zidentyfikowano jeden case poza zasięgiem maskowania: pary linii typu
#     "PrepareForService shutting down NodeCard(..." vs "...Node card(..." różnią się
#     zapisem ze spacją/bez spacji, co daje RÓŻNĄ liczbę tokenów i kieruje je do
#     innej gałęzi drzewa Drain3 niezależnie od masek — analogiczny mechanizm do
#     problemu z listami block-ID w HDFS (src/prepare.py), wymagałby osobnej
#     normalizacji tekstu, nie samego maskowania wartości.
# Wybrano 0.4 (bez zmian względem wartości domyślnej): daje taki sam efekt jak 0.5
# na tej próbce, więc nie ma powodu podnosić progu, a jest to wartość bezpieczniejsza
# (mniej permisywna) na wypadek większej różnorodności danych w pełnym zbiorze BGL.
cfg.drain_sim_th = 0.4
miner = TemplateMiner(config=cfg)

# %%
# Format linii BGL (pola oddzielone białymi znakami):
# Label Timestamp Date Node Time NodeRepeat Type Component Level Content...
# Content to reszta linii do końca (może zawierać spacje) — zachowujemy ją
# dzięki split(maxsplit=9), które nie rozdziela dziesiątego pola.
N_FIELDS = 10
CONTENT_MAXSPLIT = N_FIELDS - 1

# Wiersze pisane są bezpośrednio do CSV w miarę przetwarzania (streaming) —
# dla docelowych ~4.7 mln linii unika to trzymania wszystkich okien w pamięci naraz.
seq_file = open(OUT / "bgl_sequences.csv", "w", newline="", encoding="utf-8")
seq_writer = csv.writer(seq_file)
seq_writer.writerow(["WindowId", "EventSequence", "NumEvents", "StartTimestamp", "Label"])

window_events = []
window_labels = []
window_start_ts = None
window_id = 0

processed = 0
skipped = 0
n_normal = 0
n_anomalous = 0


def flush_window():
    """Zapisuje bieżące (ewentualnie niepełne) okno do CSV i resetuje bufor."""
    global window_id, window_events, window_labels, window_start_ts, n_normal, n_anomalous
    if not window_events:
        return
    window_label = 1 if any(window_labels) else 0
    seq_writer.writerow(
        [
            window_id,
            " ".join(str(e) for e in window_events),
            len(window_events),
            window_start_ts,
            window_label,
        ]
    )
    if window_label:
        n_anomalous += 1
    else:
        n_normal += 1
    window_id += 1
    window_events = []
    window_labels = []
    window_start_ts = None


BGL_LOG = RAW / "BGL.log"
if not BGL_LOG.exists():
    raise SystemExit(f"Brak pliku wejściowego: {BGL_LOG} — pobierz dane przed uruchomieniem parsera.")

with open(BGL_LOG, encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        parts = line.rstrip("\n").split(None, CONTENT_MAXSPLIT)
        if len(parts) < N_FIELDS:
            skipped += 1
            continue

        label_token, ts_token = parts[0], parts[1]
        content = parts[9]

        try:
            timestamp = int(ts_token)
        except ValueError:
            skipped += 1
            continue

        line_label = 0 if label_token == "-" else 1
        eid = miner.add_log_message(content)["cluster_id"]

        if window_start_ts is None:
            window_start_ts = timestamp
        window_events.append(eid)
        window_labels.append(line_label)

        if len(window_events) == WINDOW_SIZE:
            flush_window()

        processed += 1
        if i and i % 1_000_000 == 0:
            print(f"{i:>10} linii | {window_id:>7} okien | {len(miner.drain.clusters)} szablonów")

# ostatnie, niepełne okno też zapisujemy
flush_window()
seq_file.close()

# %%
with open(OUT / "bgl_templates.csv", "w", newline="", encoding="utf-8") as tmpl_file:
    tmpl_writer = csv.writer(tmpl_file)
    tmpl_writer.writerow(["EventId", "Template", "Occurrences"])
    for c in sorted(miner.drain.clusters, key=lambda c: -c.size):
        tmpl_writer.writerow([c.cluster_id, c.get_template(), c.size])

# %%
n_windows = n_normal + n_anomalous

print("=== Podsumowanie parsowania BGL ===")
print(f"Przetworzone linie: {processed}")
print(f"Niesparsowane linie: {skipped}")
print(f"Liczba okien: {n_windows} (rozmiar okna = {WINDOW_SIZE})")
print(f"  - okna normalne (Label=0): {n_normal}")
print(f"  - okna anomalne (Label=1): {n_anomalous}")
print(f"Liczba unikalnych szablonów: {len(miner.drain.clusters)}")
