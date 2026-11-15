# %%
import csv
import re
from pathlib import Path
from collections import defaultdict
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.masking import MaskingInstruction

RAW = Path("data/raw")
OUT = Path("data/processed"); OUT.mkdir(parents=True, exist_ok=True)

HEADER = re.compile(r"^(\d{6}) (\d{6}) \d+ [A-Z]+ [^:]+: (.*)$")
BLK = re.compile(r"blk_-?\d+")
 
cfg = TemplateMinerConfig()
cfg.drain_sim_th = 0.4
cfg.masking_instructions = [
    MaskingInstruction(r"(?:blk_-?\d+\s+){1,}blk_-?\d+", "BLKLIST"),
]
miner = TemplateMiner(config=cfg)

sessions, first_ts = defaultdict(list), {}
skipped = 0

HDFS_LOG = RAW / "HDFS.log"
if not HDFS_LOG.exists():
    raise SystemExit(f"Brak pliku wejściowego: {HDFS_LOG} — pobierz dane przed uruchomieniem parsera.")

with open(HDFS_LOG, encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        m = HEADER.match(line.rstrip("\n"))
        if not m:
            skipped += 1
            continue
        date, time, content = m.groups()
        blocks = set(BLK.findall(content))
        if not blocks:
            skipped += 1
            continue
        eid = miner.add_log_message(content)["cluster_id"]
        for b in blocks:
            sessions[b].append(eid)
            first_ts.setdefault(b, date + time)
        if i and i % 1_000_000 == 0:
            print(f"{i:>10} linii | {len(sessions):>7} bloków | {len(miner.drain.clusters)} szablonów")

print(f"pominięte linie: {skipped}")

# %%
# Wczytanie etykiet (LogHub HDFS: anomaly_label.csv, kolumny BlockId i Label -> Normal/Anomaly)
LABEL_FILE = RAW / "anomaly_label.csv"
labels = {}
labels_available = LABEL_FILE.exists()

if labels_available:
    with open(LABEL_FILE, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            labels[row["BlockId"]] = 1 if row["Label"].strip().lower() == "anomaly" else 0
    print(f"wczytano etykiety dla {len(labels)} bloków")
else:
    print(
        "UWAGA: nie znaleziono data/raw/anomaly_label.csv — etykiety są niedostępne. "
        "Pobierz plik z LogHub przed eksperymentami wymagającymi etykiet (kolumna Label "
        "zostanie zapisana jako brak wartości dla wszystkich bloków)."
    )

# %%
# Zapis sekwencji zdarzeń per blok
rows = []
for blk, seq in sessions.items():
    label = labels.get(blk) if labels_available else None
    rows.append({
        "BlockId": blk,
        "EventSequence": " ".join(str(e) for e in seq),
        "NumEvents": len(seq),
        "StartTimestamp": first_ts[blk],
        "Label": label,
    })

with open(OUT / "hdfs_sequences.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["BlockId", "EventSequence", "NumEvents", "StartTimestamp", "Label"])
    writer.writeheader()
    writer.writerows(rows)

print(f"zapisano {len(rows)} sekwencji do {OUT / 'hdfs_sequences.csv'}")

# %%
# Zapis tabeli wyekstrahowanych szablonów
templates = [
    {"EventId": c.cluster_id, "Template": c.get_template(), "Occurrences": c.size}
    for c in miner.drain.clusters
]
templates.sort(key=lambda t: -t["Occurrences"])

with open(OUT / "hdfs_templates.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["EventId", "Template", "Occurrences"])
    writer.writeheader()
    writer.writerows(templates)

print(f"zapisano {len(templates)} szablonów do {OUT / 'hdfs_templates.csv'}")

# %%
# Podsumowanie
n_blocks = len(rows)
n_normal = sum(1 for r in rows if r["Label"] == 0)
n_anomaly = sum(1 for r in rows if r["Label"] == 1)
n_missing = sum(1 for r in rows if r["Label"] is None)
seq_lengths = [r["NumEvents"] for r in rows]

print("\n=== Podsumowanie ===")
print(f"Liczba bloków: {n_blocks}")
if labels_available:
    print(f"Rozkład etykiet: normalne (0) = {n_normal}, anomalie (1) = {n_anomaly}, brak = {n_missing}")
else:
    print(f"Rozkład etykiet: niedostępny (brak dla wszystkich {n_missing} bloków — brak pliku anomaly_label.csv)")
print(f"Liczba unikalnych szablonów: {len(templates)}")
if seq_lengths:
    print(
        f"Długość sekwencji: min={min(seq_lengths)}, "
        f"średnia={sum(seq_lengths) / len(seq_lengths):.2f}, max={max(seq_lengths)}"
    )
