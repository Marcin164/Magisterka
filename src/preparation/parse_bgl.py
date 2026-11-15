# %%
from pathlib import Path

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

WINDOW_SIZE = 20

cfg = TemplateMinerConfig()
cfg.drain_sim_th = 0.4
cfg.masking_instructions = [
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(R\d{2}-M\d-N[0-9A-Fa-f](?:-[A-Za-z]:J\d{2}-U\d{2})?)((?=[^A-Za-z0-9])|$)", "LOC"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})((?=[^A-Za-z0-9])|$)", "IP"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(([0-9a-fA-F]{2,}:){3,}([0-9a-fA-F]{2,}))((?=[^A-Za-z0-9])|$)", "ID"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(0x[a-f0-9A-F]+)((?=[^A-Za-z0-9])|$)", "HEX"),
    MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)([\-\+]?\d+)((?=[^A-Za-z0-9])|$)", "NUM"),
]
miner = TemplateMiner(config=cfg)

events, labels, timestamps = [], [], []

with open("data/raw/BGL.log", encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        if i % 1_000_000 == 0:
            print(f"{i} linii")
        parts = line.rstrip("\n").split(maxsplit=9)
        if len(parts) < 10:
            continue
        labels.append(0 if parts[0] == "-" else 1)
        timestamps.append(int(parts[1]))
        events.append(miner.add_log_message(parts[9])["cluster_id"])

# %%
windows = []
for window_id, start in enumerate(range(0, len(events), WINDOW_SIZE)):
    end = start + WINDOW_SIZE
    windows.append({
        "WindowId": window_id,
        "EventSequence": " ".join(map(str, events[start:end])),
        "NumEvents": len(events[start:end]),
        "StartTimestamp": timestamps[start],
        "Label": int(any(labels[start:end])),
    })

sequences = pd.DataFrame(windows)
templates = pd.DataFrame(
    [(c.cluster_id, c.get_template(), c.size) for c in sorted(miner.drain.clusters, key=lambda c: -c.size)],
    columns=["EventId", "Template", "Occurrences"],
)

Path("data/processed").mkdir(parents=True, exist_ok=True)
sequences.to_csv("data/processed/bgl_sequences.csv", index=False)
templates.to_csv("data/processed/bgl_templates.csv", index=False)

print(f"okien: {len(sequences)}, anomalii: {sequences['Label'].sum()}, szablonów: {len(templates)}")
