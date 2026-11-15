# %%
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

HEADER = re.compile(r"^(\d{6}) (\d{6}) \d+ [A-Z]+ [^:]+: (.*)$")
BLK = re.compile(r"blk_-?\d+")

cfg = TemplateMinerConfig()
cfg.drain_sim_th = 0.4
cfg.masking_instructions = [MaskingInstruction(r"(?:blk_-?\d+\s+){1,}blk_-?\d+", "BLKLIST")]
miner = TemplateMiner(config=cfg)

sessions = defaultdict(list)
start_time = {}

with open("data/raw/HDFS.log", encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        if i % 1_000_000 == 0:
            print(f"{i} linii")
        m = HEADER.match(line.rstrip("\n"))
        if not m:
            continue
        date, time, content = m.groups()
        blocks = set(BLK.findall(content))
        if not blocks:
            continue
        event_id = miner.add_log_message(content)["cluster_id"]
        for block in blocks:
            sessions[block].append(event_id)
            start_time.setdefault(block, date + time)

labels = pd.read_csv("data/raw/anomaly_label.csv")
labels = dict(zip(labels["BlockId"], (labels["Label"] == "Anomaly").astype(int)))

sequences = pd.DataFrame({
    "BlockId": list(sessions),
    "EventSequence": [" ".join(map(str, events)) for events in sessions.values()],
    "NumEvents": [len(events) for events in sessions.values()],
    "StartTimestamp": [start_time[block] for block in sessions],
    "Label": [labels[block] for block in sessions],
})
templates = pd.DataFrame(
    [(c.cluster_id, c.get_template(), c.size) for c in sorted(miner.drain.clusters, key=lambda c: -c.size)],
    columns=["EventId", "Template", "Occurrences"],
)

Path("data/processed").mkdir(parents=True, exist_ok=True)
sequences.to_csv("data/processed/hdfs_sequences.csv", index=False)
templates.to_csv("data/processed/hdfs_templates.csv", index=False)

print(f"bloków: {len(sequences)}, anomalii: {sequences['Label'].sum()}, szablonów: {len(templates)}")
