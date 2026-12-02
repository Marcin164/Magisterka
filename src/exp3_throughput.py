import itertools
import os
import re
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from transformers import AutoTokenizer

from llm import BATCH_SIZE, MODELS, load_classifier, score_classifier_batch
from prompts import events_text, load_templates

dataset, lines = sys.argv[1], int(sys.argv[2])
LLM_SAMPLE = 200
WINDOW_SIZE = 20
HEADER = re.compile(r"^(\d{6}) (\d{6}) \d+ [A-Z]+ [^:]+: (.*)$")
BLK = re.compile(r"blk_-?\d+")
MASKS = {
    "hdfs": [MaskingInstruction(r"(?:blk_-?\d+\s+){1,}blk_-?\d+", "BLKLIST")],
    "bgl": [
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(R\d{2}-M\d-N[0-9A-Fa-f](?:-[A-Za-z]:J\d{2}-U\d{2})?)((?=[^A-Za-z0-9])|$)", "LOC"),
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})((?=[^A-Za-z0-9])|$)", "IP"),
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(([0-9a-fA-F]{2,}:){3,}([0-9a-fA-F]{2,}))((?=[^A-Za-z0-9])|$)", "ID"),
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)(0x[a-f0-9A-F]+)((?=[^A-Za-z0-9])|$)", "HEX"),
        MaskingInstruction(r"((?<=[^A-Za-z0-9])|^)([\-\+]?\d+)((?=[^A-Za-z0-9])|$)", "NUM"),
    ],
}
RAW = {"hdfs": "data/raw/HDFS.log", "bgl": "data/raw/BGL.log"}


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)


train = pd.read_csv(f"data/processed/{dataset}_train.csv", usecols=["EventSequence", "Label"], dtype={"EventSequence": str})
templates = load_templates(dataset)
detector = make_pipeline(TfidfVectorizer(), LogisticRegression(class_weight="balanced", max_iter=5000))
detector.fit(train["EventSequence"].map(lambda s: " ".join(templates[e] for e in s.split())), train["Label"])

cfg = TemplateMinerConfig()
cfg.drain_sim_th = 0.4
cfg.masking_instructions = MASKS[dataset]
miner = TemplateMiner(config=cfg)

start = time.time()
sessions = defaultdict(list)
parsed = 0
with open(RAW[dataset], encoding="utf-8", errors="ignore") as f:
    for line in itertools.islice(f, lines):
        if dataset == "hdfs":
            m = HEADER.match(line.rstrip("\n"))
            if not m:
                continue
            blocks = set(BLK.findall(m.group(3)))
            if not blocks:
                continue
            event = miner.add_log_message(m.group(3))["cluster_id"]
            for block in blocks:
                sessions[block].append(event)
        else:
            parts = line.rstrip("\n").split(maxsplit=9)
            if len(parts) < 10:
                continue
            sessions[parsed // WINDOW_SIZE].append(miner.add_log_message(parts[9])["cluster_id"])
        parsed += 1
parse_seconds = time.time() - start

chunk_templates = {str(c.cluster_id): c.get_template() for c in miner.drain.clusters}
sequences = [" ".join(map(str, events)) for events in sessions.values()]

start = time.time()
words = [" ".join(chunk_templates[e] for e in s.split()) for s in sequences]
detector.decision_function(words)
tfidf_seconds = time.time() - start
peak_baseline = peak_gb()

tokenizer = AutoTokenizer.from_pretrained(MODELS["opt-125m"])
model = load_classifier("opt-125m", tokenizer.pad_token_id).eval()
sample = sequences[:LLM_SAMPLE]
score_classifier_batch(model, [tokenizer(events_text(sample[0], chunk_templates), truncation=True, max_length=512)["input_ids"]], tokenizer.pad_token_id)
start = time.time()
for b in range(0, len(sample), BATCH_SIZE):
    batch = [tokenizer(events_text(s, chunk_templates), truncation=True, max_length=512)["input_ids"] for s in sample[b:b + BATCH_SIZE]]
    score_classifier_batch(model, batch, tokenizer.pad_token_id)
llm_ms = 1000 * (time.time() - start) / len(sample)

row = {
    "Dataset": dataset, "Lines": lines, "ParsedLines": parsed, "Sessions": len(sequences), "Templates": len(chunk_templates),
    "ParseSeconds": parse_seconds, "LinesPerSecond": lines / parse_seconds,
    "TfidfSeconds": tfidf_seconds, "TfidfMsPerSession": 1000 * tfidf_seconds / len(sequences), "PeakGB_Baseline": peak_baseline,
    "LlmSample": len(sample), "LlmMsPerSession": llm_ms, "LlmSecondsEstimated": llm_ms * len(sequences) / 1000,
    "PeakGB_Total": peak_gb(), "Threads": torch.get_num_threads(),
}
path = "data/results/exp3/throughput.csv"
Path(path).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
print(pd.Series(row).to_string())
