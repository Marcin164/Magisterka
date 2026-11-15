import os
import resource
import sys
import time

import pandas as pd
import torch
from transformers import AutoTokenizer

from llm import DEVICE, GPU_NAME, MODELS, load_causal_model, load_classifier, score_batch, score_classifier_batch
from prompts import PROMPTS, build_prompt_ids, events_text, load_templates

model_key = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 500
is_bert = model_key == "bert-base"

tokenizer = AutoTokenizer.from_pretrained(MODELS[model_key])
pad_id = tokenizer.pad_token_id
model = load_classifier(model_key, pad_id).eval() if is_bert else load_causal_model(model_key)
size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
normal_ids = tokenizer(PROMPTS["p1"][1], add_special_tokens=False)["input_ids"]
anomaly_ids = tokenizer(PROMPTS["p1"][2], add_special_tokens=False)["input_ids"]


def score_one(ids):
    if is_bert:
        score_classifier_batch(model, [ids], pad_id)
    else:
        score_batch(model, [ids], normal_ids, anomaly_ids, pad_id)


rows = []
for dataset in ["hdfs", "bgl"]:
    templates = load_templates(dataset)
    test = pd.read_csv(f"data/processed/{dataset}_test.csv", usecols=["EventSequence"], dtype=str)
    sample = test["EventSequence"].drop_duplicates().sample(N, random_state=42)
    if is_bert:
        inputs = [tokenizer(events_text(s, templates), truncation=True, max_length=512)["input_ids"] for s in sample]
    else:
        inputs = [build_prompt_ids(dataset, "p1", s, templates, tokenizer) for s in sample]
    score_one(inputs[0])
    start = time.time()
    for ids in inputs:
        score_one(ids)
    seconds = time.time() - start
    rows.append({
        "Model": model_key, "Dataset": dataset, "Device": GPU_NAME, "Dtype": str(next(model.parameters()).dtype),
        "Parameters": model.num_parameters(), "SizeGB": round(size_gb, 2), "N": N,
        "MeanTokens": sum(len(ids) for ids in inputs) / N, "MsPerSequence": 1000 * seconds / N,
    })

peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
df = pd.DataFrame(rows).assign(PeakGB=round(peak_gb, 2))
path = "data/results/exp1/cost.csv"
df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
print(df.to_string())
