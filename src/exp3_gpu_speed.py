import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from llm import DEVICE, GPU_NAME, MODELS, load_classifier, score_classifier_batch
from prompts import events_text, load_templates

N = int(sys.argv[1]) if len(sys.argv) > 1 else 512
models = sys.argv[2:] or list(MODELS)

rows = []
for model_key in models:
    tokenizer = AutoTokenizer.from_pretrained(MODELS[model_key])
    model = load_classifier(model_key, tokenizer.pad_token_id).eval()
    for dataset in ["hdfs", "bgl"]:
        templates = load_templates(dataset)
        test = pd.read_csv(f"data/processed/{dataset}_test.csv", usecols=["EventSequence"], dtype=str)
        sample = test["EventSequence"].drop_duplicates().sample(N, random_state=42)
        encoded = sorted((tokenizer(events_text(s, templates), truncation=True, max_length=512)["input_ids"] for s in sample), key=len)
        for batch_size in [1, 16]:
            score_classifier_batch(model, encoded[-batch_size:], tokenizer.pad_token_id)
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = time.time()
            for b in range(0, N, batch_size):
                score_classifier_batch(model, encoded[b:b + batch_size], tokenizer.pad_token_id)
            seconds = time.time() - start
            rows.append({
                "Model": model_key, "Dataset": dataset, "Device": GPU_NAME, "BatchSize": batch_size, "N": N,
                "MeanTokens": sum(len(ids) for ids in encoded) / N, "MsPerSequence": 1000 * seconds / N,
                "SequencesPerHour": 3600 * N / seconds,
                "PeakGB": torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else None,
            })
            print(rows[-1], flush=True)
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

path = "data/results/exp3/gpu_speed.csv"
Path(path).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
