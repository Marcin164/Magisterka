import os
import sys
import time
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from llm import BATCH_SIZE, MODELS, load_causal_model, score_batch
from prompts import PROMPTS, build_prompt_ids, load_templates

dataset, model_key, prompt_name = sys.argv[1:4]

out_path = f"data/results/exp1/scores/{dataset}_{model_key}_{prompt_name}.csv"
partial_path = out_path + ".partial.csv"
Path(out_path).parent.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(f"data/processed/{dataset}_val.csv", usecols=["EventSequence"], dtype=str)
test = pd.read_csv(f"data/processed/{dataset}_test.csv", usecols=["EventSequence"], dtype=str)
sequences = pd.concat([val, test])["EventSequence"].drop_duplicates()

done = set()
if os.path.exists(partial_path):
    done = set(pd.read_csv(partial_path, usecols=["EventSequence"], dtype=str)["EventSequence"])
else:
    pd.DataFrame(columns=["EventSequence", "LogProbNormal", "LogProbAnomaly", "Score"]).to_csv(partial_path, index=False)
todo = [s for s in sequences if s not in done]
print(f"{dataset} {model_key} {prompt_name}: unikalnych {len(sequences)}, do policzenia {len(todo)}")

tokenizer = AutoTokenizer.from_pretrained(MODELS[model_key])
templates = load_templates(dataset)
_, normal, anomaly = PROMPTS[prompt_name]
normal_ids = tokenizer(normal, add_special_tokens=False)["input_ids"]
anomaly_ids = tokenizer(anomaly, add_special_tokens=False)["input_ids"]

prompts = [(s, build_prompt_ids(dataset, prompt_name, s, templates, tokenizer)) for s in todo]
prompts.sort(key=lambda item: len(item[1]))

model = load_causal_model(model_key)
start = time.time()
for b in range(0, len(prompts), BATCH_SIZE):
    batch = prompts[b:b + BATCH_SIZE]
    results = score_batch(model, [ids for _, ids in batch], normal_ids, anomaly_ids, tokenizer.pad_token_id)
    rows = [(s, n, a, a - n) for (s, _), (n, a) in zip(batch, results)]
    pd.DataFrame(rows).to_csv(partial_path, mode="a", header=False, index=False)
    if b % (BATCH_SIZE * 50) == 0:
        print(f"{b + len(batch)}/{len(prompts)}, {time.time() - start:.0f} s", flush=True)

os.rename(partial_path, out_path)
print(f"gotowe: {out_path}, {time.time() - start:.0f} s")
