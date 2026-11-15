import os
import sys
import time
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from llm import BATCH_SIZE, MODELS, load_causal_model, score_batch
from prompts import PROMPTS, build_prompt_ids, events_text, load_templates

dataset, model_key, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
DEMO_TOKENS = 450

out_path = f"data/results/exp2/scores/{dataset}_{model_key}_fewshot_s{seed}.csv"
partial_path = out_path + ".partial.csv"
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
Path("data/results/exp2/demos").mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(MODELS[model_key])
templates = load_templates(dataset)

train = pd.read_csv(f"data/processed/{dataset}_train.csv", usecols=["EventSequence", "Label"], dtype={"EventSequence": str})
unique_train = (train.groupby("EventSequence")["Label"].mean() > 0.5).astype(int).reset_index()
unique_train["Tokens"] = unique_train["EventSequence"].map(lambda s: len(tokenizer(events_text(s, templates), add_special_tokens=False)["input_ids"]))
short = unique_train[unique_train["Tokens"] <= DEMO_TOKENS]
demos = pd.concat([short[short["Label"] == 0].sample(1, random_state=seed), short[short["Label"] == 1].sample(1, random_state=seed)])
demos = demos.sample(frac=1, random_state=seed)
demos.to_csv(f"data/results/exp2/demos/{dataset}_s{seed}.csv", index=False)
demo_pairs = list(zip(demos["EventSequence"], demos["Label"]))

val = pd.read_csv(f"data/processed/{dataset}_val.csv", usecols=["EventSequence"], dtype=str)
test = pd.read_csv(f"data/processed/{dataset}_test.csv", usecols=["EventSequence"], dtype=str)
sequences = pd.concat([val, test])["EventSequence"].drop_duplicates()

done = set()
if os.path.exists(partial_path):
    done = set(pd.read_csv(partial_path, usecols=["EventSequence"], dtype=str)["EventSequence"])
else:
    pd.DataFrame(columns=["EventSequence", "LogProbNormal", "LogProbAnomaly", "Score"]).to_csv(partial_path, index=False)
todo = [s for s in sequences if s not in done]

_, normal, anomaly = PROMPTS["p1"]
normal_ids = tokenizer(normal, add_special_tokens=False)["input_ids"]
anomaly_ids = tokenizer(anomaly, add_special_tokens=False)["input_ids"]

prompts = [(s, build_prompt_ids(dataset, "p1", s, templates, tokenizer, demo_pairs)) for s in todo]
prompts.sort(key=lambda item: len(item[1]))
longest = max(len(ids) for _, ids in prompts) + max(len(normal_ids), len(anomaly_ids)) if prompts else 0
print(f"{dataset} {model_key} few-shot s{seed}: przyklady {demos['Label'].tolist()} ({demos['Tokens'].tolist()} tokenow), do policzenia {len(todo)}, najdluzszy prompt {longest} tokenow")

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
