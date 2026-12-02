import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import IA3Config, LoraConfig, TaskType, get_peft_model
from sklearn.metrics import average_precision_score
from transformers import AutoTokenizer

from llm import BATCH_SIZE, DEVICE, GPU_NAME, MODELS, USE_AMP, load_classifier, pad_batch, score_classifier_batch
from prompts import events_text, load_templates

dataset, model_key, method, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
fraction = float(sys.argv[5]) if len(sys.argv) > 5 else None

EPOCHS = 2
LR = {"lora": 1e-4, "ia3": 3e-3, "full": 2e-5}[method]
TRAIN_BATCH = 8
ACCUMULATE = 2
LIMIT = 512
TARGETS = ["query", "value"] if model_key == "bert-base" else ["q_proj", "v_proj"]

torch.manual_seed(seed)
rng = np.random.default_rng(seed)

if fraction:
    exp = "exp3"
    out_path = f"data/results/exp3/scores/{dataset}_{model_key}_{method}_f{fraction}_s{seed}.csv"
else:
    exp = "exp1" if method == "lora" else "exp2"
    out_path = f"data/results/{exp}/scores/{dataset}_{model_key}_{method}_s{seed}.csv"
Path(out_path).parent.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(f"data/processed/{dataset}_train.csv", usecols=["EventSequence", "Label"], dtype={"EventSequence": str})
val = pd.read_csv(f"data/processed/{dataset}_val.csv", usecols=["EventSequence", "Label"], dtype={"EventSequence": str})
test = pd.read_csv(f"data/processed/{dataset}_test.csv", usecols=["EventSequence"], dtype=str)
unique_train = (train.groupby("EventSequence")["Label"].mean() > 0.5).astype(int).reset_index()
eval_sequences = pd.concat([val["EventSequence"], test["EventSequence"]]).drop_duplicates().tolist()
if fraction:
    unique_train = unique_train.sample(round(fraction * len(unique_train)), random_state=seed)
print(f"{dataset} {model_key} {method} seed {seed}: trening {len(unique_train)}, ewaluacja {len(eval_sequences)}, anomalii w treningu {unique_train['Label'].mean():.3f}")

tokenizer = AutoTokenizer.from_pretrained(MODELS[model_key])
templates = load_templates(dataset)


def encode(sequence):
    return tokenizer(events_text(sequence, templates), truncation=True, max_length=LIMIT)["input_ids"]


def score_all(model, sequences):
    encoded = sorted(((s, encode(s)) for s in sequences), key=lambda item: len(item[1]))
    model.eval()
    scores = {}
    for b in range(0, len(encoded), BATCH_SIZE):
        batch = encoded[b:b + BATCH_SIZE]
        values = score_classifier_batch(model, [ids for _, ids in batch], tokenizer.pad_token_id)
        scores.update({s: v for (s, _), v in zip(batch, values)})
    model.train()
    return scores


model = load_classifier(model_key, tokenizer.pad_token_id)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
if method == "lora":
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, target_modules=TARGETS))
if method == "ia3":
    model = get_peft_model(model, IA3Config(task_type=TaskType.SEQ_CLS))
model.train()

trainable = [p for p in model.parameters() if p.requires_grad]
trainable_params = sum(p.numel() for p in trainable)
print(f"trenowane parametry: {trainable_params:,} z {sum(p.numel() for p in model.parameters()):,}")
if method == "full" and DEVICE == "cuda":
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable, lr=LR)
else:
    optimizer = torch.optim.AdamW(trainable, lr=LR)
scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
inputs = [encode(s) for s in unique_train["EventSequence"]]
labels = unique_train["Label"].values

start = time.time()
log = []
for epoch in range(EPOCHS):
    order = rng.permutation(len(inputs))
    losses = []
    for step, b in enumerate(range(0, len(order), TRAIN_BATCH), 1):
        chunk = order[b:b + TRAIN_BATCH]
        input_ids, attention = pad_batch([inputs[i] for i in chunk], tokenizer.pad_token_id)
        target = torch.tensor(labels[chunk]).to(DEVICE)
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_AMP, cache_enabled=False):
            loss = model(input_ids=input_ids, attention_mask=attention, labels=target).loss
        scaler.scale(loss / ACCUMULATE).backward()
        losses.append(loss.item())
        if step % ACCUMULATE == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        if step % 50 == 0:
            print(f"epoka {epoch + 1}, krok {step}, strata {np.mean(losses[-50:]):.4f}, {time.time() - start:.0f} s", flush=True)
    optimizer.zero_grad()
    val_rows = val[val["EventSequence"].isin(eval_sequences)]
    val_scores = score_all(model, val_rows["EventSequence"].unique())
    val_pr_auc = average_precision_score(val_rows["Label"], val_rows["EventSequence"].map(val_scores))
    log.append({"Epoch": epoch + 1, "TrainLoss": np.mean(losses), "ValPR_AUC": val_pr_auc})
    print(log[-1], flush=True)
train_seconds = time.time() - start

scores = score_all(model, eval_sequences)
pd.DataFrame({"EventSequence": list(scores), "Score": list(scores.values())}).to_csv(out_path, index=False)

if DEVICE == "cuda":
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
else:
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
log_path = f"data/results/{exp}/train_log.csv"
rows = pd.DataFrame(log).assign(Dataset=dataset, Model=model_key, Method=method, Seed=seed, Device=GPU_NAME, TrainSeconds=train_seconds, PeakGB=peak_gb, TrainRows=len(unique_train), TrainableParams=trainable_params)
rows.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
print(f"gotowe: {out_path}, trening {train_seconds:.0f} s, pamiec {peak_gb:.1f} GB")
