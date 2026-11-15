import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from transformers import AutoTokenizer

from evaluate import best_f1, best_threshold, prf
from llm import DEVICE, MODELS, load_causal_model, score_batch
from prompts import PROMPTS, build_prompt_ids, load_templates

model_key = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(MODELS[model_key])
pad_id = tokenizer.pad_token_id
model = load_causal_model(model_key)
print("parametry:", model.num_parameters())


def ids_of(text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


print("\npytania z oczywista odpowiedzia")
questions = [
    ("Question: What is the capital of France?\nAnswer:", " Paris", " Berlin"),
    ("The sky on a clear day is", " blue", " green"),
    ("Two plus two equals", " four", " seven"),
]
for text, good, bad in questions:
    (log_good, log_bad), = score_batch(model, [tokenizer(text)["input_ids"]], ids_of(good), ids_of(bad), pad_id)
    print(f"{good!r} {log_good:.3f} vs {bad!r} {log_bad:.3f}: {'OK' if log_good > log_bad else 'BLAD'}")

print("\nreczne przeliczenie osobnym kodem")
inputs = []
for dataset in ["hdfs", "bgl"]:
    templates = load_templates(dataset)
    test = pd.read_csv(f"data/processed/{dataset}_test.csv", usecols=["EventSequence"], dtype=str)
    sample = test["EventSequence"].drop_duplicates().sample(6, random_state=1)
    inputs += [(dataset, build_prompt_ids(dataset, "p1", s, templates, tokenizer)) for s in sample]

normal_ids = ids_of(PROMPTS["p1"][1])
anomaly_ids = ids_of(PROMPTS["p1"][2])


@torch.no_grad()
def by_hand(prompt_ids, candidate_ids):
    full = torch.tensor([prompt_ids + candidate_ids]).to(DEVICE)
    log_probs = torch.log_softmax(model(input_ids=full).logits[0].float(), dim=-1)
    return sum(log_probs[len(prompt_ids) - 1 + j, token].item() for j, token in enumerate(candidate_ids))


prompts = [ids for _, ids in inputs]
single = [score_batch(model, [ids], normal_ids, anomaly_ids, pad_id)[0] for ids in prompts]
hand = [(by_hand(ids, normal_ids), by_hand(ids, anomaly_ids)) for ids in prompts]
batched = score_batch(model, prompts, normal_ids, anomaly_ids, pad_id)
again = score_batch(model, prompts, normal_ids, anomaly_ids, pad_id)
doubled = score_batch(model, [prompts[0], prompts[0]], normal_ids, anomaly_ids, pad_id)
print(f"reczne vs score_batch: max roznica {np.abs(np.array(hand) - np.array(single)).max():.6f}")
print(f"pojedynczo vs batch z dopelnieniem: max roznica {np.abs(np.array(single) - np.array(batched)).max():.6f}")
print(f"powtorzenie: max roznica {np.abs(np.array(batched) - np.array(again)).max():.6f}")
print(f"ta sama sekwencja dwa razy w batchu: roznica {abs(doubled[0][1] - doubled[1][1]):.6f}")

print("\nmetryki")
y = np.array([1, 0, 1, 0, 0])
s = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
print("AP (oczekiwane 0.8333):", round(average_precision_score(y, s), 4))
print("prog (oczekiwane 0.7):", best_threshold(y, s), "best F1 (oczekiwane 0.8):", round(best_f1(y, s), 4))
print("P, R, F1 przy 0.5 (oczekiwane 0.667, 1.0, 0.8):", [round(v, 3) for v in prf(y, s >= 0.5)])
labels = pd.read_csv("data/processed/hdfs_test.csv", usecols=["Label"])["Label"].values
rng = np.random.default_rng(0)
print(f"losowe wyniki: AP {average_precision_score(labels, rng.random(len(labels))):.4f}, odsetek anomalii {labels.mean():.4f}")
print(f"idealne wyniki: AP {average_precision_score(labels, labels.astype(float)):.4f}")
