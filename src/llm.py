import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification

MODELS = {
    "opt-125m": "facebook/opt-125m",
    "opt-350m": "facebook/opt-350m",
    "opt-1.3b": "facebook/opt-1.3b",
    "opt-2.7b": "facebook/opt-2.7b",
    "bert-base": "bert-base-uncased",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16 if DEVICE == "cuda" else 8
USE_AMP = DEVICE == "cuda"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"


def load_model(model_class, model_key, dtype, **config_args):
    name = MODELS[model_key]
    if DEVICE == "cuda" or model_key == "bert-base":
        model = model_class.from_pretrained(name, dtype=dtype, device_map={"": DEVICE}, **config_args)
    else:
        model = model_class.from_config(AutoConfig.from_pretrained(name, **config_args), dtype=dtype)
        path = hf_hub_download(name, "pytorch_model.bin")
        state_dict = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        info = model.load_state_dict(state_dict, strict=False)
        print(f"{model_key}: brakujace {info.missing_keys}, nadmiarowe {info.unexpected_keys}")
    model.config.use_cache = False
    return model


def load_causal_model(model_key):
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    return load_model(AutoModelForCausalLM, model_key, dtype).eval()


def load_classifier(model_key, pad_id):
    return load_model(AutoModelForSequenceClassification, model_key, torch.float32, num_labels=2, pad_token_id=pad_id)


def pad_batch(batch_ids, pad_id):
    input_ids = torch.full((len(batch_ids), max(len(ids) for ids in batch_ids)), pad_id)
    attention = torch.zeros_like(input_ids)
    for i, ids in enumerate(batch_ids):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        attention[i, :len(ids)] = 1
    return input_ids.to(DEVICE), attention.to(DEVICE)


@torch.no_grad()
def score_batch(model, batch_ids, normal_ids, anomaly_ids, pad_id):
    longer = max(normal_ids, anomaly_ids, key=len)
    input_ids, attention = pad_batch([ids + longer for ids in batch_ids], pad_id)
    hidden = model.model.decoder(input_ids=input_ids, attention_mask=attention).last_hidden_state
    results = []
    for i, ids in enumerate(batch_ids):
        start = len(ids) - 1
        log_probs = torch.log_softmax(model.lm_head(hidden[i, start:start + len(longer)]).float(), dim=-1)
        log_normal = sum(log_probs[j, token].item() for j, token in enumerate(normal_ids))
        log_anomaly = sum(log_probs[j, token].item() for j, token in enumerate(anomaly_ids))
        results.append((log_normal, log_anomaly))
    return results


@torch.no_grad()
def score_classifier_batch(model, batch_ids, pad_id):
    input_ids, attention = pad_batch(batch_ids, pad_id)
    with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_AMP, cache_enabled=False):
        logits = model(input_ids=input_ids, attention_mask=attention).logits.float()
    return (logits[:, 1] - logits[:, 0]).tolist()
