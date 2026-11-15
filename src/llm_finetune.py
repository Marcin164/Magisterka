"""
Fine-tuning modeli OPT (LoRA albo pełny) do klasyfikacji anomalii w sekwencjach HDFS —
Eksperyment 2 ("Training Strategy Evaluation").

SPÓJNOŚĆ Z ZERO-SHOT / FEW-SHOT (kluczowe dla porównania strategii): model dostaje
DOKŁADNIE ten sam prompt co w zero-shot (src/llm_zeroshot_opt*.py) i jest oceniany
DOKŁADNIE tym samym mechanizmem — porównaniem log P(" anomalous") vs log P(" normal").
Zmienia się tylko jedno: wagi modelu (adaptery LoRA albo wszystkie parametry) są
douczane tak, żeby po prompcie przewidywał właściwe słowo-etykietę.

FUNKCJA STRATY: dla każdego przykładu suma log-prawdopodobieństw tokenów słowa-etykiety
(" normal" = 1 token, " anomalous" = 2 tokeny), uśredniona po przykładach w batchu —
czyli ta sama wielkość, której używa scoring. Standardowa strata HF (średnia po
tokenach w batchu) dawałaby przykładom z " anomalous" ukrytą wagę ×2.

DANE TRENINGOWE: hdfs_train.csv zawiera 402 542 wiersze, ale tylko 17 460 różnych
sekwencji zdarzeń (10 najczęstszych to ~48% wierszy). Trenujemy na UNIKALNYCH
sekwencjach — każdy wzorzec raz — co skraca trening ~23× i nie pozwala modelowi
zdominować się kilkoma najczęstszymi wzorcami. Dla 10 sekwencji ze sprzecznymi
etykietami (46 wierszy) bierzemy etykietę większościową. Zmiana proporcji klas
(~21% anomalii wśród unikalnych sekwencji vs 3.26% wierszy) nie psuje porównania,
bo próg decyzji i tak dobierany jest na walidacji. Opcja --n-train losuje
stratyfikowaną podpróbkę unikalnych sekwencji (np. pilotaż na CPU).

EWALUACJA (identyczna jak dla pozostałych konfiguracji LLM):
    - próg = maksimum F1 na wspólnej próbce walidacyjnej N=1200 (ta sama co w
      src/llm_val_threshold.py), reguła score >= próg jak w baseline PCA,
    - test: kanoniczna próbka 1200 (BlockId z llm_zeroshot_opt125m_predictions.csv),
    - test: 89 wierszy z nowymi wzorcami (data/processed/hdfs_test_novel_patterns.csv).

KOSZT (do analizy kosztów): czas treningu, liczba trenowanych parametrów, szczytowe
zużycie pamięci (RAM procesu na CPU / pamięć GPU), czas ewaluacji na przykład.

Urządzenie: CUDA jeśli dostępne (np. Google Colab), w przeciwnym razie CPU. MPS jest
świadomie pomijane (niestabilne z torch 2.2.2 na Intel Macu).

Przykłady:
    .venv/bin/python -u src/llm_finetune.py --model opt-125m --mode lora --n-train 3000 --epochs 1
    .venv/bin/python -u src/llm_finetune.py --model opt-125m --mode lora --max-steps 3 --smoke
    python -u src/llm_finetune.py --model opt-350m --mode full --epochs 2 --lr 2e-5   # Colab
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_statistical as bs  # noqa: E402
import llm_zeroshot_opt125m as zs125  # noqa: E402
import llm_zeroshot_opt350m as zs350  # noqa: E402
from llm_configs import _zero_shot_builder  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "data" / "results"
MODELS_DIR = BASE_DIR / "data" / "models"
TRAIN_PATH = PROCESSED_DIR / "hdfs_train.csv"
VAL_PATH = PROCESSED_DIR / "hdfs_val.csv"
TEST_PATH = PROCESSED_DIR / "hdfs_test.csv"
NOVEL_SET_PATH = PROCESSED_DIR / "hdfs_test_novel_patterns.csv"
CANONICAL_SAMPLE_PATH = RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv"
METRICS_OUTPUT_PATH = RESULTS_DIR / "llm_finetune_metrics.csv"

def _load_opt_13b():
    """OPT-1.3B nie ma osobnego skryptu zero-shot — ładowany standardowo przez from_pretrained
    (wymaga torch>=2.6, np. na Colabie; na torch 2.2.2 transformers blokuje pliki .bin)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-1.3b")
    model = AutoModelForCausalLM.from_pretrained("facebook/opt-1.3b", torch_dtype=torch.float32)
    return model, tokenizer


# klucz -> (moduł z szablonem promptu, funkcja ładująca model). OPT-1.3B używa szablonu z
# opt-125m — tekst promptu i tokenizer są identyczne w całej rodzinie OPT.
MODELS = {
    "opt-125m": (zs125, zs125.load_model_and_tokenizer),
    "opt-350m": (zs350, zs350.load_model_and_tokenizer),
    "opt-1.3b": (zs125, _load_opt_13b),
}
ZERO_SHOT_PREDICTIONS = {
    "opt-125m": RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv",
    "opt-350m": RESULTS_DIR / "llm_zeroshot_opt350m_predictions.csv",
}
N_VAL = 1200
SEED = 42
LORA_TARGET_MODULES = ["q_proj", "v_proj"]


def pick_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def peak_memory_mb(device: torch.device) -> float:
    """GPU: szczyt pamięci zaalokowanej przez PyTorch od resetu statystyk (przed treningiem).
    CPU: szczytowy RSS procesu od startu (ru_maxrss — obejmuje też wczytywanie modelu;
    jednostka zależy od systemu: bajty na macOS, KB na Linuksie)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


# ----------------------------------------------------------------------------- dane

def load_unique_train(n_train: int | None, train_path: Path = TRAIN_PATH) -> pd.DataFrame:
    train = pd.read_csv(train_path, dtype={"EventSequence": str})
    grouped = train.groupby("EventSequence")["Label"].agg(["mean", "size"]).reset_index()
    grouped["Label"] = (grouped["mean"] > 0.5).astype(int)  # etykieta większościowa
    unique = grouped[["EventSequence", "Label"]]
    print(f"Unikalne sekwencje treningowe: {len(unique)} ({unique['Label'].mean() * 100:.1f}% anomalii)")
    if n_train is not None and n_train < len(unique):
        rate = unique["Label"].mean()
        n_anom = int(round(n_train * rate))
        unique = pd.concat([
            unique[unique["Label"] == 1].sample(n=n_anom, random_state=SEED),
            unique[unique["Label"] == 0].sample(n=n_train - n_anom, random_state=SEED),
        ])
        print(f"Stratyfikowana podpróbka: {len(unique)} sekwencji ({n_anom} anomalii)")
    return unique.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def load_eval_sets() -> dict[str, pd.DataFrame]:
    val = pd.read_csv(VAL_PATH, dtype={"BlockId": str, "EventSequence": str})
    val["Label"] = val["Label"].astype(int)
    val_sample = zs125.stratified_sample(val, N_VAL, zs125.RANDOM_STATE)

    test = pd.read_csv(TEST_PATH, dtype={"BlockId": str, "EventSequence": str})
    test["Label"] = test["Label"].astype(int)
    ids = pd.read_csv(CANONICAL_SAMPLE_PATH, dtype={"BlockId": str})["BlockId"]
    test_sample = test.set_index("BlockId").loc[ids].reset_index()

    if not NOVEL_SET_PATH.exists():
        import eval_novel_patterns
        eval_novel_patterns.build_novel_set()
    novel = pd.read_csv(NOVEL_SET_PATH, dtype={"BlockId": str, "EventSequence": str})
    novel["Label"] = novel["Label"].astype(int)
    return {"val": val_sample, "test1200": test_sample, "novel89": novel}


# ----------------------------------------------------------------------------- model

def load_model(model_key: str, mode: str, lora_r: int, lora_alpha: int, device: torch.device):
    module, loader = MODELS[model_key]
    model, tokenizer = loader()
    model = model.float()
    if mode == "lora":
        from peft import LoraConfig, get_peft_model
        config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                            target_modules=LORA_TARGET_MODULES, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
    model.to(device)
    trainable = 0 if mode == "zeroshot" else sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parametry trenowane: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")
    return module, model, tokenizer, trainable, total


def candidate_ids(tokenizer) -> dict[int, list[int]]:
    return {
        0: tokenizer(zs125.NORMAL_CANDIDATE, add_special_tokens=False)["input_ids"],
        1: tokenizer(zs125.ANOMALY_CANDIDATE, add_special_tokens=False)["input_ids"],
    }


def make_batch(prompts: list[str], labels: list[int], tokenizer, cands, device):
    """Prawostronny padding; target = tokeny słowa-etykiety, reszta maskowana (-100)."""
    seqs, targets = [], []
    for prompt, label in zip(prompts, labels):
        p_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        c_ids = cands[label]
        seqs.append(p_ids + c_ids)
        targets.append([-100] * len(p_ids) + c_ids)
    max_len = max(len(s) for s in seqs)
    pad = tokenizer.pad_token_id
    input_ids = torch.tensor([s + [pad] * (max_len - len(s)) for s in seqs], device=device)
    attention = torch.tensor([[1] * len(s) + [0] * (max_len - len(s)) for s in seqs], device=device)
    target_ids = torch.tensor([t + [-100] * (max_len - len(t)) for t in targets], device=device)
    return input_ids, attention, target_ids


def per_example_label_nll(model, input_ids, attention, target_ids) -> torch.Tensor:
    """Suma NLL tokenów słowa-etykiety dla każdego przykładu (stany ukryte przesunięte o 1).

    Projekcja na słownik (lm_head, 50 272 wyjścia) i softmax liczone są WYŁĄCZNIE na
    pozycjach przewidujących słowo-etykietę (1–2 na przykład), a nie na wszystkich
    pozycjach promptu — matematycznie to samo, co model(...).logits, ale bez tensora
    [batch × długość × słownik], który przy batchu 16 zajmuje kilka GB (OOM na GPU 16 GB).
    Dla modelu z LoRA get_base_model() zwraca model z adapterami wstrzykniętymi w warstwy.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.get_decoder()(input_ids=input_ids, attention_mask=attention).last_hidden_state
    labels = target_ids[:, 1:]
    mask = labels != -100
    logits = base.lm_head(hidden[:, :-1, :][mask])
    token_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1)
    example_idx = mask.nonzero(as_tuple=True)[0]
    nll = torch.zeros(input_ids.size(0), device=input_ids.device, dtype=token_lp.dtype)
    return nll.index_add(0, example_idx, -token_lp)


@torch.no_grad()
def score(model, tokenizer, build_prompt, df: pd.DataFrame, device, batch_size: int, label: str) -> pd.DataFrame:
    """log P(kandydat | prompt) dla obu etykiet — ta sama wielkość co w zero-shot."""
    model.eval()
    cands = candidate_ids(tokenizer)
    rows, t0 = [], time.time()
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start:start + batch_size]
        prompts = [build_prompt(seq.split()) for seq in chunk["EventSequence"]]
        lp = {}
        for lab in (0, 1):
            ids, att, tgt = make_batch(prompts, [lab] * len(prompts), tokenizer, cands, device)
            lp[lab] = (-per_example_label_nll(model, ids, att, tgt)).cpu().numpy()
        for i, row in enumerate(chunk.itertuples(index=False)):
            rows.append({"BlockId": row.BlockId, "TrueLabel": int(row.Label), "AnomalyScore": lp[1][i] - lp[0][i],
                         "LogProbNormal": lp[0][i], "LogProbAnomaly": lp[1][i]})
        done = min(start + batch_size, len(df))
        if done % (batch_size * 25) < batch_size or done == len(df):
            rate = (time.time() - t0) / done
            print(f"  [ewaluacja {label}] {done}/{len(df)} | {rate:.3f} s/przykład", flush=True)
    return pd.DataFrame(rows)


def check_scoring_matches_zero_shot(model, tokenizer, build_prompt, model_key, device) -> None:
    """Przed treningiem: scoring w tym skrypcie (batchowany, z paddingiem) musi odtwarzać
    zapisane wyniki zero-shot dla modelu bazowego — dowód, że ewaluacja po treningu jest
    porównywalna z zero-shot."""
    if model_key not in ZERO_SHOT_PREDICTIONS:
        print(f"Brak zapisanego zero-shot dla {model_key} — kontrola pominięta (szablon i scoring te same co dla 125M/350M).")
        return
    saved = pd.read_csv(ZERO_SHOT_PREDICTIONS[model_key], dtype={"BlockId": str}).head(8)
    test = pd.read_csv(TEST_PATH, dtype={"BlockId": str, "EventSequence": str}).set_index("BlockId")
    df = test.loc[saved["BlockId"]].reset_index()
    df["Label"] = df["Label"].astype(int)
    got = score(model, tokenizer, build_prompt, df, device, batch_size=4, label="kontrola zero-shot")
    diff = np.abs(got["AnomalyScore"].to_numpy() - saved["AnomalyScore"].to_numpy()).max()
    tol = 1e-3 if device.type == "cpu" else 5e-2
    if diff > tol:
        raise SystemExit(f"Scoring nie odtwarza zero-shot (max różnica {diff:.2e} > {tol}) — przerywam przed treningiem.")
    print(f"Kontrola: scoring modelu bazowego odtwarza zapisany zero-shot (max różnica {diff:.1e}).")


# ----------------------------------------------------------------------------- trening

def train(model, tokenizer, build_prompt, train_df, args, device) -> tuple[float, pd.DataFrame]:
    cands = candidate_ids(tokenizer)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0 if args.mode == "lora" else 0.01)
    steps_per_epoch = math.ceil(len(train_df) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs if args.max_steps is None else args.max_steps
    warmup = max(1, int(0.05 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))
    prompts = [build_prompt(seq.split()) for seq in train_df["EventSequence"]]
    labels = train_df["Label"].tolist()
    print(f"Trening: {len(train_df)} przykładów, {args.epochs} epok, batch {args.batch_size}×{args.grad_accum}, "
          f"{total_steps} kroków optymalizatora, lr={args.lr}")

    use_amp = args.amp and device.type == "cuda"
    scaler = None
    if use_amp:
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
    log, step, t0 = [], 0, time.time()
    rng = np.random.default_rng(SEED)
    window_loss, window_micro = 0.0, 0

    def optimizer_step(epoch: int) -> None:
        nonlocal step, window_loss, window_micro
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        log.append({"step": step, "epoch": epoch + 1, "loss": window_loss / window_micro,
                    "lr": scheduler.get_last_lr()[0], "elapsed_s": time.time() - t0})
        window_loss, window_micro = 0.0, 0
        if step % args.log_every == 0 or step == total_steps:
            recent = np.mean([r["loss"] for r in log[-args.log_every:]])
            rate = (time.time() - t0) / step
            print(f"  krok {step}/{total_steps} | loss {recent:.4f} | {rate:.2f} s/krok | "
                  f"pozostało ~{rate * (total_steps - step) / 60:.1f} min | pamięć {peak_memory_mb(device):.0f} MB",
                  flush=True)

    model.train()
    for epoch in range(args.epochs):
        order = rng.permutation(len(prompts))
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            ids, att, tgt = make_batch([prompts[i] for i in idx], [labels[i] for i in idx], tokenizer, cands, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = per_example_label_nll(model, ids, att, tgt).mean()
            if scaler is not None:
                scaler.scale(loss / args.grad_accum).backward()
            else:
                (loss / args.grad_accum).backward()
            window_loss += loss.item()
            window_micro += 1
            if window_micro == args.grad_accum:
                optimizer_step(epoch)
                if step >= total_steps:
                    return time.time() - t0, pd.DataFrame(log)
        if window_micro:  # niepełne okno akumulacji na końcu epoki — nie przenosimy gradientu dalej
            optimizer_step(epoch)
            if step >= total_steps:
                return time.time() - t0, pd.DataFrame(log)
    return time.time() - t0, pd.DataFrame(log)


# ----------------------------------------------------------------------------- metryki

def metrics(y: np.ndarray, s: np.ndarray, threshold: float, strict: bool) -> dict:
    y_pred = (s > threshold if strict else s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"Precision": p, "Recall": r, "F1": f1, "PR_AUC": average_precision_score(y, s),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hdfs", "bgl"], default="hdfs")
    ap.add_argument("--model", choices=list(MODELS), default="opt-125m")
    ap.add_argument("--mode", choices=["lora", "full", "zeroshot"], default="lora",
                    help="zeroshot = sama ewaluacja modelu bazowego, bez treningu")
    ap.add_argument("--n-train", type=int, default=None, help="podpróbka unikalnych sekwencji (domyślnie wszystkie)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="domyślnie 2e-4 (LoRA) / 2e-5 (full)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--smoke", action="store_true", help="szybki test: małe zbiory, nic nie zapisuje do wyników")
    ap.add_argument("--amp", action="store_true",
                    help="mieszana precyzja fp16 w treningu (tylko CUDA); ewaluacja zawsze w fp32")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 2e-4 if args.mode == "lora" else 2e-5

    torch.manual_seed(SEED)
    device = pick_device()
    if args.mode == "zeroshot":
        run_name = f"{args.model}_zeroshot"
    else:
        run_name = f"{args.model}_{args.mode}_n{args.n_train or 'all'}_e{args.epochs}" + ("_amp" if args.amp else "")
    run_name += "_smoke" if args.smoke else ""
    if args.dataset == "bgl":
        run_name = "bgl_" + run_name
    print(f"Run: {run_name} | urządzenie: {device} | torch {torch.__version__}")

    module, model, tokenizer, trainable, total = load_model(args.model, args.mode, args.lora_r, args.lora_alpha, device)
    if args.dataset == "bgl":
        import bgl_data
        build_prompt = _zero_shot_builder(bgl_data, tokenizer, bgl_data.load_event_templates())
        train_path = PROCESSED_DIR / "bgl_train.csv"
        eval_sets = bgl_data.load_eval_sets()
        eval_sets["val"] = eval_sets.pop("val1200")
    else:
        build_prompt = _zero_shot_builder(module, tokenizer, zs125.load_event_templates())
        check_scoring_matches_zero_shot(model, tokenizer, build_prompt, args.model, device)
        train_path = TRAIN_PATH
        eval_sets = load_eval_sets()

    if args.mode == "zeroshot":
        train_df = pd.DataFrame(columns=["EventSequence", "Label"])
    else:
        train_df = load_unique_train(args.n_train if not args.smoke else 32, train_path)
    if args.smoke:
        eval_sets = {k: pd.concat([v[v["Label"] == 1].head(4), v[v["Label"] == 0].head(12)])
                     for k, v in eval_sets.items()}
        args.max_steps = args.max_steps or 2

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if args.mode == "zeroshot":
        train_time, log = 0.0, pd.DataFrame()
    else:
        train_time, log = train(model, tokenizer, build_prompt, train_df, args, device)
    peak_train_mb = peak_memory_mb(device)
    print(f"Czas treningu: {train_time / 60:.1f} min | szczytowa pamięć: {peak_train_mb:.0f} MB")

    preds, eval_time = {}, {}
    for name, df in eval_sets.items():
        t0 = time.time()
        preds[name] = score(model, tokenizer, build_prompt, df, device, args.eval_batch_size, name)
        eval_time[name] = (time.time() - t0) / len(df)

    y_val, s_val = preds["val"]["TrueLabel"].to_numpy(), preds["val"]["AnomalyScore"].to_numpy()
    threshold, *_ = bs.pick_threshold_maximizing_f1(y_val, s_val)
    test_names = [k for k in eval_sets if k != "val"]
    row = {"Run": run_name, "Dataset": args.dataset, "Model": args.model, "Mode": args.mode, "Device": device.type,
           "AMP": bool(args.amp and device.type == "cuda"),
           "N_train": len(train_df), "Epochs": 0 if args.mode == "zeroshot" else args.epochs, "Steps": int(log["step"].max()) if len(log) else 0,
           "LR": args.lr, "LoRA_r": args.lora_r if args.mode == "lora" else None,
           "TrainableParams": trainable, "TotalParams": total, "TrainTime_s": train_time,
           "PeakMemory_MB": peak_train_mb, "EvalTime_s_per_example": eval_time["test1200"],
           "ValThreshold": threshold, "Val_PR_AUC": average_precision_score(y_val, s_val)}
    for name in test_names:
        y, s = preds[name]["TrueLabel"].to_numpy(), preds[name]["AnomalyScore"].to_numpy()
        for rule, thr, strict in (("val", threshold, False), ("raw", 0.0, True)):
            for k, v in metrics(y, s, thr, strict).items():
                row[f"{name}_{rule}_{k}"] = v
    for name in test_names:
        print(f"{name:9} | próg z val: P={row[f'{name}_val_Precision']:.3f} R={row[f'{name}_val_Recall']:.3f} "
              f"F1={row[f'{name}_val_F1']:.3f} | PR-AUC={row[f'{name}_val_PR_AUC']:.3f} | "
              f"raw (score>0): F1={row[f'{name}_raw_F1']:.3f}")

    if args.smoke:
        print("Tryb --smoke: nic nie zapisuję.")
        return
    out_dir = MODELS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "lora":
        model.save_pretrained(out_dir)
    elif args.mode == "full":
        torch.save(model.state_dict(), out_dir / "model_state_dict.pt")
    log.to_csv(out_dir / "train_log.csv", index=False)
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2))
    for name, df in preds.items():
        df.to_csv(RESULTS_DIR / f"llm_ft_{run_name}_{name}_predictions.csv", index=False)
    # Osobny plik na przebieg — zbiorczy plik bywa nadpisywany przy kopiowaniu wyników między
    # sesjami Colaba, a czas treningu i pamięć są zapisane wyłącznie w wierszu metryk.
    pd.DataFrame([row]).to_csv(RESULTS_DIR / f"llm_ft_{run_name}_metrics.csv", index=False)
    existing = pd.read_csv(METRICS_OUTPUT_PATH) if METRICS_OUTPUT_PATH.exists() else pd.DataFrame()
    if len(existing):
        existing = existing[existing["Run"] != run_name]
    pd.concat([existing, pd.DataFrame([row])], ignore_index=True).to_csv(METRICS_OUTPUT_PATH, index=False)
    print(f"Zapisano: {METRICS_OUTPUT_PATH}, model w {out_dir}")


if __name__ == "__main__":
    main()
