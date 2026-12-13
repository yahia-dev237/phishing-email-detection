"""
Extra experiment: can FNet be made faster on the GPU without retraining?

FNet's Fourier step normally runs as an FFT. On this GPU the FFT cannot run in
16-bit for size 768, so it falls back to 32-bit (common.prepare_model). The same
transform can be written as matrix multiplications that run in 16-bit
(common.use_dft_matmul). This script:

  1. checks the matrix version on the full labelled test set (same weights),
  2. times three versions under identical conditions:
       BERT  |  FNet with FFT (as trained)  |  FNet with matrix multiplication
     - real test emails, tokenised in advance (tokenising is not timed),
     - fixed-length inputs at 256 and 512 tokens: training steps and inference,
     - same GPU, batch sizes, fp16 mixed precision, optimizer, warm-up steps,
       GPU synchronisation before every clock reading, median of many steps,
       one model in memory at a time.

    python src/fnet_fourier_experiment.py

Results: results/comparison/fourier_experiment.json, fourier_speed.csv, fourier_speed.png
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import (PhishingDetector, compute_metrics, encode, get_device,  # noqa: E402
                    load_split, model_inputs, set_seed, use_dft_matmul)

VARIANTS = {
    "bert": "BERT (self-attention)",
    "fnet_fft": "FNet, FFT in 32-bit (as trained)",
    "fnet_matmul": "FNet, matrix DFT in 16-bit",
}
OUT_DIR = C.RESULTS_DIR / "comparison"


# -----------------------------------------------------------------------------
# sync()
# Waits until the GPU has finished all queued work, so the clock measures the
# real computation time and not just the time to queue it.
# -----------------------------------------------------------------------------
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# -----------------------------------------------------------------------------
# load_variant()
# Loads the trained model for one variant. For "fnet_matmul" the 32-bit FFT
# hooks are removed and the FFT is replaced by the matrix version.
# -----------------------------------------------------------------------------
def load_variant(name, device):
    det = PhishingDetector("bert" if name == "bert" else "fnet", device)
    if name == "fnet_matmul":
        for m in det.model.modules():
            if type(m).__name__ == "FNetBasicFourierTransform":
                m._forward_pre_hooks.clear()
        use_dft_matmul(det.model)
    return det


# -----------------------------------------------------------------------------
# pretokenize()
# Tokenises the test emails once, in batches, so tokenising is not part of the
# measured time (BERT and FNet use different tokenizers).
# -----------------------------------------------------------------------------
def pretokenize(tokenizer, df, batch_size):
    batches = []
    for i in range(0, len(df), batch_size):
        part = df.iloc[i:i + batch_size]
        enc = encode(tokenizer, part["subject"].astype(str).tolist(), part["body"].astype(str).tolist())
        enc["labels"] = torch.tensor(part["label"].to_numpy())
        batches.append(enc)
    return batches


# -----------------------------------------------------------------------------
# run_test_set()
# Predicts the whole tokenised test set; returns labels, predictions,
# phishing probabilities and the model-only time in seconds.
# -----------------------------------------------------------------------------
@torch.no_grad()
def run_test_set(model, batches, device):
    model.eval()
    for b in batches[:3]:                      # warm-up (not timed)
        with torch.autocast(device.type, dtype=torch.float16):
            model(**model_inputs(model, b, device))
    sync(device)
    ys, preds, probs = [], [], []
    start = time.perf_counter()
    for b in batches:
        with torch.autocast(device.type, dtype=torch.float16):
            logits = model(**model_inputs(model, b, device)).logits
        p = torch.softmax(logits.float(), dim=-1)
        probs.append(p[:, 1]); preds.append(p.argmax(-1)); ys.append(b["labels"])
    sync(device)
    seconds = time.perf_counter() - start
    return (torch.cat(ys).numpy(), torch.cat(preds).cpu().numpy(),
            torch.cat(probs).cpu().numpy(), seconds)


# -----------------------------------------------------------------------------
# fixed_batch()
# A batch of fixed length with random token ids: speed does not depend on the
# words, and every model gets exactly the same shape (no padding shortcuts).
# -----------------------------------------------------------------------------
def fixed_batch(batch_size, length, device):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 20000, (batch_size, length), generator=g)
    return {"input_ids": ids.to(device),
            "token_type_ids": torch.zeros_like(ids).to(device),
            "attention_mask": torch.ones_like(ids).to(device)}


# -----------------------------------------------------------------------------
# time_steps()
# Runs fn() warmup + steps times and returns the median time of the measured
# steps, with the GPU synchronised before and after each one.
# -----------------------------------------------------------------------------
def time_steps(fn, device, warmup, steps):
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(steps):
        sync(device); t0 = time.perf_counter()
        fn()
        sync(device); times.append(time.perf_counter() - t0)
    return statistics.median(times)


# -----------------------------------------------------------------------------
# speed_at_length()
# Training-step and inference speed for one model at one input length, with
# the same settings as train.py (AdamW, fp16 + gradient scaling, clipping).
# -----------------------------------------------------------------------------
def speed_at_length(model, length, device):
    train_batch = fixed_batch(C.BATCH_SIZE, length, device)
    eval_batch = fixed_batch(C.EVAL_BATCH_SIZE, length, device)
    labels = torch.zeros(C.BATCH_SIZE, dtype=torch.long, device=device)
    inputs_train = model_inputs(model, train_batch, device)
    inputs_eval = model_inputs(model, eval_batch, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss()

    def train_step():
        with torch.autocast(device.type, dtype=torch.float16):
            logits = model(**inputs_train).logits
        loss = loss_fn(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def infer():
        with torch.autocast(device.type, dtype=torch.float16):
            model(**inputs_eval)

    torch.cuda.reset_peak_memory_stats()
    model.train()
    t_train = time_steps(train_step, device, warmup=5, steps=30)
    mem = torch.cuda.max_memory_allocated() / 2**20
    model.eval()
    t_inf = time_steps(infer, device, warmup=3, steps=20)
    del optimizer
    return {"train_ms_per_step": 1000 * t_train,
            "train_emails_per_sec": C.BATCH_SIZE / t_train,
            "infer_ms_per_email": 1000 * t_inf / C.EVAL_BATCH_SIZE,
            "infer_emails_per_sec": C.EVAL_BATCH_SIZE / t_inf,
            "peak_train_memory_mb": mem}


# -----------------------------------------------------------------------------
# plot()
# Bar chart of training and inference throughput per version and length.
# -----------------------------------------------------------------------------
def plot(speed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in [(axes[0], "train_emails_per_sec", "Training speed (emails/s)"),
                           (axes[1], "infer_emails_per_sec", "Prediction speed (emails/s)")]:
        piv = speed.pivot(index="max_length", columns="version", values=col)[list(VARIANTS.values())]
        piv.plot.bar(ax=ax, rot=0, color=["#4c72b0", "#bbbbbb", "#55a868"])
        ax.set_title(title); ax.set_xlabel("input length (tokens)"); ax.legend(fontsize=8)
    fig.suptitle("Same GPU, batch sizes and fp16 precision for every version")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# -----------------------------------------------------------------------------
# run_experiment()
# Runs the accuracy check and the speed tests; saves and returns the results.
# -----------------------------------------------------------------------------
def run_experiment(verbose=True):
    device = get_device()
    assert device.type == "cuda", "this experiment measures GPU speed"
    set_seed()
    test_df = load_split("test")
    old_pred = pd.read_csv(C.RESULTS_DIR / "fnet" / "test_predictions.csv")["pred"].to_numpy()
    accuracy, speed_rows, test_speed = {}, [], {}

    for name, label in VARIANTS.items():
        if verbose:
            print(f"== {label}")
        det = load_variant(name, device)
        batches = pretokenize(det.tokenizer, test_df, C.EVAL_BATCH_SIZE)
        y, pred, prob, sec = run_test_set(det.model, batches, device)
        m = compute_metrics(y, pred, prob)
        accuracy[name] = {k: m[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc",
                                             "confusion_matrix"]}
        test_speed[name] = {"test_emails": len(y), "model_seconds": sec,
                            "ms_per_email": 1000 * sec / len(y)}
        if name == "fnet_matmul":
            accuracy[name]["same_predictions_as_fft_version"] = float((pred == old_pred).mean())
            accuracy[name]["emails_with_different_prediction"] = int((pred != old_pred).sum())
            accuracy[name]["any_nan"] = bool(np.isnan(prob).any())
        for length in (256, 512):
            r = speed_at_length(det.model, length, device)
            speed_rows.append({"version": label, "max_length": length, **r})
            if verbose:
                print(f"   {length} tokens: train {r['train_emails_per_sec']:.1f} emails/s, "
                      f"inference {r['infer_emails_per_sec']:.1f} emails/s, "
                      f"memory {r['peak_train_memory_mb']:.0f} MB")
        if verbose:
            print(f"   test set: F1 {m['f1']:.4f}, {test_speed[name]['ms_per_email']:.2f} ms/email")
        del det, batches
        torch.cuda.empty_cache()

    speed = pd.DataFrame(speed_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    speed.to_csv(OUT_DIR / "fourier_speed.csv", index=False)
    plot(speed, OUT_DIR / "fourier_speed.png")
    result = {"gpu": torch.cuda.get_device_name(0), "batch_size_train": C.BATCH_SIZE,
              "batch_size_eval": C.EVAL_BATCH_SIZE, "precision": "fp16 autocast for all versions",
              "versions": VARIANTS, "test_set_accuracy": accuracy, "test_set_speed": test_speed}
    (OUT_DIR / "fourier_experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result, speed


if __name__ == "__main__":
    res, sp = run_experiment()
    print(json.dumps(res["test_set_speed"], indent=2))
    print(sp.round(2).to_string(index=False))
