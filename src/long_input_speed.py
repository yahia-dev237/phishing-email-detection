"""
How do BERT, FNet and DeBERTa compare on LONG emails (up to 4,096 tokens)?

The trained models only accept 512 tokens (their position table ends there), so this
script builds the same architectures (from models/*/best/config.json) with a
4,096-token position table and random weights. Speed does not depend on the weight
values, only on the model's shape, so the timings are valid. No accuracy is measured.

Same conditions for every version and length: same GPU, fp16 mixed precision, the same
small batch, AdamW + gradient scaling + clipping as in train.py, warm-up steps, GPU
synchronisation around every measurement, median time.

SAFETY: BERT at 4,096 tokens is NOT run. Its attention needs about 29 GB for one training
step (it grows with the square of the length), more than the 16 GB GPU. On Windows the
overflow spilled into the PC's main memory and froze the whole PC twice. So:
  - BERT at 4,096 tokens is skipped,
  - PyTorch is capped at 70% of the GPU memory, so anything bigger stops with a clean
    out-of-memory error instead of spilling (checked to work on this PC),
  - FNet runs first and every result is saved as soon as it is measured,
  - before each longer length, the memory it needs is predicted from the previous
    length; if the prediction is over the cap, that length is skipped, not tried.

    python src/long_input_speed.py                  # BERT + both FNet versions
    python src/long_input_speed.py --with-deberta   # + DeBERTa-v3-xsmall, same session

Results: results/comparison/long_input_speed.csv / .png
         (with DeBERTa: long_input_speed_with_deberta.csv / .png and *_batch1.csv)
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import get_device, model_inputs, prepare_model, set_seed  # noqa: E402
from fnet_fourier_experiment import VARIANTS, fixed_batch, sync, time_steps  # noqa: E402

LENGTHS = [256, 512, 1024, 2048, 4096]
TRAIN_BATCH, INFER_BATCH = 2, 4
GPU_MEMORY_CAP = 0.70                 # share of GPU memory PyTorch may use
SKIP = {("bert", 4096): "not run: attention needs ~29 GB (GPU has 16 GB); froze the PC"}
RUN_ORDER = ["fnet_fft", "fnet_matmul", "deberta", "bert"]   # FNet first, BERT last
LABELS = {**VARIANTS, "deberta": "DeBERTa-v3-xsmall (disentangled attention)"}
SAFETY_MARGIN = 1.3                   # predicted memory is multiplied by this
OUT_DIR = C.RESULTS_DIR / "comparison"


# -----------------------------------------------------------------------------
# build_long_model()
# Same architecture as the trained model, but with a 4,096-token position table
# and random weights. Applies the FNet version's Fourier method.
# -----------------------------------------------------------------------------
def build_long_model(variant, device):
    key = variant if variant in ("bert", "deberta") else "fnet"
    cfg = AutoConfig.from_pretrained(C.MODELS_DIR / key / "best")
    cfg.max_position_embeddings = max(LENGTHS)
    model = AutoModelForSequenceClassification.from_config(cfg).float().to(device)
    if variant.startswith("fnet"):
        prepare_model(model, mode="fft" if variant == "fnet_fft" else "matmul")
    return model


# -----------------------------------------------------------------------------
# measure()
# Training-step and prediction speed of one model at one length. Returns
# None values if the GPU runs out of memory.
# -----------------------------------------------------------------------------
def measure(model, length, device, train_batch=TRAIN_BATCH):
    train_in = model_inputs(model, fixed_batch(train_batch, length, device), device)
    infer_in = model_inputs(model, fixed_batch(INFER_BATCH, length, device), device)
    labels = torch.zeros(train_batch, dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss()

    def train_step():
        with torch.autocast(device.type, dtype=torch.float16):
            logits = model(**train_in).logits
        scaler.scale(loss_fn(logits.float(), labels)).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def infer():
        with torch.autocast(device.type, dtype=torch.float16):
            model(**infer_in)

    steps = 20 if length <= 512 else 8
    try:
        torch.cuda.reset_peak_memory_stats()
        model.train()
        t_train = time_steps(train_step, device, warmup=3, steps=steps)
        mem = torch.cuda.max_memory_allocated() / 2**20
        model.eval()
        t_inf = time_steps(infer, device, warmup=2, steps=steps)
        return {"status": "ok", "train_ms_per_email": 1000 * t_train / train_batch,
                "infer_ms_per_email": 1000 * t_inf / INFER_BATCH,
                "peak_train_memory_mb": mem}
    except torch.OutOfMemoryError:
        return {"status": f"out of memory (over the {GPU_MEMORY_CAP:.0%} cap)", "train_ms_per_email": None,
                "infer_ms_per_email": None, "peak_train_memory_mb": None}
    finally:
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        torch.cuda.empty_cache()


# -----------------------------------------------------------------------------
# plot()
# Time per email against input length for each version (log scales).
# -----------------------------------------------------------------------------
def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"bert": "#4c72b0", "fnet_fft": "#999999", "fnet_matmul": "#55a868", "deberta": "#c2185b"}
    for ax, col, title in [(axes[0], "train_ms_per_email", "Training time per email (ms)"),
                           (axes[1], "infer_ms_per_email", "Prediction time per email (ms)")]:
        for v, label in LABELS.items():
            d = df[df["variant"] == v]
            if d.empty:
                continue
            ax.plot(d["tokens"], d[col], marker="o", label=label, color=colors[v])
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(LENGTHS); ax.set_xticklabels(LENGTHS)
        ax.set_xlabel("input length (tokens)"); ax.set_title(title); ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Lower is faster. Same GPU, batch and fp16 precision for every version")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# -----------------------------------------------------------------------------
# predicted_mb()
# Predicts the peak memory of the next (doubled) length from the last two
# measurements of the same model: the last value times the growth seen between
# them, times a safety margin. None if there are not two measurements yet.
# -----------------------------------------------------------------------------
def predicted_mb(peaks):
    if len(peaks) < 2:
        return None
    return peaks[-1] * (peaks[-1] / peaks[-2]) * SAFETY_MARGIN


# -----------------------------------------------------------------------------
# run_long_input_test()
# Measures every version at every length, one model in memory at a time.
# variants / lengths / train_batch / out_name choose what to run and where the
# table is saved (results/comparison/<out_name>.csv and .png).
# -----------------------------------------------------------------------------
def run_long_input_test(verbose=True, variants=None, lengths=None, train_batch=TRAIN_BATCH,
                        out_name="long_input_speed"):
    device = get_device()
    assert device.type == "cuda", "this test measures GPU speed"
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_CAP)
    cap_mb = GPU_MEMORY_CAP * torch.cuda.get_device_properties(device).total_memory / 2**20
    set_seed()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = [v for v in RUN_ORDER if v in (variants or ["fnet_fft", "fnet_matmul", "bert"])]
    lengths = lengths or LENGTHS
    rows = []
    for variant in variants:
        label = LABELS[variant]
        model = build_long_model(variant, device)
        peaks, stopped = [], None
        for length in lengths:
            guess = predicted_mb(peaks)
            if (variant, length) in SKIP:
                status = SKIP[(variant, length)]
            elif stopped:
                status = stopped
            elif guess is not None and guess > cap_mb:
                status = f"not run: needs about {guess / 1024:.0f} GB, over the {GPU_MEMORY_CAP:.0%} cap"
            else:
                status = None
            if status:
                r = {"status": status, "train_ms_per_email": None,
                     "infer_ms_per_email": None, "peak_train_memory_mb": None}
                stopped = stopped or (f"not run: shorter length already over the {GPU_MEMORY_CAP:.0%} cap"
                                      if status.startswith(("not run: needs", "out of")) else None)
            else:
                r = measure(model, length, device, train_batch)
                if r["status"] == "ok":
                    peaks.append(r["peak_train_memory_mb"])
                else:
                    stopped = f"not run: shorter length already over the {GPU_MEMORY_CAP:.0%} cap"
            rows.append({"variant": variant, "version": label, "tokens": length,
                         "train_batch": train_batch, "infer_batch": INFER_BATCH, **r})
            pd.DataFrame(rows).to_csv(OUT_DIR / f"{out_name}.csv", index=False)   # save as we go
            if verbose:
                print(f"{label:44s} {length:5d} tokens: {r['status']}, train {r['train_ms_per_email']} "
                      f"ms/email, predict {r['infer_ms_per_email']} ms/email, "
                      f"memory {r['peak_train_memory_mb']} MB", flush=True)
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    if len(lengths) > 1:
        plot(df, OUT_DIR / f"{out_name}.png")
    return df


if __name__ == "__main__":
    if "--with-deberta" in sys.argv:
        everything = ["fnet_fft", "fnet_matmul", "deberta", "bert"]
        out = run_long_input_test(variants=everything, out_name="long_input_speed_with_deberta")
        print(out.round(2).to_string(index=False))
        # 1 email per training step, so the attention models fit at the long lengths
        out1 = run_long_input_test(variants=everything, lengths=[1024, 2048, 4096], train_batch=1,
                                   out_name="long_input_speed_with_deberta_batch1")
        print(out1.round(2).to_string(index=False))
    else:
        out = run_long_input_test()
        print(out.round(2).to_string(index=False))
