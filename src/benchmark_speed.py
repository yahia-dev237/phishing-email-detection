"""
Estimate how long full training will take, WITHOUT training or saving anything.

    python src/benchmark_speed.py                 # both models
    python src/benchmark_speed.py --model fnet

For each model it runs a few real training steps (forward + backward + AdamW) and
inference batches on real emails, using exactly the settings of train.py
(config.py: batch size, max length, mixed precision), then extrapolates to the
full train / validation / test sets and the configured number of epochs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import (get_device, load_split, make_loader, model_inputs,  # noqa: E402
                    prepare_model, set_seed, use_amp_for)
from train import build_model  # noqa: E402


# -----------------------------------------------------------------------------
# sync()
# Waits until the GPU has finished all queued work, so time measurements are
# correct (GPU calls run in the background).
# -----------------------------------------------------------------------------
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# -----------------------------------------------------------------------------
# bench()
# Measures one model's speed without really training it: runs a few training
# steps and inference batches with the real settings, then extrapolates to the
# full dataset to estimate the minutes per epoch and the total training time.
# -----------------------------------------------------------------------------
def bench(model_key, device, steps, warmup):
    set_seed()
    use_amp = use_amp_for(device)
    tokenizer, model = build_model(model_key, from_scratch=False)
    model.to(device)
    prepare_model(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss()

    n_rows = (steps + warmup) * C.BATCH_SIZE
    loader = make_loader(load_split("train", n_rows), tokenizer, C.BATCH_SIZE, shuffle=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- training steps ------------------------------------------------------------
    model.train()
    times = []
    for i, batch in enumerate(loader):
        sync(device); t0 = time.perf_counter()
        inputs = model_inputs(model, batch, device)
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**inputs).logits
        loss = loss_fn(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    train_step = sum(times) / len(times)

    # ---- inference -----------------------------------------------------------------
    model.eval()
    eval_loader = make_loader(load_split("val", C.EVAL_BATCH_SIZE * 4), tokenizer,
                              C.EVAL_BATCH_SIZE, shuffle=False)
    etimes = []
    with torch.no_grad():
        for i, batch in enumerate(eval_loader):
            sync(device); t0 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                model(**model_inputs(model, batch, device))
            sync(device)
            if i >= 1:
                etimes.append(time.perf_counter() - t0)
    per_email_eval = (sum(etimes) / len(etimes)) / C.EVAL_BATCH_SIZE

    report = json.loads((C.PROCESSED_DIR / "data_report.json").read_text())
    n_train, n_val, n_test = report["train"]["rows"], report["val"]["rows"], report["test"]["rows"]
    steps_per_epoch = -(-n_train // C.BATCH_SIZE)
    # one validation pass per epoch in train.py
    epoch_sec = steps_per_epoch * train_step + n_val * per_email_eval
    res = {
        "model": model_key,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "mixed_precision": use_amp,
        "sec_per_train_step": train_step,
        "train_emails_per_sec": C.BATCH_SIZE / train_step,
        "eval_emails_per_sec": 1 / per_email_eval,
        "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated() / 2**20
                               if device.type == "cuda" else None),
        "est_minutes_per_epoch": epoch_sec / 60,
        "est_minutes_total_training": C.EPOCHS * epoch_sec / 60,
        "est_minutes_test_eval": n_test * per_email_eval / 60,
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# -----------------------------------------------------------------------------
# main()
# Command line: python src/benchmark_speed.py [--model bert|fnet] - saves
# results/speed_benchmark.json.
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(C.MODEL_REGISTRY), default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()
    device = get_device()
    keys = [args.model] if args.model else list(C.MODEL_REGISTRY)
    results = [bench(k, device, args.steps, args.warmup) for k in keys]
    for r in results:
        print(json.dumps(r, indent=2))
    total = sum(r["est_minutes_total_training"] + r["est_minutes_test_eval"] for r in results)
    print(f"\nEstimated total for {', '.join(keys)} ({C.EPOCHS} epochs each + test): "
          f"{total/60:.1f} hours")
    out = C.RESULTS_DIR / "speed_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
