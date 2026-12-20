"""
Step 4: fine-tune a pre-trained encoder for phishing classification.

    python src/train.py --model bert
    python src/train.py --model fnet

Both models go through this SAME script with the SAME hyper-parameters
(see config.py), so the only difference between runs is the architecture:

    BERT-base : 12 layers, 768 hidden, 12-head self-attention  (~110M params)
    FNet-base : 12 layers, 768 hidden, Fourier-transform mixing (~83M params)

Training procedure (per epoch):
    forward -> cross-entropy loss -> backward -> clip grads -> AdamW step
    -> linear LR schedule with warm-up -> evaluate on VALIDATION set
    -> keep the checkpoint with the best validation F1 (phishing = positive).
The TEST set is never touched here; it is only used in evaluate.py.

Quick smoke test on CPU:
    python src/train.py --model fnet --max_train 64 --max_val 32 --epochs 1
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.utils import clip_grad_norm_
from tqdm.auto import tqdm
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import (compute_metrics, get_device, load_split, make_loader,  # noqa: E402
                    model_inputs, prepare_model, set_seed, use_amp_for)


# -----------------------------------------------------------------------------
# build_model()
# Loads the tokenizer and the pre-trained model from Hugging Face and puts a
# new 2-class classification layer (Legitimate / Phishing) on top. With
# from_scratch=True the same architecture starts from random weights instead
# (not used for our results).
# -----------------------------------------------------------------------------
def build_model(model_key: str, from_scratch: bool):
    spec = C.MODEL_REGISTRY[model_key]
    ckpt = C.init_checkpoint(model_key)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    kwargs = dict(num_labels=C.NUM_LABELS,
                  id2label={i: n for i, n in C.LABEL_NAMES.items()},
                  label2id={n: i for i, n in C.LABEL_NAMES.items()})
    if from_scratch:
        # Same architecture, random weights (optional research experiment).
        cfg = AutoConfig.from_pretrained(ckpt, **kwargs)
        model = AutoModelForSequenceClassification.from_config(cfg)
    else:
        # float32 master weights for every model (some checkpoints, e.g. DeBERTa-v3, are stored
        # in float16); the fp16 speed-up comes from autocast during training, as for BERT.
        model = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32, **kwargs)
    return tokenizer, model


# -----------------------------------------------------------------------------
# plot_history()
# Draws the training curves (train/validation loss, and validation accuracy,
# precision, recall and F1 per epoch) and saves them as a PNG.
# -----------------------------------------------------------------------------
def plot_history(history, out_path, title):
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], "o-", label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in history], "o-", label="validation loss")
    ax[0].set_xlabel("epoch"); ax[0].set_title("Loss"); ax[0].legend()
    for k in ["accuracy", "precision", "recall", "f1"]:
        ax[1].plot(ep, [h[f"val_{k}"] for h in history], "o-", label=k)
    ax[1].set_xlabel("epoch"); ax[1].set_title("Validation metrics"); ax[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# -----------------------------------------------------------------------------
# validate()
# Runs the model over the validation set after each epoch and returns the
# metrics plus the average loss. No gradients, the weights are not changed.
# -----------------------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, device, use_amp):
    """One pass over the validation set: metrics + mean cross-entropy loss."""
    model.eval()
    total, n, ys, preds, probs = 0.0, 0, [], [], []
    for batch in loader:
        inputs = model_inputs(model, batch, device)
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**inputs).logits.float()
        total += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        n += labels.size(0)
        p = torch.softmax(logits, dim=-1)
        ys.append(labels.cpu()); preds.append(p.argmax(-1).cpu()); probs.append(p[:, 1].cpu())
    y, pred, prob = (torch.cat(x).numpy() for x in (ys, preds, probs))
    return compute_metrics(y, pred, prob), total / max(n, 1)


# -----------------------------------------------------------------------------
# train_model()
# The full fine-tuning procedure for one model (identical for BERT and FNet):
# load the data and model -> AdamW optimiser with weight decay and a linear
# warm-up schedule -> for each epoch: train with mixed precision and gradient
# clipping, validate, save the model if validation F1 improved, stop early
# after 2 epochs without improvement -> save the summary and training curves.
# -----------------------------------------------------------------------------
def train_model(model_key: str, epochs: int = C.EPOCHS, batch_size: int = C.BATCH_SIZE,
                lr: float = C.LEARNING_RATE, max_train: int | None = None,
                max_val: int | None = None, from_scratch: bool = False,
                no_amp: bool = False) -> dict:
    """Fine-tune one model and return the training summary (also saved to
    results/<model>/train_summary.json; best checkpoint in models/<model>/best)."""
    args = SimpleNamespace(model=model_key, epochs=epochs, batch_size=batch_size, lr=lr,
                           max_train=max_train, max_val=max_val,
                           from_scratch=from_scratch, no_amp=no_amp)
    set_seed()
    device = get_device()
    spec = C.MODEL_REGISTRY[args.model]
    use_amp = use_amp_for(device) and not args.no_amp
    out_dir = C.model_dir(args.model)
    res_dir = C.results_dir(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model: {spec['display_name']} | device: {device} | mixed precision: {use_amp}")
    tokenizer, model = build_model(args.model, args.from_scratch)
    model.to(device)
    n_fourier = prepare_model(model)
    if n_fourier:
        print(f"FNet: {n_fourier} Fourier mixing blocks run in float32")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params/1e6:.1f}M")

    train_df = load_split("train", args.max_train)
    val_df = load_split("val", args.max_val)
    train_loader = make_loader(train_df, tokenizer, args.batch_size, shuffle=True)
    val_loader = make_loader(val_df, tokenizer, C.EVAL_BATCH_SIZE, shuffle=False)
    print(f"Train rows: {len(train_df):,} | Validation rows: {len(val_df):,}")

    # Do not apply weight decay to biases and LayerNorm weights (standard BERT recipe).
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": C.WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    total_steps = max(1, len(train_loader) // C.GRAD_ACCUM_STEPS * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(C.WARMUP_RATIO * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history, best_f1, bad_epochs = [], -1.0, 0
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_start = time.perf_counter()
        running, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, 1):
            inputs = model_inputs(model, batch, device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss / C.GRAD_ACCUM_STEPS).backward()
            if step % C.GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            running += loss.item() * labels.size(0)
            seen += labels.size(0)
            pbar.set_postfix(loss=f"{running/seen:.4f}")
        epoch_time = time.perf_counter() - ep_start

        val_m, val_loss = validate(model, val_loader, device, use_amp)
        rec = {"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss,
               "epoch_time_sec": epoch_time,
               **{f"val_{k}": val_m[k] for k in ["accuracy", "precision", "recall", "f1"]}}
        history.append(rec)
        print(json.dumps(rec, indent=None))

        if val_m["f1"] > best_f1:
            best_f1, bad_epochs = val_m["f1"], 0
            model.save_pretrained(out_dir / "best")
            tokenizer.save_pretrained(out_dir / "best")
            print(f"  -> new best validation F1 {best_f1:.4f}, checkpoint saved")
        else:
            bad_epochs += 1
            if bad_epochs >= C.EARLY_STOPPING_PATIENCE:
                print("  early stopping")
                break

    summary = {
        "model": args.model,
        "display_name": spec["display_name"],
        "checkpoint": C.init_checkpoint(args.model),
        "task": C.TASK,
        "from_scratch": args.from_scratch,
        "device": str(device),
        "mixed_precision": use_amp,
        "parameters": n_params,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "hyperparameters": {"epochs": args.epochs, "batch_size": args.batch_size,
                            "learning_rate": args.lr, "max_length": C.MAX_LENGTH,
                            "weight_decay": C.WEIGHT_DECAY, "warmup_ratio": C.WARMUP_RATIO,
                            "grad_accum_steps": C.GRAD_ACCUM_STEPS, "seed": C.SEED},
        "best_val_f1": best_f1,
        "total_train_time_sec": time.perf_counter() - train_start,
        "avg_epoch_time_sec": sum(h["epoch_time_sec"] for h in history) / len(history),
        "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated() / 2**20
                               if device.type == "cuda" else None),
        "history": history,
    }
    with open(res_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_history(history, res_dir / "training_curves.png", spec["display_name"])
    print(f"Done. Best model: {out_dir / 'best'} | results: {res_dir}")

    # free GPU memory so another model can be trained in the same session
    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# -----------------------------------------------------------------------------
# main()
# Command line: python src/train.py --model bert|fnet (extra flags for quick
# tests).
# -----------------------------------------------------------------------------
def main():
    import matplotlib
    matplotlib.use("Agg")  # no windows when run from a terminal

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(C.MODEL_REGISTRY))
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch_size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.LEARNING_RATE)
    ap.add_argument("--max_train", type=int, default=None, help="limit training rows (debug)")
    ap.add_argument("--max_val", type=int, default=None, help="limit validation rows (debug)")
    ap.add_argument("--from_scratch", action="store_true",
                    help="random initialisation instead of pre-trained weights")
    ap.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    a = ap.parse_args()
    train_model(a.model, a.epochs, a.batch_size, a.lr, a.max_train, a.max_val,
                a.from_scratch, a.no_amp)


if __name__ == "__main__":
    main()
