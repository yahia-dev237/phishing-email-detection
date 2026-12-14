"""
Baseline models for the comparison, trained FROM SCRATCH on exactly the same 70/15/15
split as BERT and FNet:

    python src/baselines.py --model cnn       # 1-D convolutional network (Kim, 2014)
    python src/baselines.py --model dnn       # fastText-style feed-forward network
    python src/baselines.py --model logreg    # logistic regression on TF-IDF

Same rules as the Transformers (src/train.py):
* same data and split, same input: the bert-base-uncased tokens of
  [CLS] subject [SEP] body [SEP], cut to 256 tokens (config.MAX_LENGTH);
* model selection on the validation set (best F1); the test set is used once;
* the same output files, so evaluate.py, compare.py, predict_unseen.py and
  test_paper_dataset.py treat every model the same way.

What differs, because these models are not pre-trained:
* CNN and DNN: learning rate 1e-3 instead of 2e-5. Everything else is identical:
  AdamW, weight decay 0.01, linear decay with 10% warm-up, batch 16, 3 epochs,
  gradient clipping 1.0, fp16 mixed precision, seed 42, early stopping on validation F1.
  The training emails are tokenised ONCE and reused every epoch (for BERT the tokeniser
  ran inside every epoch); the one-time tokenising time is included in the training time.
* Logistic regression: no epochs; its regularisation C is picked on validation F1.

Outputs:
    models/<cnn|dnn>/best/  model.pt, model_config.json, tokenizer files
    models/logreg/best/     model.joblib (TF-IDF vectoriser + classifier)
    results/<model>/train_summary.json (+ training_curves.png for CNN and DNN)
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import (PhishingDetector, compute_metrics, encode, get_device, load_split,  # noqa: E402
                    set_seed, use_amp_for)

GPU_MEMORY_CAP = 0.70  # same safety cap as the long-input test (no system freeze)


# -----------------------------------------------------------------------------
# class TextCNN
# Token embeddings (learned from scratch) + segment embeddings (subject/body)
# -> 1-D convolutions over 3, 4 and 5 neighbouring tokens (256 filters each,
# ReLU) -> the strongest response of each filter over the email (max pooling)
# -> dropout -> linear layer with 2 outputs. Each filter learns a short phrase
# pattern such as "verify your account".
# forward() takes the same inputs as BERT and returns an object with .logits.
# -----------------------------------------------------------------------------
class TextCNN(nn.Module):
    # __init__(): build the layers from config.BASELINE_REGISTRY["cnn"].
    def __init__(self, vocab_size: int, embedding_dim=300, kernel_sizes=(3, 4, 5), num_filters=256,
                 dropout=0.5, pad_id=0, **_):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.segment = nn.Embedding(2, embedding_dim)
        self.convs = nn.ModuleList(nn.Conv1d(embedding_dim, num_filters, k) for k in kernel_sizes)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes), C.NUM_LABELS)

    # forward(): convolve, ignore windows that lie entirely in the padding, max-pool.
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        x = self.embed(input_ids)
        if token_type_ids is not None:
            x = x + self.segment(token_type_ids)
        x = x.transpose(1, 2)                                   # (batch, embedding, tokens)
        lengths = attention_mask.sum(1, keepdim=True)
        pooled = []
        # AMD GPUs: PyTorch's own convolution is slightly faster than MIOpen's here in
        # 16-bit (3.9 vs 4.3 ms per step) and prints no debug output; results are the same.
        with torch.backends.cudnn.flags(enabled=not (x.is_cuda and torch.version.hip)):
            for conv in self.convs:
                h = torch.relu(conv(x))                         # (batch, filters, windows)
                k = conv.kernel_size[0]
                valid = torch.arange(h.size(-1), device=h.device) < (lengths - k + 1).clamp(min=1)
                pooled.append(h.masked_fill(~valid.unsqueeze(1), -1e4).amax(-1))
        return SimpleNamespace(logits=self.classifier(self.drop(torch.cat(pooled, dim=-1))))


# -----------------------------------------------------------------------------
# class FastTextDNN
# fastText-style network (Joulin et al., 2017) with one hidden layer: the
# average of the token + segment embeddings over the real tokens -> Linear ->
# ReLU -> dropout -> Linear with 2 outputs. Very fast, but word order is lost.
# -----------------------------------------------------------------------------
class FastTextDNN(nn.Module):
    # __init__(): build the layers from config.BASELINE_REGISTRY["dnn"].
    def __init__(self, vocab_size: int, embedding_dim=300, hidden_size=256, dropout=0.3, pad_id=0, **_):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.segment = nn.Embedding(2, embedding_dim)
        self.hidden = nn.Linear(embedding_dim, hidden_size)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, C.NUM_LABELS)

    # forward(): mean of the embeddings of the real tokens -> hidden layer -> 2 outputs.
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        x = self.embed(input_ids)
        if token_type_ids is not None:
            x = x + self.segment(token_type_ids)
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        mean = (x * mask).sum(1) / mask.sum(1).clamp(min=1)
        return SimpleNamespace(logits=self.classifier(self.drop(torch.relu(self.hidden(mean)))))


ARCHS = {"cnn": TextCNN, "dnn": FastTextDNN}
NEURAL = [k for k, v in C.BASELINE_REGISTRY.items() if v.get("arch") in ARCHS]


# -----------------------------------------------------------------------------
# encode_chunked()
# encode() (the same tokens as BERT) applied 1,024 emails at a time. One call
# over 100,000+ emails slows down far more than linearly (8k emails: 1 s,
# 32k: 18 s in one call vs 7 s in chunks), so the tokenizer gets small chunks.
# -----------------------------------------------------------------------------
def encode_chunked(tokenizer, df, chunk: int = 1024) -> dict:
    subjects, bodies = df["subject"].astype(str).tolist(), df["body"].astype(str).tolist()
    parts = [encode(tokenizer, subjects[i:i + chunk], bodies[i:i + chunk]) for i in range(0, len(df), chunk)]
    return {k: torch.cat([q[k] for q in parts]) for k in parts[0]}


# -----------------------------------------------------------------------------
# tokenize_split()
# The exact tokens BERT sees for one split (same sentence pair, same 256-token
# cut), stored compactly (int32 ids, int8 segments, lengths) and cached in
# data/processed/ so they are made only once. Returns the tensors and the
# seconds the tokenising took (measured when the cache was made).
# -----------------------------------------------------------------------------
def tokenize_split(name: str, tokenizer, df) -> dict:
    cache = C.PROCESSED_DIR / f"tokens_{tokenizer.name_or_path.replace('/', '_')}_{C.MAX_LENGTH}_{name}.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=True)
        if len(data["labels"]) == len(df):
            return data
    t0 = time.perf_counter()
    enc = encode_chunked(tokenizer, df)
    data = {"input_ids": enc["input_ids"].to(torch.int32),
            "token_type_ids": enc["token_type_ids"].to(torch.int8),
            "lengths": enc["attention_mask"].sum(1).to(torch.int16),
            "labels": torch.tensor(df["label"].values, dtype=torch.long),
            "seconds": torch.tensor(time.perf_counter() - t0)}
    torch.save(data, cache)
    return data


# -----------------------------------------------------------------------------
# batches()
# Yields BERT-style batches (input_ids, token_type_ids, attention_mask, labels)
# from the tokenised tensors, shuffled with a seeded generator for training.
# -----------------------------------------------------------------------------
def batches(data: dict, batch_size: int, shuffle: bool, generator=None):
    n = len(data["labels"])
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    positions = torch.arange(C.MAX_LENGTH)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        yield {"input_ids": data["input_ids"][idx].long(),
               "token_type_ids": data["token_type_ids"][idx].long(),
               "attention_mask": (positions < data["lengths"][idx].long().unsqueeze(1)).long(),
               "labels": data["labels"][idx]}


# -----------------------------------------------------------------------------
# token_strings()
# The same tokens as space-separated ids for the TF-IDF vectoriser. [CLS] and
# padding are left out; [SEP] stays, so subject and body can be told apart.
# -----------------------------------------------------------------------------
def token_strings(tokenizer, df) -> list[str]:
    enc = encode_chunked(tokenizer, df)
    return ids_to_strings(enc["input_ids"].numpy(), tokenizer)


# ids_to_strings(): token-id rows -> "id id id ..." strings without [CLS] and padding.
def ids_to_strings(ids, tokenizer) -> list[str]:
    skip = {tokenizer.cls_token_id, tokenizer.pad_token_id}
    return [" ".join(str(t) for t in row if t not in skip) for row in ids]


# -----------------------------------------------------------------------------
# class NeuralBaselineDetector
# Same interface as PhishingDetector (tokenizer, model, predict()) for the
# trained CNN or DNN in models/<key>/best.
# -----------------------------------------------------------------------------
class NeuralBaselineDetector(PhishingDetector):
    # __init__(): load the tokenizer, rebuild the network and load its weights.
    def __init__(self, model_key: str, device: torch.device | None = None):
        from transformers import AutoTokenizer

        self.model_key = model_key
        self.path = C.MODELS_DIR / model_key / "best"
        if not (self.path / "model.pt").exists():
            raise FileNotFoundError(f"No trained model at {self.path}. "
                                    f"Run: python src/baselines.py --model {model_key}")
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        cfg = json.loads((self.path / "model_config.json").read_text(encoding="utf-8"))
        self.model = ARCHS[cfg["arch"]](**cfg)
        self.model.load_state_dict(torch.load(self.path / "model.pt", map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()


# -----------------------------------------------------------------------------
# class LogRegDetector
# Same predict() as the other detectors, plus predict_df() to classify a whole
# table at once (tokenise -> TF-IDF -> logistic regression), on the CPU.
# -----------------------------------------------------------------------------
class LogRegDetector:
    # __init__(): load the saved vectoriser, classifier and tokenizer.
    def __init__(self, device=None):
        import joblib
        from transformers import AutoTokenizer

        self.model_key = "logreg"
        self.path = C.MODELS_DIR / "logreg" / "best"
        if not (self.path / "model.joblib").exists():
            raise FileNotFoundError(f"No trained model at {self.path}. Run: python src/baselines.py --model logreg")
        bundle = joblib.load(self.path / "model.joblib")
        self.vectorizer, self.clf = bundle["vectorizer"], bundle["classifier"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.device = torch.device("cpu")

    # predict_df(): (predicted labels, phishing probabilities) for a table of emails.
    def predict_df(self, df):
        prob = self.clf.predict_proba(self.vectorizer.transform(token_strings(self.tokenizer, df)))[:, 1]
        return (prob >= 0.5).astype(int), prob

    # predict(): classify one email, cleaned like the training data.
    def predict(self, subject: str, body: str) -> dict:
        import pandas as pd
        from data_prep import clean_text

        _, prob = self.predict_df(pd.DataFrame({"subject": [clean_text(subject)], "body": [clean_text(body)]}))
        p = float(prob[0])
        label = int(p >= 0.5)
        return {"label": label, "classification": C.LABEL_NAMES[label], "prob_legitimate": 1 - p,
                "prob_phishing": p, "is_phishing": label == 1}


# -----------------------------------------------------------------------------
# load_detector()
# One entry point for every model in config.ALL_MODELS.
# -----------------------------------------------------------------------------
def load_detector(model_key: str, device=None):
    if model_key in C.MODEL_REGISTRY:
        return PhishingDetector(model_key, device)
    if model_key in NEURAL:
        return NeuralBaselineDetector(model_key, device)
    if model_key == "logreg":
        return LogRegDetector(device)
    raise KeyError(model_key)


# -----------------------------------------------------------------------------
# train_logreg()
# Tokenise like BERT -> TF-IDF (word pieces + pairs) fitted on the training set
# -> logistic regression for each C in the grid -> keep the C with the best
# validation F1 -> save the vectoriser + classifier and the training summary.
# -----------------------------------------------------------------------------
def train_logreg(max_train=None, max_val=None) -> dict:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoTokenizer

    spec = C.BASELINE_REGISTRY["logreg"]
    set_seed()
    out_dir, res_dir = C.MODELS_DIR / "logreg" / "best", C.RESULTS_DIR / "logreg"
    out_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer"])
    train_df, val_df = load_split("train", max_train), load_split("val", max_val)
    print(f"Logistic regression | train rows {len(train_df):,} | validation rows {len(val_df):,}")

    # The same cached tokens as the CNN and DNN (made once; that time is counted below).
    suffix = "" if max_train is None and max_val is None else "_debug"
    train_tok = tokenize_split("train" + suffix, tokenizer, train_df)
    val_tok = tokenize_split("val" + suffix, tokenizer, val_df)
    tokenize_sec = float(train_tok["seconds"] + val_tok["seconds"])
    start = time.perf_counter()
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=tuple(spec["ngram_range"]),
                          min_df=spec["min_df"], max_features=spec["max_features"],
                          sublinear_tf=True, dtype=np.float32)
    x_train = vec.fit_transform(ids_to_strings(train_tok["input_ids"].numpy(), tokenizer))
    x_val = vec.transform(ids_to_strings(val_tok["input_ids"].numpy(), tokenizer))
    y_train, y_val = train_df["label"].values, val_df["label"].values
    print(f"TF-IDF features: {x_train.shape[1]:,} ({time.perf_counter() - start:.0f}s)")

    history, best = [], None
    for c in spec["C_grid"]:
        t0 = time.perf_counter()
        clf = LogisticRegression(C=c, solver="liblinear", max_iter=1000, random_state=C.SEED)
        clf.fit(x_train, y_train)
        prob = clf.predict_proba(x_val)[:, 1]
        m = compute_metrics(y_val, (prob >= 0.5).astype(int), prob)
        rec = {"C": c, "fit_time_sec": time.perf_counter() - t0,
               **{f"val_{k}": m[k] for k in ["accuracy", "precision", "recall", "f1"]}}
        history.append(rec)
        print(json.dumps(rec))
        if best is None or m["f1"] > best[0]:
            best = (m["f1"], c, clf)
    total = tokenize_sec + time.perf_counter() - start
    joblib.dump({"vectorizer": vec, "classifier": best[2]}, out_dir / "model.joblib", compress=3)
    tokenizer.save_pretrained(out_dir)

    summary = {
        "model": "logreg", "display_name": spec["display_name"], "checkpoint": None,
        "from_scratch": True, "device": "cpu", "mixed_precision": False,
        "parameters": int(best[2].coef_.size + best[2].intercept_.size),
        "train_rows": len(train_df), "val_rows": len(val_df),
        "hyperparameters": {"input": f"{spec['tokenizer']} tokens, max_length {C.MAX_LENGTH}",
                            "ngram_range": list(spec["ngram_range"]), "min_df": spec["min_df"],
                            "max_features": spec["max_features"], "tfidf_features": int(x_train.shape[1]),
                            "C_grid": spec["C_grid"], "best_C": best[1], "solver": "liblinear",
                            "seed": C.SEED},
        "best_val_f1": best[0],
        "tokenize_time_sec": tokenize_sec,
        "total_train_time_sec": total,   # one-time tokenising + TF-IDF + the whole C search
        "avg_epoch_time_sec": total,     # no epochs: the whole fit counts as one
        "peak_gpu_memory_mb": None,
        "history": history,
    }
    (res_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best C = {best[1]} (validation F1 {best[0]:.4f}) | total {total:.0f}s | saved to {out_dir}")
    return summary


# -----------------------------------------------------------------------------
# train_neural()
# Same loop as train.py for the CNN or DNN: AdamW, linear warm-up/decay, fp16
# mixed precision with loss scaling, gradient clipping, validation after each
# epoch, best checkpoint by validation F1, early stopping. Only the network and
# the learning rate differ, and the emails are tokenised once (time included).
# -----------------------------------------------------------------------------
def train_neural(model_key: str, epochs=C.EPOCHS, batch_size=C.BATCH_SIZE, max_train=None, max_val=None) -> dict:
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    from train import plot_history, validate

    spec = C.BASELINE_REGISTRY[model_key]
    set_seed()
    device = get_device()
    use_amp = use_amp_for(device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_CAP)
    out_dir, res_dir = C.MODELS_DIR / model_key / "best", C.RESULTS_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer"])
    cfg = {"arch": spec["arch"], "vocab_size": tokenizer.vocab_size, "pad_id": tokenizer.pad_token_id,
           **{k: v for k, v in spec.items() if k not in ("display_name", "arch", "tokenizer", "learning_rate")}}
    model = ARCHS[spec["arch"]](**cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {spec['display_name']} | device: {device} | mixed precision: {use_amp} | "
          f"parameters: {n_params/1e6:.1f}M")

    start = time.perf_counter()
    train_df, val_df = load_split("train", max_train), load_split("val", max_val)
    suffix = "" if max_train is None and max_val is None else "_debug"
    t0 = time.perf_counter()
    train_tok = tokenize_split("train" + suffix, tokenizer, train_df)
    val_tok = tokenize_split("val" + suffix, tokenizer, val_df)
    tokenize_sec = float(train_tok["seconds"] + val_tok["seconds"])
    load_sec = time.perf_counter() - t0
    print(f"Train rows: {len(train_df):,} | Validation rows: {len(val_df):,} | "
          f"tokenising: {tokenize_sec:.0f}s (counted once)")

    groups = [{"params": [p for n, p in model.named_parameters() if not n.endswith("bias")],
               "weight_decay": C.WEIGHT_DECAY},
              {"params": [p for n, p in model.named_parameters() if n.endswith("bias")],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=spec["learning_rate"])
    steps_per_epoch = -(-len(train_df) // batch_size)
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(C.WARMUP_RATIO * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(C.SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history, best_f1, bad = [], -1.0, 0
    loop_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        ep_start, running, seen = time.perf_counter(), 0.0, 0
        pbar = tqdm(batches(train_tok, batch_size, True, gen), total=steps_per_epoch,
                    desc=f"epoch {epoch}/{epochs}", mininterval=5)
        for batch in pbar:
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs).logits
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            running += loss.item() * labels.size(0); seen += labels.size(0)
            pbar.set_postfix(loss=f"{running/seen:.4f}", refresh=False)
        epoch_time = time.perf_counter() - ep_start
        val_m, val_loss = validate(model, batches(val_tok, C.EVAL_BATCH_SIZE, False), device, use_amp)
        rec = {"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss, "epoch_time_sec": epoch_time,
               **{f"val_{k}": val_m[k] for k in ["accuracy", "precision", "recall", "f1"]}}
        history.append(rec)
        print(json.dumps(rec))
        if val_m["f1"] > best_f1:
            best_f1, bad = val_m["f1"], 0
            torch.save(model.state_dict(), out_dir / "model.pt")
            (out_dir / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            tokenizer.save_pretrained(out_dir)
            print(f"  -> new best validation F1 {best_f1:.4f}, checkpoint saved")
        else:
            bad += 1
            if bad >= C.EARLY_STOPPING_PATIENCE:
                print("  early stopping")
                break
    loop_sec = time.perf_counter() - loop_start

    summary = {
        "model": model_key, "display_name": spec["display_name"], "checkpoint": None,
        "from_scratch": True, "device": str(device), "mixed_precision": use_amp,
        "parameters": n_params, "train_rows": len(train_df), "val_rows": len(val_df),
        "hyperparameters": {"epochs": epochs, "batch_size": batch_size, "learning_rate": spec["learning_rate"],
                            "max_length": C.MAX_LENGTH, "weight_decay": C.WEIGHT_DECAY,
                            "warmup_ratio": C.WARMUP_RATIO, "max_grad_norm": C.MAX_GRAD_NORM, "seed": C.SEED,
                            **{k: v for k, v in cfg.items() if k not in ("arch", "vocab_size", "pad_id")}},
        "best_val_f1": best_f1,
        # one-time tokenising (as first measured) + epochs + validation
        "tokenize_time_sec": tokenize_sec,
        "total_train_time_sec": tokenize_sec + loop_sec,
        "avg_epoch_time_sec": sum(h["epoch_time_sec"] for h in history) / len(history),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
        "history": history,
    }
    (res_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_history(history, res_dir / "training_curves.png", spec["display_name"])
    print(f"Done in {(time.perf_counter() - start)/60:.1f} min (tokenising {tokenize_sec:.0f}s, cache load "
          f"{load_sec:.0f}s). Best model: {out_dir}")
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# -----------------------------------------------------------------------------
# main()
# Command line: python src/baselines.py --model cnn|dnn|logreg [--max_train N --max_val N]
# -----------------------------------------------------------------------------
def main():
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(C.BASELINE_REGISTRY))
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--max_train", type=int, default=None, help="limit training rows (debug)")
    ap.add_argument("--max_val", type=int, default=None, help="limit validation rows (debug)")
    a = ap.parse_args()
    if a.model == "logreg":
        train_logreg(a.max_train, a.max_val)
    else:
        train_neural(a.model, a.epochs, C.BATCH_SIZE, a.max_train, a.max_val)


if __name__ == "__main__":
    main()
