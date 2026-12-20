"""
Pilot experiment: separate models vs ONE all-in-one model.

Question: if one model learns emails, URLs and web attacks together, is it less
accurate than a model that learns one new task (plus an email reminder)?

Same BERT starting point (our email-tuned model), same rows per task, same
settings, 1 epoch each, on a reduced sample so it runs in about half an hour:
  url_only  = URL rows    + email rows
  sqli_only = attack rows + email rows
  all       = URL rows + attack rows + email rows   (the all-in-one model)
Every model is tested on the same URL, attack and email test samples; the
original email model is tested on the same emails as the reference.

usage: python src/pilot_multitask.py [--model bert] [--epochs 1]
Results: results/pilot_multitask/pilot_results.json and .csv
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

N_TRAIN = {"url": 30_000, "sqli": None, "email": 15_000}   # None = all rows of that task
N_VAL = {"url": 5_000, "sqli": None, "email": 3_000}
N_TEST = {"url": 10_000, "sqli": None, "email": 10_000}
VARIANTS = {"url_only": ["url", "email"], "sqli_only": ["sqli", "email"], "all": ["url", "sqli", "email"]}
OUT = C.RESULTS_DIR / "pilot_multitask"


def rows(kind: str, split: str, n):
    """Rows of one kind for one split, sampled with the fixed seed."""
    if kind == "email":
        df = pd.read_csv(C.DATA_DIR / "processed" / f"{split}.csv", keep_default_na=False).assign(kind="email")
    else:
        df = pd.read_csv(C.DATA_DIR / f"processed_{kind}" / f"{split}.csv", keep_default_na=False)
        df = df[df["kind"] == kind]
    if n and n < len(df):
        df = df.sample(n=n, random_state=C.SEED)
    return df[["subject", "body", "label", "dataset_name", "kind"]].reset_index(drop=True)


def build_data():
    test = pd.concat([rows(k, "test", N_TEST[k]) for k in ["url", "sqli", "email"]], ignore_index=True)
    for v, kinds in VARIANTS.items():
        d = C.DATA_DIR / f"pilot_{v}"
        d.mkdir(parents=True, exist_ok=True)
        pd.concat([rows(k, "train", N_TRAIN[k]) for k in kinds], ignore_index=True).to_csv(d / "train.csv", index=False)
        pd.concat([rows(k, "val", N_VAL[k]) for k in kinds], ignore_index=True).to_csv(d / "val.csv", index=False)
        test.to_csv(d / "test.csv", index=False)
    return test


def evaluate_per_kind(model_path, test: pd.DataFrame) -> dict:
    """Accuracy / precision / recall / F1 of one saved model on each kind of test row."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from common import compute_metrics, get_device, make_loader, predict_loader, prepare_model, use_amp_for

    device = get_device()
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    prepare_model(model)
    out = {}
    for kind, part in test.groupby("kind"):
        loader = make_loader(part.reset_index(drop=True), tok, C.EVAL_BATCH_SIZE, shuffle=False)
        y, pred, prob, _ = predict_loader(model, loader, device, use_amp_for(device))
        m = compute_metrics(y, pred, prob)
        out[kind] = {k: m[k] for k in ["accuracy", "precision", "recall", "f1", "confusion_matrix"]}
        out[kind]["errors"] = int((y != pred).sum())
        out[kind]["rows"] = int(len(part))
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert", choices=list(C.MODEL_REGISTRY))
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    test = build_data()
    results = {"reference_email_model": evaluate_per_kind(C.model_dir(args.model, "email") / "best",
                                                          test[test.kind == "email"])}
    for v in VARIANTS:
        env = dict(os.environ, PHISH_TASK="url", PHISH_DATA_DIR=f"pilot_{v}", PHISH_PREFIX=f"pilot_{v}_",
                   HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
        print(f"== training {v}", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).parent / "train.py"), "--model", args.model,
                        "--epochs", str(args.epochs)], env=env, check=True,
                       stdout=open(OUT / f"train_{v}.log", "w"), stderr=subprocess.STDOUT)
        results[v] = evaluate_per_kind(C.MODELS_DIR / f"pilot_{v}_{args.model}" / "best", test)
        print(v, {k: round(r["accuracy"], 4) for k, r in results[v].items()}, flush=True)
    results["settings"] = {"model": args.model, "epochs": args.epochs, "train_rows": N_TRAIN,
                           "val_rows": N_VAL, "test_rows": {k: int((test.kind == k).sum()) for k in N_TEST}}
    (OUT / "pilot_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    table = [{"model": name, "test": kind, "accuracy": r["accuracy"], "f1": r["f1"], "errors": r["errors"]}
             for name, per in results.items() if name != "settings" for kind, r in per.items()]
    pd.DataFrame(table).to_csv(OUT / "pilot_results.csv", index=False)
    print(pd.DataFrame(table).pivot(index="model", columns="test", values="accuracy").round(4))


if __name__ == "__main__":
    main()
