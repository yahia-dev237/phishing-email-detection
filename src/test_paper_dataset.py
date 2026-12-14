"""
Extra experiment: test the trained BERT and FNet on the dataset used by
Alhuzali et al. (2025), "In-Depth Analysis of Phishing Email Detection ...",
Applied Sciences 15(6), 3396, https://doi.org/10.3390/app15063396

The paper uses nine corpora from the same Zenodo collection (record 8339691):
Ling, Enron, SpamAssasin, TREC_05/06/07, CEAS_08, Nazario_5 and Nigerian_5.
Our models were trained on most of those corpora, so every email that is also in
OUR train or validation split is removed first (matched on subject+body AND on body
alone). The 10,000 test emails are therefore unseen by both models.

Each model is tested two ways:
  * "subject + body" - our input format
  * "body only"      - the paper's setting (it used only the email text)

Plus the paper's 2,000-email "Phishing validation emails dataset" (Zenodo 13474746,
body only, partly synthetic) as a fully independent check.

Timing = wall-clock time for tokenisation + model inference on the GPU, batch 64.

usage:  python src/test_paper_dataset.py [--n 10000]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from baselines import load_detector  # noqa: E402
from common import (compute_metrics, get_device, make_loader,  # noqa: E402
                    predict_loader, use_amp_for)
from data_prep import clean_text, dedup_key  # noqa: E402

PAPER_FILES = ["Ling", "Enron", "SpamAssasin", "TREC_05", "TREC_06", "TREC_07",
               "CEAS_08", "Nazario_5", "Nigerian_5"]
VALIDATION_CSV = C.RAW_DIR / "zenodo_13474746" / "Phishing_validation_emails.csv"
OUT_DIR = C.RESULTS_DIR / "paper_dataset"
_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Reported by the paper (merged dataset, Table A10) for reference in the report.
PAPER_BERT = {"accuracy": 0.9865, "precision": 0.9861, "recall": 0.9857, "f1": 0.9859}


# -----------------------------------------------------------------------------
# body_key()
# Fingerprint of the body only (letters and digits in lower case, hashed), to
# also catch copies whose subject differs.
# -----------------------------------------------------------------------------
def body_key(body: str) -> str:
    import hashlib
    return hashlib.md5(_NON_ALNUM.sub("", body.lower()).encode()).hexdigest()


# -----------------------------------------------------------------------------
# load_paper_dataset()
# Loads the paper's nine corpora and cleans them the same way as our data,
# removing duplicates and conflicting labels.
# -----------------------------------------------------------------------------
def load_paper_dataset() -> pd.DataFrame:
    frames = []
    for name in PAPER_FILES:
        df = pd.read_csv(C.RAW_DIR / f"zenodo_{C.ZENODO_RECORD}" / f"{name}.csv",
                         usecols=["subject", "body", "label"], dtype={"subject": str, "body": str})
        df["dataset_name"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df["subject"] = df["subject"].map(clean_text)
    df["body"] = df["body"].map(clean_text)
    df = df[df["body"].str.len() >= 3]
    df["key"] = [dedup_key(s, b) for s, b in zip(df["subject"], df["body"])]
    df["bkey"] = df["body"].map(body_key)
    df = df.drop_duplicates("key")
    conflicting = df.groupby("bkey")["label"].nunique()
    df = df[~df["bkey"].isin(conflicting[conflicting > 1].index)]
    return df.drop_duplicates("bkey").reset_index(drop=True)


# -----------------------------------------------------------------------------
# remove_seen()
# Drops every email that is in our train or validation split (same subject+body
# or same body), so the models are only tested on emails they have never seen.
# Also returns the counts.
# -----------------------------------------------------------------------------
def remove_seen(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    seen = pd.concat([pd.read_csv(C.PROCESSED_DIR / f"{s}.csv", keep_default_na=False)
                      for s in ("train", "val")])
    seen_keys = {dedup_key(s, b) for s, b in zip(seen["subject"], seen["body"])}
    seen_bkeys = set(seen["body"].map(body_key))
    mask = df["key"].isin(seen_keys) | df["bkey"].isin(seen_bkeys)
    info = {"paper_dataset_clean": int(len(df)), "seen_in_our_train_or_val": int(mask.sum()),
            "unseen": int((~mask).sum())}
    return df[~mask].reset_index(drop=True), info


# -----------------------------------------------------------------------------
# sample()
# Draws a stratified sample of n emails (same mix of labels and corpora as the
# unseen set).
# -----------------------------------------------------------------------------
def sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if n >= len(df):
        return df
    strata = df["label"].astype(str) + "_" + df["dataset_name"]
    frac = n / len(df)
    out = df.groupby(strata, group_keys=False).apply(
        lambda g: g.sample(max(1, round(len(g) * frac)), random_state=C.SEED))
    return out.sample(frac=1, random_state=C.SEED).head(n).reset_index(drop=True)


# -----------------------------------------------------------------------------
# run()
# Tests one model on one set of emails: an untimed warm-up batch, then timed
# predictions for all emails, then the metrics.
# -----------------------------------------------------------------------------
def run(det, df: pd.DataFrame, device) -> dict:
    device = det.device
    if hasattr(det, "predict_df"):           # logistic regression (CPU, whole table)
        det.predict_df(df.head(64))          # warm-up, not timed
        t0 = time.perf_counter()
        pred, prob = det.predict_df(df)
        seconds = time.perf_counter() - t0
        y = df["label"].values
    else:
        loader = make_loader(df, det.tokenizer, C.EVAL_BATCH_SIZE, shuffle=False)
        predict_loader(det.model, make_loader(df.head(64), det.tokenizer, 64, False), device,
                       use_amp_for(device))  # warm-up, not timed
        t0 = time.perf_counter()
        y, pred, prob, _ = predict_loader(det.model, loader, device, use_amp_for(device))
        seconds = time.perf_counter() - t0
    m = compute_metrics(y, pred, prob)
    m.update({"emails": int(len(df)), "total_sec": seconds,
              "ms_per_email": 1000 * seconds / len(df), "emails_per_sec": len(df) / seconds})
    m["_pred"] = pred
    return m


# -----------------------------------------------------------------------------
# run_paper_test()
# Runs the whole experiment: load -> remove seen emails -> sample 10k -> test
# both models (subject+body, body only, and the 2k validation set) -> save
# tables to results/paper_dataset/.
# -----------------------------------------------------------------------------
def run_paper_test(n: int = 10_000, verbose: bool = True, models: list[str] | None = None) -> dict:
    """Runs the whole experiment; returns {"table", "per_source", "info"} and saves results/paper_dataset/."""
    log = print if verbose else (lambda *a, **k: None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading the paper's nine corpora ...")
    full = load_paper_dataset()
    unseen, info = remove_seen(full)
    test = sample(unseen, n)
    info["test_emails"] = int(len(test))
    info["test_phishing"] = int(test.label.sum())
    info["test_legitimate"] = int((test.label == 0).sum())
    info["per_source"] = test.groupby("dataset_name")["label"].agg(["count", "sum"]).rename(
        columns={"count": "emails", "sum": "phishing"}).to_dict("index")
    log(json.dumps({k: v for k, v in info.items() if k != "per_source"}, indent=2))
    test.drop(columns=["key", "bkey"]).to_csv(OUT_DIR / "paper_test_10k.csv", index=False)

    val = pd.read_csv(VALIDATION_CSV)
    val = pd.DataFrame({"subject": "", "body": val["Email Text"].map(clean_text),
                        "label": (val["Email Type"] == "Phishing Email").astype(int)})
    val = val[val.body.str.len() >= 3].reset_index(drop=True)
    info["validation_set_emails"] = int(len(val))

    body_only = test.assign(subject="")
    device = get_device()
    rows, per_source = [], {}
    models = models or list(C.ALL_MODELS)
    for key in models:
        spec = C.ALL_MODELS[key]
        det = load_detector(key, device)
        for setting, df in [("subject + body", test), ("body only (paper setting)", body_only),
                            ("2k validation set (body only)", val)]:
            m = run(det, df, device)
            log(f"{spec['display_name']:28s} {setting:32s} acc {m['accuracy']:.4f}  "
                  f"F1 {m['f1']:.4f}  {m['total_sec']:.1f}s  ({m['ms_per_email']:.2f} ms/email)")
            if setting == "subject + body":
                t = test.assign(pred=m["_pred"])
                per_source[spec["display_name"]] = t.groupby("dataset_name").apply(
                    lambda g: (g.pred == g.label).mean()).round(4).to_dict()
            rows.append({"Model": spec["display_name"], "Test data": setting, "Emails": m["emails"],
                         "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
                         "F1": m["f1"], "ROC-AUC": m.get("roc_auc"),
                         "FN (missed phishing)": m["confusion_matrix"][1][0],
                         "FP (false alarms)": m["confusion_matrix"][0][1],
                         "Total time (s)": m["total_sec"], "ms / email": m["ms_per_email"],
                         "Emails / s": m["emails_per_sec"]})
        del det
        if device.type == "cuda":
            torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    per_source_df = pd.DataFrame(per_source)
    if set(models) != set(C.ALL_MODELS):
        # Only some models were run: keep the saved rows of the others.
        old = OUT_DIR / "results.csv"
        if old.exists():
            prev = pd.read_csv(old)
            table = pd.concat([prev[~prev["Model"].isin(table["Model"])], table], ignore_index=True)
        old_src = OUT_DIR / "accuracy_per_source.csv"
        if old_src.exists():
            prev = pd.read_csv(old_src, index_col=0)
            per_source_df = pd.concat([prev.drop(columns=per_source_df.columns, errors="ignore"),
                                       per_source_df], axis=1)
    order = [C.ALL_MODELS[k]["display_name"] for k in C.ALL_MODELS]
    table = table.sort_values("Model", key=lambda s: s.map(order.index), kind="stable").reset_index(drop=True)
    per_source_df = per_source_df[[c for c in order if c in per_source_df.columns]]
    per_source = per_source_df
    table.to_csv(OUT_DIR / "results.csv", index=False)
    per_source_df.to_csv(OUT_DIR / "accuracy_per_source.csv")
    info["gpu"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    info["paper_reported_bert_merged"] = PAPER_BERT
    with open(OUT_DIR / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    log(table.round(4).to_string(index=False))
    log(pd.DataFrame(per_source).to_string())
    return {"table": table, "per_source": pd.DataFrame(per_source), "info": info}


# -----------------------------------------------------------------------------
# main()
# Command line: python src/test_paper_dataset.py [--n 10000]
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--models", nargs="+", choices=list(C.ALL_MODELS), default=None,
                    help="only these models (the others' saved rows are kept)")
    a = ap.parse_args()
    run_paper_test(a.n, models=a.models)


if __name__ == "__main__":
    main()
