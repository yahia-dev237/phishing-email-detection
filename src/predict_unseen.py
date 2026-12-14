"""
Step 7: practical testing on NEW, UNLABELLED emails.

    python src/predict_unseen.py                         # data/unseen/unseen_emails.csv
    python src/predict_unseen.py --csv my_emails.csv     # columns: subject, body

These emails were written for this project (fictional brands, example.com-style
domains, no real credentials). They have NO labels, so they are used only to
demonstrate predictions - they are never used to compute the reported metrics.
Both models classify each email so their behaviour can be compared side by side.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from baselines import load_detector  # noqa: E402
from common import get_device  # noqa: E402


DEFAULT_CSV = C.DATA_DIR / "unseen" / "unseen_emails.csv"


# -----------------------------------------------------------------------------
# predict_emails()
# Classifies every email in the CSV with every trained model, adds each model's
# prediction and phishing probability plus whether the two models agree, and
# saves results/unseen_predictions.csv.
# -----------------------------------------------------------------------------
def predict_emails(csv=DEFAULT_CSV, verbose: bool = True) -> pd.DataFrame:
    """Classify every email in `csv` (columns subject, body) with every trained model."""
    emails = pd.read_csv(csv, keep_default_na=False)
    device = get_device()
    out = emails.copy()
    for key in C.ALL_MODELS:
        try:
            det = load_detector(key, device)
        except FileNotFoundError as e:
            print(f"[skip] {e}")
            continue
        res = [det.predict(s, b) for s, b in zip(emails["subject"], emails["body"])]
        out[f"{key}_prediction"] = [r["classification"] for r in res]
        out[f"{key}_p_phishing"] = [round(r["prob_phishing"], 4) for r in res]

    pred_cols = [c for c in out.columns if c.endswith("_prediction")]
    if {"bert_prediction", "fnet_prediction"} <= set(pred_cols):
        out["models_agree"] = out["bert_prediction"] == out["fnet_prediction"]   # BERT vs FNet
    if len(pred_cols) > 2:
        out["all_models_agree"] = out[pred_cols].nunique(axis=1) == 1

    dest = C.RESULTS_DIR / "unseen_predictions.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.drop(columns=["body"]).to_csv(dest, index=False)
    if verbose:
        with pd.option_context("display.max_colwidth", 45, "display.width", 200):
            print(out.drop(columns=["body"]).to_string(index=False))
        print(f"\nSaved to {dest}")
    return out


# -----------------------------------------------------------------------------
# main()
# Command line: python src/predict_unseen.py [--csv file.csv]
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    predict_emails(ap.parse_args().csv)


if __name__ == "__main__":
    main()
