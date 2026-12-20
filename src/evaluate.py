"""
Step 5: evaluate a trained model on the independent, LABELLED test set.

    python src/evaluate.py --model bert
    python src/evaluate.py --model fnet
    python src/evaluate.py --model cnn       (also: dnn, logreg - see src/baselines.py)

Outputs (results/<model>/):
    test_metrics.json        accuracy, precision, recall, F1 (phishing = positive), ROC-AUC,
                             confusion matrix, per-class report, inference speed
    confusion_matrix.png
    test_predictions.csv     per-email prediction + probability (used by compare.py)
    misclassified.csv        false positives / false negatives for error analysis
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import (compute_metrics, get_device, load_split,  # noqa: E402
                    make_loader, predict_loader, use_amp_for)


# -----------------------------------------------------------------------------
# plot_confusion()
# Draws a 2x2 confusion matrix (actual vs predicted, with counts) and saves it
# as a PNG.
# -----------------------------------------------------------------------------
def plot_confusion(cm, title, out_path):
    import matplotlib.pyplot as plt

    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    names = [C.LABEL_NAMES[0], C.LABEL_NAMES[1]]
    ax.set_xticks([0, 1], names); ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# -----------------------------------------------------------------------------
# evaluate_model()
# Tests one trained model on the labelled test set: predicts every email,
# computes the metrics and the speed, and saves test_metrics.json, the
# confusion-matrix picture, every prediction (test_predictions.csv) and the
# wrongly classified emails (misclassified.csv).
# -----------------------------------------------------------------------------
def evaluate_model(model_key: str, max_test: int | None = None, verbose: bool = True,
                   test_set: str = "task") -> dict:
    """Evaluate models/<model>/best on the labelled test set; returns the metrics dict."""
    import time
    from baselines import load_detector

    device = get_device()
    spec = C.ALL_MODELS[model_key]
    det = load_detector(model_key, device)
    device = det.device                      # logistic regression runs on the CPU
    use_amp = use_amp_for(device)
    if test_set == "email":   # url/page/sqli models: how much email skill did they keep?
        test_df = pd.read_csv(C.DATA_DIR / "processed" / "test.csv", keep_default_na=False)
        test_df["kind"] = "email"
        if max_test:
            test_df = test_df.sample(n=min(max_test, len(test_df)), random_state=C.SEED).reset_index(drop=True)
    else:
        test_df = load_split("test", max_test)
    tag = "email_" if test_set == "email" else ""

    if hasattr(det, "predict_df"):           # logistic regression: whole table at once
        start = time.perf_counter()
        pred, prob = det.predict_df(test_df)
        seconds = time.perf_counter() - start
        y = test_df["label"].values
    else:                                    # BERT, FNet, CNN, DNN: same batched loop
        loader = make_loader(test_df, det.tokenizer, C.EVAL_BATCH_SIZE, shuffle=False)
        y, pred, prob, seconds = predict_loader(det.model, loader, device, use_amp)
    metrics = compute_metrics(y, pred, prob)
    metrics.update({
        "model": model_key,
        "display_name": spec["display_name"],
        "test_rows": int(len(test_df)),
        "device": str(device),
        "inference_total_sec": seconds,
        "inference_ms_per_email": 1000 * seconds / len(test_df),
        "throughput_emails_per_sec": len(test_df) / seconds,
    })

    res_dir = C.results_dir(model_key)
    res_dir.mkdir(parents=True, exist_ok=True)
    metrics["test_set"] = "email test set" if test_set == "email" else f"{C.TASK} test set"
    with open(res_dir / f"{tag}test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    plot_confusion(metrics["confusion_matrix"], spec["display_name"], res_dir / f"{tag}confusion_matrix.png")

    out = test_df.copy()
    out["pred"] = pred
    out["prob_phishing"] = prob
    out[["label", "pred", "prob_phishing", "dataset_name"]].to_csv(
        res_dir / f"{tag}test_predictions.csv", index_label="row")
    wrong = out[out["label"] != out["pred"]].copy()
    wrong["error_type"] = np.where(wrong["label"] == 1, "false_negative (missed phishing)",
                                   "false_positive (legit flagged)")
    wrong["body"] = wrong["body"].str.slice(0, 500)
    wrong.to_csv(res_dir / f"{tag}misclassified.csv", index=False)

    if verbose:
        print(metrics["report"])
        print(json.dumps({k: v for k, v in metrics.items() if k != "report"}, indent=2))
    del det
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()
    return metrics


# -----------------------------------------------------------------------------
# main()
# Command line: python src/evaluate.py --model bert|fnet
# -----------------------------------------------------------------------------
def main():
    import matplotlib
    matplotlib.use("Agg")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(C.ALL_MODELS))
    ap.add_argument("--max_test", type=int, default=None, help="limit test rows (debug only)")
    ap.add_argument("--test_set", default="task", choices=["task", "email"],
                    help="email = test a url/page/sqli model on the email test set")
    args = ap.parse_args()
    evaluate_model(args.model, args.max_test, test_set=args.test_set)


if __name__ == "__main__":
    main()
