"""
Step 6: compare BERT with FNet (run after evaluate.py for both models).

    python src/compare.py

Outputs (results/comparison/):
    comparison.csv / comparison.md   quality + efficiency table
    metrics_bar.png                  accuracy / precision / recall / F1 side by side
    confusion_matrices.png           both confusion matrices
    efficiency.png                   parameters, training time, inference latency
    per_source_f1.csv                F1 per original corpus (TREC, Enron, ...)
    significance.json                McNemar test: are the two models' errors different?
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

OUT = C.RESULTS_DIR / "comparison"


# -----------------------------------------------------------------------------
# load()
# Reads one model's saved results: test metrics, training summary and the per-
# email test predictions.
# -----------------------------------------------------------------------------
def load(model):
    d = C.RESULTS_DIR / model
    test = json.loads((d / "test_metrics.json").read_text(encoding="utf-8"))
    train_path = d / "train_summary.json"
    train = json.loads(train_path.read_text(encoding="utf-8")) if train_path.exists() else {}
    preds = pd.read_csv(d / "test_predictions.csv")
    return test, train, preds


# -----------------------------------------------------------------------------
# to_markdown()
# Turns a table into Markdown text (for comparison.md) without needing extra
# libraries.
# -----------------------------------------------------------------------------
def to_markdown(df: pd.DataFrame) -> str:
    # fmt(): Format one cell: 4 decimals for numbers, "-" for missing values.
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "-"
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# run_comparison()
# Builds the BERT vs FNet comparison: summary table, bar chart of the metrics,
# both confusion matrices, efficiency charts, F1 per source corpus and the
# McNemar significance test. Everything is saved in results/comparison/.
# -----------------------------------------------------------------------------
def run_comparison(verbose: bool = True) -> dict:
    """Build the comparison table, charts and significance test.
    Returns {"table": DataFrame, "per_source_f1": DataFrame, "significance": dict}."""
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    models = [m for m in C.MODEL_REGISTRY if (C.RESULTS_DIR / m / "test_metrics.json").exists()]
    if len(models) < 2:
        raise RuntimeError(f"Need test results for both models, found: {models}. "
                           "Run evaluate.py first.")

    data = {m: load(m) for m in models}
    rows = []
    for m, (t, tr, _) in data.items():
        rows.append({
            "Model": t["display_name"],
            "Accuracy": t["accuracy"], "Precision": t["precision"], "Recall": t["recall"],
            "F1": t["f1"], "Macro-F1": t["f1_macro"], "ROC-AUC": t.get("roc_auc"),
            "Params (M)": tr.get("parameters", np.nan) / 1e6,
            "Train time (min)": tr.get("total_train_time_sec", np.nan) / 60,
            "Avg epoch (min)": tr.get("avg_epoch_time_sec", np.nan) / 60,
            "Peak GPU mem (MB)": tr.get("peak_gpu_memory_mb"),
            "Inference (ms/email)": t["inference_ms_per_email"],
            "Throughput (emails/s)": t["throughput_emails_per_sec"],
            "FN (missed phishing)": t["confusion_matrix"][1][0],
            "FP (false alarms)": t["confusion_matrix"][0][1],
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison.csv", index=False)
    (OUT / "comparison.md").write_text(to_markdown(table), encoding="utf-8")
    if verbose:
        print(table.to_string(index=False))

    # --- metric bars ------------------------------------------------------------------
    keys = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(keys))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, r in table.iterrows():
        bars = ax.bar(x + i * w, [r[k] for k in keys], w, label=r["Model"])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    lo = max(0.0, table[keys].min().min() - 0.05)
    ax.set_ylim(lo, 1.0); ax.set_xticks(x + w * (len(models) - 1) / 2, keys)
    ax.set_title("Test-set performance (phishing = positive class)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "metrics_bar.png", dpi=130); plt.close(fig)

    # --- confusion matrices -------------------------------------------------------------
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4))
    for ax, (m, (t, _, _)) in zip(np.atleast_1d(axes), data.items()):
        cm = np.array(t["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        names = [C.LABEL_NAMES[0], C.LABEL_NAMES[1]]
        ax.set_xticks([0, 1], names); ax.set_yticks([0, 1], names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(t["display_name"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=130); plt.close(fig)

    # --- efficiency -----------------------------------------------------------------------
    eff = ["Params (M)", "Avg epoch (min)", "Inference (ms/email)"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, k in zip(axes, eff):
        bars = ax.bar(table["Model"].str.split(" ").str[0], table[k],
                      color=["#4C72B0", "#DD8452"][: len(table)])
        ax.bar_label(bars, fmt="%.2f"); ax.set_title(k)
    fig.suptitle("Computational efficiency (lower is better)")
    fig.tight_layout(); fig.savefig(OUT / "efficiency.png", dpi=130); plt.close(fig)

    # --- per-source F1 ------------------------------------------------------------------
    per_source = {}
    for m, (t, _, p) in data.items():
        per_source[t["display_name"]] = {
            src: f1_score(g["label"], g["pred"], zero_division=0)
            for src, g in p.groupby("dataset_name")}
    per_source_df = pd.DataFrame(per_source)
    per_source_df.to_csv(OUT / "per_source_f1.csv")

    # --- McNemar significance test (exact, on the disagreements) ---------------------------
    a, b = models[:2]
    pa, pb = data[a][2], data[b][2]
    ok_a = pa["pred"].values == pa["label"].values
    ok_b = pb["pred"].values == pb["label"].values
    only_a = int((ok_a & ~ok_b).sum())
    only_b = int((~ok_a & ok_b).sum())
    p_value = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    sig = {"model_a": a, "model_b": b,
           f"{a}_correct_{b}_wrong": only_a, f"{b}_correct_{a}_wrong": only_b,
           "mcnemar_exact_p_value": p_value,
           "significant_at_0.05": bool(p_value < 0.05)}
    (OUT / "significance.json").write_text(json.dumps(sig, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(sig, indent=2))
        print(f"\nSaved comparison to {OUT}")
    return {"table": table, "per_source_f1": per_source_df, "significance": sig}


# -----------------------------------------------------------------------------
# main()
# Command line: python src/compare.py (run after evaluate.py for both models).
# -----------------------------------------------------------------------------
def main():
    import matplotlib
    matplotlib.use("Agg")
    try:
        run_comparison()
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
