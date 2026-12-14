"""
Step 6: compare BERT, FNet and the baselines (CNN, DNN, logistic regression).
Run after evaluate.py for each model; every model that has test results is included.

    python src/compare.py

Outputs (results/comparison/):
    comparison.csv / comparison.md   quality + efficiency table
    metrics_bar.png                  accuracy / precision / recall / F1 side by side
    confusion_matrices.png           every model's confusion matrix
    efficiency.png                   parameters, training time, inference latency
    per_source_f1.csv                F1 per original corpus (TREC, Enron, ...)
    significance.json                McNemar test, BERT vs FNet: are their errors different?
    significance_pairs.csv           the same exact McNemar test for every pair of models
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
# One fixed colour per model (validated for colour-blind separation).
COLORS = {"bert": "#257de0", "fnet": "#f47230", "deberta": "#c2185b", "cnn": "#7f4fd1", "dnn": "#b5830b", "logreg": "#26a269"}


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
    models = [m for m in C.ALL_MODELS if (C.RESULTS_DIR / m / "test_metrics.json").exists()]
    if len(models) < 2:
        raise RuntimeError(f"Need test results for at least two models, found: {models}. "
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
            "Device": t.get("device", "-"),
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
    fig, ax = plt.subplots(figsize=(max(8, 2.4 * len(models)), 4.2))
    for i, r in table.iterrows():
        bars = ax.bar(x + i * w, [r[k] for k in keys], w * 0.92, label=r["Model"], color=COLORS.get(models[i]))
        ax.bar_label(bars, fmt="%.3f", fontsize=7 if len(models) > 2 else 8)
    lo = max(0.0, table[keys].min().min() - 0.05)
    ax.set_ylim(lo, 1.0); ax.set_xticks(x + w * (len(models) - 1) / 2, keys)
    ax.set_title("Test-set performance (phishing = positive class)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "metrics_bar.png", dpi=130); plt.close(fig)

    # --- confusion matrices -------------------------------------------------------------
    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 4))
    for ax, (m, (t, _, _)) in zip(np.atleast_1d(axes), data.items()):
        cm = np.array(t["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        names = [C.LABEL_NAMES[0], C.LABEL_NAMES[1]]
        ax.set_xticks([0, 1], names); ax.set_yticks([0, 1], names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(t["display_name"], fontsize=10)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=130); plt.close(fig)

    # --- efficiency -----------------------------------------------------------------------
    eff = ["Params (M)", "Avg epoch (min)", "Inference (ms/email)"]
    fig, axes = plt.subplots(1, 3, figsize=(max(12, 3.6 * len(models)), 3.8))
    for ax, k in zip(axes, eff):
        bars = ax.bar(table["Model"].str.split(" ").str[0], table[k].fillna(0),
                      color=[COLORS.get(m) for m in models])
        ax.bar_label(bars, fmt="%.2f"); ax.set_title(k)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Computational efficiency (lower is better; logistic regression runs on the CPU)")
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
    # mcnemar(): emails only model a gets right, only b gets right, and the exact p-value.
    def mcnemar(a, b):
        pa, pb = data[a][2], data[b][2]
        assert (pa["row"].values == pb["row"].values).all(), "test predictions are not aligned"
        ok_a = pa["pred"].values == pa["label"].values
        ok_b = pb["pred"].values == pb["label"].values
        only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        return only_a, only_b, float(p)

    a, b = ("bert", "fnet") if {"bert", "fnet"} <= set(models) else models[:2]
    only_a, only_b, p_value = mcnemar(a, b)
    sig = {"model_a": a, "model_b": b,
           f"{a}_correct_{b}_wrong": only_a, f"{b}_correct_{a}_wrong": only_b,
           "mcnemar_exact_p_value": p_value,
           "significant_at_0.05": bool(p_value < 0.05)}
    (OUT / "significance.json").write_text(json.dumps(sig, indent=2), encoding="utf-8")
    pair_rows = []
    for i, ma in enumerate(models):
        for mb in models[i + 1:]:
            oa, ob, p = mcnemar(ma, mb)
            pair_rows.append({"Model A": C.ALL_MODELS[ma]["display_name"],
                              "Model B": C.ALL_MODELS[mb]["display_name"],
                              "Only A correct": oa, "Only B correct": ob,
                              "McNemar p-value": p, "Significant (p<0.05)": p < 0.05})
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(OUT / "significance_pairs.csv", index=False)
    if verbose:
        print(json.dumps(sig, indent=2))
        print(f"\nSaved comparison to {OUT}")
    return {"table": table, "per_source_f1": per_source_df, "significance": sig,
            "significance_pairs": pairs_df}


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
