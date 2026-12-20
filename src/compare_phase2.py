"""
Phase 2 comparison: the models that check web addresses, web pages and web requests.

    python src/compare_phase2.py

Reads the test results written by evaluate.py for every task model
(results/<task>_<model>/...) and builds, in results/comparison_phase2/:

    task_metrics.csv / .md        every model on its own test set, plus how much email skill it kept
    significance_pairs.csv        exact McNemar test for every pair of models, per task
    realistic_rates.csv           how the URL and page models would behave when phishing is rare
    attack_rules_vs_models.csv    the 13 attack rules alone, each attack model, and rules OR model
    url_plus_page.csv             does reading the page help? URL model, page model and both together
    f1_by_task.png, email_kept.png, confusion_<task>.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from prepare_new_data import split_url  # noqa: E402
from url_attack_rules import check_url  # noqa: E402

OUT = C.RESULTS_DIR / "comparison_phase2"
MODELS = ["bert", "fnet", "deberta"]
NAMES = {"bert": "BERT", "fnet": "FNet", "deberta": "DeBERTa"}
COLORS = {"bert": "#257de0", "fnet": "#f47230", "deberta": "#c2185b"}   # same as the phase 1 report
TASKS = {"url": "Web address (URL)", "page": "Web page text", "sqli": "Web request attack (CSIC only)",
         "attack": "Web request attack (+ real parameters)"}
BASE_RATES = [0.0005, 0.005, 0.01, 0.05]   # share of phishing among all URLs a filter sees


# -----------------------------------------------------------------------------
# load(task, model)
# Returns (test metrics, email-test metrics, training summary, test predictions)
# for one task model, or None if it has not been evaluated yet.
# -----------------------------------------------------------------------------
def load(task, model):
    d = C.RESULTS_DIR / f"{task}_{model}"
    if not (d / "test_metrics.json").exists():
        return None
    rd = lambda n: json.loads((d / n).read_text(encoding="utf-8")) if (d / n).exists() else {}
    return rd("test_metrics.json"), rd("email_test_metrics.json"), rd("train_summary.json"), \
        pd.read_csv(d / "test_predictions.csv")


# -----------------------------------------------------------------------------
# mcnemar(a, b)
# Exact McNemar test on two 0/1 "was this prediction correct?" arrays:
# counts the items only A got right and only B got right, and tests whether
# that split could be a coin flip. Returns (only_a, only_b, p_value).
# -----------------------------------------------------------------------------
def mcnemar(a, b):
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return only_a, only_b, p


def scores(y, pred):
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "FN (missed)": int(((y == 1) & (pred == 0)).sum()), "FP (false alarms)": int(((y == 0) & (pred == 1)).sum())}


def to_markdown(df):
    cols = list(df.columns)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) and abs(v) < 1.5 else (
        f"{v:,.2f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# run_comparison()
# Builds every table and chart listed at the top of this file.
# -----------------------------------------------------------------------------
def run_comparison(verbose=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    data = {(t, m): load(t, m) for t in TASKS for m in MODELS}
    data = {k: v for k, v in data.items() if v is not None}
    tasks = [t for t in TASKS if any((t, m) in data for m in MODELS)]

    # --- 1. every model on its own test set ------------------------------------------
    rows = []
    for (t, m), (tm, em, tr, _) in data.items():
        cm = tm["confusion_matrix"]
        rows.append({"Task": TASKS[t], "Model": NAMES[m],
                     "Accuracy": tm["accuracy"], "Precision": tm["precision"], "Recall": tm["recall"],
                     "F1": tm["f1"], "Macro-F1": tm["f1_macro"], "ROC-AUC": tm.get("roc_auc", np.nan),
                     "FN (missed)": cm[1][0], "FP (false alarms)": cm[0][1], "Test rows": tm["test_rows"],
                     "Train rows": tr.get("train_rows"),
                     "Train time (min)": tr.get("total_train_time_sec", np.nan) / 60,
                     "Inference (ms/item)": tm["inference_ms_per_email"],
                     "Email accuracy after training": em.get("accuracy", np.nan)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "task_metrics.csv", index=False)
    (OUT / "task_metrics.md").write_text(to_markdown(table), encoding="utf-8")
    if verbose:
        print(table.drop(columns=["Train rows"]).to_string(index=False))

    # --- 2. McNemar per task -----------------------------------------------------------
    pairs = []
    for t in tasks:
        preds = {m: data[(t, m)][3] for m in MODELS if (t, m) in data}
        ms = list(preds)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = preds[ms[i]], preds[ms[j]]
                oa, ob, p = mcnemar((a["pred"] == a["label"]).astype(int).values,
                                    (b["pred"] == b["label"]).astype(int).values)
                pairs.append({"Task": TASKS[t], "Model A": NAMES[ms[i]], "Model B": NAMES[ms[j]],
                              "Only A correct": oa, "Only B correct": ob,
                              "McNemar p-value": p, "Significant (p<0.05)": p < 0.05})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT / "significance_pairs.csv", index=False)

    # --- 3. realistic phishing rates (URL and page) ------------------------------------
    # The test set is about 40% (URL) or 22% (page) phishing; real traffic has far
    # less. From each model's recall (TPR) and false-alarm rate (FPR) on the test set:
    #   precision at base rate r = TPR*r / (TPR*r + FPR*(1-r))
    real = []
    for (t, m), (tm, _, _, _) in data.items():
        if t not in ("url", "page"):
            continue
        (tn, fp), (fn, tp) = tm["confusion_matrix"]
        tpr, fpr = tp / (tp + fn), fp / (fp + tn)
        row = {"Task": TASKS[t], "Model": NAMES[m], "Recall (TPR)": tpr,
               "False alarms per 10,000 safe": fpr * 1e4}
        for r in BASE_RATES:
            row[f"Precision at {r:.2%} phishing"] = tpr * r / (tpr * r + fpr * (1 - r)) if tpr + fpr else np.nan
        real.append(row)
    pd.DataFrame(real).to_csv(OUT / "realistic_rates.csv", index=False)

    # --- 4. attack rules vs attack models ----------------------------------------------
    att = None
    if "sqli" in tasks or "attack" in tasks:
        test = pd.read_csv(C.DATA_DIR / "processed_sqli" / "test.csv", keep_default_na=False)
        rule = np.array([int(check_url(s.split(" ", 1)[-1], b)["is_attack"])
                         for s, b in zip(test["subject"], test["body"])])
        y = test["label"].values
        att = [{"Detector": "13 rules only", **scores(y, rule)}]
        for t, tag in [("sqli", "CSIC only"), ("attack", "+ real parameters")]:
            for m in MODELS:
                if (t, m) in data:
                    p = data[(t, m)][3]["pred"].values
                    att.append({"Detector": f"{NAMES[m]} ({tag})", **scores(y, p)})
                    att.append({"Detector": f"Rules OR {NAMES[m]} ({tag})", **scores(y, np.maximum(p, rule))})
        att = pd.DataFrame(att)
        att.to_csv(OUT / "attack_rules_vs_models.csv", index=False)

    # --- 5. URL + page: does reading the page help? -------------------------------------
    both = None
    if "url" in tasks and "page" in tasks:
        url_test = pd.read_csv(C.DATA_DIR / "processed_url" / "test.csv", keep_default_na=False)[["subject", "body"]]
        page_feat = pd.read_csv(C.DATA_DIR / "processed_page" / "test_features.csv", usecols=["url", "label"])
        page_feat[["subject", "body"]] = page_feat["url"].apply(lambda u: pd.Series(split_url(u)))
        both = []
        for m in MODELS:
            if ("url", m) not in data or ("page", m) not in data:
                continue
            u = pd.concat([url_test, data[("url", m)][3][["prob_phishing"]]], axis=1)
            u = u.drop_duplicates(["subject", "body"]).rename(columns={"prob_phishing": "p_url"})
            pg = page_feat.assign(p_page=data[("page", m)][3]["prob_phishing"].values)
            j = pg.merge(u, on=["subject", "body"], how="inner")
            y = j["label"].values
            pu, pp = (j["p_url"] >= 0.5).astype(int).values, (j["p_page"] >= 0.5).astype(int).values
            for name, pred in [("URL model only", pu), ("Page model only", pp),
                               ("Either says phishing", np.maximum(pu, pp)),
                               ("Both say phishing", np.minimum(pu, pp)),
                               ("Average of the two", ((j["p_url"] + j["p_page"]) / 2 >= 0.5).astype(int).values)]:
                both.append({"Model": NAMES[m], "Detector": name, "Pages": len(j), **scores(y, pred)})
        both = pd.DataFrame(both)
        both.to_csv(OUT / "url_plus_page.csv", index=False)

    # --- charts ------------------------------------------------------------------------
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e5e5", "axes.axisbelow": True})
    present = [m for m in MODELS if any((t, m) in data for t in tasks)]
    x = np.arange(len(tasks)); w = 0.8 / len(present)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for i, m in enumerate(present):
        vals = [data[(t, m)][0]["f1"] if (t, m) in data else np.nan for t in tasks]
        bars = ax.bar(x + i * w, vals, w * 0.9, label=NAMES[m], color=COLORS[m])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x + w * (len(present) - 1) / 2, [TASKS[t] for t in tasks])
    ax.set_ylim(max(0, table["F1"].min() - 0.08), 1.0); ax.set_ylabel("F1 (phishing / attack = positive)")
    ax.set_title("Each model on its own task's test set"); ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "f1_by_task.png", dpi=140); plt.close(fig)

    email_ref = {m: json.loads((C.RESULTS_DIR / m / "test_metrics.json").read_text())["accuracy"]
                 for m in present if (C.RESULTS_DIR / m / "test_metrics.json").exists()}
    groups = ["Original email model"] + [f"after {TASKS[t]}" for t in tasks]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(groups))
    for i, m in enumerate(present):
        vals = [email_ref.get(m, np.nan)] + [data[(t, m)][1].get("accuracy", np.nan) if (t, m) in data else np.nan
                                              for t in tasks]
        bars = ax.bar(x + i * w, vals, w * 0.9, label=NAMES[m], color=COLORS[m])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x + w * (len(present) - 1) / 2, groups, fontsize=9)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Accuracy on the 30,350 test emails")
    ax.set_title("Email skill kept after training on a web task (why emails keep their own models)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "email_kept.png", dpi=140); plt.close(fig)

    for t in tasks:
        ms = [m for m in MODELS if (t, m) in data]
        fig, axes = plt.subplots(1, len(ms), figsize=(3.8 * len(ms), 3.6))
        neg, pos = ("Normal", "Attack") if t in ("sqli", "attack") else ("Legitimate", "Phishing")
        for ax, m in zip(np.atleast_1d(axes), ms):
            cm = np.array(data[(t, m)][0]["confusion_matrix"])
            ax.imshow(cm, cmap="Blues"); ax.grid(False)
            ax.set_xticks([0, 1], [neg, pos]); ax.set_yticks([0, 1], [neg, pos])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(NAMES[m])
            for i in range(2):
                for k in range(2):
                    ax.text(k, i, f"{cm[i, k]:,}", ha="center", va="center",
                            color="white" if cm[i, k] > cm.max() / 2 else "black")
        fig.suptitle(TASKS[t]); fig.tight_layout()
        fig.savefig(OUT / f"confusion_{t}.png", dpi=140); plt.close(fig)

    if verbose:
        print("\n", pairs.to_string(index=False))
        print("\n", pd.DataFrame(real).round(4).to_string(index=False))
        if att is not None:
            print("\n", att.round(4).to_string(index=False))
        if both is not None:
            print("\n", both.round(4).to_string(index=False))
    return {"table": table, "pairs": pairs, "realistic": pd.DataFrame(real), "attack": att, "url_page": both}


if __name__ == "__main__":
    run_comparison()
