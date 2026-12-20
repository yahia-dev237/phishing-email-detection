"""
Attack detection on REAL website parameters.

    python src/attack_real_urls.py            # test every detector that exists
    python src/attack_real_urls.py --decide   # also print RETRAIN if a CSIC-only model is worse than the rules

The CSIC-only attack models (task sqli) learned requests to one fictional shop. This test
uses data/processed_attack/test_real.csv (built by prepare_new_data.py --task attack):
  * normal rows : the parameters of real web addresses from the official PhreshPhish TEST
                  split, none of them seen in training -> any "attack" is a FALSE ALARM
  * attack rows : the same parameters with one value replaced by a CSIC test payload
                  that never appears in training -> "attack" is a correct DETECTION
Detectors: the 13 rules, the CSIC-only models (sqli_<model>) and, once trained, the
models retrained with real parameters (attack_<model>).
Writes results/comparison_phase2/attack_real_params.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import PhishingDetector  # noqa: E402
from url_attack_rules import check_url  # noqa: E402

OUT = C.RESULTS_DIR / "comparison_phase2"
NAMES = {"bert": "BERT", "fnet": "FNet", "deberta": "DeBERTa"}


def summary(name, y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {"Detector": name,
            "Normal rows": int((y == 0).sum()), "False alarms": int(((y == 0) & (pred == 1)).sum()),
            "False-alarm rate": float(pred[y == 0].mean()),
            "Attack rows": int((y == 1).sum()), "Detected": int(((y == 1) & (pred == 1)).sum()),
            "Detection rate": float(pred[y == 1].mean()),
            "Accuracy": float((pred == y).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decide", action="store_true")
    args = ap.parse_args()
    test = pd.read_csv(C.DATA_DIR / "processed_attack" / "test_real.csv", keep_default_na=False)
    y = test["label"].values
    rule = [int(check_url(s.split(" ", 1)[-1], b)["is_attack"]) for s, b in zip(test["subject"], test["body"])]
    rows = [summary("13 rules", y, rule)]
    for task, label in [("sqli", "CSIC-only"), ("attack", "retrained with real parameters")]:
        for m in NAMES:
            if not (C.model_dir(m, task) / "best").exists():
                continue
            det = PhishingDetector(m, task=task)
            pred = [int(det.predict(s, b, kind="sqli")["is_phishing"]) for s, b in zip(test["subject"], test["body"])]
            rows.append(summary(f"{NAMES[m]} ({label})", y, pred))
            if task == "attack":
                rows.append(summary(f"Rules OR {NAMES[m]} ({label})", y, np.maximum(pred, rule)))
            del det
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "attack_real_params.csv", index=False)
    print(df.to_string(index=False))
    if args.decide:
        rules_fa = df.loc[0, "False-alarm rate"]
        csic = df[df["Detector"].str.contains("CSIC-only")]
        worse = (csic["False-alarm rate"] > rules_fa).any()
        print("DECISION:", "RETRAIN" if worse else "KEEP",
              f"(rules false-alarm rate {rules_fa:.4f}; CSIC-only models {csic['False-alarm rate'].round(4).tolist()})")


if __name__ == "__main__":
    main()
