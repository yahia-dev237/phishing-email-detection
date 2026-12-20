"""
Tests the one-model-for-everything experiment (models/web_<model>) on each kind of
test row separately (URLs, pages, attack requests, emails), so it can be compared
with the separate url / page / sqli models and the original email model.

usage: python src/evaluate_web.py --model bert
Result: results/web_<model>/per_kind_test_metrics.json
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from pilot_multitask import evaluate_per_kind  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert", choices=list(C.MODEL_REGISTRY))
    args = ap.parse_args()
    test = pd.read_csv(C.DATA_DIR / "processed_web" / "test.csv", keep_default_na=False)
    email = pd.read_csv(C.DATA_DIR / "processed" / "test.csv", keep_default_na=False).assign(kind="email")
    test = pd.concat([test, email[test.columns]], ignore_index=True)
    res = evaluate_per_kind(C.model_dir(args.model, "web") / "best", test)
    out = C.results_dir(args.model, "web")
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_kind_test_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print({k: round(v["accuracy"], 4) for k, v in res.items()})
