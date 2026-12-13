"""
Step 1-3 of the project: dataset collection, preprocessing and splitting.

    python src/data_prep.py                       # full dataset
    python src/data_prep.py --max_samples 40000   # stratified subset (faster training)

What it does
1. Downloads the "Phishing Email Curated Datasets" CSV files from Zenodo
   (record 8339691, CC-BY-4.0, Champa et al. 2024).
2. Pools every corpus into one table and records its source in `dataset_name`
   (deduplicating across corpora avoids the same email landing in train AND test).
3. Cleans the text: HTML entities/tags, control characters, whitespace.
   URLs, e-mail addresses and "suspicious" phrases are deliberately KEPT,
   because they are strong phishing signals.
4. Handles missing values: missing subject -> "", missing/empty body -> dropped.
5. Removes duplicates (exact and normalised) and drops texts that appear with
   contradicting labels.
6. Stratified 70 / 15 / 15 split on (label, source corpus).
7. Saves train.csv / val.csv / test.csv and a JSON data report.
"""
import argparse
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

MAX_BODY_CHARS = 20_000  # models only read the first ~256 tokens anyway

_TAG_RE = re.compile(r"<[^>]{1,500}>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


# -----------------------------------------------------------------------------
# clean_text()
# Cleans one text field (subject or body): decodes HTML entities (&amp; -> &),
# removes HTML tags but keeps the visible text, removes invisible control
# characters, squeezes repeated whitespace and cuts very long texts. URLs,
# e-mail addresses and wording are KEPT because they are phishing clues. A
# missing value becomes "".
# -----------------------------------------------------------------------------
def clean_text(text) -> str:
    """Light cleaning that keeps phishing signals (URLs, addresses, punctuation)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text)
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)  # strip HTML markup, keep the visible text
    text = _CTRL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text[:MAX_BODY_CHARS]


# -----------------------------------------------------------------------------
# dedup_key()
# Makes a fingerprint for finding duplicates: subject + body in lower case with
# everything except letters and digits removed, then hashed (MD5). Emails that
# differ only in spacing, punctuation or capitals get the same fingerprint.
# -----------------------------------------------------------------------------
def dedup_key(subject: str, body: str) -> str:
    """Normalised fingerprint: lower-case, alphanumerics only."""
    norm = _NON_ALNUM_RE.sub("", (subject + " " + body).lower())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


# -----------------------------------------------------------------------------
# download_raw()
# Downloads the nine Zenodo CSV files (only the first time; later runs reuse
# data/raw/), reads subject, body and label from each, and stacks them into one
# table that remembers which corpus every email came from.
# -----------------------------------------------------------------------------
def download_raw() -> pd.DataFrame:
    """Download the selected Zenodo CSV files (cached in data/raw/) and pool them."""
    import urllib.request

    raw = C.RAW_DIR / f"zenodo_{C.ZENODO_RECORD}"
    raw.mkdir(parents=True, exist_ok=True)
    frames = []
    for fname in C.DATASET_FILES:
        path = raw / fname
        if not path.exists():
            url = f"https://zenodo.org/api/records/{C.ZENODO_RECORD}/files/{fname}/content"
            print(f"  downloading {fname} ...")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
        df = pd.read_csv(path, usecols=["subject", "body", "label"], dtype={"subject": str, "body": str})
        df = df.rename(columns={"body": "text"})
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df["dataset_name"] = fname.removesuffix(".csv")
        print(f"  loaded {fname}: {len(df):,} rows "
              f"(legit {int((df.label == 0).sum()):,} / phishing {int((df.label == 1).sum()):,})")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# -----------------------------------------------------------------------------
# preprocess()
# The cleaning pipeline: 1) keep only labels 0/1, 2) clean subject and body, 3)
# drop emails with an empty or broken body, 4) drop texts that appear with both
# labels, 5) drop duplicates. The number of rows each step removed is written
# into `report`.
# -----------------------------------------------------------------------------
def preprocess(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    report["rows_raw"] = int(len(df))
    report["missing_raw"] = {c: int(df[c].isna().sum()) for c in ["subject", "text", "label"]}

    # --- labels -------------------------------------------------------------
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)

    # --- cleaning + missing values -------------------------------------------
    df["subject"] = df["subject"].map(clean_text)  # missing subject -> ""
    df["body"] = df["text"].map(clean_text)
    df = df.drop(columns=["text"])
    before = len(df)
    df = df[df["body"].str.len() >= 3]  # missing / empty / corrupted bodies
    report["dropped_empty_body"] = int(before - len(df))

    # --- duplicates ------------------------------------------------------------
    df["dedup_key"] = [dedup_key(s, b) for s, b in zip(df["subject"], df["body"])]
    conflicting = df.groupby("dedup_key")["label"].nunique()
    conflicting = conflicting[conflicting > 1].index
    report["dropped_conflicting_label_rows"] = int(df["dedup_key"].isin(conflicting).sum())
    df = df[~df["dedup_key"].isin(conflicting)]

    before = len(df)
    df = df.drop_duplicates(subset="dedup_key", keep="first")
    report["dropped_duplicates"] = int(before - len(df))

    df["dataset_name"] = df["dataset_name"].fillna("unknown")
    report["rows_clean"] = int(len(df))
    return df.reset_index(drop=True)


# -----------------------------------------------------------------------------
# stratified_subsample()
# Optional: keeps a smaller sample of n emails with the same mix of labels and
# source corpora (for slow computers).
# -----------------------------------------------------------------------------
def stratified_subsample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if n >= len(df):
        return df
    strata = df["label"].astype(str) + "_" + df["dataset_name"]
    sub, _ = train_test_split(df, train_size=n, stratify=strata, random_state=C.SEED)
    return sub.reset_index(drop=True)


# -----------------------------------------------------------------------------
# split()
# Splits the clean data 70 / 15 / 15 into train, validation and test sets.
# Stratified on label + source corpus, so every set has the same mix of
# phishing/legitimate emails and of corpora. The fixed seed gives the same
# split every time.
# -----------------------------------------------------------------------------
def split(df: pd.DataFrame):
    strata = df["label"].astype(str) + "_" + df["dataset_name"]
    train, temp = train_test_split(
        df, test_size=C.VAL_FRAC + C.TEST_FRAC, stratify=strata, random_state=C.SEED
    )
    temp_strata = temp["label"].astype(str) + "_" + temp["dataset_name"]
    rel_test = C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC)
    val, test = train_test_split(
        temp, test_size=rel_test, stratify=temp_strata, random_state=C.SEED
    )
    return train, val, test


# -----------------------------------------------------------------------------
# describe()
# Small summary of one split (emails, legitimate, phishing, emails per corpus)
# for the data report.
# -----------------------------------------------------------------------------
def describe(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "legitimate": int((df["label"] == 0).sum()),
        "phishing": int((df["label"] == 1).sum()),
        "by_source": {k: int(v) for k, v in df["dataset_name"].value_counts().items()},
    }


# -----------------------------------------------------------------------------
# prepare()
# Runs the whole data step: download -> clean -> (optional subsample) -> split
# -> check that no email is in two splits -> save train/val/test CSVs and
# data_report.json.
# -----------------------------------------------------------------------------
def prepare(max_samples: int | None = None, verbose: bool = True) -> dict:
    """Download, clean, deduplicate and split; returns the data report."""
    report = {"source": C.ZENODO_URL, "files": C.DATASET_FILES}
    print("Downloading dataset ...")
    df = download_raw()
    print("Cleaning, handling missing values, removing duplicates ...")
    df = preprocess(df, report)
    if max_samples:
        df = stratified_subsample(df, max_samples)
        report["subsampled_to"] = int(len(df))

    train, val, test = split(df)
    # Sanity check: no fingerprint may appear in two splits (no leakage).
    keys = [set(x["dedup_key"]) for x in (train, val, test)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]), "leakage!"

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["subject", "body", "label", "dataset_name"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[cols].to_csv(C.PROCESSED_DIR / f"{name}.csv", index=False, encoding="utf-8")
        report[name] = describe(part)

    report["split_fractions"] = {"train": C.TRAIN_FRAC, "val": C.VAL_FRAC, "test": C.TEST_FRAC}
    with open(C.PROCESSED_DIR / "data_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if verbose:
        print(json.dumps(report, indent=2))
    print(f"\nSaved splits to {C.PROCESSED_DIR}")
    return report


# -----------------------------------------------------------------------------
# main()
# Command line: python src/data_prep.py [--max_samples N]
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max_samples", type=int, default=None,
                    help="Optional stratified subset size (after cleaning) for limited hardware.")
    prepare(ap.parse_args().max_samples)


if __name__ == "__main__":
    main()
