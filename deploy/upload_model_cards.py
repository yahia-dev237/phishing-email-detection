"""Upload the description page (model card, README.md) of the Hugging Face model repos
(BERT, FNet and DeBERTa). Every number is read from the latest results files.

Only the card is uploaded; the model weights are not touched.

Usage (after `hf auth login` with a write token):
    .venv-gpu/Scripts/python.exe deploy/upload_model_cards.py
"""
import csv
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

GITHUB = "https://github.com/yahia-dev237/phishing-email-detection"
DEMO = "https://phishing-bert-vs-fnet.streamlit.app/"

HEADER = """---
license: apache-2.0
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: {base}
tags:
- phishing-detection
- email-classification
- {arch}
metrics:
- accuracy
- f1
---

# {title}

[`{base}`](https://huggingface.co/{base}) fine-tuned to classify an email as
**Legitimate (0)** or **Phishing (1)** from its subject and body.

- **Live demo:** {demo}
- **Code, notebooks, report and paper:** {github}
- **Companion models:** {others}, trained with exactly the same data, split and settings.

## Results on the held-out test set (30,350 emails)

{table}

{about}

## How to use

The input is a sentence pair: the subject, then the body, cut or padded to 256 tokens.

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

subject = "Urgent: your account has been suspended"
body = "Verify your identity within 24 hours here: http://secure-verify.example-login.net"
enc = tok(subject or "(no subject)", body, truncation="only_second", max_length=256,
          padding="max_length", return_tensors="pt")
if model.config.model_type == "fnet":
    enc.pop("attention_mask", None)  # FNet has no attention mask
with torch.no_grad():
    p = torch.softmax(model(**enc).logits, dim=-1)[0]
print({{"legitimate": float(p[0]), "phishing": float(p[1])}})
```

## Training

- **Data:** [Phishing Email Curated Datasets](https://zenodo.org/records/8339691) (Champa, CC-BY-4.0): nine public corpora
  (TREC-05/06/07, CEAS-08, Enron, Ling-Spam, Nazario, Nigerian Fraud, SpamAssassin). 208,704 rows were cleaned to
  202,332 emails (HTML stripped, duplicates and conflicting labels removed) and split 70/15/15, stratified:
  141,632 train, 30,350 validation, 30,350 test.
- **Settings (same for all three Transformers):** AdamW, learning rate 2e-5, weight decay 0.01, linear decay with 10% warm-up,
  batch 16, 3 epochs, gradient clipping 1.0, fp16 mixed precision, seed 42, best checkpoint by validation F1.
- **Hardware:** AMD Radeon RX 9060 XT (16 GB), PyTorch 2.11 (ROCm), Transformers 5.27.

## Limitations

- Label 1 covers phishing **and** other spam, following the source dataset.
- Most training emails are from about 1998-2008. On a newer, partly machine-generated set of 2,000 emails
  (Miltchev et al., 2024), accuracy drops to {shift}.
- English only; inputs longer than 256 tokens are cut; sender, headers, attachments and URL reputation are not used.
- A classifier like this is one signal among several, not a guarantee. Do not rely on it alone.

## Authors

Yahia Mahrous Mohammed Ahmed and Mohammed Nashaat Safwat Abdelmegeed, Computer and Communication Engineering (CCE),
Alexandria National University (ANU). Supervised by Dr. Fatma Hossam.
"""

ABOUT = {
    "bert": """## About this model

BERT mixes the words of an email with learned multi-head **self-attention** (12 layers, 12 heads). It was slightly
but significantly more accurate than FNet on the test set (McNemar exact test, p = 0.003); the difference to
DeBERTa-v3-xsmall is not significant (p = 0.45).""",
    "fnet": """## About this model

FNet replaces BERT's self-attention with a **fixed 2-D Fourier transform** that has no trainable weights, so it is
24% smaller than BERT and needed 14% less GPU memory in training, with nearly the same accuracy.

**How the Fourier step is computed.** The weights in this repository are the same whichever way the Fourier transform
is computed. Loaded with plain `transformers`, the model uses the FFT. The project code
(`src/common.py`, setting `FNET_FOURIER = "auto"`) picks the faster method on each run:

- on a GPU with inputs up to 512 tokens: the transform written as **16-bit matrix multiplications**
  (identical predictions on all 30,350 test emails, about 12% faster inference);
- on a CPU, or for longer inputs: the **FFT**.

In length-scaling tests (architecture only), FNet trained 1.4x faster than BERT at 512 tokens and 2.6x faster at
2,048 tokens, and ran at 4,096 tokens in 7 GB, where BERT does not fit in 16 GB of GPU memory. Note that this
fine-tuned model itself reads at most 512 tokens.""",
}

ABOUT["deberta"] = """## About this model

DeBERTa-v3-xsmall (He et al., ICLR 2023) is a small, recent Transformer: 12 layers of width 384 with
**disentangled attention** (word content and position are attended separately) and ELECTRA-style pre-training.
It has 22 M parameters in its layers plus 49 M in its 128k-word vocabulary. Fine-tuned with exactly the same
script and settings as BERT and FNet, it is as accurate as BERT on the test set (McNemar exact test, p = 0.45, not
significant) while training 12% faster, using a third less GPU memory and predicting about 1.8 times as fast.
It makes the fewest false alarms of the three, but on a newer, partly machine-generated email set it was the most
cautious model: at the 50% threshold it flagged no safe email but missed 59% of the phishing (ROC-AUC 0.94), so a
lower threshold is advisable on new kinds of email."""

ARCH = {"bert": "bert", "fnet": "fnet", "deberta": "deberta-v2"}
SHORT = {"bert": "BERT", "fnet": "FNet", "deberta": "DeBERTa-v3-xsmall"}
KEYS = [k for k in ("bert", "fnet", "deberta") if C.MODEL_REGISTRY.get(k, {}).get("hub_repo")]


def read_results(key: str) -> dict:
    """Latest test-set numbers of one model, from results/<key>/ and results/paper_dataset/."""
    m = json.loads((C.RESULTS_DIR / key / "test_metrics.json").read_text())
    tr = json.loads((C.RESULTS_DIR / key / "train_summary.json").read_text())
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    shift = "n/a"
    with open(C.RESULTS_DIR / "paper_dataset" / "results.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Model"] == C.MODEL_REGISTRY[key]["display_name"] and row["Test data"].startswith("2k"):
                shift = f"{100 * float(row['Accuracy']):.1f}% (F1 {float(row['F1']):.3f})"
    return dict(acc=f"{100 * m['accuracy']:.2f}%", prec=f"{m['precision']:.4f}", rec=f"{m['recall']:.4f}",
                f1=f"{m['f1']:.4f}", auc=f"{m['roc_auc']:.4f}", fn=fn, fp=fp,
                params=f"{tr['parameters'] / 1e6:.1f} M", ms=f"{m['inference_ms_per_email']:.2f} ms",
                train=f"{tr['total_train_time_sec'] / 60:.0f} min", shift=shift)


def results_table(key: str) -> str:
    cols = [key] + [k for k in KEYS if k != key]
    r = {k: read_results(k) for k in cols}
    head = "| Metric | " + " | ".join(f"**{SHORT[k]} (this model)**" if k == key else SHORT[k] for k in cols) + " |"
    rows = [("Accuracy", "acc"), ("Precision", "prec"), ("Recall", "rec"), ("F1 (phishing)", "f1"),
            ("ROC-AUC", "auc"), ("Missed phishing", "fn"), ("False alarms", "fp"), ("Parameters", "params"),
            ("Training time (3 epochs, GPU)", "train"), ("Prediction time per email (GPU)", "ms")]
    lines = [head, "|---" * (len(cols) + 1) + "|"]
    lines += ["| " + name + " | " + " | ".join(str(r[k][f]) for k in cols) + " |" for name, f in rows]
    return "\n".join(lines)


def card(key: str) -> str:
    info = C.MODEL_REGISTRY[key]
    others = ", ".join(f"[{C.MODEL_REGISTRY[k]['hub_repo']}](https://huggingface.co/{C.MODEL_REGISTRY[k]['hub_repo']})"
                       for k in KEYS if k != key)
    return HEADER.format(
        title=f"{SHORT[key]} fine-tuned for phishing email detection", base=info["checkpoint"], arch=ARCH[key],
        demo=DEMO, github=GITHUB, repo=info["hub_repo"], others=others, table=results_table(key),
        about=ABOUT[key], shift=read_results(key)["shift"],
    )


def main():
    api = HfApi()
    print("Signed in as:", api.whoami()["name"])
    for key in KEYS:
        info = C.MODEL_REGISTRY[key]
        api.upload_file(repo_id=info["hub_repo"], path_in_repo="README.md", path_or_fileobj=card(key).encode(),
                        commit_message="Add model card")
        print("Done: https://huggingface.co/" + info["hub_repo"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--print":
        print(card(sys.argv[2] if len(sys.argv) > 2 else "fnet"))
    else:
        main()
