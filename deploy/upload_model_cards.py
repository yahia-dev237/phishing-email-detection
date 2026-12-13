"""Upload the description page (model card, README.md) of both Hugging Face model repos.

Only the card is uploaded; the model weights are not touched.

Usage (after `hf auth login` with a write token):
    .venv-gpu/Scripts/python.exe deploy/upload_model_cards.py
"""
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
- **Companion model:** [{other}](https://huggingface.co/{other}), trained with exactly the same data and settings.

## Results on the held-out test set (30,350 emails)

| Metric | {short} | {other_short} |
|---|---|---|
| Accuracy | {acc} | {o_acc} |
| Precision | {prec} | {o_prec} |
| Recall | {rec} | {o_rec} |
| F1 (phishing) | {f1} | {o_f1} |
| ROC-AUC | {auc} | {o_auc} |
| Missed phishing / false alarms | {fn} / {fp} | {o_fn} / {o_fp} |
| Parameters | {params} | {o_params} |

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
- **Settings (same for both models):** AdamW, learning rate 2e-5, weight decay 0.01, linear decay with 10% warm-up,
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
but significantly more accurate than FNet on the test set (McNemar exact test, p = 0.003).""",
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

TEST = {  # from results/*/test_metrics.json
    "bert": dict(acc="99.45%", prec="0.9955", rec="0.9930", f1="0.9942", auc="0.9998", fn=102, fp=66,
                 params="109.5 M", shift="77.4% (F1 0.766)"),
    "fnet": dict(acc="99.31%", prec="0.9935", rec="0.9922", f1="0.9928", auc="0.9996", fn=114, fp=95,
                 params="82.9 M", shift="83.2% (F1 0.822)"),
}
ARCH = {"bert": "bert", "fnet": "fnet"}
SHORT = {"bert": "BERT", "fnet": "FNet"}


def card(key: str) -> str:
    other = "fnet" if key == "bert" else "bert"
    info, oinfo = C.MODEL_REGISTRY[key], C.MODEL_REGISTRY[other]
    t, o = TEST[key], TEST[other]
    return HEADER.format(
        title=f"{SHORT[key]} fine-tuned for phishing email detection", base=info["checkpoint"], arch=ARCH[key],
        demo=DEMO, github=GITHUB, repo=info["hub_repo"], other=oinfo["hub_repo"],
        short=f"**{SHORT[key]} (this model)**", other_short=SHORT[other], about=ABOUT[key], shift=t["shift"],
        **{k: v for k, v in t.items() if k != "shift"},
        **{f"o_{k}": v for k, v in o.items() if k != "shift"},
    )


def main():
    api = HfApi()
    print("Signed in as:", api.whoami()["name"])
    for key, info in C.MODEL_REGISTRY.items():
        api.upload_file(repo_id=info["hub_repo"], path_in_repo="README.md", path_or_fileobj=card(key).encode(),
                        commit_message="Add model card")
        print("Done: https://huggingface.co/" + info["hub_repo"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--print":
        print(card(sys.argv[2] if len(sys.argv) > 2 else "fnet"))
    else:
        main()
