"""Upload the two trained models to public Hugging Face model repos, so the
hosted web app (Streamlit Community Cloud) can download them.

Usage (after `hf auth login` with a write token):
    .venv-gpu/Scripts/python.exe deploy/upload_models.py
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

CARD = """---
license: apache-2.0
language: en
pipeline_tag: text-classification
base_model: {base}
datasets:
- zenodo-8339691
tags:
- phishing-detection
- email
---

# {name} fine-tuned for phishing email detection

`{base}` fine-tuned to classify an email (subject + body, as a sentence pair, 256 tokens)
as **Legitimate (0)** or **Phishing (1)**.

- Training data: 141,632 emails from the [Phishing Email Curated Datasets](https://zenodo.org/records/8339691) (CC-BY-4.0).
- Test set (30,350 emails): accuracy {acc}, F1 {f1}.
- Most training emails date from 1998-2008; newer styles of phishing can be missed.

University project (Computer and Communication Engineering, Alexandria National University):
BERT vs FNet for phishing detection. Code and web app: see the project's GitHub repository.
"""

STATS = {"bert": ("0.9945", "0.9942"), "fnet": ("0.9931", "0.9928")}


def main():
    api = HfApi()
    print("Signed in as:", api.whoami()["name"])
    for key, info in C.MODEL_REGISTRY.items():
        repo = info["hub_repo"]
        api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(C.MODELS_DIR / key / "best"),
                          commit_message=f"Upload fine-tuned {key}")
        acc, f1 = STATS[key]
        api.upload_file(repo_id=repo, path_in_repo="README.md",
                        path_or_fileobj=CARD.format(name=info["display_name"], base=info["checkpoint"],
                                                    acc=acc, f1=f1).encode(),
                        commit_message="Add model card")
        print("Done: https://huggingface.co/" + repo)


if __name__ == "__main__":
    main()
