"""Upload trained models to public Hugging Face model repos, so the hosted web app
(Streamlit Community Cloud) can download them. Only the weights and tokenizer are
uploaded here; the description pages come from deploy/upload_model_cards.py.

Usage (after `hf auth login` with a write token):
    .venv-gpu/Scripts/python.exe deploy/upload_models.py            # every model with a hub_repo
    .venv-gpu/Scripts/python.exe deploy/upload_models.py deberta    # only the named models
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402


def main(keys: list[str]):
    api = HfApi()
    print("Signed in as:", api.whoami()["name"])
    for key in keys:
        repo = C.MODEL_REGISTRY[key]["hub_repo"]
        api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(C.MODELS_DIR / key / "best"),
                          commit_message=f"Upload fine-tuned {key}")
        print("Done: https://huggingface.co/" + repo)


if __name__ == "__main__":
    main(sys.argv[1:] or [k for k, v in C.MODEL_REGISTRY.items() if v.get("hub_repo")])
