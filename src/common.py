"""
Shared building blocks used by training, evaluation, prediction and the web app.

Key idea - the email is fed to the encoder as a SENTENCE PAIR:

    [CLS] <subject tokens> [SEP] <body tokens> [SEP] [PAD] ... [PAD]
     seg 0   seg 0           seg 0  seg 1       seg 1

* Tokenisation  : WordPiece (BERT) / SentencePiece (FNet) splits text into sub-words.
* Embeddings    : token + position + segment (token_type) embeddings are summed.
* Token mixing  : BERT uses multi-head SELF-ATTENTION;
                  FNet replaces it with a parameter-free 2-D Fourier transform
                  Y = Re(FFT_seq(FFT_hidden(X))).
* Classifier    : the final [CLS] vector -> pooler -> Linear(hidden, 2) -> softmax.
"""
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


# -----------------------------------------------------------------------------
# get_device()
# Chooses where the model runs: the GPU if PyTorch can see one (NVIDIA CUDA and
# AMD ROCm both show up as "cuda"), Apple's MPS on a Mac, otherwise the CPU.
# -----------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():  # NVIDIA CUDA or AMD ROCm builds of PyTorch
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# -----------------------------------------------------------------------------
# set_seed()
# Fixes every random number generator (Python, NumPy, PyTorch, GPU) to the same
# seed, so data shuffling and the new classifier weights are identical every
# run and the results can be reproduced.
# -----------------------------------------------------------------------------
def set_seed(seed: int = C.SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------------------------------------------------------
# load_split()
# Reads one prepared split ("train", "val" or "test") from data/processed/.
# `limit` keeps only a random subset of that many emails (used for quick
# tests).
# -----------------------------------------------------------------------------
def load_split(name: str, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(C.PROCESSED_DIR / f"{name}.csv", keep_default_na=False)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=C.SEED).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# class EmailDataset
# PyTorch Dataset holding a table of emails. It hands out one email at a time
# as {subject, body, label}; the DataLoader then groups emails into batches.
# -----------------------------------------------------------------------------
class EmailDataset(Dataset):
    # __init__(): Store the columns as plain lists. Labels are optional so
    # unlabelled emails work too.
    def __init__(self, df: pd.DataFrame):
        self.subjects = df["subject"].astype(str).tolist()
        self.bodies = df["body"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist() if "label" in df else None

    # __len__(): Number of emails in the dataset.
    def __len__(self):
        return len(self.bodies)

    # __getitem__(): Return email number i as a dictionary.
    def __getitem__(self, i):
        item = {"subject": self.subjects[i], "body": self.bodies[i]}
        if self.labels is not None:
            item["label"] = self.labels[i]
        return item


# -----------------------------------------------------------------------------
# encode()
# Turns emails into model input (token ids, segment ids, attention mask). Each
# email becomes the sentence pair [CLS] subject [SEP] body [SEP], cut or padded
# to exactly max_length (256) tokens. An empty subject or body gets a short
# placeholder.
# -----------------------------------------------------------------------------
def encode(tokenizer, subjects, bodies, max_length: int = C.MAX_LENGTH):
    """Subject/body sentence-pair encoding, padded to a FIXED length (FNet requirement)."""
    subjects = [s if s.strip() else "(no subject)" for s in subjects]
    bodies = [b if b.strip() else "(empty)" for b in bodies]
    return tokenizer(
        subjects,
        bodies,
        truncation="longest_first",
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )


# -----------------------------------------------------------------------------
# make_collate()
# Builds the function the DataLoader uses to turn a list of emails into one
# batch: it tokenises them with encode() and adds the labels as a tensor.
# -----------------------------------------------------------------------------
def make_collate(tokenizer, max_length: int = C.MAX_LENGTH):
    # collate(): Tokenise one batch of emails and attach their labels.
    def collate(batch):
        enc = encode(tokenizer, [b["subject"] for b in batch], [b["body"] for b in batch], max_length)
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc
    return collate


# -----------------------------------------------------------------------------
# make_loader()
# Creates a DataLoader that yields ready-to-use batches of tokenised emails
# (shuffle=True for training, False for validation and testing).
# -----------------------------------------------------------------------------
def make_loader(df, tokenizer, batch_size, shuffle):
    return DataLoader(EmailDataset(df), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=make_collate(tokenizer), num_workers=0)


# -----------------------------------------------------------------------------
# prepare_model()
# FNet fix for mixed precision: makes every Fourier-mixing block compute in
# float32 (details in the docstring). Called for both models; it changes
# nothing for BERT.
# -----------------------------------------------------------------------------
def prepare_model(model):
    """Make FNet's Fourier mixing run in float32 under fp16 autocast.

    FNet token mixing:  Y = Re( FFT_seq( FFT_hidden(X) ) )
    cuFFT only supports fp16 for power-of-two sizes and FNet's hidden size is 768,
    so we up-cast the input of every Fourier block. Has no effect in float32 / on CPU.
    Returns the number of Fourier blocks patched (0 for BERT)."""
    # to_fp32(): Runs just before a Fourier block: converts its inputs to
    # float32.
    def to_fp32(module, args, kwargs):
        args = tuple(a.float() if torch.is_tensor(a) else a for a in args)
        kwargs = {k: (v.float() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        return args, kwargs

    patched = 0
    for m in model.modules():
        if type(m).__name__ == "FNetBasicFourierTransform":
            m.register_forward_pre_hook(to_fp32, with_kwargs=True)
            patched += 1
    return patched


# -----------------------------------------------------------------------------
# use_amp_for()
# True when mixed precision (faster 16-bit maths) should be used: only on a
# GPU, and only if USE_MIXED_PRECISION is on in config.py.
# -----------------------------------------------------------------------------
def use_amp_for(device) -> bool:
    return C.USE_MIXED_PRECISION and device.type == "cuda"


# -----------------------------------------------------------------------------
# use_dft_matmul()
# Optional speed-up for FNet on GPUs: replaces the FFT in every Fourier block
# with the same transform written as matrix multiplications, which run in fast
# 16-bit precision (the FFT has to fall back to 32-bit). The maths is identical:
#     Re(FFT_seq(FFT_hidden(X))) = C_seq X C_hid - S_seq X S_hid
# where C and S are fixed cosine and sine tables, so the trained weights are
# used unchanged. The FNet paper uses the same trick on TPUs for short inputs.
# Call it INSTEAD of prepare_model() for FNet. Returns the blocks changed.
# -----------------------------------------------------------------------------
def use_dft_matmul(model) -> int:
    tables = {}

    # dft_tables(): the cos/sin tables for one length, built once in float64 so
    # they are exact, then stored in float32 and cached. Each table is scaled
    # by 1/8 so the 16-bit result stays far below the fp16 limit (65,504).
    def dft_tables(n, device, hidden):
        key = (n, device, hidden)
        if key not in tables:
            k = torch.arange(n, dtype=torch.float64)
            angle = 2 * torch.pi * torch.remainder(torch.outer(k, k), n) / n
            cos, sin = torch.cos(angle) / 8, torch.sin(angle) / 8
            both = torch.cat([cos, sin], dim=1) if hidden else torch.cat([cos, -sin], dim=1)
            tables[key] = both.float().to(device)
        return tables[key]

    # dft_real(): Re(2-D DFT) of a real (batch, seq, hidden) tensor using two
    # matrix multiplications; the 1/64 scaling is undone in float32.
    def dft_real(x):
        n, d = x.shape[-2], x.shape[-1]
        z = torch.matmul(x, dft_tables(d, x.device, True))                # (b, n, 2d) = [X C, X S]
        z = torch.cat([z[..., :d], z[..., d:]], dim=-2)                   # (b, 2n, d)
        y = torch.matmul(dft_tables(n, x.device, False), z)               # C X C - S X S, 1/64 size
        return y.float() * 64

    changed = 0
    for m in model.modules():
        if type(m).__name__ == "FNetBasicFourierTransform":
            m.fourier_transform = dft_real   # forward() then takes .real of a real tensor = itself
            changed += 1
    return changed


# -----------------------------------------------------------------------------
# model_inputs()
# Moves a batch to the GPU/CPU, keeping only the inputs this model's forward()
# accepts (FNet has no attention_mask) and leaving the labels out.
# -----------------------------------------------------------------------------
def model_inputs(model, batch, device):
    """Keep only the arguments this model's forward() accepts.
    (FNet has no attention_mask argument - Fourier mixing is global.)"""
    accepted = set(inspect.signature(model.forward).parameters)
    return {k: v.to(device) for k, v in batch.items() if k in accepted and k != "labels"}


# -----------------------------------------------------------------------------
# compute_metrics()
# Computes every evaluation number from the true labels and the predictions:
# accuracy, precision, recall, F1, macro-F1, confusion matrix, ROC-AUC (needs
# the phishing probabilities) and a text report. Phishing (1) is the positive
# class.
# -----------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, p_phish=None) -> dict:
    """Phishing (label 1) is the POSITIVE class for precision / recall / F1."""
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if p_phish is not None and len(set(y_true)) == 2:
        m["roc_auc"] = roc_auc_score(y_true, p_phish)
    m["report"] = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=[C.LABEL_NAMES[0], C.LABEL_NAMES[1]],
        digits=4, zero_division=0,
    )
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


# -----------------------------------------------------------------------------
# predict_loader()
# Runs a model over a whole DataLoader without training (no gradients) and
# returns the true labels, predicted labels, phishing probabilities and how
# many seconds it took.
# -----------------------------------------------------------------------------
@torch.no_grad()
def predict_loader(model, loader, device, use_amp=False):
    """Returns (labels or None, predictions, phishing probabilities, seconds)."""
    model.eval()
    ys, preds, probs = [], [], []
    start = time.perf_counter()
    for batch in loader:
        inputs = model_inputs(model, batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp and device.type == "cuda"):
            logits = model(**inputs).logits
        p = torch.softmax(logits.float(), dim=-1)
        probs.append(p[:, 1].cpu().numpy())
        preds.append(p.argmax(-1).cpu().numpy())
        if "labels" in batch:
            ys.append(batch["labels"].numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    y = np.concatenate(ys) if ys else None
    return y, np.concatenate(preds), np.concatenate(probs), elapsed


# -----------------------------------------------------------------------------
# class PhishingDetector
# Easy-to-use wrapper around one trained model, used by the web app and the
# unseen-email demo: create it once, then call predict(subject, body) for each
# email.
# -----------------------------------------------------------------------------
class PhishingDetector:
    # __init__(): Load the trained model and its tokenizer from
    # models/<model>/best (or from Hugging Face if that folder is missing),
    # apply the FNet fix and switch to evaluation mode.
    def __init__(self, model_key: str, device: torch.device | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_key = model_key
        self.path = C.MODELS_DIR / model_key / "best"
        if not self.path.exists():
            # No local copy (e.g. the hosted web app): download the trained model
            # from Hugging Face instead.
            hub_repo = C.MODEL_REGISTRY[model_key].get("hub_repo")
            if not hub_repo:
                raise FileNotFoundError(
                    f"No trained model at {self.path}. Run: python src/train.py --model {model_key}")
            self.path = hub_repo
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).to(self.device)
        prepare_model(self.model)
        self.model.eval()

    # predict(): Classify one email: clean it like the training data, tokenise,
    # run the model, and return the class plus both probabilities.
    @torch.no_grad()
    def predict(self, subject: str, body: str) -> dict:
        from data_prep import clean_text

        enc = encode(self.tokenizer, [clean_text(subject)], [clean_text(body)])
        logits = self.model(**model_inputs(self.model, enc, self.device)).logits
        p = torch.softmax(logits.float(), dim=-1)[0].cpu().tolist()
        label = int(np.argmax(p))
        return {
            "label": label,
            "classification": C.LABEL_NAMES[label],
            "prob_legitimate": p[0],
            "prob_phishing": p[1],
            "is_phishing": label == 1,
        }
