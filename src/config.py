"""
Shared configuration for the phishing-detection project.

Every model (BERT and FNet) is trained under exactly the SAME rules defined here:
same data, same 70/15/15 split, same text formatting, same max sequence length,
same optimiser, learning-rate schedule, batch size, epochs, seed and metrics.
Only the encoder architecture changes. This is what makes the comparison fair.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# ----------------------------------------------------------------------------
# Task (set with the environment variable PHISH_TASK; default "email")
# ----------------------------------------------------------------------------
# email - the original task: phishing EMAILS (subject + body), models start from
#         the public pre-trained checkpoints. Unchanged from the first project.
# url   - layer 1: phishing WEB ADDRESSES (PhreshPhish URLs, English pages)
# page  - layer 3: phishing WEB PAGES (PhreshPhish page title + visible text)
# sqli  - web ATTACKS inside a URL / request (CSIC 2010), e.g. SQL injection
# web   - experiment: one model trained on url + page + sqli together
# The url/page/sqli models continue training from our email-tuned models
# (models/<model>/best), which stay unchanged. Each task has its own data folder,
# model folders (models/<task>_<model>) and result folders.
TASK = os.environ.get("PHISH_TASK", "email")
TASKS = {
    "email": {"processed": "processed",      "prefix": "",      "max_length": 256, "start_from": "pretrained"},
    "url":   {"processed": "processed_url",  "prefix": "url_",  "max_length": 64,  "start_from": "email"},
    "page":  {"processed": "processed_page", "prefix": "page_", "max_length": 256, "start_from": "email"},
    "sqli":  {"processed": "processed_sqli", "prefix": "sqli_", "max_length": 128, "start_from": "email"},
    # experiment for the report: ONE "web" model for url + page + sqli together
    "attack": {"processed": "processed_attack", "prefix": "attack_", "max_length": 128, "start_from": "email"},
    "web":   {"processed": "processed_web",  "prefix": "web_",  "max_length": 256, "start_from": "email"},
}
if TASK not in TASKS:
    raise ValueError(f"PHISH_TASK must be one of {list(TASKS)}, got {TASK!r}")
# PHISH_DATA_DIR / PHISH_PREFIX override the data folder and model-name prefix
# (used by experiments such as src/pilot_multitask.py).
PROCESSED_DIR = DATA_DIR / os.environ.get("PHISH_DATA_DIR", TASKS[TASK]["processed"])

# Every row has a "kind" (email, url, page or sqli) and is cut / padded to its
# kind's length; a batch always holds one kind, so FNet still gets fixed-length
# input within a batch.
KIND_MAX_LENGTH = {"email": 256, "url": 64, "page": 256, "sqli": 128, "attack": 128, "web": 256}
TASK_KIND = TASK            # the kind of the task's own rows ("email" for the email task)

# Email rehearsal (OFF): optionally add a sample of the email train / val data to the
# url / page / sqli sets so a new model keeps its email skill. We use SEPARATE models
# instead: the url / page / sqli models learn only their task, and emails are still
# classified by the unchanged email models (models/<model>/best). A pilot showed that
# mixing tasks in one model costs some accuracy (results/pilot_multitask).
# Every new model is still tested on the email test set, to show how much email skill
# a specialist loses.
EMAIL_REHEARSAL_TRAIN = 0
EMAIL_REHEARSAL_VAL = 0


def model_dir(model_key: str, task: str | None = None) -> Path:
    """models/<model> for emails, models/<task>_<model> for the other tasks."""
    prefix = os.environ.get("PHISH_PREFIX", TASKS[TASK]["prefix"]) if task is None else TASKS[task]["prefix"]
    return MODELS_DIR / (prefix + model_key)


def results_dir(model_key: str, task: str | None = None) -> Path:
    prefix = os.environ.get("PHISH_PREFIX", TASKS[TASK]["prefix"]) if task is None else TASKS[task]["prefix"]
    return RESULTS_DIR / (prefix + model_key)

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
# "Phishing Email Curated Datasets" - Champa, Rabbi & Zibran, Zenodo 2023, CC-BY-4.0
# https://zenodo.org/records/8339691   (every file has subject, body, label columns)
# All 9 original corpora (~208K emails): real phishing (Nazario), advance-fee fraud
# (Nigerian Fraud), and mixed legitimate/malicious corpora (CEAS-08, Enron,
# Ling-Spam, SpamAssassin, TREC 2005/2006/2007).
# Left out: the *_5 files, which are re-mixes of the same emails.
# (The Hugging Face "seven-phishing-email-datasets" is a repackaging of 7 of these
#  same files - identical per-corpus counts - so it adds no new emails.)
# For a faster run remove the three TREC files (-> ~82K emails).
ZENODO_RECORD = "8339691"
ZENODO_URL = f"https://zenodo.org/records/{ZENODO_RECORD}"
DATASET_FILES = ["CEAS_08.csv", "Enron.csv", "Ling.csv", "SpamAssasin.csv",
                 "Nazario.csv", "Nigerian_Fraud.csv",
                 "TREC_05.csv", "TREC_06.csv", "TREC_07.csv"]

LABEL_NAMES = {0: "Legitimate", 1: "Phishing"}  # 1 is the POSITIVE class
NUM_LABELS = 2

TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
SEED = 42

# ----------------------------------------------------------------------------
# Models being compared
# ----------------------------------------------------------------------------
MODEL_REGISTRY = {
    # Self-attention Transformer encoder (Devlin et al., 2019)
    "bert": {
        "checkpoint": "bert-base-uncased",
        "display_name": "BERT-base (self-attention)",
        # trained copy on Hugging Face, used by the hosted web app when models/ is absent
        "hub_repo": "YahiaMahrous/phishing-bert",
    },
    # Fourier-mixing Transformer encoder (Lee-Thorp et al., NAACL 2022)
    "fnet": {
        "checkpoint": "google/fnet-base",
        "display_name": "FNet-base (Fourier mixing)",
        # trained copy on Hugging Face, used by the hosted web app when models/ is absent
        "hub_repo": "YahiaMahrous/phishing-fnet",
    },
    # Small, more recent Transformer (He et al., ICLR 2023): disentangled attention and
    # ELECTRA-style pre-training; 12 layers of width 384 (22M parameters + 49M embeddings).
    # Fine-tuned with exactly the same script and settings as BERT and FNet.
    "deberta": {
        "checkpoint": "microsoft/deberta-v3-xsmall",
        "display_name": "DeBERTa-v3-xsmall (disentangled attention)",
        # trained copy on Hugging Face, used by the hosted web app when models/ is absent
        "hub_repo": "YahiaMahrous/phishing-deberta",
    },
}
# Baselines, trained FROM SCRATCH on the same split (they have no pre-trained version,
# so they are trained rather than fine-tuned). All three read exactly the same input as
# BERT: the bert-base-uncased tokens of [CLS] subject [SEP] body [SEP], cut to
# MAX_LENGTH (256). Only the model changes. Code: src/baselines.py.
# The two neural baselines use the same epochs, batch size, warm-up schedule, clipping,
# mixed precision, seed and model selection as BERT and FNet; only the learning rate is
# 1e-3, because a network trained from scratch needs far larger steps than fine-tuning.
# (A BiLSTM was tried first and dropped: AMD's fused LSTM kernel does not compile on
#  Windows for this GPU, and PyTorch's own LSTM needed about 2 hours for 3 epochs.)
BASELINE_REGISTRY = {
    # 1-D convolutional network (Kim, 2014): filters over 3, 4 and 5 neighbouring tokens.
    "cnn": {
        "display_name": "CNN (1-D convolutions)",
        "arch": "cnn", "tokenizer": "bert-base-uncased",
        "embedding_dim": 300, "kernel_sizes": [3, 4, 5], "num_filters": 256, "dropout": 0.5,
        "learning_rate": 1e-3,
    },
    # fastText-style feed-forward network (Joulin et al., 2017): average of the token
    # embeddings -> one hidden layer. Fastest neural model, ignores word order.
    "dnn": {
        "display_name": "DNN (fastText-style)",
        "arch": "dnn", "tokenizer": "bert-base-uncased",
        "embedding_dim": 300, "hidden_size": 256, "dropout": 0.3,
        "learning_rate": 1e-3,
    },
    # Logistic regression on TF-IDF of the same tokens (word pieces and pairs of them).
    # Its regularisation strength C is chosen on the validation set (best F1).
    "logreg": {
        "display_name": "Logistic regression (TF-IDF)",
        "tokenizer": "bert-base-uncased",
        "ngram_range": (1, 2), "min_df": 2, "max_features": 500_000,
        "C_grid": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
    },
}
ALL_MODELS = {**MODEL_REGISTRY, **BASELINE_REGISTRY}

# Both models use fp16 mixed precision on CUDA. cuFFT cannot do half-precision
# FFTs on non-power-of-two sizes (FNet hidden = 768), so common.prepare_model()
# makes only FNet's Fourier step compute in float32; everything else is identical.
USE_MIXED_PRECISION = True

# How FNet computes its Fourier mixing (same result either way, no retraining):
#   "fft"    - FFT in float32 (the GPU FFT has no 16-bit version for size 768)
#   "matmul" - the same transform as matrix multiplications in fast 16-bit
#   "auto"   - matmul on a GPU for inputs up to FNET_MATMUL_MAX_TOKENS tokens,
#              FFT otherwise (CPU, or long inputs where the FFT does far less work)
# The limit of 512 is the longest length where matmul was measured to be faster
# (results/comparison/fourier_experiment.json).
FNET_FOURIER = "auto"
FNET_MATMUL_MAX_TOKENS = 512

# ----------------------------------------------------------------------------
# Training rules - identical for every model
# ----------------------------------------------------------------------------
# FNet has no attention mask, so every sequence is padded to MAX_LENGTH.
# To keep the comparison fair, BERT uses the same fixed padding.
MAX_LENGTH = TASKS[TASK]["max_length"]  # 256 for emails and pages, 64 for URLs
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 1
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
EARLY_STOPPING_PATIENCE = 2  # epochs without validation-F1 improvement
EVAL_BATCH_SIZE = 64


# Hugging Face repositories of the web-task models (the email models are in
# MODEL_REGISTRY[...]["hub_repo"]): YahiaMahrous/phishing-<url|page|attack>-<model>.
HUB_USER = "YahiaMahrous"
# phishing-attack-<model> first held the CSIC-only model (task sqli); if the retrained
# model (task attack) is better, it replaces it there (the repository history keeps both).
HUB_TASK_NAME = {"url": "url", "page": "page", "sqli": "attack", "attack": "attack"}


def hub_repo(model_key: str, task: str = "email") -> str | None:
    if task == "email":
        return MODEL_REGISTRY.get(model_key, {}).get("hub_repo")
    return f"{HUB_USER}/phishing-{HUB_TASK_NAME[task]}-{model_key}" if task in HUB_TASK_NAME else None


def init_checkpoint(model_key: str) -> str:
    """Where training starts: the public checkpoint (email task) or our
    email-tuned model (url / page / sqli tasks)."""
    if TASKS[TASK]["start_from"] == "email":
        return str(model_dir(model_key, "email") / "best")
    return MODEL_REGISTRY[model_key]["checkpoint"]
