"""
Shared configuration for the phishing-detection project.

Every model (BERT and FNet) is trained under exactly the SAME rules defined here:
same data, same 70/15/15 split, same text formatting, same max sequence length,
same optimiser, learning-rate schedule, batch size, epochs, seed and metrics.
Only the encoder architecture changes. This is what makes the comparison fair.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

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
MAX_LENGTH = 256
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 1
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
EARLY_STOPPING_PATIENCE = 2  # epochs without validation-F1 improvement
EVAL_BATCH_SIZE = 64
