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
}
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
