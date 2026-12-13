# Intelligent Phishing Email Detection — BERT vs FNet

Fine-tunes two pre-trained Transformer encoders under **identical rules** to classify emails
as **Phishing** or **Legitimate**, compares them, and serves them in a web app.

| | BERT-base | FNet-base |
|---|---|---|
| Checkpoint | `bert-base-uncased` | `google/fnet-base` |
| Token mixing | Multi-head **self-attention** | Parameter-free **2-D Fourier transform** |
| Layers / hidden | 12 / 768 | 12 / 768 |
| Tokenizer | WordPiece | SentencePiece |
| Paper | Devlin et al., NAACL 2019 | Lee-Thorp et al., NAACL 2022 |

**Project report:** [PDF](Project_Report_BERT_vs_FNet.pdf) (opens on GitHub) · [Word](Project_Report_BERT_vs_FNet.docx)

**Research paper (IEEE conference format):** [PDF](paper/Paper_BERT_vs_FNet_IEEE.pdf) · [Word](paper/Paper_BERT_vs_FNet_IEEE.docx)

**Live demo:** https://phishing-bert-vs-fnet.streamlit.app/

## Notebooks (recommended way to run it)

Open the folder in VS Code, select the **`.venv-gpu`** kernel (top right of a notebook) and run the
notebooks in order with **Run All**:

| Notebook | What it does | Time on RX 9060 XT |
|---|---|---|
| `01_data_preparation.ipynb` | dataset statistics, cleaning summary, split, examples | < 1 min |
| `02_model_components.ipynb` | tokenisation, embeddings, attention vs Fourier mixing, parameter breakdown | < 1 min |
| `03_train_bert.ipynb` | fine-tunes BERT, training curves | ≈ 1 h 40 min |
| `04_train_fnet.ipynb` | fine-tunes FNet with the same rules | ≈ 1 h 35 min |
| `05_evaluation_and_comparison.ipynb` | test-set metrics, confusion matrices, comparison, significance, error analysis | ≈ 5 min |
| `06_unseen_emails_demo.ipynb` | predictions on new unlabelled emails + "try your own email" box | < 1 min |
| `07_paper_dataset_test.ipynb` | extra test on 10k unseen emails from the dataset of Alhuzali et al. (2025) + its 2k validation set | ≈ 4 min |

Each notebook has `QUICK_TEST = False`. Setting it to `True` runs a ~1-minute check on a tiny sample.
That check overwrites saved models and results, so set it back and run again for the real results.
The notebooks call the same code in `src/` as the scripts and `run_all.bat`.

## Project structure

```
notebooks/           01-07 step-by-step notebooks (see above); optional_colab_training.ipynb
src/
  config.py          ALL shared rules: paths, split ratios, max length, hyper-parameters
  data_prep.py       1-3  download, clean, deduplicate, 70/15/15 stratified split
  common.py          tokenisation, data loader, metrics, inference wrapper
  train.py           4    fine-tune  --model bert | fnet   (same script, same rules)
  evaluate.py        5    test-set metrics + confusion matrix + error analysis
  compare.py         6    BERT vs FNet table, charts, per-source F1, McNemar test
  predict_unseen.py  7    predictions on new UNLABELLED emails
  benchmark_speed.py      measures GPU speed and estimates training time (trains nothing)
app/app.py           8    Streamlit web interface
data/unseen/unseen_emails.csv   20 synthetic unlabelled emails for the live demo
run_all.bat          runs steps 4-7 for both models from a terminal (alternative to the notebooks)
```

Generated at run time: `data/processed/` (splits + `data_report.json`), `models/<model>/best/`
(trained weights + tokenizer), `results/` (metrics, plots, comparison).

## How to run

**This PC (AMD Radeon RX 9060 XT)** uses AMD's ROCm build of PyTorch, which needs Python 3.12
(installed at `C:\Users\yahia\Python312`) and AMD driver 26.2.2 or newer. The environment is `.venv-gpu`:

```powershell
& C:\Users\yahia\Python312\python.exe -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
pip install --extra-index-url https://repo.amd.com/rocm/whl/gfx120X-all/ "torch==2.11.0+rocm7.13.0"
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

ROCm builds still use PyTorch's `cuda` API names, so the code runs unchanged on AMD. Install the
ROCm torch **first**: a plain `pip install torch` would replace it with the CPU-only build.

**NVIDIA GPU / CPU:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU; use /whl/cpu for CPU
pip install -r requirements.txt
```

Then run everything in one go with **`run_all.bat`** (or in VS Code: *Terminal → Run Build Task…*,
Ctrl+Shift+B). It trains and tests BERT, then FNet, then compares them (~3.3 h on the RX 9060 XT).
Or step by step:

```powershell
python src/benchmark_speed.py            # estimates training time first (trains nothing)
python src/data_prep.py                  # add --max_samples 40000 for a faster, smaller run
python src/train.py --model bert
python src/train.py --model fnet
python src/evaluate.py --model bert
python src/evaluate.py --model fnet
python src/compare.py
python src/predict_unseen.py
streamlit run app/app.py
```

**Hardware.** Fine-tuning a 110M-parameter model on ~140K training emails needs a GPU.
On CPU, the test run took ~0.4 s per training email, which is about 16 hours per epoch, so don't train
on CPU. Run `src/benchmark_speed.py` for a real estimate on your GPU. Measured on this PC's RX 9060 XT
(16 GB, mixed precision, batch 16, length 256): BERT ≈ 75 emails/s (≈33 min/epoch, peak 4.8 GB);
FNet ≈ 81 emails/s (≈31 min/epoch, peak 4.1 GB). That's about 3.3 h for both models (3 epochs each).
Options:
- **This PC's AMD RX 9060 XT:** `.venv-gpu` (see above).
- **NVIDIA laptop (RTX 3060):** copy this folder (without the venvs), create the venv with the `cu128` torch line above, and run the commands.
- **Google Colab:** `notebooks/optional_colab_training.ipynb` (free T4 GPU).
- **Less data:** `python src/data_prep.py --max_samples 60000`, or drop the three TREC files from `config.DATASET_FILES` (≈82K emails).

`data_prep.py` is deterministic (seed 42), so every machine produces the same split. Copy the trained
`models/` and `results/` folders back. The web app and `predict_unseen.py` run fine on CPU.

## Dataset

**Phishing Email Curated Datasets** — Champa, Rabbi & Zibran, Zenodo 2023, **CC-BY-4.0**
<https://zenodo.org/records/8339691>

Every file has `subject`, `body` and `label` (0 = legitimate, 1 = phishing). We use all 9 original
corpora, about **208K emails before cleaning** (exact post-cleaning numbers are in `data/processed/data_report.json`):

| File | Content | Emails (legit / phishing) |
|---|---|---|
| `TREC_05.csv` | TREC 2005 Spam Track | 56,088 (32,329 / 22,946, 813 malformed) |
| `TREC_07.csv` | TREC 2007 Spam Track | 53,757 (24,358 / 29,399) |
| `CEAS_08.csv` | CEAS 2008 challenge | 39,154 (17,312 / 21,842) |
| `Enron.csv` | Enron corporate mail | 29,767 (15,791 / 13,976) |
| `TREC_06.csv` | TREC 2006 Spam Track | 16,463 (12,411 / 3,989, 63 malformed) |
| `SpamAssasin.csv` | SpamAssassin public corpus | 5,809 (4,091 / 1,718) |
| `Nigerian_Fraud.csv` | advance-fee ("419") fraud | 3,332 (0 / 3,332) |
| `Ling.csv` | Ling-Spam | 2,859 (2,401 / 458) |
| `Nazario.csv` | real phishing (Nazario corpus) | 1,565 (0 / 1,565) |
| **Total** | | **208,794 (108,693 / 99,225)** |

The `*_5` files are re-mixes of the same emails and are left out. Each row keeps its source corpus in
`dataset_name`. The Hugging Face "seven-phishing-email-datasets" is a repackaging of 7 of these same files,
with identical per-corpus counts, so it adds no new emails and is not used.

Please cite: A. I. Champa, M. F. Rabbi, M. F. Zibran, "Curated Datasets and Feature Analysis for Phishing
Email Detection with Machine Learning," IEEE ICMI 2024; and "Why Phishing Emails Escape Detection: A Closer
Look at the Failure Points," ISDFS 2024.

Preprocessing (`data_prep.py`):
1. All corpora are pooled (with their source kept) and **split by us**, so duplicates can be removed across them.
2. HTML entities/tags, control characters and extra whitespace are cleaned. **URLs, addresses and wording are kept**, since they are phishing signals.
3. Missing subject → empty string. Missing/empty body → row dropped.
4. Exact and normalised duplicates are removed. Texts appearing with **both** labels are dropped.
5. **Stratified 70 / 15 / 15** split on (label × source corpus). An assertion checks that no email fingerprint appears in two splits.

Limitations to mention in the report: in TREC/CEAS/SpamAssassin/Ling/Enron, label 1 also covers generic spam.
Enron and Ling are pre-lower-cased and tokenised, so writing style differs between sources; the per-source F1
in `compare.py` shows whether a model leans on that. Phishing text contains malicious links. Some antivirus
tools flag the raw CSVs for that reason, so never open the links.

## Same rules for both models (fair comparison)

Everything except the encoder comes from `config.py` and the same `train.py` loop:

| Rule | Value |
|---|---|
| Data / split | identical CSVs, seed 42 |
| Input format | sentence pair `[CLS] subject [SEP] body [SEP]` |
| Max length | 256 tokens, **fixed padding** (FNet has no attention mask, so BERT is padded the same way) |
| Optimiser | AdamW, lr 2e-5, weight decay 0.01, linear warm-up 10% |
| Batch / epochs | 16 / 3, early stopping on validation F1 (patience 2) |
| Precision | fp16 mixed precision on GPU for both. FNet's FFT is computed in fp32 because the GPU FFT has no fp16 for size 768 (see the Fourier experiment below for a 16-bit alternative) |
| Model selection | best **validation** F1. The test set is only used in `evaluate.py` |
| Metrics | accuracy, precision, recall, F1 (phishing = positive), macro-F1, ROC-AUC, confusion matrix |

`compare.py` also reports parameter count, training time per epoch, peak GPU memory,
inference latency, per-source F1, and an exact **McNemar test** to check whether the difference
between the two models is statistically significant.

## Results

Run the pipeline. `results/comparison/comparison.md` holds the final table, which can be pasted here.
Do not report numbers that did not come from these scripts.

## Extra experiment: making FNet's Fourier step faster on the GPU

`src/fnet_fourier_experiment.py` (end of notebook 05). On this GPU, FNet's FFT cannot run in 16-bit for size 768,
so it falls back to 32-bit in all 12 layers while BERT runs fully in 16-bit. The same Fourier transform can be
written as matrix multiplications with fixed cosine/sine tables, `Re(FFT(X)) = C_seq X C_hid - S_seq X S_hid`,
which run in 16-bit (`common.use_dft_matmul`, the trick the FNet paper uses on TPUs). The trained weights are
used unchanged: **no retraining**.

Same conditions for every version: same GPU (RX 9060 XT), fp16 mixed precision, batch 16 (training) / 64
(inference), the train.py optimizer and clipping, inputs tokenised in advance, warm-up steps, GPU
synchronisation around every measurement, median of 30 training / 20 inference steps, one model in memory at a time.

**Accuracy (full test set, 30,350 emails):** the matrix version gives the **same prediction on all 30,350 emails**
as the FFT version (F1 0.9928 for both). Only the calculation method changed.

| Version | Train 256 tok (emails/s) | Predict 256 tok (emails/s) | Train 512 tok | Predict 512 tok | Train memory 512 tok | Test set (ms/email) |
|---|---|---|---|---|---|---|
| BERT (self-attention) | 83.3 | **304.8** | 36.5 | 108.6 | 10.5 GB | **3.67** |
| FNet, FFT in 32-bit (as trained) | 82.4 | 243.4 | 44.1 | 123.0 | 6.9 GB | 4.01 |
| FNet, matrix DFT in 16-bit | **83.8** | 271.7 | **44.5** | **135.3** | 7.0 GB | 3.70 |

Findings:
- The matrix version makes FNet's prediction **12% faster** at 256 tokens and 10% faster at 512, and closes the gap to BERT on the test set (3.70 vs 3.67 ms/email). Training speed barely changes (+2%), so retraining FNet with it would not save meaningful time.
- At **256 tokens** BERT and FNet train at the same speed: most of the work is in the feed-forward layers, which are identical in both models, and BERT's attention is cheap at this length and well optimised.
- At **512 tokens** FNet is clearly ahead: **22% faster training**, **25% faster prediction** and **33% less GPU memory** than BERT. Attention's cost grows with the square of the length, so FNet's advantage appears as emails get longer, as the FNet paper reports.
- On the CPU (the hosted web app), FNet was already faster than BERT: about 0.6 s vs 1.0 s per email.

Outputs: `results/comparison/fourier_experiment.json`, `fourier_speed.csv`, `fourier_speed.png`.

**Choosing the method:** `config.py` has `FNET_FOURIER = "auto"` (default): the matrix version on a GPU for inputs up to
`FNET_MATMUL_MAX_TOKENS = 512` tokens, the FFT on a CPU or for longer inputs. `"fft"` or `"matmul"` force one method.
All three give the same predictions, so the trained model is used unchanged.

### Long inputs (up to 4,096 tokens)

`src/long_input_speed.py`. The trained models only accept 512 tokens, so this builds the same architectures with a
4,096-token position table and random weights; speed and memory depend only on the model's shape, not on the weight
values. No accuracy is measured. Same GPU, fp16, the train.py optimizer, batch 2 (training) / 4 (prediction) for every
version, so the longest inputs fit. Times are per email (lower is faster).

**Safety note:** a first attempt froze the whole PC twice. BERT's attention memory grows with the square of the
length: one training step at 4,096 tokens needs about 29 GB, almost twice the GPU's 16 GB. On Windows the overflow
spilled into the PC's main memory instead of stopping with an error. The final run therefore skips BERT at 4,096
tokens, caps PyTorch at 70% of GPU memory (so too-large runs stop with a clean out-of-memory error) and runs FNet first.

| Tokens | BERT train | FNet (FFT) train | BERT predict | FNet (FFT) predict | BERT memory | FNet (FFT) memory |
|---|---|---|---|---|---|---|
| 256 | 34.8 ms | **27.4 ms** | 3.5 ms | **3.0 ms** | 2.3 GB | **1.8 GB** |
| 512 | 49.9 ms | **35.0 ms** | 9.7 ms | **7.2 ms** | 2.8 GB | **2.0 GB** |
| 1,024 | 98.9 ms | **56.1 ms** | 28.7 ms | **17.0 ms** | 5.2 GB | **2.7 GB** |
| 2,048 | out of memory (over 11 GB) | **101.2 ms** | - | **35.0 ms** | > 11 GB | **4.1 GB** |
| 4,096 | not run (~29 GB needed) | **190.4 ms** | - | **69.4 ms** | ~29 GB (estimated) | **7.0 GB** |

The matrix version was within a few percent of the FFT up to 2,048 tokens and slower at 4,096 (205.5 ms train,
80.6 ms predict), which is why "auto" uses the FFT for long inputs.

Findings:
- **FNet's advantage grows with length:** 1.4x faster training than BERT at 512 tokens and 1.8x at 1,024 (prediction 1.3x and 1.7x).
- **BERT cannot process 2,048 or 4,096 tokens on this 16 GB GPU,** even with only 2 emails per batch. FNet handles 4,096 tokens with 7 GB, because its memory grows in step with the length, not with its square.
- FNet's time roughly doubles when the length doubles (close to linear), BERT's grows faster.
- With these small batches FNet is faster even at 256 tokens; with the real batch sizes (16 / 64, table above) the two were level at 256 tokens. The GPU is not fully busy with small batches, so the cheaper mixing step shows more.

**BERT at 2,048 tokens with 1 email per training step.** With 2 emails per step BERT needs about 15 GB at 2,048
tokens (estimated from its 256-1,024 measurements), so raising the memory cap would not help and would risk freezing the
PC again. With 1 email per step it needs about 8 GB, under the 70% cap, so all three versions were measured again at
2,048 tokens with training batch 1 (prediction batch 4):

| Version (2,048 tokens, batch 1) | Train (ms/email) | Predict (ms/email) | GPU memory |
|---|---|---|---|
| BERT | 301.5 | 103.9 | 8.0 GB |
| FNet, FFT | **117.4** | 34.5 | **2.7 GB** |
| FNet, matrix version | 120.1 | **32.4** | 3.0 GB |

At 2,048 tokens FNet trains **2.6x faster** than BERT, predicts **3.0x faster** and uses **3x less memory**. FNet's lead
keeps growing with length: 1.4x (512), 1.8x (1,024), 2.6x (2,048) for training. BERT at 4,096 tokens would need about
29 GB even with 1 email per step, so it cannot run on this GPU at all.

Outputs: `results/comparison/long_input_speed.csv`, `long_input_speed.png`.

## Extra test: the dataset of Alhuzali et al. (2025)

`src/test_paper_dataset.py` (notebook 07) tests the trained models on the dataset of *"In-Depth Analysis of Phishing
Email Detection: Evaluating the Performance of Machine Learning and Deep Learning Models Across Multiple
Datasets"* (Applied Sciences 15(6) 3396, doi:10.3390/app15063396). That paper uses nine corpora from the
same Zenodo collection (with Nazario_5 and Nigerian_5). 170,372 of its 200,278 clean emails are in our
train/validation splits, so those were removed and **9,999 unseen emails** were sampled (stratified).
The paper's 2,000-email *Phishing validation emails dataset* (Zenodo 13474746) is tested as well.
Outputs: `results/paper_dataset/`.

**Important:** because the paper uses the same Zenodo corpora, the emails our models have *not* seen are almost exactly our own test split: **9,995 of the 9,999 sampled emails are also in `data/processed/test.csv`**. So this test is a re-check on a 10k subset of our test set in the paper's *format* (body only), not a test on new data. The paper's numbers come from its own random 80/20 split, its own training settings and body-only input, so the comparison with the paper is only indicative. The 2,000 validation emails are the only truly new data here.

| Model | Test data | Accuracy | Precision | Recall | F1 | Time | ms/email |
|---|---|---|---|---|---|---|---|
| BERT | 9,999 emails, subject + body | **0.9934** | 0.9945 | 0.9916 | **0.9930** | 39.0 s | **3.90** |
| FNet | 9,999 emails, subject + body | 0.9924 | 0.9924 | 0.9916 | 0.9920 | 42.2 s | 4.22 |
| BERT | 9,999 emails, body only (paper setting) | 0.9849 | 0.9885 | 0.9795 | 0.9840 | 39.5 s | 3.95 |
| FNet | 9,999 emails, body only (paper setting) | **0.9867** | 0.9912 | 0.9806 | **0.9859** | 41.8 s | 4.18 |
| BERT | 2,000 validation emails (body only) | 0.7740 | 0.7940 | 0.7400 | 0.7660 | 7.3 s | 3.67 |
| FNet | 2,000 validation emails (body only) | **0.8320** | 0.8739 | 0.7760 | **0.8220** | 8.0 s | 4.00 |
| *Paper: BERT* | *merged dataset, body only, 80/20* | *0.9865* | *0.9861* | *0.9857* | *0.9859* | | |

## Web application

`streamlit run app/app.py`: enter a subject and body, choose BERT, FNet or both, and get:
- **Classification**: Phishing / Legitimate
- **Confidence**: probability of each class
- **Security warning** when phishing is detected (plus a notice when the models disagree)
- A **Model comparison** tab with the test-set results and charts

## Ethics

Only public, research-licensed datasets are used. The demo emails are synthetic, with fictional brands
and `example` domains. The app stores nothing and never asks for credentials.

## Suggested report outline

1. Abstract
2. Introduction: phishing threat, why Transformers
3. Related work: BERT/RoBERTa phishing detectors, efficient Transformers, FNet
4. Dataset and preprocessing: sources, cleaning, deduplication report (`data_report.json`), split
5. Models: tokenisation, embeddings, self-attention vs Fourier mixing, classification head
6. Experimental setup: shared rules table above, hardware
7. Results: metrics table, confusion matrices, training curves, efficiency, McNemar test
8. Practical testing on unseen emails (`results/unseen_predictions.csv`)
9. Web application screenshots
10. Discussion and limitations: spam vs phishing labels, historical corpora, calibration
11. Conclusion and future work: source-held-out evaluation, from-scratch training (`--from_scratch`)

## References

- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- Lee-Thorp et al., *FNet: Mixing Tokens with Fourier Transforms*, NAACL 2022 — <https://aclanthology.org/2022.naacl-main.319.pdf>
- FNet code — <https://github.com/google-research/google-research/blob/master/f_net/README.md>
- Hugging Face FNet docs — <https://huggingface.co/docs/transformers/en/model_doc/fnet>
- Dataset — Champa et al., Phishing Email Curated Datasets, Zenodo 2023 — <https://zenodo.org/records/8339691>
- Comparative investigation of ML and Transformer models for phishing email detection (Electronics, 2024) — <https://www.mdpi.com/2079-9292/13/24/4877>
- XF-PhishBERT (Scientific Reports, 2025) — <https://www.nature.com/articles/s41598-025-27500-0>
- BERT and RoBERTa for phishing email detection (Computation, 2026) — <https://www.mdpi.com/2079-3197/14/2/46>
- The Fragility of Phishing Detection Models (BDCC, 2026) — <https://www.mdpi.com/2504-2289/10/7/211>
- Multi-dataset phishing email study (Applied Sciences, 2025) — <https://www.mdpi.com/2076-3417/15/6/3396>
- Original corpora: TREC 2005–2007 Spam Track, CEAS 2008, Enron (<https://www.cs.cmu.edu/~enron/>), SpamAssassin, Ling-Spam.

## What is not in the GitHub repository

Three folders are left out because they are too big for GitHub (single files over 100 MB):

| Folder | Size | How to get it back |
|---|---|---|
| `data/raw/` | ~430 MB | downloaded automatically from Zenodo by notebook 01 (`src/data_prep.py`) |
| `data/processed/` | ~310 MB | rebuilt by notebook 01 |
| `models/` | ~740 MB | retrain with notebooks 03 and 04, or download the trained models shared separately by the team |

The `.venv-gpu` Python environment is also excluded; recreate it with `requirements.txt` as described above.
Everything else (code, notebooks with their outputs, results, unseen emails, report) is included.
