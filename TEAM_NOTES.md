# Phishing Email Detection: BERT vs FNet — Team Notes

A summary of how the project was built, what we found, and the answers to the questions that came up along the way.
Everything lives in the `D:\deep learning project` folder. The written report is `Project_Report_BERT_vs_FNet.docx`.

---

## 1. What we built

| Step from the brief | What we did | Where |
|---|---|---|
| Dataset | Zenodo "Phishing Email Curated Datasets" (Champa et al., CC-BY-4.0), 9 public corpora | `data/raw/` |
| Preprocessing | Cleaned HTML, removed duplicates, empty and conflicting emails | `src/data_prep.py`, notebook 01 |
| Split | 70 / 15 / 15, stratified, no email in two sets | `data/processed/` |
| Model | Fine-tuned `bert-base-uncased` | `src/train.py`, notebook 03 |
| Comparison model | Fine-tuned `google/fnet-base` with the **same rules** | notebook 04 |
| Evaluation | Accuracy, precision, recall, F1, confusion matrix on the test set | notebook 05, `results/` |
| Practical test | 20 new unlabelled emails | `data/unseen/`, notebook 06 |
| Web app | Streamlit app: class, probabilities, security warning | `app/app.py` |
| Extra | Test on the dataset of a published paper + 2,000 newer emails | notebook 07 |

**How to run things**

- Notebooks: open in VS Code, pick the `.venv-gpu` kernel, run 01 → 07 in order (or run `run_notebooks.bat`).
- Web app (from the project folder):

```powershell
.\.venv-gpu\Scripts\python.exe -m streamlit run app\app.py
```

It opens at http://localhost:8501. The first prediction takes about a minute while the GPU warms up.

**Hardware:** AMD Radeon RX 9060 XT (16 GB), PyTorch 2.11 with AMD ROCm 7.13, Python 3.12. Total training time was about 3.5 hours for both models, trained one after the other (not at the same time, so the speed measurements stay fair).

---

## 2. Dataset

- 208,704 raw emails → **202,332** after cleaning.
- Removed: 786 invalid labels, 30 empty bodies, 18 conflicting-label emails, 5,538 duplicates.
- Split: train 141,632 / validation 30,350 / test 30,350, each about 48% phishing.
- Corpora: TREC 2005/06/07, CEAS 2008, Enron, SpamAssassin, Nigerian Fraud, Ling-Spam, Nazario.
- Label 1 = phishing **or spam**, label 0 = legitimate.
- Most emails were written between about **1998 and 2008**. This matters later (section 6).

**Why not the Hugging Face version?** The Hugging Face copy of these files carries a malware warning and has no extra emails, so we used the original on Zenodo.

**Where the cleaning happens:** `src/data_prep.py`

| Function | What it does |
|---|---|
| `clean_text()` | Decodes HTML entities (`&amp;` → `&`), strips HTML tags, removes invisible characters, collapses extra spaces. URLs and wording are kept, because they are phishing clues. |
| `dedup_key()` | Makes a fingerprint (lower case, only letters and digits, MD5 hash) so near-identical copies count as duplicates. |
| `preprocess()` | Keeps labels 0/1, drops empty bodies, removes conflicting labels and duplicates. |
| `split()` | Stratified 70/15/15 split with seed 42 and a check that no email is in two sets. |

---

## 3. The two models

| | BERT | FNet |
|---|---|---|
| Hugging Face ID | `bert-base-uncased` | `google/fnet-base` |
| Paper | Devlin et al., 2019 | Lee-Thorp et al., 2022 |
| Pre-trained on | BooksCorpus + Wikipedia | C4 web text |
| Layers / hidden size | 12 / 768 | 12 / 768 |
| Token mixing | 12-head **self-attention** (learned) | **Fourier transform** (fixed, no weights) |
| Tokenizer | WordPiece, 30,522 pieces, lower-cases everything | SentencePiece, 32,000 pieces, keeps capitals |
| Parameters | 109.5 M | 82.9 M (24% smaller) |

Both get a new classification layer (768 → 2 outputs: Legitimate / Phishing). Only that layer starts random; everything else is pre-trained and then fine-tuned. Each email is fed as `[CLS] subject [SEP] body [SEP]`, cut or padded to 256 tokens.

**Where the tokens come from:** each tokenizer is downloaded from Hugging Face together with its model (`AutoTokenizer.from_pretrained` in `src/train.py`) and saved next to the trained model in `models/bert/best/` and `models/fnet/best/`.

**Is a 30,522 vocabulary enough?** Yes. The vocabulary is made of *word pieces*, not whole words. Unknown words are split into known pieces, for example "paypa1" → `pay` + `##pa` + `##1`. On 2,000 test emails only 0.09% (BERT) and 0.01% (FNet) of tokens were unknown, mostly emojis. The real limit is **non-English** text, which gets split into single letters.

---

## 4. Training settings (same for both models)

| Setting | Value | Short reason |
|---|---|---|
| Learning rate | 2e-5 with AdamW | Standard BERT fine-tuning value; small steps keep the pre-trained knowledge |
| Weight decay | 0.01 (not on biases / LayerNorm) | Limits overfitting |
| Schedule | 10% warm-up, then linear decay to 0 | Protects the model early, lets it settle at the end |
| Batch size | 16 (evaluation 64) | Recommended size, fits in memory; 64 only makes testing faster |
| Epochs | 3, early stopping patience 2 | Standard; both models used all 3 |
| Gradient clipping | max norm 1.0 | Stops rare huge updates from breaking training |
| Precision | fp16 mixed precision with gradient scaling | About 2× faster and less memory, same accuracy |
| Best model | highest validation F1 | |
| Seed | 42 | Reproducible |

### What each setting means

**Learning rate (2e-5).** How big a step the model takes each time it corrects a mistake. The models already know English, so we only nudge them; big steps would overwrite what they learned in pre-training ("catastrophic forgetting"). The BERT paper recommends 5e-5, 3e-5 or 2e-5; 2e-5 is the safest and the most common in phishing papers (the AICCSA 2025 paper uses it too).

**AdamW.** The optimizer, the method that applies the corrections. For each weight it keeps a running average of the gradient direction (momentum) and of the gradient size, and gives each weight its own step size. The "W" adds weight decay, which gently shrinks weights to reduce overfitting.

**Warm-up + linear decay.** The learning rate changes during training:

```
learning rate
2e-5 |    /\
     |   /  \___
     |  /       \___
     | /            \___
   0 |/                 \___
     +-----------------------> training steps
      10%       remaining 90%
      warm-up   linear decay
```

1. Warm-up (first 10%): grows from 0 to 2e-5, so the random new classifier can't damage the pre-trained weights with wild early updates.
2. Linear decay (the rest): shrinks to 0, so the model settles into a good solution instead of bouncing around it.

**Isn't that the same job as AdamW?** No, they work together:

- **AdamW** decides **which weights move and by how much compared with each other** (per weight, based on each weight's history).
- **The schedule** decides **how big all steps are at this moment of training** (one global number that changes over time).

```
step for one weight = learning rate (from the schedule) × direction and relative size (from AdamW)
```

AdamW on its own uses the same 2e-5 from the first step to the last. And AdamW especially needs warm-up: its running averages are unreliable in the first few hundred steps, which can cause oversized updates.

**Batch size 16 / 64.** How many emails are processed before one correction. 16 is in the BERT paper's recommended range, gives 8,852 corrections per epoch and uses about 4.8 GB of GPU memory. Evaluation doesn't learn, so a bigger batch (64) just makes it faster. Batch size does not change predictions or scores.

**Gradient clipping (1.0).** A speed limit on corrections. If one strange batch produces a huge gradient, it is scaled down to size 1.0 (same direction, smaller size). Normal steps are unaffected.

**fp16 mixed precision with gradient scaling.**

- fp32 = 32-bit numbers, exact but slower; fp16 = 16-bit numbers, about twice as fast and half the memory.
- *Mixed* precision: heavy maths in fp16, master weights and sensitive steps in fp32.
- *Gradient scaling*: fp16 can't store very tiny numbers, so tiny gradients would become 0 and learning would stop. The loss is multiplied by a big number first, the gradients are divided back down before the update, and the scale is lowered automatically if something overflows.
- FNet detail: the GPU's Fourier transform doesn't work in fp16 at size 768, so only FNet's Fourier step runs in fp32.

---

## 5. Results on the test set (30,350 emails)

| | BERT | FNet |
|---|---|---|
| Accuracy | **0.9945** | 0.9931 |
| Precision | **0.9955** | 0.9935 |
| Recall | **0.9930** | 0.9922 |
| F1 | **0.9942** | 0.9928 |
| ROC-AUC | **0.9998** | 0.9996 |
| Missed phishing / false alarms | **102 / 66** | 114 / 95 |
| Parameters | 109.5 M | **82.9 M** |
| GPU memory in training | 4.8 GB | **4.1 GB** |
| Training time (3 epochs) | **98.9 min** | 101.6 min |
| Prediction speed | **4.13 ms/email** | 4.27 ms/email |

- **BERT is slightly but really better.** McNemar test p = 0.003: BERT alone was right on 114 emails, FNet alone on 73.
- **BERT is better on all 9 corpora**; the biggest gap is Ling-Spam (0.962 vs 0.940).
- **FNet is smaller and lighter, but not faster** on our GPU.

### Why FNet wasn't faster (simple version)

Imagine two kids sorting letters. BERT compares every word with every other word; FNet throws all the words in a blender (the Fourier transform), which should be quicker. Three things cancelled FNet's shortcut:

1. **Heavy pen (precision).** FNet's blender step must run in slow fp32, while BERT runs fully in fast fp16.
2. **Short letters (256 tokens).** BERT's comparing gets really expensive only for long texts (256 words = 65,536 checks, 1,024 words = over a million). At 256 tokens, most of the time goes into the feed-forward layers, which are the same in both models.
3. **Better shoes (software).** BERT's attention has years of GPU optimisation; the Fourier transform on AMD's software is less tuned.

FNet was never meant to be more accurate: its paper reports 92–97% of BERT's accuracy in exchange for speed and size. We got 99.3% vs 99.4%.

### The 20 new emails

- The models agree on 19 of 20.
- "Payroll update required" (fake payroll portal asking for the email password): BERT says Phishing (93%), FNet says Legitimate.
- Both miss "CEO request - confidential" (boss asks for gift-card codes, no link). These business-email-compromise emails are rare in the old training data.

---

## 6. Extra tests

### The paper's dataset (Alhuzali et al., 2025, *Applied Sciences* 15(6) 3396)

- That paper uses the **same Zenodo corpora** we trained on.
- After removing everything our models had seen in training, the 9,999 sampled emails turned out to be almost all from **our own test split (9,995 of 9,999)**. So this is a re-check in the paper's format, not new data.

| Model | Test data | Accuracy | F1 | Time per email |
|---|---|---|---|---|
| BERT | 9,999, subject + body | **0.9934** | **0.9930** | 3.9 ms |
| FNet | 9,999, subject + body | 0.9924 | 0.9920 | 4.2 ms |
| BERT | 9,999, body only | 0.9849 | 0.9840 | 4.0 ms |
| FNet | 9,999, body only | **0.9867** | **0.9859** | 4.2 ms |
| BERT | 2,000 newer emails | 0.7740 | 0.7660 | 3.7 ms |
| FNet | 2,000 newer emails | **0.8320** | **0.8220** | 4.0 ms |
| Paper's BERT | its own 20% split, body only | 0.9865 | 0.9859 | – |

**Is comparing with the paper fair?** Only partly. Same corpora, same model type, same metrics, but different test emails, training settings (they used 5 epochs, lr 5e-5, batch 8) and preprocessing. With ~10,000 test emails the uncertainty is about ±0.24 points, bigger than the 0.16-point gap. So say "comparable", not "better". The paper's numbers were read from a summary; **check them in the PDF before citing**. The fully fair comparison in our project is BERT vs FNet.

**Subject lines matter:** removing them more than doubles the errors (BERT 66 → 151).

### The 2,000 newer emails (Zenodo 13474746, 2024)

Short, modern, partly artificially written, no subject. Accuracy drops to 77–83%.

**Is that because of the hyperparameters?** No, it's **dataset shift**:

- Our settings are standard (the AICCSA 2025 paper uses the same ones), and validation F1 was 0.994.
- Tuning uses validation data from the same old corpora, so it can't teach a new writing style.
- The new emails differ in era, length, style and have no subject.
- ROC-AUC is still 0.92 (BERT) and 0.94 (FNet): the models still rank phishing above safe emails, but the 50% cut-off no longer fits.

The fix is training on newer, more varied emails, not more tuning. FNet held up better on this set.

### The AICCSA 2025 paper (Altan et al., "Dual-Path Phishing Detection")

- Emails from Nazario, Enron, SpamAssassin and CEAS 08: about 82,000 merged, reduced to a balanced 7,500.
- Same era as ours (about 1999–2008). BERT accuracy 99.4%, like ours.
- It also used a 2021 Kaggle URL dataset for a link checker (Random Forest). A link checker is a good "future work" idea for us.
- Neither paper tested on newer emails; we did.

### Newer datasets

- Real 2018–2024 phishing collections exist (for example Nazario's newer corpus), but their downloads are flagged by security tools as malicious, so we did **not** use them. Mention this under limitations.
- Possibly safe option: Greco's "Human-LLM generated phishing-legitimate emails" on Kaggle. Check it yourself first; only use it if it has no warnings.

---

## 7. Limitations to mention

- Training emails are old (about 1998–2008); performance drops on newer emails.
- Spam is labelled as phishing, so the models detect unwanted malicious email in general.
- Text only: no sender headers, link checking or attachments, so link-free attacks (CEO gift-card fraud) are missed.
- Only the first 256 tokens are read.
- English only.
- A fixed 50% threshold.

## 8. Ethics

- Only authorised public datasets.
- The 20 test emails were written by us with fictional companies and placeholder domains; no real users, no real credentials.
- Flagged/malicious dataset sources were deliberately not downloaded.
- The app runs locally and does not store or send emails.

## 9. Code layout

| File | Purpose |
|---|---|
| `src/config.py` | All shared settings and paths |
| `src/data_prep.py` | Cleaning, deduplication, split |
| `src/common.py` | Dataset, tokenization, metrics, `PhishingDetector` used by the app |
| `src/train.py` | Training (same for both models) |
| `src/evaluate.py` | Test-set metrics and confusion matrix |
| `src/compare.py` | BERT vs FNet comparison and McNemar test |
| `src/predict_unseen.py` | Predictions on the 20 new emails |
| `src/benchmark_speed.py` | Speed test |
| `src/test_paper_dataset.py` | Paper-dataset and newer-email tests |
| `app/app.py` | Web app |

Every function in `src/` has a comment above it explaining what it does.

## References

1. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL 2019.
2. Lee-Thorp et al., "FNet: Mixing Tokens with Fourier Transforms", NAACL 2022.
3. A. I. Champa, *Phishing Email Curated Datasets*, Zenodo, 2023, doi:10.5281/zenodo.8339691.
4. Alhuzali et al., "In-Depth Analysis of Phishing Email Detection…", *Applied Sciences* 15(6) 3396, 2025, doi:10.3390/app15063396.
5. Altan et al., "Dual-Path Phishing Detection: Integrating Transformer-Based NLP with Structural URL Analysis", AICCSA 2025.
6. Miltchev, Rangelov and Genchev, *Phishing validation emails dataset*, Zenodo, 2024, doi:10.5281/zenodo.13474746.
