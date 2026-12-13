| Model | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC | Params (M) | Train time (min) | Avg epoch (min) | Peak GPU mem (MB) | Inference (ms/email) | Throughput (emails/s) | FN (missed phishing) | FP (false alarms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BERT-base (self-attention) | 0.9945 | 0.9955 | 0.9930 | 0.9942 | 0.9945 | 0.9998 | 109.4838 | 98.9294 | 30.5453 | 4766.0635 | 4.1253 | 242.4065 | 102 | 66 |
| FNet-base (Fourier mixing) | 0.9931 | 0.9935 | 0.9922 | 0.9928 | 0.9931 | 0.9996 | 82.8626 | 101.6165 | 30.8165 | 4085.6304 | 4.2706 | 234.1615 | 114 | 95 |
