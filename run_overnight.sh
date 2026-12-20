#!/usr/bin/env bash
# Runs after run_new_tasks.sh sqli url: waits for it and for the page data,
# then trains the page models and the one-web-model experiment (BERT).
cd "$(dirname "$0")"
PY="./.venv-gpu/Scripts/python.exe"
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
log=results/logs/run.log
until grep -q "ALL DONE sqli url" "$log" 2>/dev/null; do sleep 60; done
until [ -f data/processed_page/READY ]; do sleep 60; done
bash run_new_tasks.sh page
"$PY" src/prepare_new_data.py --task web > results/logs/web_prepare.log 2>&1
echo "$(date +%F_%T) START web bert" | tee -a "$log"
PHISH_TASK=web "$PY" src/train.py --model bert > results/logs/web_bert.log 2>&1 && \
PHISH_TASK=web "$PY" src/evaluate_web.py --model bert >> results/logs/web_bert.log 2>&1
echo "$(date +%F_%T) END web bert exit=$?" | tee -a "$log"
echo "$(date +%F_%T) OVERNIGHT DONE" | tee -a "$log"
