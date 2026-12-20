#!/usr/bin/env bash
# Trains and evaluates BERT, FNet and DeBERTa on the new tasks, one after another.
# Each model starts from our email-tuned model (models/<model>/best, left unchanged)
# and is saved as models/<task>_<model>. It is tested on the task's test set and
# on the email test set (to show it still detects phishing emails).
# usage: bash run_new_tasks.sh sqli url page      (tasks in order)
cd "$(dirname "$0")"
PY="./.venv-gpu/Scripts/python.exe"
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
mkdir -p results/logs
for task in "$@"; do
  for m in bert fnet deberta; do
    log="results/logs/${task}_${m}.log"
    echo "$(date +%F_%T) START $task $m" | tee -a results/logs/run.log
    PHISH_TASK=$task "$PY" src/train.py --model $m > "$log" 2>&1 && \
    PHISH_TASK=$task "$PY" src/evaluate.py --model $m >> "$log" 2>&1 && \
    PHISH_TASK=$task "$PY" src/evaluate.py --model $m --test_set email >> "$log" 2>&1
    echo "$(date +%F_%T) END $task $m exit=$?" | tee -a results/logs/run.log
  done
done
echo "$(date +%F_%T) ALL DONE $*" | tee -a results/logs/run.log
