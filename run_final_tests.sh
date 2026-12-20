#!/usr/bin/env bash
# Runs after the page models: attack test on real parameters, retraining of the attack
# models with real parameters if the CSIC-only models are worse than the rules, then the
# phase 2 comparison.
cd "$(dirname "$0")"
until grep -q "ALL DONE page" results/logs/run.log 2>/dev/null; do sleep 60; done
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
PY=./.venv-gpu/Scripts/python.exe
echo "$(date +%F_%T) START final tests" >> results/logs/run.log
$PY src/prepare_new_data.py --task attack > results/logs/prepare_attack.log 2>&1
$PY src/attack_real_urls.py --decide > results/logs/attack_real_params_before.log 2>&1
if grep -q "DECISION: RETRAIN" results/logs/attack_real_params_before.log; then
  echo "$(date +%F_%T) attack models worse than rules on real parameters -> retrain" >> results/logs/run.log
  bash run_new_tasks.sh attack
  $PY src/attack_real_urls.py > results/logs/attack_real_params_after.log 2>&1
fi
$PY src/compare_phase2.py > results/logs/compare_phase2.log 2>&1
echo "$(date +%F_%T) END final tests" >> results/logs/run.log
echo FINAL TESTS DONE
