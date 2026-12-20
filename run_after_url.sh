#!/usr/bin/env bash
# Waits for the url models (run_new_tasks.sh sqli url), then trains and tests the page models.
cd "$(dirname "$0")"
until grep -q "ALL DONE sqli url" results/logs/run.log 2>/dev/null; do sleep 60; done
bash run_new_tasks.sh page
