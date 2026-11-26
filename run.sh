#!/usr/bin/env bash
# Reruns the whole project from scratch. Seeds are fixed, so the numbers should
# match results/ (small differences are possible across machines and PyTorch versions).
set -euo pipefail
cd "$(dirname "$0")"

python=".venv/bin/python"
if [ ! -x "$python" ]; then
  echo "Create the environment first:  python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi
mkdir -p logs

$python -u scripts/01_prepare_data.py       | tee logs/01_prepare_data.log
$python -u scripts/02_baselines.py          | tee logs/02_baselines.log
$python -u scripts/03_train_transformers.py | tee logs/03_train_transformers.log

# The Claude step costs money, so it only runs if a key is set.
if [ -n "${ANTHROPIC_API_KEY:-}" ] || grep -q ANTHROPIC_API_KEY .env 2>/dev/null; then
  $python -u scripts/04_llm_zero_shot.py | tee logs/04_llm_zero_shot.log
else
  echo "No ANTHROPIC_API_KEY: skipping the Claude zero-shot step."
fi

$python -u scripts/05_analysis.py | tee logs/05_analysis.log
$python -m pytest -q
