#!/usr/bin/env bash
# Reproduce every experiment, in order. Run from anywhere after installing requirements.
# API answers cached in results/llm_cache.jsonl are reused, so an unchanged re-run
# needs no API key and costs nothing.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1

"$PY" scripts/00_download.py                      # dataset + retrieval models (pinned)
export HF_HUB_OFFLINE=1
"$PY" -m pytest -q
"$PY" scripts/01_prepare.py                       # question splits, chunks, indexes

# --- Development set: baseline, failure analysis, design of the improvement ---
"$PY" scripts/02_run.py --system baseline --split dev
"$PY" scripts/05_oracle_diagnostic.py --split dev
"$PY" scripts/04_ablation.py --split dev
"$PY" scripts/02_run.py --system improved --split dev
"$PY" scripts/03_evaluate.py --split dev
"$PY" scripts/06_analyze_failures.py --system baseline --split dev --cases
"$PY" scripts/08_case_probes.py                   # tests two proposed failure causes
"$PY" scripts/06_analyze_failures.py --system improved --split dev

# --- Evaluation set: final comparison with the frozen design ---
"$PY" scripts/02_run.py --system baseline --split eval
"$PY" scripts/02_run.py --system improved --split eval
"$PY" scripts/03_evaluate.py --split eval
"$PY" scripts/06_analyze_failures.py --system baseline --split eval
"$PY" scripts/06_analyze_failures.py --system improved --split eval
# Secondary analyses (not used for any design decision)
"$PY" scripts/05_oracle_diagnostic.py --split eval
"$PY" scripts/04_ablation.py --split eval

"$PY" scripts/07_report.py                        # report/report.pdf
