#!/usr/bin/env bash
set -euo pipefail
launcher=$PWD
work=$(mktemp -d /tmp/exp602-evaluation-XXXXXX)
cd "$work"
python3 "$launcher/fetch.py"
export DATA="$work/data" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true HF_HUB_OFFLINE=1
unset VIRTUAL_ENV PYTHONHOME PIP_CONSTRAINT
project="$work/repo/snakemake/analysis/evals_v2"
export UV_PROJECT_ENVIRONMENT="$project/.venv"
"$work/uv" sync --project "$project" --locked --group dashboard --no-dev --python 3.13
exp="$work/repo/experiments/exp602_two_region"
PYTHONPATH="$exp/h100" "$project/.venv/bin/python" "$exp/evaluation/score.py"
