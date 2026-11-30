#!/usr/bin/env bash
set -euo pipefail
workspace=$PWD
mkdir -p /tmp/exp602
cd /tmp/exp602
python3 "$workspace/fetch.py"
cd runtime
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
unset VIRTUAL_ENV PYTHONHOME PIP_CONSTRAINT
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
train_python="$UV_PROJECT_ENVIRONMENT/bin/python"
../uv sync --locked --all-packages --extra gpu --no-dev --python 3.12
"$train_python" -c 'import os, sys; assert sys.prefix == os.environ["UV_PROJECT_ENVIRONMENT"]'
out=$PWD/outputs
mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
trap '../uv run --no-project --isolated --with boto3==1.44.1 --python 3.12 python "$workspace/publish.py" "$out"/train.log || true' EXIT
labels=(9 19)
restart=()
if [[ -n ${RESUME_KEY:-} ]]; then
    ../uv run --no-project --isolated --with boto3==1.44.1 --python 3.12 python "$workspace/publish.py" --fetch-resume "$out"
    labels=(19)
    restart=(--resume)
fi
"$train_python" -m experiments.two_region.h100_smoke --data ../data --output "$out" "${restart[@]}" 2>&1 | tee "$out/train.log"
for label in "${labels[@]}"; do
    test -f "$out/native/step-$label/metadata.json"
    test -f "$out/hf/step-$label/config.json"
    tar -cf "$out/checkpoint-$label.tar" -C "$out" "native/step-$label" "hf/step-$label"
    ../uv run --no-project --isolated --with boto3==1.44.1 --python 3.12 python "$workspace/publish.py" "$out/checkpoint-$label.tar"
done
"$train_python" -m experiments.two_region.h100_smoke --data ../data --output "$out" --restore 2>&1 | tee "$out/restore.log"
grep -F 'Training already complete at step 20' "$out/restore.log"
"$train_python" - <<'PY' 2>&1 | tee -a "$out/restore.log"
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("outputs/hf/step-19", local_files_only=True)
print("Restored HF parameters:", model.num_parameters())
PY
../uv run --no-project --isolated --with boto3==1.44.1 --python 3.12 python "$workspace/publish.py" "$out/restore.log" "$out/train.log"
