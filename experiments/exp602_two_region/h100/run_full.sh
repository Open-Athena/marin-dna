#!/usr/bin/env bash
set -euo pipefail
workspace=$PWD
work=$(mktemp -d /tmp/exp602-full-XXXXXX)
cd "$work"
python3 "$workspace/fetch.py"
cd runtime
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
unset VIRTUAL_ENV PYTHONHOME PIP_CONSTRAINT
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
export EXP602_UV="$work/uv" EXP602_CHECKPOINT_IO="$workspace/checkpoint_io.py"
"$EXP602_UV" sync --locked --all-packages --extra gpu --no-dev --python 3.12
py="$UV_PROJECT_ENVIRONMENT/bin/python"
out="$PWD/outputs"
mkdir -p "$out"
log="$out/train-$(date -u +%Y%m%dT%H%M%SZ).log"
trap '"$EXP602_UV" run --no-project --isolated --with boto3==1.44.1 --python 3.12 python "$workspace/publish.py" "$log"' EXIT
{
    case "$ARM" in
        upstream_only) regions=(upstream) ;;
        cds_only) regions=(cds) ;;
        balanced|proportional) regions=(upstream cds) ;;
        *) exit 2 ;;
    esac
    secret_dir=${RIGGING_SECRETS_DIR:-/run/rigging/secrets}
    AWS_ACCESS_KEY_ID="$(<"$secret_dir/CW_KEY_ID")" AWS_SECRET_ACCESS_KEY="$(<"$secret_dir/CW_KEY_SECRET")" \
        FSSPEC_S3='{"endpoint_url":"http://cwlota.com","client_kwargs":{"region_name":"US-EAST-02A"},"config_kwargs":{"s3":{"addressing_style":"virtual"}}}' \
        "$py" "$workspace/stage_full.py" "$workspace/shards.json" "$work/data" "${regions[@]}"
    "$EXP602_UV" run --no-project --isolated --with boto3==1.44.1 --python 3.12 python "$EXP602_CHECKPOINT_IO" "$out"
    "$py" -m experiments.two_region.h100_full "$ARM" "$work/data" "$out"
} 2>&1 | tee "$log"
