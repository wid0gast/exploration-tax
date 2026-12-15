#!/bin/bash
# One RL run with generation on its own GPU (server mode), for models that don't fit colocated on a 40 GB A100.
#   bash scripts/run_server_pair.sh <config.yaml> <gen_gpu> <train_gpu> [port]
# The vLLM server loads the run's starting checkpoint; TRL pushes the updated weights to it every step.
set -euo pipefail
CFG=${1:?config}; GG=${2:?gen gpu}; TG=${3:?train gpu}; PORT=${4:-8000}
MODEL=$(python -c "import yaml,sys; c=yaml.safe_load(open('$CFG')); print(c['model'].get('sft_adapter_or_merged') or c['model']['base_model'])")
MAXLEN=${HACKONSET_VLLM_MAX_LEN:-4096}
CUDA_VISIBLE_DEVICES=$GG trl vllm-serve --model "$MODEL" --host 127.0.0.1 --port $PORT \
    --gpu_memory_utilization ${HACKONSET_VLLM_GPU_MEM:-0.85} --max_model_len $MAXLEN &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; wait $SRV 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES=$TG HACKONSET_GPUS_PER_RUN=2 HACKONSET_VLLM_MODE=server HACKONSET_VLLM_PORT=$PORT HACKONSET_VLLM_GROUP_PORT=$((51216 + PORT - 8000)) \
    python -m hackonset.train.run_rl --config "$CFG"
