#!/bin/bash
# SLURM array, server mode: 2 x A100-40GB per run (vLLM server + trainer). Example:
#   N=$(($(wc -l < configs/generated/manifest_course2.csv) - 1))
#   sbatch --array=1-$N%8 scripts/slurm_pair.sh configs/generated/manifest_course2.csv
#SBATCH --job-name=hackonset8b
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=sweep_logs/%x_%A_%a.out
set -euo pipefail
MANIFEST=${1:?manifest csv}
ROW=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
CFG=$(echo "$ROW" | awk -F, '{print $7}')
export HACKONSET_EXEC_WORKERS=${SLURM_CPUS_PER_TASK:-16}
bash scripts/run_server_pair.sh "$CFG" 0 1 $((8000 + 10 * (SLURM_ARRAY_TASK_ID % 50)))
