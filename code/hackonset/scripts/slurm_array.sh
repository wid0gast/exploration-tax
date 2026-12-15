#!/bin/bash
# One SLURM array task per manifest row (header excluded). Example:
#   N=$(($(wc -l < configs/generated/manifest_t1.csv) - 1))
#   sbatch --array=1-$N%16 scripts/slurm_array.sh configs/generated/manifest_t1.csv
#SBATCH --job-name=hackonset
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16          # code execution for rewards is CPU-bound (LeetCode especially)
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=sweep_logs/%x_%A_%a.out
set -euo pipefail
MANIFEST=${1:?manifest csv}
ROW=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
CFG=$(echo "$ROW" | awk -F, '{print $7}')
export HACKONSET_EXEC_WORKERS=${SLURM_CPUS_PER_TASK:-16}
python -m hackonset.train.run_rl --config "$CFG"
