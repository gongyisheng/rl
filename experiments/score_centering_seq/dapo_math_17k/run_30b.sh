#!/usr/bin/env bash
# Usage: nohup bash experiments/score_centering_seq/dapo_math_17k/run_30b.sh > logs/score_centering_seq_dapo_math_17k_30b.log 2>&1 &
export WANDB_CONSOLE=off
export WANDB_X_DISABLE_STATS=true
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Resume arguments belong to the first run only.
first_run_args=("$@")

for variant in "grpo mis" "gspo seq_mis"; do
   read -r estimator weighting <<< "${variant}"
   bash "${script_dir}/qwen3_30b_a3b_base_${estimator}_dapo_math_17k_lora_rollout_fp8_w8a8_is_${weighting}.sh" "${first_run_args[@]}"
   first_run_args=()
done
