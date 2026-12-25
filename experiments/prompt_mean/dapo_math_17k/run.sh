#!/usr/bin/env bash
# Usage: nohup bash experiments/prompt_mean/dapo_math_17k/run.sh > logs/prompt_mean_dapo_math_17k.log 2>&1 &
export WANDB_CONSOLE=off
export WANDB_X_DISABLE_STATS=true
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for loss_aggregation_level in token prompt rollout; do
   bash "${script_dir}/qwen35_35b_a3b_base_grpo_dapo_math_17k_lora_${loss_aggregation_level}_mean.sh" "$@"
   # Resume arguments belong to the first run only.
   set --
done
