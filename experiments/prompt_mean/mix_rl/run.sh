#!/usr/bin/env bash
# Usage: nohup bash experiments/prompt_mean/mix_rl/run.sh > logs/prompt_mean_mix_rl.log 2>&1 &
export WANDB_CONSOLE=off
export WANDB_X_DISABLE_STATS=true
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for loss_aggregation_level in token prompt rollout; do
   bash "${script_dir}/qwen3_30b_a3b_base_grpo_mix_rl_lora_${loss_aggregation_level}_mean.sh" "$@"
   # Resume arguments belong to the first run only.
   set --
done
