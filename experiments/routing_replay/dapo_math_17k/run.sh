#!/usr/bin/env bash
# Usage: nohup bash experiments/routing_replay/dapo_math_17k/run.sh > logs/routing_replay_dapo_math_17k.log 2>&1 &
export WANDB_CONSOLE=off
export WANDB_X_DISABLE_STATS=true
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for routing_replay in off on; do
   bash "${script_dir}/qwen3_30b_a3b_base_grpo_dapo_math_17k_lora_routing_replay_${routing_replay}.sh" "$@"
done
