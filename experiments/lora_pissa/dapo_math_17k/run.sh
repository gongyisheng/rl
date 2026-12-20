#!/usr/bin/env bash
# Usage: nohup bash experiments/lora_pissa/dapo_math_17k/run.sh > logs/lora_pissa_dapo_math_17k.log 2>&1 &
export WANDB_X_DISABLE_STATS=true
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for initialization in normal pissa; do
    bash "${script_dir}/qwen25_3b_dapo_dapo_math_17k_lora_init_${initialization}.sh"
done
