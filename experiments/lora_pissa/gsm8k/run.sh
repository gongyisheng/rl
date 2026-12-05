#!/usr/bin/env bash
# Usage: nohup bash experiments/lora_pissa/gsm8k/run.sh > logs/lora_pissa_gsm8k.log 2>&1 &
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for initialization in normal pissa; do
    bash "${script_dir}/qwen25_3b_dapo_gsm8k_lora_init_${initialization}.sh"
done
